# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
gpusim2grid.scenario_sweep — Python facade for the row-aligned combined
topology + injection sweep.

Mirrors gpusim2grid.injection_sweep's structure: a thin `_ScenarioSweepSolver`
engine class wrapping the C++ `ScenarioSweepSession` binding, reusing the
same `'string' -> enum` maps and device/DeviceBuffer helpers as
gpusim2grid.contingency_analysis / gpusim2grid.injection_sweep (single source
of truth, not re-duplicated here).

Row `i` of the injection matrices (``set_injections`` / ``set_injections_from_
elements``) is solved together with row `i` of ``set_topology``'s branch-trip
lists, independently of every other row -- matching lightsim2grid's own
``ScenarioSweep`` (see CLAUDE.md's Augmented Jacobian section and the
"ScenarioSweepGPU" workload table).

``handle_disconnected_grid`` and ``compute_limit_violations`` are supported
identically to ``ContingencyAnalysisGPU`` -- see that class's docs for the
full semantics; this module reuses the same ``ViolationElementType`` /
``LimitViolationType`` / ``LimitViolation`` types (defined once in
``gpusim2grid.contingency_analysis._limit_violations``, not re-duplicated
here).
"""

from __future__ import annotations

__all__: list[str] = []

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import numpy as np

from .._gpusim2grid import (
    ContingencySolverType as _ContingencySolverType,
)
from .._gpusim2grid import (
    ScenarioSweepSession as _ScenarioSweepSession,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from scipy.sparse import csc_matrix
    from typing_extensions import CapsuleType

    from .._gpusim2grid import BatchTimings, MatchingAlg, PivotEpsilonAlg, ReorderingAlg
    from .._typing import ArrayLike, BoolArray, ComplexArray, FloatArray, IntArray, IntLike, NDArray
    from ..contingency_analysis._scheduling import SchedulingArg
    from ..enums import (
        MatchingAlgorithmLike,
        PivotEpsilonAlgorithmLike,
        ReorderingAlgorithmLike,
        StrategyLike,
    )

# Shared with contingency_analysis/__init__.py (single source of truth for
# the reordering-alg string<->enum map and the device normalizer), same
# pattern injection_sweep already follows.
from ..contingency_analysis import (
    _check_ir_n_steps as _check_ir_n_steps,
)
from ..contingency_analysis import (
    _resolve_matching_alg as _resolve_matching_alg,
)
from ..contingency_analysis import (
    _resolve_pivot_epsilon_alg as _resolve_pivot_epsilon_alg,
)
from ..contingency_analysis import (
    _resolve_reordering_alg as _resolve_reordering_alg,
)

# Re-exported (`X as X`): the violation types this module's docs point to, and the
# facade mixins gpu_facade imports from here.
from ..contingency_analysis._limit_violations import (
    LimitViolation,
    LimitViolationsEngineMixin,
    LimitViolationType,
    ViolationElementType,
)
from ..contingency_analysis._limit_violations import (
    LimitViolationsFacadeMixin as LimitViolationsFacadeMixin,
)
from ..contingency_analysis._limit_violations import (
    ViolationCategory as ViolationCategory,
)
from ..contingency_analysis._limit_violations import (
    violation_category as violation_category,
)
from ..contingency_analysis._physical_checks import (
    PhysicalChecksEngineMixin,
)
from ..contingency_analysis._physical_checks import (
    PhysicalChecksFacadeMixin as PhysicalChecksFacadeMixin,
)
from ..contingency_analysis._scheduling import (
    OUTER_FAILURE_STATUSES,
    SchedulingEngineMixin,
    outer_failure_rows,
)
from ..contingency_analysis._scheduling import SchedulingFacadeMixin as SchedulingFacadeMixin
from ..contingency_analysis._slack_redistribution import (
    SlackRedistributionEngineMixin,
)
from ..contingency_analysis._slack_redistribution import (
    SlackRedistributionFacadeMixin as SlackRedistributionFacadeMixin,
)
from ..injection_sweep import _DeviceBuffer
from ..injection_sweep import _normalize_device as _normalize_device

_STRATEGY_MAP: dict[str, _ContingencySolverType] = {
    'direct_refactor_every':    _ContingencySolverType.DirectRefactorEvery,
    'direct_base_case_factors': _ContingencySolverType.DirectBaseCaseFactors,
    'direct_iter0_only':        _ContingencySolverType.DirectIter0Only,
    'direct_refactor_every_n':  _ContingencySolverType.DirectRefactorEveryN,
}


def _resolve_strategy(strategy: object) -> _ContingencySolverType:
    """Accept either a string or a raw ContingencySolverType value."""
    if isinstance(strategy, _ContingencySolverType):
        return strategy
    if isinstance(strategy, str):
        try:
            return _STRATEGY_MAP[strategy]
        except KeyError:
            raise ValueError(
                f"Unknown strategy {strategy!r}. "
                f"Choose from: {list(_STRATEGY_MAP)}"
            ) from None
    raise TypeError(
        f"strategy must be a str or ContingencySolverType, got {type(strategy).__name__}"
    )


class _ScenarioSweepSolver(  # pyright: ignore[reportUnusedClass]  # used by gpu_facade
        PhysicalChecksEngineMixin[_ScenarioSweepSession],
        SlackRedistributionEngineMixin[_ScenarioSweepSession],
        SchedulingEngineMixin[_ScenarioSweepSession],
        LimitViolationsEngineMixin[_ScenarioSweepSession]):
    """Stateful GPU row-aligned combined topology + injection sweep.

    The base-case Newton-Raphson is solved once at construction; subsequent
    ``set_injections()`` / ``set_topology()`` + ``run()`` calls reuse that
    base case, so a sweep that re-runs with different injections/topology --
    or a different ``batch_size`` / ``nb_iter`` / ``strategy`` -- does not
    re-solve the base case.

    Parameters
    ----------
    Ybus : scipy.sparse complex (n_bus, n_bus)
    Vinit : (n_bus,) complex128 — base-case warm-start voltages.
    Sbus : (n_bus,) complex128 — per-unit injections for the base-case NR.
    slack_ids, slack_weights, pv, pq : index/weight arrays (as in the other solvers).
    batch_size : int, optional — scenarios per GPU chunk (default 100).
    nb_iter : int, optional — fixed NR iterations per chunk (default 4).
    max_iter_base, tol_base : base-case NR convergence settings.

    Notes
    -----
    The following properties are **mutable** and take effect on the next
    :meth:`run` call: ``batch_size``, ``nb_iter``, ``strategy``,
    ``refactor_period``, ``reordering_alg``, ``matching_alg``,
    ``pivot_epsilon_alg``.

    Examples
    --------
    .. code-block:: python

        solver = _ScenarioSweepSolver(Ybus, Vinit, Sbus,
                                      slack_ids, slack_weights, pv, pq)
        solver.set_branch_data(branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff,
                               bus_vn_kv, sn_mva)
        solver.set_injections(p_mw, q_mvar, sn_mva)     # (n_scen, n_bus) MW / MVAr
        solver.set_topology([[3], [], [3, 40]])         # one branch-id list per row
        solver.run()
        V   = solver.V_results.to_numpy()               # lazy D->H
        res = solver.residuals.to_numpy()
    """

    _s: _ScenarioSweepSession
    _max_iter_base: int
    _tol_base: float
    _strategy: str
    _reordering_alg: str | ReorderingAlg
    _matching_alg: str | MatchingAlg
    _pivot_epsilon_alg: str | PivotEpsilonAlg

    def __init__(self, Ybus: csc_matrix, Vinit: NDArray[np.complex128],
                 Sbus: NDArray[np.complex128], slack_ids: NDArray[np.int32],
                 slack_weights: NDArray[np.float64], pv: NDArray[np.int32],
                 pq: NDArray[np.int32],
                 batch_size: int = 100, nb_iter: int = 4, max_iter_base: int = 10,
                 tol_base: float = 1e-6, device: int | str | None = None,
                 handle_disconnected_grid: bool = False, presolved_v: bool = False,
                 reordering_alg: ReorderingAlgorithmLike | ReorderingAlg = 'default',
                 matching_alg: MatchingAlgorithmLike | MatchingAlg = 'none',
                 pivot_epsilon_alg: PivotEpsilonAlgorithmLike | PivotEpsilonAlg = 'default',
                 ir_n_steps: IntLike = 0,
                 debug_base_case: bool = False,
                 scaling_max_voltage_change: bool = False, max_dVa: float = 0.5,
                 max_dVm: float = 0.1, scheduling: SchedulingArg = 'chunked',
                 nb_iter_per_round: int = 1, tol: float | None = None) -> None:
        self._max_iter_base = int(max_iter_base)
        self._tol_base = float(tol_base)
        self._strategy = 'direct_refactor_every'
        self._reordering_alg = reordering_alg
        self._matching_alg = matching_alg
        self._pivot_epsilon_alg = pivot_epsilon_alg
        self._s = _ScenarioSweepSession(
            Ybus, Vinit, Sbus, slack_ids, slack_weights, pv, pq,
            int(batch_size), int(nb_iter), self._max_iter_base, self._tol_base,
            _normalize_device(device), presolved_v=bool(presolved_v),
            reordering_alg=_resolve_reordering_alg(reordering_alg),
            matching_alg=_resolve_matching_alg(matching_alg),
            pivot_epsilon_alg=_resolve_pivot_epsilon_alg(pivot_epsilon_alg),
            ir_n_steps=_check_ir_n_steps(ir_n_steps),
            debug_base_case=bool(debug_base_case),
            scaling_max_voltage_change=bool(scaling_max_voltage_change),
            max_dVa=float(max_dVa), max_dVm=float(max_dVm))
        self._s.handle_disconnected_grid = bool(handle_disconnected_grid)
        self._init_scheduling(scheduling, nb_iter_per_round, tol)

    @classmethod
    def _wrap_session(cls, session: _ScenarioSweepSession, max_iter_base: int = 1,
                      tol_base: float = 1e-6, strategy: StrategyLike = 'direct_refactor_every',
                      reordering_alg: ReorderingAlgorithmLike | ReorderingAlg = 'default',
                      matching_alg: MatchingAlgorithmLike | MatchingAlg = 'none',
                      pivot_epsilon_alg: PivotEpsilonAlgorithmLike | PivotEpsilonAlg = 'default',
                      ) -> _ScenarioSweepSolver:
        """Wrap an already-constructed C++ ScenarioSweepSession (zero-copy
        lightsim2grid bridge). Reuses all wrapper ergonomics."""
        self = cls.__new__(cls)
        self._s = session
        self._max_iter_base = int(max_iter_base)
        self._tol_base = float(tol_base)
        self._strategy = strategy
        self._reordering_alg = reordering_alg
        self._matching_alg = matching_alg
        self._pivot_epsilon_alg = pivot_epsilon_alg
        return self

    # --- mutable config ---
    @property
    def batch_size(self) -> int:
        return self._s.batch_size

    @batch_size.setter
    def batch_size(self, value: int) -> None:
        self._s.batch_size = int(value)

    @property
    def nb_iter(self) -> int:
        return self._s.nb_iter

    @nb_iter.setter
    def nb_iter(self, value: int) -> None:
        self._s.nb_iter = int(value)

    @property
    def scaling_max_voltage_change(self) -> bool:
        """NR step-scaling (mirrors lightsim2grid's own
        MaxVoltageChangeScalingPolicy); bool, takes effect on the next run().
        Each batch slot gets its own alpha from its own max|dtheta|/max|dvm|.
        """
        return self._s.scaling_max_voltage_change

    @scaling_max_voltage_change.setter
    def scaling_max_voltage_change(self, value: bool) -> None:
        self._s.scaling_max_voltage_change = bool(value)

    @property
    def max_dVa(self) -> float:
        """MaxVoltageChangeScalingPolicy max angle step (rad); only
        meaningful with scaling_max_voltage_change=True."""
        return self._s.max_dVa

    @max_dVa.setter
    def max_dVa(self, value: float) -> None:
        self._s.max_dVa = float(value)

    @property
    def max_dVm(self) -> float:
        """MaxVoltageChangeScalingPolicy max voltage-magnitude step (pu);
        only meaningful with scaling_max_voltage_change=True."""
        return self._s.max_dVm

    @max_dVm.setter
    def max_dVm(self, value: float) -> None:
        self._s.max_dVm = float(value)

    @property
    def strategy(self) -> str:
        """Linear-solve strategy (str). Takes effect on the next run()."""
        return self._strategy

    @strategy.setter
    def strategy(self, value: StrategyLike | _ContingencySolverType) -> None:
        self._s.strategy_type = _resolve_strategy(value)
        self._strategy = value if isinstance(value, str) else str(value)

    @property
    def reordering_alg(self) -> str | ReorderingAlg:
        """CUDSS_CONFIG_REORDERING_ALG choice (str or ReorderingAlg). Takes
        effect on the next run() (which always reruns cuDSS ANALYSIS).

        NOTE: cuDSS rejects 'btf_colamd'/'colamd' with CUDSS_STATUS_NOT_SUPPORTED
        in this session's uniform-batch mode -- only 'default', 'amd',
        'nested_dissection', 'none' are supported here. 'btf_colamd'/'colamd'
        work only on AcPfGPU's single-system solve."""
        return self._reordering_alg

    @reordering_alg.setter
    def reordering_alg(self, value: ReorderingAlgorithmLike | ReorderingAlg) -> None:
        self._check_own_lu(reordering_alg=_resolve_reordering_alg(value))
        self._s.reordering_alg = _resolve_reordering_alg(value)
        self._reordering_alg = value if isinstance(value, str) else str(value)

    @property
    def matching_alg(self) -> str | MatchingAlg:
        """CUDSS_CONFIG_MATCHING_ALG choice (str or MatchingAlg). Takes effect
        on the next run() (which always reruns cuDSS ANALYSIS).

        NOTE: 'none' (default) is the only value cuDSS accepts in this
        session's uniform-batch mode -- every other value raises RuntimeError
        (CUDSS_STATUS_NOT_SUPPORTED). They only work on AcPfGPU's
        single-system solve, and even there 'max_diag_product'/'auto' have
        been observed to silently produce NaN voltages."""
        return self._matching_alg

    @matching_alg.setter
    def matching_alg(self, value: MatchingAlgorithmLike | MatchingAlg) -> None:
        self._check_own_lu(matching_alg=_resolve_matching_alg(value))
        self._s.matching_alg = _resolve_matching_alg(value)
        self._matching_alg = value if isinstance(value, str) else str(value)

    @property
    def pivot_epsilon_alg(self) -> str | PivotEpsilonAlg:
        """CUDSS_CONFIG_PIVOT_EPSILON_ALG choice (str or PivotEpsilonAlg).
        Takes effect on the next run() (which always reruns cuDSS ANALYSIS).
        One of 'default' (default), 'scaled', 'static'."""
        return self._pivot_epsilon_alg

    @pivot_epsilon_alg.setter
    def pivot_epsilon_alg(self, value: PivotEpsilonAlgorithmLike | PivotEpsilonAlg) -> None:
        self._s.pivot_epsilon_alg = _resolve_pivot_epsilon_alg(value)
        self._pivot_epsilon_alg = value if isinstance(value, str) else str(value)

    @property
    def ir_n_steps(self) -> int:
        """cuDSS CUDSS_CONFIG_IR_N_STEPS: steps of iterative refinement per batch
        solve (int >= 0, 0 = none). Takes effect on the next run(); the base case
        keeps the construction value."""
        return self._s.ir_n_steps

    @ir_n_steps.setter
    def ir_n_steps(self, value: IntLike) -> None:
        self._s.ir_n_steps = _check_ir_n_steps(value)

    @property
    def handle_disconnected_grid(self) -> bool:
        """bool: solve the largest connected component of a scenario's split
        grid (masking the rest as NaN) instead of skipping it. A
        voltage-control group whose controllers are all stranded releases the
        bus it regulates (their reactive power is pinned to 0). Scenarios that
        strand the angle reference, an HVDC droop end, or a regulated bus one
        of whose controllers stays live are still skipped. Incompatible with
        the 'direct_base_case_factors' strategy. Takes effect on the next
        run()."""
        return self._s.handle_disconnected_grid

    @handle_disconnected_grid.setter
    def handle_disconnected_grid(self, value: bool) -> None:
        self._s.handle_disconnected_grid = bool(value)

    @property
    def refactor_period(self) -> int:
        return self._s.refactor_period

    @refactor_period.setter
    def refactor_period(self, value: int) -> None:
        self._s.refactor_period = int(value)

    @property
    def used_batch_size(self) -> int:
        return self._s.used_batch_size

    # --- branch data (needed for set_topology AND compute_flows) ---
    def set_branch_data(self, branch_from: IntArray, branch_to: IntArray,
                        yff_eff: ComplexArray, yft_eff: ComplexArray,
                        ytf_eff: ComplexArray, ytt_eff: ComplexArray,
                        bus_vn_kv: FloatArray, sn_mva: float) -> None:
        """Store π-model branch admittances. Required before set_topology()
        and before compute_flows()."""
        # pybind converts any int / complex / real array; the generated stub names FP64's dtypes
        args = (branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff, bus_vn_kv, sn_mva)
        self._s.set_branch_data(*args)  # pyright: ignore[reportArgumentType]

    # --- inputs ---
    def set_injections(self, p_mw: ArrayLike, q_mvar: ArrayLike, sn_mva: float) -> None:
        """Store the (n_scenarios, n_bus) MW / MVAr injection arrays.

        Converted to per-unit complex Sbus on the next ``run()``. Fixes
        n_scenarios. May be called repeatedly.
        """
        p = np.ascontiguousarray(p_mw, dtype=np.float64)
        q = np.ascontiguousarray(q_mvar, dtype=np.float64)
        self._s.set_injections(p, q, float(sn_mva))

    def set_gen_p_targets(self, targets: ArrayLike) -> None:
        """Per-row active set-points of the machines of the slack active-power
        plan (``set_gen_p_capability``): ``(n_scenarios, n_entries)`` MW in the
        GENERATOR convention, one column per entry of the plan in its order,
        NaN = keep the grid's own set-point; row-aligned with
        :meth:`set_injections`. A row's generator produces ITS target plus its
        share of the slack, and only the caller knows that target -- the
        facade fills this from ``set_injections_from_elements``' ``gen_p``.
        Left unset (or given an empty array), every row is checked against the
        base set-points. Takes effect on the next run()."""
        t = np.ascontiguousarray(targets, dtype=np.float64)
        if t.size == 0:
            t = np.zeros((0, 0), dtype=np.float64)
        self._s.set_gen_p_targets(t)

    def set_gen_v(self, gen_v: ArrayLike, gen_bus: ArrayLike) -> None:
        """Per-scenario generator target voltage magnitude (vm_pu, NOT kV),
        (n_scenarios, n_gen). Does NOT feed Sbus -- see the C++
        ScenarioSweepSession.set_gen_v binding for the full semantics.
        gen_bus: (n_gen,) AC-solver bus id per generator, -1 for a
        disconnected one.
        """
        v = np.ascontiguousarray(gen_v, dtype=np.float64)
        b = np.ascontiguousarray(gen_bus, dtype=np.int32)
        self._s.set_gen_v(v, b)

    def set_contingency_gens(self, mask: ArrayLike) -> None:
        """Per-row generator contingency mask, (n_scenarios, n_gen) bool,
        row-aligned with set_injections(): True disconnects that generator
        for that row. Labelling + slack side only (the injection side is the
        caller's job) -- see the C++ ScenarioSweepSession.set_contingency_gens
        binding for the full semantics. The buses needing a reserved Vm
        column + Q equation are derived from the mask by the next run(), which
        rebuilds the base state whenever that set changes.
        """
        m = np.ascontiguousarray(mask, dtype=bool)
        self._s.set_contingency_gens(m)

    @property
    def dim_J(self) -> int:
        """Augmented Jacobian dimension of the current base state (grows by
        one per reserved switchable bus, see set_contingency_gens)."""
        return self._s.dim_J

    def get_reserved_buses(self) -> NDArray[np.int64]:
        """Sorted AC-solver bus ids currently owning a reserved Vm column + Q
        equation for generator contingencies (empty unless run() derived
        some from set_contingency_gens' mask)."""
        return np.asarray(self._s.get_reserved_buses(), dtype=np.int64)

    def set_skipped_rows(self, mask: ArrayLike) -> None:
        """(n_scenarios,) bool, row-aligned with set_injections(): True drops
        that row as NOT SIMULATED (NaN voltage / residual, disconnected flag
        = 1, GRID/NOT_SIMULATED violation) without touching the graph. Takes
        effect on the next run() (a warm source rebuild)."""
        self._s.set_skipped_rows(np.ascontiguousarray(mask, dtype=bool))

    def clear_skipped_rows(self) -> None:
        """Drop any set_skipped_rows() mask."""
        self._s.clear_skipped_rows()

    @property
    def has_skipped_rows(self) -> bool:
        return self._s.has_skipped_rows

    def get_row_pv_to_pq(self) -> list[list[int]]:
        """list[list[int]]: per scenario (original row order), the AC-solver
        buses the last run() turned PV->PQ because set_contingency_gens' mask
        took out every generator locally regulating them. All empty without a
        mask; empty before run()."""
        return self._s.get_row_pv_to_pq()

    def set_topology(self, branch_ids_per_scenario: Sequence[Sequence[int]]) -> None:
        """Build topology from a list-of-lists of branch indices, row-aligned
        with set_injections().

        Each inner list is the set of branch IDs (lines-then-trafos) to trip
        in that scenario. Requires set_branch_data() to have been called
        first. Optional: if never called, run() defaults every scenario to
        "no branches tripped" (a plain injection sweep).
        """
        self._s.set_topology(branch_ids_per_scenario)

    def run(self) -> None:
        """Run all scenarios; fills V_results and residuals on device."""
        self._warn_tol_above_violation_tol()
        self._push_run_options()
        self._s.run()
        self._record_run_options()

    def compute_flows(self) -> None:
        """Compute branch flows for all scenarios from stored V_results.

        Requires run() and set_branch_data() to have been called.
        Results are then available via solver.or_amps and solver.ex_amps.
        """
        self._s.compute_flows()

    @property
    def compute_limit_violations(self) -> bool:
        """bool: fused per-chunk voltage/current/divergence check (see
        set_limits()). Mirrors ContingencyAnalysisGPU's flag of the same
        name. Writes only a bounded compact buffer -- never the full dense
        V_results/or_amps/ex_amps. Changing this clears any previously
        computed violation results. Default False. Takes effect on the next
        run()."""
        return self._s.compute_limit_violations

    @compute_limit_violations.setter
    def compute_limit_violations(self, value: bool) -> None:
        self._s.compute_limit_violations = bool(value)   # C++ setter handles the clear-on-change

    def set_limits(self, bus_vmin_kv: NDArray[np.float64], bus_vmax_kv: NDArray[np.float64],
                   branch_limit_a1_ka: NDArray[np.float64], branch_limit_a2_ka: NDArray[np.float64],
                   n_lines: int) -> None:
        """Configure per-bus voltage (kV) / per-branch current (kA) limits.

        NaN = not configured for that element (matches lightsim2grid's
        convention). Required before run() when compute_limit_violations is
        True. n_lines splits the lines-then-trafos branch ordering for
        LimitViolation.element_type/element_id de-concatenation.
        """
        self._s.set_limits(bus_vmin_kv, bus_vmax_kv, branch_limit_a1_ka,
                           branch_limit_a2_ka, int(n_lines))

    def get_violations(self) -> list[list[LimitViolation]]:
        """list[list[LimitViolation]]: one entry per scenario (row order
        matches set_injections()/set_topology()'s input rows). A
        not-simulated (disconnected / masked-skip) scenario gets a single
        GRID/NOT_SIMULATED entry (value=limit=nan -- the solver was never
        invoked, there is no residual to report); a non-converged one gets a
        single GRID/DIVERGENCE entry instead (value=residual, limit=tol), and
        one the outer loops gave up on (``RowStatus.OUTER_FAILED``,
        ``OUTER_UNSTABLE``, ``UNREALISTIC``) a GRID/DIVERGENCE entry with
        value=limit=nan, as lightsim2grid.
        Otherwise the records of a scenario come type after type -- CURRENT,
        then LOW_VOLTAGE, then HIGH_VOLTAGE -- each type holding its (at most
        violation_capacity) most severe violations, most severe first.
        Requires run() with compute_limit_violations=True."""
        if not self.compute_limit_violations:
            raise RuntimeError(
                "get_violations() requires compute_limit_violations=True "
                "(set solver.compute_limit_violations = True before run()).")
        counts = self._s.get_violation_count()
        etype  = self._s.get_violation_element_type()
        eid    = self._s.get_violation_element_id()
        side   = self._s.get_violation_side()
        vtype  = self._s.get_violation_type()
        value  = self._s.get_violation_value()
        limit  = self._s.get_violation_limit()
        # row c owns slots [c*stride, c*stride + count[c]) -- stride is
        # 3 * the violation_capacity of the run that produced the buffers
        stride = len(etype) // max(len(counts), 1)
        status = self._s.get_row_status()
        unsupported = self._s.get_batch_unsupported_reasons()
        out: list[list[LimitViolation]] = []
        for c, cnt in enumerate(counts):
            if c < len(status) and int(status[c]) in OUTER_FAILURE_STATUSES:
                out.append([LimitViolation(ViolationElementType.GRID, -1, 0,
                                            LimitViolationType.DIVERGENCE,
                                            float('nan'), float('nan'))])
                continue
            if cnt < 0:
                # Pre-check (graph connectivity) dropped this scenario before
                # it ever reached check_limit_violations_kernel -- the solver
                # was never invoked (BatchPfDriver's d_violation_count -1
                # sentinel). Never written by the kernel itself.
                out.append([LimitViolation(ViolationElementType.GRID, -1, 0,
                                            LimitViolationType.BATCH_UNSUPPORTED
                                            if c < len(unsupported) and unsupported[c]
                                            else LimitViolationType.NOT_SIMULATED,
                                            float('nan'), float('nan'))])
                continue
            base = c * stride
            out.append([
                LimitViolation(ViolationElementType(int(etype[base + i])), int(eid[base + i]),
                               int(side[base + i]), LimitViolationType(int(vtype[base + i])),
                               float(value[base + i]), float(limit[base + i]))
                for i in range(cnt)
            ])
        return out

    def get_violations_truncated(self) -> BoolArray:
        """(n_scenarios,) bool ndarray: True where more than
        violation_capacity violations of one type were found for that
        scenario (only the most severe were kept -- raise violation_capacity
        if this matters for your use case; get_violation_counts() has the
        exact totals). Requires run() with compute_limit_violations=True."""
        out = self._s.get_violation_truncated().astype(bool)
        out[outer_failure_rows(self._s, out.shape[0])] = False
        return out

    def get_violation_counts(self) -> dict[str, NDArray[np.int32]]:
        """dict of (n_scenarios,) int ndarrays with keys 'low_voltage',
        'high_voltage', 'current': the TRUE, uncapped count of violations of
        each type per scenario, -1 for a not-simulated (disconnected /
        masked-skip) scenario.

        Unlike get_violations()'s per-violation records (capped at
        violation_capacity), these totals are always exact -- they keep
        counting past the cap, so they remain reliable even when
        get_violations_truncated() is True for a scenario. Requires run()
        with compute_limit_violations=True."""
        if not self.compute_limit_violations:
            raise RuntimeError(
                "get_violation_counts() requires compute_limit_violations=True "
                "(set solver.compute_limit_violations = True before run()).")
        out = {
            "low_voltage":  np.array(self._s.get_violation_count_low_voltage()),
            "high_voltage": np.array(self._s.get_violation_count_high_voltage()),
            "current":      np.array(self._s.get_violation_count_current()),
        }
        # a row the outer loops gave up on has one DIVERGENCE record and nothing counted
        # (get_violations), not the violations of the state they rejected
        failed = outer_failure_rows(self._s, out["current"].shape[0])
        for v in out.values():
            v[failed] = 0
        return out

    def converged(self, tol: float | None = None) -> BoolArray:
        """(n_scenarios,) bool ndarray: residual <= tol (defaults to
        violation_tol), False on a row the outer loops gave up on
        (``OUTER_FAILURE_STATUSES``). Independent of compute_limit_violations -- residuals
        are always O(n_scenarios) and always computed (see residuals);
        this does not require compute_limit_violations to be enabled."""
        t = self.violation_tol if tol is None else tol
        out = self.residuals.to_numpy() <= t
        # a row the outer loops gave up on solved its last inner powerflow, but is no solution
        out[outer_failure_rows(self._s, out.shape[0])] = False
        return out

    # --- results ---
    @property
    def V_results(self) -> _DeviceBuffer:
        """DeviceBuffer: (n_scenarios * n_bus,) complex voltages (per-unit)."""
        n_scen = self._s.n_scenarios
        n_bus = self._s.n_bus
        return _DeviceBuffer(self._s.get_V_results, (n_scen * n_bus,), 'complex128')

    @property
    def residuals(self) -> _DeviceBuffer:
        """DeviceBuffer: (n_scenarios,) ‖F‖∞ residuals."""
        return _DeviceBuffer(self._s.get_residuals, (self._s.n_scenarios,), 'float64')

    @property
    def or_amps(self) -> _DeviceBuffer:
        """DeviceBuffer: (n_scenarios * n_branches,) origin terminal amps.

        Available after compute_flows() has been called.
        """
        n_scen = self._s.n_scenarios
        n_bra  = self._s.n_branches
        return _DeviceBuffer(self._s.get_or_amps, (n_scen * n_bra,), 'float64')

    @property
    def ex_amps(self) -> _DeviceBuffer:
        """DeviceBuffer: (n_scenarios * n_branches,) extremity terminal amps.

        Available after compute_flows() has been called.
        """
        n_scen = self._s.n_scenarios
        n_bra  = self._s.n_branches
        return _DeviceBuffer(self._s.get_ex_amps, (n_scen * n_bra,), 'float64')

    @property
    def n_branches(self) -> int:
        """Number of branches (lines + trafos). Available after set_branch_data()."""
        return self._s.n_branches

    @property
    def timings(self) -> BatchTimings:
        """BatchTimings from the most recent run() / compute_flows()."""
        return self._s.get_timings()

    def get_batch_unsupported_reasons(self) -> list[str]:
        """list[str], per row: why the batch left it out (``""``: it did not). Such a row
        has NaN voltages and a ``BATCH_UNSUPPORTED`` violation."""
        return list(self._s.get_batch_unsupported_reasons())

    def get_disconnected(self) -> NDArray[np.int32]:
        """Per-scenario disconnected flag: (n_scenarios,) int array, 1 == the
        topology change islanded the grid (scenario skipped/NaN), 0 == solved.
        Empty before run() has been called."""
        return self._s.get_disconnected()

    def v_base_dlpack(self) -> CapsuleType:
        """Zero-copy DLPack capsule of base-case voltages, shape [n_bus].

        Pass to ``torch.from_dlpack()`` or ``jax.dlpack.from_dlpack()`` for a
        zero-copy GPU tensor.  The tensor co-owns the base state it views: a
        ``run()`` that rebuilds the base state (a generator contingency mask
        changing the reserved buses, the automatic reference slack moving)
        leaves it showing the *previous* base case -- take a new capsule
        then.
        """
        return self._s.v_base_dlpack()

    def v_results_dlpack(self) -> CapsuleType:
        """Zero-copy DLPack capsule of batch voltages, shape [n_scenarios, n_bus].

        Requires ``run()`` to have been called.  The capsule aliases live GPU
        memory — a later ``run()`` that reuses the batch driver (same
        n_scenarios and settings) overwrites it in place, one that rebuilds
        the driver frees it.  Clone before a subsequent ``run()`` if a
        snapshot is needed.
        """
        return self._s.v_results_dlpack()

    # --- driver persistence + differentiable path (see
    #     gpusim2grid.differentiable.BatchPowerFlow) ---
    @property
    def fixed_batch_capacity(self) -> bool:
        """bool: use ``batch_size`` verbatim as the driver's chunk capacity (no
        rebalancing over the active count), so with ``batch_size >=
        n_scenarios`` the batch is always one chunk. Default False."""
        return self._s.fixed_batch_capacity

    @fixed_batch_capacity.setter
    def fixed_batch_capacity(self, value: bool) -> None:
        self._s.fixed_batch_capacity = bool(value)

    @property
    def keep_final_jacobian(self) -> bool:
        """bool: refill the batched Jacobian at the converged voltages after
        each chunked run() so solve_JT_batch_dlpack() can use it (a continuous
        run needs nothing kept: the adjoint rebuilds the Jacobians from the
        converged voltages). Default False."""
        return self._s.keep_final_jacobian

    @keep_final_jacobian.setter
    def keep_final_jacobian(self, value: bool) -> None:
        self._s.keep_final_jacobian = bool(value)

    @property
    def run_counter(self) -> int:
        """int: number of run() calls so far."""
        return self._s.run_counter

    @property
    def driver_build_counter(self) -> int:
        """int: number of (cold) batch-driver builds -- allocation + cuDSS
        ANALYSIS. Constant across run() calls that reuse the driver."""
        return self._s.driver_build_counter

    @property
    def source_build_counter(self) -> int:
        """int: number of batch-source builds (cold + warm runs). Constant
        across hot runs (injections / gen_v only)."""
        return self._s.source_build_counter

    @property
    def capacity(self) -> int:
        """int: the live driver's chunk capacity (0 before run())."""
        return self._s.capacity

    @property
    def n_active(self) -> int:
        """int: rows actually solved by the last run()."""
        return self._s.n_active

    @property
    def adjoint_ready(self) -> bool:
        """bool: the batched transposed system has been built (first backward)."""
        return self._s.adjoint_ready

    @property
    def nnz_J(self) -> int:
        return self._s.nnz_J

    @property
    def nnz_Y(self) -> int:
        return self._s.nnz_Y

    @property
    def p_row_of_bus(self) -> NDArray[np.int64]:
        return np.asarray(self._s.p_row_of_bus, dtype=np.int64)

    @property
    def q_row_of_bus(self) -> NDArray[np.int64]:
        return np.asarray(self._s.q_row_of_bus, dtype=np.int64)

    @property
    def theta_col_of_bus(self) -> NDArray[np.int64]:
        return np.asarray(self._s.theta_col_of_bus, dtype=np.int64)

    @property
    def vm_col_of_bus(self) -> NDArray[np.int64]:
        return np.asarray(self._s.vm_col_of_bus, dtype=np.int64)

    @property
    def is_vm_fixed_bus(self) -> BoolArray:
        """(n_bus,) bool: |V| fixed at that bus (pv or slack without a |V| unknown)."""
        return np.asarray(self._s.is_vm_fixed_bus, dtype=bool)

    @property
    def vc_group_of_bus(self) -> IntArray:
        """(n_bus,) int64: VoltageControl group regulating the bus, -1 for none."""
        return np.asarray(self._s.vc_group_of_bus, dtype=np.int64)

    @property
    def vc_v_row_of_group(self) -> NDArray[np.int64]:
        """(n_groups,) int64: J row of each group's bordered voltage equation."""
        return np.asarray(self._s.vc_v_row_of_group, dtype=np.int64)

    @property
    def vc_pinned_v_set(self) -> FloatArray:
        """(n_groups,) float: base v_set of a group holding a member no gen_v
        column can move (SVC / hvdc station), NaN for a free group."""
        vset = np.asarray(self._s.vc_v_set, dtype=np.float64)
        fixed = np.asarray(self._s.vc_group_has_fixed_member, dtype=bool)
        return np.where(fixed, vset, np.nan) if vset.size else vset

    def get_row_stranded_vc_groups(self) -> list[list[int]]:
        """list[list[int]]: per row of the last run(), the stranded VoltageControl groups."""
        return self._s.get_row_stranded_vc_groups()

    def get_active_to_orig(self) -> NDArray[np.int64]:
        """(n_active,) int64: original scenario index of each active slot."""
        return np.asarray(self._s.get_active_to_orig(), dtype=np.int64)

    def j_skeleton(self) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
        """(outer, inner) int32 CSR structure of one Jacobian."""
        outer, inner = self._s.j_skeleton()
        return np.asarray(outer, dtype=np.int32), np.asarray(inner, dtype=np.int32)

    def clear_gen_v(self) -> None:
        """Drop any set_gen_v() override (rows keep the base-case voltage)."""
        self._s.clear_gen_v()

    def set_injections_dlpack(self, capsule: CapsuleType, producer_stream: int = 0) -> None:
        """Device path of set_injections(): a DLPack capsule of a
        (n_scenarios, n_bus) contiguous complex PER-UNIT Sbus tensor on this
        session's device (this build's precision). Consumes the capsule."""
        self._s.set_injections_dlpack(capsule, int(producer_stream))

    def set_gen_v_dlpack(self, capsule: CapsuleType, gen_bus: ArrayLike,
                         producer_stream: int = 0) -> None:
        """Device path of set_gen_v(gen_v, gen_bus): (n_scenarios, n_gen)
        contiguous real tensor of vm_pu on this device. Consumes the capsule."""
        b = np.ascontiguousarray(gen_bus, dtype=np.int32)
        self._s.set_gen_v_dlpack(capsule, b, int(producer_stream))

    def solve_JT_batch_dlpack(self, rhs: CapsuleType, j_values: CapsuleType | None = None,
                              ybus_values: CapsuleType | None = None,
                              v: CapsuleType | None = None,
                              want_gen_v_grad: bool = False,
                              producer_stream: int = 0) -> tuple[CapsuleType, CapsuleType | None]:
        """Batched adjoint solve; see ScenarioSweepSession.solve_JT_batch_dlpack.
        Returns (lambda capsule, gvm capsule or None); clone both."""
        # the binding returns a py::tuple (a bare `tuple` in the generated stub)
        solve = cast("Callable[..., tuple[CapsuleType, CapsuleType | None]]",
                     self._s.solve_JT_batch_dlpack)  # pyright: ignore[reportUnknownMemberType]
        return solve(rhs, j_values, ybus_values, v, bool(want_gen_v_grad), int(producer_stream))

    def j_values_dlpack(self) -> CapsuleType:
        """(capacity, nnz_J) real DLPack capsule aliasing the last chunk's
        Jacobian values (active-slot order)."""
        return self._s.j_values_dlpack()

    def ybus_values_dlpack(self) -> CapsuleType:
        """(capacity, nnz_Y) complex DLPack capsule aliasing the last chunk's
        patched Ybus values (active-slot order)."""
        return self._s.ybus_values_dlpack()

    @property
    def n_scenarios(self) -> int:
        return self._s.n_scenarios

    @property
    def n_bus(self) -> int:
        return self._s.n_bus


# Not in __all__: documented separately as gpusim2grid.ScenarioSweepGPU (see
# docs/api.rst) to avoid duplicate autodoc entries for the same class.
# at the end: gpu_facade imports this package (circular otherwise)
from .gpu_facade import ScenarioSweepGPU as ScenarioSweepGPU  # noqa: E402
