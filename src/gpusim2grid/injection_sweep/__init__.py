# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
gpusim2grid.injection_sweep — Python facade for the batched-injection
power flow sweep.

Re-exports the C++ binding `acpf_nr_gpu_injection` plus a `'string' → enum`
mapping for the linear-solve strategy, mirroring the convention used by
gpusim2grid.contingency_analysis.

Quick start
-----------

.. code-block:: python

    from gpusim2grid.injection_sweep import acpf_nr_gpu_injection

    V_flat, residuals, timings = acpf_nr_gpu_injection(
        Ybus, v_init, Sbus_base,
        slack_ids, slack_weights, pv, pq,
        p_mw,        # (n_scenarios, n_bus) float64 — MW
        q_mvar,      # (n_scenarios, n_bus) float64 — MVAr
        sn_mva,      # system base apparent power
        batch_size=64,
        nb_iter=4,
        strategy='direct_refactor_every',   # or 'direct_iter0_only', etc.
    )

``strategy`` may be passed as either a string (mapped via ``_STRATEGY_MAP``)
or the raw ``ContingencySolverType`` enum value.
"""

from __future__ import annotations

__all__ = [
    "acpf_nr_gpu_injection",
    "run_injection_sweep_gpu",
]

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .._gpusim2grid import (
    ContingencySolverType as _ContingencySolverType,
)
from .._gpusim2grid import (
    InjectionSweepSession as _InjectionSweepSession,
)
from .._gpusim2grid import (
    # returns a py::tuple: a bare `tuple` in the generated stub, typed at the return below
    acpf_nr_gpu_injection as _acpf_nr_gpu_injection,  # pyright: ignore[reportUnknownVariableType]
)

if TYPE_CHECKING:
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
# the reordering-alg string↔enum map, same as _normalize_device).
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

# The facade mixins are imported from here by gpu_facade (re-exported).
from ..contingency_analysis._physical_checks import (
    PhysicalChecksEngineMixin,
)
from ..contingency_analysis._physical_checks import (
    PhysicalChecksFacadeMixin as PhysicalChecksFacadeMixin,
)
from ..contingency_analysis._scheduling import (
    SchedulingEngineMixin,
)
from ..contingency_analysis._scheduling import (
    SchedulingFacadeMixin as SchedulingFacadeMixin,
)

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


def acpf_nr_gpu_injection(
    Ybus: csc_matrix, Vinit: NDArray[np.complex128], Sbus: NDArray[np.complex128],
    slack_ids: NDArray[np.int32], slack_weights: NDArray[np.float64],
    pv: NDArray[np.int32], pq: NDArray[np.int32],
    p_mw: NDArray[np.float64], q_mvar: NDArray[np.float64], sn_mva: float,
    batch_size: int, nb_iter: int,
    max_iter_base: int = 10, tol_base: float = 1e-6,
    strategy: StrategyLike | _ContingencySolverType = 'direct_refactor_every',
    refactor_period: int = 1,
) -> tuple[NDArray[np.complex128], NDArray[np.float64], BatchTimings]:
    """Batched-injection AC PF sweep on GPU.

    Parameters
    ----------
    Ybus : scipy.sparse complex (n_bus, n_bus)
    Vinit : (n_bus,) complex128 — warm-start voltages for the base case.
    Sbus : (n_bus,) complex128 — per-unit injections used for the base-case NR.
    slack_ids, slack_weights, pv, pq : as in run_contingency_analysis_gpu.
    p_mw, q_mvar : (n_scenarios, n_bus) float64, row-major.
        Per-scenario active and reactive power in PHYSICAL units (MW / MVAr).
        Internally divided by ``sn_mva`` to form per-unit complex Sbus.
    sn_mva : float — system base apparent power, used for MW/MVAr → pu.
    batch_size, nb_iter : as in the contingency entry point.
    max_iter_base, tol_base : base-case NR convergence settings.
    strategy : 'direct_refactor_every' | 'direct_iter0_only'
               | 'direct_base_case_factors' | 'direct_refactor_every_n'
               | ContingencySolverType — selects the linear-solve policy.
    refactor_period : int — only used by 'direct_refactor_every_n'.

    Returns
    -------
    (V_results, residuals, timings) tuple, where
        V_results : (n_scenarios * n_bus,) complex128
        residuals : (n_scenarios,) float64
        timings   : BatchTimings (a.k.a. ContingencyTimings)
    """
    strategy_enum = _resolve_strategy(strategy)
    return cast("tuple[NDArray[np.complex128], NDArray[np.float64], BatchTimings]", _acpf_nr_gpu_injection(
        Ybus, Vinit, Sbus,
        slack_ids, slack_weights, pv, pq,
        p_mw, q_mvar, sn_mva,
        batch_size, nb_iter,
        max_iter_base, tol_base,
        strategy_enum, refactor_period,
    ))


# Alias matching the contingency-side naming convention
# (run_contingency_analysis_gpu  ↔  run_injection_sweep_gpu).
run_injection_sweep_gpu = acpf_nr_gpu_injection


def _normalize_device(device: object) -> int:
    """Normalize a device specifier to an int for the C++ ctor."""
    if device is None:
        return -1
    if isinstance(device, int):
        return device
    if device == "cuda":
        return 0
    if isinstance(device, str) and device.startswith("cuda:"):
        return int(device[5:])
    raise ValueError(
        f"Unrecognized device specifier {device!r}. "
        "Expected None, int, 'cuda', or 'cuda:N'.")


class _DeviceBuffer:
    """Handle to GPU-resident data; transfers to host on demand via to_numpy()."""

    def __init__(self, fetch_fn: Callable[[], NDArray[Any]], shape: tuple[int, ...],
                 dtype: str) -> None:
        self._fetch = fetch_fn
        self._shape = shape
        self._dtype = dtype

    def to_numpy(self) -> NDArray[Any]:
        return self._fetch()

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def dtype(self) -> str:
        return self._dtype

    def __repr__(self) -> str:
        return f"DeviceBuffer(shape={self._shape}, dtype={self._dtype!r})"


class _InjectionSweepSolver(  # pyright: ignore[reportUnusedClass]  # used by gpu_facade
        PhysicalChecksEngineMixin[_InjectionSweepSession],
        SchedulingEngineMixin[_InjectionSweepSession]):
    """Stateful GPU batched-injection power flow solver.

    The base-case Newton-Raphson is solved once at construction; subsequent
    ``set_injections()`` + ``run()`` calls reuse that base case (its single-system
    J sparsity, scatter maps, and converged voltages), so a parameter sweep that
    re-runs with different injections — or a different ``batch_size`` / ``nb_iter``
    / ``strategy`` — does not re-solve the base case.

    Parameters
    ----------
    Ybus : scipy.sparse complex (n_bus, n_bus)
    Vinit : (n_bus,) complex128 — base-case warm-start voltages.
    Sbus : (n_bus,) complex128 — per-unit injections for the base-case NR.
    slack_ids, slack_weights, pv, pq : index/weight arrays (as in the contingency solver).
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

        solver = _InjectionSweepSolver(Ybus, Vinit, Sbus,
                                      slack_ids, slack_weights, pv, pq)
        solver.set_injections(p_mw, q_mvar, sn_mva)   # (n_scen, n_bus) MW / MVAr
        solver.run()
        V   = solver.V_results.to_numpy()             # lazy D→H
        res = solver.residuals.to_numpy()
        timings = solver.timings

        # Sweep a second injection set without rebuilding the base case:
        solver.set_injections(p_mw2, q_mvar2, sn_mva)
        solver.strategy = 'direct_iter0_only'
        solver.run()
    """

    _s: _InjectionSweepSession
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
                 presolved_v: bool = False,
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
        # Single source of truth, set once at construction: forwarded to BOTH
        # the base-case solve (this call) AND the batch solver's own members
        # (consumed by run()); see contingency_analysis's identical pattern.
        self._s = _InjectionSweepSession(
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
        self._init_scheduling(scheduling, nb_iter_per_round, tol)

    @classmethod
    def _wrap_session(cls, session: _InjectionSweepSession, max_iter_base: int = 1,
                      tol_base: float = 1e-6, strategy: StrategyLike = 'direct_refactor_every',
                      reordering_alg: ReorderingAlgorithmLike | ReorderingAlg = 'default',
                      matching_alg: MatchingAlgorithmLike | MatchingAlg = 'none',
                      pivot_epsilon_alg: PivotEpsilonAlgorithmLike | PivotEpsilonAlg = 'default',
                      ) -> _InjectionSweepSolver:
        """Wrap an already-constructed C++ InjectionSweepSession (zero-copy
        lightsim2grid bridge). Reuses all wrapper ergonomics.

        reordering_alg/matching_alg/pivot_epsilon_alg here are bookkeeping
        only (what the caller already passed to the C++ builder at
        construction) -- purely so the Python-side property getters report
        the truth; they do NOT re-apply these to the (already-built) session.
        """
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
    def refactor_period(self) -> int:
        return self._s.refactor_period

    @refactor_period.setter
    def refactor_period(self, value: int) -> None:
        self._s.refactor_period = int(value)

    @property
    def used_batch_size(self) -> int:
        return self._s.used_batch_size

    # --- branch data (optional, needed for compute_flows) ---
    def set_branch_data(self, branch_from: IntArray, branch_to: IntArray,
                        yff_eff: ComplexArray, yft_eff: ComplexArray,
                        ytf_eff: ComplexArray, ytt_eff: ComplexArray,
                        bus_vn_kv: FloatArray, sn_mva: float) -> None:
        """Store π-model branch admittances.  Required before compute_flows().

        Parameters match _ContingencyAnalysisSolver.set_branch_data() exactly:
        branch_from, branch_to : (n_branches,) int
        yff_eff, yft_eff, ytf_eff, ytt_eff     : (n_branches,) complex — π-model admittances
        bus_vn_kv              : (n_bus,) float — nominal voltage in kV per bus
        sn_mva                 : float — system base apparent power (MVA)
        """
        # pybind converts any int / complex / real array; the generated stub names FP64's dtypes
        args = (branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff, bus_vn_kv, sn_mva)
        self._s.set_branch_data(*args)  # pyright: ignore[reportArgumentType]

    # --- inputs ---
    def set_injections(self, p_mw: ArrayLike, q_mvar: ArrayLike, sn_mva: float) -> None:
        """Store the (n_scenarios, n_bus) MW / MVAr injection arrays.

        Converted to per-unit complex Sbus on the next ``run()``.  May be
        called repeatedly to sweep different injection sets reusing the base case.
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
        InjectionSweepSession.set_gen_v binding for the full semantics.
        gen_bus: (n_gen,) AC-solver bus id per generator, -1 for a
        disconnected one.
        """
        v = np.ascontiguousarray(gen_v, dtype=np.float64)
        b = np.ascontiguousarray(gen_bus, dtype=np.int32)
        self._s.set_gen_v(v, b)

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

    def v_base_dlpack(self) -> CapsuleType:
        """Zero-copy DLPack capsule of base-case voltages, shape [n_bus].

        Pass to ``torch.from_dlpack()`` or ``jax.dlpack.from_dlpack()`` for a
        zero-copy GPU tensor.  The solver must remain alive while the tensor
        is in use.
        """
        return self._s.v_base_dlpack()

    def v_results_dlpack(self) -> CapsuleType:
        """Zero-copy DLPack capsule of batch voltages, shape [n_scenarios, n_bus].

        Requires ``run()`` to have been called.  The capsule aliases live GPU
        memory — calling ``run()`` again overwrites it in place.  Clone before
        a subsequent ``run()`` if a snapshot is needed.
        """
        return self._s.v_results_dlpack()

    @property
    def n_scenarios(self) -> int:
        return self._s.n_scenarios

    @property
    def is_vm_fixed_bus(self) -> BoolArray:
        """(n_bus,) bool: |V| fixed at that bus (pv or slack without a |V| unknown)."""
        return np.asarray(self._s.is_vm_fixed_bus, dtype=bool)

    @property
    def vc_group_of_bus(self) -> IntArray:
        """(n_bus,) int64: VoltageControl group regulating the bus, -1 for none."""
        return np.asarray(self._s.vc_group_of_bus, dtype=np.int64)

    @property
    def vc_pinned_v_set(self) -> FloatArray:
        """(n_groups,) float: base v_set of a group holding a member no gen_v
        column can move (SVC / hvdc station), NaN for a free group."""
        vset = np.asarray(self._s.vc_v_set, dtype=np.float64)
        fixed = np.asarray(self._s.vc_group_has_fixed_member, dtype=bool)
        return np.where(fixed, vset, np.nan) if vset.size else vset

    @property
    def n_bus(self) -> int:
        return self._s.n_bus


# Not in __all__: documented separately as gpusim2grid.InjectionSweepGPU (see
# docs/api.rst) to avoid duplicate autodoc entries for the same class.
# at the end: gpu_facade imports this package (circular otherwise)
from .gpu_facade import InjectionSweepGPU as InjectionSweepGPU  # noqa: E402
