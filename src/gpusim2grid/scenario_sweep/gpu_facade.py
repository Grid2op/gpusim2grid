# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""GPU row-aligned combined topology + injection sweep, driven directly from
a lightsim2grid grid.

``ScenarioSweepGPU`` reuses the CPU base-case solve and re-solves the network
on the GPU for many (injection, topology) pairs in parallel: row `i` of the
injection matrices is solved together with row `i` of the tripped-branch
lists set via :meth:`ScenarioSweepGPU.set_topology`, independently of every
other row. It is a thin facade over :class:`_ScenarioSweepSolver`.

This mirrors lightsim2grid's own ``ScenarioSweep`` (see the ``BaseBatchSweep``
policy refactor), added as a distinct class rather than folded into
:class:`gpusim2grid.InjectionSweepGPU` or
:class:`gpusim2grid.ContingencyAnalysisGPU` because the usage pattern differs
from both: one injection/topology pair per row, not a shared base case with a
distinct scenario set.

``handle_disconnected_grid`` and ``compute_limit_violations`` are supported
identically to :class:`gpusim2grid.ContingencyAnalysisGPU` -- see that
class's docs for the full semantics. :meth:`ScenarioSweepGPU.set_contingency_gens`
adds lightsim2grid's third contingency axis (per-row generator disconnection,
PV→PQ relabelling without changing the Jacobian pattern).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol, TypeAlias, cast

import numpy as np

from .. import _gpusim2grid as _cpp
from .._ls2g_utils import (
    _validate_precision,
    build_bus_injections,
    conflicting_gen_v_rows,
    extract_branch_data,
    extract_grid_arrays,
    extract_injection_elements,
    grid_from_pandapower,
)
from .._outer_loops import OuterLoopsBackend, _check_outer_loops_args, _resolve_outer_loops_backend
from ..contingency_analysis._scheduling import check_linear_solver_args, positive_int
from ..contingency_analysis._violation_threshold import ViolationThresholdFacadeMixin
from . import (
    LimitViolationsFacadeMixin,
    PhysicalChecksFacadeMixin,
    SchedulingFacadeMixin,
    SlackRedistributionFacadeMixin,
    _check_ir_n_steps,
    _normalize_device,
    _resolve_matching_alg,
    _resolve_pivot_epsilon_alg,
    _resolve_reordering_alg,
    _ScenarioSweepSolver,
)

if TYPE_CHECKING:
    from pandapower.auxiliary import pandapowerNet
    from typing_extensions import CapsuleType

    from .._gpusim2grid import (
        BatchTimings,
        ContingencySolverType,
        MatchingAlg,
        OuterRowResult,
        PivotEpsilonAlg,
        ReorderingAlg,
    )
    from .._ls2g_utils import BranchDataArgs, InjectionElements
    from .._options import CudssTailArg, DiagnosticsArg, OwnLuOptionsArg, OwnLuTailArg
    from .._typing import ArrayLike, BoolArray, ComplexArray, FloatArray, IntArray, IntLike, LSGrid, NDArray
    from ..contingency_analysis._limit_violations import LimitViolation
    from ..contingency_analysis._scheduling import SchedulingArg
    from ..enums import (
        LinearSolverKindLike,
        MatchingAlgorithmLike,
        OuterLoopsBackendLike,
        PivotEpsilonAlgorithmLike,
        PrecisionLike,
        ReferenceSlackLike,
        ReorderingAlgorithmLike,
        StrategyLike,
    )
    from ..injection_sweep import _DeviceBuffer

__all__ = ["ScenarioSweepGPU"]

#: ``grid`` argument of the facade: a solved lightsim2grid grid, or the explicit
#: ``(Ybus, Vinit, Sbus, slack_ids, slack_weights, pv, pq)`` arrays
GridInput: TypeAlias = "LSGrid | tuple[Any, ...] | list[Any]"
#: one kind's per-row branch parameters: (element ids, {parameter name: (n_rows, n_ids) matrix})
_BranchParams: TypeAlias = "tuple[NDArray[np.int32], dict[str, NDArray[Any]]]"
#: one family's per-row slack weights: (unit ids, (n_rows, n_ids) raw weights)
_SlackWeights: TypeAlias = "tuple[NDArray[np.int32], NDArray[np.float64]]"
#: per-row reactive changes (rows, buses, MVAr), see ``_q_delta``
_QDelta: TypeAlias = "tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]"


class _ElementRows(NamedTuple):
    """``set_injections_from_elements``' inputs, kept to re-assemble Sbus."""

    load_p: NDArray[np.float64]
    load_q: NDArray[np.float64]
    gen_p: NDArray[np.float64]


class _NamedElement(Protocol):
    """An element of a lightsim2grid container: what ``_element_ids`` reads."""

    @property
    def name(self) -> str: ...
    @property
    def id(self) -> int: ...


def _have_bridge() -> bool:
    return getattr(_cpp, "have_ls2g_bridge", False)


class ScenarioSweepGPU(PhysicalChecksFacadeMixin[_ScenarioSweepSolver],
                       SlackRedistributionFacadeMixin[_ScenarioSweepSolver],
                       SchedulingFacadeMixin[_ScenarioSweepSolver],
                       LimitViolationsFacadeMixin[_ScenarioSweepSolver],
                       ViolationThresholdFacadeMixin):
    """Batch row-aligned topology + injection sweep on the GPU, seeded from a
    CPU base-case solve.

    By default (``use_bridge=None`` auto-detects the compiled lightsim2grid
    bridge) every scenario is solved on the **same augmented system lightsim2grid
    poses** — distributed slack, HVDC angle-droop, SVC, and remote generator
    voltage control are carried through the Jacobian as Sbus/topology vary.
    When the bridge is unavailable (or ``use_bridge=False``) the Python-array
    fallback solves only the bare ``[pvpq | pq]`` system.

    Parameters
    ----------
    grid : lightsim2grid GridModel / LSGrid, or tuple
        Either the grid whose base case is solved on the CPU, or an explicit
        ``(Ybus, Vinit, Sbus, slack_ids, slack_weights, pv, pq)`` array tuple
        for callers without a lightsim2grid grid. In the latter case,
        ``use_bridge`` must not be True and branch data (needed for
        :meth:`set_topology` and :meth:`compute_flows`) must be supplied via
        :meth:`set_branch_data`.
    init_from_n_powerflow : bool, default True
        Seed each scenario with the CPU-converged base-case voltage V0,
        skipping the GPU base-case NR loop (see :class:`ContingencyAnalysisGPU`).
    precision : {"fp64", "fp32", None}, default "fp64"
        Validated against the compiled extension.
    batch_size : int, default 512
        Rows solved together on the GPU: the chunk size (chunked scheduling) or the number of
        slots (continuous). Mutable (``obj.batch_size = n``, next :meth:`compute`).
    nb_iter : int, default 4
        Newton-Raphson iterations per scenario in the batch phase. Mutable.
    max_iter_base, tol_base : int, float
        Base-case CPU solve / GPU fallback settings.
    device : None | int | "cuda" | "cuda:N"
        Target CUDA device.
    reordering_alg, matching_alg, pivot_epsilon_alg : str, optional
        cuDSS config choices, applied ONCE at construction to BOTH the
        base-case solve AND the batch solver used by :meth:`compute` --
        single source of truth. ``None`` (default) leaves each at the
        session's own default. See :class:`InjectionSweepGPU` for the full
        description of each knob (identical semantics here).
    ir_n_steps : int, default 0
        cuDSS ``CUDSS_CONFIG_IR_N_STEPS``: steps of iterative refinement after
        each linear solve, base case and batch (forward and adjoint). ``0``
        (default) solves without refinement. Static pivoting can leave the
        Jacobian's factors a little inexact, which Newton usually absorbs.
        **With** ``outer_loops=True`` **use 1**: each inner solve must stop at
        the iteration lightsim2grid's does, and a hard one (e.g. after
        TransformerVoltageControl releases a held remote voltage controller)
        can diverge without refinement where lightsim2grid's KLU converges.
        One step costs one more residual and solve per Newton iteration. With
        ``linear_solver='own_lu'`` only the matrices whose factorization clamped
        a pivot are refined (the others' factors are their own matrix's), and
        nothing when none was (``linear_solver_options={'refine': 'all'}``: every one). Mutable:
        takes effect on the next :meth:`compute` (the base case keeps the
        construction value).
    linear_solver : {'cudss', 'own_lu'} or None, default None ('cudss')
        Who factorizes and solves the batch Jacobians (forward, continuous tail,
        adjoint); ``'own_lu'`` is the batched LU of our own, its order chosen on
        the host from ``reordering_alg`` (lightsim2grid's constrained order by
        default). See :attr:`linear_solver`; mutable, next run.
    linear_solver_options : OwnLuOptions, dict or None, default None
        Options of ``linear_solver='own_lu'`` (own LU top, its low-rank first
        steps, the pivot clamp, ...); a field not given falls back to its
        ``GPUSIM2GRID_*`` variable. See :attr:`linear_solver_options`;
        mutable, next run. :meth:`effective_options` reports what each run used.
    diagnostics : Diagnostics, dict or None, default None
        The diagnostics that cost something (pivot counts, profiles, the
        low-rank residual check, the J dump); a field not given falls back to
        its ``GPUSIM2GRID_*`` variable. See :attr:`diagnostics`; mutable, next
        run. :meth:`diagnostic_data` gives what each run measured.
    cudss_tail : CudssTailOptions, dict or None, default None
        The continuous tail with ``linear_solver='cudss'``: whole groups of
        ``group_size`` slots (15), once the live rows fit in ``nb_groups``
        groups (``floor((slots / 2) / group_size)``). See :attr:`cudss_tail`;
        mutable, next run.
    own_lu_tail : OwnLuTailOptions, dict or None, default None
        The continuous tail with ``linear_solver='own_lu'``: the batch starts
        decreasing once ``decrease_start_free_slots`` slots are free (1), then
        by ``decrease_step_size`` slots (1). See :attr:`own_lu_tail`; mutable,
        next run.
    debug_base_case : bool, default False
        Opt-in diagnostic; see :class:`InjectionSweepGPU`.
    scaling_max_voltage_change, max_dVa, max_dVm : bool/float or None
        NR step-scaling; see :class:`InjectionSweepGPU`.
    use_distributed_slack : bool, default True
        Selects which of the two slack formulations the GPU solves; see
        :class:`InjectionSweepGPU`.
    scheduling, nb_iter_per_round, tol
        Batch scheduling (chunked / continuous) and the convergence tolerance
        of a row; see :class:`ContingencyAnalysisGPU`. A continuous run always
        rebuilds its batch driver; its batched adjoint rebuilds each row's
        Jacobian from the converged voltages (``keep_final_jacobian`` is not
        needed there). ``None`` (default): ``"chunked"``, or ``"continuous"``
        with ``outer_loops``, which supports only ``"continuous"`` and
        ``nb_iter_per_round=1`` (by design, see ``outer_loops``).
    outer_loops : bool, default False
        Run the grid's own outer loops on every row: lightsim2grid's
        ``NROuter_*`` algorithm (``grid.change_algorithm("NROuter_KLU")``, the
        grid solved with it) and its loops -- DistributedSlack,
        AcHvdcAcEmulationLimits, VoltageMonitoring, ReactiveLimits -- with
        their parameters and the driver's (``max_outer_iterations``, the
        robust mode, the realistic voltage band). The rows are solved on the
        GPU by its single-slack inner Newton -- or, for a grid solved with an
        ``NROuterDist_*`` algorithm, by its distributed-slack one: the Newton
        shares the slack on the units DistributedSlack takes, by weights each
        solve sets, and the loop only caps (parks) the units that sharing
        pushes past a limit, as lightsim2grid; their loops decide on the host
        after each converged inner solve, and a row their loops change is
        re-solved in place from its voltages; ``nb_iter`` is the budget of
        each inner solve (pass ``ir_n_steps=1``, see there). Each row starts from
        the grid's voltages (its generator buses at their set-points) and the
        grid's controls, as a lightsim2grid batch without
        ``init_from_n_powerflow`` -- or, with ``init_from_n_powerflow=True``
        (the default), from where the grid's own solve left its loops, as
        lightsim2grid's batch with it: the grid's voltages as they are, the
        buses its loops froze (frozen again at each row's own limit), the
        SVCs switched on, the hvdc regimes, the targets they moved (but where
        the row sets its own: :meth:`set_injections_from_elements` sets every
        generator's). The loops read the rows' generator targets from
        :meth:`set_injections_from_elements`; with the per-bus
        :meth:`set_injections` they start from the grid's (DistributedSlack's
        units, the capability curves ReactiveLimits reads), whatever the rows'
        Sbus carries. A row's masked buses
        (``handle_disconnected_grid``), the generators it disconnects
        (:meth:`set_contingency_gens`, which may only release a bus the loops
        reserved -- ReactiveLimits reserves every bus its own machines hold) and
        its voltage set-points (:meth:`set_gen_v`) are seen by its loops as
        lightsim2grid's batch shows them. With ``redistribute_slack``, the
        DistributedSlack loop shares what a row loses before its first solve, as
        lightsim2grid's batch does. Gradients: through
        :class:`gpusim2grid.differentiable.BatchPowerFlow` (``outer_loops=True``),
        lightsim2grid's -- each row's last inner solve, its loops' decisions held.
        Not supported yet: ``compute_physical_violations``. See :meth:`get_outer_results`.
        Requires ``scheduling="continuous"`` (the default with it) and
        ``nb_iter_per_round=1``, by design -- neither ``"chunked"`` nor another
        ``nb_iter_per_round`` is supported, nor planned to be: a row the loops
        change is re-solved in its own slot while the others go on, which a
        chunk (every row the same ``nb_iter`` iterations) cannot do, and each
        inner solve must stop at the iteration lightsim2grid's does, so that
        the loops decide on the same state.
    keep_outer_trace : bool, default False
        With ``outer_loops``: keep each row's decision trace
        (``get_outer_results()[i].decisions``, lightsim2grid's
        ``OuterLoopStats.decisions``).
    outer_loops_backend : OuterLoopsBackend or {"host", "device"}, default OuterLoopsBackend.HOST
        Where the outer loops run with ``outer_loops=True`` (docs/outer_loops_on_device.md):
        ``"host"`` is lightsim2grid's loops ported on the host, ``"device"`` CUDA kernels. A grid
        whose loops use a feature ``"device"`` does not implement yet (see
        :func:`gpusim2grid.outer_device_census`) raises ``NotImplementedError`` at construction,
        for the whole batch. Construction-time only.
    violation_threshold : float in ``]0, 1]``, default 1.0
        lightsim2grid's knob of the same name and semantics: every checked limit moves towards a
        healthy anchor, ``t * limit + (1 - t) * anchor`` (0 for currents, the bus nominal voltage
        clamped into ``[vmin, vmax]`` for voltages); records keep the configured limit.
    violation_tol, violation_rel_tol, violation_capacity : float, float, int
        The DIVERGENCE residual (default 1e-6), the relative margin past a limit (1e-9) and the
        records kept per row and type (16), as the attributes of the same names. Mutable, as
        ``violation_threshold``.

    Examples
    --------
    >>> grid = init_from_pandapower(net)
    >>> grid.ac_pf(Vinit, max_iter=10, tol=1e-8)
    >>> sweep = ScenarioSweepGPU(grid, nb_iter=4)
    >>> sweep.set_injections_from_elements(load_p, load_q, gen_p)
    ...                                 # (n_scen, n_load) / (n_scen, n_gen)
    >>> sweep.set_topology([[3], [], [3, 40]])  # one branch-id list per row
    >>> sweep.set_gen_v(gen_v)                  # optional: (n_scen, n_gen) vm_pu
    >>> sweep.set_contingency_gens(gen_off)     # optional: (n_scen, n_gen) bool
    >>> V_batch = sweep.compute()      # DLPack (n_scen, n_bus)
    >>> residuals = sweep.last_residuals()
    >>> disconnected = sweep.get_disconnected()      # which rows were skipped

    The per-bus injection form is still available for callers that already
    assembled Sbus themselves, in AC-solver bus numbering:

    >>> sweep.set_injections(p_mw, q_mvar, sn_mva)   # (n_scen, n_bus)

    ``set_topology`` is optional: a row never covered defaults to "no
    branches tripped" (a plain injection sweep for that row).

    Explicit-array path (no lightsim2grid grid available):

    >>> sweep = ScenarioSweepGPU(
    ...     (Ybus, Vinit, Sbus, slack_ids, slack_weights, pv, pq), nb_iter=4)
    >>> sweep.set_branch_data(branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff, bus_vn_kv, sn_mva)
    >>> sweep.set_injections(p_mw, q_mvar, sn_mva)
    >>> sweep.set_topology([[3], [], [3, 40]])
    >>> V_batch = sweep.compute()
    """

    _inner: _ScenarioSweepSolver
    _outer_loops: bool
    _outer_loops_backend: OuterLoopsBackend
    _grid: LSGrid | None
    _n_branches: int
    _branch_data_args: BranchDataArgs
    _elements: InjectionElements | None
    _init_from_n_powerflow: bool
    _last_residuals: _DeviceBuffer | None
    _pending_elements: _ElementRows | None
    _gen_off: BoolArray | None
    _load_off: BoolArray | None
    _q_delta: _QDelta | None
    _gen_v: NDArray[np.float64] | None
    _skip_rows_stale: bool
    _n_injection_rows: int | None
    _line_params: _BranchParams | None
    _trafo_params: _BranchParams | None
    _gen_slack_w: _SlackWeights | None
    _sto_slack_w: _SlackWeights | None

    def __init__(self, grid: GridInput, *, init_from_n_powerflow: bool = True,
                 precision: PrecisionLike | None = "fp64",
                 batch_size: IntLike = 512,
                 nb_iter: int = 4, max_iter_base: int = 10, tol_base: float = 1e-8,
                 device: int | str | None = None,
                 use_bridge: bool | None = None, handle_disconnected_grid: bool = False,
                 compute_limit_violations: bool = False,
                 reordering_alg: ReorderingAlgorithmLike | ReorderingAlg | None = None,
                 matching_alg: MatchingAlgorithmLike | MatchingAlg | None = None,
                 pivot_epsilon_alg: PivotEpsilonAlgorithmLike | PivotEpsilonAlg | None = None,
                 ir_n_steps: IntLike = 0,
                 linear_solver: LinearSolverKindLike | None = None,
                 linear_solver_options: OwnLuOptionsArg = None,
                 diagnostics: DiagnosticsArg = None,
                 cudss_tail: CudssTailArg = None,
                 own_lu_tail: OwnLuTailArg = None,
                 debug_base_case: bool = False,
                 scaling_max_voltage_change: bool | None = None, max_dVa: float | None = None,
                 max_dVm: float | None = None,
                 use_distributed_slack: bool = True,
                 compute_physical_violations: bool = False, redistribute_slack: bool = False,
                 reference_slack: ReferenceSlackLike = "auto",
                 scheduling: SchedulingArg | None = None, nb_iter_per_round: int = 1,
                 tol: float | None = None, outer_loops: bool = False,
                 keep_outer_trace: bool = False, violation_threshold: float = 1.0,
                 violation_tol: float = 1e-6, violation_rel_tol: float = 1e-9,
                 violation_capacity: IntLike = 16,
                 outer_loops_backend: OuterLoopsBackendLike = OuterLoopsBackend.HOST,
                 ) -> None:
        _validate_precision(precision)
        batch_size = positive_int("batch_size", batch_size)
        self._init_violation_threshold(violation_threshold)
        check_linear_solver_args(linear_solver, reordering_alg, matching_alg)
        self._outer_loops = bool(outer_loops)
        if scheduling is None:
            scheduling = "continuous" if self._outer_loops else "chunked"
        if self._outer_loops:
            _check_outer_loops_args(grid, use_bridge, scheduling, nb_iter_per_round,
                                    compute_physical_violations=compute_physical_violations)
        self._outer_loops_backend = _resolve_outer_loops_backend(outer_loops_backend, self._outer_loops)

        _reordering_alg = 'default' if reordering_alg is None else reordering_alg
        _matching_alg = 'none' if matching_alg is None else matching_alg
        _pivot_epsilon_alg = 'default' if pivot_epsilon_alg is None else pivot_epsilon_alg
        _ir_n_steps = _check_ir_n_steps(ir_n_steps)

        if isinstance(grid, (tuple, list)):
            # Explicit-array mode: no grid to seed/extract branch data from.
            if use_bridge:
                raise ValueError(
                    "use_bridge=True requires `grid` to be a lightsim2grid "
                    "grid object, not an explicit-array tuple.")
            self._grid = None
            Ybus, Vinit, Sbus, slack_ids, slack_weights, pv, pq = grid
            self._inner = _ScenarioSweepSolver(
                Ybus, Vinit, Sbus, slack_ids, slack_weights, pv, pq,
                batch_size=batch_size, nb_iter=nb_iter,
                max_iter_base=max_iter_base, tol_base=tol_base, device=device,
                presolved_v=bool(init_from_n_powerflow),
                reordering_alg=_reordering_alg, matching_alg=_matching_alg,
                pivot_epsilon_alg=_pivot_epsilon_alg,
                ir_n_steps=_ir_n_steps,
                debug_base_case=bool(debug_base_case),
                scaling_max_voltage_change=bool(scaling_max_voltage_change),
                max_dVa=0.5 if max_dVa is None else float(max_dVa),
                max_dVm=0.1 if max_dVm is None else float(max_dVm))
            # No grid to auto-extract branch/limit data from: call
            # set_branch_data() manually before set_topology()/compute_flows()
            # (and set_limits() before run() when compute_limit_violations
            # is wanted).
            self._n_branches = 0
            self._inner.compute_limit_violations = bool(compute_limit_violations)
        else:
            # Retained for set_limits_from_grid()/converged_n()/get_violations_n(),
            # which need to read the grid's own (bus/branch limit, base-case V)
            # state after construction.
            self._grid = grid

            if use_bridge is None:
                use_bridge = _have_bridge()

            if self._outer_loops:
                # The grid's own outer loops (lightsim2grid's NROuter_*): the session
                # poses its inner Newton's system, the model decides on every row --
                # see ls2g_bridge.cpp:make_ss_outer_session_from_lsgrid.
                session = _cpp._make_ss_outer_session_from_lsgrid(
                    grid, batch_size, int(nb_iter), _normalize_device(device),
                    bool(compute_limit_violations),
                    reordering_alg=_resolve_reordering_alg(_reordering_alg),
                    matching_alg=_resolve_matching_alg(_matching_alg),
                    pivot_epsilon_alg=_resolve_pivot_epsilon_alg(_pivot_epsilon_alg),
                    ir_n_steps=_ir_n_steps,
                    keep_trace=bool(keep_outer_trace),
                    resume_from_n=bool(init_from_n_powerflow),
                    # None => the grid's own step scaling, as without the outer loops
                    scaling_max_voltage_change_override=(
                        -1 if scaling_max_voltage_change is None
                        else int(bool(scaling_max_voltage_change))),
                    max_dVa_override=-1.0 if max_dVa is None else float(max_dVa),
                    max_dVm_override=-1.0 if max_dVm is None else float(max_dVm),
                    outer_backend=self._outer_loops_backend.value)
                self._inner = _ScenarioSweepSolver._wrap_session(
                    session, max_iter_base=max_iter_base, tol_base=tol_base,
                    reordering_alg=_reordering_alg, matching_alg=_matching_alg,
                    pivot_epsilon_alg=_pivot_epsilon_alg)
                self._n_branches = self._inner._s.n_branches
            elif use_bridge:
                # Branch data is always set -- set_topology() needs it, not
                # just compute_flows() -- see ls2g_bridge.cpp:make_ss_session_from_lsgrid.
                # When compute_limit_violations is True, the bridge also pulls
                # bus/branch limits off the grid and enables the fused check.
                session = _cpp._make_ss_session_from_lsgrid(
                    grid, bool(init_from_n_powerflow), batch_size, int(nb_iter),
                    int(max_iter_base), float(tol_base), _normalize_device(device),
                    bool(compute_limit_violations),
                    reordering_alg=_resolve_reordering_alg(_reordering_alg),
                    matching_alg=_resolve_matching_alg(_matching_alg),
                    pivot_epsilon_alg=_resolve_pivot_epsilon_alg(_pivot_epsilon_alg),
                    ir_n_steps=_ir_n_steps,
                    debug_base_case=bool(debug_base_case),
                    scaling_max_voltage_change_override=(
                        -1 if scaling_max_voltage_change is None
                        else int(bool(scaling_max_voltage_change))),
                    max_dVa_override=-1.0 if max_dVa is None else float(max_dVa),
                    max_dVm_override=-1.0 if max_dVm is None else float(max_dVm),
                    use_distributed_slack=bool(use_distributed_slack))
                self._inner = _ScenarioSweepSolver._wrap_session(
                    session, max_iter_base=max_iter_base, tol_base=tol_base,
                    reordering_alg=_reordering_alg, matching_alg=_matching_alg,
                    pivot_epsilon_alg=_pivot_epsilon_alg)
                self._n_branches = self._inner._s.n_branches
            else:
                d = extract_grid_arrays(grid, max_iter=max_iter_base, tol=tol_base)
                vinit = d["v_converged"] if init_from_n_powerflow else d["v_init"]

                self._inner = _ScenarioSweepSolver(
                    d["Ybus"], vinit, d["Sbus"],
                    d["slack"], d["slack_weights"], d["pv"], d["pq"],
                    batch_size=batch_size, nb_iter=nb_iter,
                    max_iter_base=max_iter_base, tol_base=tol_base, device=device,
                    presolved_v=init_from_n_powerflow,
                    reordering_alg=_reordering_alg, matching_alg=_matching_alg,
                    pivot_epsilon_alg=_pivot_epsilon_alg,
                    ir_n_steps=_ir_n_steps,
                    debug_base_case=bool(debug_base_case),
                    scaling_max_voltage_change=bool(scaling_max_voltage_change),
                    max_dVa=0.5 if max_dVa is None else float(max_dVa),
                    max_dVm=0.1 if max_dVm is None else float(max_dVm))

                # Branch admittances come straight from lightsim2grid (never
                # recomputed) so branch-removal topology becomes exact Ybus
                # patches -- always extracted, set_topology() needs it.
                branch_args, _, _ = extract_branch_data(grid)
                self._inner.set_branch_data(*branch_args)
                self._n_branches = len(branch_args[0])

                # The array-based (non-bridge) path has no C++-side grid
                # access, so compute_limit_violations is enabled here in
                # Python instead of inside the C++ bridge call above.
                if compute_limit_violations:
                    self.set_limits_from_grid()
                    self._inner.compute_limit_violations = True

        # Solve the largest connected component of a split grid (masking the
        # rest as NaN) instead of skipping such scenarios. Works on both the
        # bridge and the array path (mutable property on the underlying
        # session).
        self._inner.handle_disconnected_grid = bool(handle_disconnected_grid)

        # Snapshot the load/gen -> solver-bus wiring so set_injections_from_
        # elements() can assemble Sbus itself -- see InjectionSweepGPU's
        # identical rationale.
        if isinstance(grid, (tuple, list)):
            self._elements = None   # no loads/generators to read
        else:
            self._elements = extract_injection_elements(grid, self._inner.n_bus)

        self._init_from_n_powerflow = bool(init_from_n_powerflow)
        self._last_residuals = None

        # Post-solve physical checks -- see PhysicalChecksFacadeMixin.
        # Batch scheduling (chunked / continuous), see SchedulingEngineMixin.
        # Who factorizes / solves the batch Jacobians, see
        # SchedulingFacadeMixin.linear_solver (the base case stays on cuDSS).
        self._inner.linear_solver = linear_solver
        self._inner.linear_solver_options = linear_solver_options
        self._inner.diagnostics = diagnostics
        self._inner.cudss_tail = cudss_tail
        self._inner.own_lu_tail = own_lu_tail
        self._inner._init_scheduling(scheduling, nb_iter_per_round, tol)
        self.violation_tol = violation_tol
        self.violation_rel_tol = violation_rel_tol
        self.violation_capacity = int(violation_capacity)

        self._apply_physical_checks_kwargs(compute_physical_violations)

        # set_injections_from_elements() inputs, kept so a later
        # set_contingency_gens() (or vice versa) can re-assemble Sbus with the
        # disconnected generators taken out, whatever the call order.
        self._pending_elements = None
        self._gen_off = None
        self._load_off = None   # set_contingency_loads(), applied the same way
        # per-row (rows, buses, MVAr) reactive changes added on top of the
        # assembled injections -- private, set by ContingencyAnalysisGPU's
        # reactive_limits_outer_loop second pass (None = none)
        self._q_delta = None
        # set_gen_v() input, kept so a later set_contingency_gens() (or vice
        # versa) can re-derive which rows ask one bus for two different |V|.
        self._gen_v = None
        # The skip mask those rows give could not be pushed yet (its row count
        # differed from the injections'): compute() re-derives it. The row
        # count of the last set_injections*() (None: none yet) -- the
        # session's own n_scenarios is the live driver's until the next run.
        self._skip_rows_stale = False
        self._n_injection_rows = None
        # set_line_parameters / set_trafo_parameters inputs ((ids, matrices) or None): the
        # session takes both at once (_push_branch_params)
        self._line_params = None
        self._trafo_params = None
        # set_gen_slack_weights / set_storage_slack_weights inputs ((ids, weights) or None)
        self._gen_slack_w = None
        self._sto_slack_w = None

        # OLF-style bounded slack redistribution of what a row loses, and the
        # reference slack the fewest rows strand -- see
        # SlackRedistributionFacadeMixin.
        if redistribute_slack:
            self.redistribute_slack = True
        self.reference_slack = reference_slack

    # ------------------------------------------------------------ outer loops
    @property
    def outer_loops_backend(self) -> OuterLoopsBackend:
        """str: where the outer loops run, ``"host"`` or ``"device"`` (construction-time only)."""
        return self._outer_loops_backend

    @property
    def outer_loops(self) -> bool:
        """bool: whether the grid's own outer loops (lightsim2grid's NROuter_* / NROuterDist_*:
        DistributedSlack, AcHvdcAcEmulationLimits, VoltageMonitoring,
        ReactiveLimits) run on every row (construction-time only)."""
        return self._outer_loops

    def get_outer_results(self) -> list[OuterRowResult]:
        """Per row, the outcome of its outer loops after the last
        :meth:`compute` -- lightsim2grid's ``OuterRowResult``: ``status``
        (0 STABLE, 1 UNSTABLE, 2 FAILED), ``unrealistic_state``,
        ``failed_loop``, ``nb_outer_iterations``, ``nb_nr_iterations`` and what
        the loops moved, as ``(id, value)`` pairs (``gen_target_p``,
        ``storage_target_p``, ``hvdc_regime``). Needs
        ``outer_loops=True``. A row's :class:`RowStatus` (:meth:`get_row_status`)
        says the same in one value: CONVERGED, OUTER_FAILED, OUTER_UNSTABLE,
        UNREALISTIC, or MAX_ITER / DIVERGED for its last inner solve."""
        if not self._outer_loops:
            raise RuntimeError("get_outer_results() needs outer_loops=True")
        return self._inner._s.get_outer_results()

    # ------------------------------------------------------------------ spec
    def set_branch_data(self, branch_from: IntArray, branch_to: IntArray,
                        yff_eff: ComplexArray, yft_eff: ComplexArray,
                        ytf_eff: ComplexArray, ytt_eff: ComplexArray,
                        bus_vn_kv: FloatArray, sn_mva: float) -> None:
        """Store π-model branch admittances (explicit-array mode only).

        Grid mode extracts this automatically; only needed when ``grid`` was
        an explicit-array tuple. Required before :meth:`set_topology` and
        :meth:`compute_flows`.
        """
        self._inner.set_branch_data(branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff,
                                    bus_vn_kv, sn_mva)
        self._n_branches = len(branch_from)
        # kept for what needs them without a grid (violation_threshold's voltage anchor)
        self._branch_data_args = (branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff,
                                  bus_vn_kv, sn_mva)

    def set_injections(self, p_mw: ArrayLike, q_mvar: ArrayLike, sn_mva: float) -> None:
        """Store the (n_scenarios, n_bus) MW / MVAr injection arrays.

        ``p_mw``/``q_mvar`` are *net per-bus* injections in **AC-solver** bus
        numbering.  Prefer :meth:`set_injections_from_elements` when ``grid``
        is a lightsim2grid grid — it takes per-element data and does this
        assembly for you.

        With :meth:`set_contingency_gens`, a caller assembling Sbus itself
        must ALSO have removed each disconnected generator's own injection
        from these arrays (its P, and its target Q when it does not regulate
        voltage): the generator mask then only flips the bus PV→PQ and
        re-weights the slack. :meth:`set_injections_from_elements` does the
        removal for you.
        """
        self._pending_elements = None
        self._inner.set_injections(p_mw, q_mvar, sn_mva)
        self._n_injection_rows = int(np.shape(p_mw)[0])
        self._skip_rows_stale = self._gen_v is not None
        # per-bus injections carry no per-generator set-point: the slack
        # active-power check and the redistribute_slack pre-pass fall back to
        # the grid's own targets
        self._gen_p_rows = None
        self._push_gen_p_targets()
        self._inner._s.set_gen_p_rows(np.zeros((0, 0), dtype=np.float64))

    def set_injections_from_elements(self, load_p: ArrayLike, load_q: ArrayLike,
                                     gen_p: ArrayLike) -> None:
        """Store per-element injections, mirroring lightsim2grid's own batch API.

        Same inputs as lightsim2grid's ``TimeSeries.compute_Vs`` /
        :meth:`InjectionSweepGPU.set_injections_from_elements`: one row per
        step (scenario), one column per element. See that method's docstring
        for the full semantics (constant term, disconnected-element handling,
        the "snapshotted at construction" caveat). A generator disconnected by
        :meth:`set_contingency_gens` has its injection taken out of that row
        automatically, whichever of the two is called first.
        """
        if self._elements is None:
            raise RuntimeError(
                "set_injections_from_elements() needs a lightsim2grid grid; "
                "explicit-array (tuple) mode has no loads/generators to read. "
                "Use set_injections(p_mw, q_mvar, sn_mva) instead.")
        self._pending_elements = _ElementRows(
            np.asarray(load_p, dtype=np.float64),
            np.asarray(load_q, dtype=np.float64),
            np.asarray(gen_p, dtype=np.float64))
        self._assemble_injections(self._pending_elements)

    def _assemble_injections(self, pending: _ElementRows) -> None:
        """Sbus of ``pending`` (``self._pending_elements``) handed to the session."""
        # set whenever _pending_elements is (set_injections_from_elements needs a grid)
        elements = cast("InjectionElements", self._elements)
        load_p, load_q, gen_p = pending
        gen_off = self._gen_off
        if gen_off is not None and gen_off.shape[0] != gen_p.shape[0]:
            # Row counts disagree: leave the check to the C++ session at
            # compute() (same rule as set_topology), assemble without the mask.
            gen_off = None
        load_off = self._load_off
        if load_off is not None and load_off.shape[0] != load_p.shape[0]:
            load_off = None   # (same rule as gen_off above)
        p_mw, q_mvar = build_bus_injections(elements,
                                            load_p, load_q, gen_p,
                                            gen_off=gen_off, load_off=load_off)
        if self._inner._s.has_more_trips:
            # what the rows' static generators, storage units, SVCs and hvdc stations stamped
            dp, dq = self._inner._s.more_trips_injection_delta()
            if dp.shape[0] == p_mw.shape[0]:   # (else the C++ session refuses it at compute())
                p_mw = p_mw + dp
                q_mvar = q_mvar + dq
        if self._q_delta is not None:
            # ContingencyAnalysisGPU's reactive_limits_outer_loop second pass:
            # (row, bus, MVAr) changes of the switched / released machines
            rows, buses, dq = self._q_delta
            np.add.at(q_mvar, (rows, buses), dq)
        self._inner.set_injections(p_mw, q_mvar, elements.sn_mva)
        self._n_injection_rows = int(p_mw.shape[0])
        self._skip_rows_stale = self._gen_v is not None
        # the slack active-power check needs each row's own generator
        # set-points (see PhysicalChecksFacadeMixin._push_gen_p_targets)
        self._gen_p_rows = gen_p
        self._push_gen_p_targets()
        # ... and so does the redistribute_slack pre-pass (what a row
        # disconnects, where a participant starts from)
        self._inner._s.set_gen_p_rows(np.ascontiguousarray(gen_p, dtype=np.float64))

    def set_contingency_gens(self, mask: ArrayLike) -> None:
        """Per-row generator contingency mask, shape ``(n_scenarios, n_gen)``,
        dtype bool. ``True`` means "disconnect this generator for this row".

        Mirrors lightsim2grid's ``ScenarioSweep.set_contingency_gens``. Unlike
        :meth:`set_topology` this does not edit the admittance matrix -- a
        generator carries no admittance. It removes the generator's active
        power (and, if it does not regulate voltage, its reactive setpoint)
        from that row's injection, re-weights the distributed slack without
        it, and -- when the **last** generator regulating its own bus is taken
        out -- turns that bus from PV to PQ for the row, so its voltage
        magnitude is solved for instead of held at the setpoint. The lost MW
        is picked up by the slack; express a redispatch through
        :meth:`set_injections_from_elements` instead.

        The PV/PQ relabelling costs no per-row symbolic factorization: every
        bus that can flip is given a voltage-magnitude unknown and a reactive
        equation once, so the Jacobian's sparsity is the union over all rows,
        and each row merely identity-pins the equation of the buses that are
        still PV. That set is derived from the mask automatically: the next
        :meth:`compute` rebuilds the session's base state (one base-case setup
        + cuDSS analysis, tens of ms) whenever it changes -- growing or
        shrinking, so an all-False mask is bit-identical to no mask -- and
        reuses it otherwise. :attr:`dim_J` / :attr:`reserved_switchable_buses`
        show the current structure.

        A controller of a voltage-control group (a generator regulating a
        remote bus, or one whose bus a group holds) leaves its group on that
        row, the regulated bus going free when nobody is left. Such a row is
        reported BATCH_UNSUPPORTED (see :meth:`get_batch_unsupported_reasons`)
        with ``compute_physical_violations`` or ``keep_final_jacobian``, when
        the generator is held at a reactive limit (lightsim2grid's held
        regulators), or when it takes out every controller of a group
        regulating a slack bus. Raises in explicit-array (tuple) mode (no
        generator data).
        """
        if self._elements is None:
            raise RuntimeError(
                "set_contingency_gens() needs a lightsim2grid grid; "
                "explicit-array (tuple) mode has no generators to read.")
        mask_arr = np.asarray(mask)
        if mask_arr.ndim != 2:
            raise ValueError(
                f"'mask' must be 2-D (n_scenarios, n_gen), got shape {mask_arr.shape}.")
        if mask_arr.shape[1] != self._elements.n_gen:
            raise ValueError(
                f"The number of generators on the grid ({self._elements.n_gen}) "
                f"differs from the number of columns of the mask ({mask_arr.shape[1]}).")
        gen_off = np.ascontiguousarray(mask_arr, dtype=bool)
        self._inner.set_contingency_gens(gen_off)
        self._gen_off = gen_off
        if self._pending_elements is not None:
            self._assemble_injections(self._pending_elements)
        if self._gen_v is not None:
            self._push_gen_v()      # the off columns changed
        self._update_skipped_rows()

    @property
    def dim_J(self) -> int:
        """Augmented Jacobian dimension of the current base state. Grows by
        one per bus reserved for :meth:`set_contingency_gens` (see there)."""
        return self._inner.dim_J

    @property
    def reserved_switchable_buses(self) -> NDArray[np.int64]:
        """(k,) int ndarray: sorted AC-solver bus ids currently owning a
        reserved Vm column + Q equation for generator contingencies (empty
        unless :meth:`compute` derived some from the mask)."""
        return self._inner.get_reserved_buses()

    def set_gen_v(self, gen_v: ArrayLike) -> None:
        """Store per-scenario generator target voltage magnitude (vm_pu, NOT kV).

        Mirrors lightsim2grid's ``modify_gen_v``: unlike
        :meth:`set_injections_from_elements`, this does NOT feed Sbus at
        all. A column acts on the bus its generator REGULATES
        (``regulated_bus_id``): a PV/slack bus's magnitude is never part of
        Newton-Raphson's unknown vector, so there ``|V|`` is re-seeded right
        before that scenario's solve (keeping the angle) and stays put; a bus
        regulated by a VoltageControl group (a remote regulator) keeps its
        ``|V|`` unknown, and the value becomes that group's set-point in its
        bordered voltage equation for the row.

        Parameters
        ----------
        gen_v : (n_scenarios, n_gens) — target vm_pu per generator,
            row-aligned with :meth:`set_injections_from_elements` /
            :meth:`set_injections` / :meth:`set_topology`. NaN leaves that
            (scenario, generator) untouched. A disconnected, non-regulating
            (``voltage_regulator_on`` False, even when co-located with a
            regulating one) or treated-as-off generator's column is ignored,
            mirroring lightsim2grid's own ``set_vm`` skips
            (``InjectionElements.gen_v_bus``). Left unset entirely
            (the default), every scenario keeps the grid's own base-case
            voltage.

        A row asking one bus for two different magnitudes (two connected
        generators regulating that bus, both applied, set-points further
        apart than
        ``gpusim2grid._ls2g_utils.GEN_V_CONFLICT_TOL``, or one differing from
        the set-point of an SVC / hvdc station in the same control group) is
        infeasible -- |V|
        at a bus is unique -- and is reported as NOT SIMULATED (NaN voltage /
        residual, :meth:`get_disconnected` = 1, a ``GRID``/``NOT_SIMULATED``
        violation) rather than letting the last column silently win the way
        lightsim2grid's own ``set_vm`` does. A generator taken out by
        :meth:`set_contingency_gens` (or a NaN entry) does not take part.

        Notes
        -----
        The generator -> bus wiring is snapshotted at construction, like
        :meth:`set_injections_from_elements` -- mutating the grid
        afterwards does not propagate.
        """
        if self._elements is None:
            raise RuntimeError(
                "set_gen_v() needs a lightsim2grid grid; explicit-array "
                "(tuple) mode has no generators to read.")
        self._gen_v = np.ascontiguousarray(gen_v, dtype=np.float64)
        self._push_gen_v()
        self._push_gen_pv_release_targets()
        self._update_skipped_rows()

    def _push_gen_v(self) -> None:
        """Hand set_gen_v()'s input to the session with the generators that
        set_contingency_gens() takes out of a row NaN'd there (NaN = leave
        untouched): a disconnected generator must not impose its set-point on
        a bus another, still-connected generator keeps PV -- the conflict
        check already ignores it, so the session must too. A row-count
        mismatch is left to the C++ session, like _update_skipped_rows."""
        # both set: only called once set_gen_v() stored its input (which needs a grid)
        gen_v = cast("NDArray[np.float64]", self._gen_v)
        elements = cast("InjectionElements", self._elements)
        gen_off = self._gen_off
        if gen_off is not None and gen_off.shape == gen_v.shape and gen_off.any():
            gen_v = np.where(gen_off, np.nan, gen_v)
        self._inner.set_gen_v(gen_v, cast("IntArray", elements.gen_v_bus))

    def _update_skipped_rows(self) -> None:
        """Re-derive the not-simulable rows from set_gen_v() (and the
        generator mask). While set_gen_v()'s row count differs from the
        injections' the mask is dropped and re-derived by compute(), so the
        setters may come in any order; a mismatch still there at compute()
        is reported by the C++ session's own set_gen_v() check."""
        self._skip_rows_stale = False
        if self._gen_v is None:
            return
        n_rows = self._n_injection_rows
        if n_rows is not None and self._gen_v.shape[0] != n_rows:
            self._inner.clear_skipped_rows()
            self._skip_rows_stale = True
            return
        gen_off = self._gen_off
        if gen_off is not None and gen_off.shape[0] != self._gen_v.shape[0]:
            gen_off = None
        # a grid is there: _gen_v is only set by set_gen_v(), which needs one; gen_v_bus is
        # always filled by extract_injection_elements (None only as a dataclass default)
        elements = cast("InjectionElements", self._elements)
        bad = conflicting_gen_v_rows(self._gen_v, cast("IntArray", elements.gen_v_bus),
                                     self._inner.is_vm_fixed_bus, gen_off=gen_off,
                                     vc_group_of_bus=self._inner.vc_group_of_bus,
                                     vc_pinned_v_set=self._inner.vc_pinned_v_set)
        if bad.any():
            self._inner.set_skipped_rows(bad)
        else:
            self._inner.clear_skipped_rows()

    def set_topology(self, branch_ids_per_scenario: Sequence[Sequence[int]]) -> None:
        """Define each scenario's topology as branch removals.

        Parameters
        ----------
        branch_ids_per_scenario : list[list[int]]
            One inner list per scenario, holding the branch indices to trip
            in that scenario, row-aligned with :meth:`set_injections` /
            :meth:`set_injections_from_elements`. Indices are 0-based, lines
            first then trafos (``c < n_lines`` is line ``c``; ``c >= n_lines``
            is trafo ``c - n_lines``). An empty inner list means "nothing
            tripped for this row".

        Notes
        -----
        Requires :meth:`set_branch_data` (automatic in grid mode) to have
        been called first. Optional: if never called, :meth:`compute`
        defaults every scenario to "no branches tripped".
        """
        self._inner.set_topology(branch_ids_per_scenario)

    def set_contingency_shunts(self, mask: ArrayLike) -> None:
        """Per-row shunt contingency mask, shape ``(n_scenarios, n_shunt)``,
        dtype bool. ``True`` means "disconnect this shunt for this row".

        Mirrors lightsim2grid's ``ScenarioSweep.set_contingency_shunts``: a shunt
        is an admittance, so the row loses its diagonal coefficient of the
        admittance matrix, as :meth:`set_topology` edits it for a branch (both
        are kept together). With the outer loops, a shunt that regulates a
        voltage is refused (its sections are the ShuntVoltageControl loop's).
        Needs a lightsim2grid grid.
        """
        if self._elements is None:
            raise RuntimeError(
                "set_contingency_shunts() needs a lightsim2grid grid; "
                "explicit-array (tuple) mode has no shunts to read.")
        mask_arr = np.asarray(mask)
        if mask_arr.ndim != 2:
            raise ValueError(f"'mask' must be 2-D (n_scenarios, n_shunt), got shape {mask_arr.shape}.")
        self._inner._s.set_contingency_shunts(np.ascontiguousarray(mask_arr, dtype=bool))

    def set_contingency_loads(self, mask: ArrayLike) -> None:
        """Per-row load contingency mask, shape ``(n_scenarios, n_load)``,
        dtype bool. ``True`` means "disconnect this load for this row".

        Mirrors lightsim2grid's ``ScenarioSweep.set_contingency_loads``: the
        row's own load (:meth:`set_injections_from_elements`) leaves its
        injection, whichever of the two is called first, and the distributed
        slack makes up the balance. A caller giving per-bus injections
        (:meth:`set_injections`) takes the loads out of its arrays itself:
        :meth:`compute` refuses a mask disconnecting a load there. A mask
        disconnecting nothing (all ``False``) clears a previous one. Needs a
        lightsim2grid grid.
        """
        if self._elements is None:
            raise RuntimeError(
                "set_contingency_loads() needs a lightsim2grid grid; "
                "explicit-array (tuple) mode has no loads to read.")
        mask_arr = np.asarray(mask)
        if mask_arr.ndim != 2:
            raise ValueError(f"'mask' must be 2-D (n_scenarios, n_load), got shape {mask_arr.shape}.")
        if mask_arr.shape[1] != self._elements.n_load:
            raise ValueError(
                f"The number of loads on the grid ({self._elements.n_load}) "
                f"differs from the number of columns of the mask ({mask_arr.shape[1]}).")
        load_off = np.ascontiguousarray(mask_arr, dtype=bool)
        self._inner._s.set_contingency_loads(load_off)   # what the outer loops' view reads
        # no load disconnected = no mask: compute() must not refuse the per-bus
        # injections of a caller who cleared it
        self._load_off = load_off if load_off.any() else None
        if self._pending_elements is not None:
            self._assemble_injections(self._pending_elements)

    def _set_more_trip(self, name: str, mask: ArrayLike) -> None:
        if self._elements is None:
            raise RuntimeError(f"{name}() needs a lightsim2grid grid; explicit-array (tuple) mode has "
                               "no such element.")
        mask_arr = np.asarray(mask)
        if mask_arr.ndim != 2:
            raise ValueError(f"'mask' must be 2-D (n_scenarios, n_element), got shape {mask_arr.shape}.")
        getattr(self._inner._s, name)(np.ascontiguousarray(mask_arr, dtype=bool))
        if self._pending_elements is not None:
            self._assemble_injections(self._pending_elements)

    def set_contingency_sgens(self, mask: ArrayLike) -> None:
        """Per-row static generator mask ``(n_scenarios, n_sgen)``, ``True`` = disconnected:
        its power leaves the row's injection (lightsim2grid's ``set_contingency_sgens``).
        Whichever of it and :meth:`set_injections_from_elements` comes first; with per-bus
        :meth:`set_injections`, take it out of the arrays yourself."""
        self._set_more_trip("set_contingency_sgens", mask)

    def set_contingency_storages(self, mask: ArrayLike) -> None:
        """Per-row storage unit mask ``(n_scenarios, n_storage)``: the unit leaves the row's
        injection and distributed slack; the last controller of a bus turns it PQ. A unit on
        a bus a control group holds, or one the physical checks look at with
        ``compute_physical_violations``, is reported BATCH_UNSUPPORTED, see
        :meth:`get_batch_unsupported_reasons`."""
        self._set_more_trip("set_contingency_storages", mask)

    def set_contingency_svcs(self, mask: ArrayLike) -> None:
        """Per-row static var compensator mask ``(n_scenarios, n_svc)``: its fixed reactive
        injection and its b0 leave the row. One in voltage mode leaves its control group, one
        with a standby automaton its automaton's check and the VoltageMonitoring loop
        (lightsim2grid leaves that row out). One frozen at a reactive limit, or one in voltage
        mode with ``compute_physical_violations``, is reported BATCH_UNSUPPORTED."""
        self._set_more_trip("set_contingency_svcs", mask)

    def set_contingency_hvdcs(self, mask: ArrayLike) -> None:
        """Per-row HVDC line mask ``(n_scenarios, n_hvdc)``: both converter stations leave the
        row. A line in AC emulation carries no flow any more, a station in a control group leaves
        it, and the bus a regulating station was the last to hold turns PQ. With
        ``compute_physical_violations``, a line in AC emulation or with a regulating station is
        reported BATCH_UNSUPPORTED (those checks cannot leave it out of a row yet)."""
        self._set_more_trip("set_contingency_hvdcs", mask)

    # ------------------------------------------- per-row branch parameters (lightsim2grid PR #303)
    def _element_ids(self, ids: Iterable[int | str], container: Iterable[_NamedElement],
                     kind: str) -> NDArray[np.int32]:
        """Element ids (ints, or names) of one kind of element, as an int32 array."""
        names: dict[str, int] | None = None
        out: list[int] = []
        for el in list(ids):
            if isinstance(el, str):
                if names is None:
                    names = {e.name: e.id for e in container}
                if el not in names:
                    raise ValueError(f"No {kind} named \"{el}\" on the grid.")
                out.append(names[el])
            else:
                out.append(int(el))
        return np.asarray(out, dtype=np.int32)

    @staticmethod
    def _branch_param_matrices(nb_ids: int, setter: str,
                               **matrices: ArrayLike | None) -> dict[str, NDArray[Any]]:
        """The given matrices checked to shape (n_rows, nb_ids), the missing ones all NaN (the
        grid's value) of that shape; h1 / h2 complex, the others float."""
        given = {k: v for k, v in matrices.items() if v is not None}
        if nb_ids and not given:
            raise ValueError(f"{setter}: give at least one of {', '.join(matrices)}.")
        n_rows: int | None = None
        out: dict[str, NDArray[Any]] = {}
        for name, val in given.items():
            dtype = np.complex128 if name in ("h1", "h2") else np.float64
            arr = np.asarray(val, dtype=dtype)
            if arr.ndim != 2 or arr.shape[1] != nb_ids:
                raise ValueError(f"{setter}: `{name}` should be a matrix of shape "
                                 f"(n_scenarios, {nb_ids}): one row per scenario, one column per element "
                                 f"named, got shape {arr.shape}.")
            if n_rows is None:
                n_rows = arr.shape[0]
            elif arr.shape[0] != n_rows:
                raise ValueError(f"{setter}: `{name}` has {arr.shape[0]} rows, the other matrices {n_rows}.")
            out[name] = np.ascontiguousarray(arr)
        n_rows = 0 if n_rows is None else n_rows
        for name in matrices:
            if name not in out:
                if name in ("h1", "h2"):
                    out[name] = np.full((n_rows, nb_ids), complex(np.nan, np.nan), dtype=np.complex128)
                else:
                    out[name] = np.full((n_rows, nb_ids), np.nan, dtype=np.float64)
        return out

    def _require_branch_params(self, setter: str) -> LSGrid:
        """The grid, after checking the per-row branch parameters can be set."""
        if self._grid is None:
            raise RuntimeError(f"{setter}() needs a lightsim2grid grid; explicit-array (tuple) mode has no "
                               f"branch parameters to read.")
        if not getattr(_cpp, "have_ls2g_branch_params", False):
            raise NotImplementedError(
                f"{setter}() needs a lightsim2grid with per-row branch parameters (lightsim2grid PR #303); "
                "this gpusim2grid was built against an older one (_gpusim2grid.have_ls2g_branch_params).")
        return self._grid

    def set_line_parameters(self, line_ids: Iterable[int | str], r: ArrayLike | None = None,
                            x: ArrayLike | None = None, h1: ArrayLike | None = None,
                            h2: ArrayLike | None = None) -> None:
        """Per-scenario parameters of some powerlines: the values each row gives them.

        Mirrors lightsim2grid's ``ScenarioSweep.set_line_parameters`` (PR #303).

        Parameters
        ----------
        line_ids:
            The powerlines whose parameters vary (ids, or names), one column each in the
            matrices below; lightsim2grid's powerline numbering (transformers have
            :meth:`set_trafo_parameters`).
        r, x: ``np.ndarray`` of float, shape ``(n_scenarios, len(line_ids))``
            Series resistance and reactance, in pu.
        h1, h2: ``np.ndarray`` of complex, shape ``(n_scenarios, len(line_ids))``
            Shunt admittance ``g + j.b`` at side 1 and side 2, in pu.

        Notes
        -----
        Any of the four may be omitted, and a ``NaN`` cell (a complex one when either part is
        ``NaN``) keeps the grid's value. The values mean what lightsim2grid's
        ``LSGrid.update_powerlines_parameters`` takes: a row solves, and reports flows and
        violations, as the grid would with them. Only the values of existing admittance-matrix
        entries change, so the whole sweep keeps a single symbolic analysis. A row that also
        trips the line (:meth:`set_topology`) ignores its parameters.

        A new call replaces the previous one; an empty ``line_ids`` clears it. The row count
        must be the injections'. Raises for an id out of range or named twice, a matrix of
        another shape, an infinite value or ``r`` and ``x`` both 0.
        """
        grid = self._require_branch_params("set_line_parameters")
        ids = self._element_ids(line_ids, grid.get_lines(), "powerline")
        mats = self._branch_param_matrices(ids.size, "set_line_parameters", r=r, x=x, h1=h1, h2=h2)
        self._set_branch_params("_line_params", (ids, mats) if ids.size else None)

    def set_trafo_parameters(self, trafo_ids: Iterable[int | str], r: ArrayLike | None = None,
                             x: ArrayLike | None = None, h1: ArrayLike | None = None,
                             h2: ArrayLike | None = None, ratio: ArrayLike | None = None,
                             shift_rad: ArrayLike | None = None) -> None:
        """Per-scenario parameters of some transformers: :meth:`set_line_parameters` for the
        transformers, with their ratio and phase shift as well.

        Mirrors lightsim2grid's ``ScenarioSweep.set_trafo_parameters`` (PR #303).

        .. warning::
            ``r``, ``x``, ``h1`` and ``h2`` are the values at the **neutral tap**, those
            ``LSGrid.update_trafos_parameters_full`` takes. A transformer with tap changers (or
            an impedance that depends on its shift) gets their corrections at their current
            positions applied on top, exactly as the grid does: giving the impedance you read on
            the transformer at its current tap applies that correction twice. Without a tap
            changer the two are the same.

        Parameters
        ----------
        trafo_ids:
            The transformers whose parameters vary (ids, or names).
        r, x, h1, h2: ``np.ndarray``, shape ``(n_scenarios, len(trafo_ids))``
            As in :meth:`set_line_parameters`, in pu: the **neutral** values, see the warning.
        ratio: ``np.ndarray`` of float, shape ``(n_scenarios, len(trafo_ids))``
            The ratio, what ``LSGrid.change_ratio_trafo`` takes.
        shift_rad: ``np.ndarray`` of float, shape ``(n_scenarios, len(trafo_ids))``
            The phase shift, in radian (on side 1), what ``LSGrid.change_shift_trafo`` takes.

        Notes
        -----
        With ``outer_loops=True``, a row changing a transformer whose taps a
        TransformerVoltageControl / PhaseControl loop regulates is left out of the batch
        (``BATCH_UNSUPPORTED``, the reason in :meth:`get_batch_unsupported_reasons`): the loop
        would move the tap from the grid's parameters. Also raises for a ratio that is not
        positive.
        """
        grid = self._require_branch_params("set_trafo_parameters")
        ids = self._element_ids(trafo_ids, grid.get_trafos(), "transformer")
        mats = self._branch_param_matrices(ids.size, "set_trafo_parameters", r=r, x=x, h1=h1, h2=h2,
                                           ratio=ratio, shift_rad=shift_rad)
        self._set_branch_params("_trafo_params", (ids, mats) if ids.size else None)

    def _set_branch_params(self, attr: Literal["_line_params", "_trafo_params"],
                           value: _BranchParams | None) -> None:
        """Register one kind's parameters and push both; a refused call leaves the previous
        registration (and the session) as they were."""
        previous = getattr(self, attr)
        setattr(self, attr, value)
        try:
            self._push_branch_params()
        except Exception:
            setattr(self, attr, previous)
            raise

    def _push_branch_params(self) -> None:
        """Hand the session the blocks the rows' branch parameters stamp (lightsim2grid's own
        pi models, computed by the bridge), lines and transformers together."""
        lp, tp = self._line_params, self._trafo_params
        n_rows: list[int] = [m["r"].shape[0] for p in (lp, tp) if p is not None for m in (p[1],)]
        if len(set(n_rows)) > 1:
            raise ValueError(f"set_line_parameters and set_trafo_parameters disagree on the number of "
                             f"scenarios ({n_rows[0]} and {n_rows[1]} rows).")
        n = n_rows[0] if n_rows else 0
        if self._n_injection_rows is not None and n and n != self._n_injection_rows:
            raise ValueError(f"set_line_parameters / set_trafo_parameters: {n} rows, but the injections have "
                             f"{self._n_injection_rows} scenarios.")

        def empty_real(k: int = 0) -> NDArray[np.float64]:
            return np.zeros((n, k), dtype=np.float64)

        def empty_cplx(k: int = 0) -> NDArray[np.complex128]:
            return np.zeros((n, k), dtype=np.complex128)

        none_ids = np.zeros(0, dtype=np.int32)
        if lp is not None:
            l_ids, lm = lp
            l_args = (l_ids, lm["r"], lm["x"], lm["h1"], lm["h2"])
        else:
            l_args = (none_ids, empty_real(), empty_real(), empty_cplx(), empty_cplx())
        if tp is not None:
            t_ids, tm = tp
            t_args = (t_ids, tm["r"], tm["x"], tm["h1"], tm["h2"], tm["ratio"], tm["shift_rad"])
        else:
            t_args = (none_ids, empty_real(), empty_real(), empty_cplx(), empty_cplx(),
                      empty_real(), empty_real())
        rows, branches, y = _cpp._branch_param_blocks(self._grid, *l_args, *t_args)
        self._inner._s.set_branch_param_blocks(rows, branches, y, n)

    # ------------------------------------------------ per-row slack weights (lightsim2grid PR #303)
    def set_gen_slack_weights(self, gen_ids: Iterable[int | str], weights: ArrayLike) -> None:
        """Per-scenario distributed-slack weights of some generators: the share of the slack each
        row gives them.

        Mirrors lightsim2grid's ``ScenarioSweep.set_gen_slack_weights`` (PR #303).

        Parameters
        ----------
        gen_ids:
            The generators whose weight varies (ids, or names), one column each in ``weights``.
        weights: ``np.ndarray`` of float, shape ``(n_scenarios, len(gen_ids))``
            Raw (un-normalised) weights, what ``LSGrid.set_gen_slack_weight`` takes. ``0`` takes the
            generator out of that row's slack, ``NaN`` keeps the grid's weight.

        Notes
        -----
        A row solves, and reports its generators' active-power limit violations
        (``compute_physical_violations``), as the grid would with those weights: they are values
        of the Jacobian's slack column, so the whole sweep keeps a single symbolic analysis. A
        row that disconnects a generator ignores its weight; a row leaving no participant puts
        the whole slack on the reference bus.

        The buses that share the slack are the grid's, fixed for the batch: :meth:`compute`
        raises for a positive weight to a generator on a bus where no unit takes part in the
        grid's slack -- make it a participant of the grid's slack (``set_gen_can_join_slack``) and give
        it ``0`` in the rows where it should take no share. Needs the distributed slack
        (``use_distributed_slack=True``). With ``redistribute_slack`` the bounded pre-pass shares
        with the row's weights too. With ``outer_loops=True`` the DistributedSlack loop shares
        with them: only a generator that can take part in the grid's slack may get a positive
        weight (in a row keeping it connected), and with ``init_from_n_powerflow`` such a row
        starts from the grid's targets and voltage set-points, as without it, not from where the
        grid's own solve left its loops (whose targets already hold the base imbalance shared
        with the grid's weights, and whose frozen buses sit off their set-points); not with
        ``outer_loops_backend='device'``.

        A new call replaces the previous one; an empty ``gen_ids`` clears it. The row count must
        be the injections'. Raises for an id out of range or named twice, a matrix of another
        shape, or a weight that is negative or infinite.
        """
        self._set_slack_weights("gen", gen_ids, weights)

    def set_storage_slack_weights(self, storage_ids: Iterable[int | str], weights: ArrayLike) -> None:
        """Per-scenario distributed-slack weights of some storage units: :meth:`set_gen_slack_weights`
        for the storage units (``LSGrid.set_storage_slack_weight``). Mirrors lightsim2grid's
        ``ScenarioSweep.set_storage_slack_weights`` (PR #303).

        Parameters
        ----------
        storage_ids:
            The storage units whose weight varies (ids, or names).
        weights: ``np.ndarray`` of float, shape ``(n_scenarios, len(storage_ids))``
            As in :meth:`set_gen_slack_weights`.
        """
        self._set_slack_weights("sto", storage_ids, weights)

    def _set_slack_weights(self, family: Literal["gen", "sto"], ids: Iterable[int | str],
                           weights: ArrayLike) -> None:
        setter = "set_gen_slack_weights" if family == "gen" else "set_storage_slack_weights"
        if self._grid is None:
            raise RuntimeError(f"{setter}() needs a lightsim2grid grid; explicit-array (tuple) mode has no "
                               f"generators or storage units to read.")
        if self.outer_loops and self.outer_loops_backend == OuterLoopsBackend.DEVICE:
            raise NotImplementedError(f"{setter}() with outer_loops_backend='device': the device model's "
                                      "DistributedSlack loop shares with the grid's weights; use the "
                                      "host backend.")
        container = self._grid.get_generators() if family == "gen" else self._grid.get_storages()
        kind = "generator" if family == "gen" else "storage unit"
        unit_ids = self._element_ids(ids, container, kind)
        w = np.asarray(weights, dtype=np.float64)
        if unit_ids.size == 0 and w.size == 0:
            w = np.zeros((0, 0), dtype=np.float64)
        elif w.ndim != 2 or w.shape[1] != unit_ids.size:
            raise ValueError(f"{setter}: `weights` should be a matrix of shape "
                             f"(n_scenarios, {unit_ids.size}): one row per scenario, one column per "
                             f"element named, got shape {w.shape}.")
        if self._n_injection_rows is not None and unit_ids.size and w.shape[0] != self._n_injection_rows:
            raise ValueError(f"{setter}: `weights` has {w.shape[0]} rows, but the injections have "
                             f"{self._n_injection_rows} scenarios.")
        new: _SlackWeights | None = (unit_ids, np.ascontiguousarray(w)) if unit_ids.size else None
        gen = new if family == "gen" else self._gen_slack_w
        sto = new if family == "sto" else self._sto_slack_w
        # the units only a row's weight brings in: in the pre-pass's data and the active-power
        # check's plan, read off the grid again -- a plan set is refreshed even while the check is
        # off, since turning it back on keeps the plan it finds. Built before anything is set, so
        # that a refusal (e.g. the plan of a lightsim2grid without PR #303) changes nothing. Data
        # and a plan the caller set explicitly are theirs: left as they are (compute() refuses a
        # row weighting a unit they lack).
        rw = self._row_weighted_unit_ids((gen, sto))
        rd_from_grid = getattr(self, "_slack_rd_from_grid", True)
        plan_from_grid = getattr(self, "_gen_p_plan_from_grid", False)
        rd = (self._slack_redistribution_data_off_grid(None, *rw)
              if self.redistribute_slack and rd_from_grid else None)
        plan = (self._gen_p_plan_off_grid(None, *rw)
                if self._inner.has_gen_p_capability and plan_from_grid else None)
        self._push_slack_weights(gen, sto)
        previous = self._gen_slack_w, self._sto_slack_w
        self._gen_slack_w, self._sto_slack_w = gen, sto
        try:
            if rd is not None:
                self._inner.set_slack_redistribution_data(rd)
            if plan is not None:
                self._inner.set_gen_p_capability(plan)
                self._push_gen_p_targets()
        except Exception:
            self._gen_slack_w, self._sto_slack_w = previous
            self._push_slack_weights(*previous)
            raise

    def _push_slack_weights(self, gen: _SlackWeights | None, sto: _SlackWeights | None) -> None:
        """Hand the session both families' (ids, weights) (None: none)."""
        empty: _SlackWeights = (np.zeros(0, dtype=np.int32), np.zeros((0, 0), dtype=np.float64))
        g_ids, g_w = gen if gen is not None else empty
        s_ids, s_w = sto if sto is not None else empty
        self._inner._s.set_slack_weight_rows(g_ids, g_w, s_ids, s_w)

    def _row_weighted_unit_ids(
            self, weights: tuple[_SlackWeights | None, _SlackWeights | None] | None = None,
    ) -> tuple[list[int], list[int]]:
        """(generator ids, storage ids) the rows give slack weights of their own -- those of
        `weights` ((gen, sto), each (ids, weights) or None) when given, the ones set otherwise."""
        if weights is None:
            weights = getattr(self, "_gen_slack_w", None), getattr(self, "_sto_slack_w", None)
        gen, sto = weights
        g = [] if gen is None else [int(i) for i in gen[0]]
        s = [] if sto is None else [int(i) for i in sto[0]]
        return g, s

    def get_batch_unsupported_reasons(self) -> list[str]:
        """list[str], per row: why the batch left it out (``""``: it did not), after
        :meth:`compute`. Such a row has NaN voltages and a ``BATCH_UNSUPPORTED`` violation."""
        return self._inner.get_batch_unsupported_reasons()

    def compute(self) -> CapsuleType:
        """Solve every scenario; return DLPack (n_scenarios, n_bus) complex.

        The capsule aliases live GPU memory; clone before the next ``compute()``
        for a snapshot.  Residuals are cached for :meth:`last_residuals`.
        """
        if self._load_off is not None and self._pending_elements is None:
            raise RuntimeError(
                "set_contingency_loads() takes the loads out of the injections given by "
                "set_injections_from_elements(); with per-bus set_injections(), take them "
                "out of the arrays yourself (and do not call set_contingency_loads).")
        if self._inner._s.has_more_trips and self._pending_elements is None:
            raise RuntimeError(
                "set_contingency_sgens / _storages / _svcs / _hvdcs take the elements out of the injections "
                "given by set_injections_from_elements(); with per-bus set_injections(), take them out of "
                "the arrays yourself (and do not call them).")
        self._push_effective_limits()
        if self._skip_rows_stale:
            self._update_skipped_rows()
        self._inner.run()
        self._last_residuals = self._inner.residuals
        return self._inner.v_results_dlpack()

    def last_residuals(self) -> NDArray[Any]:
        """``‖F‖∞`` per scenario from the most recent :meth:`compute`."""
        if self._last_residuals is None:
            raise RuntimeError("Call compute() before last_residuals().")
        return self._last_residuals.to_numpy()

    def get_disconnected(self) -> NDArray[np.int32]:
        """Per-scenario disconnected flag: (n_scenarios,) int array, 1 == the
        topology change islanded the grid (scenario skipped/NaN), 0 == solved.
        Must be called after :meth:`compute`."""
        return self._inner.get_disconnected()

    def compute_flows(self) -> None:
        """Compute branch currents (``or_amps`` / ``ex_amps``) after compute().

        Each scenario's own tripped branches are reported as exactly zero.
        """
        self._inner.compute_flows()

    # ------------------------------------------------- compute_limit_violations
    def _extract_limits_arrays(self) -> tuple[NDArray[np.float64], NDArray[np.float64],
                                              NDArray[np.float64], NDArray[np.float64], int]:
        """(bus_vmin_kv, bus_vmax_kv, limit_a1_ka, limit_a2_ka, n_lines) off
        self._grid: bulk C++ extraction (bus arrays relabeled to AC-solver
        numbering) when the bridge is available, else the pure-Python
        fallback iterating grid.get_lines()/get_trafos(). NaN = not
        configured. Shared by set_limits_from_grid() and get_violations_n()."""
        if self._grid is None:
            raise RuntimeError(
                "requires a lightsim2grid grid (this session was built from "
                "an explicit-array tuple); use set_limits() instead.")
        grid = self._grid
        n_lines = len(grid.get_lines())
        n_bus_solver = self._inner._s.n_bus
        if _have_bridge():
            bus_vmin_kv, bus_vmax_kv, limit_a1_ka, limit_a2_ka = \
                _cpp._extract_limits_from_lsgrid(grid, n_bus_solver)
        else:
            me_to_solver = grid.id_me_to_ac_solver()
            bus_vmin_model = grid.get_bus_vmin_kv()
            bus_vmax_model = grid.get_bus_vmax_kv()
            bus_vmin_kv = np.full(n_bus_solver, np.nan)
            bus_vmax_kv = np.full(n_bus_solver, np.nan)
            if len(bus_vmin_model) > 0:
                for grid_id, solver_id in enumerate(me_to_solver):
                    if solver_id >= 0:
                        bus_vmin_kv[solver_id] = bus_vmin_model[grid_id]
                        bus_vmax_kv[solver_id] = bus_vmax_model[grid_id]
            limit_a1_ka = np.array([line.limit_a1_ka for line in grid.get_lines()] +
                                    [t.limit_a1_ka for t in grid.get_trafos()])
            limit_a2_ka = np.array([line.limit_a2_ka for line in grid.get_lines()] +
                                    [t.limit_a2_ka for t in grid.get_trafos()])
        return bus_vmin_kv, bus_vmax_kv, limit_a1_ka, limit_a2_ka, n_lines

    def set_limits_from_grid(self) -> None:
        """Extract bus voltage (kV) / branch current (kA) limits straight off
        the lightsim2grid grid and configure them via the underlying solver's
        ``set_limits()``.

        Bus arrays are relabeled from grid-model to AC-solver bus numbering
        (same map ``set_branch_data`` uses for branch endpoints); branch
        arrays are lines-then-trafos. NaN = not configured for that element.

        Not needed when ``compute_limit_violations=True`` was passed to the
        constructor and the bridge path is in use (the C++ bridge already
        does this internally) -- call this when limits changed on the grid
        after construction, or when using the array (non-bridge) path.
        """
        bus_vmin_kv, bus_vmax_kv, limit_a1_ka, limit_a2_ka, n_lines = \
            self._extract_limits_arrays()
        self._inner.set_limits(bus_vmin_kv, bus_vmax_kv, limit_a1_ka, limit_a2_ka, n_lines)
        # the session has the configured limits again: violation_threshold re-applies them
        self._limits_gen = getattr(self, "_limits_gen", 0) + 1
        self._threshold_pushed = (1.0, self._limits_gen)

    @property
    def compute_limit_violations(self) -> bool:
        """bool: fused per-chunk voltage/current/divergence check (see
        set_limits_from_grid()). Default False. Takes effect on the next
        compute()."""
        return self._inner.compute_limit_violations

    @compute_limit_violations.setter
    def compute_limit_violations(self, value: bool) -> None:
        self._inner.compute_limit_violations = value

    def get_violations(self) -> list[list[LimitViolation]]:
        """list[list[LimitViolation]]: one entry per scenario (row order
        matches set_injections()/set_topology()'s input rows). Requires
        compute() with compute_limit_violations=True."""
        return self._restore_limits(self._inner.get_violations())

    def get_violations_truncated(self) -> BoolArray:
        """(n_scenarios,) bool ndarray: True where more than violation_capacity
        violations were found for that scenario (clamped)."""
        return self._inner.get_violations_truncated()

    def get_violation_counts(self) -> dict[str, NDArray[np.int32]]:
        """dict of (n_scenarios,) int ndarrays with keys 'low_voltage',
        'high_voltage', 'current': the TRUE, uncapped count of violations of
        each type per scenario (-1 = not simulated). Unlike
        get_violations()'s records (capped at violation_capacity), these
        totals stay exact even when get_violations_truncated() is True."""
        return self._inner.get_violation_counts()

    def converged(self, tol: float | None = None) -> BoolArray:
        """(n_scenarios,) bool ndarray: residual <= tol (defaults to violation_tol).
        Independent of compute_limit_violations -- requires compute()."""
        return self._inner.converged(tol)

    def converged_n(self, tol: float | None = None) -> bool:
        """bool: whether the pre-scenario ('n') CPU base-case solve
        converged. Construction already validates this against tol_base
        (raising RuntimeError otherwise), so this always returns True --
        exists for API parity with lightsim2grid's converged_n(). tol is
        accepted for signature symmetry with converged() but unused."""
        return True

    def get_violations_n(self) -> list[LimitViolation]:
        """list[LimitViolation] for the pre-scenario ('n') case: a single
        voltage vector, not a batch, so this is pure Python/CPU (no GPU,
        no memory/transfer concern -- see
        gpusim2grid.contingency_analysis._limit_violations.compute_violations_n).
        Requires set_limits_from_grid() (or a compute_limit_violations=True
        construction) to have been called; with no limits configured,
        returns []."""
        from ..contingency_analysis._limit_violations import compute_violations_n

        # a grid is there: _extract_limits_arrays() raises without one
        grid = cast("LSGrid", self._grid)
        bus_vmin, bus_vmax, limit_a1, limit_a2, n_lines = self._extract_limits_arrays()
        bus_vmin_kv: FloatArray | None = bus_vmin
        bus_vmax_kv: FloatArray | None = bus_vmax
        limit_a1_ka: FloatArray | None = limit_a1
        limit_a2_ka: FloatArray | None = limit_a2
        if np.all(np.isnan(bus_vmin)) and np.all(np.isnan(bus_vmax)):
            bus_vmin_kv = bus_vmax_kv = None
        if np.all(np.isnan(limit_a1)) and np.all(np.isnan(limit_a2)):
            limit_a1_ka = limit_a2_ka = None

        branch_args, _, _ = extract_branch_data(grid)
        branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff, bus_vn_kv, sn_mva = branch_args
        V_n = grid.get_V_solver()

        def compute_n(vmin: FloatArray | None, vmax: FloatArray | None,
                      a1: FloatArray | None, a2: FloatArray | None) -> list[LimitViolation]:
            return compute_violations_n(
                V_n, bus_vn_kv, vmin, vmax,
                branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff,
                a1, a2, sn_mva, n_lines,
                rel_tol=self._inner.violation_rel_tol)

        return self._threshold_violations_n(
            compute_n, bus_vn_kv, (bus_vmin_kv, bus_vmax_kv, limit_a1_ka, limit_a2_ka), len(branch_from))

    # ----------------------------------------------------------- pass-through
    @property
    def or_amps(self) -> _DeviceBuffer:
        return self._inner.or_amps

    @property
    def ex_amps(self) -> _DeviceBuffer:
        return self._inner.ex_amps

    @property
    def V_results(self) -> _DeviceBuffer:
        return self._inner.V_results

    @property
    def strategy(self) -> str:
        return self._inner.strategy

    @strategy.setter
    def strategy(self, value: StrategyLike | ContingencySolverType) -> None:
        self._inner.strategy = value

    @property
    def run_counter(self) -> int:
        """int: number of compute() calls so far."""
        return self._inner.run_counter

    @property
    def driver_build_counter(self) -> int:
        """int: number of cold batch-driver builds (allocation + cuDSS
        ANALYSIS). compute() reuses the driver whenever n_scenarios and the
        settings are unchanged: only the injections (and, when the topology
        changed, the patch arrays) move to the GPU, and the Jacobians are
        REFACTORIZED rather than analysed again."""
        return self._inner.driver_build_counter

    @property
    def source_build_counter(self) -> int:
        """int: number of batch-source builds (cold + topology changes)."""
        return self._inner.source_build_counter

    @property
    def active_to_orig(self) -> NDArray[np.int64]:
        """(n_active,) int64: original row index of each solved batch slot."""
        return self._inner.get_active_to_orig()

    @property
    def reordering_alg(self) -> str | ReorderingAlg:
        """cuDSS CUDSS_CONFIG_REORDERING_ALG choice (str). Takes effect on the
        next compute(), which rebuilds the batch driver (a new cuDSS ANALYSIS)
        when it changed. One of 'default' (default), 'amd',
        'nested_dissection', 'none'. 'btf_colamd'/'colamd' are rejected by
        cuDSS (CUDSS_STATUS_NOT_SUPPORTED) in this class's uniform-batch mode
        -- they only work on AcPfGPU's single-system solve."""
        return self._inner.reordering_alg

    @reordering_alg.setter
    def reordering_alg(self, value: ReorderingAlgorithmLike | ReorderingAlg) -> None:
        self._inner.reordering_alg = value

    @property
    def matching_alg(self) -> str | MatchingAlg:
        """cuDSS CUDSS_CONFIG_MATCHING_ALG choice (str). Takes effect on the
        next compute(), which rebuilds the batch driver when it changed.
        'none' (default) is the only value cuDSS accepts in this class's
        uniform-batch mode -- every other value raises RuntimeError
        (CUDSS_STATUS_NOT_SUPPORTED)."""
        return self._inner.matching_alg

    @matching_alg.setter
    def matching_alg(self, value: MatchingAlgorithmLike | MatchingAlg) -> None:
        self._inner.matching_alg = value

    @property
    def pivot_epsilon_alg(self) -> str | PivotEpsilonAlg:
        """cuDSS CUDSS_CONFIG_PIVOT_EPSILON_ALG choice (str). Takes effect on
        the next compute(), which rebuilds the batch driver when it changed.
        One of 'default' (default), 'scaled', 'static'."""
        return self._inner.pivot_epsilon_alg

    @pivot_epsilon_alg.setter
    def pivot_epsilon_alg(self, value: PivotEpsilonAlgorithmLike | PivotEpsilonAlg) -> None:
        self._inner.pivot_epsilon_alg = value

    @property
    def ir_n_steps(self) -> int:
        """int: cuDSS ``CUDSS_CONFIG_IR_N_STEPS``, iterative refinement steps per
        batch solve (0 = none). Takes effect on the next :meth:`compute`."""
        return self._inner.ir_n_steps

    @ir_n_steps.setter
    def ir_n_steps(self, value: IntLike) -> None:
        self._inner.ir_n_steps = value

    @property
    def timings(self) -> BatchTimings:
        return self._inner.timings

    @property
    def n_scenarios(self) -> int:
        return self._inner.n_scenarios

    @property
    def n_branches(self) -> int:
        return self._inner.n_branches

    @property
    def n_bus(self) -> int:
        return self._inner.n_bus

    @property
    def n_loads(self) -> int:
        """Column count :meth:`set_injections_from_elements` expects for load_p/q."""
        if self._elements is None:
            raise RuntimeError(
                "explicit-array (tuple) mode has no loads; n_loads is undefined.")
        return self._elements.n_load

    @property
    def n_gens(self) -> int:
        """Column count :meth:`set_injections_from_elements` expects for gen_p."""
        if self._elements is None:
            raise RuntimeError(
                "explicit-array (tuple) mode has no generators; n_gens is "
                "undefined.")
        return self._elements.n_gen

    @property
    def solver(self) -> _ScenarioSweepSolver:
        """The underlying :class:`_ScenarioSweepSolver` (escape hatch)."""
        return self._inner

    # --------------------------------------------------------------- factory
    @classmethod
    def from_pandapower(cls, net: pandapowerNet, solver_type: str = "KLU",
                        **kwargs: Any) -> ScenarioSweepGPU:
        grid = grid_from_pandapower(net, solver_type=solver_type)
        return cls(grid, **kwargs)
