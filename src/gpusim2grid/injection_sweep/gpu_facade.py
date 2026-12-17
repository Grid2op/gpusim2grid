# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""GPU injection sweep driven directly from a lightsim2grid grid.

``InjectionSweepGPU`` reuses the CPU base-case solve, keeps the same Ybus, and
re-solves the network on the GPU for many (P, Q) injection profiles in parallel.
It is a thin facade over :class:`_InjectionSweepSolver`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeAlias, cast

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
from . import (
    PhysicalChecksFacadeMixin,
    SchedulingFacadeMixin,
    _check_ir_n_steps,
    _InjectionSweepSolver,
    _normalize_device,
    _resolve_matching_alg,
    _resolve_pivot_epsilon_alg,
    _resolve_reordering_alg,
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
    from .._ls2g_utils import InjectionElements
    from .._options import CudssTailArg, DiagnosticsArg, OwnLuOptionsArg, OwnLuTailArg
    from .._typing import ArrayLike, ComplexArray, FloatArray, IntArray, IntLike, LSGrid, NDArray
    from ..contingency_analysis._scheduling import SchedulingArg
    from ..enums import (
        LinearSolverKindLike,
        MatchingAlgorithmLike,
        OuterLoopsBackendLike,
        PivotEpsilonAlgorithmLike,
        PrecisionLike,
        ReorderingAlgorithmLike,
        StrategyLike,
    )
    from . import _DeviceBuffer

__all__ = ["InjectionSweepGPU"]

#: ``grid`` argument of the facade: a solved lightsim2grid grid, or the explicit
#: ``(Ybus, Vinit, Sbus, slack_ids, slack_weights, pv, pq)`` arrays
GridInput: TypeAlias = "LSGrid | tuple[Any, ...] | list[Any]"


def _have_bridge() -> bool:
    return getattr(_cpp, "have_ls2g_bridge", False)


class InjectionSweepGPU(PhysicalChecksFacadeMixin[_InjectionSweepSolver],
                        SchedulingFacadeMixin[_InjectionSweepSolver]):
    """Batch injection sweep on the GPU, seeded from a CPU base-case solve.

    By default (``use_bridge=None`` auto-detects the compiled lightsim2grid
    bridge) every scenario is solved on the **same augmented system lightsim2grid
    poses** — distributed slack, HVDC angle-droop, SVC, and remote generator
    voltage control are carried through the Jacobian as Sbus varies. When the
    bridge is unavailable (or ``use_bridge=False``) the Python-array fallback
    solves only the bare ``[pvpq | pq]`` system.

    Parameters
    ----------
    grid : lightsim2grid GridModel / LSGrid, or tuple
        Either the grid whose base case is solved on the CPU, or an explicit
        ``(Ybus, Vinit, Sbus, slack_ids, slack_weights, pv, pq)`` array tuple
        for callers without a lightsim2grid grid. In the latter case,
        ``use_bridge`` must not be True and branch data (if needed for
        :meth:`compute_flows`) must be supplied via :meth:`set_branch_data`.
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
    auto_branch_data : bool, default True
        Extract and store π-model branch admittances so :meth:`compute_flows`
        works without a manual ``set_branch_data`` call.
    reordering_alg : str, optional
        cuDSS ``CUDSS_CONFIG_REORDERING_ALG`` choice, applied ONCE at
        construction to BOTH the base-case solve AND the batch solver used by
        :meth:`compute` -- single source of truth. ``None`` (default) leaves
        it at the session's own default (``'default'``). The
        :attr:`reordering_alg` mutable property can still be changed
        afterward, but only ever affects the batch solver on the next
        :meth:`compute` (the base-case solve is fixed once built).
    matching_alg : str, optional
        cuDSS ``CUDSS_CONFIG_MATCHING_ALG`` choice, same construction-time
        scope as ``reordering_alg`` above; ``None`` (default) leaves it at
        ``'none'``.
    pivot_epsilon_alg : str, optional
        cuDSS ``CUDSS_CONFIG_PIVOT_EPSILON_ALG`` choice, same construction-time
        scope as ``reordering_alg`` above; ``None`` (default) leaves it at
        ``'default'``.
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
        Only meaningful with ``init_from_n_powerflow=True`` and a MultiSlack/
        VoltageControl extension active (bridge path). By default, that
        extension's running state is seeded directly from lightsim2grid's own
        converged values, needing no cuDSS solve at all for the base case.
        Setting this True forces the pre-ground-truth cuDSS-solve derivation
        instead -- an opt-in diagnostic (e.g. to keep testing
        ``reordering_alg``/``matching_alg``/``pivot_epsilon_alg`` choices in
        isolation).
    scaling_max_voltage_change : bool or None, default None
        NR step-scaling, mirrors lightsim2grid's own
        ``MaxVoltageChangeScalingPolicy``: after solving for the Newton step,
        scale it by ``alpha <= 1`` so ``max|dtheta| <= max_dVa`` and
        ``max|dVm| <= max_dVm`` before applying it anywhere. Applied to BOTH
        the base-case solve AND the batch solver used by :meth:`compute` --
        each scenario in the batch gets its OWN alpha from its own max step,
        not one alpha shared across the whole chunk. ``None`` (default) is
        opt-in by inheritance: mirrors whatever ``grid``'s own
        ``get_ac_algo_config()`` is already set to. Pass ``True``/``False``
        to force it on/off regardless of the grid's own config. Without it,
        an undamped GPU Newton step can converge onto a different (sometimes
        spurious) root when seeded far from the solution (e.g.
        ``init_from_n_powerflow=False`` from a DC warm-start) -- observed on
        real RTE grids.
    max_dVa, max_dVm : float or None, default None
        ``MaxVoltageChangeScalingPolicy`` thresholds (radians / pu). ``None``
        inherits the grid's own configured values (or lightsim2grid's own
        defaults, 0.5 / 0.1, if forcing ``scaling_max_voltage_change=True``
        with no grid to inherit from). Ignored unless step-scaling is active.
    use_distributed_slack : bool, default True
        Selects which of the two slack formulations the GPU solves.

        ``True`` keeps the ``MultiSlack`` augmentation lightsim2grid poses:
        the mismatch is shared across participants per ``slack_weights``,
        carried by one extra ``slack_absorbed`` column plus the P equation of
        every participant.

        ``False`` drops exactly those rows/columns and solves the classic
        single-slack ``[pvpq | pq]`` system instead, shrinking ``dim_J`` by the
        participant count. **Every other in-Jacobian control is preserved
        either way** -- HVDC angle-droop and SVC / remote generator voltage
        control are untouched by this switch.

        With a single (non-distributed) slack, ``False`` is an exact
        reformulation: that row/column pair is block-triangular, so no other
        row's solution moves and only ``slack_absorbed`` stops being reported.
        With several participants it is a genuine model change, and combining
        it with ``init_from_n_powerflow=True`` then legitimately raises on the
        residual check -- the grid's own converged ``V`` solves the other
        system.

        Only meaningful on the lightsim2grid-bridge path; the explicit-array
        and Python-fallback paths have no ledger and always solve the bare
        system.
    scheduling : {"chunked", "continuous"} or None, default None
        ``None``: ``"chunked"``, or ``"continuous"`` with ``outer_loops``.
        How the rows go through the batch. ``"chunked"``: ``ceil(n_rows /
        batch_size)`` chunks, every row runs exactly ``nb_iter`` Newton
        iterations. ``"continuous"``: ``batch_size`` slots; every
        ``nb_iter_per_round`` iterations each row is checked, and one that
        converged (``||F||inf < tol``), diverged or used its ``nb_iter``
        budget leaves at once, its slot refilled from the queue -- a row pays
        the iterations it needs, not the hardest row's. ``nb_iter`` is then
        each row's budget (a row runs a multiple of ``nb_iter_per_round``, at
        least one round). Continuous refuses the ``'direct_iter0_only'`` /
        ``'direct_refactor_every_n'`` strategies. With ``outer_loops``, only
        ``"continuous"`` is supported, by design (not planned to change): a
        row the loops change is re-solved in its own slot while the others
        go on, which a chunk cannot do. Mutable.
    nb_iter_per_round : int, default 1
        Continuous scheduling: iterations between two convergence checks; see
:class:`ContingencyAnalysisGPU`. With ``outer_loops``, only 1 is
        supported, by design (not planned to change). Mutable.
    tol : float or None, default None
        A row has converged when ``||F||inf < tol``, per unit like
        :meth:`last_residuals`: when it leaves (continuous) and its
        :class:`RowStatus` (both schedules, :meth:`get_row_status`).
        lightsim2grid compares the same way but takes its ``tol`` in MVA
        (``||F||inf < tol / sn_mva``). ``None`` = 1e-8 (1e-3 in an FP32
        build). Mutable.
    outer_loops, keep_outer_trace : bool, default False
        Run the grid's own outer loops (lightsim2grid's ``NROuter_*`` / ``NROuterDist_*``) on every
        row; see :class:`ScenarioSweepGPU`. Requires ``scheduling="continuous"`` and
        ``nb_iter_per_round=1``, by design (neither is planned to change); pass
        ``ir_n_steps=1`` with it (see there). Each row's generator targets are the ones
        :meth:`set_injections_from_elements` gives. With ``init_from_n_powerflow`` (default)
        the rows resume from where the grid's own solve left its loops. :meth:`get_outer_results`.
    outer_loops_backend : OuterLoopsBackend or {"host", "device"}, default OuterLoopsBackend.HOST
        Where the outer loops run with ``outer_loops=True`` (docs/outer_loops_on_device.md):
        ``"host"`` is lightsim2grid's loops ported on the host, ``"device"`` CUDA kernels. A grid
        whose loops use a feature ``"device"`` does not implement yet (see
        :func:`gpusim2grid.outer_device_census`) raises ``NotImplementedError`` at construction,
        for the whole batch. Construction-time only.

    Examples
    --------
    >>> grid = init_from_pandapower(net)
    >>> grid.ac_pf(Vinit, max_iter=10, tol=1e-8)
    >>> sweep = InjectionSweepGPU(grid, nb_iter=4)
    >>> sweep.set_injections_from_elements(load_p, load_q, gen_p)
    ...                                 # (n_scen, n_load) / (n_scen, n_gen)
    >>> V_batch = sweep.compute()      # DLPack (n_scen, n_bus)
    >>> residuals = sweep.last_residuals()

    The per-bus form is still available for callers that already assembled
    Sbus themselves, in AC-solver bus numbering:

    >>> sweep.set_injections(p_mw, q_mvar, sn_mva)   # (n_scen, n_bus)

    Explicit-array path (no lightsim2grid grid available):

    >>> sweep = InjectionSweepGPU(
    ...     (Ybus, Vinit, Sbus, slack_ids, slack_weights, pv, pq), nb_iter=4)
    >>> sweep.set_injections(p_mw, q_mvar, sn_mva)
    >>> V_batch = sweep.compute()
    """

    _inner: _InjectionSweepSolver
    _outer_loops: bool
    _outer_loops_backend: OuterLoopsBackend
    _elements: InjectionElements | None
    _grid: LSGrid | None
    _init_from_n_powerflow: bool
    _last_residuals: _DeviceBuffer | None
    _gen_p_rows: FloatArray | None
    _gen_v: NDArray[np.float64]

    def __init__(self, grid: GridInput, *, init_from_n_powerflow: bool = True,
                 precision: PrecisionLike | None = "fp64",
                 batch_size: IntLike = 512,
                 nb_iter: int = 4, max_iter_base: int = 10, tol_base: float = 1e-8,
                 device: int | str | None = None,
                 auto_branch_data: bool = True, use_bridge: bool | None = None,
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
                 compute_physical_violations: bool = False, scheduling: SchedulingArg | None = None,
                 nb_iter_per_round: int = 1, tol: float | None = None,
                 outer_loops: bool = False, keep_outer_trace: bool = False,
                 outer_loops_backend: OuterLoopsBackendLike = OuterLoopsBackend.HOST,
                 ) -> None:
        _validate_precision(precision)
        batch_size = positive_int("batch_size", batch_size)
        check_linear_solver_args(linear_solver, reordering_alg, matching_alg)
        self._outer_loops = bool(outer_loops)
        if scheduling is None:
            scheduling = "continuous" if self._outer_loops else "chunked"
        if self._outer_loops:
            _check_outer_loops_args(grid, use_bridge, scheduling, nb_iter_per_round,
                                    compute_physical_violations=compute_physical_violations)
        self._outer_loops_backend = _resolve_outer_loops_backend(outer_loops_backend, self._outer_loops)

        # Single source of truth, resolved once here and applied at
        # construction time to BOTH the base-case solve and the batch solver
        # (see _InjectionSweepSolver's identical-shaped ctor) -- None
        # (default) leaves each at the session's own default.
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
            Ybus, Vinit, Sbus, slack_ids, slack_weights, pv, pq = grid
            self._inner = _InjectionSweepSolver(
                Ybus, Vinit, Sbus, slack_ids, slack_weights, pv, pq,
                batch_size=batch_size, nb_iter=nb_iter,
                max_iter_base=max_iter_base, tol_base=tol_base, device=device,
                presolved_v=bool(init_from_n_powerflow),
                reordering_alg=_reordering_alg, matching_alg=_matching_alg,
                pivot_epsilon_alg=_pivot_epsilon_alg,
                ir_n_steps=_ir_n_steps,
                debug_base_case=bool(debug_base_case),
                # No grid to inherit a scaling policy from -- None means off.
                scaling_max_voltage_change=bool(scaling_max_voltage_change),
                max_dVa=0.5 if max_dVa is None else float(max_dVa),
                max_dVm=0.1 if max_dVm is None else float(max_dVm))
            # No grid to auto-extract branch data from: call set_branch_data()
            # manually if compute_flows() is needed.
        else:
            if use_bridge is None:
                use_bridge = _have_bridge()

            if self._outer_loops:
                # the grid's own outer loops (see ScenarioSweepGPU's outer_loops)
                session = _cpp._make_is_outer_session_from_lsgrid(
                    grid, batch_size, int(nb_iter), _normalize_device(device), bool(auto_branch_data),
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
                self._inner = _InjectionSweepSolver._wrap_session(
                    session, max_iter_base=max_iter_base, tol_base=tol_base,
                    reordering_alg=_reordering_alg, matching_alg=_matching_alg,
                    pivot_epsilon_alg=_pivot_epsilon_alg)
            elif use_bridge:
                session = _cpp._make_is_session_from_lsgrid(
                    grid, bool(init_from_n_powerflow), batch_size, int(nb_iter),
                    int(max_iter_base), float(tol_base), _normalize_device(device),
                    bool(auto_branch_data),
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
                self._inner = _InjectionSweepSolver._wrap_session(
                    session, max_iter_base=max_iter_base, tol_base=tol_base,
                    reordering_alg=_reordering_alg, matching_alg=_matching_alg,
                    pivot_epsilon_alg=_pivot_epsilon_alg)
            else:
                d = extract_grid_arrays(grid, max_iter=max_iter_base, tol=tol_base)
                vinit = d["v_converged"] if init_from_n_powerflow else d["v_init"]

                self._inner = _InjectionSweepSolver(
                    d["Ybus"], vinit, d["Sbus"],
                    d["slack"], d["slack_weights"], d["pv"], d["pq"],
                    batch_size=batch_size, nb_iter=nb_iter,
                    max_iter_base=max_iter_base, tol_base=tol_base, device=device,
                    presolved_v=init_from_n_powerflow,
                    reordering_alg=_reordering_alg, matching_alg=_matching_alg,
                    pivot_epsilon_alg=_pivot_epsilon_alg,
                    ir_n_steps=_ir_n_steps,
                    debug_base_case=bool(debug_base_case),
                    # Python-array fallback: no C++ bridge to inherit the
                    # grid's algo config through, same as the tuple path.
                    scaling_max_voltage_change=bool(scaling_max_voltage_change),
                    max_dVa=0.5 if max_dVa is None else float(max_dVa),
                    max_dVm=0.1 if max_dVm is None else float(max_dVm))

                if auto_branch_data:
                    branch_args, _, _ = extract_branch_data(grid)
                    self._inner.set_branch_data(*branch_args)

        # Snapshot the load/gen -> solver-bus wiring so set_injections_from_
        # elements() can assemble Sbus itself.  Taken *after* the session is
        # built: the Python-fallback path re-solves the grid inside
        # extract_grid_arrays(), and the constant term must be derived from the
        # same base Sbus the session was seeded with.  We keep the snapshot
        # rather than the grid (unlike contingency_analysis/acpf_nr, which keep
        # `self._grid`) so the session stays independent of the grid object.
        if isinstance(grid, (tuple, list)):
            self._elements = None   # no loads/generators to read
            self._grid = None
        else:
            # The grid itself is kept ONLY for set_bus_q_capability_from_grid()
            # (the plan of compute_physical_violations is built by lightsim2grid's
            # own build_bus_q_plan); everything else reads the snapshot below.
            self._grid = grid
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

        self._apply_physical_checks_kwargs(compute_physical_violations)

    # ------------------------------------------------------------------ spec
    def set_branch_data(self, branch_from: IntArray, branch_to: IntArray,
                        yff_eff: ComplexArray, yft_eff: ComplexArray,
                        ytf_eff: ComplexArray, ytt_eff: ComplexArray,
                        bus_vn_kv: FloatArray, sn_mva: float) -> None:
        """Store π-model branch admittances (explicit-array mode only).

        Grid mode extracts this automatically (unless ``auto_branch_data``
        was set to False at construction); only needed when ``grid`` was an
        explicit-array tuple. Required before :meth:`compute_flows`.
        """
        self._inner.set_branch_data(branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff,
                                    bus_vn_kv, sn_mva)

    def set_injections(self, p_mw: ArrayLike, q_mvar: ArrayLike, sn_mva: float) -> None:
        """Store the (n_scenarios, n_bus) MW / MVAr injection arrays.

        ``p_mw``/``q_mvar`` are *net per-bus* injections in **AC-solver** bus
        numbering.  Prefer :meth:`set_injections_from_elements` when ``grid``
        is a lightsim2grid grid — it takes per-element data and does this
        assembly for you.
        """
        # per-bus injections carry no per-generator set-point: the slack
        # active-power check falls back to the grid's own targets
        self._gen_p_rows = None
        self._push_gen_p_targets()
        self._inner.set_injections(p_mw, q_mvar, sn_mva)
        if self._outer_loops:
            self._inner._s.set_outer_gen_p_rows([])

    def set_injections_from_elements(self, load_p: ArrayLike, load_q: ArrayLike,
                                     gen_p: ArrayLike) -> None:
        """Store per-element injections, mirroring lightsim2grid's own batch API.

        Same inputs as lightsim2grid's ``TimeSeries.compute_Vs``: one row per
        step (scenario), one column per element.  Sbus is assembled here on the
        CPU by reading which AC-solver bus each load / generator sits on, so
        callers never touch solver bus numbering.

        Parameters
        ----------
        load_p, load_q : (n_steps, n_loads) — MW / MVAr per load.  Loads
            **subtract** ``P + jQ`` from their bus (lightsim2grid convention).
        gen_p : (n_steps, n_gens) — MW per generator, **added** to its bus.
            Generator Q is not an input: for a voltage-regulating generator it
            is a solver output, and for a non-regulating ("PQ") one it is held
            at the grid's own target (see Notes).

        Notes
        -----
        Everything the three arrays do not vary — HVDC converter stations,
        static generators, storages, REACTIVE_POWER-mode SVCs, and the Q of
        non-regulating generators — is carried through in a constant term
        snapshotted from the grid at construction.  Feeding the grid's own base
        values therefore reproduces the base case exactly.

        Disconnected loads / generators are ignored, whatever their column
        holds.  A *connected* element sitting on a bus the solver dropped is an
        error, as it is in lightsim2grid.

        The wiring is snapshotted at construction: mutating the grid afterwards
        (``change_bus_load``, ``deactivate_gen``, topology changes) does not
        propagate — build a new ``InjectionSweepGPU`` instead.
        """
        if self._elements is None:
            raise RuntimeError(
                "set_injections_from_elements() needs a lightsim2grid grid; "
                "explicit-array (tuple) mode has no loads/generators to read. "
                "Use set_injections(p_mw, q_mvar, sn_mva) instead.")
        p_mw, q_mvar = build_bus_injections(self._elements,
                                            load_p, load_q, gen_p)
        self._inner.set_injections(p_mw, q_mvar, self._elements.sn_mva)
        # the slack active-power check needs each row's own generator
        # set-points (see PhysicalChecksFacadeMixin._push_gen_p_targets)
        self._gen_p_rows = np.asarray(gen_p, dtype=np.float64)
        self._push_gen_p_targets()
        # ... and the outer loops start from them (DistributedSlack's units,
        # ReactiveLimits' capability curves)
        if self._outer_loops:
            self._inner._s.set_outer_gen_p_rows(np.ascontiguousarray(self._gen_p_rows))

    @property
    def outer_loops_backend(self) -> OuterLoopsBackend:
        """str: where the outer loops run, ``"host"`` or ``"device"`` (construction-time only)."""
        return self._outer_loops_backend

    @property
    def outer_loops(self) -> bool:
        """bool: whether the grid's own outer loops run on every row (see
        :class:`ScenarioSweepGPU`'s ``outer_loops``)."""
        return self._outer_loops

    def get_outer_results(self) -> list[OuterRowResult]:
        """Per row, the outcome of its outer loops (see
        :meth:`ScenarioSweepGPU.get_outer_results`). Needs ``outer_loops=True``."""
        if not self._outer_loops:
            raise RuntimeError("get_outer_results() needs outer_loops=True")
        return self._inner._s.get_outer_results()

    def set_gen_v(self, gen_v: ArrayLike) -> None:
        """Store per-scenario generator target voltage magnitude (vm_pu, NOT kV).

        Mirrors lightsim2grid's ``modify_gen_v``: unlike
        :meth:`set_injections_from_elements`, this does NOT feed Sbus at
        all -- a PV/slack bus's magnitude is never part of Newton-Raphson's
        unknown vector, so it never moves during a solve once seeded. This
        only re-seeds ``|V|`` at each generator's own AC-solver bus,
        immediately before that scenario's solve, keeping whatever angle is
        already seeded there.

        Parameters
        ----------
        gen_v : (n_scenarios, n_gens) — target vm_pu per generator,
            row-aligned with :meth:`set_injections_from_elements` /
            :meth:`set_injections`. NaN leaves that (scenario, generator)
            untouched. A column acts on the bus its generator REGULATES
            (``regulated_bus_id``, ``InjectionElements.gen_v_bus``): when that
            bus's magnitude is fixed (PV / slack) |V| is re-seeded there; when
            a VoltageControl group regulates it (a remote regulator) the value
            is that group's set-point for the row. A disconnected,
            non-regulating (``voltage_regulator_on`` False, even when
            co-located with a regulating one) or treated-as-off generator's
            column is ignored, like lightsim2grid's own ``set_vm`` skips. Left
            unset entirely (the default), every scenario keeps the grid's own
            base-case voltage. Raises ``ValueError`` when a row asks one bus
            for two different magnitudes (two connected generators regulating
            it with set-points further apart than
            ``gpusim2grid._ls2g_utils.GEN_V_CONFLICT_TOL``, or one differing
            from the set-point of an SVC / hvdc station of the same control
            group): no V satisfies both.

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
        gen_v_arr = np.ascontiguousarray(gen_v, dtype=np.float64)
        # always filled by extract_injection_elements (None only as a dataclass default)
        gen_v_bus = cast("IntArray", self._elements.gen_v_bus)
        bad = conflicting_gen_v_rows(gen_v_arr, gen_v_bus, self._inner.is_vm_fixed_bus,
                                     vc_group_of_bus=self._inner.vc_group_of_bus,
                                     vc_pinned_v_set=self._inner.vc_pinned_v_set)
        if bad.any():
            rows = np.flatnonzero(bad)
            raise ValueError(
                f"set_gen_v: rows {rows[:10].tolist()}{'...' if rows.size > 10 else ''} "
                "ask one bus for two different voltage magnitudes (two connected "
                "generators regulating the same bus with different set-points): no V "
                "satisfies both. Give co-located generators the same vm_pu, or "
                "NaN for all but one of them.")
        self._inner.set_gen_v(gen_v_arr, gen_v_bus)
        self._gen_v = gen_v_arr
        self._push_gen_pv_release_targets()

    def compute(self) -> CapsuleType:
        """Solve every scenario; return DLPack (n_scenarios, n_bus) complex.

        The capsule aliases live GPU memory; clone before the next ``compute()``
        for a snapshot.  Residuals are cached for :meth:`last_residuals`.
        """
        self._inner.run()
        self._last_residuals = self._inner.residuals
        return self._inner.v_results_dlpack()

    def last_residuals(self) -> NDArray[Any]:
        """``‖F‖∞`` per scenario from the most recent :meth:`compute`."""
        if self._last_residuals is None:
            raise RuntimeError("Call compute() before last_residuals().")
        return self._last_residuals.to_numpy()

    def compute_flows(self) -> None:
        """Compute branch currents (``or_amps`` / ``ex_amps``) after compute()."""
        self._inner.compute_flows()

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
    def reordering_alg(self) -> str | ReorderingAlg:
        """cuDSS CUDSS_CONFIG_REORDERING_ALG choice (str). Takes effect on the
        next compute() (which always reruns cuDSS ANALYSIS). One of 'default'
        (default), 'amd', 'nested_dissection', 'none'. 'btf_colamd'/'colamd'
        are rejected by cuDSS (CUDSS_STATUS_NOT_SUPPORTED) in this class's
        uniform-batch mode -- they only work on AcPfGPU's single-system solve."""
        return self._inner.reordering_alg

    @reordering_alg.setter
    def reordering_alg(self, value: ReorderingAlgorithmLike | ReorderingAlg) -> None:
        self._inner.reordering_alg = value

    @property
    def matching_alg(self) -> str | MatchingAlg:
        """cuDSS CUDSS_CONFIG_MATCHING_ALG choice (str). Takes effect on the
        next compute() (which always reruns cuDSS ANALYSIS). 'none' (default)
        is the only value cuDSS accepts in this class's uniform-batch mode --
        every other value raises RuntimeError (CUDSS_STATUS_NOT_SUPPORTED)."""
        return self._inner.matching_alg

    @matching_alg.setter
    def matching_alg(self, value: MatchingAlgorithmLike | MatchingAlg) -> None:
        self._inner.matching_alg = value

    @property
    def pivot_epsilon_alg(self) -> str | PivotEpsilonAlg:
        """cuDSS CUDSS_CONFIG_PIVOT_EPSILON_ALG choice (str). Takes effect on
        the next compute() (which always reruns cuDSS ANALYSIS). One of
        'default' (default), 'scaled', 'static'."""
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
    def solver(self) -> _InjectionSweepSolver:
        """The underlying :class:`_InjectionSweepSolver` (escape hatch)."""
        return self._inner

    # --------------------------------------------------------------- factory
    @classmethod
    def from_pandapower(cls, net: pandapowerNet, solver_type: str = "KLU",
                        **kwargs: Any) -> InjectionSweepGPU:
        grid = grid_from_pandapower(net, solver_type=solver_type)
        return cls(grid, **kwargs)
