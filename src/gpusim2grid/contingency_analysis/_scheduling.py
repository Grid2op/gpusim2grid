# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Scheduling of the batched solves: chunked (every row runs ``nb_iter``
Newton iterations) or continuous (a row leaves as soon as it is done and its
slot is refilled from the queue), and the per-row outcome of a run.

Workload-agnostic like ``_limit_violations.py``: the three batch engines and
facades share it (``SchedulingEngineMixin`` expects ``self._s``, the compiled
session; ``SchedulingFacadeMixin`` expects ``self._inner``, the engine). See
docs/dev_notes/continuous_batching.md.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable, Mapping, Sequence
from enum import IntEnum
from typing import TYPE_CHECKING, Any, Generic, Literal, NoReturn, TypeAlias, TypeVar, cast, overload

import numpy as np

from .._gpusim2grid import BatchScheduling as _BatchScheduling
from .._gpusim2grid import LinearSolver as _LinearSolver
from .._gpusim2grid import check_own_lu_config as _check_own_lu_config
from .._gpusim2grid import is_fp32 as _is_fp32

if TYPE_CHECKING:
    from .._gpusim2grid import (
        ContingencyAnalysisSession,
        InjectionSweepSession,
        MatchingAlg,
        ReorderingAlg,
        ScenarioSweepSession,
        TailCalibration,
        TailConfig,
        UnrealisticVoltage,
        _MultiGridContingencySession,
    )
    from .._options import (
        CudssTailArg,
        CudssTailOptions,
        Diagnostics,
        DiagnosticsArg,
        DiagnosticsReport,
        OptionsReport,
        OwnLuOptions,
        OwnLuOptionsArg,
        OwnLuTailArg,
        OwnLuTailOptions,
        RunContext,
    )
    from .._typing import IntArray, IntLike, NDArray
    from ..enums import (
        LinearSolverKindLike,
        LinearSolverKindName,
        MatchingAlgorithmLike,
        ReorderingAlgorithmLike,
        SchedulingLike,
        SchedulingName,
    )
    from ._limit_violations import LimitViolation

    #: a ``scheduling`` value: its name, a :class:`~gpusim2grid.enums.Scheduling` member or
    #: the compiled enum
    SchedulingArg: TypeAlias = SchedulingLike | _BatchScheduling
    #: a ``linear_solver`` value; None is the process default
    LinearSolverArg: TypeAlias = LinearSolverKindLike | _LinearSolver | None

# keyed by str: a ``Scheduling`` / ``LinearSolverKind`` member is its string
_SCHEDULING_MAP: dict[str, _BatchScheduling] = {
    "chunked":    _BatchScheduling.Chunked,
    "continuous": _BatchScheduling.Continuous,
}
_SCHEDULING_NAME = cast("dict[_BatchScheduling, SchedulingName]", {v: k for k, v in _SCHEDULING_MAP.items()})

# strategies the continuous schedule refuses (see check_continuous_scheduling
# in batch_pf_driver.cuh, which raises at run() whatever the order of the
# settings)
_CONTINUOUS_REFUSED_STRATEGIES: tuple[str, ...] = ("direct_iter0_only", "direct_refactor_every_n")


_LINEAR_SOLVER_MAP: dict[str, _LinearSolver] = {
    "cudss":  _LinearSolver.Cudss,
    "own_lu": _LinearSolver.OwnLu,
}
_LINEAR_SOLVER_NAME = cast("dict[_LinearSolver, LinearSolverKindName]",
                           {v: k for k, v in _LINEAR_SOLVER_MAP.items()})


def resolve_linear_solver(value: LinearSolverArg) -> _LinearSolver:
    """'cudss' / 'own_lu' (or the LinearSolver enum) -> enum; None -> the process default
    (gpusim2grid.set_default_options), else 'cudss'."""
    if value is None:
        from .._options import get_default_options
        return _LINEAR_SOLVER_MAP[get_default_options().get("linear_solver", "cudss")]
    if isinstance(value, _LinearSolver):
        return value
    if value not in _LINEAR_SOLVER_MAP:
        raise ValueError(f"Unknown linear_solver {value!r}. Choose from: {list(_LINEAR_SOLVER_MAP)}")
    return _LINEAR_SOLVER_MAP[value]


def check_linear_solver_args(
    linear_solver: LinearSolverArg,
    reordering_alg: ReorderingAlgorithmLike | ReorderingAlg | None = None,
    matching_alg: MatchingAlgorithmLike | MatchingAlg | None = None,
) -> None:
    """Facade constructors: refuse what ``linear_solver='own_lu'`` cannot
    take before any base case is solved (ValueError). None = the default."""
    from . import _resolve_matching_alg, _resolve_reordering_alg
    if resolve_linear_solver(linear_solver) == _LinearSolver.OwnLu:
        _check_own_lu_config(_resolve_reordering_alg("default" if reordering_alg is None else reordering_alg),
                             _resolve_matching_alg("none" if matching_alg is None else matching_alg))


class RowStatus(IntEnum):
    """Outcome of one row of a batched solve (``get_row_status()``); mirrors
    the C++ ``RowStatus`` (contingency/row_status.hpp)."""
    #: ``||F||inf < tol``
    CONVERGED = 0
    #: the ``nb_iter`` budget used up, residual finite but ``>= tol``
    MAX_ITER = 1
    #: residual not finite
    DIVERGED = 2
    #: dropped by the pre-check (would disconnect the grid, strands the angle
    #: reference, ...), never solved
    NOT_SIMULATED = 3
    #: the outer loops (``outer_loops=True``): a loop failed, e.g. a slack
    #: mismatch it could not share (lightsim2grid's ``OuterLoopStatus.FAILED``)
    OUTER_FAILED = 4
    #: the outer loops: ``max_outer_iterations`` reached (``UNSTABLE``)
    OUTER_UNSTABLE = 5
    #: the outer loops: converged to an unrealistic voltage
    UNREALISTIC = 6


# the rows the outer loops gave up on: their last inner solve converged, so the violation
# kernel scanned a state no engine accepts (get_violations reports them as diverged)
OUTER_FAILURE_STATUSES: frozenset[RowStatus] = frozenset(
    (RowStatus.OUTER_FAILED, RowStatus.OUTER_UNSTABLE, RowStatus.UNREALISTIC))


def outer_failure_violations(
    status: int,
    unrealistic: Sequence[UnrealisticVoltage] = (),
    bus_id: Callable[[int], int] | None = None,
) -> list[LimitViolation]:
    """The violations of a row the outer loops gave up on (``status`` in
    OUTER_FAILURE_STATUSES), as lightsim2grid's batch reports them (1.3.2): one GRID
    entry naming why -- OUTER_LOOP_FAILED for a failed loop, UNREALISTIC_STATE for a
    state rejected on its voltages, DIVERGENCE for max_outer_iterations (its
    TooManyIterations) -- then, for an unrealistic state, one BUS UNREALISTIC_STATE entry
    per bus in ``unrealistic`` (``OuterRowResult.unrealistic_voltages``): value its
    voltage and limit the bound it crossed, kV. ``bus_id`` maps the record's solver bus
    (the identity when None)."""
    from ._limit_violations import LimitViolation, LimitViolationType, ViolationElementType

    nan = float("nan")
    s = RowStatus(int(status))
    if s == RowStatus.OUTER_FAILED:
        kind = LimitViolationType.OUTER_LOOP_FAILED
    elif s == RowStatus.UNREALISTIC:
        kind = LimitViolationType.UNREALISTIC_STATE
    else:
        kind = LimitViolationType.DIVERGENCE
    out = [LimitViolation(ViolationElementType.GRID, -1, 0, kind, nan, nan)]
    if s == RowStatus.UNREALISTIC:
        for u in unrealistic:
            bus = int(u.bus_id) if bus_id is None else bus_id(int(u.bus_id))
            vn = float(u.vn_kv)
            out.append(LimitViolation(ViolationElementType.BUS, bus, 0, LimitViolationType.UNREALISTIC_STATE,
                                      float(u.vm_pu) * vn, float(u.limit_pu) * vn))
    return out


def unrealistic_voltages_by_row(
    session: ContingencyAnalysisSession | InjectionSweepSession | ScenarioSweepSession
    | _MultiGridContingencySession,
    status: Sequence[int] | IntArray,
) -> dict[int, list[UnrealisticVoltage]]:
    """Per row rejected as unrealistic (``status``), the buses it was rejected on:
    {} without one, so get_outer_results() is only read when it is needed."""
    rows = [i for i, s in enumerate(status) if int(s) == int(RowStatus.UNREALISTIC)]
    if not rows:
        return {}
    results = session.get_outer_results()
    return {i: list(results[i].unrealistic_voltages) for i in rows if i < len(results)}


def outer_failure_rows(
    session: ContingencyAnalysisSession | InjectionSweepSession | ScenarioSweepSession, n_rows: int
) -> NDArray[np.bool_]:
    """(n_rows,) bool ndarray: the rows the outer loops gave up on (OUTER_FAILURE_STATUSES).
    Their last inner solve converged, but lightsim2grid keeps no state for them: no
    violation is counted, nothing is truncated and they are not converged."""
    status = np.asarray(session.get_row_status(), dtype=int)
    out = np.zeros(int(n_rows), dtype=bool)
    m = min(len(status), out.shape[0])
    out[:m] = np.isin(status[:m], [int(s) for s in OUTER_FAILURE_STATUSES])
    return out


def default_tol() -> float:
    """Per unit: 1e-8 in double precision; 1e-3 in an FP32 build, whose
    residual floor is around 1e-4 already on case118 (with a tighter tol the
    rows near it would end MAX_ITER)."""
    return 1e-3 if _is_fp32 else 1e-8


def resolve_scheduling(value: SchedulingArg) -> _BatchScheduling:
    """'chunked' / 'continuous' (or the BatchScheduling enum) -> enum."""
    if isinstance(value, _BatchScheduling):
        return value
    if value not in _SCHEDULING_MAP:
        raise ValueError(f"Unknown scheduling {value!r}. Choose from: {list(_SCHEDULING_MAP)}")
    return _SCHEDULING_MAP[value]


class _Removed:
    """A name this version removed: reading, assigning or calling it raises AttributeError
    naming what replaced it, instead of an assignment silently creating a plain attribute
    that nothing reads (``ca.tail_max_groups = 0`` left the tail on)."""

    name: str

    def __init__(self, replacement: str) -> None:
        self.replacement = replacement

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    def _error(self) -> AttributeError:
        return AttributeError(f"{self.name} was removed: {self.replacement}")

    @overload
    def __get__(self, obj: None, objtype: type | None = None) -> _Removed: ...
    @overload
    def __get__(self, obj: object, objtype: type | None = None) -> NoReturn: ...

    def __get__(self, obj: object | None, objtype: type | None = None) -> _Removed:
        if obj is None:
            return self
        raise self._error()

    def __set__(self, obj: object, value: object) -> NoReturn:
        raise self._error()


_TAIL_SETTING_GONE = ("the continuous tail has one setting per linear solver, cudss_tail="
                      "CudssTailOptions(enabled, group_size, nb_groups) and own_lu_tail="
                      "OwnLuTailOptions(enabled, decrease_start_free_slots, decrease_step_size); "
                      "e.g. ca.cudss_tail = {'nb_groups': mg, 'group_size': G}")
_CALIBRATE_GONE = "use calibrate_tail_cudss() (cuDSS only; its result's max_groups is nb_groups)"


class _RemovedTailNames:
    """The tail settings this version replaced (both mixins)."""
    tail_max_groups = _Removed(_TAIL_SETTING_GONE)
    tail_group_size = _Removed(_TAIL_SETTING_GONE)
    calibrate_tail_max_groups = _Removed(_CALIBRATE_GONE)


#: the compiled session of an engine carrying :class:`SchedulingEngineMixin`
_SchedSession = TypeVar("_SchedSession", "ContingencyAnalysisSession", "InjectionSweepSession",
                        "ScenarioSweepSession", "_MultiGridContingencySession")


def positive_int(name: str, value: IntLike) -> int:
    """``int(value)``, refused below 1 (ValueError naming the option)."""
    v = int(value)
    if v < 1:
        raise ValueError(f"{name} must be >= 1, got {v}")
    return v


class SchedulingEngineMixin(_RemovedTailNames, Generic[_SchedSession]):
    """For the engine classes (``_ContingencyAnalysisSolver`` & co): expects
    ``self._s`` to be the compiled session and ``self.strategy`` its strategy
    name. Generic in that session's type (``SchedulingEngineMixin[ScenarioSweepSession]``)."""

    _s: _SchedSession

    def _init_scheduling(self, scheduling: SchedulingArg = "chunked", nb_iter_per_round: int = 1,
                         tol: float | None = None) -> None:
        self.nb_iter_per_round = nb_iter_per_round
        self.tol = tol
        self.scheduling = scheduling

    @property
    def batch_size(self) -> int:
        """int (>= 1): rows solved together (chunked: the chunk size; continuous: the
        slots). Takes effect on the next run()."""
        return self._s.batch_size

    @batch_size.setter
    def batch_size(self, value: int) -> None:
        self._s.batch_size = positive_int("batch_size", value)

    @property
    def nb_iter(self) -> int:
        """int (>= 1): Newton iterations of a row (with the outer loops: of each inner
        solve). Takes effect on the next run()."""
        return self._s.nb_iter

    @nb_iter.setter
    def nb_iter(self, value: int) -> None:
        self._s.nb_iter = positive_int("nb_iter", value)

    @property
    def scheduling(self) -> SchedulingName:
        """``'chunked'`` (default: ``ceil(n_rows / batch_size)`` chunks, every
        row runs exactly ``nb_iter`` iterations) or ``'continuous'``
        (``batch_size`` slots; every ``nb_iter_per_round`` iterations a row
        that converged (``residual < tol``), diverged or used its ``nb_iter``
        budget leaves and its slot is refilled at once). Continuous refuses
        the ``'direct_iter0_only'`` / ``'direct_refactor_every_n'`` strategies.
        Takes effect on the next run()."""
        return _SCHEDULING_NAME[self._s.scheduling]

    @scheduling.setter
    def scheduling(self, value: SchedulingArg) -> None:
        sched = resolve_scheduling(value)
        strategy = getattr(self, "strategy", None)
        if sched == _BatchScheduling.Continuous and strategy in _CONTINUOUS_REFUSED_STRATEGIES:
            raise ValueError(
                f"scheduling='continuous' does not support strategy {strategy!r}")
        self._s.scheduling = sched

    @property
    def nb_iter_per_round(self) -> int:
        """Continuous scheduling: Newton iterations every slot runs between two
        convergence checks (k >= 1; a row then runs a multiple of k
        iterations, at least k). Takes effect on the next run()."""
        return self._s.nb_iter_per_round

    @nb_iter_per_round.setter
    def nb_iter_per_round(self, value: int) -> None:
        value = int(value)
        if value < 1:
            raise ValueError("nb_iter_per_round must be >= 1")
        self._s.nb_iter_per_round = value

    @property
    def cudss_tail(self) -> CudssTailOptions:
        """:class:`gpusim2grid.CudssTailOptions`: the continuous tail with
        ``linear_solver='cudss'`` -- once the queue is empty the batch shrinks to the live
        rows by whole groups of ``group_size`` slots (one more cuDSS handle of
        ``group_size`` matrices cycled over them), once they fit in ``nb_groups`` groups
        (default ``floor((slots / 2) / group_size)``: half the batch free). A field left
        None takes its default. Assign a CudssTailOptions, a dict of its fields or None
        (every default); the object itself is kept, so changing one of its fields takes
        effect on the next run (no new driver). Kept whatever the linear solver: it applies
        when the run's is cuDSS. :meth:`effective_options` shows what a run did."""
        if self._cudss_tail is None:
            from .._options import CudssTailOptions
            self._cudss_tail = CudssTailOptions()
        return self._cudss_tail

    @cudss_tail.setter
    def cudss_tail(self, value: CudssTailArg) -> None:
        from .._options import coerce_cudss_tail
        self._cudss_tail = coerce_cudss_tail(value)

    @property
    def own_lu_tail(self) -> OwnLuTailOptions:
        """:class:`gpusim2grid.OwnLuTailOptions`: the continuous tail with
        ``linear_solver='own_lu'`` -- once the queue is empty the batch starts decreasing
        when ``decrease_start_free_slots`` slots are free, then by ``decrease_step_size``
        slots at a time (``S - f``, ``S - f - k``, ..., then 1), its linear solve one call on
        the forward solver's first matrices. Default 1 and 1: as soon as a slot is free, to
        the live rows. A field left None takes its default. Assign an OwnLuTailOptions, a
        dict of its fields or None; the object itself is kept (next run, no new driver).
        Kept whatever the linear solver: it applies when the run's is the own LU."""
        if self._own_lu_tail is None:
            from .._options import OwnLuTailOptions
            self._own_lu_tail = OwnLuTailOptions()
        return self._own_lu_tail

    @own_lu_tail.setter
    def own_lu_tail(self, value: OwnLuTailArg) -> None:
        from .._options import coerce_own_lu_tail
        self._own_lu_tail = coerce_own_lu_tail(value)

    @property
    def linear_solver(self) -> LinearSolverKindName:
        """str: who factorizes and solves the batch Jacobians -- forward, the
        continuous tail and the adjoint; the base case always stays on cuDSS.

        - ``'cudss'`` (default): cuDSS's uniform batch.
        - ``'own_lu'`` (experimental): the batched LU of our own
          (docs/dev_notes/batched_lu_and_constrained_ordering.md). It never
          pivots: its elimination order is chosen on the host from
          :attr:`reordering_alg` -- ``'default'`` is lightsim2grid's constrained
          order when the grid declares ordering constraints (a row the outer
          loops switch by value keeps a valid pivot), started from the grid's
          own fill-reducing order (AMD or MinFill), AMD otherwise; ``'amd'``,
          ``'none'``, ``'ls2g_constrained'`` (same as the default),
          ``'ls2g_constrained_nd'`` and ``'ls2g_constrained_minfill'`` (MinFill
          whatever the grid's setting) are taken too. A pivot below ``1e-12 * max|J|``
          (``1e-5`` in an FP32 build) is clamped (counted by ``timings.cudss_npivots_*`` with
          ``diagnostics={'count_pivots': True}``);
          ``ir_n_steps`` refines. ``matching_alg`` must stay ``'none'``.

        None (the constructor's default) is the process default
        (:func:`gpusim2grid.set_default_options`), else ``'cudss'``, read at every run.

        Takes effect on the next run (a new driver)."""
        if self._linear_solver_origin != "argument":
            return _LINEAR_SOLVER_NAME[resolve_linear_solver(None)]
        return _LINEAR_SOLVER_NAME[self._s.linear_solver]

    @linear_solver.setter
    def linear_solver(self, value: LinearSolverArg) -> None:
        ls = resolve_linear_solver(value)
        self._check_own_lu(linear_solver=ls)
        self._s.linear_solver = ls
        # the run options report: None restores the default, anything else is an argument
        self._linear_solver_origin = "default" if value is None else "argument"

    @property
    def linear_solver_options(self) -> OwnLuOptions:
        """:class:`gpusim2grid.OwnLuOptions`: the options of ``linear_solver='own_lu'``
        (own LU top, its low-rank first steps, the pivot clamp, ...). A field left None
        is not given: its ``GPUSIM2GRID_*`` variable decides, else the built-in default;
        a given one wins over the variable. Assign an OwnLuOptions, a dict of its fields
        or None (nothing given). The object itself is kept: changing one of its fields
        takes effect on the next run, like assigning it (a new driver when the options
        change). :meth:`effective_options` shows what a run used."""
        if self._linear_solver_options is None:
            from .._options import OwnLuOptions
            self._linear_solver_options = OwnLuOptions()
        return self._linear_solver_options

    @linear_solver_options.setter
    def linear_solver_options(self, value: OwnLuOptionsArg) -> None:
        from .._options import coerce_own_lu_options
        self._linear_solver_options = coerce_own_lu_options(value)

    @property
    def diagnostics(self) -> Diagnostics:
        """:class:`gpusim2grid.Diagnostics`: the diagnostics that cost something (pivot
        counts, the profile of the outer loops and of the low-rank path, the low-rank
        residual check, the J dump), off by default. A field left None is not given: its
        ``GPUSIM2GRID_*`` variable decides. Assign a Diagnostics, a dict of its fields or
        None; the object itself is kept, so changing a field takes effect on the next run
        (a new driver when they change). What a run measured: :meth:`diagnostic_data`."""
        if self._diagnostics is None:
            from .._options import Diagnostics
            self._diagnostics = Diagnostics()
        return self._diagnostics

    @diagnostics.setter
    def diagnostics(self, value: DiagnosticsArg) -> None:
        from .._options import coerce_diagnostics
        self._diagnostics = coerce_diagnostics(value)

    def _resolved_tail_config(self, pd: Mapping[str, Any] | None = None) -> TailConfig:
        """The TailConfig of the next run: both tails, argument > process default > default."""
        from .._options import check_tail_options, process_default_values, resolve_tail_config
        for t in (self._cudss_tail, self._own_lu_tail):
            if t is not None:
                check_tail_options(t)
        return resolve_tail_config(self._cudss_tail, self._own_lu_tail,
                                   process_default_values() if pd is None else pd)

    def _push_run_options(self) -> None:
        """Right before a run: every solver option resolved once (argument, then the
        environment as it is now, then the default) into the complete config the session
        takes -- a field changed since it was assigned included --, and the timers' mode
        set. ValueError on a malformed variable or an out-of-range field. With
        linear_solver='cudss' the own LU options do nothing: their variables are not read
        (a stale or malformed one must not refuse the run; the report warns about it) and
        the session gets the default OwnLuConfig."""
        from .._gpusim2grid import OwnLuConfig, set_async_timers
        from .._options import (
            check_diagnostics,
            check_own_lu_options,
            process_default_values,
            resolve,
            resolve_diagnostics_config,
            resolve_own_lu_config,
        )
        pd = process_default_values()
        if self._linear_solver_origin != "argument":       # the process default may have changed
            ls = resolve_linear_solver(None)
            self._check_own_lu(linear_solver=ls)
            self._s.linear_solver = ls
        opts = self._linear_solver_options
        if opts is not None:
            check_own_lu_options(opts)
        self._s.own_lu_config = (resolve_own_lu_config(opts, os.environ, pd)
                                 if self._s.linear_solver == _LinearSolver.OwnLu else OwnLuConfig())
        if self._diagnostics is not None:
            check_diagnostics(self._diagnostics)
        self._s.diagnostics_config = resolve_diagnostics_config(self._diagnostics, os.environ, pd)
        self._s.tail_config = self._resolved_tail_config(pd)
        timers = resolve("async_timers", os.environ, process_default=pd.get("async_timers"))
        set_async_timers(bool(timers.value))

    # ------------------------------------------------------------ run options report
    _linear_solver_origin: Literal["default", "argument"] = "default"
    _linear_solver_options: OwnLuOptions | None = None
    _diagnostics: Diagnostics | None = None
    _cudss_tail: CudssTailOptions | None = None
    _own_lu_tail: OwnLuTailOptions | None = None
    _last_options: OptionsReport | None = None
    _last_diagnostics: DiagnosticsReport | None = None

    def _options_context(self) -> RunContext:
        from .._gpusim2grid import get_async_timers
        from .._options import (
            RunContext,
            diagnostics_arguments,
            own_lu_arguments,
            process_default_values,
            resolve,
            tail_arguments,
        )
        pd = process_default_values()
        arg = (_LINEAR_SOLVER_NAME[self._s.linear_solver] if self._linear_solver_origin == "argument"
               else None)
        ls = resolve("linear_solver", {}, argument=arg, process_default=pd.get("linear_solver"))
        return RunContext(ls, applied=self._s.get_linear_solver_applied(),
                          reordering_alg=self._s.reordering_alg.name,
                          arguments={**own_lu_arguments(self._linear_solver_options),
                                     **diagnostics_arguments(self._diagnostics),
                                     **tail_arguments(self._cudss_tail, self._own_lu_tail)},
                          process_defaults=pd, async_timers=get_async_timers(),
                          tail_applied=self._s.get_tail_applied())

    def _record_run_options(self) -> None:
        """Right after a run: the report of what it used and what it measured, kept here and
        stored in that run's timings (``timings.options`` / ``timings.diagnostics``,
        ``to_dict()["options"]`` / ``["diagnostics"]``)."""
        from .._options import DiagnosticsReport, build_report
        report = build_report(self._options_context())
        self._last_options = report
        self._s.set_run_options(report.to_records(), report.warnings)
        self._last_diagnostics = DiagnosticsReport(self._s.collect_diagnostics())

    def diagnostic_data(self) -> DiagnosticsReport:
        """:class:`gpusim2grid.DiagnosticsReport`: what the last run measured about itself
        -- the batch solvers' launch structure, the own LU top's low-rank path's counts
        (matrices classified, candidates, solved by columns...), and with
        :attr:`diagnostics` the outer-loop models' and the low-rank phases' wall times, the
        low-rank residuals. ``print()`` it for a table; the same entries travel with that
        run's timings (``timings.to_dict()["diagnostics"]``). Empty before the first run."""
        from .._options import DiagnosticsReport
        return self._last_diagnostics if self._last_diagnostics is not None else DiagnosticsReport()

    def effective_options(self) -> OptionsReport:
        """:class:`gpusim2grid.OptionsReport`: the options of the last run -- per option
        the requested value, its origin (``'argument'``, ``'process_default'``,
        ``'env_var'`` or ``'default'``: who set it, not whether it differs from the
        default), what the solver applied (``'-'``: no read-back, or that path did not
        run) and a note (e.g. why the low-rank path stayed off, how many matrices took
        it) -- and warnings for ``GPUSIM2GRID_*`` variables that are unknown or have no
        effect. ``print()`` it for a table; the same rows travel with that run's timings
        (``timings.to_dict()["options"]``). Before the first run: what the next run would
        be asked to use, nothing applied yet. See docs/dev_notes/run_options.md."""
        if self._last_options is not None:
            return self._last_options
        from .._options import build_report
        return build_report(self._options_context())

    def _check_own_lu(self, linear_solver: _LinearSolver | None = None,
                      reordering_alg: ReorderingAlg | None = None,
                      matching_alg: MatchingAlg | None = None) -> None:
        """ValueError if the session's settings, with the given ones (enums)
        replacing theirs, ask the own LU for what it cannot take: called by the
        setters before they assign, so a refused value changes nothing."""
        ls = self._s.linear_solver if linear_solver is None else linear_solver
        if ls != _LinearSolver.OwnLu:
            return
        _check_own_lu_config(self._s.reordering_alg if reordering_alg is None else reordering_alg,
                             self._s.matching_alg if matching_alg is None else matching_alg)

    def calibrate_tail_cudss(self, n_repeat: int = 5, batch_size: int | None = None,
                             group_size: int | None = None) -> TailCalibration:
        """Measure a :attr:`cudss_tail` ``nb_groups`` for this grid on this GPU: the base
        case's Jacobian refactorized and solved ``n_repeat`` times with cuDSS on a handle of
        ``batch_size`` matrices (None: :attr:`batch_size`) and on one of ``group_size``
        matrices (None: the cuDSS tail's, 15 by default). Returns the ``TailCalibration``
        (``t_full_ms``, ``t_group_ms``, ``nb_groups = floor(t_full_ms / t_group_ms)``: the
        tail's groups pay while they cost less than the full batch); sets nothing --
        assign it yourself (``ca.cudss_tail.nb_groups = c.nb_groups``): a run never
        calibrates, it must not depend on timings. cuDSS whatever :attr:`linear_solver`:
        the own LU's tail needs no measurement (:attr:`own_lu_tail`). The tail also runs the
        Newton kernels on fewer slots, so the value is conservative. Allocates
        ``batch_size`` systems and their factors while it runs."""
        g = self._resolved_tail_config().cudss.group_size if group_size is None else int(group_size)
        if g < 1:
            raise ValueError("group_size must be >= 1")
        # the multi-grid facade overrides this method: its session has no calibration
        s = cast("ContingencyAnalysisSession | InjectionSweepSession | ScenarioSweepSession", self._s)
        return s.calibrate_tail_cudss(int(n_repeat), -1 if batch_size is None else int(batch_size), g)

    @property
    def tol(self) -> float:
        """A row has converged when ``||F||inf < tol``, the residual in per unit
        (what ``residuals`` / ``last_residuals()`` report and ``violation_tol``
        compares): decides when it leaves (continuous) and its
        :class:`RowStatus` (both schedules). lightsim2grid's comparison, but
        not its unit: its ``tol`` is in MVA (``||F||inf < tol / sn_mva``).
        ``None`` restores the default (1e-8, 1e-3 in an FP32 build). Takes
        effect on the next run()."""
        return self._s.tol

    @tol.setter
    def tol(self, value: float | None) -> None:
        tol = default_tol() if value is None else float(value)
        if not (tol > 0.0 and np.isfinite(tol)):
            raise ValueError("tol must be a positive finite number")
        self._s.tol = tol

    def get_row_iterations(self) -> NDArray[np.int64]:
        """(n_rows,) int ndarray: Newton iterations each row ran in the last
        run() (``nb_iter`` for every simulated row of a chunked run; a
        multiple of ``nb_iter_per_round`` in a continuous one; 0 for a row
        never simulated)."""
        return np.asarray(self._s.get_row_iterations(), dtype=np.int64)

    def get_row_status(self) -> NDArray[np.int64]:
        """(n_rows,) int ndarray of :class:`RowStatus` codes of the last
        run()."""
        return np.asarray(self._s.get_row_status(), dtype=np.int64)

    def _warn_tol_above_violation_tol(self) -> None:
        vt = getattr(self, "violation_tol", None)
        if (vt is not None and self.scheduling == "continuous"
                and getattr(self, "compute_limit_violations", False) and self.tol > vt):
            warnings.warn(
                f"tol ({self.tol:g}) > violation_tol ({vt:g}): a row that leaves "
                "CONVERGED with a residual above violation_tol still gets a DIVERGENCE "
                "record", RuntimeWarning, stacklevel=3)


#: the engine of a facade carrying :class:`SchedulingFacadeMixin`
_SchedEngine = TypeVar("_SchedEngine", bound="SchedulingEngineMixin[Any]")


class SchedulingFacadeMixin(_RemovedTailNames, Generic[_SchedEngine]):
    """For the ``*GPU`` facades: expects ``self._inner`` (an engine carrying
    :class:`SchedulingEngineMixin`). Generic in the engine's type
    (``SchedulingFacadeMixin[_ScenarioSweepSolver]``)."""

    _inner: _SchedEngine

    @property
    def batch_size(self) -> int:
        """See :attr:`SchedulingEngineMixin.batch_size`. A constructor argument (default
        512); set it between two :meth:`compute` calls to sweep batch sizes."""
        return self._inner.batch_size

    @batch_size.setter
    def batch_size(self, value: int) -> None:
        self._inner.batch_size = value

    @property
    def nb_iter(self) -> int:
        """See :attr:`SchedulingEngineMixin.nb_iter`."""
        return self._inner.nb_iter

    @nb_iter.setter
    def nb_iter(self, value: int) -> None:
        self._inner.nb_iter = value

    def effective_options(self) -> OptionsReport:
        """See :meth:`SchedulingEngineMixin.effective_options`."""
        return self._inner.effective_options()

    def diagnostic_data(self) -> DiagnosticsReport:
        """See :meth:`SchedulingEngineMixin.diagnostic_data`."""
        return self._inner.diagnostic_data()

    @property
    def diagnostics(self) -> Diagnostics:
        """See :attr:`SchedulingEngineMixin.diagnostics`."""
        return self._inner.diagnostics

    @diagnostics.setter
    def diagnostics(self, value: DiagnosticsArg) -> None:
        self._inner.diagnostics = value

    @property
    def linear_solver_options(self) -> OwnLuOptions:
        """See :attr:`SchedulingEngineMixin.linear_solver_options`."""
        return self._inner.linear_solver_options

    @linear_solver_options.setter
    def linear_solver_options(self, value: OwnLuOptionsArg) -> None:
        self._inner.linear_solver_options = value

    @property
    def linear_solver(self) -> LinearSolverKindName:
        """See :attr:`SchedulingEngineMixin.linear_solver`."""
        return self._inner.linear_solver

    @linear_solver.setter
    def linear_solver(self, value: LinearSolverArg) -> None:
        self._inner.linear_solver = value

    @property
    def scheduling(self) -> SchedulingName:
        """See :attr:`SchedulingEngineMixin.scheduling`."""
        return self._inner.scheduling

    @scheduling.setter
    def scheduling(self, value: SchedulingArg) -> None:
        self._inner.scheduling = value

    @property
    def nb_iter_per_round(self) -> int:
        """See :attr:`SchedulingEngineMixin.nb_iter_per_round`."""
        return self._inner.nb_iter_per_round

    @nb_iter_per_round.setter
    def nb_iter_per_round(self, value: int) -> None:
        self._inner.nb_iter_per_round = value

    @property
    def cudss_tail(self) -> CudssTailOptions:
        """See :attr:`SchedulingEngineMixin.cudss_tail`."""
        return self._inner.cudss_tail

    @cudss_tail.setter
    def cudss_tail(self, value: CudssTailArg) -> None:
        self._inner.cudss_tail = value

    @property
    def own_lu_tail(self) -> OwnLuTailOptions:
        """See :attr:`SchedulingEngineMixin.own_lu_tail`."""
        return self._inner.own_lu_tail

    @own_lu_tail.setter
    def own_lu_tail(self, value: OwnLuTailArg) -> None:
        self._inner.own_lu_tail = value

    def calibrate_tail_cudss(self, n_repeat: int = 5, batch_size: int | None = None,
                             group_size: int | None = None) -> TailCalibration:
        """See :meth:`SchedulingEngineMixin.calibrate_tail_cudss`."""
        return self._inner.calibrate_tail_cudss(n_repeat, batch_size, group_size)

    @property
    def tol(self) -> float:
        """See :attr:`SchedulingEngineMixin.tol`."""
        return self._inner.tol

    @tol.setter
    def tol(self, value: float | None) -> None:
        self._inner.tol = value

    def get_row_iterations(self) -> NDArray[np.int64]:
        """(n_rows,) int ndarray: Newton iterations each row ran in the last
        compute() (see :meth:`SchedulingEngineMixin.get_row_iterations`)."""
        return self._inner.get_row_iterations()

    def get_row_status(self) -> NDArray[np.int64]:
        """(n_rows,) int ndarray of :class:`RowStatus` codes of the last
        compute()."""
        return self._inner.get_row_status()
