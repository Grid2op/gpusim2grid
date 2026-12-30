# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""``MultiGridContingencyAnalysisGPU``: the contingencies of P grids in one GPU batch."""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, TypeAlias, TypeVar, cast

import numpy as np

from .. import _gpusim2grid as _cpp
from .._outer_loops import OuterLoopsBackend
from ..contingency_analysis._limit_violations import LimitViolation, LimitViolationType, ViolationElementType
from ..contingency_analysis._scheduling import (
    OUTER_FAILURE_STATUSES,
    SchedulingEngineMixin,
    outer_failure_violations,
    resolve_scheduling,
    unrealistic_voltages_by_row,
)
from ..contingency_analysis._strategies import ResultRows, StrategyCondition
from ..contingency_analysis._violation_threshold import check_threshold
from ._rows import GRID_ENDS, GridRows, RowMoves, element_rows
from ._union import BranchKey, GridKeys, GridUnion, grid_keys

if TYPE_CHECKING:
    from .._gpusim2grid import BatchTimings, OuterRowResult, TailCalibration
    from .._gpusim2grid import _MultiGridContingencySession as _Session
    from .._ls2g_utils import BranchDataArgs
    from .._options import CudssTailArg, DiagnosticsArg, OwnLuOptionsArg, OwnLuTailArg
    from .._typing import BoolArray, ComplexArray, FloatArray, IntArray, IntLike, LSGrid, NDArray
    from ..actions import Action
    from ..contingency_analysis._scheduling import LinearSolverArg, SchedulingArg
    from ..contingency_analysis._strategies import (
        CompiledAction,
        CtgElements,
        ResultRowsLike,
        Strategy,
        StrategyConditionLike,
        TopologyContext,
        UnionPlan,
    )
    from ._rows import RowBlock

    #: a grid's spare buses as the session takes them: (parents, union entries, grid bus ids)
    SpareArg: TypeAlias = tuple[list[int], list[tuple[int, int]], list[int]]

    #: the rows a per-grid query covers: :class:`ResultRows`, indices in the grid's list, None (all)
    RowsArg: TypeAlias = ResultRowsLike | Sequence[IntLike] | IntArray | None
    from ..contingency_analysis.gpu_facade import ContingencyIds
    from ..enums import OuterLoopsBackendLike, SchedulingName

__all__ = ["MultiGridContingencyAnalysisGPU"]

_A = TypeVar("_A", bound="np.ndarray[Any, Any]")

#: a branch named in :meth:`MultiGridContingencyAnalysisGPU.add_contingencies_by_name`: its name
#: (a line's or a trafo's), or ``("line" | "trafo", name)`` when a line and a trafo share it
BranchName = str | BranchKey


class MultiGridContingencyAnalysisGPU(SchedulingEngineMixin["_Session"]):
    """The contingency analyses of P solved grids -- snapshots of one network, e.g. one day --
    in one GPU batch.

    The grids share one Jacobian pattern (the union of theirs, :class:`GridUnion`), each keeping
    its own values: every row is posed on its own grid's data and warm-started from its own grid's
    N state, and comes out as that grid's own :class:`~gpusim2grid.ContingencyAnalysisGPU` row
    (same status and iterations, the same V up to rounding). Results come back per grid, in its
    own solver bus numbering.

    Contingencies: :meth:`add_contingencies_by_name` (the same list for every grid, by branch
    name: row ``k`` of every grid is contingency ``k``, :meth:`get_V_across`),
    :meth:`add_contingencies_by_branch_id` (one list per grid, in its own ids),
    :meth:`add_contingencies` (one list per grid, element lists: branches at both ends or one,
    shunts, loads, generators) or :meth:`add_all_n1_contingencies` (every branch each grid has in
    service).

    Remedial actions: :meth:`set_actions` and :meth:`add_strategies`, one list per grid; grid
    ``p``'s rows are its contingencies, then its strategies (``strategy_condition``,
    ``strategy_warm_start``), as :class:`~gpusim2grid.ContingencyAnalysisGPU`'s: elements opened,
    transformer values, elements moved to another bus of their substation (a grid loaded with room
    for it: ``init_from_pypowsybl(..., n_busbar_per_sub=2)``).
    A row the batch cannot solve is NOT_SIMULATED, with its reason in
    :meth:`get_batch_unsupported_reasons`.

    The schedule is the continuous one, with ``handle_disconnected_grid`` (an island is masked,
    its V NaN): what the batch is tested with. Known limitations: § 4 of
    ``docs/dev_notes/multi_network_plan.md``.

    :param grids: the solved lightsim2grid grids (with ``outer_loops``, solved by their
        ``NROuter_*`` algorithm).
    :param keys: how the grids' buses and branches are matched (default :func:`grid_keys`:
        voltage level and local bus index, branch names). Decides only the union's size.
    :param init_from_n_powerflow: the grids' own V is their N state, taken as it is (default; as
        :class:`~gpusim2grid.ContingencyAnalysisGPU`'s flag); with ``outer_loops``, every row then
        resumes from where its grid's own solve left its loops. False: each grid's N state is
        solved on the GPU from its V (``max_iter_base``, ``tol_base``); with ``outer_loops``, the
        rows start from the grid's default controls (its generator buses at their set-points).
        Construction time.
    :param batch_size: slots of the batch, shared by every grid's rows. Mutable.
    :param nb_iter: Newton budget of a row. Mutable.
    :param tol: a row's convergence (pu, ``||F||inf``; None: 1e-8). Mutable.
    :param nb_iter_per_round: Newton iterations between two convergence checks (1 with
        ``outer_loops``). Mutable.
    :param linear_solver: ``'cudss'`` / ``'own_lu'`` (None: the process default). Mutable.
    :param ir_n_steps: iterative refinement after every solve (pass 1 with ``outer_loops``).
        Mutable (the N states keep the construction value).
    :param linear_solver_options, diagnostics, cudss_tail, own_lu_tail: as
        :class:`~gpusim2grid.ContingencyAnalysisGPU`'s (:meth:`effective_options` reports them).
        Mutable.
    :param compute_limit_violations: check every row against its grid's own limits (bus voltages,
        branch currents, lightsim2grid's), on the device: :meth:`get_violations`. Mutable, as
        ``violation_tol`` (a row whose residual is above: DIVERGENCE), ``violation_rel_tol`` (the
        relative margin past a limit), ``violation_capacity`` (the most severe records kept per
        row and type) and ``violation_threshold`` (lightsim2grid's, ``]0, 1]``: every limit checked
        moves towards a healthy anchor, ``t * limit + (1 - t) * anchor`` -- 0 for currents, the bus
        nominal voltage clamped into ``[vmin, vmax]`` for voltages --, the records keeping the
        configured limit; ``strategy_condition='ANY_VIOLATION'`` sees it too), with
        :class:`~gpusim2grid.ContingencyAnalysisGPU`'s defaults.
    :param max_iter_base, tol_base: the grids' N-state solve / check.
    :param outer_loops: run every grid's outer loops on its rows (lightsim2grid's ``NROuter_*``
        loops), ``outer_loops_backend='device'`` only.
    :param strategy_condition, strategy_warm_start: as :class:`~gpusim2grid.ContingencyAnalysisGPU`'s:
        a contingency's strategies run when the condition holds as it finishes (``ANY_VIOLATION``
        needs ``compute_limit_violations``), each from the contingency's converged state
        (``strategy_warm_start``, default: its voltages and, with ``outer_loops``, where its loops
        ended; the buses the contingency masked, and a contingency that did not converge or whose
        loops did not end stable: its grid's N state) or from its grid's N state (False).
        Construction time.
    :param device: the CUDA device (-1: the current one).
    """

    def __init__(self, grids: Sequence[LSGrid], *, keys: Callable[[LSGrid], GridKeys] = grid_keys,
                 init_from_n_powerflow: bool = True,
                 batch_size: IntLike = 2048, nb_iter: IntLike = 30, tol: float | None = None,
                 nb_iter_per_round: IntLike = 1,
                 linear_solver: LinearSolverArg = None, ir_n_steps: IntLike = 0,
                 linear_solver_options: OwnLuOptionsArg = None, diagnostics: DiagnosticsArg = None,
                 cudss_tail: CudssTailArg = None, own_lu_tail: OwnLuTailArg = None,
                 compute_limit_violations: bool = False, violation_tol: float = 1e-6,
                 violation_rel_tol: float = 1e-9, violation_capacity: IntLike = 16,
                 violation_threshold: float = 1.0,
                 max_iter_base: IntLike = 30, tol_base: float = 1e-8,
                 outer_loops: bool = False,
                 outer_loops_backend: OuterLoopsBackendLike = OuterLoopsBackend.DEVICE,
                 strategy_condition: StrategyConditionLike = StrategyCondition.TRUE,
                 strategy_warm_start: bool = True,
                 device: IntLike = -1) -> None:
        if len(grids) == 0:
            raise ValueError("MultiGridContingencyAnalysisGPU: no grid")
        backend = OuterLoopsBackend(outer_loops_backend)
        self._strategy_condition = StrategyCondition(strategy_condition)   # ValueError if not one
        self._strategy_warm_start = bool(strategy_warm_start)
        self._outer_loops = bool(outer_loops)
        if outer_loops and backend is not OuterLoopsBackend.DEVICE:
            raise ValueError("a multi-grid batch runs the outer loops on the device only "
                             f"(outer_loops_backend='device'), not {backend.value!r}")
        self._grids: tuple[LSGrid, ...] = tuple(grids)
        self._keys = keys
        # what a session is built with (again when the strategies' bus moves change, _rebuild)
        self._session_args: tuple[bool, int, float, int, bool, str] = (
            bool(init_from_n_powerflow), int(max_iter_base), float(tol_base), int(device), bool(outer_loops),
            backend.value)
        t0 = time.perf_counter()
        self._union = GridUnion.build(self._grids, keys)
        self._branch_key_set: frozenset[BranchKey] = frozenset(self._union.branch_keys)
        t_union = 1e3 * (time.perf_counter() - t0)
        # per grid, its strategies' spare buses and union entries (bus moves; empty: none)
        self._spares: list[SpareArg] = [([], [], []) for _ in self._grids]
        self._s = self._new_session()
        self.batch_size = batch_size
        self.nb_iter = nb_iter
        self.tol = tol
        self.nb_iter_per_round = int(nb_iter_per_round)
        self.ir_n_steps = ir_n_steps
        self.linear_solver = linear_solver
        self.linear_solver_options = linear_solver_options
        self.diagnostics = diagnostics
        self.cudss_tail = cudss_tail
        self.own_lu_tail = own_lu_tail
        self.compute_limit_violations = compute_limit_violations
        self.violation_tol = violation_tol
        self.violation_rel_tol = violation_rel_tol
        self.violation_capacity = violation_capacity
        self.violation_threshold = violation_threshold
        self._loading: tuple[FloatArray, IntArray] | None = None   # the last run's, once reduced
        self._violations: dict[str, NDArray[Any]] | None = None   # the last run's arrays, once downloaded
        self._branch_data: list[BranchDataArgs | None] = [None] * len(self._grids)   # get_flows
        self._ctg: list[GridRows] | None = None   # per grid, its contingencies (by column)
        self._names: list[tuple[BranchKey, ...]] | None = None      # add_contingencies_by_name's
        self._actions: list[list[Action]] = [[] for _ in self._grids]
        self._compiled: list[list[CompiledAction]] = [[] for _ in self._grids]
        self._strategies: list[list[Strategy]] = [[] for _ in self._grids]
        self._row0: IntArray | None = None      # [P + 1] each grid's first row, once contingencies are set
        self._pushed = False                    # the session holds the rows of _ctg + _strategies
        # per grid: per row the branches it opens (no flow), by row the blocks it changes (get_flows)
        self._opened: list[list[list[int]]] = []
        self._blocks: list[dict[int, dict[int, RowBlock]]] = []
        self._timings: BatchTimings | None = None
        self._build_timings: dict[str, float] = {"keys and union numbering": t_union,
                                                  **dict(self._s.build_ms)}

    def _new_session(self) -> _Session:
        init, max_iter_base, tol_base, device, outer_loops, backend = self._session_args
        return _cpp._multi_grid_session(  # pyright: ignore[reportPrivateUsage]  # this facade's binding
            list(self._grids), [m.tolist() for m in self._union.solver_to_union],
            [m.tolist() for m in self._union.branch_to_union], self._union.n_bus,
            init_from_n_powerflow=init, max_iter_base=max_iter_base, tol_base=tol_base, device=device,
            outer_loops=outer_loops, outer_loops_backend=backend,
            spares=self._spares if any(sp[0] or sp[1] for sp in self._spares) else [])

    # ---- the grids
    @property
    def build_timings(self) -> dict[str, float]:
        """The construction's wall time (ms) by phase, in order: the keys and union numbering
        (Python), each grid's inputs and the ledgers' merge, its outer model, its graph, branch data
        and limits, then the union system's base states, Ybus, pins, N states and outer hook."""
        return dict(self._build_timings)

    @property
    def union(self) -> GridUnion:
        """The grids' union numbering (``solver_to_union[p]``: grid p's solver bus -> union bus)."""
        return self._union

    @property
    def n_grids(self) -> int:
        return len(self._grids)

    @property
    def dim_J(self) -> int:
        """The size of the union Jacobian every row is solved on."""
        return self._s.dim_J

    # ---- settings (mutable ones: the next compute() takes them)
    @property
    def batch_size(self) -> int:
        """Slots of the batch, shared by every grid's rows. Mutable."""
        return self._s.batch_size

    @batch_size.setter
    def batch_size(self, value: IntLike) -> None:
        self._s.batch_size = int(value)

    @property
    def nb_iter(self) -> int:
        """Newton budget of a row (with the outer loops: of each inner solve). Mutable."""
        return self._s.nb_iter

    @nb_iter.setter
    def nb_iter(self, value: IntLike) -> None:
        self._s.nb_iter = int(value)

    @property
    def ir_n_steps(self) -> int:
        """Iterative refinement steps after every solve of the batch. Mutable."""
        return self._s.ir_n_steps

    @ir_n_steps.setter
    def ir_n_steps(self, value: IntLike) -> None:
        self._s.ir_n_steps = int(value)

    @property
    def compute_limit_violations(self) -> bool:
        """Check every row against its grid's own limits (:meth:`get_violations`). Mutable."""
        return self._s.compute_limit_violations

    @compute_limit_violations.setter
    def compute_limit_violations(self, value: bool) -> None:
        self._s.compute_limit_violations = bool(value)

    @property
    def violation_tol(self) -> float:
        """A row whose residual (pu) is above it gets one DIVERGENCE record. Mutable."""
        return self._s.violation_tol

    @violation_tol.setter
    def violation_tol(self, value: float) -> None:
        self._s.violation_tol = float(value)

    @property
    def violation_rel_tol(self) -> float:
        """The relative margin a value must clear its limit by (lightsim2grid's). Mutable."""
        return self._s.violation_rel_tol

    @violation_rel_tol.setter
    def violation_rel_tol(self, value: float) -> None:
        self._s.violation_rel_tol = float(value)

    @property
    def violation_capacity(self) -> int:
        """The most severe records kept per row and violation type. Mutable."""
        return self._s.violation_capacity

    @violation_capacity.setter
    def violation_capacity(self, value: IntLike) -> None:
        self._s.violation_capacity = int(value)

    @property
    def violation_threshold(self) -> float:
        """lightsim2grid's ``violation_threshold`` (``]0, 1]``): the fraction of the way from a
        healthy anchor to each limit the checks use. Mutable."""
        return self._s.violation_threshold

    @violation_threshold.setter
    def violation_threshold(self, value: float) -> None:
        self._s.violation_threshold = check_threshold(value)

    @property
    def scheduling(self) -> SchedulingName:
        """Always ``'continuous'``: the only schedule the multi-grid batch takes."""
        return super().scheduling

    @scheduling.setter
    def scheduling(self, value: SchedulingArg) -> None:
        if resolve_scheduling(value) != _cpp.BatchScheduling.Continuous:
            raise ValueError("a multi-grid batch is scheduled continuously only")

    @property
    def init_from_n_powerflow(self) -> bool:
        """Whether the grids' own V was taken as their N state (construction time)."""
        return self._s.init_from_n_powerflow

    @property
    def outer_loops(self) -> bool:
        return self._s.outer_loops

    def calibrate_tail_cudss(self, n_repeat: int = 5, batch_size: int | None = None,
                             group_size: int | None = None) -> TailCalibration:
        """Not available on a multi-grid batch (measure it on one grid's
        :class:`~gpusim2grid.ContingencyAnalysisGPU`: the union system is that size)."""
        raise NotImplementedError("calibrate_tail_cudss: measure it on one grid's ContingencyAnalysisGPU")

    # ---- contingencies
    def add_contingencies(self, contingencies: Sequence[Sequence[Sequence[ContingencyIds]]]) -> None:
        """One contingency list per grid (``[]`` for none), each contingency the element lists of
        :meth:`ContingencyAnalysisGPU.add_contingencies` in that grid's own ids: ``(branch_ids,
        shunt_ids, load_ids, gen_ids)``, optionally followed by ``(branch_ids_side1,
        branch_ids_side2)`` (opened at that end only). Static generators, storage units, SVCs and
        HVDC lines are not supported in a multi-grid batch yet (ValueError). A generator trip needs
        ``outer_loops=True`` (else its row is not simulated, :meth:`get_batch_unsupported_reasons`).
        Replaces the lists given before, and the strategies (their contingency indices)."""
        if len(contingencies) != self.n_grids:
            raise ValueError(f"one contingency list per grid: {self.n_grids} grids, "
                             f"{len(contingencies)} lists")
        lists: list[GridRows] = []
        for per_grid in contingencies:
            rows = GridRows([])
            for c in per_grid:
                if len(c) not in (4, 6, 10):
                    raise ValueError("each contingency must be (branch_ids, shunt_ids, load_ids, gen_ids), "
                                     "optionally followed by (branch_ids_side1, branch_ids_side2), then "
                                     "(sgen_ids, storage_ids, svc_ids, hvdc_ids)")
                ids = [_as_ids(el) for el in c] + [[] for _ in range(10 - len(c))]
                # opened at both ends one way or another: a trip (as lightsim2grid has it)
                both = set(ids[0]) | (set(ids[4]) & set(ids[5]))
                ids[0] = sorted(both)
                ids[4] = [b for b in ids[4] if b not in both]
                ids[5] = [b for b in ids[5] if b not in both]
                if not any(ids):
                    raise ValueError("a contingency must trip something (every list is empty)")
                rows.append(tuple(ids))
            lists.append(rows)
        self._set(lists, names=None)

    def add_contingencies_by_branch_id(self, contingencies: Sequence[Sequence[Sequence[IntLike]]]) -> None:
        """One contingency list per grid (``[]`` for none), each contingency a list of that grid's
        branch ids (lines then trafos, as :meth:`ContingencyAnalysisGPU.add_contingencies_by_branch_id`).
        Replaces the lists given before, and the strategies."""
        if len(contingencies) != self.n_grids:
            raise ValueError(f"one contingency list per grid: {self.n_grids} grids, "
                             f"{len(contingencies)} lists")
        self._set([GridRows([[int(b) for b in c] for c in per_grid]) for per_grid in contingencies],
                  names=None)

    def add_contingencies_by_name(self, contingencies: Sequence[Sequence[BranchName]]) -> None:
        """The same contingencies for every grid, each a list of branch names (a line's or a
        trafo's; ``("line" | "trafo", name)`` when one name is both). Row ``k`` of every grid is
        contingency ``k`` (:meth:`get_V_across`, the ``(n_grids, n_contingencies)`` views of
        :meth:`get_row_status` & co with ``across=True``). A branch a grid does not have is out of
        service there: tripping it changes nothing (as tripping an open branch). KeyError for a
        name no grid has. Replaces the lists given before, and the strategies."""
        resolved = [tuple(self._branch_key(b) for b in c) for c in contingencies]
        own = self._own_branch_of_union()
        index = {k: u for u, k in enumerate(self._union.branch_keys)}
        lists: list[GridRows] = []
        for p in range(self.n_grids):
            own_p = own[p]
            cols = [[int(own_p[index[k]]) for k in c if own_p[index[k]] >= 0] for c in resolved]
            lists.append(GridRows(cols))
        self._set(lists, names=resolved)

    def add_all_n1_contingencies(self) -> None:
        """Each grid's N-1: every branch in service in that grid, alone, in its branch order (lines
        then trafos). The grids' lists differ when their topologies do. Replaces the lists given
        before, and the strategies."""
        lists: list[GridRows] = []
        for grid in self._grids:
            lines = [i for i, el in enumerate(grid.get_lines()) if el.connected_global]
            n_lines = len(grid.get_lines())
            trafos = [n_lines + i for i, el in enumerate(grid.get_trafos()) if el.connected_global]
            lists.append(GridRows([[b] for b in lines + trafos]))
        self._set(lists, names=None)

    def get_contingencies(self, p: int) -> list[CtgElements]:
        """Grid ``p``'s contingencies, each its ten element lists in its own ids (branches opened
        at both ends -- lines then trafos --, shunts, loads, generators, branches opened at side 1,
        at side 2, static generators, storage units, SVCs, HVDC lines)."""
        self._rows_check(p)
        assert self._ctg is not None
        rows = self._ctg[p]
        return [rows.row(i) for i in range(len(rows))]

    @property
    def strategy_condition(self) -> StrategyCondition:
        """When a contingency's strategies run (construction's ``strategy_condition``)."""
        return self._strategy_condition

    @property
    def strategy_warm_start(self) -> bool:
        """Whether a strategy starts from its contingency's state (construction's
        ``strategy_warm_start``)."""
        return self._strategy_warm_start

    @property
    def n_contingencies(self) -> int:
        """With :meth:`add_contingencies_by_name`: the contingencies every grid has."""
        return len(self._aligned())

    # ---- remedial actions
    def set_actions(self, actions: Sequence[Sequence[Action]]) -> None:
        """One action list per grid (``[]`` for none), each a list of
        :class:`gpusim2grid.actions.Action` on that grid (its element ids and global bus ids), which
        its strategies refer to by index. Validated against each grid and compiled against its
        current state, as :meth:`ContingencyAnalysisGPU.set_actions`. Replaces the lists given
        before (the strategies keep their indices, which must stay in range)."""
        from ..actions import Action, current_buses, element_substations
        from ..contingency_analysis._strategies import TrafoScratch, compile_action

        if len(actions) != self.n_grids:
            raise ValueError(f"one action list per grid: {self.n_grids} grids, {len(actions)} lists")
        new_actions: list[list[Action]] = []
        compiled: list[list[CompiledAction]] = []
        for p, (grid, per_grid) in enumerate(zip(self._grids, actions, strict=True)):
            acts = list(per_grid)
            subs = element_substations(grid)
            for i, a in enumerate(acts):
                if not isinstance(a, Action):  # pyright: ignore[reportUnnecessaryIsInstance]  # untyped callers
                    raise TypeError(f"grid {p}, actions[{i}] is a {type(a).__name__}, "
                                    "not a gpusim2grid.actions.Action")
                a.validate(grid, subs)
            if any(max(x, default=-1) >= len(acts) for _, x in self._strategies[p]):
                raise ValueError(f"grid {p}: a strategy refers to an action index the new list does not have")
            n_lines = len(grid.get_lines())
            current = current_buses(grid)
            scratch = TrafoScratch(grid)
            new_actions.append(acts)
            compiled.append([compile_action(grid, a, n_lines, current, scratch, self._outer_loops)
                             for a in acts])
        self._actions = new_actions
        self._compiled = compiled
        self._pushed = False
        self._timings = None

    def add_strategies(self, strategies: Sequence[Sequence[tuple[int, Sequence[int]]]]) -> None:
        """Append strategies, one list per grid (``[]`` for none): ``(ctg_index, [action
        indices])`` in that grid's contingency and action lists. A strategy's row is its
        contingency's plus its actions' (lightsim2grid's / OpenLoadFlow's operator strategy), solved
        from its grid's N state; grid ``p``'s rows are its contingencies, then its strategies in
        the order given. One that cannot run (e.g. two actions contradicting each other) is not
        simulated, its reason in :meth:`get_batch_unsupported_reasons`."""
        if len(strategies) != self.n_grids:
            raise ValueError(f"one strategy list per grid: {self.n_grids} grids, {len(strategies)} lists")
        if self._ctg is None:
            raise RuntimeError("add the contingencies before the strategies")
        new: list[list[Strategy]] = []
        for p, per_grid in enumerate(strategies):
            rows: list[Strategy] = [(int(ci), tuple(int(x) for x in acts)) for ci, acts in per_grid]
            n_ctg, n_act = len(self._ctg[p]), len(self._actions[p])
            for ci, acts in rows:
                if not 0 <= ci < n_ctg:
                    raise ValueError(f"grid {p}: contingency index {ci} out of range [0, {n_ctg})")
                if not acts or not all(0 <= x < n_act for x in acts):
                    raise ValueError(f"grid {p}: action indices {list(acts)} out of range [0, {n_act})")
            new.append(rows)
        for p, rows in enumerate(new):
            self._strategies[p] += rows
        self._update_row0()

    def n_strategies(self, p: int) -> int:
        """Grid ``p``'s strategies (:meth:`add_strategies`); its rows from ``len(contingencies)`` on."""
        self._rows_check(p)
        return len(self._strategies[p])

    def get_batch_unsupported_reasons(self, p: int | None = None) -> list[str]:
        """Per row (grid ``p``'s; None: the batch), why the batch cannot run it yet ('' when it
        can): its status is NOT_SIMULATED."""
        reasons = list(self._results().row_reasons)
        if p is None:
            return reasons
        row0 = self._rows_check(p)
        return reasons[int(row0[p]):int(row0[p + 1])]

    # ---- run
    def compute(self) -> BatchTimings:
        """Solve every grid's contingencies in one batch; returns the run's timings."""
        if self._row0 is None:
            raise RuntimeError("no contingency: add_contingencies_by_name() / _by_branch_id() / "
                               "add_all_n1_contingencies() first")
        self._timings = None
        self._violations = None
        self._loading = None
        if not self._pushed:
            self._push_rows()
        self._push_run_options()
        self._s.run()
        self._record_run_options()
        self._timings = self._s.get_timings()
        return self._timings

    @property
    def timings(self) -> BatchTimings:
        self._check_computed()
        assert self._timings is not None
        return self._timings

    # ---- rows
    @property
    def n_rows(self) -> int:
        """Rows of the batch: every grid's contingencies then its strategies, grid after grid."""
        return 0 if self._row0 is None else int(self._row0[-1])

    @property
    def row_snapshot(self) -> IntArray:
        """The grid of each row of the batch."""
        row0 = self._rows_check(None)
        return np.repeat(np.arange(self.n_grids), np.diff(row0))

    def rows_of(self, p: int) -> IntArray:
        """The batch rows of grid ``p``: its contingencies, then its strategies."""
        row0 = self._rows_check(p)
        return np.arange(row0[p], row0[p + 1], dtype=np.int64)

    # ---- results
    def get_row_status(self, p: int | None = None, *, across: bool = False) -> NDArray[np.int64]:
        """Each row's :class:`~gpusim2grid.RowStatus`: grid ``p``'s rows; None: the whole batch;
        ``across=True``: ``(n_grids, n_contingencies)`` (:meth:`add_contingencies_by_name`)."""
        return self._of(np.asarray(self._results().get_row_status(), dtype=np.int64), p, across)

    def get_row_iterations(self, p: int | None = None, *, across: bool = False) -> NDArray[np.int64]:
        """Each row's Newton iterations (with the outer loops: of its last inner solve); ``p`` and
        ``across`` as :meth:`get_row_status`."""
        return self._of(np.asarray(self._results().get_row_iterations(), dtype=np.int64), p, across)

    def get_residuals(self, p: int | None = None, *, across: bool = False) -> FloatArray:
        """Each row's ``||F||inf`` (pu; NaN for a row never simulated); ``p`` and ``across`` as
        :meth:`get_row_status`."""
        return self._of(np.asarray(self._results().get_residuals(), dtype=np.float64), p, across)

    def get_V(self, p: int, rows: RowsArg = None) -> ComplexArray:
        """Grid ``p``'s voltages, ``(n_rows, n_bus)`` in its own solver bus numbering (as its
        own analysis' ``V_results``): its rows ``rows`` (:class:`ResultRows` -- every row, its
        contingencies, its strategies -- or indices in its list; None: all). NaN on a masked
        island. Only these rows are downloaded."""
        sel = self.rows_of(p)[self._picked(p, rows)]
        v = self.get_V_union(sel)
        return v[:, self._union.solver_to_union[p]]

    def get_V_across(self, k: IntLike) -> ComplexArray:
        """Contingency ``k`` of :meth:`add_contingencies_by_name` in every grid,
        ``(n_grids, union.n_bus)`` on the union buses (a bus a grid lacks: NaN)."""
        n = len(self._aligned())
        k = int(k)
        if not 0 <= k < n:
            raise IndexError(f"contingency {k}: there are {n}")
        assert self._row0 is not None
        v = self.get_V_union(self._row0[:-1] + k)
        for p in range(self.n_grids):
            v[p, ~self._union.present(p)] = np.nan
        return v

    def get_V_union(self, rows: Sequence[IntLike] | IntArray) -> ComplexArray:
        """Batch rows ``rows``' voltages on the union buses, ``(len(rows), union.n_bus)`` (a bus
        the row's grid lacks: 1 pu)."""
        r = [int(i) for i in rows]
        if any(i < 0 or i >= self.n_rows for i in r):
            raise IndexError(f"a row out of the batch's {self.n_rows}")
        v = np.asarray(self._results().get_V_rows(r))
        return v.reshape(len(r), self._union.n_bus)

    def get_V_n(self, p: int) -> ComplexArray:
        """Grid ``p``'s N state (what its rows start from), in its own solver bus numbering."""
        if not 0 <= p < self.n_grids:
            raise IndexError(f"grid {p}: there are {self.n_grids}")
        return np.asarray(self._s.get_V_base(p))[self._union.solver_to_union[p]]

    def get_violations(self, p: int, rows: RowsArg = None) -> list[list[LimitViolation]]:
        """Grid ``p``'s limit violations (``compute_limit_violations``), one list per row ``rows``
        (as :meth:`get_V`), as its own :meth:`ContingencyAnalysisGPU.get_violations`:
        a bus by its solver id, a line / trafo by its own id; one GRID record for a row not simulated
        (NOT_SIMULATED) or not converged (DIVERGENCE). Per type, the ``violation_capacity`` most
        severe records (ties may be kept in another order than its own analysis')."""
        arr = self._violation_arrays()
        sel = self.rows_of(p)[self._picked(p, rows)]
        counts = arr["count"]
        stride = len(arr["element_type"]) // max(len(counts), 1)
        status = self.get_row_status()
        unreal = unrealistic_voltages_by_row(self._s, status)
        bus_own = np.full(self._union.n_bus, -1, dtype=np.int64)
        bus_own[self._union.solver_to_union[p]] = np.arange(self._union.solver_to_union[p].shape[0])
        branch_own = self._own_branch_of_union()[p]
        n_lines = len(self._grids[p].get_lines())
        out: list[list[LimitViolation]] = []
        for r in sel.tolist():
            if int(status[r]) in OUTER_FAILURE_STATUSES:
                out.append(outer_failure_violations(int(status[r]), unreal.get(r, ()),
                                                    lambda b: int(bus_own[b])))
                continue
            cnt = int(counts[r])
            if cnt < 0:
                out.append([LimitViolation(ViolationElementType.GRID, -1, 0, LimitViolationType.NOT_SIMULATED,
                                           float("nan"), float("nan"))])
                continue
            recs: list[LimitViolation] = []
            for i in range(r * stride, r * stride + cnt):
                et = ViolationElementType(int(arr["element_type"][i]))
                eid = int(arr["element_id"][i])
                if et == ViolationElementType.BUS:
                    eid = int(bus_own[eid])
                elif et in (ViolationElementType.LINE, ViolationElementType.TRAFO):
                    k = int(branch_own[eid])   # the kernel names a union branch
                    et = ViolationElementType.LINE if k < n_lines else ViolationElementType.TRAFO
                    eid = k if k < n_lines else k - n_lines
                recs.append(LimitViolation(et, eid, int(arr["side"][i]),
                                           LimitViolationType(int(arr["type"][i])),
                                           float(arr["value"][i]), float(arr["limit"][i])))
            out.append(recs)
        return out

    def get_flows(self, p: int, rows: RowsArg = None) -> tuple[FloatArray, FloatArray]:
        """Grid ``p``'s branch currents (A), origin and extremity side, ``(n_rows, n_branches)`` over
        its own branches (lines then trafos), for its rows ``rows`` (as :meth:`get_V`): computed on
        the host from those rows' V and its own branch admittances, the formula of
        :meth:`ContingencyAnalysisGPU.compute_flows`; 0 on the branches a row trips, as there. A
        branch with a masked end (NaN V) is NaN. Only the rows asked are downloaded: a whole day's
        flows would be rows x branches."""
        from ..acpf_nr import compute_branch_flows_cpu

        picked = self._picked(p, rows)
        V = self.get_V(p, picked)
        f, t, yff, yft, ytf, ytt, vn, sn = self._branch_data_of(p)
        n_solver = V.shape[1] - self.n_spare_buses(p)
        i_or, i_ex = compute_branch_flows_cpu(V[:, :n_solver], f, t, yff, yft, ytf, ytt, vn, sn)
        opened, blocks = self._opened[p], self._blocks[p]
        f_a, t_a = np.asarray(f), np.asarray(t)
        # a spare bus is at its parent's voltage level
        vn_own: FloatArray = np.asarray(vn, dtype=np.float64)
        parents: IntArray = np.asarray(self._spares[p][0], dtype=np.int64)
        n_own = int(vn_own.shape[0])
        vn_all: FloatArray = np.empty(n_own + int(parents.shape[0]), dtype=np.float64)
        vn_all[:n_own] = vn_own
        vn_all[n_own:] = vn_own[parents]
        for i, r in enumerate(int(x) for x in picked):
            i_or[i, opened[r]] = 0.
            i_ex[i, opened[r]] = 0.
            # the branches whose admittance or ends the row changes: their own block (a strategy's
            # tap, a bus move), written after the zeroing as ContingencyAnalysisGPU's (a branch the
            # row opens at one end keeps its other end's current)
            for b, (y, f2, t2) in blocks.get(r, {}).items():
                y11, y12, y21, y22 = (np.asarray([y[k]], dtype=complex) for k in range(4))
                fb = f_a[[b]] if f2 == GRID_ENDS else np.asarray([f2])
                tb = t_a[[b]] if t2 == GRID_ENDS else np.asarray([t2])
                o, e = compute_branch_flows_cpu(V[i], fb, tb, y11, y12, y21, y22, vn_all, sn)
                i_or[i, b], i_ex[i, b] = float(o[0]), float(e[0])
        return i_or, i_ex

    def get_violation_counts(self, p: int | None = None, *, across: bool = False) -> dict[str, IntArray]:
        """The exact (uncapped) count of each violation type per row, keys ``'low_voltage'``,
        ``'high_voltage'``, ``'current'`` (-1: not simulated); ``p`` and ``across`` as
        :meth:`get_row_status`."""
        arr = self._violation_arrays()
        return {k: self._of(np.asarray(arr[f"count_{k}"], dtype=np.int64), p, across)
                for k in ("low_voltage", "high_voltage", "current")}

    def get_violations_truncated(self, p: int | None = None, *, across: bool = False) -> NDArray[np.bool_]:
        """True where some violation type had more than ``violation_capacity`` records (the most
        severe were kept); ``p`` and ``across`` as :meth:`get_row_status`."""
        arr = self._violation_arrays()
        return self._of(np.asarray(arr["truncated"]) != 0, p, across)

    def get_max_loading(self, p: int, rows: RowsArg = None) -> tuple[FloatArray, IntArray]:
        """Grid ``p``'s rows ``rows`` (as :meth:`get_V`): ``(rho, branch)``, the highest
        ``|I| / limit`` over its branches and their two sides (its own current limits, not the
        threshold's; a branch without one ignored) and the branch reaching it (its own id, lines
        then trafos), as :meth:`ContingencyAnalysisGPU.get_max_loading`. NaN / -1 for a row not
        solved (not run, islanded, unsupported, NaN residual) or without a limited branch. Reduced
        on the device for the whole batch once per run (no flow stored)."""
        if self._loading is None:
            res = self._results()
            rho_d, branch_d = res.compute_max_loading()
            rho: FloatArray = np.asarray(rho_d, dtype=np.float64)
            branch: IntArray = np.asarray(branch_d, dtype=np.int64)
            bad = ~np.isfinite(np.asarray(res.get_residuals(), dtype=np.float64)) | ~self._ran_rows()
            rho[bad] = np.nan
            branch[bad | ~np.isfinite(rho)] = -1
            self._loading = (rho, branch)
        sel = self.rows_of(p)[self._picked(p, rows)]
        return self._loading[0][sel], self._loading[1][sel]

    def get_strategy_ran(self, p: int) -> BoolArray:
        """Grid ``p``'s strategies the last run solved (one per strategy): False for one its
        contingency did not release (``strategy_condition``) or that cannot run
        (:meth:`get_batch_unsupported_reasons`)."""
        self._rows_check(p)
        assert self._ctg is not None
        return self._ran_rows()[self.rows_of(p)][len(self._ctg[p]):]

    def get_outer_results(self, p: int | None = None) -> list[OuterRowResult]:
        """With ``outer_loops``: each row's lightsim2grid ``OuterRowResult`` (its grid's own ids)."""
        if not self.outer_loops:
            raise ValueError("no outer loops: built with outer_loops=False")
        res = self._results().get_outer_results()
        if p is None:
            return res
        return [res[int(i)] for i in self.rows_of(p)]

    # ---- helpers
    def _picked(self, p: int, rows: RowsArg) -> IntArray:
        """Grid ``p``'s rows ``rows`` covers, as indices in its list."""
        n = len(self.rows_of(p))
        if rows is None:
            return np.arange(n, dtype=np.int64)
        if isinstance(rows, str):
            assert self._ctg is not None
            n_ctg = len(self._ctg[p])
            lo, hi = {ResultRows.ALL: (0, n), ResultRows.CONTINGENCIES: (0, n_ctg),
                      ResultRows.STRATEGIES: (n_ctg, n)}[ResultRows(rows)]
            return np.arange(lo, hi, dtype=np.int64)
        return np.asarray(rows, dtype=np.int64)

    def _ran_rows(self) -> BoolArray:
        """Per batch row of the last run, whether it ran: no unsupported reason and, when the
        strategies are streamed, released by its contingency."""
        res = self._results()
        ran: BoolArray = np.asarray([r == "" for r in res.row_reasons], dtype=bool)
        released = np.asarray(res.streamed_rows, dtype=bool)
        if released.size:
            ran &= released
        return ran

    def _set(self, lists: list[GridRows], names: list[tuple[BranchKey, ...]] | None) -> None:
        self._s.set_rows([element_rows(rows) for rows in lists])   # checked by the session now
        self._ctg = lists
        self._names = names
        self._strategies = [[] for _ in self._grids]
        self._pushed = True
        self._opened = [rows.opened() for rows in lists]
        self._blocks = [{} for _ in lists]
        self._update_row0()

    def _update_row0(self) -> None:
        assert self._ctg is not None
        sizes = [len(c) + len(s) for c, s in zip(self._ctg, self._strategies, strict=True)]
        self._row0 = np.asarray([0, *itertools.accumulate(sizes)], dtype=np.int64)
        self._pushed = self._pushed and not any(self._strategies)
        self._timings = None

    def _push_rows(self) -> None:
        """Hand the session every grid's rows: its contingencies, then its strategies (each its
        contingency's elements and its actions', ``strategy_row`` on its own grid)."""
        from ..contingency_analysis._strategies import strategy_row

        assert self._ctg is not None
        topos = self._prepare_unions()
        lists: list[_cpp.MultiGridRowLists] = []
        opened: list[list[list[int]]] = []
        all_blocks: list[dict[int, dict[int, RowBlock]]] = []
        for p, (grid, ctg) in enumerate(zip(self._grids, self._ctg, strict=True)):
            rows = ctg.copy() if self._strategies[p] else ctg
            # by row (the strategies'): Ybus value changes, why it cannot run, the blocks it changes
            # (admittance or ends), its bus moves
            triplets: dict[int, list[tuple[int, int, float, float]]] = {}
            reasons: dict[int, str] = {}
            blocks: dict[int, dict[int, RowBlock]] = {}
            moves: dict[int, RowMoves] = {}
            if self._strategies[p]:
                bd = self._branch_data_of(p)
                n_lines = len(grid.get_lines())
                topo = topos[p]
                for ci, acts in self._strategies[p]:
                    k = len(rows)
                    elements = ctg.row(ci)
                    row = strategy_row(elements, [self._compiled[p][a] for a in acts], n_lines, bd[0], bd[1],
                                       topo)
                    why = row.reason if row.elements is None else _unsupported_kinds(row.elements)
                    if row.elements is None or why:
                        rows.append(elements)   # never run: its reason says why
                        reasons[k] = why
                        continue
                    rows.append(row.elements)
                    if row.triplets:
                        triplets[k] = list(row.triplets)
                    changed: dict[int, RowBlock] = {b: (y, GRID_ENDS, GRID_ENDS)
                                                    for b, y in row.branch_y.items()}
                    if row.branch_ends:
                        assert topo is not None   # moves run on the union pattern
                        changed.update({b: (row.branch_ends_y.get(b, topo.branch_y[b]), f2, t2)
                                        for b, (f2, t2) in row.branch_ends.items()})
                    if changed:
                        blocks[k] = changed
                    if row.empty_buses or row.sbus or row.pv_release or row.pv_set or row.gen_bus:
                        moves[k] = RowMoves(list(row.empty_buses), list(row.sbus), list(row.pv_release),
                                            list(row.pv_set), list(row.gen_bus))
            lists.append(element_rows(rows, triplets, blocks, reasons, moves))
            opened.append(rows.opened())
            all_blocks.append(blocks)
        self._s.set_rows(lists)
        self._opened, self._blocks = opened, all_blocks
        if any(self._strategies) and (self._strategy_warm_start
                                      or self._strategy_condition is not StrategyCondition.TRUE):
            # each strategy released by its contingency as it finishes (the same grid's row)
            assert self._row0 is not None
            parent: list[int] = []
            for p, ctg in enumerate(self._ctg):
                r0 = int(self._row0[p])
                parent += [-1] * len(ctg) + [r0 + ci for ci, _ in self._strategies[p]]
            self._s.set_streaming(parent, self._strategy_condition.code, self._strategy_warm_start)
        self._pushed = True

    def _branch_data_of(self, p: int) -> BranchDataArgs:
        from .._ls2g_utils import extract_branch_data

        bd = self._branch_data[p]
        if bd is None:
            bd = self._branch_data[p] = extract_branch_data(self._grids[p])[0]
        return bd

    def _prepare_unions(self) -> list[TopologyContext | None]:
        """Each grid's union pattern for its strategies' bus moves (as
        :class:`ContingencyAnalysisGPU`'s, over every strategy registered), and the context its rows
        are placed with (None: no move). A grid's spare buses join the union numbering, keyed like
        its other buses: when they change, the union and the session are rebuilt (:meth:`_rebuild`)."""
        from ..contingency_analysis._strategies import plan_union, topology_context

        plans: list[UnionPlan | None] = []
        for p, grid in enumerate(self._grids):
            if not self._strategies[p] or not any(a.moves for a in self._compiled[p]):
                plans.append(None)
                continue
            bd = self._branch_data_of(p)
            combos = {acts for _, acts in self._strategies[p]}
            plans.append(plan_union(grid, self._compiled[p], combos, len(grid.get_lines()), bd[0], bd[1]))
        spares: list[SpareArg] = [
            (list(pl.parents), list(pl.entries), list(pl.spare_global)) if pl is not None else ([], [], [])
            for pl in plans]
        if spares != self._spares:
            self._rebuild(spares)
        out: list[TopologyContext | None] = []
        for p, (grid, pl) in enumerate(zip(self._grids, plans, strict=True)):
            if pl is None:
                out.append(None)
                continue
            bd = self._branch_data_of(p)
            out.append(topology_context(grid, pl, len(grid.get_lines()), bd[0], bd[1]))
        return out

    def _rebuild(self, spares: list[SpareArg]) -> None:
        """The union and the session on these spare buses (the options kept): every grid's inputs,
        base state and analysis again -- once per change of the strategies' moves."""
        t0 = time.perf_counter()
        old = self._s
        self._spares = spares
        self._union = GridUnion.build(self._grids, self._keys, [sp[2] for sp in spares])
        t_union = 1e3 * (time.perf_counter() - t0)
        self._s = self._new_session()
        self._s.copy_options_from(old)
        self._loading = None
        self._violations = None
        self._timings = None
        self._build_timings = {"keys and union numbering": t_union, **dict(self._s.build_ms)}

    def n_spare_buses(self, p: int) -> int:
        """The buses grid ``p``'s strategies' bus moves add after its solver buses (its
        :meth:`get_V` columns past them)."""
        return len(self._spares[p][0])

    def batch_bus_ids(self, p: int) -> IntArray:
        """Grid ``p``'s global (lightsim2grid) bus id of every :meth:`get_V` column: its solver
        buses, then its spare buses."""
        base: IntArray = np.asarray(self._grids[p].id_ac_solver_to_me(), dtype=np.int64)
        spare: IntArray = np.asarray(self._spares[p][2], dtype=np.int64)
        n_base = int(base.shape[0])
        out: IntArray = np.empty(n_base + int(spare.shape[0]), dtype=np.int64)
        out[:n_base] = base
        out[n_base:] = spare
        return out

    def _branch_key(self, b: BranchName) -> BranchKey:
        if isinstance(b, tuple):
            if b not in self._branch_key_set:
                raise KeyError(f"branch {b!r}: no grid has it")
            return b
        found = [k for k in (("line", str(b)), ("trafo", str(b))) if k in self._branch_key_set]
        if not found:
            raise KeyError(f"branch {b!r}: no grid has a line or a trafo of that name")
        if len(found) > 1:
            raise KeyError(f"branch {b!r}: both a line and a trafo; say ('line', {b!r}) or ('trafo', {b!r})")
        return cast("BranchKey", found[0])

    def _own_branch_of_union(self) -> list[IntArray]:
        """Per grid, its branch id of each union branch (-1: it has none)."""
        out: list[IntArray] = []
        for m in self._union.branch_to_union:
            own = np.full(self._union.n_branch, -1, dtype=np.int64)
            own[m] = np.arange(m.shape[0])
            out.append(own)
        return out

    def _aligned(self) -> list[tuple[BranchKey, ...]]:
        if self._names is None:
            raise ValueError("rows line up across the grids with add_contingencies_by_name() only")
        return self._names

    def _violation_arrays(self) -> dict[str, NDArray[Any]]:
        self._check_computed()
        if not self.compute_limit_violations:
            raise RuntimeError("no violations: compute() with compute_limit_violations=True")
        if self._violations is None:
            v = self._s.get_violations()
            self._violations = {
                "count": np.asarray(v.count), "truncated": np.asarray(v.truncated),
                "count_low_voltage": np.asarray(v.count_low_voltage),
                "count_high_voltage": np.asarray(v.count_high_voltage),
                "count_current": np.asarray(v.count_current),
                "element_type": np.asarray(v.element_type), "element_id": np.asarray(v.element_id),
                "side": np.asarray(v.side), "type": np.asarray(v.type),
                "value": np.asarray(v.value), "limit": np.asarray(v.limit)}
        return self._violations

    def _check_computed(self) -> None:
        if self._timings is None:
            raise RuntimeError("no results: compute() first")

    def _results(self) -> _Session:
        self._check_computed()
        return self._s

    def _rows_check(self, p: int | None) -> IntArray:
        if self._row0 is None:
            raise RuntimeError("no contingency: add_contingencies() / _by_name() / _by_branch_id() / "
                               "add_all_n1_contingencies() first")
        if p is not None and not 0 <= p < self.n_grids:
            raise IndexError(f"grid {p}: there are {self.n_grids}")
        return self._row0

    def _of(self, a: _A, p: int | None, across: bool = False) -> _A:
        if across:
            if p is not None:
                raise ValueError("across=True gives every grid: no p")
            n = len(self._aligned())   # each grid's contingency rows (its strategies follow them)
            row0 = self._rows_check(None)
            picked = np.asarray([int(row0[q]) + k for q in range(self.n_grids) for k in range(n)],
                                dtype=np.int64)
            return cast("_A", a[picked].reshape(self.n_grids, n))
        if p is None:
            return a
        row0 = self._rows_check(p)
        return cast("_A", a[row0[p]:row0[p + 1]])


def _as_ids(ids: ContingencyIds) -> list[int]:
    if ids is None:
        return []
    if isinstance(ids, (int, np.integer)):
        return [int(ids)]
    return sorted({int(el) for el in ids})


def _unsupported_kinds(elements: CtgElements) -> str:
    """Why a multi-grid row cannot take these elements out yet ("": it can)."""
    for k, name in ((6, "static generators"), (7, "storage units"), (8, "SVCs"), (9, "HVDC lines")):
        if elements[k]:
            return f"takes out {name}, not supported in a multi-grid batch yet"
    return ""
