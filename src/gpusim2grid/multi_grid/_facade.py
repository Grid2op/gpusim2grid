# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""``MultiGridContingencyAnalysisGPU``: the contingencies of P grids in one GPU batch."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np

from .. import _gpusim2grid as _cpp
from .._outer_loops import OuterLoopsBackend
from ..contingency_analysis._limit_violations import LimitViolation, LimitViolationType, ViolationElementType
from ..contingency_analysis._scheduling import (
    OUTER_FAILURE_STATUSES,
    SchedulingEngineMixin,
    resolve_scheduling,
)
from ._rows import branch_rows
from ._union import BranchKey, GridKeys, GridUnion, grid_keys

if TYPE_CHECKING:
    from .._gpusim2grid import BatchTimings, OuterRowResult, TailCalibration
    from .._gpusim2grid import _MultiGridContingencySession as _Session
    from .._ls2g_utils import BranchDataArgs
    from .._options import CudssTailArg, DiagnosticsArg, OwnLuOptionsArg, OwnLuTailArg
    from .._typing import ComplexArray, FloatArray, IntArray, IntLike, LSGrid, NDArray
    from ..contingency_analysis._scheduling import LinearSolverArg, SchedulingArg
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
    :meth:`add_contingencies_by_branch_id` (one list per grid, in its own ids) or
    :meth:`add_all_n1_contingencies` (every branch each grid has in service).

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
    :param linear_solver: ``'cudss'`` / ``'own_lu'`` (None: the process default). Mutable.
    :param ir_n_steps: iterative refinement after every solve (pass 1 with ``outer_loops``).
        Mutable (the N states keep the construction value).
    :param linear_solver_options, diagnostics, cudss_tail, own_lu_tail: as
        :class:`~gpusim2grid.ContingencyAnalysisGPU`'s (:meth:`effective_options` reports them).
        Mutable.
    :param compute_limit_violations: check every row against its grid's own limits (bus voltages,
        branch currents, lightsim2grid's), on the device: :meth:`get_violations`. Mutable, as
        ``violation_tol`` (a row whose residual is above: DIVERGENCE), ``violation_rel_tol`` (the
        relative margin past a limit) and ``violation_capacity`` (the most severe records kept per
        row and type), with :class:`~gpusim2grid.ContingencyAnalysisGPU`'s defaults.
    :param max_iter_base, tol_base: the grids' N-state solve / check.
    :param outer_loops: run every grid's outer loops on its rows (lightsim2grid's ``NROuter_*``
        loops), ``outer_loops_backend='device'`` only.
    :param device: the CUDA device (-1: the current one).
    """

    def __init__(self, grids: Sequence[LSGrid], *, keys: Callable[[LSGrid], GridKeys] = grid_keys,
                 init_from_n_powerflow: bool = True,
                 batch_size: IntLike = 2048, nb_iter: IntLike = 30, tol: float | None = None,
                 linear_solver: LinearSolverArg = None, ir_n_steps: IntLike = 0,
                 linear_solver_options: OwnLuOptionsArg = None, diagnostics: DiagnosticsArg = None,
                 cudss_tail: CudssTailArg = None, own_lu_tail: OwnLuTailArg = None,
                 compute_limit_violations: bool = False, violation_tol: float = 1e-6,
                 violation_rel_tol: float = 1e-9, violation_capacity: IntLike = 16,
                 max_iter_base: IntLike = 30, tol_base: float = 1e-8,
                 outer_loops: bool = False,
                 outer_loops_backend: OuterLoopsBackendLike = OuterLoopsBackend.DEVICE,
                 device: IntLike = -1) -> None:
        if len(grids) == 0:
            raise ValueError("MultiGridContingencyAnalysisGPU: no grid")
        backend = OuterLoopsBackend(outer_loops_backend)
        if outer_loops and backend is not OuterLoopsBackend.DEVICE:
            raise ValueError("a multi-grid batch runs the outer loops on the device only "
                             f"(outer_loops_backend='device'), not {backend.value!r}")
        self._grids: tuple[LSGrid, ...] = tuple(grids)
        t0 = time.perf_counter()
        self._union = GridUnion.build(self._grids, keys)
        self._branch_key_set: frozenset[BranchKey] = frozenset(self._union.branch_keys)
        t_union = 1e3 * (time.perf_counter() - t0)
        self._s = _cpp._multi_grid_session(  # pyright: ignore[reportPrivateUsage]  # this facade's binding
            list(self._grids), [m.tolist() for m in self._union.solver_to_union],
            [m.tolist() for m in self._union.branch_to_union], self._union.n_bus,
            init_from_n_powerflow=bool(init_from_n_powerflow),
            max_iter_base=int(max_iter_base), tol_base=float(tol_base), device=int(device),
            outer_loops=bool(outer_loops), outer_loops_backend=backend.value)
        self.batch_size = batch_size
        self.nb_iter = nb_iter
        self.tol = tol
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
        self._violations: dict[str, NDArray[Any]] | None = None   # the last run's arrays, once downloaded
        self._branch_data: list[BranchDataArgs | None] = [None] * len(self._grids)   # get_flows
        self._contingencies: list[list[list[int]]] | None = None   # per grid, its own branch ids
        self._names: list[tuple[BranchKey, ...]] | None = None      # add_contingencies_by_name's
        self._row0: IntArray | None = None      # [P + 1] each grid's first row, once contingencies are set
        self._timings: BatchTimings | None = None
        self._build_timings: dict[str, float] = {"keys and union numbering": t_union,
                                                  **dict(self._s.build_ms)}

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
    def add_contingencies_by_branch_id(self, contingencies: Sequence[Sequence[Sequence[IntLike]]]) -> None:
        """One contingency list per grid (``[]`` for none), each contingency a list of that grid's
        branch ids (lines then trafos, as :meth:`ContingencyAnalysisGPU.add_contingencies_by_branch_id`).
        Replaces the lists given before."""
        if len(contingencies) != self.n_grids:
            raise ValueError(f"one contingency list per grid: {self.n_grids} grids, "
                             f"{len(contingencies)} lists")
        lists = [[[int(b) for b in c] for c in per_grid] for per_grid in contingencies]
        self._set(lists, names=None)

    def add_contingencies_by_name(self, contingencies: Sequence[Sequence[BranchName]]) -> None:
        """The same contingencies for every grid, each a list of branch names (a line's or a
        trafo's; ``("line" | "trafo", name)`` when one name is both). Row ``k`` of every grid is
        contingency ``k`` (:meth:`get_V_across`, the ``(n_grids, n_contingencies)`` views of
        :meth:`get_row_status` & co with ``across=True``). A branch a grid does not have is out of
        service there: tripping it changes nothing (as tripping an open branch). KeyError for a
        name no grid has. Replaces the lists given before."""
        resolved = [tuple(self._branch_key(b) for b in c) for c in contingencies]
        own = self._own_branch_of_union()
        index = {k: u for u, k in enumerate(self._union.branch_keys)}
        lists: list[list[list[int]]] = []
        for p in range(self.n_grids):
            lists.append([[int(own[p][index[k]]) for k in c if own[p][index[k]] >= 0] for c in resolved])
        self._set(lists, names=resolved)

    def add_all_n1_contingencies(self) -> None:
        """Each grid's N-1: every branch in service in that grid, alone, in its branch order (lines
        then trafos). The grids' lists differ when their topologies do. Replaces the lists given
        before."""
        lists: list[list[list[int]]] = []
        for grid in self._grids:
            lines = [i for i, el in enumerate(grid.get_lines()) if el.connected_global]
            n_lines = len(grid.get_lines())
            trafos = [n_lines + i for i, el in enumerate(grid.get_trafos()) if el.connected_global]
            lists.append([[b] for b in lines + trafos])
        self._set(lists, names=None)

    def get_contingencies(self, p: int) -> list[list[int]]:
        """Grid ``p``'s contingencies, in its own branch ids (lines then trafos)."""
        self._rows_check(p)
        assert self._contingencies is not None
        return [list(c) for c in self._contingencies[p]]

    @property
    def n_contingencies(self) -> int:
        """With :meth:`add_contingencies_by_name`: the contingencies every grid has."""
        return len(self._aligned())

    # ---- run
    def compute(self) -> BatchTimings:
        """Solve every grid's contingencies in one batch; returns the run's timings."""
        if self._row0 is None:
            raise RuntimeError("no contingency: add_contingencies_by_name() / _by_branch_id() / "
                               "add_all_n1_contingencies() first")
        self._timings = None
        self._violations = None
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
        """Rows of the batch: every grid's contingencies, grid after grid."""
        return 0 if self._row0 is None else int(self._row0[-1])

    @property
    def row_snapshot(self) -> IntArray:
        """The grid of each row of the batch."""
        row0 = self._rows_check(None)
        return np.repeat(np.arange(self.n_grids), np.diff(row0))

    def rows_of(self, p: int) -> IntArray:
        """The batch rows of grid ``p``'s contingencies, in its list's order."""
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

    def get_V(self, p: int, rows: Sequence[IntLike] | IntArray | None = None) -> ComplexArray:
        """Grid ``p``'s voltages, ``(n_rows, n_bus)`` in its own solver bus numbering (as its
        own analysis' ``V_results``): its rows ``rows`` (indices in its list; None: all). NaN on
        a masked island. Only these rows are downloaded."""
        own = self.rows_of(p)
        sel = own if rows is None else own[np.asarray(rows, dtype=np.int64)]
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

    def get_violations(self, p: int,
                       rows: Sequence[IntLike] | IntArray | None = None) -> list[list[LimitViolation]]:
        """Grid ``p``'s limit violations (``compute_limit_violations``), one list per row ``rows``
        (indices in its list; None: all), as its own :meth:`ContingencyAnalysisGPU.get_violations`:
        a bus by its solver id, a line / trafo by its own id; one GRID record for a row not simulated
        (NOT_SIMULATED) or not converged (DIVERGENCE). Per type, the ``violation_capacity`` most
        severe records (ties may be kept in another order than its own analysis')."""
        arr = self._violation_arrays()
        own = self.rows_of(p)
        sel = own if rows is None else own[np.asarray(rows, dtype=np.int64)]
        counts = arr["count"]
        stride = len(arr["element_type"]) // max(len(counts), 1)
        status = self.get_row_status()
        bus_own = np.full(self._union.n_bus, -1, dtype=np.int64)
        bus_own[self._union.solver_to_union[p]] = np.arange(self._union.solver_to_union[p].shape[0])
        branch_own = self._own_branch_of_union()[p]
        n_lines = len(self._grids[p].get_lines())
        out: list[list[LimitViolation]] = []
        for r in sel.tolist():
            if int(status[r]) in OUTER_FAILURE_STATUSES:
                out.append([LimitViolation(ViolationElementType.GRID, -1, 0, LimitViolationType.DIVERGENCE,
                                           float("nan"), float("nan"))])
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

    def get_flows(self, p: int,
                  rows: Sequence[IntLike] | IntArray | None = None) -> tuple[FloatArray, FloatArray]:
        """Grid ``p``'s branch currents (A), origin and extremity side, ``(n_rows, n_branches)`` over
        its own branches (lines then trafos), for its rows ``rows`` (indices in its list; None:
        all): computed on the host from those rows' V and its own branch admittances, the formula of
        :meth:`ContingencyAnalysisGPU.compute_flows`; 0 on the branches a row trips, as there. A
        branch with a masked end (NaN V) is NaN. Only the rows asked are downloaded: a whole day's
        flows would be rows x branches."""
        from .._ls2g_utils import extract_branch_data
        from ..acpf_nr import compute_branch_flows_cpu

        V = self.get_V(p, rows)
        bd = self._branch_data[p]
        if bd is None:
            bd = self._branch_data[p] = extract_branch_data(self._grids[p])[0]
        f, t, yff, yft, ytf, ytt, vn, sn = bd
        i_or, i_ex = compute_branch_flows_cpu(V, f, t, yff, yft, ytf, ytt, vn, sn)
        assert self._contingencies is not None   # get_V checked
        own = self._contingencies[p]
        picked = range(len(own)) if rows is None else np.asarray(rows, dtype=np.int64).tolist()
        for i, r in enumerate(picked):
            i_or[i, own[r]] = 0.
            i_ex[i, own[r]] = 0.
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

    def get_outer_results(self, p: int | None = None) -> list[OuterRowResult]:
        """With ``outer_loops``: each row's lightsim2grid ``OuterRowResult`` (its grid's own ids)."""
        if not self.outer_loops:
            raise ValueError("no outer loops: built with outer_loops=False")
        res = self._results().get_outer_results()
        if p is None:
            return res
        return [res[int(i)] for i in self.rows_of(p)]

    # ---- helpers
    def _set(self, lists: list[list[list[int]]], names: list[tuple[BranchKey, ...]] | None) -> None:
        self._s.set_rows(branch_rows(lists))
        self._contingencies = lists
        self._names = names
        self._row0 = np.concatenate([[0], np.cumsum([len(c) for c in lists])]).astype(np.int64)
        self._timings = None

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
            raise RuntimeError("no contingency: add_contingencies_by_name() / _by_branch_id() / "
                               "add_all_n1_contingencies() first")
        if p is not None and not 0 <= p < self.n_grids:
            raise IndexError(f"grid {p}: there are {self.n_grids}")
        return self._row0

    def _of(self, a: _A, p: int | None, across: bool = False) -> _A:
        if across:
            if p is not None:
                raise ValueError("across=True gives every grid: no p")
            return cast("_A", a.reshape(self.n_grids, len(self._aligned())))
        if p is None:
            return a
        row0 = self._rows_check(p)
        return cast("_A", a[row0[p]:row0[p + 1]])
