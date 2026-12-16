# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""``MultiGridContingencyAnalysisGPU``: the contingencies of P grids in one GPU batch."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np

from .. import _gpusim2grid as _cpp
from .._outer_loops import OuterLoopsBackend
from ..contingency_analysis._scheduling import resolve_linear_solver
from ._union import GridKeys, GridUnion, grid_keys

if TYPE_CHECKING:
    from .._gpusim2grid import BatchTimings, OuterRowResult
    from .._typing import ComplexArray, FloatArray, IntArray, IntLike, LSGrid
    from ..contingency_analysis._scheduling import LinearSolverArg
    from ..enums import OuterLoopsBackendLike

__all__ = ["MultiGridContingencyAnalysisGPU"]

_A = TypeVar("_A", bound="np.ndarray[Any, Any]")


class MultiGridContingencyAnalysisGPU:
    """The contingency analyses of P solved grids -- snapshots of one network, e.g. one day --
    in one GPU batch.

    The grids share one Jacobian pattern (the union of theirs, :class:`GridUnion`), each keeping
    its own values: every row is posed on its own grid's data and warm-started from its own grid's
    N state, and comes out as that grid's own :class:`~gpusim2grid.ContingencyAnalysisGPU` row
    (same status and iterations, the same V up to rounding). Each grid has its own contingency
    list, in its own branch ids. Results come back per grid, in its own solver bus numbering.

    The schedule is the continuous one, with ``handle_disconnected_grid`` (an island is masked,
    its V NaN): what the batch is tested with. Known limitations: § 4 of
    ``docs/dev_notes/multi_network_plan.md``.

    :param grids: the solved lightsim2grid grids (their ``V`` is their N state). With
        ``outer_loops``, solved by their ``NROuter_*`` algorithm: every row resumes from where its
        grid's own solve left its loops (``init_from_n_powerflow``).
    :param keys: how the grids' buses and branches are matched (default :func:`grid_keys`:
        voltage level and local bus index, branch names). Decides only the union's size.
    :param batch_size: slots of the batch, shared by every grid's rows.
    :param nb_iter: Newton budget of a row; ``tol`` its convergence (pu, ``||F||inf``).
    :param linear_solver: ``'cudss'`` / ``'own_lu'`` (None: the process default).
    :param ir_n_steps: cuDSS / own LU iterative refinement after every solve.
    :param max_iter_base, tol_base: the grids' N-state check.
    :param outer_loops: run every grid's outer loops on its rows (lightsim2grid's ``NROuter_*``
        loops), ``outer_loops_backend='device'`` only.
    :param device: the CUDA device (-1: the current one).
    """

    def __init__(self, grids: Sequence[LSGrid], *, keys: Callable[[LSGrid], GridKeys] = grid_keys,
                 batch_size: IntLike = 2048, nb_iter: IntLike = 30, tol: float = 1e-8,
                 linear_solver: LinearSolverArg = None, ir_n_steps: IntLike = 0,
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
        self._outer_loops = bool(outer_loops)
        self._union = GridUnion.build(self._grids, keys)
        self._s = _cpp._multi_grid_session(  # pyright: ignore[reportPrivateUsage]  # this facade's binding
            list(self._grids), [m.tolist() for m in self._union.solver_to_union],
            [m.tolist() for m in self._union.branch_to_union], self._union.n_bus,
            batch_size=int(batch_size), nb_iter=int(nb_iter), tol=float(tol),
            linear_solver=resolve_linear_solver(linear_solver), ir_n_steps=int(ir_n_steps),
            max_iter_base=int(max_iter_base), tol_base=float(tol_base), device=int(device),
            outer_loops=self._outer_loops, outer_loops_backend=backend.value)
        self._row0: IntArray | None = None      # [P + 1] each grid's first row, once contingencies are set
        self._timings: BatchTimings | None = None

    # ---- the grids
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

    # ---- contingencies, run
    def add_contingencies_by_branch_id(self, contingencies: Sequence[Sequence[Sequence[IntLike]]]) -> None:
        """One contingency list per grid (``[]`` for none), each contingency a list of that grid's
        branch ids (lines then trafos, as :meth:`ContingencyAnalysisGPU.add_contingencies_by_branch_id`).
        Replaces the lists given before."""
        if len(contingencies) != self.n_grids:
            raise ValueError(f"one contingency list per grid: {self.n_grids} grids, "
                             f"{len(contingencies)} lists")
        lists = [[[int(b) for b in c] for c in per_grid] for per_grid in contingencies]
        self._s.set_contingencies(lists)
        self._row0 = np.concatenate([[0], np.cumsum([len(c) for c in lists])]).astype(np.int64)
        self._timings = None

    def compute(self) -> BatchTimings:
        """Solve every grid's contingencies in one batch; returns the run's timings."""
        if self._row0 is None:
            raise RuntimeError("add_contingencies_by_branch_id() first")
        self._timings = self._s.run()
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
        if self._row0 is None:
            raise RuntimeError("add_contingencies_by_branch_id() first")
        return np.repeat(np.arange(self.n_grids), np.diff(self._row0))

    def rows_of(self, p: int) -> IntArray:
        """The batch rows of grid ``p``'s contingencies, in its list's order."""
        row0 = self._rows_check(p)
        return np.arange(row0[p], row0[p + 1], dtype=np.int64)

    # ---- results
    def get_row_status(self, p: int | None = None) -> IntArray:
        """Each row's :class:`~gpusim2grid.RowStatus` (grid ``p``'s rows; None: the whole batch)."""
        return self._of(np.asarray(self._results().get_row_status(), dtype=np.int64), p)

    def get_row_iterations(self, p: int | None = None) -> IntArray:
        """Each row's Newton iterations (with the outer loops: of its last inner solve)."""
        return self._of(np.asarray(self._results().get_row_iterations(), dtype=np.int64), p)

    def get_residuals(self, p: int | None = None) -> FloatArray:
        """Each row's ``||F||inf`` (pu; NaN for a row never simulated)."""
        return self._of(np.asarray(self._results().get_residuals(), dtype=np.float64), p)

    def get_V(self, p: int, rows: Sequence[IntLike] | IntArray | None = None) -> ComplexArray:
        """Grid ``p``'s voltages, ``(n_rows, n_bus)`` in its own solver bus numbering (as its
        own analysis' ``V_results``): its rows ``rows`` (indices in its list; None: all). NaN on
        a masked island. Only these rows are downloaded."""
        own = self.rows_of(p)
        sel = own if rows is None else own[np.asarray(rows, dtype=np.int64)]
        v = self.get_V_union(sel)
        return v[:, self._union.solver_to_union[p]]

    def get_V_union(self, rows: Sequence[IntLike] | IntArray) -> ComplexArray:
        """Batch rows ``rows``' voltages on the union buses, ``(len(rows), union.n_bus)`` (a bus
        the row's grid lacks: 1 pu)."""
        r = [int(i) for i in rows]
        if any(i < 0 or i >= self.n_rows for i in r):
            raise IndexError(f"a row out of the batch's {self.n_rows}")
        v = np.asarray(self._results().get_V_rows(r))
        return v.reshape(len(r), self._union.n_bus)

    def get_outer_results(self, p: int | None = None) -> list[OuterRowResult]:
        """With ``outer_loops``: each row's lightsim2grid ``OuterRowResult`` (its grid's own ids)."""
        if not self._outer_loops:
            raise ValueError("no outer loops: built with outer_loops=False")
        res = self._results().get_outer_results()
        if p is None:
            return res
        return [res[int(i)] for i in self.rows_of(p)]

    # ---- helpers
    def _check_computed(self) -> None:
        if self._timings is None:
            raise RuntimeError("no results: compute() first")

    def _results(self) -> _cpp._MultiGridContingencySession:  # pyright: ignore[reportPrivateUsage]
        self._check_computed()
        return self._s

    def _rows_check(self, p: int) -> IntArray:
        if self._row0 is None:
            raise RuntimeError("add_contingencies_by_branch_id() first")
        if not 0 <= p < self.n_grids:
            raise IndexError(f"grid {p}: there are {self.n_grids}")
        return self._row0

    def _of(self, a: _A, p: int | None) -> _A:
        if p is None:
            return a
        row0 = self._rows_check(p)
        return cast("_A", a[row0[p]:row0[p + 1]])
