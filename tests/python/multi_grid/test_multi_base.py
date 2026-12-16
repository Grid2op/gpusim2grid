"""Step 2 of docs/dev_notes/multi_network_plan.md: each grid's N state on the union system.

One base session per grid, on ONE union Ybus pattern and ONE union Jacobian pattern, the rows and
columns the grid lacks pinned: its own N state must be a solution there (lightsim2grid's V, kept
bit for bit by the presolved path, residual within the solver's tolerance), and a Newton started
away from it must come back to it -- the union system restricted to grid p is grid p's system.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from gpusim2grid import _gpusim2grid
from gpusim2grid._typing import ComplexArray, LSGrid
from gpusim2grid.multi_grid import GridUnion
from tests.python.helpers.common import parity_tol, requires_gpu
from tests.python.helpers.outer_device import needs_fp64

pytestmark = [
    requires_gpu,
    pytest.mark.skipif(not hasattr(_gpusim2grid, "_multi_grid_base_sessions"),
                       reason="built without the lightsim2grid bridge"),
]

#: Newton budget / tolerance of the sessions' solves (inputs, not comparison bounds)
MAX_ITER = 30
TOL = 1e-10

#: the series: (fixture, outer-loop grids)
SERIES = [("ieee14_day", False), ("ieee14_vc_day", False), ("ieee14_vc_outer_day", True)]


def _sessions(grids: list[LSGrid], outer: bool, tol: float = TOL) -> tuple[GridUnion, list[Any]]:
    union = GridUnion.build(grids)
    maps = [m.tolist() for m in union.solver_to_union]
    sessions = _gpusim2grid._multi_grid_base_sessions(  # pyright: ignore[reportPrivateUsage]
        grids, maps, union.n_bus, outer=outer, presolved_v=True, max_iter=MAX_ITER, tol=tol)
    return union, sessions


def _own_v(grid: LSGrid) -> ComplexArray:
    return np.asarray(grid.get_V_solver(), dtype=complex)


@pytest.mark.parametrize(("series", "outer"), SERIES[:2])
def test_every_n_state_solves_the_union_system(request, series, outer, residual_atol):
    grids = [s.grid for s in request.getfixturevalue(series)]
    union, sessions = _sessions(grids, outer)
    for p, (grid, session) in enumerate(zip(grids, sessions, strict=True)):
        v = session.get_v()
        assert v.shape == (union.n_bus,)
        assert_array_equal(v[union.solver_to_union[p]], _own_v(grid))   # presolved: V as given
        F = np.asarray(session.get_F())
        assert np.abs(F).max() <= residual_atol, f"grid {p}"


@needs_fp64
def test_an_outer_grid_poses_its_own_residual_on_the_union(ieee14_vc_outer_day):
    """An outer-loop grid's base inputs are not a converged inner state (its generator buses at
    their set-points; the loops' controls reach the rows through the model): checked as the
    single-grid outer session builds it, with no residual check. On the union system each grid
    must pose the residual its own session poses, row for row; the rows it lacks, zero."""
    grids = [s.grid for s in ieee14_vc_outer_day]
    union = GridUnion.build(grids)
    maps = [m.tolist() for m in union.solver_to_union]
    merged = _gpusim2grid._merge_ledgers(grids, maps, union.n_bus, outer=True)  # pyright: ignore[reportPrivateUsage]
    _, sessions = _sessions(grids, outer=True, tol=float("inf"))
    for p, (grid, session) in enumerate(zip(grids, sessions, strict=True)):
        ((own,),) = [_sessions([grid], outer=True, tol=float("inf"))[1]]
        F_own, F_union = np.asarray(own.get_F()), np.asarray(session.get_F())
        rows = np.asarray(merged["row_of"][p])
        assert np.abs(F_own).max() > 0
        assert_allclose(F_union[rows], F_own, rtol=0, atol=parity_tol("lockstep"), err_msg=f"grid {p}")
        lacks = np.setdiff1d(np.arange(F_union.shape[0]), rows)
        assert_array_equal(F_union[lacks], 0.0)


@pytest.mark.parametrize(("series", "outer"), SERIES[:2])
def test_a_newton_on_the_union_comes_back_to_each_n_state(request, series, outer, solver_atol):
    """From every bus at its N magnitude and a zero angle: the union system of grid p converges
    to grid p's own N state."""
    grids = [s.grid for s in request.getfixturevalue(series)]
    union, sessions = _sessions(grids, outer)
    for p, (grid, session) in enumerate(zip(grids, sessions, strict=True)):
        own = _own_v(grid)
        start = np.ones(union.n_bus, dtype=complex)
        start[union.solver_to_union[p]] = np.abs(own)
        t = session.resolve(start, max_iter=MAX_ITER, tol=TOL)
        assert t.converged, f"grid {p}"
        assert t.nb_iter > 1
        assert_allclose(session.get_v()[union.solver_to_union[p]], own, rtol=0, atol=solver_atol)


def test_the_union_system_is_one_pattern(ieee14_day):
    """Every session solves the same Jacobian pattern (one cuDSS analysis can serve them all)."""
    _, sessions = _sessions([s.grid for s in ieee14_day], outer=False)
    patterns = [session.get_J()[:2] for session in sessions]
    for indptr, indices in patterns[1:]:
        assert_array_equal(indptr, patterns[0][0])
        assert_array_equal(indices, patterns[0][1])
