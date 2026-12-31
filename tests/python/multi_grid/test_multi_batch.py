"""Step 3 of docs/dev_notes/multi_network_plan.md: P grids' contingency analyses in ONE batch.

Every row of the multi-grid batch is its own grid's contingency, posed on the union system in a
slot any grid's rows share: it must come out exactly as that grid's own analysis -- the same
status, the same Newton iterations, the same voltages up to rounding (two paths of the same
algorithm: the systems differ only by the identity rows the grid lacks) and the same masked
buses (NaN).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from gpusim2grid import _gpusim2grid
from gpusim2grid._typing import LSGrid
from gpusim2grid.multi_grid import GridUnion
from gpusim2grid.multi_grid._rows import branch_rows
from tests.python.helpers.common import parity_tol, requires_gpu
from tests.python.helpers.multi_grid import rotated
from tests.python.helpers.outer_device import needs_fp64

pytestmark = [
    requires_gpu,
    needs_fp64,
    pytest.mark.skipif(not hasattr(_gpusim2grid, "_multi_grid_session"),
                       reason="built without the lightsim2grid bridge"),
]

#: Newton budget of a row and its convergence (pu): inputs, not comparison bounds
NB_ITER = 20
TOL = 1e-8
#: a small batch: the rows of several grids share every slot, the tail runs
BATCH = 16


def _n1(grid: LSGrid) -> list[list[int]]:
    """Every connected branch of the grid alone (lines then trafos)."""
    lines = [i for i, el in enumerate(grid.get_lines()) if el.connected_global]
    n_lines = len(grid.get_lines())
    trafos = [n_lines + i for i, el in enumerate(grid.get_trafos()) if el.connected_global]
    return [[b] for b in lines + trafos]


def _own_analysis(grid: LSGrid, ctgs: list[list[int]], ir_n_steps: int = 0) -> tuple[Any, Any, Any]:
    from gpusim2grid import ContingencyAnalysisGPU
    ca = ContingencyAnalysisGPU(grid, nb_iter=NB_ITER, tol=TOL, scheduling="continuous",
                                handle_disconnected_grid=True, reference_slack="grid", batch_size=BATCH,
                                ir_n_steps=ir_n_steps)
    ca.add_contingencies_by_branch_id(ctgs)
    ca.compute()
    v = ca.V_results.to_numpy().reshape(len(ctgs), -1)
    return np.asarray(ca.get_row_status()), np.asarray(ca.get_row_iterations()), v


def _multi(grids: list[LSGrid], ctgs: list[list[list[int]]], ir_n_steps: int = 0) -> tuple[GridUnion, Any]:
    union = GridUnion.build(grids)
    session = _gpusim2grid._multi_grid_session(  # pyright: ignore[reportPrivateUsage]
        grids, [m.tolist() for m in union.solver_to_union], [m.tolist() for m in union.branch_to_union],
        union.n_bus, batch_size=BATCH, nb_iter=NB_ITER, tol=TOL, ir_n_steps=ir_n_steps)
    session.set_rows(branch_rows(ctgs))
    session.run()
    return union, session


def test_every_row_is_its_own_grids_contingency(ieee14_day):
    grids = [s.grid for s in ieee14_day]
    ctgs = [_n1(g) for g in grids]
    union, session = _multi(grids, ctgs)
    n_rows = sum(len(c) for c in ctgs)
    assert session.n_rows == n_rows
    status = np.asarray(session.get_row_status())
    iters = np.asarray(session.get_row_iterations())
    v = np.asarray(session.get_V_results()).reshape(n_rows, union.n_bus)
    snap = np.asarray(session.row_snapshot())
    for p, (grid, c) in enumerate(zip(grids, ctgs, strict=True)):
        rows = np.flatnonzero(snap == p)
        assert len(rows) == len(c)
        st_own, it_own, v_own = _own_analysis(grid, c)
        assert_array_equal(status[rows], st_own, err_msg=f"grid {p}")
        assert_array_equal(iters[rows], it_own, err_msg=f"grid {p}")
        v_p = v[rows][:, union.solver_to_union[p]]
        assert_array_equal(np.isnan(v_p), np.isnan(v_own), err_msg=f"grid {p}: masked buses")
        assert_allclose(np.nan_to_num(v_p), np.nan_to_num(v_own), rtol=0, atol=parity_tol("state"),
                        err_msg=f"grid {p}")


def test_the_grids_islands_are_their_own(ieee14_day):
    """A branch whose trip islands a bus of one grid only (a bus split, a line already out):
    masked there, not in the others."""
    grids = [s.grid for s in ieee14_day]
    ctgs = [_n1(g) for g in grids]
    union, session = _multi(grids, ctgs)
    masked = session.masked_buses()
    snap = np.asarray(session.row_snapshot())
    absent = [np.flatnonzero(~union.present(p)) for p in range(len(grids))]
    for r, m in enumerate(masked):
        assert not set(m) & set(absent[snap[r]].tolist()), "a grid masks a bus it does not have"
    per_grid = [{tuple(m) for r, m in enumerate(masked) if snap[r] == p} for p in range(len(grids))]
    assert any(per_grid[p] != per_grid[0] for p in range(1, len(grids)))


def test_one_grid_is_its_own_analysis(ieee14_day):
    grid = ieee14_day[0].grid
    ctgs = _n1(grid)
    union, session = _multi([grid], [ctgs])
    st_own, it_own, v_own = _own_analysis(grid, ctgs)
    assert_array_equal(np.asarray(session.get_row_status()), st_own)
    assert_array_equal(np.asarray(session.get_row_iterations()), it_own)
    v = np.asarray(session.get_V_results()).reshape(len(ctgs), union.n_bus)
    assert_allclose(np.nan_to_num(v), np.nan_to_num(v_own), rtol=0, atol=parity_tol("state"))


@pytest.mark.parametrize("series", ["ieee14_vc_day", "ieee14_day"])
def test_voltage_control_grids(request, series):
    """Remote regulation, two controllers sharing a group, a grid without any group, a group's
    generator off: each grid's groups are its own (per-snapshot tables), and a row stranding
    a group recovers it as its own analysis does."""
    grids = [s.grid for s in request.getfixturevalue(series)]
    ctgs = [_n1(g) for g in grids]
    union, session = _multi(grids, ctgs)
    n_rows = sum(len(c) for c in ctgs)
    status = np.asarray(session.get_row_status())
    iters = np.asarray(session.get_row_iterations())
    v = np.asarray(session.get_V_results()).reshape(n_rows, union.n_bus)
    snap = np.asarray(session.row_snapshot())
    for p, (grid, c) in enumerate(zip(grids, ctgs, strict=True)):
        rows = np.flatnonzero(snap == p)
        st_own, it_own, v_own = _own_analysis(grid, c)
        assert_array_equal(status[rows], st_own, err_msg=f"grid {p}")
        assert_array_equal(iters[rows], it_own, err_msg=f"grid {p}")
        v_p = v[rows][:, union.solver_to_union[p]]
        assert_array_equal(np.isnan(v_p), np.isnan(v_own), err_msg=f"grid {p}: masked buses")
        assert_allclose(np.nan_to_num(v_p), np.nan_to_num(v_own), rtol=0, atol=parity_tol("state"),
                        err_msg=f"grid {p}")


def test_mixed_series_one_batch(ieee14_day, ieee14_vc_day):
    """Grids with and without groups, split buses and remote regulators, all in one batch."""
    grids = [s.grid for s in ieee14_day] + [s.grid for s in ieee14_vc_day]
    ctgs = [_n1(g) for g in grids]
    union, session = _multi(grids, ctgs)
    n_rows = sum(len(c) for c in ctgs)
    v = np.asarray(session.get_V_results()).reshape(n_rows, union.n_bus)
    snap = np.asarray(session.row_snapshot())
    status = np.asarray(session.get_row_status())
    for p, (grid, c) in enumerate(zip(grids, ctgs, strict=True)):
        rows = np.flatnonzero(snap == p)
        st_own, _, v_own = _own_analysis(grid, c)
        assert_array_equal(status[rows], st_own, err_msg=f"grid {p}")
        v_p = v[rows][:, union.solver_to_union[p]]
        assert_allclose(np.nan_to_num(v_p), np.nan_to_num(v_own), rtol=0, atol=parity_tol("state"),
                        err_msg=f"grid {p}")


def _resolved(grid: LSGrid, edit: Callable[[LSGrid], None]) -> LSGrid:
    g = grid.copy()
    edit(g)
    if g.ac_pf(np.asarray(grid.get_V(), dtype=complex), 30, 1e-10).size == 0:
        raise RuntimeError("did not converge")
    return g


@pytest.mark.parametrize("case", ["moved", "one_slack_each"])
def test_grids_with_their_own_references(ieee14_day, case):
    """The second grid's angle reference elsewhere (the series' slack: gens 0 and 1, buses 0 and 6).
    moved: the second grid's reference forced on bus 6; the union needs one reference, the grids
    move to grid 0's (same solution, only which angle is pinned -- and which rows strand it: each
    row is compared with its grid's own analysis on that reference). one_slack_each: one
    generator sharing the slack per grid, not the same one: no participant is common to the grids,
    each keeps its own on the shared reference. Rows up to a constant angle."""
    gens = ieee14_day[0].grid.get_generators()
    grids, own = [], []
    for k, snap in enumerate(ieee14_day[:3]):
        if case == "moved":
            g = _resolved(snap.grid, (lambda g: g.set_angle_ref_bus(gens[1].bus_id)) if k == 1
                          else (lambda g: None))
            grids.append(g)
            own.append(_resolved(g, lambda g: g.set_angle_ref_bus(gens[0].bus_id)))
        else:
            g = _resolved(snap.grid, (lambda g: g.set_gen_can_join_slack(0, False)) if k == 1
                          else (lambda g: g.set_gen_can_join_slack(1, False)))
            grids.append(g)
            own.append(g)
    ctgs = [_n1(g) for g in grids]
    union, session = _multi(grids, ctgs)
    n_rows = sum(len(c) for c in ctgs)
    status = np.asarray(session.get_row_status())
    v = np.asarray(session.get_V_results()).reshape(n_rows, union.n_bus)
    snap = np.asarray(session.row_snapshot())
    for p, (grid, c) in enumerate(zip(own, ctgs, strict=True)):
        rows = np.flatnonzero(snap == p)
        st_own, _, v_own = _own_analysis(grid, c)
        assert_array_equal(status[rows], st_own, err_msg=f"grid {p}")
        v_p = rotated(v[rows][:, union.solver_to_union[p]], v_own)
        assert_array_equal(np.isnan(v_p), np.isnan(v_own), err_msg=f"grid {p}: masked buses")
        assert_allclose(np.nan_to_num(v_p), np.nan_to_num(v_own), rtol=0, atol=parity_tol("state"),
                        err_msg=f"grid {p}")


def test_an_island_holding_every_sharing_unit(ieee14_day):
    """The first grid's slack on B8-G alone, behind one transformer, the second's on the first
    two generators: the contingency islanding B8-G leaves nobody to share in the first grid only.
    Its reference takes the balance there; every row as its grid's own analysis. ir_n_steps=1:
    with a reference sharing nothing, cuDSS's static pivots leave up to 2e-9 on a row, varying from
    one run to the next (own LU: none)."""
    def alone(g: LSGrid) -> None:
        for gen in g.get_generators():
            g.set_gen_can_join_slack(gen.id, gen.name == "B8-G")
            if gen.name == "B8-G":
                g.set_gen_slack_weight(gen.id, 1.)
    grids = [_resolved(ieee14_day[0].grid, alone), ieee14_day[1].grid]
    ctgs = [_n1(g) for g in grids]
    union, session = _multi(grids, ctgs, ir_n_steps=1)
    slack = next(g for g in grids[0].get_generators() if g.name == "B8-G").bus_id
    s2me = np.asarray(grids[0].id_ac_solver_to_me(), dtype=int)
    slack_u = int(union.solver_to_union[0][int(np.flatnonzero(s2me == slack)[0])])
    snap = np.asarray(session.row_snapshot())
    assert any(slack_u in m for r, m in enumerate(session.masked_buses()) if snap[r] == 0)
    status = np.asarray(session.get_row_status())
    v = np.asarray(session.get_V_results()).reshape(len(snap), union.n_bus)
    for p, (grid, c) in enumerate(zip(grids, ctgs, strict=True)):
        rows = np.flatnonzero(snap == p)
        st_own, _, v_own = _own_analysis(grid, c, ir_n_steps=1)
        assert (st_own == int(_gpusim2grid.RowStatus.Converged)).all()
        assert_array_equal(status[rows], st_own, err_msg=f"grid {p}")
        v_p = rotated(v[rows][:, union.solver_to_union[p]], v_own)
        assert_allclose(np.nan_to_num(v_p), np.nan_to_num(v_own), rtol=0, atol=parity_tol("state"),
                        err_msg=f"grid {p}")
