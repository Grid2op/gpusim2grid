"""Multi-grid rows taking out more than whole branches (docs/dev_notes/multi_network_plan.md,
remedial actions step 1): a branch opened at one end only, shunts, loads, generators, and Ybus
value changes of the row's own. Each row must come out as its own grid's ContingencyAnalysisGPU
row with the same elements out: status, Newton iterations, voltages up to rounding, masked buses.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from gpusim2grid import _gpusim2grid
from gpusim2grid._typing import LSGrid
from gpusim2grid.contingency_analysis._strategies import CtgElements
from gpusim2grid.multi_grid import GridUnion
from gpusim2grid.multi_grid._rows import element_rows
from tests.python.helpers.common import parity_tol, requires_gpu
from tests.python.helpers.outer_device import MAX_IT, TOL_MVA, needs_fp64, needs_outer_loops

pytestmark = [
    requires_gpu,
    needs_fp64,
    pytest.mark.skipif(not hasattr(_gpusim2grid, "_multi_grid_session"),
                       reason="built without the lightsim2grid bridge"),
]

#: Newton budget of a row and its convergence (pu) without outer loops: inputs, not bounds
NB_ITER = 20
TOL = 1e-8
#: a small batch: the rows of several grids share every slot, the tail runs
BATCH = 16


def _row(branches: list[int] | None = None, shunts: list[int] | None = None, loads: list[int] | None = None,
         gens: list[int] | None = None, side1: list[int] | None = None,
         side2: list[int] | None = None) -> CtgElements:
    out: CtgElements = tuple([] for _ in range(10))
    for k, ids in enumerate((branches, shunts, loads, gens, side1, side2)):
        out[k].extend(ids or [])
    return out


def _rows(grid: LSGrid, with_gens: bool) -> list[CtgElements]:
    """Every connected load alone, every connected line opened at either end alone, every shunt,
    a load with a line's end, a whole line with a load; every generator alone (``with_gens``)."""
    loads = [i for i, el in enumerate(grid.get_loads()) if el.connected]
    lines = [i for i, el in enumerate(grid.get_lines()) if el.connected_global]
    shunts = [i for i, el in enumerate(grid.get_shunts()) if el.connected]
    rows: list[CtgElements] = [_row(loads=[i]) for i in loads]
    rows += [_row(side1=[b]) for b in lines] + [_row(side2=[b]) for b in lines]
    rows += [_row(shunts=[s]) for s in shunts]
    rows += [_row(loads=[loads[0]], side1=[lines[2]]), _row(branches=[lines[4]], loads=[loads[-1]])]
    if with_gens:
        rows += [_row(gens=[g]) for g, el in enumerate(grid.get_generators()) if el.connected]
    return rows


def _own(grid: LSGrid, rows: list[CtgElements], outer: bool) -> Any:
    from gpusim2grid import ContingencyAnalysisGPU
    if outer:
        ca = ContingencyAnalysisGPU(grid, outer_loops=True, outer_loops_backend="device", nb_iter=MAX_IT,
                                    tol=TOL_MVA / grid.get_sn_mva(), init_from_n_powerflow=True,
                                    handle_disconnected_grid=True, reference_slack="grid")
    else:
        ca = ContingencyAnalysisGPU(grid, nb_iter=NB_ITER, tol=TOL, scheduling="continuous",
                                    handle_disconnected_grid=True, reference_slack="grid")
    ca.add_contingencies(rows)
    ca.batch_size = BATCH
    ca.compute()
    return ca


def _multi(grids: list[LSGrid], rows: list[list[CtgElements]], outer: bool) -> tuple[GridUnion, Any]:
    union = GridUnion.build(grids)
    args: dict[str, Any] = (
        {"nb_iter": MAX_IT, "tol": TOL_MVA / grids[0].get_sn_mva(), "max_iter_base": MAX_IT,
         "tol_base": max(TOL_MVA / grids[0].get_sn_mva(), 1e-8), "outer_loops": True}
        if outer else {"nb_iter": NB_ITER, "tol": TOL})
    session = _gpusim2grid._multi_grid_session(  # pyright: ignore[reportPrivateUsage]
        grids, [m.tolist() for m in union.solver_to_union], [m.tolist() for m in union.branch_to_union],
        union.n_bus, batch_size=BATCH, **args)
    session.set_rows([element_rows(r) for r in rows])
    session.run()
    return union, session


def _same_rows(union: GridUnion, session: Any, grids: list[LSGrid], rows: list[list[CtgElements]],
               outer: bool) -> None:
    n_rows = sum(len(r) for r in rows)
    status = np.asarray(session.get_row_status())
    iters = np.asarray(session.get_row_iterations())
    v = np.asarray(session.get_V_results()).reshape(n_rows, union.n_bus)
    snap = np.asarray(session.row_snapshot())
    for p, (grid, r) in enumerate(zip(grids, rows, strict=True)):
        mine = np.flatnonzero(snap == p)
        own = _own(grid, r, outer)
        assert_array_equal(status[mine], np.asarray(own.get_row_status()), err_msg=f"grid {p}")
        assert_array_equal(iters[mine], np.asarray(own.get_row_iterations()), err_msg=f"grid {p}")
        conv = np.asarray(own.get_row_status()) == 0
        v_own = own.V_results.to_numpy().reshape(len(r), -1)[conv]
        v_p = v[mine][:, union.solver_to_union[p]][conv]
        assert_array_equal(np.isnan(v_p), np.isnan(v_own), err_msg=f"grid {p}: masked buses")
        assert_allclose(np.nan_to_num(v_p), np.nan_to_num(v_own), rtol=0, atol=parity_tol("state"),
                        err_msg=f"grid {p}")


def test_element_rows_are_their_own_grids(ieee14_day):
    grids = [s.grid for s in ieee14_day]
    rows = [_rows(g, with_gens=False) for g in grids]
    union, session = _multi(grids, rows, outer=False)
    assert not any(session.row_reasons)
    _same_rows(union, session, grids, rows, outer=False)


def test_generator_rows_need_the_outer_loops(ieee14_day):
    """Without the outer loops a generator trip is not simulated yet (no reserved pair per row on
    the union ledger), with its reason; the other rows run."""
    grids = [s.grid for s in ieee14_day]
    rows = [[_row(gens=[1]), _row(loads=[0])] for _ in grids]
    _, session = _multi(grids, rows, outer=False)
    reasons = list(session.row_reasons)
    assert all("outer loops" in reasons[2 * p] for p in range(len(grids)))
    assert not any(reasons[2 * p + 1] for p in range(len(grids)))
    status = np.asarray(session.get_row_status())
    assert_array_equal(status[0::2], 3)   # NotSimulated
    assert_array_equal(status[1::2], 0)


@needs_outer_loops
def test_element_rows_with_outer_loops(ieee14_outer_day):
    """Outer-loop grids (reactive limits the loops hit): generator trips too, the buses they leave
    without a regulator PQ on that row, each grid's loops told what its rows take out."""
    grids = [s.grid for s in ieee14_outer_day]
    rows = [_rows(g, with_gens=True) for g in grids]
    union, session = _multi(grids, rows, outer=True)
    assert not any(session.row_reasons), [r for r in session.row_reasons if r]
    _same_rows(union, session, grids, rows, outer=True)
