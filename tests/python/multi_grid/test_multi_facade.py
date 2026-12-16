# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""``MultiGridContingencyAnalysisGPU``, the multi-grid batch's facade
(docs/dev_notes/multi_network_plan.md): one contingency list per grid in, each grid's results in its
own numbering out -- every row its own grid's ``ContingencyAnalysisGPU`` row (status, iterations,
V to ``parity_tol("state")``, the loops' results with ``outer_loops=True``)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from gpusim2grid import ContingencyAnalysisGPU, MultiGridContingencyAnalysisGPU, _gpusim2grid
from gpusim2grid._typing import LSGrid
from tests.python.helpers.common import parity_tol, requires_gpu
from tests.python.helpers.multi_grid import n1_contingencies
from tests.python.helpers.outer_device import MAX_IT, TOL_MVA, needs_fp64, needs_outer_loops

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


def _own(grid: LSGrid, ctgs: list[list[int]], **kw: Any) -> ContingencyAnalysisGPU:
    ca = ContingencyAnalysisGPU(grid, scheduling="continuous", handle_disconnected_grid=True,
                                reference_slack="grid", **kw)
    ca.add_contingencies_by_branch_id(ctgs)
    ca.compute(batch_size=BATCH)
    return ca


def _same_as_own(mg: MultiGridContingencyAnalysisGPU, own: ContingencyAnalysisGPU, p: int, n: int) -> None:
    assert_array_equal(mg.get_row_status(p), own.get_row_status(), err_msg=f"grid {p}")
    assert_array_equal(mg.get_row_iterations(p), own.get_row_iterations(), err_msg=f"grid {p}")
    v_own = own.V_results.to_numpy().reshape(n, -1)
    v = mg.get_V(p)
    assert v.shape == v_own.shape
    # V on the converged rows (a diverging Newton amplifies rounding)
    conv = np.asarray(own.get_row_status()) == 0
    assert_array_equal(np.isnan(v[conv]), np.isnan(v_own[conv]), err_msg=f"grid {p}: masked buses")
    assert_allclose(np.nan_to_num(v[conv]), np.nan_to_num(v_own[conv]), rtol=0, atol=parity_tol("state"),
                    err_msg=f"grid {p}")


def test_every_row_is_its_own_grids_row(ieee14_day):
    grids = [s.grid for s in ieee14_day]
    ctgs = [n1_contingencies(g) for g in grids]
    mg = MultiGridContingencyAnalysisGPU(grids, batch_size=BATCH, nb_iter=NB_ITER, tol=TOL)
    assert mg.n_grids == len(grids)
    mg.add_contingencies_by_branch_id(ctgs)
    timings = mg.compute()
    assert timings is mg.timings
    assert mg.n_rows == sum(len(c) for c in ctgs)
    snap = mg.row_snapshot
    for p, (grid, c) in enumerate(zip(grids, ctgs, strict=True)):
        assert_array_equal(mg.rows_of(p), np.flatnonzero(snap == p))
        _same_as_own(mg, _own(grid, c, nb_iter=NB_ITER, tol=TOL), p, len(c))


def test_some_rows_and_the_union_numbering(ieee14_day):
    grids = [s.grid for s in ieee14_day]
    ctgs = [n1_contingencies(g) for g in grids]
    mg = MultiGridContingencyAnalysisGPU(grids, batch_size=BATCH, nb_iter=NB_ITER, tol=TOL)
    mg.add_contingencies_by_branch_id(ctgs)
    mg.compute()
    p = 1
    assert_array_equal(mg.get_V(p, rows=[3, 0]), mg.get_V(p)[[3, 0]])
    union_rows = mg.rows_of(p)[[3, 0]]
    v_union = mg.get_V_union(union_rows)
    assert v_union.shape == (2, mg.union.n_bus)
    assert_array_equal(v_union[:, mg.union.solver_to_union[p]], mg.get_V(p, rows=[3, 0]))
    # the whole batch's arrays are the grids' end to end
    assert_array_equal(mg.get_row_status(), np.concatenate([mg.get_row_status(q) for q in range(mg.n_grids)]))


def test_a_grid_with_no_contingency(ieee14_day):
    grids = [s.grid for s in ieee14_day[:3]]
    ctgs = [n1_contingencies(g) for g in grids]
    ctgs[1] = []
    mg = MultiGridContingencyAnalysisGPU(grids, batch_size=BATCH, nb_iter=NB_ITER, tol=TOL)
    mg.add_contingencies_by_branch_id(ctgs)
    mg.compute()
    assert mg.rows_of(1).size == 0
    assert mg.get_V(1).shape == (0, grids[1].get_V().shape[0])
    _same_as_own(mg, _own(grids[2], ctgs[2], nb_iter=NB_ITER, tol=TOL), 2, len(ctgs[2]))


def test_misuse_is_refused(ieee14_day):
    grids = [s.grid for s in ieee14_day[:2]]
    mg = MultiGridContingencyAnalysisGPU(grids, batch_size=BATCH, nb_iter=NB_ITER, tol=TOL)
    with pytest.raises(RuntimeError, match="compute"):
        mg.get_row_status()
    with pytest.raises(ValueError, match="one contingency list per grid"):
        mg.add_contingencies_by_branch_id([n1_contingencies(grids[0])])
    with pytest.raises(RuntimeError, match="add_contingencies_by_branch_id"):
        mg.compute()
    mg.add_contingencies_by_branch_id([n1_contingencies(g) for g in grids])
    mg.compute()
    with pytest.raises(IndexError):
        mg.get_V(2)
    with pytest.raises(ValueError, match="outer_loops"):
        mg.get_outer_results()


@needs_outer_loops
def test_outer_loops(ieee14_outer_day):
    grids = [s.grid for s in ieee14_outer_day]
    ctgs = [n1_contingencies(g) for g in grids]
    tol = TOL_MVA / grids[0].get_sn_mva()
    mg = MultiGridContingencyAnalysisGPU(grids, batch_size=BATCH, nb_iter=MAX_IT, tol=tol,
                                         outer_loops=True, max_iter_base=MAX_IT)
    mg.add_contingencies_by_branch_id(ctgs)
    mg.compute()
    acted = 0
    for p, (grid, c) in enumerate(zip(grids, ctgs, strict=True)):
        own = _own(grid, c, nb_iter=MAX_IT, tol=tol, outer_loops=True, outer_loops_backend="device",
                   init_from_n_powerflow=True)
        _same_as_own(mg, own, p, len(c))
        mine = [(r.status, r.nb_outer_iterations, r.nb_nr_iterations) for r in mg.get_outer_results(p)]
        own_res = [r for r in own.get_outer_results() if r is not None]   # every row has one here
        assert mine == [(r.status, r.nb_outer_iterations, r.nb_nr_iterations) for r in own_res]
        acted += sum(r[1] > 0 for r in mine)
    assert acted > 0, "the loops never acted: nothing compared"
    assert len(mg.get_outer_results()) == mg.n_rows


def test_host_backend_is_refused(ieee14_outer_day):
    grids = [s.grid for s in ieee14_outer_day[:2]]
    with pytest.raises(ValueError, match="device"):
        MultiGridContingencyAnalysisGPU(grids, outer_loops=True, outer_loops_backend="host")
