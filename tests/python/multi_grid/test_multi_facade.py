# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""``MultiGridContingencyAnalysisGPU``, the multi-grid batch's facade
(docs/dev_notes/multi_network_plan.md): one contingency list per grid in, each grid's results in its
own numbering out -- every row its own grid's ``ContingencyAnalysisGPU`` row (status, iterations,
V to ``parity_tol("state")``, the loops' results with ``outer_loops=True``)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from gpusim2grid import ContingencyAnalysisGPU, MultiGridContingencyAnalysisGPU, _gpusim2grid
from gpusim2grid._typing import LSGrid
from gpusim2grid.contingency_analysis._limit_violations import LimitViolation, ViolationElementType
from gpusim2grid.multi_grid import GridKeys, grid_keys
from tests.python.helpers.common import parity_tol, requires_gpu
from tests.python.helpers.multi_grid import ieee14_series, n1_contingencies
from tests.python.helpers.outer_device import MAX_IT, TOL_MVA, needs_fp64, needs_outer_loops
from tests.python.helpers.topo import with_current_limits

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
                                reference_slack="grid", **kw, batch_size=BATCH)
    ca.add_contingencies_by_branch_id(ctgs)
    ca.compute()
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
    with pytest.raises(RuntimeError, match="no contingency"):
        mg.compute()
    mg.add_contingencies_by_branch_id([n1_contingencies(g) for g in grids])
    mg.compute()
    with pytest.raises(IndexError):
        mg.get_V(2)
    with pytest.raises(ValueError, match="outer_loops"):
        mg.get_outer_results()
    with pytest.raises(ValueError, match="add_contingencies_by_name"):
        mg.get_row_status(across=True)
    with pytest.raises(ValueError, match="continuous"):
        mg.scheduling = "chunked"
    with pytest.raises(ValueError, match="batch_size"):
        mg.batch_size = 0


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


def test_init_from_n_powerflow_false(ieee14_day, solver_atol):
    """The grids' N states solved on the GPU: each grid's rows are still its own analysis' rows,
    built with the same flag."""
    grids = [s.grid for s in ieee14_day[:3]]
    ctgs = [n1_contingencies(g) for g in grids]
    mg = MultiGridContingencyAnalysisGPU(grids, init_from_n_powerflow=False, batch_size=BATCH,
                                         nb_iter=NB_ITER, tol=TOL)
    assert not mg.init_from_n_powerflow
    mg.add_contingencies_by_branch_id(ctgs)
    mg.compute()
    for p, (grid, c) in enumerate(zip(grids, ctgs, strict=True)):
        own = _own(grid, c, nb_iter=NB_ITER, tol=TOL, init_from_n_powerflow=False)
        _same_as_own(mg, own, p, len(c))
        # the N state solved from the grid's own (KLU) one stays there
        v_grid = np.asarray(grid.get_V())[np.asarray(grid.id_ac_solver_to_me())]
        assert_allclose(mg.get_V_n(p), v_grid, rtol=0, atol=solver_atol)


@needs_outer_loops
def test_outer_loops_from_default_controls(ieee14_outer_day):
    """init_from_n_powerflow=False with the outer loops: every row starts from its grid's default
    controls, as its own analysis built with that flag."""
    grids = [s.grid for s in ieee14_outer_day]
    ctgs = [n1_contingencies(g) for g in grids]
    tol = TOL_MVA / grids[0].get_sn_mva()
    mg = MultiGridContingencyAnalysisGPU(grids, batch_size=BATCH, nb_iter=MAX_IT, tol=tol,
                                         outer_loops=True, init_from_n_powerflow=False)
    mg.add_contingencies_by_branch_id(ctgs)
    mg.compute()
    differs = 0
    for p, (grid, c) in enumerate(zip(grids, ctgs, strict=True)):
        own = _own(grid, c, nb_iter=MAX_IT, tol=tol, outer_loops=True, outer_loops_backend="device",
                   init_from_n_powerflow=False)
        _same_as_own(mg, own, p, len(c))
        mine = [(r.status, r.nb_outer_iterations, r.nb_nr_iterations) for r in mg.get_outer_results(p)]
        own_res = [r for r in own.get_outer_results() if r is not None]
        assert mine == [(r.status, r.nb_outer_iterations, r.nb_nr_iterations) for r in own_res]
        resumed = _own(grid, c, nb_iter=MAX_IT, tol=tol, outer_loops=True, outer_loops_backend="device",
                       init_from_n_powerflow=True)
        resumed_res = [r for r in resumed.get_outer_results() if r is not None]
        differs += int(any(a.nb_outer_iterations != b.nb_outer_iterations
                           for a, b in zip(own_res, resumed_res, strict=True)))
    assert differs > 0, "the flag changed nothing on these grids: nothing compared"


def _rename_line(grid_to_rename: int, line: int, name: str) -> Callable[[LSGrid], GridKeys]:
    """Keys of the default kind, grid ``grid_to_rename``'s line ``line`` named ``name``: as if that
    grid had another branch there (and lacked the original one)."""
    calls = {"n": 0}

    def keys(grid: LSGrid) -> GridKeys:
        k = grid_keys(grid)
        p = calls["n"]
        calls["n"] += 1
        if p != grid_to_rename:
            return k
        lines = list(k.lines)
        lines[line] = name
        return GridKeys(buses=k.buses, lines=tuple(lines), trafos=k.trafos)
    return keys


def test_contingencies_by_name(ieee14_day):
    """The same contingencies for every grid by branch name: rows line up across the grids, each
    the grid's own row of that branch; a branch a grid lacks is not tripped there."""
    grids = [s.grid for s in ieee14_day[:3]]
    lines = list(grids[0].get_line_names())
    trafos = list(grids[0].get_trafo_names())
    mg = MultiGridContingencyAnalysisGPU(grids, keys=_rename_line(1, 0, "ONLY_IN_GRID_1"),
                                         batch_size=BATCH, nb_iter=NB_ITER, tol=TOL)
    names: list[list[Any]] = [[lines[0]], [lines[2], trafos[0]], [("trafo", trafos[1])], ["ONLY_IN_GRID_1"]]
    mg.add_contingencies_by_name(names)
    assert mg.n_contingencies == 4
    n_lines = len(lines)
    # grid 1 lacks lines[0] (renamed) and only it has ONLY_IN_GRID_1 (its line 0)
    assert [c[0] for c in mg.get_contingencies(0)] == [[0], [2, n_lines], [n_lines + 1], []]
    assert [c[0] for c in mg.get_contingencies(1)] == [[], [2, n_lines], [n_lines + 1], [0]]
    mg.compute()
    by_id = MultiGridContingencyAnalysisGPU(grids, keys=_rename_line(1, 0, "ONLY_IN_GRID_1"),
                                            batch_size=BATCH, nb_iter=NB_ITER, tol=TOL)
    by_id.add_contingencies_by_branch_id([[c[0] for c in mg.get_contingencies(p)] for p in range(3)])
    by_id.compute()
    assert_array_equal(mg.get_row_status(), by_id.get_row_status())
    assert_array_equal(mg.get_row_iterations(across=True), by_id.get_row_iterations().reshape(3, 4))
    assert mg.get_residuals(across=True).shape == (3, 4)
    for p in range(3):
        assert_allclose(np.nan_to_num(mg.get_V(p)), np.nan_to_num(by_id.get_V(p)), rtol=0,
                        atol=parity_tol("state"))
    v = mg.get_V_across(1)
    assert v.shape == (3, mg.union.n_bus)
    for p in range(3):
        assert_array_equal(v[p, mg.union.solver_to_union[p]], mg.get_V(p, rows=[1])[0])
        assert np.isnan(v[p, ~mg.union.present(p)]).all()
    with pytest.raises(KeyError, match="no grid"):
        mg.add_contingencies_by_name([["NOT_A_BRANCH"]])
    with pytest.raises(IndexError):
        mg.get_V_across(4)


def test_add_all_n1_contingencies(ieee14_day):
    grids = [s.grid for s in ieee14_day[:3]]
    mg = MultiGridContingencyAnalysisGPU(grids, batch_size=BATCH, nb_iter=NB_ITER, tol=TOL)
    mg.add_all_n1_contingencies()
    for p, g in enumerate(grids):
        assert [c[0] for c in mg.get_contingencies(p)] == n1_contingencies(g)
    with pytest.raises(ValueError, match="add_contingencies_by_name"):
        _ = mg.n_contingencies


def test_settings_are_mutable(ieee14_day):
    """The run settings take effect on the next compute(), as a facade built with them."""
    grids = [s.grid for s in ieee14_day[:3]]
    ctgs = [n1_contingencies(g) for g in grids]
    mg = MultiGridContingencyAnalysisGPU(grids, batch_size=BATCH, nb_iter=NB_ITER, tol=TOL)
    mg.add_contingencies_by_branch_id(ctgs)
    mg.compute()
    mg.nb_iter = 3
    mg.tol = 1e-10
    mg.batch_size = 7
    mg.linear_solver = "own_lu"
    mg.own_lu_tail = {"decrease_step_size": 2}
    mg.compute()
    fresh = MultiGridContingencyAnalysisGPU(grids, batch_size=7, nb_iter=3, tol=1e-10, linear_solver="own_lu",
                                            own_lu_tail={"decrease_step_size": 2})
    fresh.add_contingencies_by_branch_id(ctgs)
    fresh.compute()
    assert_array_equal(mg.get_row_status(), fresh.get_row_status())
    assert_array_equal(mg.get_row_iterations(), fresh.get_row_iterations())
    assert (mg.get_row_iterations() <= 3).all()
    report = mg.effective_options()
    assert report["linear_solver"].value == "own_lu"
    assert report["own_lu_tail.decrease_step_size"].origin == "argument"
    assert mg.timings.to_dict()["options"]


def _with_limits(grid: LSGrid) -> LSGrid:
    """``grid`` with tight limits: currents at 1.05x the N state's, voltages in [0.98, 1.04] x vn."""
    with_current_limits(grid, 1.05)
    vn = np.asarray(grid.get_bus_vn_kv(), dtype=float)
    grid.set_bus_voltage_limits(0.98 * vn, 1.04 * vn)
    return grid


def _key(v: LimitViolation) -> tuple[int, int, int, int]:
    return (int(v.element_type), v.element_id, v.side, int(v.violation_type))


def test_limit_violations(solver_atol):
    """Every grid's violations are its own analysis' (as sets: per type the same records, values
    to the solver tolerance), on grids whose limits differ (each its own N state's currents);
    grid 1's line 0 renamed, so its union id comes after every trafo and must be mapped back."""
    grids = [_with_limits(s.grid) for s in ieee14_series()[:4]]
    ctgs = [n1_contingencies(g) for g in grids]
    mg = MultiGridContingencyAnalysisGPU(grids, keys=_rename_line(1, 0, "ONLY_IN_GRID_1"),
                                         batch_size=BATCH, nb_iter=NB_ITER, tol=TOL,
                                         compute_limit_violations=True)
    mg.add_contingencies_by_branch_id(ctgs)
    mg.compute()
    n_recs = 0
    for p, (grid, c) in enumerate(zip(grids, ctgs, strict=True)):
        own = _own(grid, c, nb_iter=NB_ITER, tol=TOL, compute_limit_violations=True)
        mine, theirs = mg.get_violations(p), own.get_violations()
        assert len(mine) == len(theirs) == len(c)
        for r, (a, b) in enumerate(zip(mine, theirs, strict=True)):
            ka = {_key(v): v for v in a}
            kb = {_key(v): v for v in b}
            assert ka.keys() == kb.keys(), f"grid {p} row {r}"
            for k, v in ka.items():
                if np.isfinite(v.value):
                    assert_allclose(v.value, kb[k].value, rtol=0, atol=solver_atol * 1e3)
                    assert v.limit == pytest.approx(kb[k].limit)
            n_recs += len(a)
        counts = mg.get_violation_counts(p)
        own_counts = own.get_violation_counts()
        for k in ("low_voltage", "high_voltage", "current"):
            assert_array_equal(counts[k], own_counts[k], err_msg=f"grid {p} {k}")
        assert_array_equal(mg.get_violations_truncated(p), own.get_violations_truncated())
    assert n_recs > 0, "no violation on these grids: nothing compared"
    renamed = [v for row in mg.get_violations(1) for v in row
               if v.element_type == ViolationElementType.LINE and v.element_id == 0]
    assert renamed, "no record on grid 1's renamed line: its mapping is not exercised"
    assert mg.get_violations(1, rows=[2]) == [mg.get_violations(1)[2]]
    mg.compute_limit_violations = False
    mg.compute()
    with pytest.raises(RuntimeError, match="compute_limit_violations"):
        mg.get_violations(0)


def test_rerun_reuses_the_driver():
    """A second compute() with the same settings and rows reuses the driver (no new analysis) and
    gives the same rows; the limit check turned on is no rebuild either; a setting the driver was
    built with, or new rows, is."""
    grids = [_with_limits(s.grid) for s in ieee14_series()[:3]]
    ctgs = [n1_contingencies(g) for g in grids]
    mg = MultiGridContingencyAnalysisGPU(grids, batch_size=BATCH, nb_iter=NB_ITER, tol=TOL)
    mg.add_contingencies_by_branch_id(ctgs)
    t1 = mg.compute()
    st1, it1, v1 = mg.get_row_status(), mg.get_row_iterations(), mg.get_V_union(np.arange(mg.n_rows))
    assert t1.t_analysis_ms > 0
    assert mg._s.driver_build_counter == 1
    mg.compute_limit_violations = True
    t2 = mg.compute()
    assert mg._s.driver_build_counter == 1
    assert t2.t_analysis_ms == 0
    assert_array_equal(mg.get_row_status(), st1)
    assert_array_equal(mg.get_row_iterations(), it1)
    ok = np.isfinite(v1)
    assert_array_equal(np.isfinite(mg.get_V_union(np.arange(mg.n_rows))), ok)
    assert_allclose(mg.get_V_union(np.arange(mg.n_rows))[ok], v1[ok], rtol=0, atol=parity_tol("state"))
    assert any(len(r) for p in range(len(grids)) for r in mg.get_violations(p))
    mg.compute_limit_violations = False
    mg.compute()
    assert mg._s.driver_build_counter == 1
    mg.batch_size = BATCH // 2
    mg.compute()
    assert mg._s.driver_build_counter == 2
    assert_array_equal(mg.get_row_status(), st1)
    mg.add_contingencies_by_branch_id([c[:5] for c in ctgs])
    mg.compute()
    assert mg._s.driver_build_counter == 3


def test_build_timings(ieee14_day):
    """The construction's phases, in order, each a wall time."""
    mg = MultiGridContingencyAnalysisGPU([s.grid for s in ieee14_day[:2]], batch_size=BATCH)
    t = mg.build_timings
    assert list(t)[:2] == ["keys and union numbering", "grid inputs and ledger merge"]
    assert {"base states", "union Ybus", "N states and masks"} <= set(t)
    assert all(v >= 0 for v in t.values())


def test_nb_iter_per_round(ieee14_day):
    """Rounds of several Newton iterations: every grid's rows are its own analysis' with the same
    nb_iter_per_round (statuses, iterations, V)."""
    grids = [s.grid for s in ieee14_day[:3]]
    ctgs = [n1_contingencies(g) for g in grids]
    mg = MultiGridContingencyAnalysisGPU(grids, batch_size=BATCH, nb_iter=NB_ITER, tol=TOL)
    mg.nb_iter_per_round = 3
    mg.add_contingencies_by_branch_id(ctgs)
    mg.compute()
    for p, (grid, c) in enumerate(zip(grids, ctgs, strict=True)):
        own = _own(grid, c, nb_iter=NB_ITER, tol=TOL, nb_iter_per_round=3)
        _same_as_own(mg, own, p, len(c))
    one = _own(grids[0], ctgs[0], nb_iter=NB_ITER, tol=TOL)
    assert (np.asarray(one.get_row_iterations()) != mg.get_row_iterations(0)).any(), "no effect"


def test_flows(ieee14_day):
    """Every grid's branch currents on the rows asked are its own analysis' compute_flows (to
    rounding), over its own branches; a renamed line keeps its own column."""
    grids = [s.grid for s in ieee14_day[:3]]
    ctgs = [n1_contingencies(g) for g in grids]
    mg = MultiGridContingencyAnalysisGPU(grids, keys=_rename_line(1, 0, "ONLY_IN_GRID_1"),
                                         batch_size=BATCH, nb_iter=NB_ITER, tol=TOL)
    mg.add_contingencies_by_branch_id(ctgs)
    mg.compute()
    for p, (grid, c) in enumerate(zip(grids, ctgs, strict=True)):
        own = _own(grid, c, nb_iter=NB_ITER, tol=TOL)
        own.compute_flows()
        n_br = len(grid.get_lines()) + len(grid.get_trafos())
        conv = np.flatnonzero(np.asarray(own.get_row_status()) == 0)
        for side, (mine, theirs) in enumerate(zip(mg.get_flows(p, conv),
                                                  (own.or_amps.to_numpy(), own.ex_amps.to_numpy()),
                                                  strict=True)):
            theirs = theirs.reshape(len(c), n_br)[conv]
            assert mine.shape == theirs.shape
            ok = np.isfinite(mine)
            assert ok.any()
            assert_allclose(mine[ok], theirs[ok], rtol=parity_tol("state"), atol=0,
                            err_msg=f"grid {p} side {side + 1}")
    or1, ex1 = mg.get_flows(1, [2])
    assert or1.shape == ex1.shape == (1, len(grids[1].get_lines()) + len(grids[1].get_trafos()))
