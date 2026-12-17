# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Multi-grid step 4 (docs/dev_notes/multi_network_plan.md): P outer-loop grids' contingencies in one
batch, the loops on the device (one device model per snapshot behind a composite hook). Every row is
its own grid's ``ContingencyAnalysisGPU(outer_loops=True, outer_loops_backend="device")`` row:
status, Newton and outer iteration counts, the loops' status, V to ``parity_tol("state")``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from gpusim2grid import _gpusim2grid
from gpusim2grid._typing import LSGrid
from gpusim2grid.enums import LinearSolverKindName
from gpusim2grid.multi_grid import GridUnion
from gpusim2grid.multi_grid._rows import branch_rows
from tests.python.helpers.common import parity_tol, requires_gpu
from tests.python.helpers.multi_grid import rotated
from tests.python.helpers.outer_device import MAX_IT, TOL_MVA, needs_fp64, needs_outer_loops

pytestmark = [requires_gpu, needs_fp64, needs_outer_loops]

BATCH: int = 16


def _n1(grid: LSGrid) -> list[list[int]]:
    """Every connected branch of the grid alone (lines then trafos)."""
    lines = [i for i, el in enumerate(grid.get_lines()) if el.connected_global]
    n_lines = len(grid.get_lines())
    trafos = [n_lines + i for i, el in enumerate(grid.get_trafos()) if el.connected_global]
    return [[b] for b in lines + trafos]


def _own_analysis(grid: LSGrid, ctgs: list[list[int]], linear_solver: LinearSolverKindName = "cudss") -> Any:
    from gpusim2grid import ContingencyAnalysisGPU
    ca = ContingencyAnalysisGPU(grid, outer_loops=True, outer_loops_backend="device", nb_iter=MAX_IT,
                                tol=TOL_MVA / grid.get_sn_mva(), init_from_n_powerflow=True,
                                handle_disconnected_grid=True, reference_slack="grid",
                                linear_solver=linear_solver, batch_size=BATCH)
    ca.add_contingencies_by_branch_id(ctgs)
    ca.compute()
    return ca


def _multi(grids: list[LSGrid], ctgs: list[list[list[int]]],
           linear_solver: LinearSolverKindName = "cudss") -> tuple[GridUnion, Any, Any]:
    union = GridUnion.build(grids)
    ls = _gpusim2grid.LinearSolver.OwnLu if linear_solver == "own_lu" else _gpusim2grid.LinearSolver.Cudss
    session = _gpusim2grid._multi_grid_session(  # pyright: ignore[reportPrivateUsage]
        grids, [m.tolist() for m in union.solver_to_union], [m.tolist() for m in union.branch_to_union],
        union.n_bus, batch_size=BATCH, nb_iter=MAX_IT, tol=TOL_MVA / grids[0].get_sn_mva(),
        max_iter_base=MAX_IT, tol_base=max(TOL_MVA / grids[0].get_sn_mva(), 1e-8), outer_loops=True,
        linear_solver=ls)
    session.set_rows(branch_rows(ctgs))
    timings = session.run()
    return union, session, timings


def _same_rows(union: GridUnion, session: Any, grids: list[LSGrid], ctgs: list[list[list[int]]],
               linear_solver: LinearSolverKindName = "cudss", up_to_an_angle: bool = False) -> int:
    """Every row against its own grid's analysis; returns how many rows the loops acted on.
    ``up_to_an_angle``: V compared up to a constant angle per row (a grid moved onto the batch's
    angle reference)."""
    n_rows = sum(len(c) for c in ctgs)
    status = np.asarray(session.get_row_status())
    iters = np.asarray(session.get_row_iterations())
    v = np.asarray(session.get_V_results()).reshape(n_rows, union.n_bus)
    snap = np.asarray(session.row_snapshot())
    res = session.get_outer_results()
    acted = 0
    for p, (grid, c) in enumerate(zip(grids, ctgs, strict=True)):
        rows = np.flatnonzero(snap == p)
        own = _own_analysis(grid, c, linear_solver)
        assert_array_equal(status[rows], np.asarray(own.get_row_status()), err_msg=f"grid {p}")
        assert_array_equal(iters[rows], np.asarray(own.get_row_iterations()), err_msg=f"grid {p}")
        for k, (r, ro) in enumerate(zip([res[i] for i in rows], own.get_outer_results(), strict=True)):
            assert (r.status, r.nb_outer_iterations, r.nb_nr_iterations) == \
                (ro.status, ro.nb_outer_iterations, ro.nb_nr_iterations), f"grid {p}, row {k}"
            acted += int(ro.nb_outer_iterations > 0)
        # V on the converged rows (a diverging Newton amplifies rounding, as test_device_facades.py)
        conv = np.asarray(own.get_row_status()) == 0
        v_own = own.V_results.to_numpy().reshape(len(c), -1)[conv]
        v_p = v[rows][:, union.solver_to_union[p]][conv]
        if up_to_an_angle:
            v_p = rotated(v_p, v_own)
        assert_array_equal(np.isnan(v_p), np.isnan(v_own), err_msg=f"grid {p}: masked buses")
        assert_allclose(np.nan_to_num(v_p), np.nan_to_num(v_own), rtol=0, atol=parity_tol("state"),
                        err_msg=f"grid {p}")
    return acted


@pytest.mark.parametrize("linear_solver", ["cudss", "own_lu"])
def test_every_row_is_its_own_grids_outer_row(ieee14_outer_day, linear_solver):
    """Topology variants (a line out, a bus split, a generator off) with reactive limits the loops
    hit: each grid's loops decide on its own rows, in one batch. own_lu: its tail shrinks the batch
    from the first free slot, the live rows moving between slots (move_slots, by snapshot)."""
    grids = [s.grid for s in ieee14_outer_day]
    ctgs = [_n1(g) for g in grids]
    union, session, timings = _multi(grids, ctgs, linear_solver)
    acted = _same_rows(union, session, grids, ctgs, linear_solver)
    assert acted > 0, "the loops never acted: nothing compared"
    if linear_solver == "own_lu":
        assert timings.n_slot_moves > 0, "no row moved: the tail's moves not exercised"


def test_voltage_control_outer_grids(ieee14_vc_outer_day):
    """Remote regulators, a shared group, none: the held controllers and groups per snapshot."""
    grids = [s.grid for s in ieee14_vc_outer_day]
    ctgs = [_n1(g) for g in grids]
    union, session, timings = _multi(grids, ctgs)
    _same_rows(union, session, grids, ctgs)


def test_held_controller_grids(ieee14_standby_day):
    """Grids whose outer loops hold a controller of a group (a standby SVC, at Q = 0): each slot
    starts from its own grid's held outputs, its loops switch it on or not. (Grids loaded with other
    OLF parameters have another unrealistic-voltage band: refused, a day shares one.)"""
    grids = [s.grid for s in ieee14_standby_day]
    ctgs = [_n1(g) for g in grids]
    union, session, _ = _multi(grids, ctgs)
    assert _same_rows(union, session, grids, ctgs) > 0, "the loops never acted: nothing compared"


# own LU only: cuDSS's batched solve is not run-to-run reproducible on this batch (the same batch
# on own LU is, 8 runs identical), and one row sits at the tolerance where "already converged, no
# step" decides -- 3 or 4 Newton iterations from one run to the next (CUDSS_CONFIG_DETERMINISTIC_MODE
# is not set; see the plan's limitations)
@pytest.mark.parametrize("linear_solver", ["own_lu"])
def test_distributed_slack_inner_newton(ieee14_dist_day, linear_solver):
    """NROuterDist_KLU grids: the slack shared inside each inner Newton by per-slot weights, every
    grid's on the union's participants (0 on another grid's); participants differing between grids
    (the reference's too), units DistributedSlack parks in the middle of rows; the last grid's angle
    reference elsewhere, moved onto the others' (its rows up to a constant angle: no N-1 of IEEE 14
    strands either reference, so its rows are its own analysis' otherwise)."""
    grids = [s.grid for s in ieee14_dist_day]
    ctgs = [_n1(g) for g in grids]
    union, session, _ = _multi(grids, ctgs, linear_solver)
    acted = _same_rows(union, session, grids, ctgs, linear_solver, up_to_an_angle=True)
    assert acted > 0, "the loops never acted: nothing compared"


def test_distributed_and_single_slack_grids_are_refused(ieee14_dist_day, ieee14_outer_day):
    grids = [ieee14_dist_day[0].grid, ieee14_outer_day[0].grid]
    union = GridUnion.build(grids)
    with pytest.raises(ValueError):
        _gpusim2grid._multi_grid_session(  # pyright: ignore[reportPrivateUsage]
            grids, [m.tolist() for m in union.solver_to_union], [m.tolist() for m in union.branch_to_union],
            union.n_bus, outer_loops=True)


def test_one_outer_grid_is_its_own_analysis(ieee14_outer_day):
    grids = [ieee14_outer_day[0].grid]
    ctgs = [_n1(grids[0])]
    union, session, timings = _multi(grids, ctgs)
    _same_rows(union, session, grids, ctgs)


@pytest.mark.parametrize("backend", ["host"])
def test_host_backend_is_refused(ieee14_outer_day, backend):
    grids = [s.grid for s in ieee14_outer_day[:2]]
    union = GridUnion.build(grids)
    with pytest.raises(ValueError, match="device"):
        _gpusim2grid._multi_grid_session(  # pyright: ignore[reportPrivateUsage]
            grids, [m.tolist() for m in union.solver_to_union], [m.tolist() for m in union.branch_to_union],
            union.n_bus, outer_loops=True, outer_loops_backend=backend)
