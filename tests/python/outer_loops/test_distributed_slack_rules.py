# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""DistributedSlack's rules at the edge of what the units can take (lightsim2grid 1.4.0), against
lightsim2grid's own ScenarioSweep, on both backends of the outer loops:

- what the units cannot take fails a row only above ``slack_bus_p_max_mismatch_mw``;
- with ``run_without_participant`` the loop shares on the units of the slack bus (#336);
- a unit parked at a bound stays parked there when nothing is left to share.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from gpusim2grid._typing import FloatArray, LSGrid
from tests.python.helpers.common import requires_gpu
from tests.python.helpers.outer_device import MAX_IT, TOL_MVA, needs_fp64, needs_outer_loops
from tests.python.helpers.outer_model_cpu import _case14
from tests.python.helpers.slack import set_gens_can_join_slack

pytestmark = [requires_gpu, needs_outer_loops]

OUTER, DIST = "NROuter_KLU", "NROuterDist_KLU"
CONVERGED, OUTER_FAILED = 0, 4
THRESHOLD_MW = 1.
BACKENDS = ["host", pytest.param("device", marks=needs_fp64)]


def _grid(algo: str, room_mw: float, only_slack_bus: bool = False) -> LSGrid:
    """case14 with DistributedSlack its only loop, the targets the base case balances at and
    each unit left `room_mw` above its own; `only_slack_bus`: none but the slack bus' can"""
    from lightsim2grid.algorithm import DistributedSlack
    grid = _case14(algo=algo)
    gens = grid.get_generators()
    join = [not only_slack_bus or g.bus_id == 0 for g in gens]
    set_gens_can_join_slack(grid, join, np.full(len(gens), 300.))
    grid.clear_outer_loops()
    grid.add_outer_loop(DistributedSlack(slack_bus_p_max_mismatch_mw=THRESHOLD_MW,
                                         run_without_participant=only_slack_bus))
    v0 = np.full(grid.total_bus(), 1.04 + 0j)
    assert grid.ac_pf(v0, MAX_IT, TOL_MVA).size > 0
    produced = np.array(grid.get_gen_res()[0], dtype=float)
    for g, p in enumerate(produced):   # targets that balance the base case, losses included
        grid.change_p_gen(g, p)
    grid.set_gen_p_limits(np.zeros(len(gens)), produced + room_mw)
    assert grid.ac_pf(v0, MAX_IT, TOL_MVA).size > 0
    return grid


def _compare(grid: LSGrid, algo: str, extra_mw: FloatArray, backend: Any, init_from_n: bool,
             lost_first: bool, atol: float) -> tuple[np.ndarray, list[Any], Any]:
    """row i asks for `extra_mw[i]` more load: the same outcome as lightsim2grid's batch.
    Returns our statuses and results, and lightsim2grid's results"""
    from lightsim2grid.lightsim2grid_cpp import ScenarioSweepCPP

    from gpusim2grid import ScenarioSweepGPU
    n = len(extra_mw)
    load_p = np.repeat(np.asarray(grid.get_load_target_p(), dtype=float)[None, :], n, axis=0)
    load_p[:, 0] += extra_mw
    load_q = np.repeat(np.array([[ld.target_q_mvar for ld in grid.get_loads()]], dtype=float), n, axis=0)
    gen_p = np.repeat(np.array([[g.target_p_mw for g in grid.get_generators()]], dtype=float), n, axis=0)

    ls = ScenarioSweepCPP(grid)
    ls.change_algorithm(algo)
    ls.init_from_n_powerflow = init_from_n
    ls.prebalance_active_power = lost_first
    ls.modify_load_p(load_p)
    ls.modify_load_q(load_q)
    ls.modify_gen_p(gen_p)
    v0 = np.full(grid.total_bus(), 1.04 + 0j) if init_from_n else np.asarray(grid.get_V(), dtype=complex)
    ls.compute(v0, MAX_IT, TOL_MVA)
    res_ls = ls.get_outer_results()
    V_ls = np.asarray(ls.get_voltages())[:, np.asarray(grid.id_ac_solver_to_me(), dtype=int)]

    sw = ScenarioSweepGPU(grid, outer_loops=True, outer_loops_backend=backend, nb_iter=MAX_IT,
                          init_from_n_powerflow=init_from_n, redistribute_slack=lost_first,
                          keep_outer_trace=True, ir_n_steps=1, tol=TOL_MVA / grid.get_sn_mva(), batch_size=3)
    sw.set_injections_from_elements(load_p, load_q, gen_p)
    sw.compute()
    status, res = np.asarray(sw.get_row_status()), sw.get_outer_results()
    V = sw.V_results.to_numpy().reshape(n, -1)
    for i in range(n):
        ours = res[i]
        assert ours is not None
        msg = f"row {i} (+{extra_mw[i]} MW):\n" + "\n".join(ours.decisions)
        assert int(ours.status) == int(res_ls[i].status), msg
        assert ours.nb_outer_iterations == res_ls[i].nb_outer_iterations, msg
        if not res_ls[i].converged:
            continue
        np.testing.assert_allclose(V[i], V_ls[i], rtol=0., atol=atol, err_msg=msg)
        moved, moved_ls = dict(ours.gen_target_p), dict(res_ls[i].gen_target_p)
        assert moved.keys() == moved_ls.keys(), msg
        for g, p in moved.items():
            assert p == pytest.approx(moved_ls[g], abs=atol * grid.get_sn_mva()), msg
    return status, res, res_ls


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("algo", [OUTER, DIST])
@pytest.mark.parametrize("init_from_n", [False, True])
@pytest.mark.parametrize("lost_first", [False, True])
@pytest.mark.parametrize("room_mw, step_mw", [(1., 0.5), (0.05, 0.1)], ids=["wide", "narrow"])
def test_residue_fails_only_above_the_threshold(backend, algo, init_from_n, lost_first, room_mw, step_mw,
                                                solver_atol):
    """five units with `room_mw` each, rows asking for more and more: they fit, then the units are
    all at their limit. "narrow": 0.25 MW of room in all, so that rows run out of it while their
    mismatch is still below the threshold -- those converge, the reference bus keeping the rest"""
    grid = _grid(algo, room_mw=room_mw)
    extra_mw = step_mw * np.arange(19)
    status, _, _ = _compare(grid, algo, extra_mw, backend, init_from_n, lost_first, solver_atol)
    assert set(status.tolist()) == {CONVERGED, OUTER_FAILED}
    if room_mw < 0.1:
        assert np.any((status == CONVERGED) & (extra_mw > 5 * room_mw + 0.1))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("algo", [OUTER, DIST])
@pytest.mark.parametrize("init_from_n", [False, True])
def test_shares_on_the_slack_bus_alone(backend, algo, init_from_n, solver_atol):
    """no unit able to join off the slack bus, the loop running without a participant there: the
    slack bus' own unit takes the mismatch within its limit, instead of failing (#336)"""
    grid = _grid(algo, room_mw=5., only_slack_bus=True)
    extra_mw = np.array([0., 2., 4., 8., 20.])
    status, res, _ = _compare(grid, algo, extra_mw, backend, init_from_n, False, solver_atol)
    assert status[1] == CONVERGED and status[-1] == OUTER_FAILED, res[1].decisions


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_parked_unit_stays_parked(backend, solver_atol):
    """rows resuming a solve that parked four units at a limit equal to their target: with the
    load back where the targets balance it there is nothing left to share, and the units stay at
    their bound (lightsim2grid's slack statuses) instead of rejoining the Newton's share; with
    less load they come back"""
    HELD = (2, 3)   # SlackStatus.AT_LOWER_BOUND, AT_UPPER_BOUND
    MORE_MW = 5.
    grid = _grid(DIST, room_mw=50.)
    v0 = np.full(grid.total_bus(), 1.04 + 0j)
    target = np.array([g.target_p_mw for g in grid.get_generators()], dtype=float)
    grid.set_gen_p_limits(np.zeros(len(target)), target + 50. * (np.arange(len(target)) == 0))
    grid.change_p_load(0, float(grid.get_load_target_p()[0]) + MORE_MW)
    assert grid.ac_pf(v0, MAX_IT, TOL_MVA).size > 0
    at_start = {g.id for g in grid.get_generators() if int(g.res_slack_status) in HELD}
    assert at_start == {1, 2, 3, 4}

    extra_mw = np.array([0., -MORE_MW, -2. * MORE_MW])
    _, res, res_ls = _compare(grid, DIST, extra_mw, backend, True, False, solver_atol)
    for i, r in enumerate(res):
        parked = set(at_start)
        for d in r.decisions:
            for action, change in ((" UNPARK, element ", parked.discard), (" PARK, element ", parked.add)):
                if action in d:
                    change(int(d.split(action)[1].split(",")[0]))
        status_ls = dict(res_ls[i].gen_slack_status)
        held_ls = {g for g in range(len(target)) if int(status_ls.get(g, 0)) in HELD}
        assert parked == held_ls, f"row {i}: {status_ls}\n" + "\n".join(r.decisions)
        assert held_ls == (at_start if i < 2 else set()), i
