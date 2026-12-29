# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""lightsim2grid 1.4.0's slack model: the angle reference is any bus, apart from the units sharing
the active power balance; loads and static generators may share it too; a row cutting off every
unit that can is still solved. The reference is lightsim2grid."""

from __future__ import annotations

import warnings
from typing import Any, cast

import numpy as np
import pytest

from gpusim2grid._typing import ComplexArray, LSGrid
from tests.python.helpers.common import requires_gpu
from tests.python.helpers.slack import join_slack

pytestmark = requires_gpu

MAX_IT, TOL = 30, 1e-10
LOAD_BUS = 9   # case14: no machine on it


def _case14(reference: int | None = None, sharing: tuple[int, ...] = (0, 1)) -> LSGrid:
    """case14 solved with a distributed slack; `sharing`: the generators that share it"""
    import pandapower.networks as pn
    from lightsim2grid.lightsim2grid_cpp import AlgorithmType
    from lightsim2grid.network import init_from_pandapower
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = init_from_pandapower(cast("Any", pn.case14()))
    for g in range(len(grid.get_generators())):
        grid.set_gen_can_join_slack(g, False)
    for g in sharing:
        join_slack(grid, g, 1. + g)
    if reference is not None:
        grid.set_angle_ref_bus(reference)
    grid.change_algorithm(AlgorithmType.NR_KLU)
    _solve(grid)
    return grid


def _solve(grid: LSGrid) -> ComplexArray:
    V = grid.ac_pf(np.ones(grid.total_bus(), dtype=complex), MAX_IT, TOL)
    assert V.shape[0] > 0
    return V


def _rotated(V: ComplexArray) -> ComplexArray:
    """angles from the first bus: what a change of reference leaves unchanged"""
    return V * np.exp(-1j * np.angle(V[..., :1]))


def _ls_n1(grid: LSGrid) -> tuple[ComplexArray, np.ndarray, int]:
    from lightsim2grid.lightsim2grid_cpp import ContingencyAnalysisCPP
    ca = ContingencyAnalysisCPP(grid)
    ca.handle_disconnected_grid = True
    n = len(grid.get_lines()) + len(grid.get_trafos())
    for c in range(n):
        ca.add_n1(c)
    ca.compute(np.asarray(grid.get_V(), dtype=complex), MAX_IT, TOL)
    order = np.argsort([int(list(c)[0]) for c in ca.my_defaults()])
    s2me = np.asarray(grid.id_ac_solver_to_me(), dtype=int)
    return (np.asarray(ca.get_voltages())[order][:, s2me],
            np.asarray(ca.converged_mask(), dtype=bool)[order], int(ca.get_angle_ref_bus()))


@pytest.mark.parametrize("reference", [None, 0, 1, LOAD_BUS, 13])
@pytest.mark.parametrize("choice", ["auto", "grid"])
def test_any_bus_is_the_reference(reference, choice, solver_atol):
    """the reference on a bus with or without a unit, chosen by the grid or forced: every N-1
    as lightsim2grid's batch, and the same reference as its own"""
    from gpusim2grid import ContingencyAnalysisGPU
    grid = _case14(reference)
    V_ls, conv, ref_ls = _ls_n1(grid)
    ca = ContingencyAnalysisGPU(grid, handle_disconnected_grid=True, reference_slack=choice,
                                nb_iter=12, tol_base=TOL, batch_size=8)
    ca.add_contingencies_by_branch_id([[c] for c in range(len(conv))])
    ca.compute()
    s2me = np.asarray(grid.id_ac_solver_to_me(), dtype=int)
    assert int(s2me[ca.reference_bus]) == ref_ls
    V = ca.V_results.to_numpy().reshape(len(conv), -1)
    np.testing.assert_array_equal(np.isfinite(ca.last_residuals()), conv)
    for r in np.flatnonzero(conv):
        live = np.isfinite(V[r])
        assert live.sum() >= V.shape[1] - 1
        np.testing.assert_allclose(V[r][live], V_ls[r][live], rtol=0., atol=10 * solver_atol)


@pytest.mark.parametrize("sharing", [(0,), (0, 1), (1, 2)])
def test_single_slack_mode_with_a_reference_sharing_nothing(sharing, solver_atol):
    """use_distributed_slack=False fixes the phasors of the buses that share, never of the bare
    reference: the grid's own state is a solution, and the N-1 rows leave the load bus balanced"""
    from gpusim2grid import AcPfGPU, ContingencyAnalysisGPU
    grid = _case14(LOAD_BUS, sharing)
    pf = AcPfGPU(grid, max_iter=20, tol=1e-9, use_distributed_slack=False)
    np.testing.assert_allclose(pf.solve(), grid.get_V_solver(), rtol=0., atol=10 * solver_atol)

    ca = ContingencyAnalysisGPU(grid, use_distributed_slack=False, nb_iter=12, tol_base=1e-9, batch_size=1)
    ca.add_contingencies_by_branch_id([[0]])
    ca.compute()
    V = ca.V_results.to_numpy().reshape(-1)
    out = grid.copy()
    out.deactivate_powerline(0)
    _solve(out)
    S = V * np.conj(out.get_Ybus_solver() @ V) - np.asarray(grid.get_Sbus_solver())
    load_bus = int(np.asarray(grid.id_me_to_ac_solver())[LOAD_BUS])
    np.testing.assert_allclose(S[load_bus], 0., atol=10 * solver_atol)


@pytest.mark.parametrize("reference", [1, LOAD_BUS])
def test_array_mode_frees_a_reference_sharing_nothing(reference, solver_atol):
    """extract_grid_arrays: the array system fixes every slack bus' phasor, so a reference
    sharing nothing goes back to the pv / pq buses, and the injections are balanced by the one
    unit that shares"""
    from gpusim2grid import InjectionSweepGPU
    from gpusim2grid._ls2g_utils import extract_grid_arrays
    grid = _case14(reference, sharing=(0,))
    d = extract_grid_arrays(grid, max_iter=MAX_IT, tol=TOL)
    slack_bus = int(np.asarray(grid.id_me_to_ac_solver())[grid.get_generators()[0].bus_id])
    assert list(d["slack"]) == [slack_bus]
    assert sorted([*d["slack"], *d["pv"], *d["pq"]]) == list(range(d["n_bus"]))
    sn = float(grid.get_sn_mva())
    S = np.asarray(d["Sbus"]) * sn
    p, q = np.stack([S.real, 0.9 * S.real]), np.stack([S.imag, 0.9 * S.imag])
    sw = InjectionSweepGPU((d["Ybus"], d["v_converged"], d["Sbus"], d["slack"], d["slack_weights"],
                            d["pv"], d["pq"]), nb_iter=12)
    sw.set_injections(p, q, sn)
    sw.compute()
    V = sw.V_results.to_numpy().reshape(2, -1)
    np.testing.assert_allclose(V[0], d["v_converged"], rtol=0., atol=10 * solver_atol)
    mis = V[1] * np.conj(d["Ybus"] @ V[1]) - (p[1] + 1j * q[1]) / sn
    np.testing.assert_allclose(np.delete(mis.real, slack_bus), 0., atol=10 * solver_atol)
    np.testing.assert_allclose(mis[d["pq"]], 0., atol=10 * solver_atol)


@pytest.mark.parametrize("reference", [0, 1, LOAD_BUS])
def test_row_losing_every_unit_that_shares(reference, solver_atol):
    """a row disconnecting the only two generators that share the slack is solved, its reference
    taking the whole balance, as in lightsim2grid's batch; the other rows are unaffected"""
    from lightsim2grid.lightsim2grid_cpp import ScenarioSweepCPP

    from gpusim2grid import ScenarioSweepGPU
    grid = _case14(reference)
    gens, loads = grid.get_generators(), grid.get_loads()
    n = 3
    load_p = np.tile([ld.target_p_mw for ld in loads], (n, 1))
    load_q = np.tile([ld.target_q_mvar for ld in loads], (n, 1))
    gen_p = np.tile([g.target_p_mw for g in gens], (n, 1))
    off = np.zeros((n, len(gens)), dtype=bool)
    off[1, 1] = True
    off[2, :2] = True
    ls = ScenarioSweepCPP(grid)
    ls.modify_load_p(load_p)
    ls.modify_load_q(load_q)
    ls.modify_gen_p(gen_p)
    ls.set_contingency_gens(off)
    ls.compute(np.asarray(grid.get_V(), dtype=complex), MAX_IT, TOL)
    assert all(ls.converged_mask())
    sw = ScenarioSweepGPU(grid, nb_iter=12, tol_base=TOL, batch_size=n)
    sw.set_injections_from_elements(load_p, load_q, gen_p)
    sw.set_contingency_gens(off)
    sw.compute()
    V = sw.V_results.to_numpy().reshape(n, -1)
    V_ls = np.asarray(ls.get_voltages())[:, np.asarray(grid.id_ac_solver_to_me(), dtype=int)]
    np.testing.assert_allclose(_rotated(V), _rotated(V_ls), rtol=0., atol=10 * solver_atol)


@pytest.mark.parametrize("scheduling", ["chunked", "continuous"])
@pytest.mark.parametrize("workload", ["contingency", "sweep"])
@pytest.mark.parametrize("sharing", [(3,), (0, 3)])
def test_row_islanding_the_units_that_share(sharing, workload, scheduling, solver_atol):
    """generator 3 stands alone behind one transformer: the row islanding it converges even when
    it was the only one sharing, the reference taking the whole balance, as in lightsim2grid"""
    from gpusim2grid import ContingencyAnalysisGPU, RowStatus, ScenarioSweepGPU
    grid = _case14(0, sharing)
    V_ls, conv, _ = _ls_n1(grid)
    n = len(conv)
    assert conv.all()
    trips = [[c] for c in range(n)]
    kw: dict[str, Any] = dict(handle_disconnected_grid=True, reference_slack="grid", nb_iter=12, tol_base=TOL,
                              tol=TOL, scheduling=scheduling, batch_size=8)
    if workload == "contingency":
        batch: Any = ContingencyAnalysisGPU(grid, **kw)
        batch.add_contingencies_by_branch_id(trips)
    else:
        batch = ScenarioSweepGPU(grid, **kw)
        batch.set_injections_from_elements(np.tile([ld.target_p_mw for ld in grid.get_loads()], (n, 1)),
                                           np.tile([ld.target_q_mvar for ld in grid.get_loads()], (n, 1)),
                                           np.tile([g.target_p_mw for g in grid.get_generators()], (n, 1)))
        batch.set_topology(trips)
    batch.compute()
    V = batch.V_results.to_numpy().reshape(n, -1)
    slack_bus = int(np.asarray(grid.id_me_to_ac_solver())[grid.get_generators()[3].bus_id])
    assert np.isnan(V[:, slack_bus]).sum() == 1
    assert (np.asarray(batch.get_row_status()) == int(RowStatus.CONVERGED)).all()
    live = np.isfinite(V)
    np.testing.assert_allclose(V[live], V_ls[live], rtol=0., atol=10 * solver_atol)


def test_a_load_sharing_the_slack(solver_atol):
    """the base solve takes a load that joins (its weights are per bus); the batches that work
    per unit refuse it by name instead of leaving its share out"""
    from gpusim2grid import AcPfGPU, ContingencyAnalysisGPU, InjectionSweepGPU, ScenarioSweepGPU
    grid = _case14()
    load = next(ld.id for ld in grid.get_loads() if ld.bus_id == LOAD_BUS)
    grid.set_load_slack_weight(load, 2.)
    grid.set_load_can_join_slack(load, True)
    V = _solve(grid)
    s2me = np.asarray(grid.id_ac_solver_to_me(), dtype=int)
    pf = AcPfGPU(grid, max_iter=20, tol=1e-9, init_from_n_powerflow=False)
    np.testing.assert_allclose(_rotated(pf.solve()), _rotated(V[s2me]), rtol=0., atol=10 * solver_atol)
    # an injection sweep too: 5 % more load, as the grid holding it
    S = np.asarray(grid.get_Sbus_solver()) * float(grid.get_sn_mva())
    bus = int(np.asarray(grid.id_me_to_ac_solver())[LOAD_BUS])
    extra = 0.05 * grid.get_loads()[load].target_p_mw
    more = grid.copy()
    more.change_p_load(load, 1.05 * grid.get_loads()[load].target_p_mw)
    V_more = _solve(more)[s2me]
    p = np.stack([S.real, S.real])
    p[1, bus] -= extra
    sw = InjectionSweepGPU(grid, nb_iter=12, tol_base=TOL)
    sw.set_injections(p, np.stack([S.imag, S.imag]), float(grid.get_sn_mva()))
    sw.compute()
    V_sw = sw.V_results.to_numpy().reshape(2, -1)
    np.testing.assert_allclose(_rotated(V_sw), _rotated(np.stack([V[s2me], V_more])), rtol=0.,
                               atol=10 * solver_atol)
    for facade in (ContingencyAnalysisGPU, ScenarioSweepGPU):
        with pytest.raises(RuntimeError, match=f"load {load} can join the slack"):
            facade(grid)


def test_generator_at_zero_mw_is_pseudo_off_whatever_its_slack():
    """with turnedoff_gen_pv off, a generator at 0 MW holds no voltage, sharing the slack or not"""
    from gpusim2grid._ls2g_utils import extract_injection_elements
    grid = _case14(sharing=(0, 1, 2))
    assert grid.get_generators()[2].is_slack and grid.get_generators()[1].target_p_mw == 0.
    grid.turnedoff_no_pv()
    _solve(grid)
    e = extract_injection_elements(grid, grid.get_Ybus_solver().shape[0])
    at_zero = np.array([g.target_p_mw == 0. for g in grid.get_generators()])
    assert at_zero.any() and not at_zero.all()
    assert e.gen_v_bus is not None
    np.testing.assert_array_equal(e.gen_v_bus < 0, at_zero)
