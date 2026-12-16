# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The outer loops on the GPU (``ScenarioSweepGPU(outer_loops=True)``,
docs/dev_notes/continuous_batching.md Part B) against lightsim2grid's own
``NROuter_*`` batch, row by row.

lightsim2grid's batch solves each row with the grid's loops (DistributedSlack,
AcHvdcAcEmulationLimits, VoltageMonitoring, ReactiveLimits): its inner Newton,
then the loops' checks, a re-solve whenever one acts. gpusim2grid runs the
inner solves on the device and the same checks on the host, so a row ends at
the same voltages, after the same number of outer iterations, with the same
targets moved -- when both start from the same voltages (the loops stop on
thresholds, so where they stop depends on where the solve starts): here the
grid's own, its generator buses at their set-points, what lightsim2grid's batch
seeds from the ``v_init`` it is given.
"""

import warnings

import numpy as np
import pytest

from conftest import requires_gpu
import gpusim2grid._gpusim2grid as _cpp

pytestmark = [
    requires_gpu,
    pytest.mark.skipif(not getattr(_cpp, "have_ls2g_outer_loops", False),
                       reason="gpusim2grid built against a lightsim2grid without NROuter_*"),
    pytest.mark.skipif(bool(_cpp.is_fp32), reason="parity with lightsim2grid's double-precision NR"),
]

OUTER = "NROuter_KLU"
MAX_IT = 30
TOL_MVA = 1e-8          # lightsim2grid's tol is in MVA: ||F||inf < tol / sn_mva
N_ROWS = 8
CONVERGED, MAX_ITER, DIVERGED, NOT_SIMULATED = 0, 1, 2, 3
OUTER_FAILED, OUTER_UNSTABLE, UNREALISTIC = 4, 5, 6


def _case14(q_limit=15., distributed=True):
    """case14, its generators short of reactive power (ReactiveLimits switches
    buses PQ) and sharing the slack in proportion to their maximum output
    (DistributedSlack re-shares whatever a row changes in the balance) --
    lightsim2grid's own test grid (tests/test_outer_batch.py)."""
    import pandapower.networks as pn
    from lightsim2grid.network import init_from_pandapower
    net = pn.case14()
    net.gen["min_q_mvar"] = -q_limit
    net.gen["max_q_mvar"] = q_limit
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        grid = init_from_pandapower(net)
    nb_gen = len(grid.get_generators())
    grid.set_gen_p_limits(np.zeros(nb_gen), np.full(nb_gen, 300.))
    if distributed:
        grid.set_gen_can_participate_slack([True] * nb_gen, np.full(nb_gen, 300.))
    grid.change_algorithm(OUTER)
    V = grid.ac_pf(np.full(grid.total_bus(), 1.04 + 0j), MAX_IT, TOL_MVA)
    assert V.size > 0
    return grid


def _rows(grid, n_rows=N_ROWS, trips=True):
    """load increase per row (+5 % each), line i + 1 tripped on row i"""
    gen_p = np.array([g.target_p_mw for g in grid.get_generators()])
    load_p = np.asarray(grid.get_load_target_p())
    load_q = np.array([l.target_q_mvar for l in grid.get_loads()], dtype=float)
    scale = 1. + 0.05 * np.arange(n_rows)
    rows = {
        "gen_p": np.outer(np.ones(n_rows), gen_p),
        "load_p": np.outer(scale, load_p),
        "load_q": np.outer(np.ones(n_rows), load_q),
        "lines": [[i + 1] for i in range(n_rows)] if trips else [[] for _ in range(n_rows)],
    }
    return rows


def _lightsim2grid(grid, rows, algo=OUTER, init_from_n=False):
    from lightsim2grid.lightsim2grid_cpp import ScenarioSweepCPP
    n_rows = rows["load_p"].shape[0]
    batch = ScenarioSweepCPP(grid)
    batch.change_algorithm(algo)
    batch.init_from_n_powerflow = init_from_n
    batch.modify_gen_p(rows["gen_p"])
    batch.modify_load_p(rows["load_p"])
    batch.modify_load_q(rows["load_q"])
    mask = np.zeros((n_rows, len(grid.get_lines())), dtype=bool)
    for i, lines in enumerate(rows["lines"]):
        mask[i, lines] = True
    batch.set_contingency_lines(mask)
    batch.compute(_v_batch(grid, init_from_n), MAX_IT, TOL_MVA)
    return batch


def _gpu(grid, rows, batch_size, tol_mva=TOL_MVA, init_from_n_powerflow=False, **kwargs):
    from gpusim2grid import ScenarioSweepGPU
    sw = ScenarioSweepGPU(grid, outer_loops=True, nb_iter=MAX_IT, init_from_n_powerflow=init_from_n_powerflow,
                          tol=tol_mva / grid.get_sn_mva(), **kwargs)
    sw.set_injections_from_elements(rows["load_p"], rows["load_q"], rows["gen_p"])
    sw.set_topology(rows["lines"])
    sw.compute(batch_size=batch_size)
    return sw


def _V(sw, grid, n_rows):
    n_bus = grid.get_Ybus_solver().shape[0]
    return sw.V_results.to_numpy().reshape(n_rows, n_bus)


@pytest.fixture(scope="module")
def case14():
    return _case14()


@pytest.mark.parametrize("batch_size", [1, 3, N_ROWS])
def test_rows_match_lightsim2grid_batch(case14, batch_size):
    grid = case14
    rows = _rows(grid)
    ls = _lightsim2grid(grid, rows)
    sw = _gpu(grid, rows, batch_size, keep_outer_trace=True)
    buses = np.asarray(grid.id_ac_solver_to_me(), dtype=int)

    V_ls = np.asarray(ls.get_voltages())[:, buses]
    V = _V(sw, grid, N_ROWS)
    conv_ls = np.asarray(ls.converged_mask(), dtype=bool)
    status = np.asarray(sw.get_row_status())
    res_ls = ls.get_outer_results()
    res = sw.get_outer_results()
    for i in range(N_ROWS):
        msg = f"row {i}: gpusim2grid {res[i].decisions} / lightsim2grid status {res_ls[i].status}"
        assert (status[i] == CONVERGED) == bool(conv_ls[i]), msg
        assert int(res[i].status) == int(res_ls[i].status), msg
        assert res[i].nb_outer_iterations == res_ls[i].nb_outer_iterations, msg
        if conv_ls[i]:
            np.testing.assert_allclose(V[i], V_ls[i], rtol=0., atol=1e-8, err_msg=msg)
            moved_ls = dict(res_ls[i].gen_target_p)
            moved = dict(res[i].gen_target_p)
            assert moved.keys() == moved_ls.keys(), msg
            for g in moved:
                assert moved[g] == pytest.approx(moved_ls[g], abs=1e-6), msg


def test_a_row_the_loops_act_on_is_resolved(case14):
    """The base grid itself as one row: its loops act (case14's PV buses are
    short of reactive power), and the row ends where lightsim2grid's NROuter
    batch (ScenarioSweepCPP) ends."""
    grid = case14
    rows = _rows(grid, n_rows=1, trips=False)
    rows["load_p"] = rows["load_p"] / 1.   # the grid's own loads
    sw = _gpu(grid, rows, 1, keep_outer_trace=True)
    res = sw.get_outer_results()[0]
    assert res.nb_outer_iterations > 0, res.decisions
    assert sw.get_row_status()[0] == CONVERGED
    ls = _lightsim2grid(grid, rows)
    buses = np.asarray(grid.id_ac_solver_to_me(), dtype=int)
    np.testing.assert_allclose(_V(sw, grid, 1)[0], np.asarray(ls.get_voltages())[0, buses],
                               rtol=0., atol=1e-8)


def test_ample_reactive_limits_only_the_slack_is_shared():
    """Ample reactive limits: ReactiveLimits never acts; the slack's own unit is the
    only participant, so DistributedSlack does not run (as lightsim2grid)."""
    grid = _case14(q_limit=1e4, distributed=False)
    rows = _rows(grid)
    sw = _gpu(grid, rows, 4, keep_outer_trace=True)
    res = sw.get_outer_results()
    assert not any("ReactiveLimits" in d and "not taken" not in d for r in res for d in r.decisions)
    assert not any(d.startswith("DistributedSlack") and "not taken" not in d for r in res for d in r.decisions)
    ls = _lightsim2grid(grid, rows)
    _compare_with_batch(_V(sw, grid, N_ROWS), np.asarray(sw.get_row_status()), res, ls, grid, N_ROWS)


def test_refusals(case14):
    from gpusim2grid import ScenarioSweepGPU
    # by design, not planned: at construction and at a run, both being mutable
    with pytest.raises(ValueError, match="continuous.*not planned"):
        ScenarioSweepGPU(case14, outer_loops=True, scheduling="chunked")
    with pytest.raises(ValueError, match="nb_iter_per_round=1.*not planned"):
        ScenarioSweepGPU(case14, outer_loops=True, nb_iter_per_round=2)
    for name, value, match in (("scheduling", "chunked", "continuous.*not planned"),
                               ("nb_iter_per_round", 2, "nb_iter_per_round=1.*not planned")):
        sw = ScenarioSweepGPU(case14, outer_loops=True, init_from_n_powerflow=False)
        rows = _rows(case14, n_rows=2)
        sw.set_injections_from_elements(rows["load_p"], rows["load_q"], rows["gen_p"])
        setattr(sw, name, value)
        with pytest.raises(ValueError, match=match):
            sw.compute(batch_size=2)
    sw = ScenarioSweepGPU(case14, outer_loops=True, init_from_n_powerflow=False)
    rows = _rows(case14, n_rows=2)
    sw.set_injections_from_elements(rows["load_p"], rows["load_q"], rows["gen_p"])
    sw.strategy = "direct_base_case_factors"
    with pytest.raises(RuntimeError, match="direct_refactor_every"):
        sw.compute(batch_size=2)
    with pytest.raises(RuntimeError, match="outer_loops"):
        ScenarioSweepGPU(case14, init_from_n_powerflow=False).get_outer_results()


def _outer_facade(kind, grid, **kwargs):
    from gpusim2grid import ContingencyAnalysisGPU, InjectionSweepGPU, ScenarioSweepGPU
    cls = {"ca": ContingencyAnalysisGPU, "ss": ScenarioSweepGPU, "is": InjectionSweepGPU}[kind]
    return cls(grid, outer_loops=True, scheduling="continuous", nb_iter=MAX_IT, **kwargs)


@pytest.mark.parametrize("kind", ["ca", "ss", "is"])
def test_step_scaling_arguments_reach_the_outer_session(case14, kind):
    """they force the grid's own setting, as without the outer loops; None inherits it"""
    cfg = case14.get_ac_algo_config()
    s = _outer_facade(kind, case14)._inner._s
    assert s.scaling_max_voltage_change == (list(cfg.int_params)[0] == 1)
    for forced in (True, False):
        s = _outer_facade(kind, case14, scaling_max_voltage_change=forced, max_dVa=0.25, max_dVm=0.05)._inner._s
        assert s.scaling_max_voltage_change is forced
        assert s.max_dVa == pytest.approx(0.25)
        assert s.max_dVm == pytest.approx(0.05)
    # a grid with the scaling on: None inherits it and its limits
    grid = _case14()
    cfg = grid.get_ac_algo_config()
    ip, rp = list(cfg.int_params), list(cfg.real_params)
    ip[0], rp[0], rp[1] = 1, 0.3, 0.07
    cfg.int_params, cfg.real_params = ip, rp
    grid.set_ac_algo_config(cfg)
    assert grid.ac_pf(np.full(grid.total_bus(), 1.04 + 0j), MAX_IT, TOL_MVA).size > 0
    s = _outer_facade(kind, grid)._inner._s
    assert s.scaling_max_voltage_change is True
    assert s.max_dVa == pytest.approx(0.3)
    assert s.max_dVm == pytest.approx(0.07)
    s = _outer_facade(kind, grid, scaling_max_voltage_change=False)._inner._s
    assert s.scaling_max_voltage_change is False


def test_step_scaling_arguments_change_the_outer_newton(case14):
    """tight limits damp every inner Newton: more iterations than with the scaling off"""
    def newton(**kwargs):
        ca = _outer_facade("ca", case14, tol=TOL_MVA / case14.get_sn_mva(), ir_n_steps=1, **kwargs)
        ca.add_contingencies_by_branch_id([[1], [2], [3]])
        ca.compute(batch_size=3)
        return sum(r.nb_nr_iterations for r in ca.get_outer_results())
    assert newton(scaling_max_voltage_change=True, max_dVa=0.01, max_dVm=0.002) > newton(scaling_max_voltage_change=False)


def test_scheduling_enum_is_accepted(case14):
    """scheduling=BatchScheduling.Continuous is scheduling='continuous': every
    facade takes the enum, the outer-loop check too, and the rows are the same."""
    from gpusim2grid import ScenarioSweepGPU, ContingencyAnalysisGPU, InjectionSweepGPU
    from gpusim2grid._gpusim2grid import BatchScheduling
    for cls in (ContingencyAnalysisGPU, InjectionSweepGPU):
        cls(case14, outer_loops=True, init_from_n_powerflow=False,
            scheduling=BatchScheduling.Continuous)
    rows = _rows(case14, n_rows=3)
    V = [_V(_gpu(case14, rows, 2, scheduling=sched), case14, 3)
         for sched in ("continuous", BatchScheduling.Continuous)]
    np.testing.assert_allclose(V[0], V[1], rtol=0., atol=1e-12)   # two sessions: to rounding
    with pytest.raises(ValueError, match="continuous.*not planned"):
        ScenarioSweepGPU(case14, outer_loops=True, scheduling=BatchScheduling.Chunked)


def test_grid_without_nrouter_is_refused():
    import pandapower.networks as pn
    from lightsim2grid.network import init_from_pandapower
    from gpusim2grid import ScenarioSweepGPU
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        grid = init_from_pandapower(pn.case14())
    grid.ac_pf(np.full(grid.total_bus(), 1.04 + 0j), MAX_IT, TOL_MVA)
    with pytest.raises(RuntimeError, match="NROuter"):
        ScenarioSweepGPU(grid, outer_loops=True)


# --------------------------------------------------------------------------------------
# Every loop and controller configuration of test_outer_model_cpu.py (which checks the
# host port alone against lightsim2grid), now with the inner solves on the GPU: each row
# against lightsim2grid's single NROuter solve of the row's grid, from the same start.
# --------------------------------------------------------------------------------------
def _rows_vs_single_solves(make_grid, scales, tol_mva, batch_size, start=None):
    base = make_grid()
    v0 = np.full(base.total_bus(), 1.0 + 0j) if start is None else start(base)
    assert base.ac_pf(v0, MAX_IT, tol_mva).size > 0
    load_p0 = np.asarray(base.get_load_target_p(), dtype=float)
    load_q0 = np.array([l.target_q_mvar for l in base.get_loads()], dtype=float)
    gen_p0 = np.array([g.target_p_mw for g in base.get_generators()], dtype=float)
    n = len(scales)
    rows = {"gen_p": np.outer(np.ones(n), gen_p0), "load_p": np.outer(scales, load_p0),
            "load_q": np.outer(np.ones(n), load_q0), "lines": [[] for _ in range(n)]}
    sw = _gpu(base, rows, batch_size, tol_mva=tol_mva, keep_outer_trace=True)
    V = _V(sw, base, n)
    status = np.asarray(sw.get_row_status())
    res = sw.get_outer_results()
    for i, s in enumerate(scales):
        row = make_grid()
        for load_id, p in enumerate(load_p0):
            row.change_p_load(load_id, float(p * s))
        V_ref = row.ac_pf(np.asarray(base.get_V(), dtype=complex), MAX_IT, tol_mva)
        stats = row.get_algo().get_outer_loop_stats()
        msg = (f"row {i}: " + "\n".join(res[i].decisions) + "\n---- lightsim2grid\n" +
               "\n".join(str(d) for d in stats.decisions))
        assert res[i].nb_outer_iterations == stats.nb_outer_iterations, msg
        assert int(res[i].status) == int(stats.status), msg
        assert (status[i] == CONVERGED) == (V_ref.size > 0), msg
        if V_ref.size > 0:
            buses = np.asarray(row.id_ac_solver_to_me(), dtype=int)
            np.testing.assert_allclose(V[i], V_ref[buses], rtol=0., atol=1e-8, err_msg=msg)
    return sw


@pytest.mark.parametrize("kwargs", [dict(), dict(p0=-60., pmax12=300., pmax21=20.), dict(pmax12=300.)])
def test_gpu_hvdc_ac_emulation_limits(kwargs):
    from test_outer_model_cpu import _case14_hvdc
    _rows_vs_single_solves(lambda: _case14_hvdc(**kwargs), [1., 1.05, 1.1], TOL_MVA, 2)


@pytest.mark.parametrize("low_pu, high_pu", [(0.90, 1.00), (1.10, 1.20), (0.90, 1.20)])
def test_gpu_voltage_monitoring(low_pu, high_pu):
    from test_outer_model_cpu import _ieee14_standby_svc
    _rows_vs_single_solves(lambda: _ieee14_standby_svc(low_pu, high_pu), [1., 1.05], 1e-10, 2)


@pytest.mark.parametrize("regulators, qmin, qmax", [
    (("B6-G", "B8-G"), (-10., -10.), (10., 10.)),
    (("B6-G", "B8-G"), (-100., -3.), (3., 100.)),
    (("B3-G", "B6-G", "B8-G"), (-100., -100., -3.), (100., 3., 100.)),
    (("B3-G", "B6-G", "B8-G"), (-100., -3., -3.), (3., 100., 100.)),
])
def test_gpu_reactive_limits_on_a_voltage_control_group(regulators, qmin, qmax):
    from test_outer_model_cpu import _ieee14_remote_group
    _rows_vs_single_solves(lambda: _ieee14_remote_group(qmax, regulators, qmin=qmin),
                           [1., 1.05, 1.1], 1e-10, 3)


def test_gpu_ieee300_reactive_limits():
    from test_outer_model_cpu import _ieee300

    def dc_start(grid):
        flat = np.full(grid.total_bus(), 1.0 + 0j)
        return np.exp(1j * np.angle(grid.dc_pf(flat, 30, 1e-12)))

    _rows_vs_single_solves(_ieee300, [1., 1.005, 1.01], 1e-9, 2, start=dc_start)


# --------------------------------------------------------------------------------------
# The two other facades, and init_from_n_powerflow (the rows resume from the "n" solve)
# --------------------------------------------------------------------------------------
def _v_batch(grid, init_from_n):
    """what lightsim2grid's batch is given: rows that do not resume start from it
    (gpusim2grid's start: the grid's V); rows that do resume from the batch's own "n"
    solve, which must land where the grid's did -- so from the same start (flat 1.04)"""
    if init_from_n:
        return np.full(grid.total_bus(), 1.04 + 0j)
    return np.asarray(grid.get_V(), dtype=complex)


def _compare_with_batch(V, status, res, batch, grid, n_rows, atol=1e-8):
    buses = np.asarray(grid.id_ac_solver_to_me(), dtype=int)
    V_ls = np.asarray(batch.get_voltages())[:, buses]
    conv = np.asarray(batch.converged_mask(), dtype=bool)
    res_ls = batch.get_outer_results()
    for i in range(n_rows):
        msg = f"row {i}: " + "\n".join(res[i].decisions)
        assert int(res[i].status) == int(res_ls[i].status), msg
        assert res[i].nb_outer_iterations == res_ls[i].nb_outer_iterations, msg
        assert (status[i] == CONVERGED) == bool(conv[i]), msg
        if conv[i]:
            np.testing.assert_allclose(V[i], V_ls[i], rtol=0., atol=atol, err_msg=msg)


@pytest.mark.parametrize("init_from_n", [False, True])
def test_contingency_analysis_matches_lightsim2grid(init_from_n):
    from lightsim2grid.lightsim2grid_cpp import ContingencyAnalysisCPP
    from gpusim2grid import ContingencyAnalysisGPU
    if init_from_n and not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    grid = _case14()
    batch = ContingencyAnalysisCPP(grid)
    batch.change_algorithm(OUTER)
    batch.init_from_n_powerflow = init_from_n
    for line_id in range(N_ROWS):
        batch.add_n1(line_id)
    batch.compute(_v_batch(grid, init_from_n), MAX_IT, TOL_MVA)
    ca = ContingencyAnalysisGPU(grid, outer_loops=True, nb_iter=MAX_IT, keep_outer_trace=True,
                                init_from_n_powerflow=init_from_n, tol=TOL_MVA / grid.get_sn_mva())
    ca.add_contingencies_by_branch_id([[i] for i in range(N_ROWS)])
    ca.compute(batch_size=3)
    n_bus = grid.get_Ybus_solver().shape[0]
    _compare_with_batch(ca.V_results.to_numpy().reshape(N_ROWS, n_bus), np.asarray(ca.get_row_status()),
                        ca.get_outer_results(), batch, grid, N_ROWS)


@pytest.mark.parametrize("init_from_n", [False, True])
def test_injection_sweep_matches_lightsim2grid(init_from_n):
    from lightsim2grid.lightsim2grid_cpp import InjectionSweepCPP
    from gpusim2grid import InjectionSweepGPU
    if init_from_n and not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    grid = _case14()
    rows = _rows(grid, trips=False)
    batch = InjectionSweepCPP(grid)
    batch.change_algorithm(OUTER)
    batch.init_from_n_powerflow = init_from_n
    batch.modify_gen_p(rows["gen_p"])
    batch.modify_load_p(rows["load_p"])
    batch.modify_load_q(rows["load_q"])
    batch.compute(_v_batch(grid, init_from_n), MAX_IT, TOL_MVA)
    sw = InjectionSweepGPU(grid, outer_loops=True, nb_iter=MAX_IT, keep_outer_trace=True,
                           init_from_n_powerflow=init_from_n, tol=TOL_MVA / grid.get_sn_mva())
    sw.set_injections_from_elements(rows["load_p"], rows["load_q"], rows["gen_p"])
    sw.compute(batch_size=3)
    n_bus = grid.get_Ybus_solver().shape[0]
    _compare_with_batch(sw.V_results.to_numpy().reshape(N_ROWS, n_bus), np.asarray(sw.get_row_status()),
                        sw.get_outer_results(), batch, grid, N_ROWS)


def test_scenario_sweep_resumes_from_the_n_solve(case14):
    if not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    grid = case14
    rows = _rows(grid)
    from lightsim2grid.lightsim2grid_cpp import ScenarioSweepCPP
    batch = ScenarioSweepCPP(grid)
    batch.change_algorithm(OUTER)
    batch.init_from_n_powerflow = True
    batch.modify_gen_p(rows["gen_p"])
    batch.modify_load_p(rows["load_p"])
    batch.modify_load_q(rows["load_q"])
    mask = np.zeros((N_ROWS, len(grid.get_lines())), dtype=bool)
    for i, lines in enumerate(rows["lines"]):
        mask[i, lines] = True
    batch.set_contingency_lines(mask)
    batch.compute(_v_batch(grid, True), MAX_IT, TOL_MVA)
    sw = _gpu(grid, rows, 3, init_from_n_powerflow=True, keep_outer_trace=True)
    _compare_with_batch(_V(sw, grid, N_ROWS), np.asarray(sw.get_row_status()),
                        sw.get_outer_results(), batch, grid, N_ROWS)


# --------------------------------------------------------------------------------------
# The rows' other inputs: islanded buses, generator contingencies, gen_v
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("init_from_n", [False, True])
def test_contingency_analysis_islanding_rows(init_from_n):
    """Every branch of case14 tripped in turn, handle_disconnected_grid: tripping the
    transformer to bus 8 (a generator's) islands it -- solved on the main component,
    its loops not seeing the masked bus -- as lightsim2grid's batch does"""
    from lightsim2grid.lightsim2grid_cpp import ContingencyAnalysisCPP
    from gpusim2grid import ContingencyAnalysisGPU
    if init_from_n and not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    grid = _case14()
    n_br = len(grid.get_lines()) + len(grid.get_trafos())
    batch = ContingencyAnalysisCPP(grid)
    batch.change_algorithm(OUTER)
    batch.init_from_n_powerflow = init_from_n
    batch.handle_disconnected_grid = True
    batch.add_all_n1()
    batch.compute(_v_batch(grid, init_from_n), MAX_IT, TOL_MVA)
    ca = ContingencyAnalysisGPU(grid, outer_loops=True, nb_iter=MAX_IT, keep_outer_trace=True,
                                handle_disconnected_grid=True, init_from_n_powerflow=init_from_n,
                                tol=TOL_MVA / grid.get_sn_mva())
    ca.add_contingencies_by_branch_id([[i] for i in range(n_br)])
    ca.compute(batch_size=4)
    n_bus = grid.get_Ybus_solver().shape[0]
    V = ca.V_results.to_numpy().reshape(n_br, n_bus)
    assert np.isnan(V).any()          # some row masked buses
    buses = np.asarray(grid.id_ac_solver_to_me(), dtype=int)
    V_ls = np.asarray(batch.get_voltages())[:, buses]
    status = np.asarray(ca.get_row_status())
    conv = np.asarray(batch.converged_mask(), dtype=bool)
    res, res_ls = ca.get_outer_results(), batch.get_outer_results()
    for i in range(n_br):
        msg = f"branch {i}: " + "\n".join(res[i].decisions)
        assert (status[i] == CONVERGED) == bool(conv[i]), msg
        assert res[i].nb_outer_iterations == res_ls[i].nb_outer_iterations, msg
        if conv[i]:
            fin = np.isfinite(V[i])
            np.testing.assert_allclose(V[i][fin], V_ls[i][fin], rtol=0., atol=1e-8, err_msg=msg)


def _case14_remote_controller(max_realistic_voltage):
    """case14 whose bus 8 generator (a wide reactive range) regulates bus 7 remotely, as a
    unit behind its step-up transformer: its own bus sits at about 1.156 pu, above the robust
    mode's band (max_realistic_voltage / 1.02) yet below max_realistic_voltage"""
    import pandapower.networks as pn
    from lightsim2grid.network import init_from_pandapower
    net = pn.case14()
    net.gen["min_q_mvar"] = -15.
    net.gen["max_q_mvar"] = 15.
    net.gen.loc[net.gen.bus == 7, ["min_q_mvar", "max_q_mvar"]] = (-300., 300.)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        grid = init_from_pandapower(net)
    nb_gen = len(grid.get_generators())
    grid.set_gen_p_limits(np.zeros(nb_gen), np.full(nb_gen, 300.))
    grid.set_gen_can_participate_slack([True] * nb_gen, np.full(nb_gen, 300.))
    gen_id = next(g.id for g in grid.get_generators() if g.bus_id == 7)
    grid.set_gen_regulated_bus(gen_id, 6)
    params = grid.get_outer_loop_driver_params()
    params.max_realistic_voltage = max_realistic_voltage
    grid.set_outer_loop_driver_params(params)
    grid.change_algorithm(OUTER)
    V = grid.ac_pf(np.full(grid.total_bus(), 1.04 + 0j), MAX_IT, TOL_MVA)
    assert V.size > 0
    return grid


@pytest.mark.parametrize("init_from_n", [False, True])
def test_contingency_analysis_robust_mode_releases_remote_controller(init_from_n):
    """The ReactiveLimits loop's robust mode, its realistic band read off the driver (only the
    driver's max_realistic_voltage is set, the loop's own parameters stay at their defaults):
    a remote controller within its reactive limits but whose own bus is unrealistic stops
    regulating (PV_TO_PQ_UNREALISTIC). Started from the grid's targets, most converged rows
    release it; resumed from the "n" solve, that solve released it and no row does it again.
    Every row matches lightsim2grid's batch (status, outer iterations, V)."""
    from lightsim2grid.lightsim2grid_cpp import ContingencyAnalysisCPP
    from gpusim2grid import ContingencyAnalysisGPU
    if init_from_n and not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    grid = _case14_remote_controller(1.16)
    n_br = len(grid.get_lines()) + len(grid.get_trafos())
    batch = ContingencyAnalysisCPP(grid)
    batch.change_algorithm(OUTER)
    batch.init_from_n_powerflow = init_from_n
    batch.handle_disconnected_grid = True
    batch.add_all_n1()
    batch.compute(_v_batch(grid, init_from_n), MAX_IT, TOL_MVA)
    ca = ContingencyAnalysisGPU(grid, outer_loops=True, nb_iter=MAX_IT, keep_outer_trace=True,
                                handle_disconnected_grid=True, init_from_n_powerflow=init_from_n,
                                tol=TOL_MVA / grid.get_sn_mva())
    ca.add_contingencies_by_branch_id([[i] for i in range(n_br)])
    ca.compute(batch_size=4)
    n_bus = grid.get_Ybus_solver().shape[0]
    V = ca.V_results.to_numpy().reshape(n_br, n_bus)
    buses = np.asarray(grid.id_ac_solver_to_me(), dtype=int)
    V_ls = np.asarray(batch.get_voltages())[:, buses]
    status = np.asarray(ca.get_row_status())
    conv = np.asarray(batch.converged_mask(), dtype=bool)
    res, res_ls = ca.get_outer_results(), batch.get_outer_results()
    nb_released = 0
    for i in range(n_br):
        msg = f"branch {i}: " + "\n".join(res[i].decisions)
        assert (status[i] == CONVERGED) == bool(conv[i]), msg
        if not conv[i]:
            continue
        nb_released += any("PV_TO_PQ_UNREALISTIC" in d for d in res[i].decisions)
        assert res[i].nb_outer_iterations == res_ls[i].nb_outer_iterations, msg
        fin = np.isfinite(V[i])
        np.testing.assert_allclose(V[i][fin], V_ls[i][fin], rtol=0., atol=1e-8, err_msg=msg)
    if init_from_n:
        # the "n" solve released it: the rows resume from there and never decide it again
        stats = grid.get_algo().get_outer_loop_stats()
        assert any("PV_TO_PQ_UNREALISTIC" in str(d) for d in stats.decisions)
        assert nb_released == 0
    else:
        assert nb_released > conv.sum() // 2


def _failure_kind(status):
    """The GRID record lightsim2grid (>= 1.3.2, PR #314) gives a row its outer loops gave up on"""
    return {UNREALISTIC: "UNREALISTIC_STATE", OUTER_FAILED: "OUTER_LOOP_FAILED",
            OUTER_UNSTABLE: "DIVERGENCE"}[int(status)]


def assert_outer_failure_records(grid, status, rec_ls, rec_gpu, atol):
    """A rejected row's records say why, as lightsim2grid's batch: one GRID record (nan value
    and limit) of the row's cause, then for UNREALISTIC one BUS record per bus outside the
    realistic band -- the same buses (gpusim2grid numbers them as the solver, lightsim2grid as
    the grid), voltage and crossed bound in kV. A lightsim2grid older than PR #314 says
    DIVERGENCE alone: there the BUS records are checked against the band only."""
    from gpusim2grid.contingency_analysis import LimitViolationType, ViolationElementType
    kind = _failure_kind(status)
    head, buses = rec_gpu[0], rec_gpu[1:]
    assert head.element_type == ViolationElementType.GRID and head.violation_type.name == kind, rec_gpu
    assert np.isnan(head.value) and np.isnan(head.limit), rec_gpu
    assert all(b.element_type == ViolationElementType.BUS
               and b.violation_type == LimitViolationType.UNREALISTIC_STATE for b in buses), rec_gpu
    assert (len(buses) > 0) == (kind == "UNREALISTIC_STATE"), rec_gpu
    params = grid.get_outer_loop_driver_params()
    to_me = np.asarray(grid.id_ac_solver_to_me(), dtype=int)
    vn = np.asarray(grid.get_bus_vn_kv(), dtype=float)
    for b in buses:
        v_n = vn[to_me[b.element_id]]
        bound = params.max_realistic_voltage if b.value > params.max_realistic_voltage * v_n \
            else params.min_realistic_voltage
        assert b.limit == bound * v_n, b
        assert not (params.min_realistic_voltage * v_n <= b.value <= params.max_realistic_voltage * v_n), b
    assert np.isnan(rec_ls[0].value) and np.isnan(rec_ls[0].limit), rec_ls
    if not hasattr(type(rec_ls[0].violation_type), "UNREALISTIC_STATE"):
        assert len(rec_ls) == 1 and rec_ls[0].violation_type.name == "DIVERGENCE", rec_ls
        return
    assert rec_ls[0].violation_type.name == kind and len(rec_ls) == len(rec_gpu), (rec_ls, rec_gpu)
    ls = sorted((int(r.element_id), r.value, r.limit) for r in rec_ls[1:])
    gpu = sorted((int(to_me[r.element_id]), r.value, r.limit) for r in buses)
    assert [b for b, _, _ in ls] == [b for b, _, _ in gpu], (ls, gpu)
    for (b, v_ls, l_ls), (_, v_gpu, l_gpu) in zip(ls, gpu):
        assert l_gpu == l_ls, (b, l_gpu, l_ls)
        np.testing.assert_allclose(v_gpu / vn[b], v_ls / vn[b], rtol=0, atol=atol, err_msg=str(b))


def test_contingency_analysis_outer_failure_is_divergence(solver_atol):
    """A row the outer loops reject (here UNREALISTIC: the realistic band just under the
    base case's lowest voltage; OUTER_FAILED / OUTER_UNSTABLE take the same path) solved its
    last inner powerflow, but get_violations gives it lightsim2grid's records of why
    (assert_outer_failure_records: UNREALISTIC_STATE and the buses outside the band, not the
    violations of that state) -- and no violation counted, no truncation, not converged(),
    though its last state is above every bus limit"""
    from lightsim2grid.lightsim2grid_cpp import ContingencyAnalysisCPP
    from gpusim2grid import ContingencyAnalysisGPU
    grid = _case14()
    params = grid.get_outer_loop_driver_params()
    params.min_realistic_voltage = float(np.abs(grid.get_V()).min()) - 0.005
    grid.set_outer_loop_driver_params(params)
    assert grid.ac_pf(np.asarray(grid.get_V(), dtype=complex), MAX_IT, TOL_MVA).size > 0
    n_br = len(grid.get_lines()) + len(grid.get_trafos())
    batch = ContingencyAnalysisCPP(grid, compute_limit_violations=True)
    batch.change_algorithm(OUTER)
    batch.handle_disconnected_grid = True
    batch.add_all_n1()
    batch.compute(_v_batch(grid, False), MAX_IT, TOL_MVA)
    # both sides start from the grid's targets (lightsim2grid's default init_from_n_powerflow)
    ca = ContingencyAnalysisGPU(grid, outer_loops=True, nb_iter=MAX_IT, handle_disconnected_grid=True,
                                compute_limit_violations=True, init_from_n_powerflow=False,
                                tol=TOL_MVA / grid.get_sn_mva())
    # every bus above its limit: the last state of a rejected row would report them all
    buses = np.asarray(grid.id_ac_solver_to_me(), dtype=int)
    vn = np.asarray(grid.get_bus_vn_kv(), dtype=float)[buses]
    n_lines = len(grid.get_lines())
    nan_br = np.full(n_br, np.nan)
    ca.set_limits(0.1 * vn, 0.5 * vn, nan_br, nan_br, n_lines)
    ca.add_contingencies_by_branch_id([[i] for i in range(n_br)])
    ca.compute(batch_size=4)
    status = np.asarray(ca.get_row_status())
    conv = np.asarray(batch.converged_mask(), dtype=bool)
    assert (status == UNREALISTIC).any()
    v_ls, v_gpu = batch.get_violations(), ca.get_violations()
    counts, truncated, converged = ca.get_violation_counts(), ca.get_violations_truncated(), ca.converged()
    for i in range(n_br):
        assert (status[i] == CONVERGED) == bool(conv[i]), i
        if status[i] == CONVERGED:
            assert counts["high_voltage"][i] > 0, i   # the limits bite
            assert converged[i], i
        if status[i] in (OUTER_FAILED, OUTER_UNSTABLE, UNREALISTIC):
            assert_outer_failure_records(grid, status[i], v_ls[i], v_gpu[i], solver_atol)
            # the totals, the truncation flag and converged() say the same: no state to check
            assert all(counts[k][i] == 0 for k in ("low_voltage", "high_voltage", "current")), (i, counts)
            assert not truncated[i], i
            assert not converged[i], i
    # the buses are lightsim2grid's OuterRowResult.unrealistic_voltages too
    res = ca.get_outer_results()
    for i in np.flatnonzero(status == UNREALISTIC):
        assert [u.bus_id for u in res[i].unrealistic_voltages] == [r.element_id for r in v_gpu[i][1:]], i


@pytest.mark.parametrize("init_from_n", [False, True])
def test_scenario_sweep_generator_contingencies(init_from_n):
    """Row i disconnects one generator (its bus loses its regulator: PQ on that row) and
    loads +3 %/row; DistributedSlack shares without it"""
    from lightsim2grid.lightsim2grid_cpp import ScenarioSweepCPP
    if init_from_n and not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    grid = _case14()
    n_gen = len(grid.get_generators())
    off_rows = list(range(1, n_gen))            # not the slack's
    n_rows = len(off_rows)
    rows = _rows(grid, n_rows=n_rows, trips=False)
    mask = np.zeros((n_rows, n_gen), dtype=bool)
    for r, g in enumerate(off_rows):
        mask[r, g] = True
    batch = ScenarioSweepCPP(grid)
    batch.change_algorithm(OUTER)
    batch.init_from_n_powerflow = init_from_n
    batch.modify_gen_p(rows["gen_p"])
    batch.modify_load_p(rows["load_p"])
    batch.modify_load_q(rows["load_q"])
    batch.set_contingency_gens(mask)
    batch.compute(_v_batch(grid, init_from_n), MAX_IT, TOL_MVA)
    from gpusim2grid import ScenarioSweepGPU
    sw = ScenarioSweepGPU(grid, outer_loops=True, nb_iter=MAX_IT, keep_outer_trace=True,
                          init_from_n_powerflow=init_from_n, tol=TOL_MVA / grid.get_sn_mva())
    sw.set_injections_from_elements(rows["load_p"], rows["load_q"], rows["gen_p"])
    sw.set_contingency_gens(mask)
    sw.compute(batch_size=2)
    _compare_with_batch(_V(sw, grid, n_rows), np.asarray(sw.get_row_status()),
                        sw.get_outer_results(), batch, grid, n_rows)


def _gen_v_rows(grid, n_rows, gens, delta=0.01):
    gen_v = np.full((n_rows, len(grid.get_generators())), np.nan)
    for r in range(n_rows):
        for g in gens:
            gen_v[r, g] = grid.get_generators()[g].target_vm_pu + delta * (r - n_rows // 2)
    return gen_v


@pytest.mark.parametrize("init_from_n", [False, True])
def test_scenario_sweep_gen_v(init_from_n):
    """local regulators' set-points varied per row: PV buses re-seeded, the frozen ones
    released against the row's own set-point"""
    from lightsim2grid.lightsim2grid_cpp import ScenarioSweepCPP
    if init_from_n and not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    grid = _case14()
    rows = _rows(grid, n_rows=5, trips=False)
    gen_v = _gen_v_rows(grid, 5, gens=[1, 2, 3])
    batch = ScenarioSweepCPP(grid)
    batch.change_algorithm(OUTER)
    batch.init_from_n_powerflow = init_from_n
    batch.modify_gen_p(rows["gen_p"])
    batch.modify_load_p(rows["load_p"])
    batch.modify_load_q(rows["load_q"])
    batch.modify_gen_v(np.where(np.isnan(gen_v), [[g.target_vm_pu for g in grid.get_generators()]], gen_v))
    batch.compute(_v_batch(grid, init_from_n), MAX_IT, TOL_MVA)
    from gpusim2grid import ScenarioSweepGPU
    sw = ScenarioSweepGPU(grid, outer_loops=True, nb_iter=MAX_IT, keep_outer_trace=True,
                          init_from_n_powerflow=init_from_n, tol=TOL_MVA / grid.get_sn_mva())
    sw.set_injections_from_elements(rows["load_p"], rows["load_q"], rows["gen_p"])
    sw.set_gen_v(gen_v)
    sw.compute(batch_size=2)
    _compare_with_batch(_V(sw, grid, 5), np.asarray(sw.get_row_status()), sw.get_outer_results(), batch, grid, 5)


def test_scenario_sweep_gen_v_on_a_remote_group():
    """the set-point of a voltage-control group (two remote regulators of bus 9) varied per
    row, one of its controllers short of reactive power"""
    from lightsim2grid.lightsim2grid_cpp import ScenarioSweepCPP
    from test_outer_model_cpu import _ieee14_remote_group
    grid = _ieee14_remote_group((3., 100.), ("B6-G", "B8-G"), qmin=(-100., -3.))
    assert grid.ac_pf(np.full(grid.total_bus(), 1.0 + 0j), MAX_IT, 1e-10).size > 0
    names = [g.name for g in grid.get_generators()]
    regs = [names.index("B6-G"), names.index("B8-G")]
    n_rows = 5
    gen_p0 = np.array([g.target_p_mw for g in grid.get_generators()])
    load_p0 = np.asarray(grid.get_load_target_p())
    load_q0 = np.array([l.target_q_mvar for l in grid.get_loads()])
    gen_p = np.outer(np.ones(n_rows), gen_p0)
    load_p = np.outer(1. + 0.02 * np.arange(n_rows), load_p0)
    load_q = np.outer(np.ones(n_rows), load_q0)
    gen_v = _gen_v_rows(grid, n_rows, regs, delta=0.005)
    full_v = np.where(np.isnan(gen_v), [[g.target_vm_pu for g in grid.get_generators()]], gen_v)
    batch = ScenarioSweepCPP(grid)
    batch.change_algorithm(OUTER)
    batch.modify_gen_p(gen_p)
    batch.modify_load_p(load_p)
    batch.modify_load_q(load_q)
    batch.modify_gen_v(full_v)
    batch.compute(np.asarray(grid.get_V(), dtype=complex), MAX_IT, 1e-10)
    from gpusim2grid import ScenarioSweepGPU
    sw = ScenarioSweepGPU(grid, outer_loops=True, nb_iter=MAX_IT, keep_outer_trace=True,
                          init_from_n_powerflow=False, tol=1e-10 / grid.get_sn_mva())
    sw.set_injections_from_elements(load_p, load_q, gen_p)
    sw.set_gen_v(gen_v)
    sw.compute(batch_size=2)
    _compare_with_batch(_V(sw, grid, n_rows), np.asarray(sw.get_row_status()), sw.get_outer_results(),
                        batch, grid, n_rows)


def test_injection_sweep_gen_v():
    from lightsim2grid.lightsim2grid_cpp import InjectionSweepCPP
    from gpusim2grid import InjectionSweepGPU
    grid = _case14()
    rows = _rows(grid, n_rows=5, trips=False)
    gen_v = _gen_v_rows(grid, 5, gens=[1, 2, 3])
    batch = InjectionSweepCPP(grid)
    batch.change_algorithm(OUTER)
    batch.modify_gen_p(rows["gen_p"])
    batch.modify_load_p(rows["load_p"])
    batch.modify_load_q(rows["load_q"])
    batch.modify_gen_v(np.where(np.isnan(gen_v), [[g.target_vm_pu for g in grid.get_generators()]], gen_v))
    batch.compute(_v_batch(grid, False), MAX_IT, TOL_MVA)
    sw = InjectionSweepGPU(grid, outer_loops=True, nb_iter=MAX_IT, keep_outer_trace=True,
                           init_from_n_powerflow=False, tol=TOL_MVA / grid.get_sn_mva())
    sw.set_injections_from_elements(rows["load_p"], rows["load_q"], rows["gen_p"])
    sw.set_gen_v(gen_v)
    sw.compute(batch_size=2)
    _compare_with_batch(sw.V_results.to_numpy().reshape(5, -1), np.asarray(sw.get_row_status()),
                        sw.get_outer_results(), batch, grid, 5)


# --------------------------------------------------------------------------------------
# PhaseControl: a phase shifter's shift a Newton unknown, its pi block patched by value in
# each slot's Ybus at every Newton step (outer/branch_control_kernels.cuh); the three
# facades against lightsim2grid's own batches
# --------------------------------------------------------------------------------------
def _pst(mode):
    """lightsim2grid's PhaseControl test grid, solved, and the shifter's id: regulating 7 MW
    above its uncontrolled flow, or limiting its current to 80 % of it"""
    import test_outer_model_cpu as cpu
    p1, i1 = cpu._pst_flow()
    target = p1 + 7. if mode == "ACTIVE_POWER_CONTROL" else 0.8 * i1
    grid = cpu._pst_grid(mode, target)
    assert grid.ac_pf(np.full(grid.total_bus(), 1. + 0j), MAX_IT, 1e-10).size > 0
    return grid, cpu._pst_id(grid)


def _check_rows(sw, ls, grid, n_rows, flows=True):
    buses = np.asarray(grid.id_ac_solver_to_me(), dtype=int)
    V = _V(sw, grid, n_rows)
    V_ls = np.asarray(ls.get_voltages())[:, buses]
    conv_ls = np.asarray(ls.converged_mask(), dtype=bool)
    status = np.asarray(sw.get_row_status())
    res, res_ls = sw.get_outer_results(), ls.get_outer_results()
    for i in range(n_rows):
        msg = f"row {i}: {res[i].decisions}"
        assert (status[i] == CONVERGED) == bool(conv_ls[i]), msg
        assert int(res[i].status) == int(res_ls[i].status), msg
        assert res[i].nb_outer_iterations == res_ls[i].nb_outer_iterations, msg
        assert sorted(res[i].phase_tap) == sorted(res_ls[i].phase_tap), msg
        assert sorted(res[i].ratio_tap) == sorted(res_ls[i].ratio_tap), msg
        assert sorted(res[i].shunt_sections) == sorted(res_ls[i].shunt_sections), msg
        if conv_ls[i]:
            np.testing.assert_allclose(V[i], V_ls[i], rtol=0., atol=1e-8, err_msg=msg)
    if flows:
        # the shifter's current at the taps each row settled on
        sw.compute_flows()
        ls.compute_flows()
        amps = np.asarray(sw.or_amps.to_numpy() if hasattr(sw.or_amps, "to_numpy") else sw.or_amps).reshape(n_rows, -1)
        amps_ls = np.asarray(ls.get_flows())
        ok = conv_ls
        np.testing.assert_allclose(amps[ok], amps_ls[ok] * _flow_unit(amps_ls, amps), rtol=1e-7, atol=1e-6)
    return res


def _flow_unit(amps_ls, amps):
    """lightsim2grid's flows in kA, gpusim2grid's in A"""
    return 1000.


@pytest.mark.parametrize("mode", ["ACTIVE_POWER_CONTROL", "CURRENT_LIMITER"])
@pytest.mark.parametrize("init_from_n", [False, True])
def test_phase_control_scenario_sweep(mode, init_from_n):
    from lightsim2grid.lightsim2grid_cpp import ScenarioSweepCPP
    from gpusim2grid import ScenarioSweepGPU
    if init_from_n and not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    grid, pst = _pst(mode)
    n_rows, n_line = 5, len(grid.get_lines())
    load_p = np.asarray(grid.get_load_target_p())
    load_q = np.array([l.target_q_mvar for l in grid.get_loads()], dtype=float)
    gen_p = np.array([g.target_p_mw for g in grid.get_generators()])
    scale = 1. + 0.03 * np.arange(n_rows)
    rows = [[], [2], [3], [n_line + pst], []]       # the 4th row opens the shifter
    ls = ScenarioSweepCPP(grid)
    ls.change_algorithm(OUTER)
    ls.init_from_n_powerflow = init_from_n
    ls.modify_gen_p(np.outer(np.ones(n_rows), gen_p))
    ls.modify_load_p(np.outer(scale, load_p))
    ls.modify_load_q(np.outer(np.ones(n_rows), load_q))
    lines = np.zeros((n_rows, n_line), dtype=bool)
    trafos = np.zeros((n_rows, len(grid.get_trafos())), dtype=bool)
    for i, br in enumerate(rows):
        for b in br:
            if b < n_line:
                lines[i, b] = True
            else:
                trafos[i, b - n_line] = True
    ls.set_contingency_lines(lines)
    ls.set_contingency_trafos(trafos)
    ls.compute(np.asarray(grid.get_V(), dtype=complex), MAX_IT, 1e-10)
    sw = ScenarioSweepGPU(grid, outer_loops=True, nb_iter=MAX_IT, init_from_n_powerflow=init_from_n,
                          tol=1e-10 / grid.get_sn_mva(), keep_outer_trace=True)
    sw.set_injections_from_elements(np.outer(scale, load_p), np.outer(np.ones(n_rows), load_q),
                                    np.outer(np.ones(n_rows), gen_p))
    sw.set_topology(rows)
    sw.compute(batch_size=2)
    res = _check_rows(sw, ls, grid, n_rows)
    assert any(r.phase_tap for r in res)
    assert not [t for t, _ in res[3].phase_tap if t == pst]


@pytest.mark.parametrize("mode", ["ACTIVE_POWER_CONTROL", "CURRENT_LIMITER"])
@pytest.mark.parametrize("init_from_n", [False, True])
def test_phase_control_contingency_analysis(mode, init_from_n):
    from lightsim2grid.lightsim2grid_cpp import ContingencyAnalysisCPP
    from gpusim2grid import ContingencyAnalysisGPU
    if init_from_n and not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    grid, pst = _pst(mode)
    n_line = len(grid.get_lines())
    branches = [0, 2, 3, 5, n_line + pst]           # sorted: lightsim2grid's row order
    ls = ContingencyAnalysisCPP(grid)
    for b in branches:
        ls.add_n1(b)
    ls.change_algorithm(OUTER)
    ls.init_from_n_powerflow = init_from_n
    ls.compute(np.asarray(grid.get_V(), dtype=complex), MAX_IT, 1e-10)
    ca = ContingencyAnalysisGPU(grid, outer_loops=True, nb_iter=MAX_IT, init_from_n_powerflow=init_from_n,
                                tol=1e-10 / grid.get_sn_mva(), keep_outer_trace=True)
    ca.add_contingencies_by_branch_id([[b] for b in branches])
    ca.compute(batch_size=2)
    _check_rows(ca, ls, grid, len(branches))


@pytest.mark.parametrize("mode", ["ACTIVE_POWER_CONTROL", "CURRENT_LIMITER"])
def test_phase_control_injection_sweep(mode):
    from lightsim2grid.lightsim2grid_cpp import InjectionSweepCPP
    from gpusim2grid import InjectionSweepGPU
    grid, _ = _pst(mode)
    n_rows = 6
    load_p = np.asarray(grid.get_load_target_p())
    load_q = np.array([l.target_q_mvar for l in grid.get_loads()], dtype=float)
    gen_p = np.array([g.target_p_mw for g in grid.get_generators()])
    scale = 1. + 0.04 * np.arange(n_rows)
    ls = InjectionSweepCPP(grid)
    ls.change_algorithm(OUTER)
    ls.modify_gen_p(np.outer(np.ones(n_rows), gen_p))
    ls.modify_load_p(np.outer(scale, load_p))
    ls.modify_load_q(np.outer(np.ones(n_rows), load_q))
    ls.compute(np.asarray(grid.get_V(), dtype=complex), MAX_IT, 1e-10)
    sw = InjectionSweepGPU(grid, outer_loops=True, nb_iter=MAX_IT, init_from_n_powerflow=False,
                           tol=1e-10 / grid.get_sn_mva(), keep_outer_trace=True)
    sw.set_injections_from_elements(np.outer(scale, load_p), np.outer(np.ones(n_rows), load_q),
                                    np.outer(np.ones(n_rows), gen_p))
    # fewer slots than rows: a slot's Ybus (an injection sweep never reloads it) carries the
    # next row only once the previous one's taps were undone
    sw.compute(batch_size=2)
    _check_rows(sw, ls, grid, n_rows)


def test_phase_control_current_violations_at_the_moved_tap():
    """The current check (compute_limit_violations) reads a moved shifter's block at the
    taps its row settled on, as lightsim2grid's (its row trafo blocks)"""
    from lightsim2grid.lightsim2grid_cpp import ScenarioSweepCPP
    from gpusim2grid import ScenarioSweepGPU
    grid, pst = _pst("ACTIVE_POWER_CONTROL")
    lim = np.full(len(grid.get_trafos()), np.nan)
    lim[pst] = 0.5 * grid.get_trafos()[pst].res_a1_ka   # violated on every row
    grid.set_trafo_current_limit_side1(lim)
    n_rows = 4
    load_p = np.asarray(grid.get_load_target_p())
    load_q = np.array([l.target_q_mvar for l in grid.get_loads()], dtype=float)
    gen_p = np.array([g.target_p_mw for g in grid.get_generators()])
    scale = 1. + 0.03 * np.arange(n_rows)
    ls = ScenarioSweepCPP(grid)
    ls.change_algorithm(OUTER)
    ls.compute_limit_violations = True
    ls.modify_gen_p(np.outer(np.ones(n_rows), gen_p))
    ls.modify_load_p(np.outer(scale, load_p))
    ls.modify_load_q(np.outer(np.ones(n_rows), load_q))
    ls.compute(np.asarray(grid.get_V(), dtype=complex), MAX_IT, 1e-10)
    sw = ScenarioSweepGPU(grid, outer_loops=True, nb_iter=MAX_IT, init_from_n_powerflow=False,
                          tol=1e-10 / grid.get_sn_mva(), compute_limit_violations=True)
    sw.set_injections_from_elements(np.outer(scale, load_p), np.outer(np.ones(n_rows), load_q),
                                    np.outer(np.ones(n_rows), gen_p))
    sw.compute(batch_size=2)
    res = sw.get_outer_results()
    assert all(r.phase_tap for r in res)      # every row moved it
    for i, (v, v_ls) in enumerate(zip(sw.get_violations(), ls.get_violations())):
        pick = lambda vs: [x.value for x in vs if int(x.element_id) == pst and x.element_type.name == "TRAFO"
                           and x.violation_type.name == "CURRENT"]
        got, ref = pick(v), pick(v_ls)
        assert len(got) == len(ref) == 1, (i, v, v_ls)
        assert got[0] == pytest.approx(ref[0], rel=1e-8)


@pytest.mark.parametrize("cls_name", ["ContingencyAnalysisGPU", "ScenarioSweepGPU"])
def test_phase_control_violations_n_at_the_moved_tap(cls_name):
    """get_violations_n reads a shifter the grid's outer loops moved at the tap its solve
    settled on (lightsim2grid's get_outer_trafo_admittances), as lightsim2grid's own batch
    (its PR #331): it read the grid's own tap, 0.125 kA where the solve has 0.221 kA. Then
    set_violation_increase_thresholds compares with that current: a row that leaves the
    shifter as the base case has it does not report it again."""
    from lightsim2grid.lightsim2grid_cpp import ScenarioSweepCPP
    import gpusim2grid
    from conftest import parity_tol
    grid, pst = _pst("ACTIVE_POWER_CONTROL")
    res_a1_ka = grid.get_trafos()[pst].res_a1_ka
    lim = np.full(len(grid.get_trafos()), np.nan)
    lim[pst] = 0.5 * res_a1_ka   # violated in "n" and on every row
    grid.set_trafo_current_limit_side1(lim)
    obj = getattr(gpusim2grid, cls_name)(grid, outer_loops=True, nb_iter=MAX_IT, init_from_n_powerflow=False,
                                         tol=1e-10 / grid.get_sn_mva(), compute_limit_violations=True)
    pick = lambda vs: [x.value for x in vs if int(x.element_id) == pst and x.element_type.name == "TRAFO"
                       and x.violation_type.name == "CURRENT" and x.side == 1]
    ls = ScenarioSweepCPP(grid)
    ls.change_algorithm(OUTER)
    ls.compute_limit_violations = True
    ls.modify_load_p(np.asarray(grid.get_load_target_p())[None, :])
    ls.compute(np.asarray(grid.get_V(), dtype=complex), MAX_IT, 1e-10)
    ref = pick(ls.get_violations_n())
    got = pick(obj.get_violations_n())
    assert len(got) == len(ref) == 1, (got, ref)
    assert got[0] == pytest.approx(res_a1_ka, rel=parity_tol("state"))
    assert got[0] == pytest.approx(ref[0], rel=parity_tol("state"))

    # a row equal to the base case: the shifter's current is its "n" one, not 5 % worse
    obj.set_violation_increase_thresholds(flow_prop=0.05, flow_abs=np.inf)
    if cls_name == "ContingencyAnalysisGPU":
        obj.add_contingencies_by_branch_id([[]])
    else:
        obj.set_injections_from_elements(
            np.asarray(grid.get_load_target_p())[None, :],
            np.array([l.target_q_mvar for l in grid.get_loads()], dtype=float)[None, :],
            np.array([g.target_p_mw for g in grid.get_generators()])[None, :])
    obj.compute(batch_size=1)
    assert pick(obj.get_violations()[0]) == []



# --------------------------------------------------------------------------------------
# TransformerVoltageControl: a ratio tap changer's ratio a Newton unknown (BranchControl's
# ratio column and its group's rows), the low voltage generators frozen meanwhile;
# lightsim2grid's _tap_grid (ReactiveLimits too)
# --------------------------------------------------------------------------------------
def _tvc():
    import test_outer_model_cpu as cpu
    grid = cpu._tvc_grid("T4-9-1", 12.6, 0.1, reactive_limits=True, use_initial_tap_position=True,
                         max_controlled_nominal_voltage=120.)
    assert grid.ac_pf(np.full(grid.total_bus(), 1. + 0j), MAX_IT, 1e-10).size > 0
    t = next(i for i, tr in enumerate(grid.get_trafos()) if tr.name == "T4-9-1")
    return grid, t


@pytest.mark.parametrize("init_from_n", [False, True])
def test_transformer_voltage_control_contingency_analysis(init_from_n):
    from lightsim2grid.lightsim2grid_cpp import ContingencyAnalysisCPP
    from gpusim2grid import ContingencyAnalysisGPU
    if init_from_n and not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    grid, trafo = _tvc()
    n_line = len(grid.get_lines())
    branches = [1, 2, 3, 5, n_line + trafo]          # sorted: lightsim2grid's row order
    ls = ContingencyAnalysisCPP(grid)
    for b in branches:
        ls.add_n1(b)
    ls.change_algorithm(OUTER)
    ls.init_from_n_powerflow = init_from_n
    ls.compute(np.asarray(grid.get_V(), dtype=complex), MAX_IT, 1e-10)
    ca = ContingencyAnalysisGPU(grid, outer_loops=True, nb_iter=MAX_IT, init_from_n_powerflow=init_from_n,
                                tol=1e-10 / grid.get_sn_mva(), keep_outer_trace=True)
    ca.add_contingencies_by_branch_id([[b] for b in branches])
    ca.compute(batch_size=2)
    res = _check_rows(ca, ls, grid, len(branches))
    assert any(r.ratio_tap for r in res)
    assert not [t for t, _ in res[-1].ratio_tap if t == trafo]


@pytest.mark.parametrize("init_from_n", [False, True])
def test_transformer_voltage_control_scenario_sweep(init_from_n):
    from lightsim2grid.lightsim2grid_cpp import ScenarioSweepCPP
    from gpusim2grid import ScenarioSweepGPU
    if init_from_n and not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    grid, _ = _tvc()
    n_rows, n_line = 5, len(grid.get_lines())
    load_p = np.asarray(grid.get_load_target_p())
    load_q = np.array([l.target_q_mvar for l in grid.get_loads()], dtype=float)
    gen_p = np.array([g.target_p_mw for g in grid.get_generators()])
    scale = 1. + 0.02 * np.arange(n_rows)
    rows = [[], [1], [2], [], [3]]
    ls = ScenarioSweepCPP(grid)
    ls.change_algorithm(OUTER)
    ls.init_from_n_powerflow = init_from_n
    ls.modify_gen_p(np.outer(np.ones(n_rows), gen_p))
    ls.modify_load_p(np.outer(scale, load_p))
    ls.modify_load_q(np.outer(np.ones(n_rows), load_q))
    lines = np.zeros((n_rows, n_line), dtype=bool)
    for i, br in enumerate(rows):
        lines[i, br] = True
    ls.set_contingency_lines(lines)
    ls.compute(np.asarray(grid.get_V(), dtype=complex), MAX_IT, 1e-10)
    sw = ScenarioSweepGPU(grid, outer_loops=True, nb_iter=MAX_IT, init_from_n_powerflow=init_from_n,
                          tol=1e-10 / grid.get_sn_mva(), keep_outer_trace=True)
    sw.set_injections_from_elements(np.outer(scale, load_p), np.outer(np.ones(n_rows), load_q),
                                    np.outer(np.ones(n_rows), gen_p))
    sw.set_topology(rows)
    sw.compute(batch_size=2)
    _check_rows(sw, ls, grid, n_rows)



def test_transformer_voltage_control_scenario_sweep_row_load_q():
    """TransformerVoltageControl freezes its low voltage generators at their output minus the
    bus' load Q: the row's own load_q (set_injections_from_elements), as lightsim2grid's
    batch fills the outer view's loads.target_q -- not the grid's"""
    from lightsim2grid.lightsim2grid_cpp import ScenarioSweepCPP
    from gpusim2grid import ScenarioSweepGPU
    grid, _ = _tvc()
    n_rows = 4
    load_p = np.asarray(grid.get_load_target_p())
    load_q = np.array([l.target_q_mvar for l in grid.get_loads()], dtype=float)
    gen_p = np.array([g.target_p_mw for g in grid.get_generators()])
    q_scale = 1. + 0.5 * np.arange(n_rows)
    rows_q = np.outer(q_scale, load_q)
    ls = ScenarioSweepCPP(grid)
    ls.change_algorithm(OUTER)
    ls.init_from_n_powerflow = False
    ls.modify_gen_p(np.outer(np.ones(n_rows), gen_p))
    ls.modify_load_p(np.outer(np.ones(n_rows), load_p))
    ls.modify_load_q(rows_q)
    ls.compute(np.asarray(grid.get_V(), dtype=complex), MAX_IT, 1e-10)
    sw = ScenarioSweepGPU(grid, outer_loops=True, nb_iter=MAX_IT, init_from_n_powerflow=False,
                          tol=1e-10 / grid.get_sn_mva(), keep_outer_trace=True)
    sw.set_injections_from_elements(np.outer(np.ones(n_rows), load_p), rows_q, np.outer(np.ones(n_rows), gen_p))
    sw.compute(batch_size=2)
    _check_rows(sw, ls, grid, n_rows)
    V = _V(sw, grid, n_rows)
    assert np.abs(V[-1] - V[0]).max() > 1e-4   # the rows' load Q does move the state

def test_transformer_voltage_control_releases_a_group_past_a_masked_bus(solver_atol):
    """TransformerVoltageControl freezes a remote regulator (B8 holding bus 6, a group of one)
    and releases it once the taps are settled. On a contingency islanding bus 5 (B6's entry of
    the ReactiveLimits plan, before B8's), the row's plan is the grid's without that entry
    (rl_plan_masked): the release must still find B8's entry, and bus 6 end at its set-point,
    as in lightsim2grid's single solve of the grid without the island."""
    import test_outer_model_cpu as cpu
    from gpusim2grid import ContingencyAnalysisGPU
    GEN_B8, REGULATED, V_SET, TRAFO_5_6, LINES_OF_5, BUS_B6 = 4, 6, 1.06, 2, (7, 8, 9), 5

    def make():
        grid = cpu._tvc_grid("T4-9-1", 12.6, 0.1, max_controlled_nominal_voltage=120.)
        grid.set_gen_regulated_bus(GEN_B8, REGULATED)
        grid.change_v_gen(GEN_B8, V_SET)
        grid.set_keep_vinit_at_group_controlled_buses(True)
        return grid

    grid = make()
    v0 = np.full(grid.total_bus(), 1. + 0j)
    assert grid.ac_pf(v0, MAX_IT, 1e-10).size > 0
    ref = make()
    ref.deactivate_trafo(TRAFO_5_6)
    for line in LINES_OF_5:
        ref.deactivate_powerline(line)
    ref.consider_only_main_component(False)
    V_ref = ref.ac_pf(v0, MAX_IT, 1e-10)
    assert V_ref.size > 0
    ref_trace = [str(d) for d in ref.get_algo().get_outer_loop_stats().decisions]
    assert any("TransformerVoltageControl" in d and "ROUND_TAP" in d for d in ref_trace), ref_trace
    assert abs(V_ref[REGULATED]) == pytest.approx(V_SET, abs=solver_atol)

    ca = ContingencyAnalysisGPU(grid, outer_loops=True, scheduling="continuous", nb_iter=MAX_IT, ir_n_steps=1,
                                handle_disconnected_grid=True, keep_outer_trace=True, init_from_n_powerflow=False,
                                tol=1e-10 / grid.get_sn_mva())
    ca.add_contingencies_by_branch_id([[len(grid.get_lines()) + TRAFO_5_6, *LINES_OF_5]])
    ca.compute(batch_size=1)
    msg = "\n".join(ca.get_outer_results()[0].decisions) + "\n---- lightsim2grid\n" + "\n".join(ref_trace)
    assert ca.get_row_status()[0] == CONVERGED, msg
    buses = list(np.asarray(grid.id_ac_solver_to_me(), dtype=int))
    V = ca.V_results.to_numpy().reshape(1, len(buses))[0]
    live = np.isfinite(V)
    assert not live[buses.index(BUS_B6)], msg
    assert abs(V[buses.index(REGULATED)]) == pytest.approx(V_SET, abs=solver_atol), msg
    np.testing.assert_allclose(V[live], V_ref[np.asarray(buses)][live], rtol=0., atol=solver_atol, err_msg=msg)


def test_transformer_voltage_control_injection_sweep():
    from lightsim2grid.lightsim2grid_cpp import InjectionSweepCPP
    from gpusim2grid import InjectionSweepGPU
    grid, _ = _tvc()
    n_rows = 6
    load_p = np.asarray(grid.get_load_target_p())
    load_q = np.array([l.target_q_mvar for l in grid.get_loads()], dtype=float)
    gen_p = np.array([g.target_p_mw for g in grid.get_generators()])
    scale = 1. + 0.03 * np.arange(n_rows)
    ls = InjectionSweepCPP(grid)
    ls.change_algorithm(OUTER)
    ls.modify_gen_p(np.outer(np.ones(n_rows), gen_p))
    ls.modify_load_p(np.outer(scale, load_p))
    ls.modify_load_q(np.outer(np.ones(n_rows), load_q))
    ls.compute(np.asarray(grid.get_V(), dtype=complex), MAX_IT, 1e-10)
    sw = InjectionSweepGPU(grid, outer_loops=True, nb_iter=MAX_IT, init_from_n_powerflow=False,
                           tol=1e-10 / grid.get_sn_mva(), keep_outer_trace=True)
    sw.set_injections_from_elements(np.outer(scale, load_p), np.outer(np.ones(n_rows), load_q),
                                    np.outer(np.ones(n_rows), gen_p))
    sw.compute(batch_size=2)
    res = _check_rows(sw, ls, grid, n_rows)
    assert any(r.ratio_tap for r in res)



# --------------------------------------------------------------------------------------
# ShuntVoltageControl: a shunt controller's susceptance a Newton unknown (ShuntControl), its
# bus' Ybus diagonal patched by value, then dispatched to sections
# --------------------------------------------------------------------------------------
def _shunts(bus="B9", target_kv=13.2, sections=(3, 1)):
    import test_outer_model_cpu as cpu
    grid = cpu._shunt_grid(bus, target_kv, sections)
    assert grid.ac_pf(np.full(grid.total_bus(), 1. + 0j), MAX_IT, 1e-10).size > 0
    return grid


@pytest.mark.parametrize("init_from_n", [False, True])
def test_shunt_voltage_control_contingency_analysis(init_from_n):
    from lightsim2grid.lightsim2grid_cpp import ContingencyAnalysisCPP
    from gpusim2grid import ContingencyAnalysisGPU
    if init_from_n and not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    grid = _shunts()
    branches = [0, 1, 2, 3, 5]
    ls = ContingencyAnalysisCPP(grid)
    for b in branches:
        ls.add_n1(b)
    ls.change_algorithm(OUTER)
    ls.init_from_n_powerflow = init_from_n
    ls.compute(np.asarray(grid.get_V(), dtype=complex), MAX_IT, 1e-10)
    ca = ContingencyAnalysisGPU(grid, outer_loops=True, nb_iter=MAX_IT, init_from_n_powerflow=init_from_n,
                                tol=1e-10 / grid.get_sn_mva(), keep_outer_trace=True)
    ca.add_contingencies_by_branch_id([[b] for b in branches])
    ca.compute(batch_size=2)
    res = _check_rows(ca, ls, grid, len(branches), flows=False)
    if not init_from_n:
        assert any(r.shunt_sections for r in res)


@pytest.mark.parametrize("init_from_n", [False, True])
def test_shunt_voltage_control_scenario_sweep(init_from_n):
    from lightsim2grid.lightsim2grid_cpp import ScenarioSweepCPP
    from gpusim2grid import ScenarioSweepGPU
    if init_from_n and not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    grid = _shunts()
    n_rows, n_line = 4, len(grid.get_lines())
    load_p = np.asarray(grid.get_load_target_p())
    load_q = np.array([l.target_q_mvar for l in grid.get_loads()], dtype=float)
    gen_p = np.array([g.target_p_mw for g in grid.get_generators()])
    scale = 1. + 0.03 * np.arange(n_rows)
    rows = [[], [1], [], [2]]
    ls = ScenarioSweepCPP(grid)
    ls.change_algorithm(OUTER)
    ls.init_from_n_powerflow = init_from_n
    ls.modify_gen_p(np.outer(np.ones(n_rows), gen_p))
    ls.modify_load_p(np.outer(scale, load_p))
    ls.modify_load_q(np.outer(np.ones(n_rows), load_q))
    lines = np.zeros((n_rows, n_line), dtype=bool)
    for i, br in enumerate(rows):
        lines[i, br] = True
    ls.set_contingency_lines(lines)
    ls.compute(np.asarray(grid.get_V(), dtype=complex), MAX_IT, 1e-10)
    sw = ScenarioSweepGPU(grid, outer_loops=True, nb_iter=MAX_IT, init_from_n_powerflow=init_from_n,
                          tol=1e-10 / grid.get_sn_mva(), keep_outer_trace=True)
    sw.set_injections_from_elements(np.outer(scale, load_p), np.outer(np.ones(n_rows), load_q),
                                    np.outer(np.ones(n_rows), gen_p))
    sw.set_topology(rows)
    sw.compute(batch_size=2)
    _check_rows(sw, ls, grid, n_rows, flows=False)


def test_shunt_voltage_control_injection_sweep():
    from lightsim2grid.lightsim2grid_cpp import InjectionSweepCPP
    from gpusim2grid import InjectionSweepGPU
    grid = _shunts()
    n_rows = 6
    load_p = np.asarray(grid.get_load_target_p())
    load_q = np.array([l.target_q_mvar for l in grid.get_loads()], dtype=float)
    gen_p = np.array([g.target_p_mw for g in grid.get_generators()])
    scale = 1. + 0.03 * np.arange(n_rows)
    ls = InjectionSweepCPP(grid)
    ls.change_algorithm(OUTER)
    ls.modify_gen_p(np.outer(np.ones(n_rows), gen_p))
    ls.modify_load_p(np.outer(scale, load_p))
    ls.modify_load_q(np.outer(np.ones(n_rows), load_q))
    ls.compute(np.asarray(grid.get_V(), dtype=complex), MAX_IT, 1e-10)
    sw = InjectionSweepGPU(grid, outer_loops=True, nb_iter=MAX_IT, init_from_n_powerflow=False,
                           tol=1e-10 / grid.get_sn_mva(), keep_outer_trace=True)
    sw.set_injections_from_elements(np.outer(scale, load_p), np.outer(np.ones(n_rows), load_q),
                                    np.outer(np.ones(n_rows), gen_p))
    # fewer slots than rows: a slot's Ybus diagonal back to the grid's between two rows
    sw.compute(batch_size=2)
    res = _check_rows(sw, ls, grid, n_rows, flows=False)
    assert any(r.shunt_sections for r in res)


def test_all_seven_loops_together():
    """the four default loops, PhaseControl, TransformerVoltageControl and ShuntVoltageControl
    on one grid (a phase shifter, a ratio tap changer and two regulating shunts), OpenLoadFlow's
    order, against lightsim2grid's contingency analysis"""
    import sys, os
    import lightsim2grid
    sys.path.insert(0, os.path.join(os.path.dirname(lightsim2grid.__file__), "tests"))
    import pandas as pd
    import test_shunt_voltage_control as S
    import test_phase_control as P
    from lightsim2grid.algorithm import PhaseControl, TransformerVoltageControl, ShuntVoltageControl
    from lightsim2grid.lightsim2grid_cpp import ContingencyAnalysisCPP
    from gpusim2grid import ContingencyAnalysisGPU
    net = S._net("B9", 13.2, (3, 1), with_trafo_control=False)
    ptc = pd.DataFrame.from_records(
        index="id", columns=["id", "target_deadband", "regulation_mode", "low_tap", "tap", "regulating", "regulated_side"],
        data=[(P.PST, 0., "ACTIVE_POWER_CONTROL", -10, 0, False, "ONE")])
    steps = pd.DataFrame.from_records(index="id", columns=["id", "b", "g", "r", "x", "rho", "alpha"],
                                      data=[(P.PST, 0., 0., 0., 0.5 * a, 1., float(a)) for a in range(-10, 11)])
    net.create_phase_tap_changers(ptc, steps)
    net.update_phase_tap_changers(id=P.PST, regulation_value=45., regulating=True)
    rtc = pd.DataFrame.from_records(
        index="id", columns=["id", "target_deadband", "target_v", "oltc", "low_tap", "tap", "regulating", "regulated_side"],
        data=[("T4-7-1", 0.1, 12.0, True, 0, 10, False, "TWO")])
    rsteps = pd.DataFrame.from_records(index="id", columns=["id", "b", "g", "r", "x", "rho"],
                                       data=[("T4-7-1", 0., 0., 0., 0., 0.9 + 0.01 * k) for k in range(21)])
    net.create_ratio_tap_changers(rtc, rsteps)
    net.update_ratio_tap_changers(id="T4-7-1", regulating=True)
    grid = S._grid(net)
    for loop in (PhaseControl(), TransformerVoltageControl(), ShuntVoltageControl()):
        grid.add_outer_loop(loop)
    grid.change_algorithm(OUTER)
    assert grid.ac_pf(np.full(grid.total_bus(), 1. + 0j), MAX_IT, 1e-10).size > 0
    names = [l.name() for l in grid.get_outer_loops()]
    assert len(names) == 7, names
    assert names[-3:] == ["PhaseControl", "TransformerVoltageControl", "ShuntVoltageControl"], names
    branches = [0, 1, 2, 3]
    ls = ContingencyAnalysisCPP(grid)
    for b in branches:
        ls.add_n1(b)
    ls.change_algorithm(OUTER)
    ls.compute(np.asarray(grid.get_V(), dtype=complex), MAX_IT, 1e-10)
    ca = ContingencyAnalysisGPU(grid, outer_loops=True, nb_iter=MAX_IT, init_from_n_powerflow=False,
                                tol=1e-10 / grid.get_sn_mva(), keep_outer_trace=True)
    ca.add_contingencies_by_branch_id([[b] for b in branches])
    ca.compute(batch_size=2)
    res = _check_rows(ca, ls, grid, len(branches))
    loops_acting = {d.split(" #")[0] for r in res for d in r.decisions if "not taken" not in d}
    assert {"PhaseControl", "TransformerVoltageControl", "ShuntVoltageControl"} <= loops_acting, loops_acting


def _parallel_ratio_group(target_kv, side2_tap=10):
    """IEEE 14 with a second transformer in parallel with T4-9-1, both with a ratio tap changer
    regulating bus 9: one ratio group of two members, whose blocks patch the same Ybus
    coefficients"""
    import sys, os, warnings
    import pandas as pd
    import pypowsybl as pp
    import lightsim2grid
    sys.path.insert(0, os.path.join(os.path.dirname(lightsim2grid.__file__), "tests"))
    import test_transformer_voltage_control as T
    from lightsim2grid.algorithm import TransformerVoltageControl
    net = pp.network.create_ieee14()
    t = net.get_2_windings_transformers(all_attributes=True).loc["T4-9-1"]
    net.create_2_windings_transformers(pd.DataFrame.from_records(
        index="id", columns=["id", "voltage_level1_id", "bus1_id", "voltage_level2_id", "bus2_id",
                             "rated_u1", "rated_u2", "r", "x", "g", "b"],
        data=[("T4-9-2", t.voltage_level1_id, "B4", t.voltage_level2_id, "B9", t.rated_u1, t.rated_u2,
               t.r * 1.3, t.x * 1.3, t.g, t.b)]))
    for name, tap in (("T4-9-1", 10), ("T4-9-2", side2_tap)):
        net.create_ratio_tap_changers(
            pd.DataFrame.from_records(index="id", columns=["id", "target_deadband", "target_v", "oltc", "low_tap",
                                                           "tap", "regulating", "regulated_side"],
                                      data=[(name, 0.1, target_kv, True, 0, tap, False, "TWO")]),
            pd.DataFrame.from_records(index="id", columns=["id", "b", "g", "r", "x", "rho"],
                                      data=[(name, 0., 0., 0., 0., 0.9 + 0.01 * k) for k in range(21)]))
        net.update_ratio_tap_changers(id=name, regulating=True)
    grid = T._grid(net)
    grid.clear_outer_loops()
    grid.add_outer_loop(TransformerVoltageControl())
    grid.change_algorithm(OUTER)
    assert grid.ac_pf(np.full(grid.total_bus(), 1. + 0j), MAX_IT, 1e-10).size > 0
    return grid


@pytest.mark.parametrize("target_kv, side2_tap", [(12.6, 12), (12.3, 10)])
def test_transformer_voltage_control_parallel_group(target_kv, side2_tap):
    """two parallel transformers of one group: the slot's Ybus patched once per transformer,
    in order (one thread per slot), not by racing threads"""
    from lightsim2grid.lightsim2grid_cpp import ContingencyAnalysisCPP
    from gpusim2grid import ContingencyAnalysisGPU
    grid = _parallel_ratio_group(target_kv, side2_tap)
    branches = [0, 1, 2, 3]
    ls = ContingencyAnalysisCPP(grid)
    for b in branches:
        ls.add_n1(b)
    ls.change_algorithm(OUTER)
    ls.compute(np.asarray(grid.get_V(), dtype=complex), MAX_IT, 1e-10)
    ca = ContingencyAnalysisGPU(grid, outer_loops=True, nb_iter=MAX_IT, init_from_n_powerflow=False,
                                tol=1e-10 / grid.get_sn_mva(), keep_outer_trace=True)
    ca.add_contingencies_by_branch_id([[b] for b in branches])
    ca.compute(batch_size=2)
    res = _check_rows(ca, ls, grid, len(branches))
    assert any(len(r.ratio_tap) == 2 for r in res)


@pytest.mark.parametrize("init_from_n", [False, True])
def test_contingency_analysis_redistribute_slack(init_from_n):
    """redistribute_slack with the outer loops: the DistributedSlack loop shares what a
    contingency loses before its first solve -- the island it cuts off (the load on bus 14), the
    generator or the load it trips -- from the targets in force (a resumed row's lost generator
    at the "n" solve's moved target), as lightsim2grid's batch. The generator islanded on bus 8
    produces nothing at the grid's target (it loses what the "n" solve moved it by, with
    init_from_n) and a line outage loses no injection: nothing to share there"""
    from lightsim2grid.lightsim2grid_cpp import ContingencyAnalysisCPP
    from gpusim2grid import ContingencyAnalysisGPU
    if init_from_n and not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    grid = _case14()
    n_line = len(grid.get_lines())
    leaf_trafo = [n_line + el.id for el in grid.get_trafos() if 7 in (el.bus1_id, el.bus2_id)]
    leaf_lines = [el.id for el in grid.get_lines() if 13 in (el.bus1_id, el.bus2_id)]
    gen_40mw = [el.id for el in grid.get_generators() if el.target_p_mw > 0. and not el.is_slack]
    assert len(gen_40mw) == 1
    gen_bus8 = [el.id for el in grid.get_generators() if el.bus_id == 7]
    assert len(gen_bus8) == 1
    ctgs = [(leaf_trafo, [], [], []), (leaf_lines, [], [], []), ([], [], [], gen_40mw), ([], [], [3], []),
            ([0], [], [], [])]
    loses_p = [init_from_n, True, True, True, False]
    batch = ContingencyAnalysisCPP(grid)
    batch.change_algorithm(OUTER)
    batch.init_from_n_powerflow = init_from_n
    batch.handle_disconnected_grid = True
    batch.redistribute_slack = True
    for branches, shunts, loads, gens in ctgs:
        batch.add_contingency(branches, shunts, loads, gens)
    batch.compute(_v_batch(grid, init_from_n), MAX_IT, TOL_MVA)
    ca = ContingencyAnalysisGPU(grid, outer_loops=True, nb_iter=MAX_IT, keep_outer_trace=True,
                                handle_disconnected_grid=True, init_from_n_powerflow=init_from_n,
                                redistribute_slack=True, tol=TOL_MVA / grid.get_sn_mva())
    ca.add_contingencies(ctgs)
    ca.compute(batch_size=2)
    n_ctg, n_bus = len(ctgs), grid.get_Ybus_solver().shape[0]
    V = ca.V_results.to_numpy().reshape(n_ctg, n_bus)
    buses = np.asarray(grid.id_ac_solver_to_me(), dtype=int)
    # lightsim2grid orders its contingencies; my_contingencies' tuples grew with it (6 lists,
    # 10 in 1.3.1): pad each contingency to the length this version returns
    conts = batch.my_contingencies()
    n_lists = len(conts[0])
    key = lambda c: tuple(tuple(sorted(int(e) for e in el)) for el in (tuple(c) + ((),) * n_lists)[:n_lists])
    row_ls = {key(c): k for k, c in enumerate(conts)}
    V_ls = np.asarray(batch.get_voltages())[:, buses]
    conv = np.asarray(batch.converged_mask(), dtype=bool)
    status = np.asarray(ca.get_row_status())
    res, res_ls = ca.get_outer_results(), batch.get_outer_results()
    for i, ctg in enumerate(ctgs):
        k = row_ls[key(ctg)]
        msg = f"contingency {ctg}: " + "\n".join(res[i].decisions)
        assert any("SHARE_LOST_P" in d for d in res[i].decisions) == loses_p[i], msg
        # shared before the first solve: at outer iteration #0
        assert all(d.startswith("DistributedSlack #0 ") for d in res[i].decisions if "SHARE_LOST_P" in d), msg
        if i == 0 and not init_from_n:
            # the generator islanded on bus 8 takes no share (resumed, it keeps the "n" target)
            assert gen_bus8[0] not in dict(res[i].gen_target_p), msg
        assert (status[i] == CONVERGED) == bool(conv[k]), msg
        assert res[i].nb_outer_iterations == res_ls[k].nb_outer_iterations, msg
        if conv[k]:
            fin = np.isfinite(V[i])
            np.testing.assert_allclose(V[i][fin], V_ls[k][fin], rtol=0., atol=1e-8, err_msg=msg)


@pytest.mark.parametrize("init_from_n", [False, True])
def test_scenario_sweep_redistribute_slack(init_from_n):
    """ScenarioSweepGPU's redistribute_slack with the outer loops, against lightsim2grid's
    ScenarioSweep: what a row loses -- its own load change, the load it islands on bus 14, the
    generator it disconnects -- shared by its DistributedSlack loop before its first solve"""
    from lightsim2grid.lightsim2grid_cpp import ScenarioSweepCPP
    from gpusim2grid import ScenarioSweepGPU
    if init_from_n and not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    grid = _case14()
    n_rows = 4
    rows = _rows(grid, n_rows=n_rows, trips=False)
    # row 0 raises its loads by 5 %, the others keep the grid's
    rows["load_p"][1:] = rows["load_p"][0]
    rows["load_p"][0] *= 1.05
    leaf_lines = [el.id for el in grid.get_lines() if 13 in (el.bus1_id, el.bus2_id)]
    rows["lines"] = [[], leaf_lines, [], [0]]
    gen_off = np.zeros((n_rows, len(grid.get_generators())), dtype=bool)
    gen_off[2, [el.id for el in grid.get_generators() if el.target_p_mw > 0. and not el.is_slack]] = True
    loses_p = [True, True, True, False]

    batch = ScenarioSweepCPP(grid)
    batch.change_algorithm(OUTER)
    batch.init_from_n_powerflow = init_from_n
    batch.handle_disconnected_grid = True
    batch.redistribute_slack = True
    batch.modify_gen_p(rows["gen_p"])
    batch.modify_load_p(rows["load_p"])
    batch.modify_load_q(rows["load_q"])
    mask = np.zeros((n_rows, len(grid.get_lines())), dtype=bool)
    for i, lines in enumerate(rows["lines"]):
        mask[i, lines] = True
    batch.set_contingency_lines(mask)
    batch.set_contingency_gens(gen_off)
    batch.compute(_v_batch(grid, init_from_n), MAX_IT, TOL_MVA)

    sw = ScenarioSweepGPU(grid, outer_loops=True, nb_iter=MAX_IT, init_from_n_powerflow=init_from_n,
                          keep_outer_trace=True, handle_disconnected_grid=True, redistribute_slack=True,
                          tol=TOL_MVA / grid.get_sn_mva())
    sw.set_injections_from_elements(rows["load_p"], rows["load_q"], rows["gen_p"])
    sw.set_topology(rows["lines"])
    sw.set_contingency_gens(gen_off)
    sw.compute(batch_size=2)
    V = _V(sw, grid, n_rows)
    buses = np.asarray(grid.id_ac_solver_to_me(), dtype=int)
    V_ls = np.asarray(batch.get_voltages())[:, buses]
    conv = np.asarray(batch.converged_mask(), dtype=bool)
    status = np.asarray(sw.get_row_status())
    res, res_ls = sw.get_outer_results(), batch.get_outer_results()
    for i in range(n_rows):
        msg = f"row {i}: " + "\n".join(res[i].decisions)
        assert any("SHARE_LOST_P" in d for d in res[i].decisions) == loses_p[i], msg
        # shared before the first solve: at outer iteration #0
        assert all(d.startswith("DistributedSlack #0 ") for d in res[i].decisions if "SHARE_LOST_P" in d), msg
        assert (status[i] == CONVERGED) == bool(conv[i]), msg
        assert res[i].nb_outer_iterations == res_ls[i].nb_outer_iterations, msg
        if conv[i]:
            fin = np.isfinite(V[i])
            np.testing.assert_allclose(V[i][fin], V_ls[i][fin], rtol=0., atol=1e-8, err_msg=msg)


# --------------------------------------------------------------------------------------
# NROuterDist_*: the loops around a distributed-slack Newton (the slack shared in the
# Newton by per-slot weights, DistributedSlack capping and parking the units it pushes
# past a limit), against lightsim2grid's own batches of the same algorithm
# --------------------------------------------------------------------------------------
DIST = "NROuterDist_KLU"


def _case14_dist(**kwargs):
    from test_outer_model_cpu import _case14_dist as make
    grid = make(**kwargs)
    assert grid.ac_pf(np.full(grid.total_bus(), 1.04 + 0j), MAX_IT, TOL_MVA).size > 0
    return grid


def _compare_moved_targets(res, res_ls, conv, n_rows, atol_mw):
    for i in range(n_rows):
        if not conv[i]:
            continue
        moved, moved_ls = dict(res[i].gen_target_p), dict(res_ls[i].gen_target_p)
        assert moved.keys() == moved_ls.keys(), f"row {i}"
        for g in moved:
            assert moved[g] == pytest.approx(moved_ls[g], abs=atol_mw), f"row {i}, generator {g}"


@pytest.mark.parametrize("init_from_n", [False, True])
@pytest.mark.parametrize("batch_size", [1, 3, N_ROWS])
def test_dist_scenario_sweep_matches_lightsim2grid(init_from_n, batch_size, solver_atol):
    """rows with more load and a line open, against lightsim2grid's ScenarioSweep of the same
    algorithm: statuses, outer iterations, V and moved targets; every row parks the capped
    unit -- by a check from the grid's targets, already at the start when resuming from the
    "n" solve (which parked it)"""
    from test_outer_model_cpu import CAPPED_GEN, CAPPED_MAX_P
    if init_from_n and not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    grid = _case14_dist()
    rows = _rows(grid)
    ls = _lightsim2grid(grid, rows, algo=DIST, init_from_n=init_from_n)
    sw = _gpu(grid, rows, batch_size, init_from_n_powerflow=init_from_n, keep_outer_trace=True)
    res, res_ls = sw.get_outer_results(), ls.get_outer_results()
    assert np.asarray(ls.converged_mask(), dtype=bool).all()
    for i, r in enumerate(res):
        parked_by_a_check = any(" PARK, element %d," % CAPPED_GEN in d for d in r.decisions)
        assert parked_by_a_check != init_from_n, f"row {i}: " + "\n".join(r.decisions)
        assert dict(r.gen_target_p)[CAPPED_GEN] == pytest.approx(CAPPED_MAX_P, abs=solver_atol * grid.get_sn_mva())
    _compare_with_batch(_V(sw, grid, N_ROWS), np.asarray(sw.get_row_status()), res, ls, grid, N_ROWS,
                        atol=solver_atol)
    _compare_moved_targets(res, res_ls, np.asarray(ls.converged_mask(), dtype=bool), N_ROWS,
                           solver_atol * grid.get_sn_mva())


@pytest.mark.parametrize("init_from_n", [False, True])
def test_dist_contingency_analysis_matches_lightsim2grid(init_from_n, solver_atol):
    """every branch tripped in turn, handle_disconnected_grid, against lightsim2grid's
    ContingencyAnalysis of the same algorithm; a unit a row masks takes no share: it keeps the
    target the row started from (the grid's, or the "n" solve's when resuming from it)"""
    from lightsim2grid.lightsim2grid_cpp import ContingencyAnalysisCPP
    from gpusim2grid import ContingencyAnalysisGPU
    if init_from_n and not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    grid = _case14_dist()
    n_br = len(grid.get_lines()) + len(grid.get_trafos())
    batch = ContingencyAnalysisCPP(grid)
    batch.change_algorithm(DIST)
    batch.init_from_n_powerflow = init_from_n
    batch.handle_disconnected_grid = True
    batch.add_all_n1()
    batch.compute(_v_batch(grid, init_from_n), MAX_IT, TOL_MVA)
    ca = ContingencyAnalysisGPU(grid, outer_loops=True, nb_iter=MAX_IT, keep_outer_trace=True,
                                handle_disconnected_grid=True, init_from_n_powerflow=init_from_n,
                                tol=TOL_MVA / grid.get_sn_mva())
    ca.add_contingencies_by_branch_id([[i] for i in range(n_br)])
    ca.compute(batch_size=4)
    n_bus = grid.get_Ybus_solver().shape[0]
    V = ca.V_results.to_numpy().reshape(n_br, n_bus)
    buses = np.asarray(grid.id_ac_solver_to_me(), dtype=int)
    V_ls = np.asarray(batch.get_voltages())[:, buses]
    status = np.asarray(ca.get_row_status())
    conv = np.asarray(batch.converged_mask(), dtype=bool)
    res, res_ls = ca.get_outer_results(), batch.get_outer_results()
    for i in range(n_br):
        msg = f"branch {i}: " + "\n".join(res[i].decisions)
        assert (status[i] == CONVERGED) == bool(conv[i]), msg
        assert int(res[i].status) == int(res_ls[i].status), msg
        assert res[i].nb_outer_iterations == res_ls[i].nb_outer_iterations, msg
        if conv[i]:
            fin = np.isfinite(V[i])
            np.testing.assert_allclose(V[i][fin], V_ls[i][fin], rtol=0., atol=solver_atol, err_msg=msg)
    _compare_moved_targets(res, res_ls, conv, n_br, solver_atol * grid.get_sn_mva())
    # the masked units
    to_solver = np.asarray(grid.id_me_to_ac_solver(), dtype=int)
    gens = grid.get_generators()
    start = (np.asarray(grid.get_gen_res()[0], dtype=float) if init_from_n
             else np.array([g.target_p_mw for g in gens], dtype=float))
    n_masked = 0
    for i in range(n_br):
        if status[i] != CONVERGED:
            continue
        moved = dict(res[i].gen_target_p)
        for g, gen in enumerate(gens):
            if np.isfinite(V[i][to_solver[gen.bus_id]]):
                continue
            n_masked += 1
            assert moved.get(g, gen.target_p_mw) == pytest.approx(start[g], abs=solver_atol * grid.get_sn_mva()), \
                f"branch {i}, generator {g}: {moved}"
    assert n_masked > 0


@pytest.mark.parametrize("init_from_n", [False, True])
def test_dist_resolve_may_converge_without_a_step(init_from_n, solver_atol):
    """a loose tolerance (OpenLoadFlow's default is 1e-4 pu): after DistributedSlack moved the
    units' targets, lightsim2grid's Newton recalibrates slack_absorbed and checks before its
    first step, so a re-solve often converges in none. The GPU must stop there too: one more
    step changes V by about the tolerance, and the loops then decide on another state (other
    outer iteration counts, a row cycling until max_outer_iterations)"""
    from lightsim2grid.lightsim2grid_cpp import ContingencyAnalysisCPP
    from gpusim2grid import ContingencyAnalysisGPU
    if init_from_n and not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    tol_mva = 0.1
    grid = _case14_dist()
    if init_from_n:
        # lightsim2grid's batch resumes from its own "n" solve, from the start it is given at
        # the batch's tolerance: the grid's must be that one (at a loose tolerance, where a
        # solve stops depends on it)
        assert grid.ac_pf(_v_batch(grid, True), MAX_IT, tol_mva).size > 0
    n_br = len(grid.get_lines()) + len(grid.get_trafos())
    batch = ContingencyAnalysisCPP(grid)
    batch.change_algorithm(DIST)
    batch.init_from_n_powerflow = init_from_n
    batch.handle_disconnected_grid = True
    batch.add_all_n1()
    batch.compute(_v_batch(grid, init_from_n), MAX_IT, tol_mva)
    ca = ContingencyAnalysisGPU(grid, outer_loops=True, nb_iter=MAX_IT, keep_outer_trace=True,
                                handle_disconnected_grid=True, init_from_n_powerflow=init_from_n,
                                tol=tol_mva / grid.get_sn_mva(), tol_base=tol_mva / grid.get_sn_mva())
    ca.add_contingencies_by_branch_id([[i] for i in range(n_br)])
    ca.compute(batch_size=4)
    n_bus = grid.get_Ybus_solver().shape[0]
    V = ca.V_results.to_numpy().reshape(n_br, n_bus)
    V_ls = np.asarray(batch.get_voltages())[:, np.asarray(grid.id_ac_solver_to_me(), dtype=int)]
    status = np.asarray(ca.get_row_status())
    conv = np.asarray(batch.converged_mask(), dtype=bool)
    res, res_ls = ca.get_outer_results(), batch.get_outer_results()
    for i in range(n_br):
        msg = f"branch {i}: " + "\n".join(res[i].decisions)
        assert (status[i] == CONVERGED) == bool(conv[i]), msg
        assert res[i].nb_outer_iterations == res_ls[i].nb_outer_iterations, msg
        assert res[i].nb_nr_iterations == res_ls[i].nb_nr_iterations, msg
        if conv[i]:
            fin = np.isfinite(V[i])
            np.testing.assert_allclose(V[i][fin], V_ls[i][fin], rtol=0., atol=solver_atol, err_msg=msg)


@pytest.mark.parametrize("init_from_n", [False, True])
def test_dist_injection_sweep_matches_lightsim2grid(init_from_n, solver_atol):
    """rows with more load, DistributedSlack the only loop, against lightsim2grid's
    InjectionSweep of the same algorithm: statuses, outer iterations, V and moved targets"""
    from lightsim2grid.lightsim2grid_cpp import InjectionSweepCPP
    from gpusim2grid import InjectionSweepGPU
    if init_from_n and not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    grid = _case14_dist(only_ds=True)
    rows = _rows(grid, trips=False)
    batch = InjectionSweepCPP(grid)
    batch.change_algorithm(DIST)
    batch.init_from_n_powerflow = init_from_n
    batch.modify_gen_p(rows["gen_p"])
    batch.modify_load_p(rows["load_p"])
    batch.modify_load_q(rows["load_q"])
    batch.compute(_v_batch(grid, init_from_n), MAX_IT, TOL_MVA)
    sw = InjectionSweepGPU(grid, outer_loops=True, nb_iter=MAX_IT, keep_outer_trace=True,
                           init_from_n_powerflow=init_from_n, tol=TOL_MVA / grid.get_sn_mva())
    sw.set_injections_from_elements(rows["load_p"], rows["load_q"], rows["gen_p"])
    sw.compute(batch_size=3)
    n_bus = grid.get_Ybus_solver().shape[0]
    res, res_ls = sw.get_outer_results(), batch.get_outer_results()
    _compare_with_batch(sw.V_results.to_numpy().reshape(N_ROWS, n_bus), np.asarray(sw.get_row_status()),
                        res, batch, grid, N_ROWS, atol=solver_atol)
    _compare_moved_targets(res, res_ls, np.asarray(batch.converged_mask(), dtype=bool), N_ROWS,
                           solver_atol * grid.get_sn_mva())


def _feeder():
    """lightsim2grid's TestDistLostPowerParksTheUnitsItSaturates: buses 0-1-2-3 in a line, the
    load at 3; units A (70 MW) and C (20 MW, at most 25) at bus 1, B (80 MW) at bus 2, the
    external grid at bus 0; DistributedSlack and ReactiveLimits (which reserves the buses a
    generator contingency may leave without a regulator; the units' reactive range is ample)"""
    import pandapower as pp
    from lightsim2grid.network import init_from_pandapower
    from lightsim2grid.algorithm import DistributedSlack, ReactiveLimits
    net = pp.create_empty_network()
    buses = [pp.create_bus(net, vn_kv=138.) for _ in range(4)]
    for i in range(3):
        pp.create_line(net, buses[i], buses[i + 1], length_km=40., std_type="149-AL1/24-ST1A 110.0")
    pp.create_ext_grid(net, buses[0], vm_pu=1.02)
    pp.create_gen(net, buses[1], p_mw=70., vm_pu=1.01)
    pp.create_gen(net, buses[1], p_mw=20., vm_pu=1.01)
    pp.create_gen(net, buses[2], p_mw=80., vm_pu=1.01)
    pp.create_load(net, buses[3], p_mw=170., q_mvar=20.)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        grid = init_from_pandapower(net)
    nb_gen = len(grid.get_generators())
    max_p = np.full(nb_gen, 300.)
    max_p[1] = 25.
    grid.set_gen_p_limits(np.zeros(nb_gen), max_p)
    grid.set_gen_can_participate_slack([True] * nb_gen, np.full(nb_gen, 300.))
    grid.clear_outer_loops()
    grid.add_outer_loop(DistributedSlack())
    grid.add_outer_loop(ReactiveLimits())
    grid.change_algorithm(DIST)
    assert grid.ac_pf(np.full(grid.total_bus(), 1.02 + 0j), MAX_IT, TOL_MVA).size > 0
    return grid


@pytest.mark.skipif(not getattr(_cpp, "have_ls2g_outer_resume", False),
                    reason="lightsim2grid without its loops' state accessors")
def test_dist_lost_power_parks_the_units_it_saturates(solver_atol):
    """a generator contingency with redistribute_slack: the unit the share of the lost power puts
    at its bound starts the row parked, so the row needs no outer iteration (lightsim2grid's
    batch, the same)"""
    from lightsim2grid.lightsim2grid_cpp import ContingencyAnalysisCPP
    from gpusim2grid import ScenarioSweepGPU
    grid = _feeder()
    UNIT_B, UNIT_C = 2, 1
    v0 = np.full(grid.total_bus(), 1.02 + 0j)
    ca = ContingencyAnalysisCPP(grid)
    ca.handle_disconnected_grid = True
    ca.init_from_n_powerflow = True
    ca.redistribute_slack = True
    ca.add_contingency_gen([UNIT_B])
    ca.change_algorithm(DIST)
    ca.compute(v0, MAX_IT, TOL_MVA)
    res_ls = ca.get_outer_results()[0]
    assert res_ls.converged and res_ls.nb_outer_iterations == 0

    gen_p = np.array([g.target_p_mw for g in grid.get_generators()])
    load_p = np.asarray(grid.get_load_target_p(), dtype=float)
    load_q = np.array([l.target_q_mvar for l in grid.get_loads()], dtype=float)
    sw = ScenarioSweepGPU(grid, outer_loops=True, nb_iter=MAX_IT, init_from_n_powerflow=True,
                          redistribute_slack=True, handle_disconnected_grid=True, keep_outer_trace=True,
                          tol=TOL_MVA / grid.get_sn_mva())
    sw.set_injections_from_elements(load_p[None, :], load_q[None, :], gen_p[None, :])
    mask = np.zeros((1, len(gen_p)), dtype=bool)
    mask[0, UNIT_B] = True
    sw.set_contingency_gens(mask)
    sw.compute(batch_size=1)
    res = sw.get_outer_results()[0]
    msg = "\n".join(res.decisions)
    assert sw.get_row_status()[0] == CONVERGED, msg
    assert res.nb_outer_iterations == 0, msg
    assert dict(res.gen_target_p)[UNIT_C] == pytest.approx(25., abs=solver_atol * grid.get_sn_mva()), msg
    # parked by the share before the first solve, never by a check
    assert any("SHARE_LOST_P" in d for d in res.decisions), msg
    assert not any(" PARK, element %d," % UNIT_C in d for d in res.decisions), msg
    buses = np.asarray(grid.id_ac_solver_to_me(), dtype=int)
    V_ls = np.asarray(ca.get_voltages())[0, buses]
    np.testing.assert_allclose(_V(sw, grid, 1)[0], V_ls, rtol=0., atol=solver_atol, err_msg=msg)


def test_islanded_group_controller_others_held_frees_the_bus(solver_atol):
    """lightsim2grid 1f975882: a shared voltage control whose contingency islands one
    controller, the live one held at its reactive limit by ReactiveLimits: the islanded one is
    gone (never the group's reference, pinned at 0), the regulated bus is free, as in a single
    solve of the grid without the island"""
    import pandapower.networks as pn
    from lightsim2grid.network import init_from_pandapower
    from lightsim2grid.algorithm import ReactiveLimits
    from gpusim2grid import ContingencyAnalysisGPU
    REGULATED, CONTROLLERS, LEAF, TARGET = 8, (5, 7), 7, 1.05
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        grid = init_from_pandapower(pn.case14())
    for el in grid.get_generators():
        if el.bus_id in CONTROLLERS:
            grid.set_gen_regulated_bus(el.id, REGULATED)
            grid.change_v_gen(el.id, TARGET)
    grid.set_keep_vinit_at_group_controlled_buses(True)
    grid.clear_outer_loops()
    grid.add_outer_loop(ReactiveLimits())
    grid.change_algorithm(OUTER)
    v0 = np.full(grid.total_bus(), 1. + 0j)
    assert grid.ac_pf(v0, MAX_IT, TOL_MVA).size > 0
    trafo = [t.id for t in grid.get_trafos() if LEAF in (t.bus1_id, t.bus2_id)][0]
    ref = grid.copy()
    ref.deactivate_trafo(trafo)
    ref.consider_only_main_component(False)
    V_ref = ref.ac_pf(v0, MAX_IT, TOL_MVA)
    assert V_ref.size > 0
    live = [el for el in ref.get_generators() if el.bus_id == CONTROLLERS[0]][0]
    assert ref.get_gen_res()[1][live.id] == pytest.approx(live.max_q_mvar, abs=1e-6)  # the case at hand
    assert abs(V_ref[REGULATED]) < TARGET - 1e-3

    n_line = len(grid.get_lines())
    ca = ContingencyAnalysisGPU(grid, outer_loops=True, scheduling="continuous", nb_iter=MAX_IT, ir_n_steps=1,
                                handle_disconnected_grid=True, keep_outer_trace=True, init_from_n_powerflow=False,
                                tol=TOL_MVA / grid.get_sn_mva())
    ca.add_contingencies_by_branch_id([[n_line + trafo]])
    ca.compute(batch_size=1)
    msg = "\n".join(ca.get_outer_results()[0].decisions)
    assert ca.get_row_status()[0] == CONVERGED, msg
    buses = np.asarray(grid.id_ac_solver_to_me(), dtype=int)
    V = ca.V_results.to_numpy().reshape(1, buses.shape[0])[0]
    live_bus = np.isfinite(V)
    assert not live_bus[list(buses).index(LEAF)], msg
    np.testing.assert_allclose(V[live_bus], V_ref[buses][live_bus], rtol=0., atol=solver_atol, err_msg=msg)


def test_redistribute_slack_a_unit_at_its_bound_stays_there():
    """lightsim2grid 6a67eca1: a lost generator, a unit its share sends to max_p, the losses
    then dropping: sharing the cumulative mismatch from the row's own targets, the unit stays
    at its bound and the row is lightsim2grid's batch"""
    import pandapower.networks as pn
    from lightsim2grid.network import init_from_pandapower
    from lightsim2grid.lightsim2grid_cpp import ContingencyAnalysisCPP
    from lightsim2grid.algorithm import DistributedSlack, ReactiveLimits
    from gpusim2grid import ContingencyAnalysisGPU
    if not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    TRIPPED, CAPPED, HEADROOM = 0, 2, 2.

    def make(cap):
        net = pn.case14()
        net.gen["min_q_mvar"] = -1e4     # ReactiveLimits only reserves the buses the trip may release
        net.gen["max_q_mvar"] = 1e4
        net.ext_grid["min_q_mvar"] = -1e4
        net.ext_grid["max_q_mvar"] = 1e4
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            grid = init_from_pandapower(net)
        nb_gen = len(grid.get_generators())
        p_max = np.full(nb_gen, 300.)
        grid.set_gen_can_participate_slack([True] * nb_gen, p_max.copy())
        p_max[CAPPED] = cap
        grid.set_gen_p_limits(np.zeros(nb_gen), p_max)
        grid.clear_outer_loops()
        grid.add_outer_loop(DistributedSlack(slack_bus_p_max_mismatch_mw=1e-6, p_residue_eps_mw=1e-6))
        grid.add_outer_loop(ReactiveLimits())
        grid.change_algorithm(OUTER)
        assert grid.ac_pf(np.full(grid.total_bus(), 1.04 + 0j), MAX_IT, TOL_MVA).size > 0
        return grid
    grid = make(300.)
    cap = float(grid.get_gen_res()[0][CAPPED]) + HEADROOM
    grid = make(cap)
    p_n = np.asarray(grid.get_gen_res()[0], dtype=float).copy()
    assert p_n[CAPPED] < cap - 1. and 0.25 * p_n[TRIPPED] > HEADROOM

    ls = ContingencyAnalysisCPP(grid)
    ls.init_from_n_powerflow = True
    ls.redistribute_slack = True
    ls.add_contingency_gen(TRIPPED)
    ls.change_algorithm(OUTER)
    ls.compute(np.full(grid.total_bus(), 1.04 + 0j), MAX_IT, TOL_MVA)
    res_ls = ls.get_outer_results()[0]
    assert res_ls.converged
    assert dict(res_ls.gen_target_p)[CAPPED] == pytest.approx(cap, abs=1e-6)

    ca = ContingencyAnalysisGPU(grid, outer_loops=True, scheduling="continuous", nb_iter=MAX_IT, ir_n_steps=1,
                                init_from_n_powerflow=True, redistribute_slack=True, keep_outer_trace=True,
                                tol=TOL_MVA / grid.get_sn_mva())
    ca.add_contingency_gen(TRIPPED)
    ca.compute(batch_size=1)
    res = ca.get_outer_results()[0]
    msg = "\n".join(res.decisions)
    assert ca.get_row_status()[0] == CONVERGED, msg
    assert dict(res.gen_target_p)[CAPPED] == pytest.approx(cap, abs=1e-6), msg
    buses = np.asarray(grid.id_ac_solver_to_me(), dtype=int)
    V = ca.V_results.to_numpy().reshape(1, buses.shape[0])[0]
    np.testing.assert_allclose(V, np.asarray(ls.get_voltages())[0, buses], rtol=0., atol=1e-7, err_msg=msg)
