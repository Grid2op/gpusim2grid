# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Augmented Newton-Raphson features (lightsim2grid parity).

These exercise gpusim2grid solving the SAME augmented system lightsim2grid does
— more than the bare ``[pvpq | pq]`` Jacobian. Phase 2 covers the MultiSlack
extension (distributed slack in the Jacobian). The reference is the solved
``LSGrid`` (itself validated against pypowsybl / OpenLoadFlow upstream).

The augmented path requires the C++ bridge (``have_ls2g_bridge``) since the
NRLedger + J skeleton are read off the solved C++ grid.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from gpusim2grid._gpusim2grid import have_ls2g_bridge

from conftest import requires_gpu

if TYPE_CHECKING:
    from pandapower.auxiliary import pandapowerNet

    from gpusim2grid._typing import LSGrid

pytestmark = requires_gpu

needs_bridge = pytest.mark.skipif(
    not have_ls2g_bridge,
    reason="augmented features need the lightsim2grid C++ bridge")


def _solved_multislack_grid(extra_slack_bus: int = 3) -> LSGrid:
    """case14 with a 2nd ext_grid → genuine distributed slack (N=2), ac-solved."""
    pp = pytest.importorskip("pandapower")
    import pandapower.networks as pn
    from lightsim2grid.lightsim2grid_cpp import AlgorithmType
    from lightsim2grid.network import init_from_pandapower

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = cast("pandapowerNet", pn.case14())
        pp.create_ext_grid(net, bus=extra_slack_bus, vm_pu=1.0, va_degree=0.0,
                           slack_weight=1.0)
        net.ext_grid.loc[0, "slack_weight"] = 1.0
        pp.runpp(net, distributed_slack=True)
        grid = init_from_pandapower(net)
        grid.change_algorithm(AlgorithmType.NR_KLU)   # MultiSlackNRSystem
        n_model = grid.get_bus_vn_kv().shape[0]
        v0 = grid.dc_pf(np.ones(n_model, dtype=complex), 1, 1e-6)
        grid.ac_pf(v0.copy(), 30, 1e-10)
    return grid


@requires_gpu
@needs_bridge
def test_acpf_gpu_single_slack_augmented_matches(ieee14_base_case, solver_atol):
    """AcPfGPU via the bridge solves the augmented (slack_absorbed) system and
    matches lightsim2grid even for an ordinary single-slack grid (N=1)."""
    from gpusim2grid import AcPfGPU

    grid = ieee14_base_case["grid"]
    V_ref = grid.get_V_solver()

    ac = AcPfGPU(grid, max_iter=30, tol=1e-10)   # use_bridge auto-detected
    V_gpu = ac.solve()

    # NR_KLU uses MultiSlackNRSystem, so the augmented J carries +1 column
    # (slack_absorbed) over the bare pvpq/pq system even with one slack.
    n_pv = grid.get_pv().shape[0]
    n_pq = grid.get_pq().shape[0]
    assert ac.session.dim_J == n_pv + 2 * n_pq + 1

    np.testing.assert_allclose(V_gpu, V_ref, atol=10 * solver_atol)


_BIG_Q: float = 1.0e6


def _solved_hvdc_droop_grid(b1: int = 3, b2: int = 9, p0: float = 10.0, droop_mw_per_deg: float = 5.0,
                            lf1: float = 0.01, lf2: float = 0.02, r_ohm: float = 0.0,
                            nominal_v_kv: float = 0.0) -> LSGrid:
    """case14 with one droop-enabled HVDC line, ac-solved (mirrors the
    lightsim2grid HVDC test helper ``make_case14_hvdc``). ``r_ohm`` /
    ``nominal_v_kv`` (both 0 by default: a lossless dc line) give the line a
    resistive loss ``r_ohm * line_in^2 / nominal_v_kv^2``, quadratic in the
    flow -- what makes the droop Jacobian slope depend on the operating point."""
    pytest.importorskip("pandapower")
    import pandapower.networks as pn
    from lightsim2grid.lightsim2grid_cpp import AlgorithmType
    from lightsim2grid.network import init_from_pandapower

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = cast("pandapowerNet", pn.case14())
        model = init_from_pandapower(net)
        if not hasattr(model, "init_hvdc_lines"):
            pytest.skip("this lightsim2grid build has no init_hvdc_lines")
        model.init_hvdc_lines(
            np.array([b1], dtype=np.int32), np.array([b2], dtype=np.int32),
            [0], [0],                                  # VSC / VSC
            np.array([lf1]), np.array([lf2]),
            [False], [False],                          # no local voltage reg
            np.array([1.0]), np.array([1.0]),
            np.array([0.0]), np.array([0.0]),
            np.array([-_BIG_Q]), np.array([_BIG_Q]),
            np.array([-_BIG_Q]), np.array([_BIG_Q]),
            np.array([1.0]), np.array([1.0]),
            [0],
            np.array([20.0]),                          # p_setpoint_mw
            np.array([r_ohm]), np.array([nominal_v_kv]),
            [True],                                    # droop enabled
            np.array([p0]), np.array([droop_mw_per_deg]),
            np.array([300.0]), np.array([300.0]),
        )
        model.tell_solver_need_reset()
        model.change_algorithm(AlgorithmType.NR_KLU)
        n_model = model.get_bus_vn_kv().shape[0]
        v0 = model.dc_pf(np.ones(n_model, dtype=complex), 1, 1e-6)
        model.ac_pf(v0.copy(), 30, 1e-10)
    return model


@requires_gpu
@needs_bridge
def test_acpf_gpu_hvdc_droop_matches(solver_atol):
    """AcPfGPU via the bridge reproduces lightsim2grid on a grid with an HVDC
    angle-droop line (Va-dependent slopes + theta-dependent flows)."""
    from gpusim2grid import AcPfGPU

    model = _solved_hvdc_droop_grid()
    V_ref = model.get_V_solver()

    ac = AcPfGPU(model, max_iter=40, tol=1e-11)
    V_gpu = ac.solve()

    np.testing.assert_allclose(V_gpu, V_ref, atol=10 * solver_atol)


@requires_gpu
@needs_bridge
def test_injection_sweep_distributed_slack_base_case(solver_atol):
    """Batched InjectionSweep on a distributed-slack grid: a single scenario equal
    to the base case reproduces lightsim2grid's V (augmented batch path)."""
    from gpusim2grid import InjectionSweepGPU

    grid = _solved_multislack_grid()
    n_bus = grid.get_Ybus_solver().shape[0]
    sn = grid.get_sn_mva()
    Sbus = grid.get_Sbus_solver()
    p_mw = (Sbus.real * sn).reshape(1, n_bus)
    q_mvar = (Sbus.imag * sn).reshape(1, n_bus)

    sweep = InjectionSweepGPU(grid, nb_iter=12)
    sweep.set_injections(p_mw, q_mvar, sn)
    sweep.compute(batch_size=4)

    V = sweep.V_results.to_numpy().reshape(1, n_bus)
    assert sweep.last_residuals()[0] < 10 * solver_atol
    np.testing.assert_allclose(np.abs(V[0]), np.abs(grid.get_V_solver()),
                               atol=10 * solver_atol)


@requires_gpu
@needs_bridge
def test_contingency_distributed_slack_converges(solver_atol):
    """Batched N-1 contingency on a distributed-slack grid converges (augmented
    system solved under Ybus patching)."""
    from gpusim2grid import ContingencyAnalysisGPU

    grid = _solved_multislack_grid()
    ca = ContingencyAnalysisGPU(grid, init_from_n_powerflow=True, nb_iter=12)
    n_ctg = min(5, len(grid.get_lines()))
    ca.add_contingencies_by_branch_id([[c] for c in range(n_ctg)])
    ca.compute(batch_size=8)

    res = ca.last_residuals()
    finite = res[np.isfinite(res)]
    assert finite.size > 0 and np.all(finite < 1e3 * solver_atol)


def _solve_with_fallback(model: LSGrid, nb_bus: int) -> None:
    """Solve with NR_KLU; fall back to NRSing_SparseLU if a flat start diverges
    (NR_KLU can struggle to start an SVC from a flat profile)."""
    from lightsim2grid.lightsim2grid_cpp import AlgorithmType
    model.change_algorithm(AlgorithmType.NR_KLU)
    V = model.ac_pf(np.ones(nb_bus, dtype=complex), 40, 1e-11)
    if V.shape[0] == 0:
        model.tell_solver_need_reset()
        model.change_algorithm(AlgorithmType.NRSing_SparseLU)
        V = model.ac_pf(np.ones(nb_bus, dtype=complex), 40, 1e-11)
    assert V.shape[0] > 0, "lightsim2grid diverged"


@requires_gpu
@needs_bridge
def test_acpf_gpu_remote_gen_voltage_control_matches(solver_atol):
    """Remote-regulating generator (bordered VoltageControl): gen on bus 7
    regulating remote bus 9. The augmented J gains a q-column + voltage row."""
    from gpusim2grid import AcPfGPU
    pytest.importorskip("pandapower")
    import pandapower.networks as pn
    from lightsim2grid.gridmodel import init_from_pandapower

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = cast("pandapowerNet", pn.case14())
        model = init_from_pandapower(net)
        if not hasattr(model, "set_gen_regulated_bus"):
            pytest.skip("this lightsim2grid build has no set_gen_regulated_bus")
        model.set_gen_regulated_bus(3, 9)   # gen 3 (bus 7) regulates bus 9
        model.tell_solver_need_reset()
        _solve_with_fallback(model, net.bus.shape[0])

    n_pv = model.get_pv().shape[0]
    n_pq = model.get_pq().shape[0]
    V_ref = model.get_V_solver()
    ac = AcPfGPU(model, max_iter=50, tol=1e-11)
    assert ac.session.dim_J > n_pv + 2 * n_pq   # bordered columns/rows added
    np.testing.assert_allclose(ac.solve(), V_ref, atol=10 * solver_atol)


def _solved_shared_bus_vc_grid() -> LSGrid:
    """case14 + a 2nd controllable generator CO-LOCATED with gen 3 (bus 7),
    both regulating remote bus 9 -- a bordered VoltageControl group with N=2
    members sharing one vc_bus, ac-solved. Reproduces the structural collision
    fixed in vc_q_col: the ledger's bus-keyed q_to_J_col map only keeps the
    LAST controller registered at a bus (NRLedger::add_q_unknown's own doc),
    so deriving qcol from it used to alias the two controllers onto one
    column and corrupt the sharing equations (blew up ||dx||_inf to ~1e11 and
    froze the iterative NR loop on a real ~7000-bus RTE grid with grouped
    voltage control -- this is the same structural collision at IEEE 14-bus
    scale)."""
    pp = pytest.importorskip("pandapower")
    import pandapower.networks as pn
    from lightsim2grid.gridmodel import init_from_pandapower

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = cast("pandapowerNet", pn.case14())
        # co-locate a second controllable generator on bus 7 (same bus as gen 3)
        pp.create_gen(net, bus=7, p_mw=0.0, vm_pu=1.09, controllable=True,
                      min_q_mvar=-50., max_q_mvar=50.)
        net.gen.loc[3, ["min_q_mvar", "max_q_mvar"]] = [-50., 50.]
        model = init_from_pandapower(net)
        if not hasattr(model, "set_gen_regulated_bus"):
            pytest.skip("this lightsim2grid build has no set_gen_regulated_bus")
        model.set_gen_regulated_bus(3, 9)   # gen 3 (bus 7) regulates bus 9
        model.set_gen_regulated_bus(4, 9)   # gen 4 (ALSO bus 7) regulates bus 9 too
        model.tell_solver_need_reset()
        _solve_with_fallback(model, net.bus.shape[0])

    qcol = model.get_controller_q_col_solver()
    assert qcol.shape[0] == 2
    assert qcol[0] != qcol[1], "co-located controllers must get distinct J columns"
    return model


@requires_gpu
@needs_bridge
def test_acpf_gpu_voltage_control_shared_bus_matches(solver_atol):
    """Two controllers co-located at the same bus, sharing reactive power to
    regulate one remote bus: AcPfGPU (single-system, bridge path) must match
    lightsim2grid. See _solved_shared_bus_vc_grid's own doc for the bug this
    guards against."""
    from gpusim2grid import AcPfGPU

    model = _solved_shared_bus_vc_grid()
    V_ref = model.get_V_solver()
    ac = AcPfGPU(model, max_iter=50, tol=1e-11)
    np.testing.assert_allclose(ac.solve(), V_ref, atol=10 * solver_atol)


@requires_gpu
@needs_bridge
def test_injection_sweep_voltage_control_shared_bus_base_case(solver_atol):
    """Same shared-bus VoltageControl grid through InjectionSweepGPU: a single
    scenario equal to the base case reproduces lightsim2grid's V. The batch
    driver reuses the base session's d_vc_qcol (see batch_pf_driver.cu) rather
    than rebuilding it per scenario, so this exercises that the shared-bus fix
    actually reaches the batched path too, not just the single-system one."""
    from gpusim2grid import InjectionSweepGPU

    model = _solved_shared_bus_vc_grid()
    n_bus = model.get_Ybus_solver().shape[0]
    sn = model.get_sn_mva()
    Sbus = model.get_Sbus_solver()
    p_mw = (Sbus.real * sn).reshape(1, n_bus)
    q_mvar = (Sbus.imag * sn).reshape(1, n_bus)

    sweep = InjectionSweepGPU(model, nb_iter=12)
    sweep.set_injections(p_mw, q_mvar, sn)
    sweep.compute(batch_size=4)

    V = sweep.V_results.to_numpy().reshape(1, n_bus)
    assert sweep.last_residuals()[0] < 10 * solver_atol
    np.testing.assert_allclose(np.abs(V[0]), np.abs(model.get_V_solver()),
                               atol=10 * solver_atol)


@requires_gpu
@needs_bridge
def test_contingency_voltage_control_shared_bus_converges(solver_atol):
    """Same shared-bus VoltageControl grid through ContingencyAnalysisGPU: a
    small N-1 batch converges (same shared-base-state d_vc_qcol reused by
    every scenario, see test_injection_sweep_voltage_control_shared_bus_base_case's
    own doc)."""
    from gpusim2grid import ContingencyAnalysisGPU

    model = _solved_shared_bus_vc_grid()
    ca = ContingencyAnalysisGPU(model, init_from_n_powerflow=True, nb_iter=12)
    n_ctg = min(5, len(model.get_lines()))
    ca.add_contingencies_by_branch_id([[c] for c in range(n_ctg)])
    ca.compute(batch_size=8)

    res = ca.last_residuals()
    finite = res[np.isfinite(res)]
    assert finite.size > 0 and np.all(finite < 1e3 * solver_atol)


@requires_gpu
@needs_bridge
@pytest.mark.parametrize("slope_pu,reg_bus", [(0.0, 9), (0.02, 9)])
def test_acpf_gpu_svc_matches(solver_atol, slope_pu, reg_bus):
    """Voltage-mode SVC (a sloped SVC exercises the (v_row, q_col)=slope feature)."""
    from gpusim2grid import AcPfGPU
    pytest.importorskip("pandapower")
    import pandapower.networks as pn
    from lightsim2grid.gridmodel import init_from_pandapower

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = cast("pandapowerNet", pn.case14())
        model = init_from_pandapower(net)
        if not hasattr(model, "init_svcs"):
            pytest.skip("this lightsim2grid build has no init_svcs")
        model.init_svcs([1], np.array([1.03]), np.array([0.0]), np.array([slope_pu]),
                        np.array([-100.0]), np.array([100.0]),
                        np.array([reg_bus], dtype=np.int32),
                        np.array([10], dtype=np.int32))   # SVC on bus 10
        model.tell_solver_need_reset()
        _solve_with_fallback(model, net.bus.shape[0])

    V_ref = model.get_V_solver()
    ac = AcPfGPU(model, max_iter=50, tol=1e-11)
    np.testing.assert_allclose(ac.solve(), V_ref, atol=10 * solver_atol)


@requires_gpu
@needs_bridge
def test_acpf_gpu_distributed_slack_matches(solver_atol):
    """AcPfGPU via the bridge matches lightsim2grid on a genuine multi-slack
    grid (N=2): non-ref slack theta column + slack_absorbed column."""
    from gpusim2grid import AcPfGPU

    grid = _solved_multislack_grid()
    assert grid.get_slack_ids_solver().shape[0] >= 2, "expected >= 2 slacks"

    V_ref = grid.get_V_solver()
    ac = AcPfGPU(grid, max_iter=40, tol=1e-10)
    V_gpu = ac.solve()

    # bare would be n_pv + 2*n_pq; the augmented system adds the slack columns.
    n_pv = grid.get_pv().shape[0]
    n_pq = grid.get_pq().shape[0]
    assert ac.session.dim_J > n_pv + 2 * n_pq

    np.testing.assert_allclose(V_gpu, V_ref, atol=10 * solver_atol)


# =============================================================================
# use_distributed_slack=False — the single-slack counterpart of the same ledger
#
# Drops ONLY what MultiSlack owns (the P equation of every participant, their
# theta unknowns, and the slack_absorbed column), leaving every other
# in-Jacobian control in place. See drop_multislack_augmentation in
# ls2g_bridge.cpp.
# =============================================================================

def _n_slack_participants(grid: LSGrid) -> int:
    return int(np.count_nonzero(np.asarray(grid.get_slack_weights_solver())))


@requires_gpu
@needs_bridge
def test_single_slack_mode_drops_exactly_the_multislack_rows(solver_atol):
    """On a genuine N=2 distributed-slack grid, use_distributed_slack=False
    shrinks dim_J by exactly the participant count and lands on the bare
    [pvpq | pq] size."""
    from gpusim2grid import AcPfGPU

    grid = _solved_multislack_grid()
    n_slack = _n_slack_participants(grid)
    assert n_slack >= 2, "expected a genuine distributed slack"

    dim_aug = AcPfGPU(grid, max_iter=40, tol=1e-10).session.dim_J
    ac_single = AcPfGPU(grid, max_iter=40, tol=1e-10,
                        use_distributed_slack=False)

    n_pv = grid.get_pv().shape[0]
    n_pq = grid.get_pq().shape[0]
    assert ac_single.session.dim_J == dim_aug - n_slack
    assert ac_single.session.dim_J == n_pv + 2 * n_pq

    # The dropped rows are exactly the ones the converged V does not constrain,
    # so lightsim2grid's solution still satisfies the reduced system.
    np.testing.assert_allclose(ac_single.solve(), grid.get_V_solver(),
                               atol=10 * solver_atol)


@requires_gpu
@needs_bridge
def test_single_slack_mode_is_exact_for_a_non_distributed_slack(solver_atol):
    """With ONE participant the augmentation is block-triangular, so dropping
    it moves no other row: both modes give the same V, and dim_J differs by 1."""
    from gpusim2grid import AcPfGPU
    pytest.importorskip("pandapower")
    import pandapower.networks as pn
    from lightsim2grid.lightsim2grid_cpp import AlgorithmType
    from lightsim2grid.network import init_from_pandapower

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = cast("pandapowerNet", pn.case14())
        grid = init_from_pandapower(net)
        grid.change_algorithm(AlgorithmType.NR_KLU)
        n_model = grid.get_bus_vn_kv().shape[0]
        grid.ac_pf(np.ones(n_model, dtype=complex), 30, 1e-10)

    assert _n_slack_participants(grid) == 1

    ac_aug = AcPfGPU(grid, max_iter=40, tol=1e-11)
    ac_single = AcPfGPU(grid, max_iter=40, tol=1e-11,
                        use_distributed_slack=False)
    assert ac_single.session.dim_J == ac_aug.session.dim_J - 1
    np.testing.assert_allclose(ac_single.solve(), ac_aug.solve(),
                               atol=10 * solver_atol)


@requires_gpu
@needs_bridge
def test_single_slack_mode_keeps_hvdc_droop(solver_atol):
    """HVDC angle-droop survives use_distributed_slack=False. If the droop
    slopes/flows had been dropped with the slack, V would not match."""
    from gpusim2grid import AcPfGPU

    model = _solved_hvdc_droop_grid()
    ac = AcPfGPU(model, max_iter=40, tol=1e-11, use_distributed_slack=False)
    np.testing.assert_allclose(ac.solve(), model.get_V_solver(),
                               atol=10 * solver_atol)


@requires_gpu
@needs_bridge
def test_single_slack_mode_keeps_voltage_control(solver_atol):
    """The bordered VoltageControl rows/columns survive
    use_distributed_slack=False (only the MultiSlack pair is removed)."""
    from gpusim2grid import AcPfGPU
    pytest.importorskip("pandapower")
    import pandapower.networks as pn
    from lightsim2grid.gridmodel import init_from_pandapower

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = cast("pandapowerNet", pn.case14())
        model = init_from_pandapower(net)
        if not hasattr(model, "set_gen_regulated_bus"):
            pytest.skip("this lightsim2grid build has no set_gen_regulated_bus")
        model.set_gen_regulated_bus(3, 9)
        model.tell_solver_need_reset()
        _solve_with_fallback(model, net.bus.shape[0])

    n_pv = model.get_pv().shape[0]
    n_pq = model.get_pq().shape[0]
    ac = AcPfGPU(model, max_iter=50, tol=1e-11, use_distributed_slack=False)
    # Still bordered: VC's own column/row pair is untouched by the transform.
    assert ac.session.dim_J > n_pv + 2 * n_pq
    np.testing.assert_allclose(ac.solve(), model.get_V_solver(),
                               atol=10 * solver_atol)


@requires_gpu
@needs_bridge
def test_injection_sweep_single_slack_mode_matches(solver_atol):
    """Both slack modes agree scenario-by-scenario on a single-slack grid."""
    from gpusim2grid import InjectionSweepGPU
    pytest.importorskip("pandapower")
    import pandapower.networks as pn
    from lightsim2grid.lightsim2grid_cpp import AlgorithmType
    from lightsim2grid.network import init_from_pandapower

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = cast("pandapowerNet", pn.case14())
        grid = init_from_pandapower(net)
        grid.change_algorithm(AlgorithmType.NR_KLU)
        n_model = grid.get_bus_vn_kv().shape[0]
        grid.ac_pf(np.ones(n_model, dtype=complex), 30, 1e-10)

    load_p, load_q, *_ = grid.get_loads_res_full()
    gen_p, *_ = grid.get_gen_res_full()
    n_ts = 8
    rng = np.random.default_rng(0)
    scale = 1.0 + rng.uniform(-0.05, 0.05, size=(n_ts, 1))
    lp = scale * load_p.reshape(1, -1)
    lq = scale * load_q.reshape(1, -1)
    gp = scale * gen_p.reshape(1, -1)

    out = {}
    for uds in (True, False):
        sweep = InjectionSweepGPU(grid, nb_iter=6, tol_base=1e-10,
                                  use_distributed_slack=uds)
        sweep.set_injections_from_elements(lp, lq, gp)
        sweep.compute(batch_size=n_ts)
        out[uds] = sweep.V_results.to_numpy().reshape((n_ts, -1))
        assert np.isfinite(out[uds]).all()

    np.testing.assert_allclose(out[False], out[True], atol=10 * solver_atol)
