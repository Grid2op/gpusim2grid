# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Gradients through the outer loops (``BatchPowerFlow.from_lsgrid(outer_loops=True)``).

As lightsim2grid's (``BatchCPUPowerFlow`` with an ``NROuter_*`` / ``NROuterDist_*``
algorithm, its test ``TestBatchCPUPowerFlowOuterLoops``): the gradient is the one of
each row's last inner solve, every decision of its loops held -- a bus switched PQ
stays PQ, a held controller stays held, a unit the distributed slack parked stays at its
bound. Where a small enough step flips none of them, that is what a central difference
of the whole run measures, which is what these tests check, for every input.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # CI's GPU-less legs have no torch

# after the torch importorskip above
from _typing_helpers import nn  # noqa: E402

import gpusim2grid._gpusim2grid as _cpp  # noqa: E402

from conftest import requires_gpu  # noqa: E402

if TYPE_CHECKING:
    from pandapower.auxiliary import pandapowerNet
    from torch import Tensor

    from gpusim2grid._typing import FloatArray, LSGrid, NDArray
    from gpusim2grid.differentiable import BatchPowerFlow

pytestmark = [
    requires_gpu,
    pytest.mark.skipif(not getattr(_cpp, "have_ls2g_outer_loops", False),
                       reason="gpusim2grid built against a lightsim2grid without NROuter_*"),
    pytest.mark.skipif(bool(_cpp.is_fp32), reason="finite differences need double precision"),
]

N_SCEN: int = 4
TOL_MVA: float = 1e-10


def _grid(distributed: bool = False, init_from_n: bool = False, reactive_limits: bool = True,
          moved_fraction: float | None = None) -> LSGrid:
    """lightsim2grid's test grid: case14 short of reactive power (ReactiveLimits switches buses
    PQ), its only loop -- with `distributed`, the slack shared in the Newton (NROuterDist_KLU)
    with DistributedSlack, the first generator capped just above its target, so that the
    Newton's share parks it there; `moved_fraction` is DistributedSlack's"""
    import pandapower.networks as pn
    from lightsim2grid.algorithm import DistributedSlack, ReactiveLimits
    from lightsim2grid.network import init_from_pandapower
    net = cast("pandapowerNet", pn.case14())
    net.gen["min_q_mvar"] = -15.
    net.gen["max_q_mvar"] = 15.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        grid = init_from_pandapower(net)
    nb_gen = len(grid.get_generators())
    p_max = np.full(nb_gen, 300.)
    if distributed:
        grid.set_gen_can_participate_slack([True] * nb_gen, np.full(nb_gen, 300.))
        p_max[0] = float(grid.get_gen_target_p()[0]) + 1.
    grid.set_gen_p_limits(np.zeros(nb_gen), p_max)
    grid.clear_outer_loops()
    if reactive_limits:
        grid.add_outer_loop(ReactiveLimits())
    if distributed:
        grid.add_outer_loop(DistributedSlack() if moved_fraction is None
                            else DistributedSlack(moved_fraction=moved_fraction))
    grid.change_algorithm("NROuterDist_KLU" if distributed else "NROuter_KLU")
    assert grid.ac_pf(np.full(grid.total_bus(), 1.04 + 0j), 30, TOL_MVA).size > 0
    return grid


def _pf(grid: LSGrid, init_from_n: bool = False, **kwargs: Any) -> BatchPowerFlow:
    from gpusim2grid.differentiable import BatchPowerFlow
    return BatchPowerFlow.from_lsgrid(grid, outer_loops=True, keep_outer_trace=True, nb_iter=30,
                                      tol=TOL_MVA / grid.get_sn_mva(), init_from_n_powerflow=init_from_n,
                                      ir_n_steps=1, **kwargs)


def _inputs(grid: LSGrid, zero_gen_p_to: float | None = None) -> dict[str, FloatArray]:
    rng = np.random.default_rng(1)
    base_lp = np.asarray(grid.get_load_target_p(), dtype=float)
    base_gp = np.asarray(grid.get_gen_target_p(), dtype=float)
    if zero_gen_p_to is not None:
        base_gp = np.where(base_gp == 0., zero_gen_p_to, base_gp)
    n_load, n_gen = base_lp.shape[0], base_gp.shape[0]
    load_p = base_lp[None, :] * (1.1 + 0.1 * rng.standard_normal((N_SCEN, n_load)))
    return {
        "load_p": load_p,
        "load_q": 0.3 * load_p,
        "gen_p": base_gp[None, :] * (1. + 0.05 * rng.standard_normal((N_SCEN, n_gen))),
        "gen_v": np.tile(np.asarray([g.target_vm_pu for g in grid.get_generators()]), (N_SCEN, 1)),
    }


def _loss(V: Tensor) -> Tensor:
    """a fixed real linear functional of V (as lightsim2grid's test)"""
    n_bus = V.shape[1]
    b = torch.arange(n_bus, dtype=torch.float64, device=V.device)
    wr, wi = 1. + 0.5 * b, -0.75 + 0.25 * b
    Vf = torch.where(torch.isfinite(V.real), V, torch.zeros_like(V))
    return (wr * Vf.real + wi * Vf.imag).sum()


def _t(x: Any, grad: bool = False) -> Tensor:
    return torch.tensor(x, dtype=torch.float64, device="cuda", requires_grad=grad)


def _grads(pf: BatchPowerFlow, inputs: dict[str, FloatArray],
           **kwargs: Any) -> tuple[Tensor, dict[str, NDArray[Any]]]:
    tensors = {k: _t(v, grad=True) for k, v in inputs.items()}
    V = pf(**tensors, **kwargs)
    _loss(V).backward()
    return V, {k: nn(t.grad).detach().cpu().numpy() for k, t in tensors.items()}


def _fd(pf: BatchPowerFlow, inputs: dict[str, FloatArray], name: str, idx: tuple[int, ...], delta: float,
        **kwargs: Any) -> float:
    out: list[float] = []
    for sign in (+1., -1.):
        perturbed = {k: v.copy() for k, v in inputs.items()}
        perturbed[name][idx] += sign * delta
        with torch.no_grad():
            out.append(float(_loss(pf(**{k: _t(v) for k, v in perturbed.items()}, **kwargs))))
    return (out[0] - out[1]) / (2. * delta)


def _check_all(pf: BatchPowerFlow, inputs: dict[str, FloatArray], grads: dict[str, NDArray[Any]],
               names: Iterable[str] = ("load_p", "load_q", "gen_p", "gen_v"), atol: float = 1e-6,
               atol_v: float = 1e-5,
               **kwargs: Any) -> None:
    for name in names:
        delta = 1e-6 if name == "gen_v" else 1e-4
        tol = atol_v if name == "gen_v" else atol
        g = grads[name]
        for idx in np.ndindex(*g.shape):
            fd = _fd(pf, inputs, name, idx, delta, **kwargs)
            assert g[idx] == pytest.approx(fd,
                                           abs=tol), f"{name}{idx}: adjoint {g[idx]}, central difference {fd}"


@pytest.mark.parametrize("init_from_n", [False, True])
def test_reactive_limits(init_from_n):
    """ReactiveLimits switches buses PQ in the rows: a switched bus' generators get no gen_v
    gradient, a pinned one keeps its through the pinned row"""
    grid = _grid()
    pf = _pf(grid, init_from_n)
    inputs = _inputs(grid)
    V, grads = _grads(pf, inputs)
    assert torch.isfinite(V).all()
    res = pf.sweep.get_outer_results()
    assert any(r.pq_buses for r in res), [r.decisions for r in res]
    # row by row: a generator whose regulated bus the loops switched PQ gets exactly 0, one
    # whose bus is still PV (pinned) a gradient
    gen_v_bus = pf._gen_v_bus_np
    for r, rr in enumerate(res):
        pq = set(rr.pq_buses)
        for g, b in enumerate(gen_v_bus):
            if b < 0:
                continue
            if int(b) in pq:
                assert grads["gen_v"][r, g] == 0., (r, g, rr.decisions)
            else:
                assert grads["gen_v"][r, g] != 0., (r, g, rr.decisions)
    # a forward without gradients leaves the adjoint terms out
    pf(**{k: _t(v) for k, v in inputs.items()})
    assert not any(r.pq_buses for r in pf.sweep.get_outer_results())
    _check_all(pf, inputs, grads)


def test_distributed_slack_in_the_newton():
    """NROuterDist_*: the Newton carries the distributed slack, so does its gradient; the
    generator the share parks at its bound gets no gen_p gradient where it is parked, and
    keeps it where its own target is already beyond the bound"""
    grid = _grid(distributed=True)
    pf = _pf(grid)
    inputs = _inputs(grid, zero_gen_p_to=5.)
    cap = float(grid.get_gen_target_p()[0]) + 1.
    V, grads = _grads(pf, inputs)
    assert torch.isfinite(V).all()
    res = pf.sweep.get_outer_results()
    parked = [0 in r.gen_p_fixed for r in res]
    assert any(parked), [r.decisions for r in res]
    for r in range(N_SCEN):
        if inputs["gen_p"][r, 0] < cap:
            assert parked[r]
            assert grads["gen_p"][r, 0] == pytest.approx(0., abs=1e-12)
        else:
            assert abs(grads["gen_p"][r, 0]) > 1e-4
    _check_all(pf, inputs, grads, names=("load_p", "gen_p"))


def test_distributed_slack_parked_at_the_last_check():
    """NROuterDist_*: a unit DistributedSlack parks at a check whose move is too small to
    re-solve (below moved_fraction * p_residue_eps_mw) still shared the slack in the last
    Newton, whose Jacobian the backward reads: its gen_p reaches the voltages as every other
    unit's does (lightsim2grid 46897582, TestGridPowerFlowParkedAtTheLastCheck)"""
    grid = _grid(distributed=True, reactive_limits=False, moved_fraction=1e9)
    pf = _pf(grid)
    inputs = _inputs(grid, zero_gen_p_to=5.)
    cap = float(grid.get_gen_target_p()[0]) + 1.
    rows = [r for r in range(N_SCEN) if inputs["gen_p"][r, 0] < cap]
    assert rows
    V, grads = _grads(pf, inputs)
    assert torch.isfinite(V).all()
    res = pf.sweep.get_outer_results()
    for r in rows:
        msg = "\n".join(res[r].decisions)
        assert any("PARK" in d and "element 0," in d for d in res[r].decisions), msg
        assert res[r].nb_outer_iterations == 0, msg
        # parked by a check no solve followed: not held at its bound in the gradient
        assert 0 not in res[r].gen_p_fixed, msg
    _check_all(pf, inputs, grads, names=("gen_p",))


def test_generator_contingency():
    """rows that disconnect generators (gen_status) with the loops on: the disconnected
    generator gets no gen_p / gen_v gradient, the others' and the loads' match central
    differences (on rows with and without the trip)"""
    grid = _grid()
    pf = _pf(grid)
    inputs = _inputs(grid)
    gen_status = np.ones_like(inputs["gen_p"], dtype=bool)
    gen_status[1, 2] = False
    st = torch.as_tensor(gen_status, device="cuda")
    V, grads = _grads(pf, inputs, gen_status=st)
    assert grads["gen_p"][1, 2] == 0. and grads["gen_v"][1, 2] == 0.
    for name, idx, delta, tol in (("load_p", (1, 0), 1e-4, 1e-6), ("load_p", (0, 3), 1e-4, 1e-6),
                                  ("gen_v", (0, 1), 1e-6, 1e-5), ("gen_v", (1, 1), 1e-6, 1e-5),
                                  ("gen_v", (3, 0), 1e-6, 1e-5)):
        fd = _fd(pf, inputs, name, idx, delta, gen_status=st)
        assert grads[name][idx] == pytest.approx(fd, abs=tol), f"{name}{idx}"


def _redistribute_rows(grid: LSGrid) -> tuple[dict[str, FloatArray], dict[str, Any]]:
    """_inputs' rows (their loads ~10 % up: each row loses that against the grid's set-points,
    which the share of its DistributedSlack loop pushes the capped generator 0 to its bound),
    row 1 also disconnecting generator 2, row 2 islanding the load on bus 14"""
    inputs = _inputs(grid, zero_gen_p_to=5.)
    gen_status = np.ones_like(inputs["gen_p"], dtype=bool)
    gen_status[1, 2] = False
    line_status = np.ones((N_SCEN, len(grid.get_lines())), dtype=bool)
    line_status[2, [el.id for el in grid.get_lines() if 13 in (el.bus1_id, el.bus2_id)]] = False
    return inputs, {"gen_status": torch.as_tensor(gen_status, device="cuda"),
                    "line_status": torch.as_tensor(line_status, device="cuda")}


def test_redistribute_slack_forward_is_the_sessions(solver_atol):
    """BatchPowerFlow measures what each row loses in torch: the same rows as ScenarioSweepGPU's
    own redistribute_slack, whose DistributedSlack loop shares it before the first solve"""
    from gpusim2grid import ScenarioSweepGPU
    grid = _grid(distributed=True)
    pf = _pf(grid, handle_disconnected_grid=True, redistribute_slack=True)
    inputs, status = _redistribute_rows(grid)
    inputs.pop("gen_v")
    with torch.no_grad():
        V = pf(**{k: _t(v) for k, v in inputs.items()}, **status).cpu().numpy()
    res = pf.sweep.get_outer_results()
    assert all(any("SHARE_LOST_P" in d for d in r.decisions) for r in res), [r.decisions for r in res]
    # shared before the first solve: at outer iteration #0
    assert all(d.startswith("DistributedSlack #0 ") for r in res for d in r.decisions if "SHARE_LOST_P" in d)

    sw = ScenarioSweepGPU(grid, outer_loops=True, nb_iter=30, init_from_n_powerflow=False,
                          handle_disconnected_grid=True, redistribute_slack=True, ir_n_steps=1,
                          reference_slack="grid", tol=TOL_MVA / grid.get_sn_mva())
    sw.set_injections_from_elements(inputs["load_p"], inputs["load_q"], inputs["gen_p"])
    lines = status["line_status"].cpu().numpy()
    sw.set_topology([np.flatnonzero(~row).tolist() for row in lines])
    sw.set_contingency_gens(~status["gen_status"].cpu().numpy())
    sw.compute()
    V_sw = np.asarray(sw.V_results.to_numpy()).reshape(V.shape)
    np.testing.assert_array_equal(np.isfinite(V), np.isfinite(V_sw))
    fin = np.isfinite(V)
    np.testing.assert_allclose(V[fin], V_sw[fin], rtol=0., atol=solver_atol)


@pytest.mark.parametrize("init_from_n", [False, True])
def test_redistribute_slack_distributed_in_the_newton(init_from_n):
    """redistribute_slack around a distributed-slack Newton: the free units take what a row
    loses by the Newton's own weights, so that share moves nothing (its derivative is the
    Newton slack's); a generator the share puts at its bound sits there whatever its set-point
    -- no gen_p gradient -- and one already beyond it keeps its own"""
    if init_from_n and not getattr(_cpp, "have_ls2g_outer_resume", False):
        pytest.skip("lightsim2grid without its loops' state accessors")
    grid = _grid(distributed=True)
    pf = _pf(grid, init_from_n, handle_disconnected_grid=True, redistribute_slack=True)
    inputs, status = _redistribute_rows(grid)
    cap = float(grid.get_gen_target_p()[0]) + 1.
    V, grads = _grads(pf, inputs, **status)
    res = pf.sweep.get_outer_results()
    assert all(any("SHARE_LOST_P" in d for d in r.decisions) for r in res), [r.decisions for r in res]
    assert torch.isfinite(V[[0, 1, 3]]).all()
    for r in range(N_SCEN):
        if inputs["gen_p"][r, 0] < cap:
            assert 0 in res[r].gen_p_fixed, res[r].decisions
            assert grads["gen_p"][r, 0] == pytest.approx(0., abs=1e-12)
        else:
            assert abs(grads["gen_p"][r, 0]) > 1e-4
    assert grads["gen_p"][1, 2] == 0. and grads["gen_v"][1, 2] == 0.
    _check_all(pf, inputs, grads, **status)


def test_redistribute_slack_turned_off(solver_atol):
    """turning redistribute_slack off hands the session nothing to share any more: the next
    forward is the one of a model built without it"""
    grid = _grid(distributed=True)
    inputs, status = _redistribute_rows(grid)
    tensors = {k: _t(v) for k, v in inputs.items()}
    pf = _pf(grid, handle_disconnected_grid=True, redistribute_slack=True)
    with torch.no_grad():
        pf(**tensors, **status)
        pf.redistribute_slack = False
        V = pf(**tensors, **status).cpu().numpy()
        V_ref = _pf(grid, handle_disconnected_grid=True)(**tensors, **status).cpu().numpy()
    assert not any(any("SHARE_LOST_P" in d for d in r.decisions) for r in pf.sweep.get_outer_results())
    fin = np.isfinite(V_ref)
    np.testing.assert_allclose(V[fin], V_ref[fin], rtol=0., atol=solver_atol)


def test_tap_changer_settled_taps(solver_atol):
    """TransformerVoltageControl moves a ratio tap in the rows: the gradient is the one at the
    taps the loops settled on (the row's last Ybus, put back by the adjoint), and compute_flows
    uses those taps, as the session's own flows"""
    from gpusim2grid.differentiable import BatchPowerFlow

    from test_outer_model_cpu import _tvc_grid
    grid = _tvc_grid("T4-9-1", 12.4, 0.05)
    assert grid.ac_pf(np.full(grid.total_bus(), 1. + 0j), 30, TOL_MVA).size > 0
    pf = BatchPowerFlow.from_lsgrid(grid, outer_loops=True, keep_outer_trace=True, nb_iter=30,
                                    tol=TOL_MVA / grid.get_sn_mva(), init_from_n_powerflow=False,
                                    ir_n_steps=1)
    base_lp = np.asarray(grid.get_load_target_p(), dtype=float)
    scales = np.array([1., 1.03, 1.06])
    inputs = {"load_p": np.outer(scales, base_lp),
              "gen_v": np.tile(np.asarray([g.target_vm_pu for g in grid.get_generators()]), (len(scales), 1))}
    V, grads = _grads(pf, inputs)
    assert torch.isfinite(V).all()
    res = pf.sweep.get_outer_results()
    assert any(r.ratio_tap for r in res), [r.decisions for r in res]
    # the flows at the settled taps
    with torch.no_grad():
        V0 = pf(**{k: _t(v) for k, v in inputs.items()})
        amps = pf.compute_flows(V0)["i_or_a"].cpu().numpy()
    pf.sweep.compute_flows()
    amps_sw = np.asarray(pf.sweep.or_amps.to_numpy()).reshape(len(scales), -1)
    np.testing.assert_allclose(amps, amps_sw, rtol=solver_atol, atol=solver_atol)
    _check_all(pf, inputs, grads, names=("load_p", "gen_v"))


def test_compute_flows_at_the_taps_of_its_own_forward(solver_atol):
    """compute_flows(V) uses the taps the loops settled on in the forward that returned V, not
    those of the latest forward; a tensor no forward returned (a clone) names its forward
    through `taps_from`, and is refused without it rather than given another forward's taps"""
    from gpusim2grid.differentiable import BatchPowerFlow

    from test_outer_model_cpu import _tvc_grid
    grid = _tvc_grid("T4-9-1", 12.4, 0.05)
    assert grid.ac_pf(np.full(grid.total_bus(), 1. + 0j), 30, TOL_MVA).size > 0
    pf = BatchPowerFlow.from_lsgrid(grid, outer_loops=True, nb_iter=30, tol=TOL_MVA / grid.get_sn_mva(),
                                    init_from_n_powerflow=False, ir_n_steps=1)
    base_lp = np.asarray(grid.get_load_target_p(), dtype=float)
    scales = np.array([0.85, 1., 1.3])   # each row settles on another tap
    with torch.no_grad():
        V_a = pf(load_p=_t(np.outer(scales, base_lp)))
        taps_a = [tuple(r.ratio_tap) for r in pf.sweep.get_outer_results()]
        pf.sweep.compute_flows()
        amps_a = np.asarray(pf.sweep.or_amps.to_numpy()).reshape(len(scales), -1)
        # the rows the other way round: rows 0 and 2 settle on each other's taps
        pf(load_p=_t(np.outer(scales[::-1], base_lp)))
        taps_b = [tuple(r.ratio_tap) for r in pf.sweep.get_outer_results()]
        assert taps_a[0] != taps_b[0], (taps_a, taps_b)
        amps = pf.compute_flows(V_a)["i_or_a"].cpu().numpy()
        np.testing.assert_allclose(amps, amps_a, rtol=solver_atol, atol=solver_atol)
        # a detached view of V_a is V_a's
        amps_view = pf.compute_flows(V_a.detach()[:, :])["i_or_a"].cpu().numpy()
        np.testing.assert_allclose(amps_view, amps_a, rtol=solver_atol, atol=solver_atol)
        # a clone: no forward returned it
        with pytest.raises(ValueError, match="taps_from"):
            pf.compute_flows(V_a.clone())
        amps_clone = pf.compute_flows(V_a.clone(), taps_from=V_a)["i_or_a"].cpu().numpy()
        np.testing.assert_allclose(amps_clone, amps_a, rtol=solver_atol, atol=solver_atol)


def test_capability_curve_slope():
    """a generator frozen at a limit of its capability curve: its reactive output follows its
    target P (the row's), which the gen_p gradient owes (lightsim2grid's gen_p_indirect_grad)"""
    grid = _grid()
    # the first two generators (buses 1 and 2, frozen at their max in the rows): max Q rising with P
    grid.set_gen_capability_curves(np.array([0, 0, 1, 1]), np.array([0., 100., 0., 100.]),
                                   np.array([-10., -30., -10., -30.]), np.array([5., 25., 5., 25.]))
    assert grid.ac_pf(np.full(grid.total_bus(), 1.04 + 0j), 30, TOL_MVA).size > 0
    pf = _pf(grid)
    inputs = _inputs(grid)
    V, grads = _grads(pf, inputs)
    assert torch.isfinite(V).all()
    res = pf.sweep.get_outer_results()
    assert any(r.gen_p_slope for r in res), [r.decisions for r in res]
    # the slopes are those of the two generators with a curve
    assert {g for r in res for g, _, _ in r.gen_p_slope} <= {0, 1}
    _check_all(pf, inputs, grads, names=("gen_p", "load_q"))


def test_distributed_slack_parked_at_a_check_that_does_not_resolve():
    """NROuterDist_*: a unit DistributedSlack parks at a check whose move is too small to
    re-solve still shared the slack in the Newton whose Jacobian the backward reads: its
    set-point reaches the voltages (lightsim2grid 46897582)"""
    from lightsim2grid.algorithm import DistributedSlack
    grid = _grid(distributed=True)
    grid.clear_outer_loops()
    grid.add_outer_loop(DistributedSlack(moved_fraction=1e9))     # no move ever re-solves
    assert grid.ac_pf(np.full(grid.total_bus(), 1.04 + 0j), 30, TOL_MVA).size > 0
    pf = _pf(grid)
    inputs = _inputs(grid)
    V, grads = _grads(pf, inputs)
    assert torch.isfinite(V).all()
    res = pf.sweep.get_outer_results()
    # every row parks the capped unit (generator 0) at a check
    assert all(any(" PARK, element 0," in d for d in r.decisions) for r in res), [r.decisions for r in res]
    assert all(r.nb_outer_iterations == 0 for r in res), [r.decisions for r in res]
    assert not any(r.gen_p_fixed for r in res), [r.gen_p_fixed for r in res]
    assert (grads["gen_p"][:, 0] != 0.).all()
    _check_all(pf, inputs, grads, names=("gen_p",))


def test_compute_flows_refuses_rows_it_cannot_match_to_their_taps():
    """Another row count than the forward's: nothing says which row is which, the taps the
    loops moved would be silently lost (lightsim2grid d2a80040)"""
    from gpusim2grid.differentiable import BatchPowerFlow

    from test_outer_model_cpu import _tvc_grid
    grid = _tvc_grid("T4-9-1", 12.4, 0.05)
    assert grid.ac_pf(np.full(grid.total_bus(), 1. + 0j), 30, TOL_MVA).size > 0
    pf = BatchPowerFlow.from_lsgrid(grid, outer_loops=True, nb_iter=30, tol=TOL_MVA / grid.get_sn_mva(),
                                    init_from_n_powerflow=False, ir_n_steps=1)
    base_lp = np.asarray(grid.get_load_target_p(), dtype=float)
    with torch.no_grad():
        V = pf(load_p=_t(np.outer(np.array([1., 1.03, 1.06]), base_lp)))
    found, moved = pf._outer_taps_of(V)
    assert found and moved is not None and len(moved[1]) > 0
    full = pf.compute_flows(V)["i_or_a"]
    # (a slice is not the forward's output: refused for that already)
    with pytest.raises(ValueError, match="taps"):
        pf.compute_flows(V[1:])
    # named through taps_from: refused for its row count
    with pytest.raises(ValueError, match="its forward 3 rows"):
        pf.compute_flows(V[1:].clone(), taps_from=V)
    assert full.shape[0] == 3


def test_no_row_simulated_gives_zero_gradients():
    """Every row islands bus 8 and handle_disconnected_grid is off: no row is simulated (NaN
    voltages), and the backward gives zero gradients, as without the outer loops, instead of
    asking for the control state no row left"""
    grid = _grid()
    pf = _pf(grid)
    inputs = _inputs(grid)
    spur = [el.id for el in grid.get_trafos() if 7 in (el.bus1_id, el.bus2_id)]
    assert len(spur) == 1   # bus 8 hangs off one transformer
    trafo_status = np.ones((N_SCEN, len(grid.get_trafos())), dtype=bool)
    trafo_status[:, spur] = False
    V, grads = _grads(pf, inputs, trafo_status=torch.as_tensor(trafo_status, device="cuda"))
    assert not np.isfinite(V.detach().cpu().numpy()).any()
    for name, g in grads.items():
        assert np.all(g == 0.), name


def test_load_status_reaches_the_loops_view_of_the_row(solver_atol):
    """load_status with the loops on: the session gets the mask as well (the loops' view of the
    row; the injections lose the loads in torch), and the rows are those of
    ScenarioSweepGPU.set_contingency_loads. A later forward without it, on another row count,
    hands an empty mask over: every load connected, no stale row count"""
    from gpusim2grid import ScenarioSweepGPU
    grid = _grid()
    pf = _pf(grid)
    inputs = _inputs(grid)
    inputs.pop("gen_v")
    load_status = np.ones_like(inputs["load_p"], dtype=bool)
    load_status[1, 3] = False
    load_status[3, [0, 5]] = False
    with torch.no_grad():
        V = pf(**{k: _t(v) for k, v in inputs.items()},
               load_status=torch.as_tensor(load_status, device="cuda")).cpu().numpy()
    assert pf._load_off_in_session and pf._load_off_rows == N_SCEN
    assert np.isfinite(V).all()

    sw = ScenarioSweepGPU(grid, outer_loops=True, keep_outer_trace=True, nb_iter=30,
                          init_from_n_powerflow=False, ir_n_steps=1, reference_slack="grid",
                          tol=TOL_MVA / grid.get_sn_mva())
    sw.set_injections_from_elements(inputs["load_p"], inputs["load_q"], inputs["gen_p"])
    sw.set_contingency_loads(~load_status)
    sw.compute()
    np.testing.assert_allclose(V, np.asarray(sw.V_results.to_numpy()).reshape(V.shape),
                               rtol=0., atol=solver_atol)
    assert ([r.decisions for r in pf.sweep.get_outer_results()]
            == [r.decisions for r in sw.get_outer_results()])
    # the loads make a difference: not the rows that keep them
    with torch.no_grad():
        V_all = _pf(grid)(**{k: _t(v) for k, v in inputs.items()}).cpu().numpy()
    assert np.abs(V - V_all)[[1, 3]].max() > 1e-4
    np.testing.assert_allclose(V[[0, 2]], V_all[[0, 2]], rtol=0., atol=solver_atol)

    # fewer rows, no load_status: the session's mask is cleared with the rows
    with torch.no_grad():
        V2 = pf(**{k: _t(v[:2]) for k, v in inputs.items()}).cpu().numpy()
    assert pf._load_off_mask is None
    np.testing.assert_allclose(V2, V_all[:2], rtol=0., atol=solver_atol)
