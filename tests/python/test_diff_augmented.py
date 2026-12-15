# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""test_diff_augmented.py — finite-difference verification of the
differentiable power-flow adjoint on the AUGMENTED Jacobian.

Covers all four "exotic" lightsim2grid features solved via the NRLedger-driven
bridge: distributed slack (priority), HVDC angle-droop, SVC, and remote
generator voltage control. Reuses the exact grid-building fixtures from
test_augmented_features.py (the same grids already validated for the forward
solve against lightsim2grid).

The finite-difference check is torch.autograd.gradcheck (perturbs each input
element and compares to the analytic adjoint gradient) — same mechanism and
tolerances as the bare-system test in test_adjoint_solve.py::test_gradcheck.
All tests require the lightsim2grid C++ bridge and a GPU; gradcheck is FP64
only (FP32 finite differences are too noisy to validate the adjoint).
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from gpusim2grid._gpusim2grid import have_ls2g_bridge

from conftest import requires_gpu
from test_augmented_features import (
    _solve_with_fallback,
    _solved_hvdc_droop_grid,
    _solved_multislack_grid,
)

if TYPE_CHECKING:
    from pandapower.auxiliary import pandapowerNet
    from torch import Tensor

    from gpusim2grid._typing import LSGrid

pytestmark = requires_gpu

torch = pytest.importorskip("torch", reason="PyTorch not installed — skipping")

needs_bridge = pytest.mark.skipif(
    not have_ls2g_bridge,
    reason="augmented differentiable PF needs the lightsim2grid C++ bridge")


def _is_fp32() -> bool:
    try:
        from gpusim2grid._gpusim2grid import is_fp32 as _fp32
        return bool(_fp32)
    except ImportError:
        return False


def _gradcheck_grid(grid: LSGrid, max_iter: int = 40, tol: float = 1e-10, eps: float = 1e-5,
                    atol: float = 1e-3,
                    rtol: float = 1e-2, nondet_tol: float = 1e-6) -> bool:
    """gradcheck driver: Sbus (seeded from the grid's own solved state) -> V.real.sum().

    nondet_tol is not 0: gradcheck back-propagates twice through the same
    session and compares bit for bit, but cuDSS's SOLVE is not
    bit-reproducible (the first solve on fresh Jᵀ factors can differ from
    the next one in the last bits). That is the case on the CI's T4 since
    Jᵀ is factorized by the first backward instead of the constructor.
    """
    from gpusim2grid.differentiable import solve_power_flow

    Sbus0 = grid.get_Sbus_solver()
    Sr = torch.tensor(Sbus0.real, dtype=torch.float64, device="cuda", requires_grad=True)
    Si = torch.tensor(Sbus0.imag, dtype=torch.float64, device="cuda", requires_grad=True)

    def pf_fn(Sr: Tensor, Si: Tensor) -> Tensor:
        V = solve_power_flow(Sr, Si, max_iter=max_iter, tol=tol, grid=grid)
        return V.real.sum()

    return torch.autograd.gradcheck(pf_fn, (Sr, Si), eps=eps, atol=atol, rtol=rtol,
                                    nondet_tol=nondet_tol)


def _solved_remote_gen_grid() -> LSGrid:
    """case14 with generator 3 (bus 7) remotely regulating bus 9 (bordered
    VoltageControl), ac-solved (mirrors test_augmented_features.py)."""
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
    return model


def _solved_svc_grid(slope_pu: float = 0.02, reg_bus: int = 9) -> LSGrid:
    """case14 with a voltage-mode SVC on bus 10 regulating bus `reg_bus`,
    ac-solved (mirrors test_augmented_features.py)."""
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
    return model


@requires_gpu
@needs_bridge
def test_gradcheck_distributed_slack():
    """Priority case: finite-difference gradcheck on a genuine multi-slack
    (N=2) grid — the augmented J carries the slack_absorbed column + extra
    P rows for the slack participants."""
    if _is_fp32():
        pytest.skip("FP32 build: gradcheck requires FP64")

    grid = _solved_multislack_grid()
    n_pv = grid.get_pv().shape[0]
    n_pq = grid.get_pq().shape[0]

    from gpusim2grid._gpusim2grid import _make_acpf_session_from_lsgrid
    sess = _make_acpf_session_from_lsgrid(grid, 40, 1e-10)
    assert sess.dim_J > n_pv + 2 * n_pq   # structural sanity: augmented, not bare

    assert _gradcheck_grid(grid)


@requires_gpu
@needs_bridge
def test_gradcheck_hvdc_droop():
    """HVDC angle-droop: adds 0 rows/cols but Va-dependent feature slopes on
    the theta columns of the two connected end buses."""
    if _is_fp32():
        pytest.skip("FP32 build: gradcheck requires FP64")

    grid = _solved_hvdc_droop_grid()
    assert _gradcheck_grid(grid, max_iter=50, tol=1e-11)


@requires_gpu
@needs_bridge
def test_hvdc_droop_resistive_loss_slope_is_exact():
    """A droop line with a resistive dc loss: the receiving-side slope carries
    the factor (1 - 2 r line_in). With that factor dropped Newton-Raphson still
    converges to the same V (so every V-level test passes), but the adjoint is
    solved on an inexact Jacobian and the active-power gradient is off by
    ~2 r line_in -- ~1e-4 on a real grid, several 1e-3 here. Central differences
    on the same batch (one scenario), tolerance 1e-6, catch it."""
    if _is_fp32():
        pytest.skip("FP32 build: needs FP64")
    from gpusim2grid.differentiable import BatchPowerFlow

    grid = _solved_hvdc_droop_grid(p0=60.0, r_ohm=40.0, nominal_v_kv=100.0)
    pf = BatchPowerFlow.from_lsgrid(grid, nb_iter=10, tol_base=1e-12, max_iter_base=40)
    dev, rdt = pf.device, torch.float64
    rng = np.random.default_rng(3)
    w_re = torch.as_tensor(rng.standard_normal(pf.n_bus), dtype=rdt, device=dev)
    w_im = torch.as_tensor(rng.standard_normal(pf.n_bus), dtype=rdt, device=dev)

    def loss(V: Tensor) -> Tensor:
        return (V.real * w_re + V.imag * w_im).sum()

    base = pf._load_p_base.cpu().numpy()
    lp = torch.tensor(base[None, :], dtype=rdt, device=dev, requires_grad=True)
    loss(pf(load_p=lp)).backward()
    g = lp.grad.cpu().numpy()[0]
    for d in (np.ones(pf.n_load), rng.standard_normal(pf.n_load)):
        an = float(g @ d)
        h = 1e-3
        Ls = []
        for s in (1.0, -1.0):
            with torch.no_grad():
                Ls.append(float(loss(pf(load_p=torch.as_tensor((base + s * h * d)[None, :], dtype=rdt,
                                                               device=dev)))))
        fd = (Ls[0] - Ls[1]) / (2 * h)
        assert abs(an - fd) <= 1e-6 * max(abs(an), abs(fd)), (an, fd)


@requires_gpu
@needs_bridge
def test_gradcheck_remote_gen_voltage_control():
    """Remote-regulating generator: bordered VoltageControl adds a q-column
    (controller reactive unknown) + a voltage-constraint custom row."""
    if _is_fp32():
        pytest.skip("FP32 build: gradcheck requires FP64")

    grid = _solved_remote_gen_grid()
    n_pv = grid.get_pv().shape[0]
    n_pq = grid.get_pq().shape[0]

    from gpusim2grid._gpusim2grid import _make_acpf_session_from_lsgrid
    sess = _make_acpf_session_from_lsgrid(grid, 50, 1e-11)
    assert sess.dim_J > n_pv + 2 * n_pq

    # VoltageControl's mismatch adjustment uses an atomic add (multiple
    # controllers on the same regulated bus), which introduces float rounding
    # non-determinism across repeated backward calls — same accommodation as
    # test_diff_flows.py::test_gradcheck_full_pipeline (CUDA scatter_add).
    assert _gradcheck_grid(grid, max_iter=50, tol=1e-11, nondet_tol=1e-6)


@requires_gpu
@needs_bridge
@pytest.mark.parametrize("slope_pu", [0.0, 0.02])
def test_gradcheck_svc(slope_pu):
    """Voltage-mode SVC: slope 0 exercises the constant-only feature entries,
    slope > 0 additionally exercises the (v_row, q_col)=slope feature."""
    if _is_fp32():
        pytest.skip("FP32 build: gradcheck requires FP64")

    grid = _solved_svc_grid(slope_pu=slope_pu)
    assert _gradcheck_grid(grid, max_iter=50, tol=1e-11, nondet_tol=1e-6)
