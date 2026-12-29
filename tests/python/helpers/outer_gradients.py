# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/outer_loops/test_outer_gradients.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from tests.python.helpers.nonnull import nn  # noqa: E402
from tests.python.helpers.slack import set_gens_can_join_slack

if TYPE_CHECKING:
    from pandapower.auxiliary import pandapowerNet
    from torch import Tensor

    from gpusim2grid._typing import FloatArray, LSGrid, NDArray
    from gpusim2grid.differentiable import BatchPowerFlow
torch = pytest.importorskip("torch")  # CI's GPU-less legs have no torch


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
        set_gens_can_join_slack(grid, [True] * nb_gen, np.full(nb_gen, 300.))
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
