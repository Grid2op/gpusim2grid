# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/differentiable/test_batch_power_flow.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from gpusim2grid._gpusim2grid import is_fp32

if TYPE_CHECKING:
    from torch import Tensor

    from gpusim2grid._typing import LSGrid
    from gpusim2grid.differentiable import BatchPowerFlow
torch = pytest.importorskip("torch", reason="PyTorch not installed -- skipping")


NB_ITER: int = 12


TOL: float = 1e-10


RDT = torch.float32 if is_fp32 else torch.float64


def _pf(grid: LSGrid, **kw: Any) -> BatchPowerFlow:
    from gpusim2grid.differentiable import BatchPowerFlow
    kw.setdefault("nb_iter", NB_ITER)
    kw.setdefault("tol_base", TOL)
    return BatchPowerFlow.from_lsgrid(grid, **kw)


def _base_inputs(pf: BatchPowerFlow, n_scen: int,
                 scales: Iterable[float] | None = None) -> tuple[Tensor, Tensor, Tensor]:
    scales = np.ones(n_scen) if scales is None else np.asarray(scales, dtype=np.float64)
    s = torch.tensor(scales, dtype=RDT, device="cuda")[:, None]
    load_p = (pf._load_p_base[None, :] * s).clone()
    load_q = (pf._load_q_base[None, :] * s).clone()
    gen_p = pf._gen_p_base[None, :].expand(n_scen, -1).clone()
    return load_p, load_q, gen_p


def _all_connected(pf: BatchPowerFlow, n_scen: int) -> tuple[Tensor, Tensor]:
    return (torch.ones(n_scen, pf.n_line, dtype=torch.bool, device="cuda"),
            torch.ones(n_scen, pf.n_trafo, dtype=torch.bool, device="cuda"))


def _central_diff(f: Callable[[Tensor], float], x: Tensor, idx: Any, eps: float = 1e-6) -> float:
    xp = x.detach().clone()
    xp[idx] += eps
    xm = x.detach().clone()
    xm[idx] -= eps
    return (f(xp) - f(xm)) / (2 * eps)


def _fd_check(pf: BatchPowerFlow, load_p: Tensor | None, load_q: Tensor | None, gen_p: Tensor | None,
              gen_v: Tensor | None, line_status: Tensor | None, coords: Iterable[tuple[str, Any]],
              tol: float = 1e-4, gen_status: Tensor | None = None) -> dict[str, Tensor]:
    """Central differences of a weighted |V|^2 loss vs the analytic gradient."""
    n_bus = pf.n_bus
    w = torch.linspace(0.5, 1.5, n_bus, dtype=RDT, device="cuda")

    def loss_of(lp: Tensor | None, lq: Tensor | None, gp: Tensor | None, gv: Tensor | None) -> Tensor:
        V = pf(load_p=lp, load_q=lq, gen_p=gp, gen_v=gv, line_status=line_status,
               gen_status=gen_status)
        valid = torch.isfinite(V.real)
        Vs = torch.where(valid, V, torch.zeros_like(V))
        return ((Vs.abs() ** 2) * w).sum()

    ins = {"load_p": load_p, "load_q": load_q, "gen_p": gen_p, "gen_v": gen_v}
    grads = {k: v.clone().requires_grad_(True) for k, v in ins.items() if v is not None}
    args = {k: grads.get(k) for k in ins}
    loss_of(args["load_p"], args["load_q"], args["gen_p"], args["gen_v"]).backward()
    for name, idx in coords:
        def f(x: Tensor, name: str = name) -> float:
            a = {k: (v.detach() if v is not None else None) for k, v in args.items()}
            a[name] = x
            with torch.no_grad():
                return loss_of(a["load_p"], a["load_q"], a["gen_p"], a["gen_v"]).item()
        fd = _central_diff(f, grads[name], idx)
        grad = grads[name].grad
        assert grad is not None
        an = grad[idx].item()
        assert abs(an - fd) <= tol * max(1.0, abs(fd)), (name, idx, an, fd)
    return grads
