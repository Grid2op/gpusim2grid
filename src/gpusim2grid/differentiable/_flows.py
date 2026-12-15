# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
compute_flows — differentiable branch-flow computation in pure PyTorch.

π-model branch equations:
    I_or = yff_eff * V[from] + yft_eff * V[to]
    I_ex = ytf_eff * V[from] + ytt_eff * V[to]

    S_or = V[from] * conj(I_or)      (complex apparent power, per-unit)
    S_ex = V[to]   * conj(I_ex)

    base_or_A = sn_mva * 1e6 / (sqrt(3) * vn_kv[from] * 1e3)
    base_ex_A = sn_mva * 1e6 / (sqrt(3) * vn_kv[to]   * 1e3)

Each terminal current is converted to amperes with the nominal voltage of
its own bus (as lightsim2grid and the CUDA kernels do): the two bases differ
on a transformer or on any branch joining two voltage levels.

(a side at bus -1 -- Kron-reduced half-open end -- counts as V = 0 with no
terminal current, and its base falls back to the other end's vn_kv).

All operations are natively differentiable via PyTorch autograd. ``V`` may
carry any number of leading batch dimensions (``(..., n_bus)``, e.g. the
``(n_scen, n_bus)`` output of ``BatchPowerFlow``): the branch indexing is
done on the last axis and the branch arrays broadcast.
The function body is framework-neutral: a future JAX variant only needs to swap
the V indexing at the call site.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor


def compute_flows(
    V: Tensor,           # complex [..., n_bus] on GPU
    yff_eff: Tensor,         # complex [n_branches]
    yft_eff: Tensor,         # complex [n_branches]
    ytf_eff: Tensor,         # complex [n_branches]
    ytt_eff: Tensor,         # complex [n_branches]
    branch_from: Tensor, # int64  [n_branches]
    branch_to: Tensor,   # int64  [n_branches]
    bus_vn_kv: Tensor,   # float  [n_bus] — nominal voltage kV per bus
    sn_mva: float,
) -> dict[str, Tensor]:
    """
    Compute branch power flows and ampere flows from converged voltages.

    Returns a dict with keys:

    - ``p_or_mw``, ``q_or_mvar`` — MW/MVAr at the origin terminal
    - ``p_ex_mw``, ``q_ex_mvar`` — MW/MVAr at the extremity terminal
    - ``i_or_a``, ``i_ex_a`` — ampere flows at each terminal

    All values are real tensors of shape [..., n_branches] (the leading
    dimensions of ``V``).
    """
    # A side lightsim2grid Kron-reduced away (half-open line, isolated bus)
    # is relabeled to bus -1: it has no voltage (V = 0) and no terminal, so no
    # current or power on that side, and the base current uses the live
    # endpoint's nominal voltage -- exactly compute_branch_flows_kernel.
    # (Plain V[..., -1] would silently read the last bus instead.)
    live_f = branch_from >= 0
    live_t = branch_to >= 0
    bf = branch_from.clamp(min=0)
    bt = branch_to.clamp(min=0)
    zero = torch.zeros((), dtype=V.dtype, device=V.device)

    Vi = torch.where(live_f, V[..., bf], zero)  # complex [..., n_branches]
    Vj = torch.where(live_t, V[..., bt], zero)  # complex [..., n_branches]

    I_or = torch.where(live_f, yff_eff * Vi + yft_eff * Vj, zero)  # origin terminal current
    I_ex = torch.where(live_t, ytf_eff * Vi + ytt_eff * Vj, zero)  # extremity terminal current

    S_or = Vi * I_or.conj()     # complex apparent power (pu), origin
    S_ex = Vj * I_ex.conj()     # complex apparent power (pu), extremity

    # Each terminal's base uses its own bus' nominal voltage; a -1 side (no
    # current anyway) falls back to the live end's, like set_branch_data.
    vn_or = bus_vn_kv[torch.where(live_f, bf, bt)]
    vn_ex = bus_vn_kv[torch.where(live_t, bt, bf)]
    base_or_A = sn_mva * 1e6 / (math.sqrt(3.0) * vn_or * 1e3)
    base_ex_A = sn_mva * 1e6 / (math.sqrt(3.0) * vn_ex * 1e3)

    return {
        "p_or_mw":   S_or.real * sn_mva,
        "q_or_mvar": S_or.imag * sn_mva,
        "p_ex_mw":   S_ex.real * sn_mva,
        "q_ex_mvar": S_ex.imag * sn_mva,
        "i_or_a":    I_or.abs() * base_or_A,
        "i_ex_a":    I_ex.abs() * base_ex_A,
    }
