# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The batch's one-pass update of V (``update_V_fused_kernel``, angle then magnitude per bus) against the
single solve's two passes (``update_Va_kernel`` then ``update_Vm_kernel``): the same Newton iterates."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

import gpusim2grid._gpusim2grid as _cpp
from tests.python.helpers.common import parity_tol, requires_gpu

pytestmark = [
    requires_gpu,
    pytest.mark.skipif(bool(_cpp.is_fp32), reason="the parity bounds are FP64 ones"),
]


@pytest.fixture(scope="module", params=["case14", "case118", "case300"])
def solved(request: pytest.FixtureRequest) -> tuple[Any, ...]:
    import pandapower.networks as pn
    from lightsim2grid.network import init_from_pandapower
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = init_from_pandapower(getattr(pn, request.param)())
    n = grid.get_bus_vn_kv().shape[0]
    start = grid.dc_pf(np.ones(n, dtype=complex), 1, 1e-8)
    V = grid.ac_pf(start, 30, 1e-10)
    assert V.shape[0] > 0
    return (grid.get_Ybus_solver(), np.asarray(grid.get_Sbus_solver()), grid.get_slack_ids_solver(),
            grid.get_slack_weights_solver(), grid.get_pv_solver(), grid.get_pq_solver(),
            np.asarray(grid.get_V_solver()))


@pytest.mark.parametrize("angle_spread, n_iter", [(0.02, 3), (0.3, 1)], ids=["small_steps", "large_steps"])
def test_one_pass_update_gives_the_two_pass_iterates(solved, angle_spread, n_iter):
    """From a disturbed start. The first angle steps are below 0.25 rad in the first case (the Taylor branch
    of v_sincos, three iterations) and above it in the second (sincos; one iteration: far from the solution
    the next ones amplify the rounding)."""
    from gpusim2grid import AcPfGPU, InjectionSweepGPU
    tol = parity_tol("state")
    Ybus, Sbus, slack, w, pv, pq, V = solved
    rng = np.random.default_rng(3)
    free = np.ones(V.size, dtype=bool)
    free[np.asarray(slack)] = False                       # the angle reference keeps its angle
    mag = np.ones(V.size)
    mag[np.asarray(pq)] += rng.uniform(-0.02, 0.02, len(pq))  # |V| is fixed at the pv and slack buses
    V0 = V * mag * np.exp(1j * free * rng.uniform(-angle_spread, angle_spread, V.size))
    grid = (Ybus, V0, Sbus, slack, w, pv, pq)
    steps = []
    for k in range(1, n_iter + 1):
        single = AcPfGPU(grid, precision="fp64", max_iter=k, tol=1e-30, init_from_n_powerflow=False)
        two_pass = np.asarray(single.session.get_v())
        sweep = InjectionSweepGPU(grid, precision="fp64", nb_iter=k, max_iter_base=0,
                                  init_from_n_powerflow=False, batch_size=3)
        sweep.set_injections(np.tile(Sbus.real, (3, 1)), np.tile(Sbus.imag, (3, 1)), sn_mva=1.)
        sweep.compute()
        one_pass = sweep.V_results.to_numpy().reshape(3, -1)
        for row in one_pass:
            np.testing.assert_allclose(row, two_pass, rtol=0, atol=tol * max(1., np.abs(two_pass).max()))
        steps.append(np.abs(np.angle(two_pass / V0)).max())
    assert steps[0] > 1e-3                                # V did move
    assert (steps[0] > 0.25) == (angle_spread > 0.25)     # the branch the case is about
