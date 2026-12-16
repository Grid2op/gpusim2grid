# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/contingency/test_handle_disconnected_grid.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

if TYPE_CHECKING:
    from pandapower.auxiliary import pandapowerNet

    from gpusim2grid._typing import ComplexArray, LSGrid


def _solved_spur_grid(distributed_slack: bool = False) -> tuple[LSGrid, int, int, int]:
    """case14 + a radial spur bus (one line, one load); ac-solved with NR_KLU.

    Returns (grid, n_bus_model, spur_line_id, spur_bus_id). Tripping the spur
    line islands exactly the spur bus (the largest component is the original
    grid). With ``distributed_slack`` a 2nd ext_grid sits ON the spur bus, so the
    trip strands a NON-reference distributed-slack participant — the case the GPU
    handles by identity-masking its P-row (auto-rescaling the live weights).
    """
    pp = pytest.importorskip("pandapower")
    import pandapower.networks as pn
    from lightsim2grid.lightsim2grid_cpp import AlgorithmType
    from lightsim2grid.network import init_from_pandapower

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = cast("pandapowerNet", pn.case14())
        spur_bus = pp.create_bus(net, vn_kv=float(net.bus.vn_kv.iloc[0]))
        pp.create_line_from_parameters(
            net, from_bus=0, to_bus=spur_bus, length_km=1.0,
            r_ohm_per_km=0.05, x_ohm_per_km=0.2, c_nf_per_km=0.0, max_i_ka=1.0)
        pp.create_load(net, bus=spur_bus, p_mw=5.0, q_mvar=2.0)
        if distributed_slack:
            pp.create_ext_grid(net, bus=spur_bus, vm_pu=1.0, va_degree=0.0,
                               slack_weight=1.0)
            net.ext_grid.loc[0, "slack_weight"] = 1.0
            pp.runpp(net, distributed_slack=True)
        else:
            pp.runpp(net)

        spur_line_id = len(net.line) - 1   # spur is the last line (lines-then-trafos)
        grid = init_from_pandapower(net)
        grid.change_algorithm(AlgorithmType.NR_KLU)
        n_bus = grid.get_bus_vn_kv().shape[0]
        v0 = grid.dc_pf(np.ones(n_bus, dtype=complex), 1, 1e-6)
        grid.ac_pf(v0.copy(), 30, 1e-10)
    return grid, n_bus, spur_line_id, spur_bus


def _ls2g_masked_reference(grid: LSGrid, n_bus: int, spur_line_id: int) -> ComplexArray:
    """lightsim2grid's own handle_disconnected_grid solve (masked buses → 0)."""
    from lightsim2grid.contingencyAnalysis import ContingencyAnalysisCPP

    ca = ContingencyAnalysisCPP(grid)
    ca.handle_disconnected_grid = True
    ca.add_n1(int(spur_line_id))
    ca.compute(np.ones(n_bus, dtype=complex), 30, 1e-10)
    return np.asarray(ca.get_voltages())[0]
