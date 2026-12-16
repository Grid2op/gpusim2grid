# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/base_case/test_augmented_features.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

if TYPE_CHECKING:
    from pandapower.auxiliary import pandapowerNet

    from gpusim2grid._typing import LSGrid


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
