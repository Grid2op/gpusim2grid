# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/scenario_sweep/test_gen_v_regulated_bus.py`` that other tests use.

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


GEN_REMOTE, OWN_BUS, REG_BUS = 3, 7, 9      # case14: gen 3 on bus 7 regulates bus 9


NB_ITER, TOL = 20, 1e-11


def _remote_case14(v_target: float | None = None) -> tuple[LSGrid, ComplexArray]:
    """Solved case14 with gen 3 (bus 7) remotely regulating bus 9, optionally
    at another set-point (the one-off reference of a batch row)."""
    pytest.importorskip("pandapower")
    import pandapower.networks as pn
    from lightsim2grid.gridmodel import init_from_pandapower
    from lightsim2grid.lightsim2grid_cpp import AlgorithmType
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = cast("pandapowerNet", pn.case14())
        model = init_from_pandapower(net)
    if not hasattr(model, "set_gen_regulated_bus"):
        pytest.skip("this lightsim2grid build has no set_gen_regulated_bus")
    model.set_gen_regulated_bus(GEN_REMOTE, REG_BUS)
    if v_target is not None:
        model.change_v_gen(GEN_REMOTE, float(v_target))     # pu
    model.tell_solver_need_reset()
    model.change_algorithm(AlgorithmType.NR_KLU)
    V = model.ac_pf(np.ones(net.bus.shape[0], dtype=complex), 40, TOL)
    assert V.shape[0] > 0, "lightsim2grid diverged"
    return model, V
