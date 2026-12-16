# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/contingency/test_stranded_controller.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

if TYPE_CHECKING:
    from pandapower.auxiliary import pandapowerNet

    from gpusim2grid._typing import ComplexArray, LSGrid

    #: mutates a freshly loaded case14 (its pandapower net and lightsim2grid model)
    Setup = Callable[[pandapowerNet, LSGrid], None]


REG_BUS = 9         # ... regulating bus 9, remotely


LEAF_BUS = 7


TRAFO_BEHIND = 3    # buses 6-7: the controller's own bus is behind it


MAX_IT, TOL = 40, 1e-11


GROUP_VSET = 1.09


def _group_of_two(model_setup: Callable[[LSGrid, list[int]],
                                        None] | None = None) -> tuple[LSGrid, ComplexArray, list[int]]:
    """case14 with a second generator on bus 7, both generators of bus 7
    regulating bus 9: ONE voltage-control group of two controllers (lightsim2grid's
    TestStrandedRemoteGroup). Returns (model, V, gen_ids)."""
    pp = pytest.importorskip("pandapower")
    import pandapower.networks as pn
    from lightsim2grid.gridmodel import init_from_pandapower
    from lightsim2grid.lightsim2grid_cpp import AlgorithmType

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = cast("pandapowerNet", pn.case14())
        pp.create_gen(net, LEAF_BUS, p_mw=0., vm_pu=GROUP_VSET, min_q_mvar=-10., max_q_mvar=30.)
        model = init_from_pandapower(net)
    gen_ids = [g.id for g in model.get_generators() if g.bus_id == LEAF_BUS]
    assert len(gen_ids) == 2
    for g in gen_ids:
        model.set_gen_regulated_bus(g, REG_BUS)
    if model_setup is not None:
        model_setup(model, gen_ids)
    model.tell_solver_need_reset()
    model.change_algorithm(AlgorithmType.NR_KLU)
    V = model.ac_pf(np.ones(net.bus.shape[0], dtype=complex), MAX_IT, TOL)
    assert V.shape[0] > 0, "lightsim2grid diverged"
    return model, V, gen_ids
