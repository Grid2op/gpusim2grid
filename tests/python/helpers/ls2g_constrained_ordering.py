# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/linear_solver/test_ls2g_constrained_ordering.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, cast

import numpy as np

from tests.python.helpers.slack import set_gens_can_join_slack

if TYPE_CHECKING:
    from pandapower.auxiliary import pandapowerNet

    from gpusim2grid._typing import LSGrid


MAX_IT: int = 30


TOL_MVA: float = 1e-8


def _case14_remote_group() -> LSGrid:
    """case14, its generators short of reactive power, the bus 8 generator regulating
    bus 7 remotely: a VoltageControl group, whose rows the outer loops switch by value
    (the case lightsim2grid declares ordering constraints for)"""
    import pandapower.networks as pn
    from lightsim2grid.network import init_from_pandapower
    net = cast("pandapowerNet", pn.case14())
    net.gen["min_q_mvar"] = -15.
    net.gen["max_q_mvar"] = 15.
    net.gen.loc[net.gen.bus == 7, ["min_q_mvar", "max_q_mvar"]] = (-300., 300.)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        grid = init_from_pandapower(net)
    nb_gen = len(grid.get_generators())
    grid.set_gen_p_limits(np.zeros(nb_gen), np.full(nb_gen, 300.))
    set_gens_can_join_slack(grid, [True] * nb_gen, np.full(nb_gen, 300.))
    gen_id = next(g.id for g in grid.get_generators() if g.bus_id == 7)
    grid.set_gen_regulated_bus(gen_id, 6)
    grid.change_algorithm("NROuter_KLU")
    assert grid.ac_pf(np.full(grid.total_bus(), 1.04 + 0j), MAX_IT, TOL_MVA).size > 0
    return grid
