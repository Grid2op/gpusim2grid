# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/topology_actions/test_topo_outer_warm_start.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np

from gpusim2grid.actions import Action
from tests.python.helpers.slack import set_gens_can_join_slack

if TYPE_CHECKING:
    from lightsim2grid.lightsim2grid_cpp import LSGrid
    from pandapower.auxiliary import pandapowerNet



OUTER: str = "NROuter_KLU"


MAX_IT: int = 30


TOL_MVA: float = 1e-8  # lightsim2grid's tol is in MVA


def _splits(grid: LSGrid) -> list[Action]:
    """Every other branch end of the three most connected substations moved to busbar 2."""
    from tests.python.helpers.topo_bus_moves import _branch_ends, _move

    subs: list[int] = sorted(range(grid.get_n_sub()), key=lambda s: -len(_branch_ends(grid, s)))
    return [_move(grid, s, _branch_ends(grid, s)[1::2]) for s in subs[:3]]


# ---- generator moves under the outer loops ----------------------------------------------------
def _case14_gen_moves() -> LSGrid:
    """The two-busbar outer-loop case14 whose generators 1-3 take no part in the slack (a slack
    participant does not move, in lightsim2grid either): generator 0 and the slack share it."""
    import pandapower.networks as pn

    from tests.python.helpers.topo import _two_busbars

    net = cast("pandapowerNet", pn.case14())
    net.gen["min_q_mvar"] = -15.0
    net.gen["max_q_mvar"] = 15.0
    grid: LSGrid = _two_busbars(net)
    n_gen: int = len(grid.get_generators())
    grid.set_gen_p_limits(np.zeros(n_gen), np.full(n_gen, 300.0))
    participates: list[bool] = [g.id == 0 or g.is_slack for g in grid.get_generators()]
    set_gens_can_join_slack(grid, participates, np.full(n_gen, 300.0))
    grid.change_algorithm(OUTER)
    grid.tell_solver_need_reset()
    assert grid.ac_pf(np.full(grid.total_bus(), 1.04 + 0j), MAX_IT, TOL_MVA).size > 0
    return grid


def _gen_moves(grid: LSGrid) -> list[Action]:
    """Generators 1-3 each moved to busbar 2 of their substation with one branch end (a new bus
    the generator holds PV, its former one left PQ)."""
    from tests.python.helpers.topo_bus_moves import _branch_ends, _move

    out: list[Action] = []
    for gen in (grid.get_generators()[g] for g in (1, 2, 3)):
        out.append(_move(grid, gen.bus_id, [("gen_bus", int(gen.id)), _branch_ends(grid, gen.bus_id)[0]]))
    return out
