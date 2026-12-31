# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Branch ends opened and closed one by one, for the topology-action tests: with lightsim2grid's own
calls (``_set_ends``, the reference's side) and as an ``Action`` (``_action``, the batch's)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

from gpusim2grid.actions import Action
from tests.python.helpers.topo import MAX_IT, TOL

if TYPE_CHECKING:
    from lightsim2grid.lightsim2grid_cpp import LineInfo, LSGrid, TrafoInfo


def _el(grid: LSGrid, kind: str, el: int) -> LineInfo | TrafoInfo:
    return grid.get_lines()[el] if kind == "line" else grid.get_trafos()[el]


def _set_ends(grid: LSGrid, kind: str, el: int, ends: Mapping[int, int | None]) -> None:
    """lightsim2grid's calls putting each end of a branch on a global bus (None: open)."""
    name = "powerline" if kind == "line" else "trafo"
    synch = bool(grid.get_synch_status_both_side())
    grid.set_synch_status_both_side(False)
    for side, bus in ends.items():
        if bus is None:
            getattr(grid, f"deactivate_{name}_side{side}")(el)
        else:
            getattr(grid, f"reactivate_{name}_side{side}")(el)
            getattr(grid, f"change_bus{side}_{name}")(el, bus)
    grid.set_synch_status_both_side(synch)


def _solve(grid: LSGrid) -> LSGrid:
    grid.tell_solver_need_reset()
    assert grid.ac_pf(np.ones(grid.total_bus(), dtype=complex), MAX_IT, TOL).size > 0, "base case diverged"
    return grid


def _subs(grid: LSGrid, kind: str, el: int) -> dict[int, int]:
    """The branch's substations, which are its base buses (local bus 1)."""
    b = _el(grid, kind, el)
    return {1: int(b.sub1_id), 2: int(b.sub2_id)}


def _action(kind: str, el: int, buses: dict[int, int]) -> Action:
    return Action(**{f"{kind}_bus{side}": {el: bus} for side, bus in buses.items()})
