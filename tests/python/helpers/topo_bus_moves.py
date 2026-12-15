# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/topology_actions/test_topo_bus_moves.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tests.python.helpers.topo import (
    ElementRef,
    bus2,
)

if TYPE_CHECKING:
    from lightsim2grid.lightsim2grid_cpp import LSGrid

    from gpusim2grid.actions import Action


def _branch_ends(grid: LSGrid, sub: int) -> list[ElementRef]:
    """[(kind, element id)] of the branch ends standing on substation ``sub`` (base bus)."""
    ends: list[ElementRef] = []
    for el in grid.get_lines():
        if el.bus1_id == sub:
            ends.append(("line_bus1", el.id))
        if el.bus2_id == sub:
            ends.append(("line_bus2", el.id))
    for t in grid.get_trafos():
        if t.bus1_id == sub:
            ends.append(("trafo_bus1", t.id))
        if t.bus2_id == sub:
            ends.append(("trafo_bus2", t.id))
    return ends


def _move(grid: LSGrid, sub: int, elements: list[ElementRef]) -> Action:
    from gpusim2grid.actions import Action

    kw: dict[str, dict[int, int]] = {}
    for kind, el in elements:
        kw.setdefault(kind, {})[int(el)] = bus2(grid, sub)
    return Action(**kw)
