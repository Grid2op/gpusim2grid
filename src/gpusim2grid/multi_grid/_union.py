# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""P grids matched on one union numbering (docs/dev_notes/multi_network_plan.md, § 3.1).

The grids of a multi-grid analysis (snapshots of one network) number their buses and elements
each their own way: lightsim2grid's solver buses are a compact numbering of the *connected* buses
of each grid. They are matched here through stable keys -- a bus by (substation name, local bus
index), a branch by its name -- never by position.

The matching decides only the union's size, never a result: each grid's data is placed on its
own union indices consistently, so two buses keyed differently only cost union entries.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from .._typing import BoolArray, IntArray, LSGrid

__all__ = ["BranchKey", "BusKey", "GridKeys", "GridUnion", "grid_keys"]

#: a bus: (substation name, local bus index in it, from 0)
BusKey = tuple[str, int]
#: a branch: its kind and its name (lines then trafos, lightsim2grid's branch order)
BranchKey = tuple[Literal["line", "trafo"], str]


@dataclass(frozen=True)
class GridKeys:
    """The keys of one grid's buses (one per grid bus id, connected or not) and branches."""

    buses: tuple[BusKey, ...]
    lines: tuple[str, ...]
    trafos: tuple[str, ...]


def grid_keys(grid: LSGrid) -> GridKeys:
    """The default keys: a bus by (substation, local index), a branch by name.

    lightsim2grid numbers grid bus ``b`` as substation ``b % n_sub``, local bus ``b // n_sub``
    (``init_from_pypowsybl``: the substations are the voltage levels). A grid without names
    (``init_from_pandapower``) is keyed by ids: its substation and branch indices.
    """
    n_sub = grid.get_n_sub()
    subs = [str(s) for s in grid.get_substation_names()]
    if len(subs) != n_sub:
        subs = [str(s) for s in range(n_sub)]
    buses = tuple((subs[b % n_sub], b // n_sub) for b in range(grid.total_bus()))
    lines = [str(n) for n in grid.get_line_names()]
    trafos = [str(n) for n in grid.get_trafo_names()]
    if len(lines) != len(grid.get_lines()):
        lines = [str(i) for i in range(len(grid.get_lines()))]
    if len(trafos) != len(grid.get_trafos()):
        trafos = [str(i) for i in range(len(grid.get_trafos()))]
    return GridKeys(buses=buses, lines=tuple(lines), trafos=tuple(trafos))


def _first_seen_union(
    keys_per_grid: Sequence[Sequence[BusKey]] | Sequence[Sequence[BranchKey]], what: str
) -> tuple[list[BusKey | BranchKey], list[IntArray]]:
    """Union of the keys in first-seen order, and each grid's map into it."""
    index: dict[BusKey | BranchKey, int] = {}
    maps: list[IntArray] = []
    for p, keys in enumerate(keys_per_grid):
        if len(set(keys)) != len(keys):
            raise ValueError(f"grid {p}: two of its {what} share a key")
        maps.append(np.array([index.setdefault(k, len(index)) for k in keys], dtype=np.int64))
    return list(index), maps


@dataclass(frozen=True)
class GridUnion:
    """The union numbering of P grids.

    ``bus_keys`` are the union buses: every key some grid has a solver bus on, grid 0's solver
    buses first and in order (P = 1 is the identity), then each later grid's new ones.
    ``solver_to_union[p][s]`` is grid p's solver bus ``s`` in the union, its spare buses (its
    strategies' bus moves) after its solver buses, keyed like the others: a bus one snapshot
    splits off and another already has connected is one union bus; ``branch_to_union[p][c]``
    grid p's branch ``c`` (lines then trafos) -- a branch out of service keeps its union branch.
    """

    bus_keys: tuple[BusKey, ...]
    branch_keys: tuple[BranchKey, ...]
    solver_to_union: tuple[IntArray, ...]
    branch_to_union: tuple[IntArray, ...]

    @property
    def n_grids(self) -> int:
        return len(self.solver_to_union)

    @property
    def n_bus(self) -> int:
        return len(self.bus_keys)

    @property
    def n_branch(self) -> int:
        return len(self.branch_keys)

    def present(self, p: int) -> BoolArray:
        """The union buses grid ``p`` has (one of its solver buses)."""
        out = np.zeros(self.n_bus, dtype=bool)
        out[self.solver_to_union[p]] = True
        return out

    @classmethod
    def build(cls, grids: Sequence[LSGrid], keys: Callable[[LSGrid], GridKeys] = grid_keys,
              spares: Sequence[Sequence[int]] | None = None) -> GridUnion:
        """Match ``grids`` (solved or not: only their buses' connection matters) by ``keys``;
        ``spares[p]``: grid p's spare buses (grid bus ids no solver bus of it is), appended after
        its solver buses in that order."""
        if not grids:
            raise ValueError("no grid")
        if spares is not None and len(spares) != len(grids):
            raise ValueError(f"one spare-bus list per grid: {len(grids)} grids, {len(spares)} lists")
        solver_keys: list[list[BusKey]] = []
        branch_keys: list[list[BranchKey]] = []
        for p, grid in enumerate(grids):
            k = keys(grid)
            to_solver = np.asarray(grid.id_me_to_ac_solver(), dtype=np.int64)
            if to_solver.shape[0] != len(k.buses):
                raise ValueError(f"grid {p}: {len(k.buses)} bus keys for {to_solver.shape[0]} buses")
            connected = np.flatnonzero(to_solver >= 0)
            ordered: list[BusKey] = [k.buses[0]] * connected.shape[0]
            for grid_bus in connected:
                ordered[int(to_solver[grid_bus])] = k.buses[int(grid_bus)]
            for g in spares[p] if spares is not None else ():
                if not 0 <= int(g) < len(k.buses) or to_solver[int(g)] >= 0:
                    raise ValueError(f"grid {p}: spare bus {g} is not a disconnected bus of the grid")
                ordered.append(k.buses[int(g)])
            solver_keys.append(ordered)
            line_keys: list[BranchKey] = [("line", n) for n in k.lines]
            trafo_keys: list[BranchKey] = [("trafo", n) for n in k.trafos]
            branch_keys.append(line_keys + trafo_keys)
        bus_union, bus_maps = _first_seen_union(solver_keys, "buses")
        branch_union, branch_maps = _first_seen_union(branch_keys, "branches")
        return cls(
            bus_keys=tuple(bus_union),  # pyright: ignore[reportArgumentType]  # buses only
            branch_keys=tuple(branch_union),  # pyright: ignore[reportArgumentType]  # branches only
            solver_to_union=tuple(bus_maps),
            branch_to_union=tuple(branch_maps),
        )
