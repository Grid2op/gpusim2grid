"""Step 0 of docs/dev_notes/multi_network_plan.md: the P grids matched on one union numbering.

No GPU. Buses are keyed (substation name, local bus index), branches by name; a grid's solver
buses map into the union, and the union is grid 0's solver buses first, in order (so P = 1 is the
identity), then what the later grids add.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from gpusim2grid._typing import LSGrid
from gpusim2grid.multi_grid import BusKey, GridKeys, GridUnion, grid_keys
from tests.python.helpers.multi_grid import Snapshot


def _by_name(day: list[Snapshot], name: str) -> LSGrid:
    return next(s.grid for s in day if s.name == name)


def _solver_bus_keys(grid: LSGrid) -> list[BusKey]:
    """The key of each of ``grid``'s solver buses, in solver order."""
    keys = grid_keys(grid)
    to_solver = np.asarray(grid.id_me_to_ac_solver())
    out: list[BusKey | None] = [None] * int((to_solver >= 0).sum())
    for grid_bus, solver_bus in enumerate(to_solver):
        if solver_bus >= 0:
            out[solver_bus] = keys.buses[grid_bus]
    assert all(k is not None for k in out)
    return [k for k in out if k is not None]


def test_single_grid_is_the_identity(ieee14_day):
    grid = ieee14_day[0].grid
    union = GridUnion.build([grid])
    n_solver = len(_solver_bus_keys(grid))
    assert union.n_grids == 1
    assert union.n_bus == n_solver
    assert_array_equal(union.solver_to_union[0], np.arange(n_solver))
    assert list(union.bus_keys) == _solver_bus_keys(grid)
    assert_array_equal(union.branch_to_union[0], np.arange(union.n_branch))


def test_identical_grids_share_everything(ieee14_day):
    grid = ieee14_day[0].grid
    union = GridUnion.build([grid, grid])
    assert union.n_bus == GridUnion.build([grid]).n_bus
    assert_array_equal(union.solver_to_union[0], union.solver_to_union[1])
    assert_array_equal(union.branch_to_union[0], union.branch_to_union[1])


def test_every_grid_maps_back_to_its_own_keys(ieee14_day):
    grids = [s.grid for s in ieee14_day]
    union = GridUnion.build(grids)
    for p, grid in enumerate(grids):
        keys = _solver_bus_keys(grid)
        assert [union.bus_keys[u] for u in union.solver_to_union[p]] == keys
        names = [("line", n) for n in grid.get_line_names()] + [("trafo", n) for n in grid.get_trafo_names()]
        assert [union.branch_keys[u] for u in union.branch_to_union[p]] == names
        present = union.present(p)
        assert present.sum() == len(keys)
        assert present[union.solver_to_union[p]].all()


def test_grid_zero_comes_first(ieee14_day):
    grids = [s.grid for s in ieee14_day]
    union = GridUnion.build(grids)
    n0 = len(_solver_bus_keys(grids[0]))
    assert_array_equal(union.solver_to_union[0], np.arange(n0))


def test_a_bus_split_adds_one_union_bus(ieee14_day):
    base, split = _by_name(ieee14_day, "base"), _by_name(ieee14_day, "bus_split")
    union = GridUnion.build([base, split])
    assert union.n_bus == len(_solver_bus_keys(base)) + 1
    new = union.bus_keys.index(("VL4", 1))
    assert not union.present(0)[new]
    assert union.present(1)[new]


def test_a_line_out_keeps_its_union_branch(ieee14_day):
    base, out = _by_name(ieee14_day, "base"), _by_name(ieee14_day, "line_out")
    union = GridUnion.build([base, out])
    assert union.n_branch == len(union.branch_to_union[0])
    assert_array_equal(union.branch_to_union[0], union.branch_to_union[1])


def test_a_duplicate_key_is_refused(ieee14_day):
    grid = ieee14_day[0].grid

    def same_key_everywhere(g: LSGrid) -> GridKeys:
        keys = grid_keys(g)
        return GridKeys(buses=(("S", 0),) * len(keys.buses), lines=keys.lines, trafos=keys.trafos)

    with pytest.raises(ValueError, match="key"):
        GridUnion.build([grid], keys=same_key_everywhere)
