# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Where a new busbar starts in a strategy started from its contingency (``strategy_warm_start``): at its
substation's voltage after the contingency, not at the base case's."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from gpusim2grid.actions import Action, current_buses, element_substations
from tests.python.helpers.common import requires_gpu
from tests.python.helpers.topo import MAX_IT, batch_V_global, bus2, case14, make_ca, oracle
from tests.python.helpers.topo_branch_ends import _set_ends, _solve

if TYPE_CHECKING:
    from lightsim2grid.lightsim2grid_cpp import LSGrid

    from gpusim2grid import MultiGridContingencyAnalysisGPU
    from gpusim2grid._typing import ComplexArray

pytestmark = requires_gpu

SUB: int = 3  # (0-based) five branches and a load, no generator
CTGS: list[list[int]] = [[0], [2], [3]]  # each moves SUB's angle by degrees

SETTINGS = [pytest.param(dict(linear_solver=s, scheduling="continuous"), id=s) for s in ("cudss", "own_lu")]


def _all_to_busbar_2(grid: LSGrid, sub: int) -> Action:
    """Every connected element of ``sub`` on its busbar 2: the same network, a bus renamed."""
    now = current_buses(grid)
    fields: dict[str, dict[int, int]] = {}
    for (name, el), s in element_substations(grid).items():
        if s == sub and now[(name, el)] >= 0:
            fields.setdefault(name, {})[el] = bus2(grid, sub)
    return Action(**fields)


def _check(V: ComplexArray, iterations: Any, status: Any, sub: int, new: int, atol: float) -> None:
    """V: the contingencies' rows, then their strategies', on the global buses."""
    n = len(CTGS)
    assert not np.any(status)
    # the contingency does move the substation: the base case is no start for it
    assert np.abs(np.angle(V[:n, sub])).min() > 0.05
    others = [b for b in range(14) if b != sub]
    np.testing.assert_allclose(V[n:, new], V[:n, sub], atol=atol, rtol=0)
    np.testing.assert_allclose(V[n:, others], V[:n, others], atol=atol, rtol=0)
    assert np.min(iterations[:n]) > 1
    # solved from the start: a round checks the residual after one iteration
    assert np.max(iterations[n:]) <= 1, iterations


@pytest.mark.parametrize("settings", SETTINGS)
def test_a_substation_moved_to_its_other_busbar(settings: dict[str, Any], solver_atol: float):
    grid = case14()
    ca = make_ca(grid, settings, batch_size=8)
    ca.add_contingencies_by_branch_id(CTGS)
    ca.set_actions([_all_to_busbar_2(grid, SUB)])
    ca.add_strategies([(c, [0]) for c in range(len(CTGS))])
    ca.compute()
    V = batch_V_global(ca, 2 * len(CTGS), grid.total_bus())
    _check(V, ca.get_row_iterations(), ca.get_row_status(), SUB, bus2(grid, SUB), solver_atol)


def _case14_split() -> LSGrid:
    """case14 with busbar 2 of substation 5 in use (lines 7 and 8 on it)."""
    grid = case14()
    for line in (7, 8):
        _set_ends(grid, "line", line, {1: bus2(grid, 5)})
    _solve(grid)
    return grid


def _V_of(mg: MultiGridContingencyAnalysisGPU, p: int, grid: LSGrid) -> ComplexArray:
    """Grid ``p``'s rows, on its global buses."""
    V_p = np.asarray(mg.get_V(p))
    V = np.full((V_p.shape[0], grid.total_bus()), np.nan + 0j)
    V[:, mg.batch_bus_ids(p)] = V_p
    return V


def _two_grids(**settings: Any) -> tuple[MultiGridContingencyAnalysisGPU, list[LSGrid]]:
    """Two grids that number their buses differently: the first one's new busbar comes before the busbar
    only the second one has in use, in the union, and the second one's own new busbar after it."""
    from gpusim2grid import MultiGridContingencyAnalysisGPU

    grids = [case14(), _case14_split()]
    mg = MultiGridContingencyAnalysisGPU(grids, nb_iter=MAX_IT, batch_size=8, linear_solver="own_lu",
                                         **settings)
    mg.add_contingencies_by_branch_id([CTGS, CTGS])
    mg.set_actions([[_all_to_busbar_2(g, SUB)] for g in grids])
    mg.add_strategies([[(c, [0]) for c in range(len(CTGS))]] * 2)
    mg.compute()
    return mg, grids


def test_on_each_grid_of_several(solver_atol: float):
    mg, grids = _two_grids()
    for p, grid in enumerate(grids):
        _check(_V_of(mg, p, grid), mg.get_row_iterations(p), mg.get_row_status(p), SUB, bus2(grid, SUB),
               solver_atol)


@pytest.mark.parametrize("warm", [False, True])
def test_only_the_unused_busbar_is_masked(warm: bool, solver_atol: float):
    """On every row of every grid the buses lightsim2grid has, and no other: a contingency's row masks
    its own grid's new busbar, not the one another grid numbers alike."""
    mg, grids = _two_grids(strategy_warm_start=warm)
    for p, grid in enumerate(grids):
        V = _V_of(mg, p, grid)
        assert not np.any(mg.get_row_status(p))
        for c, branches in enumerate(CTGS):
            ref, _ = oracle(grid, branches=branches)
            assert ref is not None
            np.testing.assert_array_equal(np.isfinite(V[c]), ref != 0)
            np.testing.assert_allclose(V[c][ref != 0], ref[ref != 0], atol=solver_atol, rtol=0)
            strategy = V[len(CTGS) + c]
            moved = ref.copy()
            moved[[SUB, bus2(grid, SUB)]] = moved[[bus2(grid, SUB), SUB]]
            np.testing.assert_array_equal(np.isfinite(strategy), moved != 0)
            np.testing.assert_allclose(strategy[moved != 0], moved[moved != 0], atol=solver_atol, rtol=0)
