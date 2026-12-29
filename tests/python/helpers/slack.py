# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Which units share the slack of a lightsim2grid grid, set as its loaders do (1.4.0)."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from gpusim2grid._typing import LSGrid


def join_slack(grid: LSGrid, unit: int, weight: float, storage: bool = False) -> None:
    """Make a generator (or storage unit) share the slack with that raw weight."""
    if storage:
        grid.set_storage_slack_weight(unit, float(weight))
        grid.set_storage_can_join_slack(unit, True)
    else:
        grid.set_gen_slack_weight(unit, float(weight))
        grid.set_gen_can_join_slack(unit, True)


def set_gens_can_join_slack(grid: LSGrid, can_join: ArrayLike, weights: ArrayLike) -> None:
    """Whether each generator can join the slack, and its raw weight."""
    for g, (join, w) in enumerate(zip(np.asarray(can_join), np.asarray(weights), strict=True)):
        grid.set_gen_slack_weight(g, float(w))
        grid.set_gen_can_join_slack(g, bool(join))


def set_storages_can_join_slack(grid: LSGrid, can_join: ArrayLike, weights: ArrayLike) -> None:
    """:func:`set_gens_can_join_slack` for the storage units."""
    for s, (join, w) in enumerate(zip(np.asarray(can_join), np.asarray(weights), strict=True)):
        grid.set_storage_slack_weight(s, float(w))
        grid.set_storage_can_join_slack(s, bool(join))


def assert_same_system(moved: dict[str, Any], native: dict[str, Any], base_reference: int) -> None:
    """The ledger ``move_reference`` made of one whose reference was `base_reference` and
    lightsim2grid's own for the new one (``_ledger_skeleton``) pose the same system: the same J
    skeleton, bus maps and ordering constraints, up to the numbering of the unknowns and
    equations. lightsim2grid numbers them by bus, the reference's P row last and its Vm / Q pair
    after the others', where ``move_reference`` trades two indices. The one structural zero
    allowed: the former reference keeps its entry in the ``slack_absorbed`` column."""
    dim = len(native["J_outer"]) - 1
    assert len(moved["J_outer"]) - 1 == dim
    row, col = np.arange(dim), np.arange(dim)
    for perm, key in ((row, "p_row_of_bus"), (row, "q_row_of_bus"),
                      (col, "theta_col_of_bus"), (col, "vm_col_of_bus")):
        for a, b in zip(moved[key], native[key], strict=True):
            assert (a < 0) == (b < 0), key
            if a >= 0:
                perm[a] = b
    assert sorted(row) == sorted(col) == list(range(dim))

    def entries(led: dict[str, Any], r: np.ndarray, c: np.ndarray) -> set[tuple[int, int]]:
        ptr, idx = led["J_outer"], led["J_inner"]
        return {(int(r[i]), int(c[idx[k]])) for i in range(dim) for k in range(ptr[i], ptr[i + 1])}
    same = np.arange(dim)
    ours, theirs = entries(moved, row, col), entries(native, same, same)
    assert theirs <= ours
    assert ours - theirs <= {(native["p_row_of_bus"][base_reference], native["slack_col"])}
    for perm, buses, index in ((row, "p_buses", "p_rows"), (col, "theta_buses", "theta_cols")):
        assert (sorted((b, int(perm[i])) for b, i in zip(moved[buses], moved[index], strict=True))
                == sorted(zip(native[buses], native[index], strict=True))), buses
    for key in ("slack_col", "reference_bus", "ord_constraints_read", "ord_follow_ptr", "ord_lead_ptr"):
        assert np.array_equal(moved[key], native[key]), key
    assert list(moved["ord_in_order"]) == list(native["ord_in_order"])
    # the constraints name Vm columns, controller unknowns and custom rows
    for key in ("ord_follow", "ord_lead"):
        assert [int(col[i]) for i in moved[key]] == list(native[key]), key
