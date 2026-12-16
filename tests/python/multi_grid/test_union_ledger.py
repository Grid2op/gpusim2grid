"""Step 1 of docs/dev_notes/multi_network_plan.md: the P grids' ledgers on one Jacobian pattern.

No GPU. ``_merge_ledgers`` extracts each grid's ledger (lightsim2grid's own augmented system) and
merges them on the union numbering of ``GridUnion``. What is pinned: P = 1 (and P identical grids)
is the grid's own ledger; for every grid p, its Jacobian placed on the union and completed by an
identity on the rows / columns it lacks is its own system, a permutation of ``J_p ⊕ I``, inside
the union pattern -- so one analysis serves every grid and each slot solves its grid's system.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from numpy.testing import assert_array_equal

from gpusim2grid import _gpusim2grid
from gpusim2grid._typing import LSGrid
from gpusim2grid.multi_grid import GridUnion
from tests.python.helpers.multi_grid import Snapshot

pytestmark = pytest.mark.skipif(
    not hasattr(_gpusim2grid, "_merge_ledgers"), reason="built without the lightsim2grid bridge"
)


def _merge(grids: list[LSGrid], outer: bool = False) -> tuple[GridUnion, dict[str, Any]]:
    union = GridUnion.build(grids)
    maps = [m.tolist() for m in union.solver_to_union]
    return union, _gpusim2grid._merge_ledgers(grids, maps, union.n_bus, outer=outer)  # pyright: ignore[reportPrivateUsage]


#: the series merged: (fixture, outer-loop ledgers)
SERIES = [("ieee14_day", False), ("ieee14_vc_day", False), ("ieee14_vc_outer_day", True)]


def _pattern(outer: list[int], inner: list[int]) -> set[tuple[int, int]]:
    return {(r, c) for r in range(len(outer) - 1) for c in inner[outer[r]:outer[r + 1]]}


def _by_name(day: list[Snapshot], name: str) -> LSGrid:
    return next(s.grid for s in day if s.name == name)


@pytest.mark.parametrize("n_copies", [1, 3])
def test_one_grid_is_its_own_ledger(ieee14_day, n_copies):
    grid = ieee14_day[0].grid
    _, u = _merge([grid] * n_copies)
    own = _gpusim2grid._ledger_skeleton(grid)  # pyright: ignore[reportPrivateUsage]
    for key in ("J_outer", "J_inner", "p_row_of_bus", "q_row_of_bus", "theta_col_of_bus", "vm_col_of_bus",
                "p_buses", "p_rows", "theta_buses", "theta_cols", "slack_col", "reference_bus"):
        assert u[key] == own[key], key
    for p in range(n_copies):
        assert u["row_of"][p] == list(range(u["dim_J"]))
        assert u["col_of"][p] == list(range(u["dim_J"]))
        assert u["absent"][p] == []


@pytest.mark.parametrize(("series", "outer"), SERIES)
def test_every_grid_solves_its_own_system(request, series, outer):
    grids = [s.grid for s in request.getfixturevalue(series)]
    _, u = _merge(grids, outer)
    dim = u["dim_J"]
    union_pattern = _pattern(u["J_outer"], u["J_inner"])
    expected_pattern: set[tuple[int, int]] = set()
    for p, grid in enumerate(grids):
        jp = sp.csr_matrix(grid.get_J_solver())
        n_rows, n_cols = jp.get_shape()
        row_of, col_of = np.asarray(u["row_of"][p]), np.asarray(u["col_of"][p])
        absent = u["absent"][p]
        assert len(row_of) == n_rows and len(col_of) == n_cols
        # a bijection of its rows / columns, completed by the absent pairs
        assert len(set(row_of.tolist()) | {r for r, _ in absent}) == dim
        assert len(set(col_of.tolist()) | {c for _, c in absent}) == dim
        coo = jp.tocoo()
        rows = np.concatenate([row_of[coo.row], [r for r, _ in absent]]).astype(np.int64)
        cols = np.concatenate([col_of[coo.col], [c for _, c in absent]]).astype(np.int64)
        vals = np.concatenate([coo.data, np.ones(len(absent))])
        mp = sp.csr_matrix((vals, (rows, cols)), shape=(dim, dim)).toarray()
        placed = set(zip(rows.tolist(), cols.tolist(), strict=True))
        assert placed <= union_pattern, f"grid {p}: an entry outside the union pattern"
        expected_pattern |= placed
        # the placed matrix is J_p on its rows / columns and the identity on the absent pairs
        assert_array_equal(mp[np.ix_(row_of, col_of)], jp.toarray())
        ar, ac = [r for r, _ in absent], [c for _, c in absent]
        assert_array_equal(mp[np.ix_(ar, ac)], np.eye(len(absent)))
        assert not mp[np.ix_(row_of, ac)].any() and not mp[np.ix_(ar, col_of)].any()
    # nothing in the union pattern that no grid uses
    assert union_pattern == expected_pattern


@pytest.mark.parametrize(("series", "outer"), SERIES)
def test_every_grid_keeps_its_diagonal(request, series, outer):
    """Each grid's own pivots (row i, column i) stay on the union's diagonal, so the own LU's
    static pivots and lightsim2grid's ordering constraints still name the grid's own pairs."""
    grids = [s.grid for s in request.getfixturevalue(series)]
    _, u = _merge(grids, outer)
    assert u["off_diagonal"] == [0] * len(grids)
    for p in range(len(grids)):
        assert u["row_of"][p] == u["col_of"][p]
        # what both lack is pinned on the diagonal
        has = set(u["row_of"][p])
        assert [(r, c) for r, c in u["absent"][p] if r not in has and c not in has] == [
            (k, k) for k in range(u["dim_J"]) if k not in has]


@pytest.mark.parametrize(("series", "outer"), SERIES)
def test_every_grid_keeps_its_ordering_constraints(request, series, outer):
    grids = [s.grid for s in request.getfixturevalue(series)]
    _, u = _merge(grids, outer)
    distinct = u["ord_n_constraints"]
    per_grid = [g["ord_n_constraints"] for g in u["grids"]]
    assert max(per_grid) <= distinct <= sum(per_grid)


@pytest.mark.parametrize(("series", "outer"), SERIES)
def test_the_bus_maps_agree_with_every_grid(request, series, outer):
    grids = [s.grid for s in request.getfixturevalue(series)]
    _, u = _merge(grids, outer)
    for g in u["grids"]:
        for key in ("p_row_of_bus", "q_row_of_bus", "theta_col_of_bus", "vm_col_of_bus"):
            own = np.asarray(g[key])
            has = own >= 0
            assert_array_equal(np.asarray(u[key])[has], own[has])


def test_a_group_is_keyed_by_its_controllers(ieee14_vc_day):
    """The pair's group has a second controller: its custom rows and Q columns are the single
    remote regulator's plus one, whatever order lightsim2grid gives them in."""
    by = {s.name: i for i, s in enumerate(ieee14_vc_day)}
    _, u = _merge([s.grid for s in ieee14_vc_day])
    one, pair = u["grids"][by["remote"]], u["grids"][by["remote_pair"]]
    assert one["vc_reg_bus"] == pair["vc_reg_bus"]
    assert set(one["vc_q_col"]) < set(pair["vc_q_col"])
    rows_one = {*one["vc_v_rows"], *(r for rs in one["vc_share_rows"] for r in rs)}
    rows_pair = {*pair["vc_v_rows"], *(r for rs in pair["vc_share_rows"] for r in rs)}
    assert rows_one < rows_pair
    assert rows_pair == set(pair["vc_q_col"])   # each custom row on its controller's diagonal
    # the single regulator's grid pins the second controller's row and column on the diagonal
    ((extra,),) = [set(pair["vc_q_col"]) - set(one["vc_q_col"])]
    assert (extra, extra) in u["absent"][by["remote"]]


def test_a_bus_split_adds_its_rows_to_the_others_as_absent(ieee14_day):
    base, split = _by_name(ieee14_day, "base"), _by_name(ieee14_day, "bus_split")
    union, u = _merge([base, split])
    new_bus = union.bus_keys.index(("VL4", 1))
    assert u["dim_J"] == len(base.get_J_solver().indptr) - 1 + 2
    keys_r, keys_c = u["row_keys"], u["col_keys"]
    pairs = {(tuple(keys_r[r]), tuple(keys_c[c])) for r, c in u["absent"][0]}
    # P with theta, Q with Vm of the new bus (kinds: 0 P, 1 Q, 2 theta, 3 Vm)
    assert pairs == {((0, new_bus, 0), (2, new_bus, 0)), ((1, new_bus, 0), (3, new_bus, 0))}
    assert u["absent"][1] == []


def test_a_generator_off_frees_its_bus_voltage(ieee14_day):
    base, off = _by_name(ieee14_day, "base"), _by_name(ieee14_day, "gen_off")
    union, u = _merge([base, off])
    assert u["dim_J"] == len(off.get_J_solver().indptr) - 1
    ((r, c),) = u["absent"][0]
    q_key, vm_key = u["row_keys"][r], u["col_keys"][c]
    assert q_key[0] == 1 and vm_key[0] == 3 and q_key[1] == vm_key[1]
    assert union.bus_keys[q_key[1]] == ("VL3", 0)
    assert u["absent"][1] == []


def test_the_slack_column_is_shared(ieee14_day):
    grids = [s.grid for s in ieee14_day]
    _, u = _merge(grids)
    assert u["slack_col"] >= 0
    for p, grid in enumerate(grids):
        own = _gpusim2grid._ledger_skeleton(grid)  # pyright: ignore[reportPrivateUsage]
        assert u["col_of"][p][own["slack_col"]] == u["slack_col"]
    assert u["reference_bus"] == 0


def test_a_map_of_the_wrong_size_is_refused(ieee14_day):
    grid = ieee14_day[0].grid
    union = GridUnion.build([grid])
    with pytest.raises(ValueError, match="solver_to_union"):
        _gpusim2grid._merge_ledgers([grid], [union.solver_to_union[0].tolist()[:-1]], union.n_bus)  # pyright: ignore[reportPrivateUsage]
