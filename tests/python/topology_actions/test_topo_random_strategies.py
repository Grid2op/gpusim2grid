# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.


"""Strategies whose actions contradict each other, and random strategies (branch ends opened, closed,
swapped, moved, loads moved, on grids that hold branches open) against lightsim2grid."""

from __future__ import annotations

import copy
from collections import defaultdict
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from gpusim2grid.actions import (
    DISCONNECTED,
    OTHER_END,
    Action,
    ElementRef,
    current_buses,
    element_substations,
)
from tests.python.helpers.common import requires_gpu
from tests.python.helpers.topo import (
    MAX_IT,
    TOL,
    assert_row_matches,
    batch_V_global,
    bus2,
    ca_settings,
    case14,
    make_ca,
    oracle,
)
from tests.python.helpers.topo_branch_ends import _action, _set_ends, _solve, _subs

if TYPE_CHECKING:
    from lightsim2grid.lightsim2grid_cpp import LSGrid

pytestmark = requires_gpu

LINE: int = 2  # 1-2 (0-based), in a mesh
LOAD: int = 3
#: pu: a bus below it is at the other root of its equations (a new busbar fed by one branch alone has
#: V = 0 for one), approached too slowly to be compared
COLLAPSED: float = 0.3
CTG: int = 5  # a contingency of the several-grids test, whose lines are numbered otherwise


def _contradictions(grid: LSGrid) -> dict[str, tuple[Action, Action]]:
    """Two actions that do not agree on one element, one of them asking for what the grid already
    has. Line ``LINE`` is open at end 2."""
    subs = _subs(grid, "line", LINE)
    load = grid.get_loads()[LOAD]
    ratio = float(grid.get_trafos()[0].ratio)
    return {
        "load_kept_and_moved": (Action(load_bus={LOAD: int(load.bus_id)}),
                                Action(load_bus={LOAD: bus2(grid, int(load.sub_id))})),
        "open_end_kept_open_and_closed": (_action("line", LINE, {2: DISCONNECTED}),
                                          _action("line", LINE, {2: subs[2]})),
        "closed_end_kept_and_opened": (_action("line", LINE, {1: subs[1]}),
                                       _action("line", LINE, {1: DISCONNECTED})),
        "ratio_kept_and_changed": (Action(trafo_ratio={0: ratio}), Action(trafo_ratio={0: 1.05 * ratio})),
    }


@pytest.mark.parametrize("name", ["load_kept_and_moved", "open_end_kept_open_and_closed",
                                  "closed_end_kept_and_opened", "ratio_kept_and_changed"])
def test_actions_that_contradict_each_other_are_refused(name: str):
    """In either order, and never one of them silently dropped; each alone runs, and an action
    repeated is no contradiction. ``Action.combine`` refuses the same pairs."""
    grid = case14()
    _set_ends(grid, "line", LINE, {2: None})
    _solve(grid)
    pair = _contradictions(grid)[name]
    with pytest.raises(ValueError):
        Action.combine(pair)
    ca = make_ca(grid, {}, batch_size=8)
    ca.add_contingencies_by_branch_id([[]])
    ca.set_actions([*pair, *pair])
    ca.add_strategies([(0, [0]), (0, [1]), (0, [0, 2]), (0, [1, 3]), (0, [0, 1]), (0, [1, 0])])
    ca.compute()
    reasons = ca.get_batch_unsupported_reasons()
    assert reasons[:5] == [""] * 5
    assert all("two of its actions" in r for r in reasons[5:]), reasons
    assert np.isnan(batch_V_global(ca, 7, grid.total_bus())[5:]).all()


def test_a_contradiction_on_a_faulted_line_does_not_matter(solver_atol: float):
    """The contingency trips the line: it stays out, whatever the two actions ask for it."""
    grid = case14()
    _set_ends(grid, "line", LINE, {2: None})
    _solve(grid)
    ca = make_ca(grid, {}, batch_size=8)
    ca.add_contingencies_by_branch_id([[LINE]])
    ca.set_actions(list(_contradictions(grid)["open_end_kept_open_and_closed"]))
    ca.add_strategies([(0, [0, 1])])
    ca.compute()
    assert not any(ca.get_batch_unsupported_reasons())
    V_ref, _ = oracle(grid, branches=[LINE])
    assert_row_matches(batch_V_global(ca, 2, grid.total_bus())[1], V_ref, solver_atol)


# ---------------------------------------------------------------- random strategies
State = dict[ElementRef, int]  # the global bus of every branch end and load, -1: open


def _branch_of(end: ElementRef, n_lines: int) -> int:
    return end[1] + (n_lines if end[0].startswith("trafo") else 0)


def _connected(state: State, fixed: set[int]) -> bool:
    """Whether the buses holding something are one component (``fixed``: the generators' and shunts')."""
    root = {b: b for b in {*state.values(), *fixed} if b != DISCONNECTED}

    def find(b: int) -> int:
        while root[b] != b:
            b = root[b]
        return b

    for (name, el), b in state.items():
        if name.endswith("1"):
            other = state[(OTHER_END[name], el)]
            if DISCONNECTED not in (b, other):
                root[find(b)] = find(other)
    return len({find(b) for b in root}) == 1


def _apply(grid: LSGrid, state: State) -> None:
    """``grid`` with every branch end and load where ``state`` has it, written without
    ``Action.apply_to`` (twice: a ``change_bus`` may close the other end)."""
    for _ in range(2):
        now = current_buses(grid)
        for (name, el), bus in state.items():
            if now[(name, el)] == bus:
                continue
            if name == "load_bus":
                grid.change_bus_load(el, bus)
            else:
                _set_ends(grid, name.split("_")[0], el, {int(name[-1]): None if bus < 0 else bus})
    now = current_buses(grid)
    assert all(now[e] == bus for e, bus in state.items())


def _random_action(rng: np.random.Generator, state: State, subs: State, n_sub: int) -> State:
    """One to three changes: an open end closed (its other end closed, opened or left), a closed
    end opened, two ends (or a load) moved to the other busbar."""
    ends = [e for e in state if e[0] != "load_bus"]
    opened, closed = [e for e in ends if state[e] < 0], [e for e in ends if state[e] >= 0]
    out: State = {}
    for _ in range(int(rng.integers(1, 4))):
        kind = rng.random()
        if kind < 0.55 and opened:
            end = opened[int(rng.integers(len(opened)))]
            other = (OTHER_END[end[0]], end[1])
            out[end] = subs[end] + n_sub * int(rng.random() < 0.2)
            if state[other] < 0 and rng.random() < 0.7:
                out[other] = subs[other]
            elif state[other] >= 0 and rng.random() < 0.3:
                out[other] = DISCONNECTED
        elif kind < 0.7:
            out[closed[int(rng.integers(len(closed)))]] = DISCONNECTED
        elif kind < 0.9:
            first = closed[int(rng.integers(len(closed)))]
            to = subs[first] + (n_sub if state[first] == subs[first] else 0)
            out.update(dict.fromkeys([e for e in closed if subs[e] == subs[first]][:1] + [first], to))
        else:
            load = ("load_bus", int(rng.integers(sum(e[0] == "load_bus" for e in state))))
            out[load] = subs[load]
    return out


def _to_action(changes: State) -> Action:
    fields: dict[str, dict[int, int]] = defaultdict(dict)
    for (name, el), bus in changes.items():
        fields[name][el] = bus
    return Action(**fields)


@pytest.mark.parametrize("settings", ca_settings())
@pytest.mark.parametrize("warm", [False, True], ids=["from_base_case", "from_contingency"])
@pytest.mark.parametrize("seed", range(6))
def test_random_strategies(settings: dict[str, Any], seed: int, warm: bool, solver_atol: float):
    """Every row that converged is a solution of its own network: lightsim2grid, on the grid put in the
    row's final state end by end and started from the row's voltages, stays there. One that did not
    converge is one lightsim2grid does not solve from the same start either (the grid's voltages, or its
    contingency's with the warm start; a new busbar at its substation's), or only down to a collapsed
    bus. ``Action.apply_to`` gives the same final state. (A solution, not the one a flat start gives:
    some of these networks have several. The rows leaving islands are left out, one-off solves have none.)"""
    rng = np.random.default_rng(seed)
    grid = case14()
    n_lines, n_sub = len(grid.get_lines()), grid.get_n_sub()
    n_branch = n_lines + len(grid.get_trafos())
    subs = element_substations(grid)
    names = (*OTHER_END, "load_bus")
    closed_state: State = {e: b for e, b in current_buses(grid).items() if e[0] in names}
    fixed = {b for e, b in current_buses(grid).items() if e[0] not in names}
    while True:  # one to four branches open, at one end or both
        base = dict(closed_state)
        for b in rng.choice(n_branch, int(rng.integers(1, 5)), replace=False):
            sides = [(1,), (2,), (1, 2)][int(rng.integers(3))]
            for e in base:
                if e[0] != "load_bus" and _branch_of(e, n_lines) == b and int(e[0][-1]) in sides:
                    base[e] = DISCONNECTED
        if _connected(base, fixed):
            break
    _apply(grid, base)
    _solve(grid)

    changes = [_random_action(rng, base, subs, n_sub) for _ in range(60)]
    open_branch = next(_branch_of(e, n_lines) for e in base if base[e] < 0)
    ctgs = [[], [open_branch], *([int(b)] for b in rng.integers(n_branch, size=3))]
    ca = make_ca(grid, settings, batch_size=32, handle_disconnected_grid=True, strategy_warm_start=warm,
                 **({"scheduling": "continuous"} if warm and not settings else {}))
    ca.add_contingencies_by_branch_id(ctgs)
    ca.set_actions([_to_action(c) for c in changes])
    strategies = [(c, [a]) for c in range(len(ctgs)) for a in range(len(changes))]
    ca.add_strategies(strategies)
    ca.compute()
    assert not any(ca.get_batch_unsupported_reasons())
    V = batch_V_global(ca, len(ctgs) + len(strategies), grid.total_bus())
    status = np.asarray(ca.get_row_status())
    V_ctg, ctg_status, V, status = V[:len(ctgs)], status[:len(ctgs)], V[len(ctgs):], status[len(ctgs):]

    V_grid = np.asarray(grid.get_V(), dtype=complex)[:n_sub]
    starts = [np.where(np.isfinite(V_ctg[c, :n_sub]), V_ctg[c, :n_sub], V_grid)
              if warm and ctg_status[c] == 0 else V_grid for c in range(len(ctgs))]
    checked = collapsed = lost = 0
    for r, (c, (a,)) in enumerate(strategies):
        final = {**base, **changes[a]}
        final.update({e: DISCONNECTED for e in final
                      if e[0] != "load_bus" and _branch_of(e, n_lines) in ctgs[c]})
        if not _connected(final, fixed):
            continue
        used = sorted({b for b in final.values() if b != DISCONNECTED})
        ref = copy.deepcopy(grid)
        _apply(ref, final)
        if c == 0:
            applied = copy.deepcopy(grid)
            _to_action(changes[a]).apply_to(applied)
            now = current_buses(applied)
            assert all(now[e] == b for e, b in final.items()), changes[a]
        ref.tell_solver_need_reset()
        if status[r] != 0:
            V_ref = ref.ac_pf(np.concatenate([starts[c], starts[c]]), MAX_IT, TOL)
            lost += V_ref.size > 0 and np.abs(V_ref[used]).min() > COLLAPSED
            continue
        if np.abs(V[r, used]).min() < COLLAPSED:
            collapsed += 1
            continue
        start = np.ones(grid.total_bus(), dtype=complex)
        start[used] = V[r, used]
        V_ref = ref.ac_pf(start, MAX_IT, TOL)
        assert V_ref.size > 0, (ctgs[c], changes[a])
        np.testing.assert_allclose(V[r, used], V_ref[used], atol=solver_atol, rtol=0,
                                   err_msg=f"{ctgs[c]} {changes[a]}")
        checked += 1
    assert lost == 0
    assert checked > 100 and collapsed < 0.1 * checked, (checked, collapsed)


# ---------------------------------------------------------------- several grids
def test_a_line_open_differently_on_each_grid(solver_atol: float):
    """MultiGridContingencyAnalysisGPU: the line is closed on one snapshot, open at one end and at both
    on the others. Each closes or moves it its own way, on one union pattern."""
    from gpusim2grid import MultiGridContingencyAnalysisGPU
    from tests.python.helpers.multi_grid import ieee14_series

    grids = [s.grid for s in ieee14_series(["base", "loads_up", "base"], n_busbar_per_sub=2)]
    subs = _subs(grids[0], "line", LINE)
    for grid, ends in ((grids[1], (2,)), (grids[2], (1, 2))):
        _set_ends(grid, "line", LINE, dict.fromkeys(ends))
        _solve(grid)
    spare = bus2(grids[0], subs[1])
    load = next(e for e, s in element_substations(grids[0]).items() if s == subs[1] and e[0] == "load_bus")
    with_it = _to_action({load: spare})  # the new busbar feeds something
    buses: list[dict[int, int]] = [{1: spare}, {2: subs[2]}, {1: spare, 2: subs[2]}]
    actions = [Action.combine([_action("line", LINE, buses[0]), with_it]), _action("line", LINE, buses[1]),
               Action.combine([_action("line", LINE, buses[2]), with_it])]
    mg = MultiGridContingencyAnalysisGPU(grids, nb_iter=MAX_IT, batch_size=8)
    mg.add_contingencies_by_branch_id([[[], [CTG]] for _ in grids])
    mg.set_actions([[a] for a in actions])
    mg.add_strategies([[(0, [0]), (1, [0])] for _ in grids])
    mg.compute()
    for p, grid in enumerate(grids):
        assert not any(mg.get_batch_unsupported_reasons()[p])
        V = np.full((4, grid.total_bus()), np.nan + 0j)
        V[:, mg.batch_bus_ids(p)] = np.asarray(mg.get_V(p)).reshape(4, -1)
        for r, ctg in enumerate(([], [CTG])):
            V_ref, _ = oracle(grid, branches=ctg, action=actions[p])
            assert_row_matches(V[2 + r], V_ref, solver_atol)
