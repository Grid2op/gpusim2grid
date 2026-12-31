# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""``gpusim2grid.actions.Action``: the action format (docs/dev_notes/topology_actions_plan.md § 7).

Host only: building, validating and applying an action to an ``LSGrid`` (the oracle's own
semantics: ``apply_to`` makes the ``change_bus_*`` / ``deactivate_*`` / tap calls).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from tests.python.helpers.common import requires_gpu
from tests.python.helpers.topo import bus2, case14, oracle

if TYPE_CHECKING:
    from lightsim2grid.lightsim2grid_cpp import LSGrid


pytestmark = [requires_gpu]


def test_action_is_frozen_and_hashable():
    from gpusim2grid.actions import Action

    a = Action(load_bus={2: 17})
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.load_bus = {}  # pyright: ignore[reportAttributeAccessIssue]  # deliberately: frozen
    assert hash(a) == hash(Action(load_bus={2: 17}))
    assert a == Action(load_bus={2: 17})
    assert a != Action(load_bus={2: 3})
    assert Action().is_empty()
    assert not a.is_empty()


def test_apply_to_makes_the_change_bus_calls():
    """apply_to on a copy == the same lightsim2grid calls written out."""
    from gpusim2grid.actions import Action

    grid = case14()
    sub = 3
    load = next(el.id for el in grid.get_loads() if el.bus_id == sub)
    line = next(el for el in grid.get_lines() if el.bus2_id == sub)
    a = Action(load_bus={load: bus2(grid, sub)}, line_bus2={line.id: bus2(grid, sub)})
    V_a, _ = oracle(grid, action=a)

    def by_hand(g: LSGrid) -> None:
        g.change_bus_load(load, bus2(grid, sub))
        g.change_bus2_powerline(line.id, bus2(grid, sub))

    V_h, _ = oracle(grid, apply=by_hand)
    np.testing.assert_array_equal(V_a, V_h)


def test_minus_one_disconnects():
    """-1 on one end opens that end only (the line stays energized from the other one, as
    lightsim2grid's deactivate_powerline_side1 with the ends not synchronised -- since 1.3.2 they
    are by default, and it opens both); on both ends the line trips."""
    from gpusim2grid.actions import Action

    def one_end(g: LSGrid) -> None:
        g.set_synch_status_both_side(False)
        g.deactivate_powerline_side1(5)

    grid = case14()
    V_a, _ = oracle(grid, action=Action(line_bus1={5: -1}))
    V_h, _ = oracle(grid, apply=one_end)
    np.testing.assert_array_equal(V_a, V_h)
    V_both, _ = oracle(grid, action=Action(line_bus1={5: -1}, line_bus2={5: -1}))
    V_trip, _ = oracle(grid, apply=lambda g: g.deactivate_powerline(5))
    assert V_both is not None and V_trip is not None
    np.testing.assert_allclose(V_both, V_trip, atol=1e-12, rtol=0)


def test_trafo_values_apply():
    from gpusim2grid.actions import Action

    grid = case14()
    t = grid.get_trafos()[0]
    a = Action(trafo_shift_deg={0: 5.0}, trafo_ratio={0: t.ratio * 1.02})
    V_a, _ = oracle(grid, action=a)

    def by_hand(g: LSGrid) -> None:
        g.change_shift_trafo_deg(0, 5.0)
        g.change_ratio_trafo(0, t.ratio * 1.02)

    V_h, _ = oracle(grid, apply=by_hand)
    np.testing.assert_array_equal(V_a, V_h)


@pytest.mark.parametrize(
    "bad",
    [
        dict(load_bus={10_000: 0}),  # unknown element
        dict(line_bus1={0: 10_000}),  # bus out of range
        dict(line_bus1={0: 5}),  # a bus of another substation (line 0's end 1 is in sub 0)
        dict(trafo_ratio={0: -1.0}),  # non-physical ratio
    ],
)
def test_validate_refuses(bad: dict[str, Any]):
    from gpusim2grid.actions import Action

    with pytest.raises(ValueError):
        Action(**bad).validate(case14())


def test_validate_accepts_both_busbars_of_the_substation():
    from gpusim2grid.actions import Action

    grid = case14()
    Action(line_bus1={0: 0}).validate(grid)  # its own bus
    Action(line_bus1={0: bus2(grid, 0)}).validate(grid)  # local bus 2 of the same substation
    Action(line_bus1={0: -1}).validate(grid)  # disconnected


def test_from_partition():
    """The prototype's nodal action: a target partition of a substation. A bus in use is kept
    by the group holding most of its elements (ties: the earlier group); the others go to free
    local buses; listed disconnected elements get -1. Every element of the substation must be
    listed."""
    from gpusim2grid.actions import Action, substation_elements

    grid = case14()
    sub = 3
    elems = substation_elements(grid, sub)  # [("line_bus2", 3), ("trafo_bus1", 0), ...]
    assert len(elems) >= 4
    g1, g2 = elems[:-2], elems[-2:]  # g1 holds most of the bus: it keeps it
    a = Action.from_partition(grid, sub, [g1, g2])
    for kind, el in g2:
        assert getattr(a, kind)[el] == bus2(grid, sub)
    for kind, el in g1:
        assert el not in getattr(a, kind)  # already on the bus it keeps
    # the larger group listed second still keeps the bus
    b = Action.from_partition(grid, sub, [g2, g1])
    assert b == a

    d = Action.from_partition(grid, sub, [elems[1:]], disconnected=[elems[0]])
    kind, el = elems[0]
    assert getattr(d, kind)[el] == -1

    with pytest.raises(ValueError):  # an element of the substation missing
        Action.from_partition(grid, sub, [elems[1:]])


def test_combine_two_actions():
    """A strategy of several actions: their union; the same element set twice to different
    buses is refused."""
    from gpusim2grid.actions import Action

    a = Action(line_bus1={0: -1})
    b = Action(load_bus={2: 17})
    c = Action.combine([a, b])
    assert c == Action(line_bus1={0: -1}, load_bus={2: 17})
    assert Action.combine([a, a]) == a
    with pytest.raises(ValueError):
        Action.combine([Action(load_bus={2: 17}), Action(load_bus={2: 3})])


def test_apply_to_leaves_a_half_open_branch_half_open():
    """Moving the closed end of a branch open at its other end does not close that end (a switch
    move does not; lightsim2grid's change_bus alone would reconnect the branch)."""
    from gpusim2grid.actions import Action

    grid = case14()
    Action(line_bus2={2: -1}).apply_to(grid)
    line = grid.get_lines()[2]
    assert line.connected1 and not line.connected2
    Action(line_bus1={2: bus2(grid, line.sub1_id)}).apply_to(grid)
    moved = grid.get_lines()[2]
    assert moved.connected1 and not moved.connected2
    assert moved.bus1_id == bus2(grid, line.sub1_id)


@pytest.mark.parametrize("kind", ["line", "trafo"])
def test_apply_to_opens_one_end_and_moves_the_other(kind: str):
    """One action opening a branch at one end and moving its other end: the branch ends up open
    at the first end, on the new bus at the second -- whatever order lightsim2grid's calls come
    in (a change_bus after the opening would close the opened end again)."""
    from gpusim2grid.actions import Action

    grid = case14()
    el = grid.get_lines()[5] if kind == "line" else grid.get_trafos()[0]
    new_bus: int = bus2(grid, el.sub2_id)
    Action(**{f"{kind}_bus1": {el.id: -1}, f"{kind}_bus2": {el.id: new_bus}}).apply_to(grid)
    after = grid.get_lines()[el.id] if kind == "line" else grid.get_trafos()[el.id]
    assert not after.connected1 and after.connected2
    assert after.bus2_id == new_bus


def test_set_actions_reads_and_copies_the_grid_a_fixed_number_of_times(monkeypatch: pytest.MonkeyPatch):
    """set_actions validates and compiles every action against the grid: its element ends are
    walked, and the grid copied for transformer values, a number of times that does not grow
    with the actions (on a 7k-bus grid a walk is ~30 ms and a copy ~1 s: 771 actions took 25 s)."""
    import copy

    import gpusim2grid.actions as actions_mod
    from gpusim2grid.actions import Action
    from tests.python.helpers.topo import make_ca

    grid = case14()
    ends, deepcopy = actions_mod._element_ends, copy.deepcopy
    calls: dict[str, int] = {}

    def counted_ends(g: LSGrid) -> Iterator[tuple[tuple[str, int], int, int]]:
        calls["walks"] += 1
        return ends(g)

    def counted_deepcopy(x: Any, memo: Any = None) -> Any:
        calls["copies"] += 1
        return deepcopy(x, memo)

    monkeypatch.setattr(actions_mod, "_element_ends", counted_ends)
    monkeypatch.setattr(copy, "deepcopy", counted_deepcopy)

    def counts(repeat: int) -> dict[str, int]:
        ca = make_ca(grid, {})
        ca.add_contingencies_by_branch_id([[]])
        calls.update(walks=0, copies=0)
        actions = [Action(trafo_shift_deg={0: float(d)}) for d in range(1, 1 + 2 * repeat)]
        load_move = Action(load_bus={0: bus2(grid, grid.get_loads()[0].sub_id)})
        actions += [Action(line_bus1={0: 0}), load_move] * repeat
        ca.set_actions(actions)
        return dict(calls)

    few, many = counts(1), counts(5)
    # both are counted (a walk, and the one copy the transformer actions need): else the patches
    # missed the calls and the bounds below hold for nothing
    assert few["walks"] >= 1 and few["copies"] == 1, few
    assert many == few, (few, many)
    assert many["walks"] <= 2


def test_from_partition_reconnects_a_listed_open_end():
    """An element of the substation that is disconnected now may be listed: it is reconnected on its
    group's bus, a free one when the group holds nothing connected. It need not be listed."""
    from gpusim2grid.actions import Action, substation_elements

    grid = case14()
    line = grid.get_lines()[2]
    end, sub = ("line_bus1", 2), int(line.sub1_id)
    grid.deactivate_powerline(2)
    elems = substation_elements(grid, sub)
    assert end not in elems
    assert Action.from_partition(grid, sub, [elems]).is_empty()
    assert Action.from_partition(grid, sub, [[end, *elems]]) == Action(line_bus1={2: sub})
    assert Action.from_partition(grid, sub, [elems, [end]]) == Action(line_bus1={2: bus2(grid, sub)})
    with pytest.raises(ValueError):  # an end of another substation
        Action.from_partition(grid, sub, [[("line_bus2", 2), *elems]])
