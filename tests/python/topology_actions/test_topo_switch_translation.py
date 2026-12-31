# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.


"""The switch actions of ``benchmarks/topology_actions/conti_x_actions_pypowsybl.py`` as ``Action``s: a
switch that opens takes elements off, one that closes puts them back. No GPU needed."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from gpusim2grid.actions import DISCONNECTED, Action, current_buses

pp = pytest.importorskip("pypowsybl")

LINE: str = "S_SO_1"  # of pypowsybl's six-bus node-breaker network; S_SO_2 is parallel to it


def _breaker(net: Any, side: int) -> str:
    """The breaker of the line's voltage level at ``side`` that takes that end off its bus."""
    vl = net.get_lines(all_attributes=True).loc[LINE, f"voltage_level{side}_id"]
    switches = net.get_switches()
    for sw in switches.index[(switches["voltage_level_id"] == vl) & (switches["kind"] == "BREAKER")]:
        net.update_switches(id=sw, open=True)
        off = not net.get_lines().loc[LINE, f"bus{side}_id"]
        net.update_switches(id=sw, open=False)
        if off:
            return str(sw)
    raise AssertionError(f"no breaker opens {LINE} at side {side}")


@pytest.fixture(scope="module")
def bench() -> ModuleType:
    path = Path(__file__).parents[3] / "benchmarks" / "topology_actions" / "conti_x_actions_pypowsybl.py"
    spec = importlib.util.spec_from_file_location("conti_x_actions_pypowsybl", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses / annotations look their module up
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("open_ends", [(1, 2), (1,), (2,)])
def test_closing_breakers_reconnects_the_line(bench: ModuleType, open_ends: tuple[int, ...]):
    """The line out by its breakers at one end or both: closing them places its open ends on the bus
    of their voltage level, and is no "noop"; closing one that is closed changes nothing."""
    net = pp.network.create_metrix_tutorial_six_buses_network()
    breakers = {side: _breaker(net, side) for side in (1, 2)}
    for side in open_ends:
        net.update_switches(id=breakers[side], open=True)
    grid = bench.load_grid(net)
    line = next(ln for ln in grid.get_lines() if ln.name == LINE)
    now = current_buses(grid)
    assert {s for s in (1, 2) if now[(f"line_bus{s}", line.id)] == DISCONNECTED} == set(open_ends)
    specs = {f"close{s}": {"id": f"close{s}", "type": "SWITCH", "switch_id": sw, "open": False}
             for s, sw in breakers.items()}
    combos = [("close1",), ("close2",), ("close1", "close2")]
    actions, kinds, reasons = bench.translate(net, grid, specs, combos)
    assert reasons == ["", "", ""]
    subs = {1: int(line.sub1_id), 2: int(line.sub2_id)}
    want = {s: Action(**{f"line_bus{s}": {line.id: subs[s]}}) if s in open_ends else Action() for s in (1, 2)}
    assert actions == [want[1], want[2], Action.combine([want[1], want[2]])]
    assert kinds == ["reconnect" if 1 in open_ends else "noop", "reconnect" if 2 in open_ends else "noop",
                     "reconnect"]
