# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""A transformer's ratio or angle changed by the row that also moves, opens or closes its ends, and
actions on what the outer loops or the physical checks hold: the row is lightsim2grid's solve of the
grid in its final state, or it says why it cannot run. Never a row that ignores part of its action."""

from __future__ import annotations

import copy
import warnings
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from gpusim2grid import RowStatus
from gpusim2grid._gpusim2grid import have_ls2g_bridge, have_ls2g_outer_loops
from gpusim2grid.actions import DISCONNECTED, Action
from tests.python.helpers.common import requires_gpu
from tests.python.helpers.nonnull import nn
from tests.python.helpers.topo import (
    MAX_IT,
    TOL,
    assert_row_matches,
    batch_V_global,
    branch_id_of_trafo,
    bus2,
    ca_settings,
    case14,
    make_ca,
    oracle,
    with_current_limits,
)
from tests.python.helpers.topo_branch_ends import _action, _set_ends, _solve, _subs
from tests.python.helpers.topo_bus_moves import _branch_ends, _move

if TYPE_CHECKING:
    from lightsim2grid.lightsim2grid_cpp import LSGrid
    from pandapower.auxiliary import pandapowerNet

pytestmark = [requires_gpu, pytest.mark.skipif(not have_ls2g_bridge, reason="needs the lightsim2grid bridge")]
needs_outer_loops = pytest.mark.skipif(not have_ls2g_outer_loops, reason="needs lightsim2grid's outer loops")

TRAFO: int = 2  # buses 4 - 5, the two halves of the grid stay connected without it
RATIO: float = 1.06  # x the grid's
SHIFT_DEG: float = 4.0
VALUES: dict[str, tuple[float | None, float | None]] = {
    "ratio": (RATIO, None), "shift": (None, SHIFT_DEG), "both": (RATIO, SHIFT_DEG)}

#: where the row leaves the transformer's ends: "keep", None (open), 1 or 2 (busbar of the substation)
Ends = tuple[int | None, int | None]
ALL_ENDS: list[Ends] = [(1, 1), (None, 1), (1, None), (2, 1), (1, 2), (2, 2), (None, 2), (2, None)]


def _grid() -> LSGrid:
    """case14 whose transformer ``TRAFO`` draws a magnetising current: open at one end, it still
    weighs on the other, by an admittance its ratio sets (0 in case14 itself).
    A small one: its rating is 9999 MVA, a few percent of it bring the rows close to collapse."""
    import pandapower.networks as pn

    from tests.python.helpers.topo import _two_busbars

    net = cast("pandapowerNet", pn.case14())
    net.trafo.loc[TRAFO, ["i0_percent", "pfe_kw"]] = [0.5, 1000.0]
    return _two_busbars(net)


def _value_action(grid: LSGrid, name: str) -> Action:
    ratio, shift = VALUES[name]
    return Action(trafo_ratio={} if ratio is None else {TRAFO: ratio * grid.get_trafos()[TRAFO].ratio},
                  trafo_shift_deg={} if shift is None else {TRAFO: shift})


def _buses(grid: LSGrid, ends: Ends) -> dict[int, int | None]:
    t = grid.get_trafos()[TRAFO]
    return {side: None if bar is None else (int(sub) if bar == 1 else bus2(grid, int(sub)))
            for side, sub, bar in ((1, t.sub1_id, ends[0]), (2, t.sub2_id, ends[1]))}


def _companions(grid: LSGrid, ends: Ends) -> Action:
    """Two line ends and the load of each substation the transformer changes busbar in go with it, so
    that its new busbar is fed (also without the transformer) and feeds something."""
    t = grid.get_trafos()[TRAFO]
    parts: list[Action] = []
    for sub, bar in ((int(t.sub1_id), ends[0]), (int(t.sub2_id), ends[1])):
        if bar == 2:
            lines = [e for e in _branch_ends(grid, sub) if e[0].startswith("line")][:2]
            loads = [("load_bus", int(ld.id)) for ld in grid.get_loads() if ld.bus_id == sub]
            parts.append(_move(grid, sub, [*lines, *loads]))
    return Action.combine(parts)


def _reference(grid: LSGrid, ends: Ends, value: str, companions: Action) -> tuple[np.ndarray | None, LSGrid]:
    ratio, shift = VALUES.get(value, (None, None))

    def apply(g: LSGrid) -> None:
        companions.apply_to(g)
        # the values first: they are set while the transformer is closed
        _set_ends(g, "trafo", TRAFO, _subs(g, "trafo", TRAFO))
        if ratio is not None:
            g.change_ratio_trafo(TRAFO, ratio * grid.get_trafos()[TRAFO].ratio)
        if shift is not None:
            g.change_shift_trafo_deg(TRAFO, shift)
        final = _buses(grid, ends)
        _set_ends(g, "trafo", TRAFO, {s: b for s, b in final.items() if b is not None})
        _set_ends(g, "trafo", TRAFO, {s: None for s, b in final.items() if b is None})

    V, ref = oracle(grid, apply=apply)
    t = ref.get_trafos()[TRAFO]
    assert (t.connected1, t.connected2) == (ends[0] is not None, ends[1] is not None)
    return V, ref


def _assert_flows(ca: Any, row: int, ref: LSGrid, atol: float) -> None:
    """Both sides' currents of every transformer: lightsim2grid's."""
    n_rows = len(ca.get_row_status())
    n_lines = len(ref.get_lines())
    ca.compute_flows()
    for buf, res in ((ca.or_amps, ref.get_trafo_res1()), (ca.ex_amps, ref.get_trafo_res2())):
        ka = buf.to_numpy().reshape(n_rows, nn(ca.n_branches))[row, n_lines:] * 1e-3
        np.testing.assert_allclose(ka, res[3], atol=10 * atol, rtol=0)


def test_the_ratio_matters_with_one_end_open():
    """What the tests below rest on: energized from its tap side alone, lightsim2grid's voltages and
    current depend on the ratio, by far more than the tolerances (from the other side they do not)."""
    grid = _grid()
    assert grid.get_trafos()[TRAFO].is_tap_side_1
    (V, ref), (V0, ref0) = (_reference(grid, (1, None), v, Action()) for v in ("ratio", "none"))
    assert np.abs(nn(V) - nn(V0)).max() > 1e-3
    assert abs(ref.get_trafo_res1()[3][TRAFO] - ref0.get_trafo_res1()[3][TRAFO]) > 2e-3


@pytest.mark.parametrize("settings", ca_settings())
@pytest.mark.parametrize("base_open", [(), (1,), (2,), (1, 2)], ids=["closed", "open1", "open2", "open_both"])
@pytest.mark.parametrize("value", list(VALUES))
def test_value_and_ends_of_one_transformer(
    settings: dict[str, Any], base_open: tuple[int, ...], value: str, solver_atol: float
):
    """Whatever state the grid holds the transformer in and wherever the row puts its two ends: in one
    action, and in two in either order."""
    grid = _grid()
    if base_open:
        _set_ends(grid, "trafo", TRAFO, dict.fromkeys(base_open))
        _solve(grid)
    val = _value_action(grid, value)
    cases: list[tuple[Ends, Action]] = []
    actions: list[Action] = []
    strategies: list[tuple[int, list[int]]] = []
    for ends in ALL_ENDS:
        companions = _companions(grid, ends)
        put = Action.combine([companions, _action("trafo", TRAFO, {
            s: DISCONNECTED if b is None else b for s, b in _buses(grid, ends).items()})])
        k = len(actions)
        actions += [Action.combine([put, val]), put, val]
        strategies += [(0, [k]), (0, [k + 1, k + 2]), (0, [k + 2, k + 1])]
        cases += [(ends, companions)] * 3
    ca = make_ca(grid, settings, batch_size=16)
    ca.add_contingencies_by_branch_id([[]])
    ca.set_actions(actions)
    ca.add_strategies(strategies)
    ca.compute()
    assert ca.get_batch_unsupported_reasons() == [""] * (1 + len(cases))
    V = batch_V_global(ca, 1 + len(cases), grid.total_bus())
    for r, (ends, companions) in enumerate(cases, start=1):
        V_ref, ref = _reference(grid, ends, value, companions)
        assert_row_matches(V[r], V_ref, solver_atol)
        _assert_flows(ca, r, ref, solver_atol)


@pytest.mark.parametrize("settings", ca_settings())
@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("value", list(VALUES))
def test_value_of_a_transformer_its_contingency_opens_at_one_end(
    settings: dict[str, Any], side: int, value: str, solver_atol: float
):
    """Still energized from its other end: the new value counts, and two values contradict each other.
    Tripped at both ends it is out, whatever the values."""
    grid = _grid()
    b = branch_id_of_trafo(grid, TRAFO)
    val = _value_action(grid, value)
    other = Action(trafo_ratio={TRAFO: 0.9}, trafo_shift_deg={TRAFO: -3.0})
    ca = make_ca(grid, settings, batch_size=8)
    ca.add_contingency(branch_ids_side1=[b] if side == 1 else [], branch_ids_side2=[b] if side == 2 else [])
    ca.add_contingency(branch_ids=[b])
    ca.set_actions([val, other])
    ca.add_strategies([(0, [0]), (1, [0]), (1, [0, 1]), (0, [0, 1])])
    ca.compute()
    reasons = ca.get_batch_unsupported_reasons()
    assert reasons[:5] == [""] * 5 and "two of its actions" in reasons[5]
    V = batch_V_global(ca, 6, grid.total_bus())
    V_ref, ref = _reference(grid, (None, 1) if side == 1 else (1, None), value, Action())
    assert_row_matches(V[2], V_ref, solver_atol)
    _assert_flows(ca, 2, ref, solver_atol)
    V_out, _ = oracle(grid, branches=[b])
    for r in (3, 4):
        assert_row_matches(V[r], V_out, solver_atol)


def test_violations_and_loading_of_a_moved_transformer_with_a_new_value(solver_atol: float):
    """The current check and the max loading read the transformer's new admittance at its new buses."""
    from gpusim2grid.contingency_analysis._limit_violations import LimitViolationType, ViolationElementType

    grid = with_current_limits(_grid(), 0.1)
    ends: Ends = (1, 2)
    companions = _companions(grid, ends)
    put = _action("trafo", TRAFO, {2: nn(_buses(grid, ends)[2])})
    ca = make_ca(grid, {}, batch_size=8, compute_limit_violations=True)
    ca.solver.violation_capacity = 128
    ca.add_contingencies_by_branch_id([[]])
    ca.set_actions([Action.combine([companions, put, _value_action(grid, "both")])])
    ca.add_strategies([(0, [0])])
    ca.compute()
    assert ca.get_batch_unsupported_reasons() == ["", ""]
    _, ref = _reference(grid, ends, "both", companions)
    i1 = np.concatenate([ref.get_line_res1()[3], ref.get_trafo_res1()[3]])
    i2 = np.concatenate([ref.get_line_res2()[3], ref.get_trafo_res2()[3]])
    ours = {v.side: v.value for v in ca.get_violations()[1]
            if v.violation_type == LimitViolationType.CURRENT and v.element_type == ViolationElementType.TRAFO
            and v.element_id == TRAFO}
    b = branch_id_of_trafo(grid, TRAFO)
    np.testing.assert_allclose([ours[1], ours[2]], [i1[b], i2[b]], atol=10 * solver_atol, rtol=0)
    branches = [*grid.get_lines(), *grid.get_trafos()]
    lim1 = np.asarray([x.limit_a1_ka for x in branches])
    lim2 = np.asarray([x.limit_a2_ka for x in branches])
    rho, _ = ca.get_max_loading()
    np.testing.assert_allclose(rho[1], np.maximum(i1 / lim1, i2 / lim2).max(), rtol=10 * solver_atol)


def test_value_and_move_on_each_grid_of_several(solver_atol: float):
    """MultiGridContingencyAnalysisGPU: each grid's transformer opened, or moved, and re-tapped."""
    from gpusim2grid import MultiGridContingencyAnalysisGPU
    from tests.python.helpers.multi_grid import ieee14_series

    grids = [s.grid for s in ieee14_series(["base", "loads_up"], n_busbar_per_sub=2)]
    cases: list[Ends] = [(1, 2), (None, 1), (1, None), (2, 2)]
    actions = []
    for g in grids:
        actions.append([Action.combine([_companions(g, e), _value_action(g, "both"), _action("trafo", TRAFO, {
            s: DISCONNECTED if b is None else b for s, b in _buses(g, e).items()})]) for e in cases])
    mg = MultiGridContingencyAnalysisGPU(grids, nb_iter=MAX_IT, batch_size=8)
    mg.add_contingencies_by_branch_id([[[]] for _ in grids])
    mg.set_actions(actions)
    mg.add_strategies([[(0, [a]) for a in range(len(cases))] for _ in grids])
    mg.compute()
    for p, grid in enumerate(grids):
        assert not any(mg.get_batch_unsupported_reasons(p))
        V = np.full((1 + len(cases), grid.total_bus()), np.nan + 0j)
        V[:, mg.batch_bus_ids(p)] = np.asarray(mg.get_V(p)).reshape(1 + len(cases), -1)
        flows = mg.get_flows(p)
        n_lines = len(grid.get_lines())
        for r, ends in enumerate(cases, start=1):
            V_ref, ref = _reference(grid, ends, "both", _companions(grid, ends))
            assert_row_matches(V[r], V_ref, solver_atol)
            for side, res in enumerate((ref.get_trafo_res1(), ref.get_trafo_res2())):
                np.testing.assert_allclose(flows[side][r, n_lines:] * 1e-3, res[3], atol=10 * solver_atol,
                                           rtol=0)


# ---------------------------------------------------------------- what the outer loops hold
def _regulated_grid(kind: str, loops: bool = True) -> tuple[LSGrid, int]:
    """Two busbars per substation, a transformer or a shunt regulating bus 9 (``loops``: by its outer
    loop, else the loop is not on the grid): (the grid, the element)."""
    pytest.importorskip("pypowsybl")
    from tests.python.helpers import outer_model_cpu as cpu

    cpu._ls2g_tests_dir()
    import test_shunt_voltage_control as S  # pyright: ignore[reportMissingImports]  # lightsim2grid's tests dir, on sys.path at run time
    import test_transformer_voltage_control as T  # pyright: ignore[reportMissingImports]  # lightsim2grid's tests dir, on sys.path at run time
    from lightsim2grid.algorithm import DistributedSlack, ShuntVoltageControl, TransformerVoltageControl
    from lightsim2grid.network import init_from_pypowsybl

    net = T._net("T4-9-1", 12.6, 0.1) if kind == "trafo" else S._net("B9", 13.2, (0, 2), False)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        grid = init_from_pypowsybl(net, gen_slack_id=T.SLACK_GEN, sort_index=False, n_busbar_per_sub=2,
                                   buses_for_sub=False,
                                   olf_rules=T.OlfLoadingParameters(reactive_limits=False))
    grid.clear_outer_loops()
    if not loops:
        grid.add_outer_loop(DistributedSlack())
    else:
        grid.add_outer_loop(TransformerVoltageControl() if kind == "trafo" else ShuntVoltageControl())
    grid.change_algorithm(cpu.OUTER)
    assert grid.ac_pf(np.ones(grid.total_bus(), dtype=complex), MAX_IT, TOL).size > 0
    if kind == "trafo":
        el = next(int(t.id) for t in grid.get_trafos() if t.name == "T4-9-1")
        assert grid.get_trafos()[el].ratio_regulating
    else:
        el = next(int(s.id) for s in grid.get_shunts() if s.regulating)
    return grid, el


def _run_outer(grid: LSGrid, actions: list[Action], backend: str) -> Any:
    ca = make_ca(grid, {"scheduling": "continuous"}, batch_size=4, outer_loops=True,
                 outer_loops_backend=backend, init_from_n_powerflow=False, ir_n_steps=1,
                 tol=TOL / grid.get_sn_mva(), strategy_warm_start=False)
    ca.add_contingencies_by_branch_id([[]])
    ca.set_actions(actions)
    ca.add_strategies([(0, [a]) for a in range(len(actions))])
    ca.compute()
    return ca


def _assert_rows_are_the_references(ca: Any, grid: LSGrid, rows: dict[int, Action], atol: float) -> None:
    V = batch_V_global(ca, len(ca.get_row_status()), grid.total_bus())
    for r, a in rows.items():
        assert not ca.get_batch_unsupported_reasons()[r]
        assert ca.get_row_status()[r] == RowStatus.CONVERGED
        ref = copy.deepcopy(grid)
        a.apply_to(ref)
        ref.tell_solver_need_reset()
        V_ref = ref.ac_pf(np.ones(ref.total_bus(), dtype=complex), MAX_IT, TOL)
        assert V_ref.size > 0
        on = np.asarray(ref.get_bus_status(), dtype=bool)
        assert_row_matches(V[r], np.where(on, V_ref, 0.0), atol)


@needs_outer_loops
@pytest.mark.parametrize("backend", ["host", "device"])
def test_a_transformer_the_loops_regulate_is_not_moved_nor_retapped(backend: str, solver_atol: float):
    """Its loop re-stamps it from the grid's values at the grid's buses: the row would ignore its
    action. Refused; opened (its loop leaves it alone then), or its neighbours moved, it runs."""
    grid, el = _regulated_grid("trafo")
    t = grid.get_trafos()[el]
    sub = int(t.sub1_id)
    others = [e for e in _branch_ends(grid, sub) if e != ("trafo_bus1", el)]
    value = Action(trafo_ratio={el: 1.05 * t.ratio})
    opened = Action(trafo_bus1={el: DISCONNECTED})
    refused = [value, Action(trafo_shift_deg={el: 5.0}), _move(grid, sub, [("trafo_bus1", el), others[0]])]
    other_side = Action(trafo_bus2={el: DISCONNECTED})
    runs = [opened, _move(grid, sub, others[:2]), Action.combine([opened, value]),
            Action.combine([other_side, value])]
    ca = _run_outer(grid, [*refused, *runs], backend)
    reasons = ca.get_batch_unsupported_reasons()
    assert all(f"transformer {el}" in r and "outer loop" in r for r in reasons[1:4]), reasons
    _assert_rows_are_the_references(ca, grid, dict(enumerate(runs, start=4)), solver_atol)


@needs_outer_loops
@pytest.mark.parametrize("backend", ["host", "device"])
def test_a_shunt_the_loops_regulate_is_not_moved(backend: str, solver_atol: float):
    """Its susceptance is the loop's, at the grid's bus. Its neighbour, which regulates nothing, moves."""
    grid, el = _regulated_grid("shunt")
    sub = int(grid.get_shunts()[el].sub_id)
    ends = _branch_ends(grid, sub)[:2]
    free = next(int(s.id) for s in grid.get_shunts() if s.sub_id == sub and not s.regulating)
    runs = _move(grid, sub, [("shunt_bus", free), *ends])
    ca = _run_outer(grid, [_move(grid, sub, [("shunt_bus", el), *ends]), runs], backend)
    reason = ca.get_batch_unsupported_reasons()[1]
    assert f"shunt {el}" in reason and "outer loop" in reason
    _assert_rows_are_the_references(ca, grid, {2: runs}, solver_atol)


@needs_outer_loops
def test_a_tap_changer_no_loop_of_the_grid_drives_is_free(solver_atol: float):
    """Flagged regulating, but its loop is not on the grid: a fixed transformer, any action on it runs."""
    grid, el = _regulated_grid("trafo", loops=False)
    t = grid.get_trafos()[el]
    sub = int(t.sub1_id)
    others = [e for e in _branch_ends(grid, sub) if e != ("trafo_bus1", el)]
    actions = [Action(trafo_ratio={el: 1.05 * t.ratio}), _move(grid, sub, [("trafo_bus1", el), others[0]])]
    ca = _run_outer(grid, actions, "host")
    _assert_rows_are_the_references(ca, grid, dict(enumerate(actions, start=1)), solver_atol)


# ---------------------------------------------------------------- what the physical checks hold
def test_a_generator_the_physical_checks_watch_is_not_moved():
    """The reactive capability is summed per bus of the grid: a regulating generator on another bus
    would not be checked there. Refused with the checks on, run without them."""
    grid = case14()
    gen = grid.get_generators()[1]
    sub = int(gen.sub_id)
    move = _move(grid, sub, [("gen_bus", 1), _branch_ends(grid, sub)[0]])
    split = _move(grid, sub, [_branch_ends(grid, sub)[0]])
    for checks in (True, False):
        ca = make_ca(grid, {}, batch_size=8, compute_physical_violations=checks)
        ca.add_contingencies_by_branch_id([[]])
        ca.set_actions([move, split])
        ca.add_strategies([(0, [0]), (0, [1])])
        ca.compute()
        reasons = ca.get_batch_unsupported_reasons()
        assert bool(reasons[1]) == checks and not reasons[2], reasons
        assert not checks or "compute_physical_violations" in reasons[1]


