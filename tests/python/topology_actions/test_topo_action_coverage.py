# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Every field of ``Action``, every way to change it, drawn at random with contingencies of every
kind: a row gives a reason not to run, or it is lightsim2grid's one-off solve of the grid in the
row's final state (V, flows, violations and their counts, loading, physical violations). The
generator and the comparison: ``tests/python/helpers/topo_action_coverage.py``. With the outer loops
and several grids: ``test_topo_action_coverage_outer.py``."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import numpy as np
import pytest

from gpusim2grid import RowStatus
from gpusim2grid._gpusim2grid import have_ls2g_bridge
from gpusim2grid.actions import BUS_FIELDS, DISCONNECTED, OTHER_END, VALUE_FIELDS, Action
from tests.python.helpers.common import parity_tol, requires_gpu
from tests.python.helpers.slack import set_gens_can_join_slack
from tests.python.helpers.topo import MAX_IT, TOL, case14
from tests.python.helpers.topo_action_coverage import (
    NOT_PLAYABLE,
    Report,
    Row,
    State,
    compare,
    draw_contingencies,
    draw_rows,
    final_state,
    main_component,
    op_of,
    randomised,
    read_state,
    rich_case14,
    slack_bus,
    solve_rows,
    to_action,
    with_limits,
    write_state,
)

if TYPE_CHECKING:
    from typing import Any

    from lightsim2grid.lightsim2grid_cpp import LSGrid

    from gpusim2grid._kwargs import ContingencyAnalysisKwargs

pytestmark = [requires_gpu, pytest.mark.skipif(not have_ls2g_bridge, reason="needs the lightsim2grid bridge")]

NO_CONTINGENCY: tuple[list[int], ...] = tuple([] for _ in range(10))
N_ROWS = 400

OPTIONS: dict[str, ContingencyAnalysisKwargs] = {
    "defaults": {},
    "masks": {"handle_disconnected_grid": True},
    "cold": {"strategy_warm_start": False, "handle_disconnected_grid": True},
    "own_lu_continuous": {
        "linear_solver": "own_lu",
        "scheduling": "continuous",
        "handle_disconnected_grid": True,
    },
}


def _solve(grid: LSGrid) -> LSGrid:
    grid.tell_solver_need_reset()
    assert grid.ac_pf(np.ones(grid.total_bus(), dtype=complex), MAX_IT, TOL).size > 0, "base case diverged"
    return grid


def _share_the_slack(grid: LSGrid) -> None:
    """Two units take part: the slack's and generator 0."""
    gens = grid.get_generators()
    set_gens_can_join_slack(grid, [g.is_slack or g.id == 0 for g in gens], np.full(len(gens), 100.0))


def _random(
    seed: int, n_rows: int, distributed: bool = False, magnetising: bool = True
) -> tuple[LSGrid, list[tuple[list[int], ...]], list[Row]]:
    """A grid with ends open, elements out and ratios off, its contingencies and its strategies."""
    rng = np.random.default_rng(seed)
    grid = rich_case14(magnetising)
    if distributed:
        _share_the_slack(grid)
    grid = with_limits(_solve(randomised(rng, grid)))
    state = read_state(grid)
    ctgs = draw_contingencies(rng, grid, state)
    return grid, ctgs, draw_rows(rng, grid, state, len(ctgs), n_rows)


def _checked(
    seed: int, solver_atol: float, options: ContingencyAnalysisKwargs, distributed: bool = False
) -> Report:
    grid, ctgs, rows = _random(seed, N_ROWS, distributed)
    rep = compare(grid, ctgs, rows, *solve_rows(grid, ctgs, rows, **options), solver_atol)
    assert not rep.wrong, rep.summary(rows)
    assert rep.n_checked > N_ROWS // 4
    return rep


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("options", list(OPTIONS))
def test_random_actions(options: str, seed: int, solver_atol):
    _checked(seed, solver_atol, OPTIONS[options])


@pytest.mark.parametrize("options", ["defaults", "masks"])
def test_random_actions_distributed_slack(options: str, solver_atol):
    _checked(0, solver_atol, OPTIONS[options], distributed=True)


def test_every_field_and_op_is_played(solver_atol):
    """Each (field, op) ran and was compared, or is one the batch is known to refuse: a field added to
    ``Action``, or one the generator stops reaching, fails here."""
    reps = [_checked(seed, solver_atol, OPTIONS["masks"]) for seed in range(2, 6)]
    checked = set[tuple[str, str]]().union(*(r.checked for r in reps))
    wanted = {(f, op) for f in BUS_FIELDS for op in ("keep", "open", "move", "close")}
    wanted |= {(f, op) for f in VALUE_FIELDS for op in ("keep", "change")}
    assert checked == wanted - NOT_PLAYABLE


@pytest.mark.parametrize("masks", [False, True])
@pytest.mark.parametrize("open_ends", [(), ("trafo_bus1",), ("trafo_bus2",), ("trafo_bus1", "trafo_bus2")])
def test_value_with_every_op_on_the_same_transformer(open_ends: tuple[str, ...], masks: bool, solver_atol):
    """A ratio / shift change with each op on either end of the same transformer (closed, half-open or
    out in the grid), in one action or two in either order, with nothing tripped, a line tripped, or an
    end of it opened by the contingency."""
    grid = rich_case14()
    t, n_sub, nl = 0, grid.get_n_sub(), len(grid.get_lines())
    clean = read_state(grid)
    line_9: State = {("line_bus1", 9): DISCONNECTED, ("line_bus2", 9): DISCONNECTED}
    state = {**clean, **line_9, **{(end, t): DISCONNECTED for end in open_ends}}
    write_state(grid, state)
    with_limits(_solve(grid))
    ctgs = [
        ([9], *NO_CONTINGENCY[1:]),  # open already: nothing tripped
        ([3], *NO_CONTINGENCY[1:]),
        (*NO_CONTINGENCY[:4], [nl + t], *NO_CONTINGENCY[5:]),
        (*NO_CONTINGENCY[:5], [nl + t], *NO_CONTINGENCY[6:]),
    ]
    rows: list[Row] = []
    for name, value in (("trafo_ratio", 1.03), ("trafo_shift_deg", 3.0)):
        for end in ("trafo_bus1", "trafo_bus2"):
            home = clean[end, t]
            # another branch with it on the other busbar, else the transformer is alone there
            beside = next(q for q, v in state.items() if q[0] in OTHER_END and v == home and q[1] != t)
            for bus in (DISCONNECTED, home, home + n_sub):
                a: State = {(name, t): value}
                b: State = {(end, t): bus, **({beside: bus} if bus == home + n_sub else {})}
                rows += [
                    Row(c, {**a, **b}, parts)
                    for c in range(len(ctgs))
                    for parts in (({**a, **b},), (a, b), (b, a))
                ]
    ca, res = solve_rows(grid, ctgs, rows, handle_disconnected_grid=masks)
    rep = compare(grid, ctgs, rows, ca, res, solver_atol)
    assert not rep.wrong, rep.summary(rows)
    # all of them ran, but those cutting the grid in two (a busbar holding only the transformer, open at
    # its other end, and a branch to the lone generator 4) when the batch solves connected grids only
    assert not any(res.reasons)
    for r, row in enumerate(rows):
        if row.ctg == 0:
            final = final_state(state, row, ctgs[0], nl)
            whole = main_component(final, slack_bus(grid, final))[1]
            expected = RowStatus.CONVERGED if whole or masks else RowStatus.NOT_SIMULATED
            assert res.status[r] == expected, f"{row.parts}: {res.status[r]}"


def test_apply_to_is_the_final_state():
    """``Action.apply_to`` puts the grid where lightsim2grid's own calls put it."""
    grid, _, rows = _random(7, 200)
    state = read_state(grid)
    n = 0
    for row in rows:
        if any((q[0], op_of(q, state[q], v)) in NOT_PLAYABLE for q, v in row.edits.items()):
            continue
        ours = copy.deepcopy(grid)
        for action in row.actions():
            action.apply_to(ours)
        theirs = copy.deepcopy(grid)
        write_state(theirs, {**state, **row.edits})
        got, want = read_state(ours), read_state(theirs)
        assert got.keys() == want.keys()
        for q, v in want.items():
            assert got[q] == pytest.approx(v), f"{row.parts}: {q}"
        n += 1
    assert n > 100


@pytest.mark.parametrize("distributed", [False, True])
def test_physical_violations(distributed: bool, solver_atol):
    """Reactive and active limits next to what the machines produce; no generator moved (refused)."""
    grid, _, _ = _random(4, 1, distributed)
    rng = np.random.default_rng(4)
    gens = grid.get_generators()
    for g in gens:
        q = float(g.res_q_mvar)
        grid.set_gen_q_limits(g.id, q - float(rng.uniform(-3, 6)), q + float(rng.uniform(7, 12)))
    p = np.array([g.res_p_mw for g in gens], dtype=float)
    grid.set_gen_p_limits(p - 5.0, p + 5.0)
    _solve(grid)
    state = read_state(grid)
    ctgs = draw_contingencies(rng, grid, state)
    rows = [
        r
        for r in draw_rows(rng, grid, state, len(ctgs), N_ROWS)
        if not any(q[0] == "gen_bus" and v not in (DISCONNECTED, state[q]) for q, v in r.edits.items())
    ]
    ca, res = solve_rows(grid, ctgs, rows, compute_physical_violations=True, handle_disconnected_grid=True)
    rep = compare(grid, ctgs, rows, ca, res, solver_atol)
    assert not rep.wrong, rep.summary(rows)
    assert res.physical is not None and sum(map(len, res.physical)) > 100


def _emptied(forced_reference: bool) -> tuple[LSGrid, State]:
    """A grid, and the action moving everything off its angle reference's bus."""
    if forced_reference:
        grid = case14()
        grid.set_angle_ref_bus(3)
        _solve(grid)
        state = read_state(grid)
        return grid, {q: b + grid.get_n_sub() for q, b in state.items() if q[0] in BUS_FIELDS and b == 3}
    grid = rich_case14()
    _share_the_slack(grid)
    write_state(grid, {**read_state(grid), ("line_bus1", 0): 14, ("gen_bus", 4): 14})
    return _solve(grid), {("line_bus1", 1): 14}


@pytest.mark.parametrize("options", ["defaults", "masks", "cold", "own_lu_continuous"])
@pytest.mark.parametrize("forced_reference", [True, False])
def test_action_emptying_the_angle_reference_bus(forced_reference: bool, options: str, solver_atol):
    """No bus of the row would set its angles: refused, saying so, the batch's other rows solved (one
    leaving a single element there among them)."""
    grid, edits = _emptied(forced_reference)
    with_limits(grid)
    kept = dict(list(edits.items())[1:])   # its first element stays on the reference's bus
    rows = [Row(0, e, (e,)) for e in (edits, kept) if e]
    ca, res = solve_rows(grid, [NO_CONTINGENCY], rows, **OPTIONS[options])
    reasons = ca.get_batch_unsupported_reasons()
    assert "angle reference" in reasons[1] and not any(reasons[2:]), reasons
    rep = compare(grid, [NO_CONTINGENCY], rows, ca, res, solver_atol)
    assert not rep.wrong, rep.summary(rows)
    assert rep.n_checked == len(rows) - 1


def _next_reference_split() -> tuple[LSGrid, tuple[list[int], ...], State]:
    """A grid; the contingency islanding its angle reference (the slack bus, 0); the action emptying the
    bus next in line, 1 (the most branch ends), onto busbar 15. Parallel lines: 15 sees every neighbour
    of 1 already, so the merge asks for no new Ybus entry."""
    from typing import cast

    import pandapower.networks as pn
    import pandas as pd

    from tests.python.helpers.topo import _two_busbars

    net = cast("Any", pn.case14())
    n = len(net.line)
    at_1 = net.line[(net.line.from_bus == 1) | (net.line.to_bus == 1)]
    net.line = pd.concat([net.line, at_1, at_1], ignore_index=True)
    grid = _two_busbars(net)
    state = read_state(grid)
    on_15 = {q: 15 for q, b in state.items() if q[0] in BUS_FIELDS and b == 1
             and (not q[0].startswith("line") or n <= q[1] < n + len(at_1))}
    write_state(grid, {**state, **on_15})
    _solve(grid)
    state = read_state(grid)
    at_0 = sorted(el for (name, el), b in state.items() if name.startswith("line") and b == 0)
    return grid, (at_0, *NO_CONTINGENCY[1:]), {q: 15 for q, b in state.items()
                                                       if q[0] in BUS_FIELDS and b == 1}


@pytest.mark.parametrize("cornered", [False, True])
def test_automatic_reference_and_a_bus_an_action_empties(cornered: bool, solver_atol):
    """``handle_disconnected_grid`` moves the angle reference to the bus the fewest rows island. A row
    emptying a bus counts against it: the reference goes elsewhere, and both the contingency islanding
    the grid's own and the action run. ``cornered``: every other bus is islanded by more rows, the
    reference is the emptied bus: that row alone is not simulated, never a wrong result."""
    grid, island, edits = _next_reference_split()
    with_limits(grid)
    n_lines, state = len(grid.get_lines()), read_state(grid)
    assert int(np.asarray(grid.get_slack_ids_solver())[0]) == 0
    ctgs = [island, ([13], *NO_CONTINGENCY[1:])]
    if cornered:
        ends = [((el + n_lines) if name.startswith("trafo") else el, int(b))
                for (name, el), b in state.items() if name in OTHER_END]
        for bus in sorted({b for _, b in ends} - {1}):
            ctgs += [(sorted({branch for branch, b in ends if b == bus}), *NO_CONTINGENCY[1:])] * 2
    rows = [Row(1, edits, (edits,))]
    ca, res = solve_rows(grid, ctgs, rows, handle_disconnected_grid=True)
    reference = int(np.asarray(ca.batch_bus_ids)[ca.solver._s.reference_bus])
    assert not any(ca.get_batch_unsupported_reasons())
    rep = compare(grid, ctgs, rows, ca, res, solver_atol)
    assert not rep.wrong, rep.summary(rows)
    if cornered:
        assert reference == 1 and res.status[0] == RowStatus.NOT_SIMULATED and rep.n_checked == 0
    else:
        assert reference not in (0, 1) and rep.n_checked == 1
        assert ca.get_row_status()[0] == RowStatus.CONVERGED


def test_held_voltages_stay_at_their_set_point():
    """A bus a row keeps PV while another row releases it has a Vm unknown, its step pinned to 0: |V|
    is the set-point to rounding, whatever the linear solver leaves in dx (cuDSS, ir_n_steps=0)."""
    grid, ctgs, rows = _random(11, 600, distributed=True, magnetising=False)
    _, res = solve_rows(grid, ctgs, rows, handle_disconnected_grid=True)
    state = read_state(grid)
    off: list[str] = []
    n = 0
    for r, row in enumerate(rows):
        if res.status[r] != RowStatus.CONVERGED:
            continue
        for g in grid.get_generators():
            at = {**state, **row.edits}["gen_bus", g.id]
            if at == DISCONNECTED or g.id in ctgs[row.ctg][3] or not np.isfinite(res.V[r, int(at)]):
                continue
            n += 1
            gap = abs(abs(res.V[r, int(at)]) - g.target_vm_pu)
            if gap > parity_tol("state"):
                off.append(f"row {r} gen {g.id} bus {int(at)}: |V| off its set-point by {gap:.2e} pu")
    assert n > 100 and not off, "\n".join(off)


def test_refused_ops_give_a_reason():
    """What cannot be played is refused row by row, never raised for the batch nor run without it."""
    grid = _solve(rich_case14())
    state = read_state(grid)
    for name in {f for f, op in NOT_PLAYABLE if op == "close"}:
        state[name, 0] = DISCONNECTED
    write_state(grid, state)
    with_limits(_solve(grid))
    clean = read_state(rich_case14())
    asked: list[State] = [
        {(f, 0): clean[f, 0]} if op == "close" else {(f, 1): clean[f, 1] + grid.get_n_sub()}
        for f, op in sorted(NOT_PLAYABLE)
    ]
    rows = [Row(0, e, (e,)) for e in asked]
    _, res = solve_rows(grid, [NO_CONTINGENCY], rows)
    for e, status, why in zip(asked, res.status, res.reasons, strict=True):
        assert status == RowStatus.NOT_SIMULATED and why, f"{to_action(e)}: status {status}, reason {why!r}"
    assert isinstance(to_action(asked[0]), Action)
