# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""``test_topo_action_coverage.py``'s property with the outer loops (regulated transformers, a phase
shifter, regulated shunts, reactive limits; host and device) and on several grids in one batch."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import pytest

from gpusim2grid._gpusim2grid import have_ls2g_bridge, have_ls2g_outer_loops
from gpusim2grid.actions import DISCONNECTED
from tests.python.helpers.common import requires_gpu
from tests.python.helpers.outer_device import needs_fp64
from tests.python.helpers.topo import MAX_IT, TOL
from tests.python.helpers.topo_action_coverage import (
    Row,
    State,
    compare,
    controlled_ieee14,
    draw_contingencies,
    draw_rows,
    filled,
    mismatches,
    read_multi_grid_results,
    read_state,
    solve_rows,
    with_limits,
    write_state,
)
from tests.python.helpers.topo_outer_warm_start import TOL_MVA

if TYPE_CHECKING:
    from lightsim2grid.lightsim2grid_cpp import LSGrid

    from gpusim2grid._kwargs import ContingencyAnalysisKwargs
    from gpusim2grid.actions import Action
    from gpusim2grid.enums import LinearSolverKindName, OuterLoopsBackendName

pytest.importorskip("pypowsybl")
pytestmark = [
    requires_gpu,
    needs_fp64,
    pytest.mark.skipif(
        not (have_ls2g_bridge and have_ls2g_outer_loops), reason="needs lightsim2grid's outer loops"
    ),
]

NO_CONTINGENCY: tuple[list[int], ...] = tuple([] for _ in range(10))
BACKENDS = ["host", "device"]
N_ROWS = 300
#: the decisions print their numbers with 6 significant digits (std::ostream's default)
TRACE_PRINT_RTOL = 1e-5


def _grid(loops: tuple[str, ...], changed: State | None = None, freeze_below_kv: float = -1.0) -> LSGrid:
    """``controlled_ieee14`` with these loops only, ``changed`` in it, solved. ``freeze_below_kv``:
    TransformerVoltageControl freezes the generators controlling a bus under it (-1: its own rule)."""
    import lightsim2grid.algorithm as algorithm

    grid = controlled_ieee14()
    grid.clear_outer_loops()
    for loop in loops:
        options = (
            {"max_controlled_nominal_voltage": freeze_below_kv}
            if loop == "TransformerVoltageControl" and freeze_below_kv > 0
            else {}
        )
        grid.add_outer_loop(getattr(algorithm, loop)(**options))
    write_state(grid, {**read_state(grid), **(changed or {})})
    grid.tell_solver_need_reset()
    assert grid.ac_pf(np.ones(grid.total_bus(), dtype=complex), MAX_IT, TOL_MVA).size > 0, (
        "base case diverged"
    )
    return with_limits(grid)


def _options(
    grid: LSGrid, backend: OuterLoopsBackendName, warm: bool, masks: bool = False
) -> ContingencyAnalysisKwargs:
    return {
        "outer_loops": True,
        "outer_loops_backend": backend,
        "init_from_n_powerflow": False,
        "ir_n_steps": 1,
        "scheduling": "continuous",
        "tol": TOL_MVA / grid.get_sn_mva(),
        "strategy_warm_start": warm,
        "handle_disconnected_grid": masks,
    }


def _check(
    grid: LSGrid,
    ctgs: list[tuple[list[int], ...]],
    rows: list[Row],
    atol: float,
    options: ContingencyAnalysisKwargs,
) -> int:
    rep = compare(grid, ctgs, rows, *solve_rows(grid, ctgs, rows, **options), atol)
    assert not rep.wrong, rep.summary(rows)
    return rep.n_checked


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize(
    "loops",
    [("ReactiveLimits",), ("ReactiveLimits", "TransformerVoltageControl", "ShuntVoltageControl")],
    ids=["rl", "rl_tvc_svc"],
)
def test_random_actions(loops: tuple[str, ...], warm: bool, backend: OuterLoopsBackendName, solver_atol):
    grid = _grid(loops, {("line_bus1", 9): DISCONNECTED, ("line_bus2", 9): DISCONNECTED})
    rng = np.random.default_rng(0)
    state = read_state(grid)
    ctgs = draw_contingencies(rng, grid, state)
    rows = draw_rows(rng, grid, state, len(ctgs), N_ROWS)
    assert _check(grid, ctgs, rows, solver_atol, _options(grid, backend, warm)) > N_ROWS // 4


LINE_7_OUT: State = {("line_bus1", 7): DISCONNECTED, ("line_bus2", 7): DISCONNECTED}
LINE_16_OUT: State = {("line_bus1", 16): DISCONNECTED, ("line_bus2", 16): DISCONNECTED}


@pytest.mark.parametrize("backend", BACKENDS)
def test_action_taking_the_other_path_of_a_phase_shifter(backend: OuterLoopsBackendName, solver_atol):
    """T5-6-1 holds its active power only while another path joins its two ends (lines 7 and 16 here):
    the action moving the last one away leaves it nothing to control."""
    grid = _grid(("PhaseControl",), LINE_16_OUT)
    edits: State = {("line_bus2", 7): 24}
    assert _check(grid, [NO_CONTINGENCY], [Row(0, edits, (edits,))], solver_atol,
                  _options(grid, backend, warm=False)) == 1


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "changed, edits",
    [
        ({**LINE_16_OUT, **LINE_7_OUT}, {("line_bus1", 7): 5, ("line_bus2", 7): 10}),
        ({**LINE_16_OUT, ("line_bus2", 7): 24}, {("line_bus2", 7): 10}),
        ({**LINE_16_OUT, ("line_bus2", 7): DISCONNECTED}, {("line_bus2", 7): 10}),
    ],
    ids=["closes", "moves_back", "closes_one_end"],
)
def test_action_giving_a_phase_shifter_its_other_path(
    changed: State, edits: State, backend: OuterLoopsBackendName, solver_atol
):
    """It would start holding its active power, for which the grid's own solve reserved no unknown:
    refused, saying so. The same action runs when its contingency takes that path out, and so does a
    move that gives it none."""
    grid = _grid(("PhaseControl",), changed)
    line_7, line_16 = (([b], *NO_CONTINGENCY[1:]) for b in (7, 16))  # 16 is out already: nothing tripped
    elsewhere: State = {("line_bus2", 0): 15, ("line_bus1", 2): 15}
    rows = [Row(0, edits, (edits,)), Row(1, edits, (edits,)), Row(0, elsewhere, (elsewhere,))]
    ctgs = [line_16, line_7]
    ca, res = solve_rows(grid, ctgs, rows, **_options(grid, backend, warm=False))
    assert "phase shifter" in res.reasons[0] and not any(res.reasons[1:]), res.reasons
    rep = compare(grid, ctgs, rows, ca, res, solver_atol)
    assert not rep.wrong, rep.summary(rows)
    # tripping line 7 cuts off the busbar it alone stands on in one of the grids
    alone = changed.get(("line_bus2", 7)) == 24
    assert (rep.n_checked, rep.n_islanded) == ((1, 1) if alone else (2, 0))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("by_action", [True, False], ids=["action", "grid_already_there"])
def test_transformer_control_after_a_regulating_generator_moved(
    by_action: bool, backend: OuterLoopsBackendName, solver_atol
):
    """Every generator freezes at its reactive limit, then TransformerVoltageControl switches T4-7-1 on:
    the solve after it must move the ratio."""
    split: State = {("gen_bus", 1): 15, ("line_bus2", 0): 15, ("line_bus1", 2): 15}
    line_9: State = {("line_bus1", 9): DISCONNECTED, ("line_bus2", 9): DISCONNECTED}
    grid = _grid(
        ("ReactiveLimits", "TransformerVoltageControl"), line_9 if by_action else {**line_9, **split}
    )
    keep: State = {("load_bus", 0): 1}
    edits = split if by_action else keep
    ctg = (*NO_CONTINGENCY[:4], [5], *NO_CONTINGENCY[5:])
    rows = [Row(0, edits, (edits,))]
    assert _check(grid, [ctg], rows, solver_atol, _options(grid, backend, warm=False)) == 1


def _decisions(grid: LSGrid, edits: State, backend: OuterLoopsBackendName) -> tuple[list[str], list[float]]:
    """What the loops decided on the row of these edits (none: the grid as it is): the text without its
    numbers, and the numbers."""
    from gpusim2grid import ContingencyAnalysisGPU

    options: ContingencyAnalysisKwargs = {
        **_options(grid, backend, warm=False), "keep_outer_trace": True, "nb_iter": MAX_IT, "batch_size": 4
    }
    ca = ContingencyAnalysisGPU(grid, **options)
    ca.add_contingencies_by_branch_id([[]])
    if edits:
        ca.set_actions(Row(0, edits, (edits,)).actions())
        ca.add_strategies([(0, [0])])
    ca.compute()
    assert not any(ca.get_batch_unsupported_reasons()), ca.get_batch_unsupported_reasons()
    outer = ca.get_outer_results()[-1]
    assert outer is not None
    text = list(outer.decisions)
    number = r"(?<==)[-+.\d]+(?:e[-+]?\d+)?"
    return [re.sub(number, "", t) for t in text], [float(x) for t in text for x in re.findall(number, t)]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("direction", ["leaves", "joins"])
@pytest.mark.parametrize("end", [("line_bus1", 7), ("line_bus1", 9), ("trafo_bus2", 2)], ids=str)
def test_load_moved_off_or_onto_a_generator_bus_the_transformer_control_freezes(
    end: tuple[str, int], direction: str, backend: OuterLoopsBackendName
):
    """TransformerVoltageControl freezes generator 3 at its bus' injection less the load standing there
    (load 4, on the row's own bus). The ratio it then solves for ends at its range's limit whatever the
    freeze, so the voltages do not tell: the decisions do."""
    loops = ("TransformerVoltageControl",)
    here = _grid(loops, freeze_below_kv=50.0)
    away: State = {("load_bus", 4): 19, end: 19}
    there = _grid(loops, away, freeze_below_kv=50.0)
    if direction == "leaves":
        (text, values), (ref_text, ref) = _decisions(here, away, backend), _decisions(there, {}, backend)
    else:
        text, values = _decisions(there, {("load_bus", 4): 5, end: 5}, backend)
        ref_text, ref = _decisions(here, {}, backend)
    assert text == ref_text and len(ref) > 0
    np.testing.assert_allclose(values, ref, rtol=TRACE_PRINT_RTOL)


@pytest.mark.parametrize("linear_solver", ["cudss", "own_lu"])
def test_random_actions_on_several_grids(linear_solver: LinearSolverKindName, solver_atol):
    """Snapshots numbered differently, each with an open line and a half-open one, their own strategies."""
    from gpusim2grid.multi_grid import MultiGridContingencyAnalysisGPU
    from tests.python.helpers.multi_grid import ieee14_series

    rng = np.random.default_rng(0)
    grids = [s.grid for s in ieee14_series(n_busbar_per_sub=2)]
    ctgs: list[list[tuple[list[int], ...]]] = []
    rows: list[list[Row]] = []
    for k, grid in enumerate(grids):
        state = read_state(grid)
        on = [el for (name, el), b in state.items() if name == "line_bus1" and b != DISCONNECTED]
        out, half = on[9 + k % 2], on[11]
        write_state(
            grid,
            {
                **state,
                ("line_bus1", out): DISCONNECTED,
                ("line_bus2", out): DISCONNECTED,
                ("line_bus2", half): DISCONNECTED,
            },
        )
        grid.tell_solver_need_reset()
        assert grid.ac_pf(np.full(grid.total_bus(), 1.04, dtype=complex), MAX_IT, TOL).size > 0
        with_limits(grid)
        state = read_state(grid)
        # generator trips and moves need the outer loops there (a reason says so)
        ctgs.append([c for c in draw_contingencies(rng, grid, state) if not c[3]])
        rows.append(
            [
                r
                for r in draw_rows(rng, grid, state, len(ctgs[-1]), 150)
                if not any(q[0] == "gen_bus" and v != state[q] for q, v in r.edits.items())
            ]
        )
    mg = MultiGridContingencyAnalysisGPU(
        grids,
        nb_iter=MAX_IT,
        batch_size=64,
        compute_limit_violations=True,
        violation_capacity=128,
        linear_solver=linear_solver,
    )
    mg.add_contingencies(ctgs)
    actions: list[list[Action]] = []
    strategies: list[list[tuple[int, list[int]]]] = []
    for of_grid in rows:
        actions.append([])
        strategies.append([])
        for row in of_grid:
            own = row.actions()
            strategies[-1].append((row.ctg, list(range(len(actions[-1]), len(actions[-1]) + len(own)))))
            actions[-1] += own
    mg.set_actions(actions)
    mg.add_strategies(strategies)
    mg.compute()
    for p, grid in enumerate(grids):
        res = read_multi_grid_results(mg, p, len(ctgs[p]), grid.total_bus())
        start = filled(np.asarray(grid.get_V()), grid.get_n_sub())
        rep = mismatches(grid, rows[p], ctgs[p], res, solver_atol, [start] * len(ctgs[p]), masks=True)
        assert not rep.wrong, f"grid {p}: {rep.summary(rows[p])}"
        assert rep.n_checked > 50
