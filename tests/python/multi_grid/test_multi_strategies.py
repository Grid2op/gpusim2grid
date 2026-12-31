"""Remedial actions in a multi-grid batch (docs/dev_notes/multi_network_plan.md, remedial steps 1-5):
each grid's actions and strategies, its rows its contingencies then its strategies. Every row must
be its own grid's ContingencyAnalysisGPU row with the same actions, strategies, condition and warm
start: status, Newton iterations, voltages to rounding, limit violations, and the currents of a
transformer whose tap a strategy changes.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from gpusim2grid import ContingencyAnalysisGPU, MultiGridContingencyAnalysisGPU, _gpusim2grid
from gpusim2grid._typing import LSGrid
from gpusim2grid.actions import Action
from gpusim2grid.contingency_analysis._limit_violations import LimitViolation
from gpusim2grid.contingency_analysis._strategies import ResultRows, StrategyCondition
from gpusim2grid.multi_grid import GridUnion
from tests.python.helpers.common import parity_tol, requires_gpu
from tests.python.helpers.multi_grid import rotated
from tests.python.helpers.outer_device import MAX_IT, TOL_MVA, needs_fp64, needs_outer_loops
from tests.python.helpers.topo import with_current_limits

pytestmark = [
    requires_gpu,
    needs_fp64,
    pytest.mark.skipif(not hasattr(_gpusim2grid, "_multi_grid_session"),
                       reason="built without the lightsim2grid bridge"),
]

#: Newton budget of a row and its convergence (pu) without outer loops: inputs, not bounds
NB_ITER = 20
TOL = 1e-8
#: a small batch: the rows of several grids share every slot, the tail runs
BATCH = 16

Ctg = tuple[list[int], list[int], list[int], list[int], list[int], list[int]]


def _lines(grid: LSGrid) -> list[int]:
    return [i for i, el in enumerate(grid.get_lines()) if el.connected_global]


def _contingencies(grid: LSGrid) -> list[Ctg]:
    """Five N-1 of lines, a transformer, a load with a line's end."""
    lines = _lines(grid)
    n_lines = len(grid.get_lines())
    ctgs: list[Ctg] = [([b], [], [], [], [], []) for b in lines[:5]]
    ctgs.append(([n_lines + 2], [], [], [], [], []))
    ctgs.append(([], [], [0], [], [lines[6]], []))
    return ctgs


def _actions(grid: LSGrid, with_gen: bool) -> list[Action]:
    """Nothing, a line opened at end 1 / end 2, a load out, a tap ratio, a phase shift, two at once;
    a generator out (``with_gen``: the outer loops)."""
    lines = _lines(grid)
    t0 = grid.get_trafos()[0]
    return [
        Action(),
        Action(line_bus1={lines[7]: -1}),
        Action(line_bus2={lines[9]: -1}),
        Action(load_bus={4: -1}),
        Action(trafo_ratio={0: float(t0.ratio) * 1.03}),
        Action(trafo_shift_deg={1: 4.0}),
        Action(line_bus1={lines[7]: -1}, load_bus={4: -1}),
    ] + ([Action(gen_bus={g: -1}) for g, el in enumerate(grid.get_generators()) if el.connected][:2]
         if with_gen else [])


def _strategies(n_ctg: int, n_act: int) -> list[tuple[int, list[int]]]:
    out = [(c, [a]) for c in range(n_ctg) for a in range(n_act)]
    return out + [(0, [1, 3]), (n_ctg - 1, [4, 5])]


def _move_actions(grid: LSGrid, with_gen: bool) -> list[Action]:
    """Bus moves onto the second bus of a substation: VL4's load and the end of L2-4-1 there (the
    bus_split snapshot's own split: nothing moves in that one, a spare bus in the others), the ends
    of T4-9-1 and L4-5-1 there (onto a bus the bus_split snapshot has); with the outer loops a
    generator, B6-G, with the end of L6-12-1 (its former bus released, the new one held PV)."""
    n_sub = grid.get_n_sub()
    subs = [str(x) for x in grid.get_substation_names()]
    lines = [str(x) for x in grid.get_line_names()]
    trafos = [str(x) for x in grid.get_trafo_names()]
    vl4, vl6 = subs.index("VL4"), subs.index("VL6")
    load4 = next(int(el.id) for el in grid.get_loads() if el.bus_id % n_sub == vl4)
    out = [
        Action(load_bus={load4: vl4 + n_sub}, line_bus2={lines.index("L2-4-1"): vl4 + n_sub}),
        Action(trafo_bus1={trafos.index("T4-9-1"): vl4 + n_sub},
               line_bus1={lines.index("L4-5-1"): vl4 + n_sub}),
    ]
    if with_gen:
        gen6 = next(int(el.id) for el in grid.get_generators() if el.bus_id % n_sub == vl6)
        out.append(Action(gen_bus={gen6: vl6 + n_sub}, line_bus1={lines.index("L6-12-1"): vl6 + n_sub}))
    return out


def _move_strategies(n_ctg: int, n_act: int) -> list[tuple[int, list[int]]]:
    return [(c, [a]) for c in range(n_ctg) for a in range(n_act)] + [(0, [0, 1])]


def _own(grid: LSGrid, ctgs: list[Ctg], actions: list[Action], strategies: list[tuple[int, list[int]]],
         outer: bool, **kw: Any) -> ContingencyAnalysisGPU:
    if outer:
        kw |= {"outer_loops": True, "outer_loops_backend": "device", "nb_iter": MAX_IT,
               "tol": TOL_MVA / grid.get_sn_mva(), "init_from_n_powerflow": True}
    else:
        kw |= {"nb_iter": NB_ITER, "tol": TOL}
    capacity = kw.pop("violation_capacity", None)   # an attribute there, not an argument
    ca = ContingencyAnalysisGPU(grid, scheduling="continuous", handle_disconnected_grid=True,
                                reference_slack="grid", **kw, batch_size=BATCH)
    if capacity is not None:
        ca.violation_capacity = capacity
    ca.add_contingencies(ctgs)
    ca.set_actions(actions)
    ca.add_strategies(strategies)
    ca.compute()
    return ca


def _multi(grids: list[LSGrid], outer: bool, actions_of: Callable[[LSGrid, bool], list[Action]] = _actions,
           strategies_of: Callable[[int, int], list[tuple[int, list[int]]]] = _strategies,
           **kw: Any) -> tuple[MultiGridContingencyAnalysisGPU, list[Any]]:
    if outer:
        kw |= {"outer_loops": True, "nb_iter": MAX_IT, "tol": TOL_MVA / grids[0].get_sn_mva(),
               "max_iter_base": MAX_IT, "tol_base": max(TOL_MVA / grids[0].get_sn_mva(), 1e-8)}
    else:
        kw |= {"nb_iter": NB_ITER, "tol": TOL}
    mg = MultiGridContingencyAnalysisGPU(grids, batch_size=BATCH, **kw)
    ctgs = [_contingencies(g) for g in grids]
    actions = [actions_of(g, outer) for g in grids]
    strategies = [strategies_of(len(c), len(a)) for c, a in zip(ctgs, actions, strict=True)]
    mg.add_contingencies(ctgs)
    mg.set_actions(actions)
    mg.add_strategies(strategies)
    mg.compute()
    return mg, [ctgs, actions, strategies]


def _text(rows: list[list[LimitViolation]]) -> list[list[str]]:
    """The records as text: a GRID record's NaN value / limit compare equal."""
    return [[repr(v) for v in row] for row in rows]


def _key(v: LimitViolation) -> tuple[int, int, int, int]:
    return (int(v.element_type), v.element_id, v.side, int(v.violation_type))


def _same_rows(mg: MultiGridContingencyAnalysisGPU, grids: list[LSGrid], inputs: list[Any], outer: bool,
               solver_atol: float, up_to_an_angle: bool = False, **kw: Any) -> tuple[int, int]:
    """Every grid's rows are its own analysis'; the number of violation records compared and of
    strategy rows the outer loops acted on. ``up_to_an_angle``: V compared up to a constant angle
    per row (a grid moved onto the batch's angle reference)."""
    ctgs, actions, strategies = inputs
    n_recs = acted = 0
    for p, grid in enumerate(grids):
        own = _own(grid, ctgs[p], actions[p], strategies[p], outer, **kw)
        n = len(ctgs[p]) + len(strategies[p])
        assert mg.n_strategies(p) == len(strategies[p])
        assert_array_equal(mg.get_row_status(p), own.get_row_status(), err_msg=f"grid {p}")
        assert_array_equal(mg.get_row_iterations(p), own.get_row_iterations(), err_msg=f"grid {p}")
        v_own = own.V_results.to_numpy().reshape(n, -1)
        v = mg.get_V(p)
        conv = np.asarray(own.get_row_status()) == 0
        v_c, v_own_c = v[conv], v_own[conv]
        if up_to_an_angle:
            v_c = rotated(v_c, v_own_c)
        assert_array_equal(np.isnan(v_c), np.isnan(v_own_c), err_msg=f"grid {p}: masked buses")
        assert_allclose(np.nan_to_num(v_c), np.nan_to_num(v_own_c), rtol=0,
                        atol=parity_tol("state"), err_msg=f"grid {p}")
        if outer:
            status = np.asarray(own.get_row_status())
            for k, (r, ro) in enumerate(zip(mg.get_outer_results(p), own.get_outer_results(), strict=True)):
                if ro is None:   # a row it never ran (statuses compared above)
                    assert status[k] == 3, f"grid {p}, row {k}"
                    continue
                assert (r.status, r.nb_outer_iterations, r.nb_nr_iterations) == \
                    (ro.status, ro.nb_outer_iterations, ro.nb_nr_iterations), f"grid {p}, row {k}"
                acted += int(k >= len(ctgs[p]) and ro.nb_outer_iterations > 0)
        if kw.get("compute_limit_violations"):
            for r, (a, b) in enumerate(zip(mg.get_violations(p), own.get_violations(), strict=True)):
                ka, kb = {_key(x): x for x in a}, {_key(x): x for x in b}
                assert ka.keys() == kb.keys(), f"grid {p} row {r}"
                for k, x in ka.items():
                    if np.isfinite(x.value):
                        assert_allclose(x.value, kb[k].value, rtol=0, atol=solver_atol * 1e3)
                        assert x.limit == pytest.approx(kb[k].limit), f"grid {p} row {r}: configured limit"
                n_recs += len(a)
            assert not mg.get_violations_truncated(p).any()
            # ResultRows: the contingencies' and the strategies' records, in row order
            n_ctg = len(ctgs[p])
            mine_all = _text(mg.get_violations(p))
            assert _text(mg.get_violations(p, ResultRows.CONTINGENCIES)) == mine_all[:n_ctg]
            assert _text(mg.get_violations(p, "STRATEGIES")) == mine_all[n_ctg:]
            assert_array_equal(mg.get_V(p, ResultRows.STRATEGIES), v[n_ctg:])
            # the strategies that ran, the most loaded branch of every row
            assert_array_equal(mg.get_strategy_ran(p), own.get_strategy_ran(), err_msg=f"grid {p}")
            rho, branch = mg.get_max_loading(p)
            rho_own, branch_own = own.get_max_loading()
            assert_array_equal(np.isnan(rho), np.isnan(rho_own), err_msg=f"grid {p}: rows with a loading")
            ok = np.isfinite(rho_own)
            assert ok.any()
            assert_allclose(rho[ok], rho_own[ok], rtol=parity_tol("state"), atol=0, err_msg=f"grid {p}")
            assert_array_equal(branch, branch_own, err_msg=f"grid {p}")
            rho_s, _ = mg.get_max_loading(p, ResultRows.STRATEGIES)
            assert_array_equal(rho_s, rho[n_ctg:])
            counts, own_counts = mg.get_violation_counts(p), own.get_violation_counts()
            for k in ("low_voltage", "high_voltage", "current"):
                assert_array_equal(counts[k], own_counts[k], err_msg=f"grid {p} {k}")
            # the currents, the transformers whose tap a strategy changes among them
            own.compute_flows()
            n_br = len(grid.get_lines()) + len(grid.get_trafos())
            rows = np.flatnonzero(conv)
            for side, (mine, theirs) in enumerate(zip(mg.get_flows(p, rows),
                                                      (own.or_amps.to_numpy(), own.ex_amps.to_numpy()),
                                                      strict=True)):
                theirs = theirs.reshape(n, n_br)[rows]
                ok = np.isfinite(mine)
                # relative to the currents' scale: a branch carrying next to nothing (a line opened
                # at one end) is rounding around 0
                scale = float(np.max(np.abs(theirs[ok])))
                assert_allclose(mine[ok], theirs[ok], rtol=0, atol=parity_tol("state") * scale,
                                err_msg=f"grid {p} side {side + 1}")
    return n_recs, acted


@pytest.mark.parametrize("warm", [False, True], ids=["from_n", "warm"])
@pytest.mark.parametrize("condition", [StrategyCondition.TRUE, StrategyCondition.ANY_VIOLATION])
@pytest.mark.parametrize("threshold", [1.0, 0.9])
def test_strategy_rows_are_their_own_grids(ieee14_day, solver_atol, warm, condition, threshold):
    """Each strategy from its grid's N state or its contingency's (warm), all of them or only those
    of a contingency violating a limit (at violation_threshold): every row is its grid's own
    analysis' -- results, violations (the configured limits in the records), max loading."""
    grids = [with_current_limits(s.grid, 1.05) for s in ieee14_day]
    # every record kept (40 branch ends at most): with both sides of a branch limited at the same
    # factor of their base current, two records tie at the cut-off and rounding would pick one
    kw = {"compute_limit_violations": True, "violation_capacity": 64, "violation_threshold": threshold,
          "strategy_warm_start": warm, "strategy_condition": condition}
    mg, inputs = _multi(grids, outer=False, **kw)
    assert not any(mg.get_batch_unsupported_reasons())
    n_recs, _ = _same_rows(mg, grids, inputs, False, solver_atol, **kw)
    assert n_recs > 0, "no violation on these grids: nothing compared"
    if condition is StrategyCondition.ANY_VIOLATION and threshold == 1.0:
        # some contingencies violate nothing: their strategies are not run (NOT_SIMULATED)
        status = np.concatenate([mg.get_row_status(p)[len(inputs[0][p]):] for p in range(len(grids))])
        assert (status == 3).any() and (status == 0).any()


def test_generator_strategy_needs_the_outer_loops(ieee14_day):
    """Without the outer loops a strategy taking a generator out is not simulated yet, with its
    reason; its contingency and the other strategies run."""
    grids = [s.grid for s in ieee14_day[:2]]
    mg = MultiGridContingencyAnalysisGPU(grids, batch_size=BATCH, nb_iter=NB_ITER, tol=TOL)
    mg.add_contingencies_by_branch_id([[[_lines(g)[0]]] for g in grids])
    mg.set_actions([[Action(gen_bus={1: -1}), Action(load_bus={4: -1})] for _ in grids])
    mg.add_strategies([[(0, [0]), (0, [1])] for _ in grids])
    mg.compute()
    for p in range(len(grids)):
        reasons = mg.get_batch_unsupported_reasons(p)
        assert reasons[0] == "" and reasons[2] == "" and "outer loops" in reasons[1]
        assert_array_equal(mg.get_row_status(p), [0, 3, 0])


def test_contingencies_reset_the_strategies(ieee14_day):
    grids = [s.grid for s in ieee14_day[:2]]
    mg = MultiGridContingencyAnalysisGPU(grids, batch_size=BATCH, nb_iter=NB_ITER, tol=TOL)
    mg.add_contingencies_by_branch_id([[[_lines(g)[0]]] for g in grids])
    mg.set_actions([[Action()] for _ in grids])
    mg.add_strategies([[(0, [0])] for _ in grids])
    assert mg.n_rows == 4
    mg.add_contingencies_by_branch_id([[[_lines(g)[1]], [_lines(g)[2]]] for g in grids])
    assert mg.n_rows == 4 and mg.n_strategies(0) == 0
    with pytest.raises(ValueError, match="action indices"):
        mg.add_strategies([[(0, [3])], []])


@needs_outer_loops
@pytest.mark.parametrize("warm", [False, True], ids=["from_n", "warm"])
def test_strategy_rows_with_outer_loops(ieee14_outer_day, solver_atol, warm):
    """Outer-loop grids: the same, generator trips among the actions; each strategy's loops resumed
    from its grid's N solve, or (warm) from where its contingency's ended."""
    grids = [s.grid for s in ieee14_outer_day]
    mg, inputs = _multi(grids, outer=True, strategy_warm_start=warm)
    assert not any(mg.get_batch_unsupported_reasons())
    _, acted = _same_rows(mg, grids, inputs, True, solver_atol, strategy_warm_start=warm)
    assert acted > 0, "the loops never acted on a strategy: nothing compared"


# own LU: cuDSS is not run-to-run reproducible on a multi-grid batch (test_multi_outer.py)
@needs_outer_loops
@pytest.mark.parametrize("warm", [False, True], ids=["from_n", "warm"])
def test_strategy_rows_with_distributed_slack_inner_newton(ieee14_dist_day, solver_atol, warm):
    """NROuterDist_KLU grids: a warm strategy also resumes the units its contingency's
    DistributedSlack parked; the last grid's reference moved (its rows up to a constant angle)."""
    grids = [s.grid for s in ieee14_dist_day]
    kw = {"strategy_warm_start": warm, "linear_solver": "own_lu"}
    mg, inputs = _multi(grids, outer=True, **kw)
    assert not any(mg.get_batch_unsupported_reasons())
    _, acted = _same_rows(mg, grids, inputs, True, solver_atol, up_to_an_angle=True, **kw)
    assert acted > 0, "the loops never acted on a strategy: nothing compared"


def _spare_counts(mg: MultiGridContingencyAnalysisGPU, grids: list[LSGrid], subs: list[str]) -> None:
    """A grid's spare buses are the second buses of ``subs`` it does not have connected (the
    bus_split snapshot has VL4's), and a spare bus is the union bus of that key: the union only
    grows by the keys no grid has."""
    new_keys: set[tuple[str, int]] = set()
    for p, grid in enumerate(grids):
        n_sub = grid.get_n_sub()
        names = [str(x) for x in grid.get_substation_names()]
        to_solver = np.asarray(grid.id_me_to_ac_solver())
        spare = [names.index(s) + n_sub for s in subs if to_solver[names.index(s) + n_sub] < 0]
        assert mg.n_spare_buses(p) == len(spare), f"grid {p}"
        assert sorted(mg.batch_bus_ids(p)[-len(spare):].tolist() if spare else []) == sorted(spare)
        new_keys |= {(s, 1) for s in subs}
    present = set(GridUnion.build(grids).bus_keys)
    assert mg.union.n_bus == len(present) + len(new_keys - present)


@pytest.mark.parametrize("warm", [False, True], ids=["from_n", "warm"])
def test_bus_moves_are_their_own_grids(ieee14_day_2bb, solver_atol, warm):
    """Strategies moving elements to another bus of their substation (remedial step 5): each grid's
    spare buses join the union, a bus one snapshot splits off and another has being one union bus;
    every row is its grid's own analysis' -- results, violations, max loading, the currents of the
    moved branches."""
    grids = [with_current_limits(s.grid, 1.05) for s in ieee14_day_2bb]
    kw = {"compute_limit_violations": True, "violation_capacity": 64, "strategy_warm_start": warm}
    mg, inputs = _multi(grids, outer=False, actions_of=_move_actions, strategies_of=_move_strategies, **kw)
    assert not any(mg.get_batch_unsupported_reasons())
    _spare_counts(mg, grids, ["VL4"])
    for p in range(len(grids)):
        ids = mg.batch_bus_ids(p)
        assert ids.shape == (mg.get_V(p).shape[1],)
    n_recs, _ = _same_rows(mg, grids, inputs, False, solver_atol, **kw)
    assert n_recs > 0


def test_generator_move_needs_the_outer_loops(ieee14_day_2bb):
    grids = [s.grid for s in ieee14_day_2bb[:2]]
    mg = MultiGridContingencyAnalysisGPU(grids, batch_size=BATCH, nb_iter=NB_ITER, tol=TOL)
    mg.add_contingencies_by_branch_id([[[_lines(g)[0]]] for g in grids])
    mg.set_actions([_move_actions(g, with_gen=True) for g in grids])
    mg.add_strategies([[(0, [0]), (0, [2])] for _ in grids])
    mg.compute()
    for p in range(len(grids)):
        reasons = mg.get_batch_unsupported_reasons(p)
        assert reasons[:2] == ["", ""] and "outer loops" in reasons[2]
        assert_array_equal(mg.get_row_status(p), [0, 0, 3])


# own LU: cuDSS is not run-to-run reproducible on a multi-grid batch (test_multi_outer.py)
@needs_outer_loops
@pytest.mark.parametrize("warm", [False, True], ids=["from_n", "warm"])
def test_bus_moves_with_outer_loops(ieee14_outer_day_2bb, solver_atol, warm):
    """Outer-loop grids: the same moves and a generator moved with a line end -- its new bus held PV
    by the loops, its former one released."""
    grids = [s.grid for s in ieee14_outer_day_2bb]
    kw = {"strategy_warm_start": warm, "linear_solver": "own_lu"}
    mg, inputs = _multi(grids, outer=True, actions_of=_move_actions, strategies_of=_move_strategies, **kw)
    assert not any(mg.get_batch_unsupported_reasons())
    _spare_counts(mg, grids, ["VL4", "VL6"])
    _same_rows(mg, grids, inputs, True, solver_atol, **kw)
