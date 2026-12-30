# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Actions closing a branch the grid holds open, at both ends or at one end only.

lightsim2grid's batches do not close a branch open at one end, so every row is checked against
its one-off solve. The reference closes the branch with lightsim2grid's own calls, written out
here (``_close``), not through ``Action.apply_to``: ``change_bus*`` alone leaves an open end open,
and a reference going through the code under test would agree with a row that closes nothing.
lightsim2grid's own opening / closing is not taken on trust either: ``test_the_reference_itself``
checks it against a Ybus built by hand, and ``test_closing_a_branch`` compares with the grid whose
branch was never opened."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from gpusim2grid import RowStatus
from gpusim2grid._gpusim2grid import have_ls2g_bridge, have_ls2g_outer_loops
from gpusim2grid.actions import Action
from tests.python.helpers.common import requires_gpu
from tests.python.helpers.nonnull import nn
from tests.python.helpers.topo import (
    MAX_IT,
    TOL,
    Strategy,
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
from tests.python.helpers.topo_branch_ends import _action, _el, _set_ends, _solve, _subs

if TYPE_CHECKING:
    from lightsim2grid.lightsim2grid_cpp import LSGrid

    from gpusim2grid import ContingencyAnalysisGPU

pytestmark = [requires_gpu, pytest.mark.skipif(not have_ls2g_bridge, reason="needs the lightsim2grid bridge")]

BATCH: int = 8
LINE: int = 2  # case14, buses 1 - 2 (0-based): both stay connected without it
TRAFO: int = 0  # case14, buses 3 - 6
#: which ends the base case holds open
OPEN_ENDS: list[Any] = [
    pytest.param((1, 2), id="both_ends_open"),
    pytest.param((1,), id="end_1_open"),
    pytest.param((2,), id="end_2_open"),
]


def _open(grid: LSGrid, kind: str, el: int, ends: tuple[int, ...]) -> LSGrid:
    """``grid`` with these ends of the branch open, solved."""
    _set_ends(grid, kind, el, dict.fromkeys(ends))
    return _solve(grid)


def _closed(kind: str, el: int, buses: dict[int, int]) -> Callable[[LSGrid], None]:
    """The reference's side of ``_action``."""
    return lambda g: _set_ends(g, kind, el, dict(buses))


def _run(
    grid: LSGrid,
    settings: dict[str, Any],
    ctgs: list[list[int]],
    actions: list[Action],
    strategies: list[Strategy],
    **kw: Any,
) -> tuple[ContingencyAnalysisGPU, np.ndarray]:
    ca = make_ca(grid, settings, batch_size=BATCH, **kw)
    ca.add_contingencies_by_branch_id(ctgs)
    ca.set_actions(actions)
    ca.add_strategies(strategies)
    ca.compute()
    return ca, batch_V_global(ca, len(ctgs) + len(strategies), grid.total_bus())


# ---------------------------------------------------------------- Action.apply_to
@pytest.mark.parametrize("kind", ["line", "trafo"])
@pytest.mark.parametrize("ends", OPEN_ENDS)
def test_apply_to_closes_an_open_branch(kind: str, ends: tuple[int, ...]):
    """apply_to closes the ends the action places, on the bus it names (also a busbar 2)."""
    grid = case14()
    el = LINE if kind == "line" else TRAFO
    subs = _subs(grid, kind, el)
    buses = {1: subs[1], 2: bus2(grid, subs[2])}
    _open(grid, kind, el, ends)
    _action(kind, el, buses).apply_to(grid)
    after = _el(grid, kind, el)
    assert after.connected1 and after.connected2
    assert (after.bus1_id, after.bus2_id) == (buses[1], buses[2])


@pytest.mark.parametrize("side", [1, 2])
def test_apply_to_closes_the_named_end_only(side: int):
    """One end named on a line open at both: the other end stays open."""
    grid = _open(case14(), "line", LINE, (1, 2))
    _action("line", LINE, {side: _subs(grid, "line", LINE)[side]}).apply_to(grid)
    after = grid.get_lines()[LINE]
    assert (after.connected1, after.connected2) == (side == 1, side == 2)


def test_apply_to_reconnects_an_injection():
    grid = case14()
    load = grid.get_loads()[2]
    bus = int(load.bus_id)
    grid.deactivate_load(load.id)
    Action(load_bus={load.id: bus}).apply_to(grid)
    assert grid.get_loads()[2].connected and grid.get_loads()[2].bus_id == bus


# ---------------------------------------------------------------- the reference
@pytest.mark.parametrize("kind", ["line", "trafo"])
@pytest.mark.parametrize("solve_between", [False, True])
def test_the_reference_itself(kind: str, solve_between: bool):
    """lightsim2grid's Ybus after any opening / closing of either end, whatever state the branch
    comes from and with its solver kept, is the closed grid's with the branch's block replaced by
    hand: Kron-reduced onto the end left closed."""
    el = LINE if kind == "line" else TRAFO
    base = case14()
    b = _el(base, kind, el)
    f, t = int(b.bus1_id), int(b.bus2_id)
    y11, y12, y21, y22 = b.yac_11, b.yac_12, b.yac_21, b.yac_22
    Y_out: np.ndarray = base.get_Ybus_solver().toarray()  # solver bus = global bus on this grid
    np.testing.assert_array_equal(np.asarray(base.id_ac_solver_to_me()), np.arange(base.get_n_sub()))
    Y_out[np.ix_([f, t], [f, t])] -= np.array([[y11, y12], [y21, y22]])
    blocks = {
        (f, t): np.array([[y11, y12], [y21, y22]]),
        (f, None): np.array([[y11 - y12 * y21 / y22, 0], [0, 0]]),
        (None, t): np.array([[0, 0], [0, y22 - y21 * y12 / y11]]),
        (None, None): np.zeros((2, 2)),
    }
    for start in blocks:
        for end, block in blocks.items():
            grid = case14()
            _set_ends(grid, kind, el, {1: start[0], 2: start[1]})
            for step in ([start, end] if solve_between else [end]):
                _set_ends(grid, kind, el, {1: step[0], 2: step[1]})
                assert grid.ac_pf(np.ones(grid.total_bus(), dtype=complex), MAX_IT, TOL).size > 0
            want = Y_out.copy()
            want[np.ix_([f, t], [f, t])] += block
            np.testing.assert_allclose(grid.get_Ybus_solver().toarray(), want, atol=1e-12, rtol=0)


# ---------------------------------------------------------------- the batch
@pytest.mark.parametrize("settings", ca_settings())
@pytest.mark.parametrize("kind", ["line", "trafo"])
@pytest.mark.parametrize("ends", OPEN_ENDS)
def test_closing_a_branch(
    settings: dict[str, Any], kind: str, ends: tuple[int, ...], solver_atol: float
):
    """The open ends closed on their own buses, alone and after a contingency: voltages, and both
    currents of the closed branch, are lightsim2grid's, and the voltages those of the grid whose
    branch was never opened. Only the open ends are named."""
    el = LINE if kind == "line" else TRAFO
    never_opened = case14()
    grid = _open(case14(), kind, el, ends)
    subs = _subs(grid, kind, el)
    buses = {e: subs[e] for e in ends}
    ctgs = [[], [0], [branch_id_of_trafo(grid, 1)]]
    ca, V = _run(grid, settings, ctgs, [_action(kind, el, buses)], [(c, [0]) for c in range(len(ctgs))])
    assert not any(ca.get_batch_unsupported_reasons())
    assert ca.n_spare_buses == 0
    ca.compute_flows()
    n_rows = 2 * len(ctgs)
    nb = nn(ca.n_branches)
    or_ka = ca.or_amps.to_numpy().reshape(n_rows, nb) * 1e-3
    ex_ka = ca.ex_amps.to_numpy().reshape(n_rows, nb) * 1e-3
    b = el if kind == "line" else branch_id_of_trafo(grid, el)
    for c, ctg in enumerate(ctgs):
        V_open, _ = oracle(grid, branches=ctg)
        assert_row_matches(V[c], V_open, solver_atol)  # the contingency's own row keeps it open
        V_ref, ref = oracle(grid, branches=ctg, apply=_closed(kind, el, buses))
        r = len(ctgs) + c
        assert_row_matches(V[r], V_ref, solver_atol)
        assert_row_matches(V[r], oracle(never_opened, branches=ctg)[0], solver_atol)
        res1, res2 = (
            (ref.get_line_res1(), ref.get_line_res2()) if kind == "line"
            else (ref.get_trafo_res1(), ref.get_trafo_res2())
        )
        assert res1[3][el] > 0.0 and res2[3][el] > 0.0
        np.testing.assert_allclose(or_ka[r, b], res1[3][el], atol=10 * solver_atol, rtol=0)
        np.testing.assert_allclose(ex_ka[r, b], res2[3][el], atol=10 * solver_atol, rtol=0)


@pytest.mark.parametrize("settings", ca_settings())
@pytest.mark.parametrize("side", [1, 2])
def test_closing_one_end_of_a_fully_open_line(settings: dict[str, Any], side: int, solver_atol: float):
    """One end named on a line open at both: it is energized from that end only (its charging)."""
    grid = _open(case14(), "line", LINE, (1, 2))
    buses = {side: _subs(grid, "line", LINE)[side]}
    ca, V = _run(grid, settings, [[]], [_action("line", LINE, buses)], [(0, [0])])
    assert not ca.get_batch_unsupported_reasons()[1]
    V_ref, ref = oracle(grid, apply=_closed("line", LINE, buses))
    assert_row_matches(V[1], V_ref, solver_atol)
    assert np.abs(V[1] - V[0])[: grid.get_n_sub()].max() > solver_atol  # the charging is there
    ca.compute_flows()
    amps = ca.or_amps if side == 1 else ca.ex_amps
    res = ref.get_line_res1() if side == 1 else ref.get_line_res2()
    np.testing.assert_allclose(
        amps.to_numpy().reshape(2, -1)[1, LINE] * 1e-3, res[3][LINE], atol=10 * solver_atol, rtol=0)


@pytest.mark.parametrize("settings", ca_settings())
@pytest.mark.parametrize("ends", OPEN_ENDS)
def test_closing_onto_a_new_bus(settings: dict[str, Any], ends: tuple[int, ...], solver_atol: float):
    """The line's end 1 put on busbar 2 of its substation with an end of line 3, its end 2 on its
    own bus: a reconnection and a split in one row. With end 2 the open one, the closed end moves
    while the open one closes."""
    grid = _open(case14(), "line", LINE, ends)
    subs = _subs(grid, "line", LINE)
    buses = {1: bus2(grid, subs[1]), 2: subs[2]}
    assert grid.get_lines()[3].sub1_id == subs[1]
    action = Action.combine([_action("line", LINE, buses), Action(line_bus1={3: buses[1]})])

    def ref_calls(g: LSGrid) -> None:
        _set_ends(g, "line", LINE, dict(buses))
        g.change_bus1_powerline(3, buses[1])

    ca, V = _run(grid, settings, [[]], [action], [(0, [0])])
    assert not ca.get_batch_unsupported_reasons()[1]
    assert ca.n_spare_buses == 1
    V_ref, _ = oracle(grid, apply=ref_calls)
    assert_row_matches(V[1], V_ref, solver_atol)


@pytest.mark.parametrize("settings", ca_settings())
def test_two_actions_close_one_end_each(settings: dict[str, Any], solver_atol: float):
    grid = _open(case14(), "line", LINE, (1, 2))
    subs = _subs(grid, "line", LINE)
    actions = [_action("line", LINE, {e: subs[e]}) for e in (1, 2)]
    ca, V = _run(grid, settings, [[]], actions, [(0, [0]), (0, [0, 1])])
    assert not any(ca.get_batch_unsupported_reasons())
    for r, buses in ((1, {1: subs[1]}), (2, subs)):
        V_ref, _ = oracle(grid, apply=_closed("line", LINE, buses))
        assert_row_matches(V[r], V_ref, solver_atol)


@pytest.mark.parametrize("settings", ca_settings())
@pytest.mark.parametrize("masks", [False, True])
def test_closing_a_line_brings_an_island_back(settings: dict[str, Any], masks: bool, solver_atol: float):
    """Bus 11 (0-based) holds lines 5-11 and 11-12. With 5-11 open, tripping 11-12 islands it;
    closing 5-11 feeds it again: nothing is masked nor skipped on the strategy's row."""
    grid = case14()
    at_11 = {ln.id: {1: int(ln.sub1_id), 2: int(ln.sub2_id)} for ln in grid.get_lines()
             if 11 in (ln.sub1_id, ln.sub2_id)}
    closed_line, tripped = sorted(at_11)
    _open(grid, "line", closed_line, (1, 2))
    buses = at_11[closed_line]
    ca, V = _run(grid, settings, [[tripped]], [_action("line", closed_line, buses)], [(0, [0])],
                 handle_disconnected_grid=masks, strategy_warm_start=masks)
    assert np.isnan(V[0, 11])
    V_ref, _ = oracle(grid, branches=[tripped], apply=_closed("line", closed_line, buses))
    assert_row_matches(V[1], V_ref, solver_atol)


@pytest.mark.parametrize("settings", ca_settings())
@pytest.mark.parametrize("ends", OPEN_ENDS)
def test_a_faulted_line_stays_out(settings: dict[str, Any], ends: tuple[int, ...], solver_atol: float):
    """The contingency takes out the very line the action closes: it stays out."""
    grid = _open(case14(), "line", LINE, ends)
    subs = _subs(grid, "line", LINE)
    ca, V = _run(grid, settings, [[LINE]], [_action("line", LINE, {e: subs[e] for e in ends})], [(0, [0])])
    assert not ca.get_batch_unsupported_reasons()[1]
    V_ref, _ = oracle(grid, branches=[LINE])
    assert_row_matches(V[1], V_ref, solver_atol)


@pytest.mark.parametrize("settings", ca_settings())
def test_the_open_end_closed_the_other_one_faulted(settings: dict[str, Any], solver_atol: float):
    """A line open at end 2; the contingency opens end 1, the action closes end 2: it ends up
    energized from end 2 only."""
    grid = _open(case14(), "line", LINE, (2,))
    b2 = _subs(grid, "line", LINE)[2]
    ca = make_ca(grid, settings, batch_size=BATCH)
    ca.add_contingencies([([], [], [], [], [LINE], [])])
    ca.set_actions([_action("line", LINE, {2: b2})])
    ca.add_strategies([(0, [0])])
    ca.compute()
    assert not ca.get_batch_unsupported_reasons()[1]
    V = batch_V_global(ca, 2, grid.total_bus())
    V_ref, ref = oracle(grid, apply=lambda g: _set_ends(g, "line", LINE, {1: None, 2: b2}))
    assert_row_matches(V[1], V_ref, solver_atol)
    ca.compute_flows()
    assert ca.or_amps.to_numpy().reshape(2, -1)[1, LINE] == 0.0
    np.testing.assert_allclose(ca.ex_amps.to_numpy().reshape(2, -1)[1, LINE] * 1e-3,
                               ref.get_line_res2()[3][LINE], atol=10 * solver_atol, rtol=0)


@pytest.mark.parametrize("settings", ca_settings())
@pytest.mark.parametrize("ends", OPEN_ENDS)
def test_loading_and_violations_of_a_closed_line(settings: dict[str, Any], ends: tuple[int, ...]):
    """The closed line is checked against its own current limit, tight enough here to make it
    the row's worst branch; the contingency's row, where it is open, reports nothing on it."""
    grid = with_current_limits(case14(), 10.0)
    _open(grid, "line", LINE, ends)
    subs = _subs(grid, "line", LINE)
    buses = {e: subs[e] for e in ends}
    _, ref = oracle(grid, apply=_closed("line", LINE, buses))
    i1, i2 = float(ref.get_line_res1()[3][LINE]), float(ref.get_line_res2()[3][LINE])
    lim1 = np.array([ln.limit_a1_ka for ln in grid.get_lines()], dtype=float)
    lim2 = np.array([ln.limit_a2_ka for ln in grid.get_lines()], dtype=float)
    lim1[LINE] = lim2[LINE] = 0.5 * min(i1, i2)
    grid.set_line_current_limit_side1(lim1)
    grid.set_line_current_limit_side2(lim2)
    ca, _ = _run(grid, settings, [[]], [_action("line", LINE, buses)], [(0, [0])],
                 compute_limit_violations=True)
    rho, branch = ca.get_max_loading()
    assert branch[1] == LINE and branch[0] != LINE
    np.testing.assert_allclose(rho[1], max(i1, i2) / lim1[LINE], rtol=1e-6)
    current = [[v for v in row if v.violation_type.name == "CURRENT"] for row in ca.get_violations()]
    assert not current[0]
    assert {(v.element_type.name, v.element_id) for v in current[1]} == {("LINE", LINE)}


# ---------------------------------------------------------------- what is still refused
def test_what_cannot_be_reconnected_says_why():
    """Reported per row, the other rows run: an injection, and a branch whose substation has no
    energized bus. (A transformer closed and given another tap by one strategy: as a move.)"""
    grid = case14()
    load = grid.get_loads()[2]
    trafo = grid.get_trafos()[TRAFO]
    load_bus, trafo_buses = int(load.bus_id), {1: int(trafo.bus1_id), 2: int(trafo.bus2_id)}
    grid.deactivate_load(load.id)
    _open(grid, "trafo", TRAFO, (1, 2))
    subs = _subs(grid, "line", LINE)
    close = _action("trafo", TRAFO, trafo_buses)
    ca, V = _run(
        grid, {}, [[]],
        [Action(load_bus={load.id: load_bus}),
         Action.combine([close, Action(trafo_ratio={TRAFO: float(trafo.ratio) * 1.05})]),
         _action("line", LINE, subs)],
        [(0, [0]), (0, [1]), (0, [2])],
    )
    reasons = ca.get_batch_unsupported_reasons()
    assert f"load_bus[{load.id}]" in reasons[1] and "reconnecting" in reasons[1]
    assert "value changed" in reasons[2]
    assert np.isnan(V[1:3]).all()
    assert not reasons[3] and np.isfinite(ca.last_residuals()[3])


def test_closing_onto_a_dead_substation_is_refused():
    """Bus 7 hangs by one transformer. Open it and the bus is out of the solved grid: closing the
    transformer would energize a substation the batch holds no bus of."""
    grid = case14()
    trafo = next(t for t in grid.get_trafos() if 7 in (t.sub1_id, t.sub2_id))
    buses = {1: int(trafo.bus1_id), 2: int(trafo.bus2_id)}
    for g in grid.get_generators():
        if g.bus_id == 7:
            grid.deactivate_gen(g.id)
    _set_ends(grid, "trafo", trafo.id, {1: None, 2: None})
    grid.deactivate_bus(7)
    _solve(grid)
    ca, V = _run(grid, {}, [[]], [_action("trafo", trafo.id, buses)], [(0, [0])])
    assert "no bus in the solved grid" in ca.get_batch_unsupported_reasons()[1]
    assert np.isnan(V[1]).all() and np.isfinite(ca.last_residuals()[0])


# ---------------------------------------------------------------- outer loops, several grids
needs_outer_loops = pytest.mark.skipif(not have_ls2g_outer_loops, reason="needs lightsim2grid's outer loops")
#: open line 2 and one of these: 1, 3 and 6 do not converge until the line is closed; 4 and 17 end in
#: a low-voltage state
OUTER_CTGS: list[list[int]] = [[], [1], [3], [4], [6], [9], [12], [17]]


def _outer_reference(grid: LSGrid, ctg: list[int], buses: dict[int, int], warm: bool) -> np.ndarray | None:
    """lightsim2grid's one-off solve of the closed grid with its outer loops: from the grid, or
    (``warm``) from where its solve of the contingency left the loops. None: it does not converge."""
    from tests.python.helpers.topo_outer_warm_start import TOL_MVA

    ref = copy.deepcopy(grid)
    n_lines = len(ref.get_lines())
    for b in ctg:
        if b < n_lines:
            ref.deactivate_powerline(b)
        else:
            ref.deactivate_trafo(b - n_lines)
    V0 = np.full(ref.total_bus(), 1.04 + 0j)
    if warm:
        ref.tell_solver_need_reset()
        V = ref.ac_pf(V0, MAX_IT, TOL_MVA)
        if V.size:  # else the strategy starts from the grid, as without a warm start
            ref.set_outer_resume_point(ref.get_outer_resume_point())
            V0 = V
    _set_ends(ref, "line", LINE, dict(buses))
    V = ref.ac_pf(V0, MAX_IT, TOL_MVA)
    return np.where(np.asarray(ref.get_bus_status(), dtype=bool), V, 0.0) if V.size else None


@needs_outer_loops
@pytest.mark.parametrize("warm", [True, False], ids=["warm", "from_scratch"])
@pytest.mark.parametrize("backend", ["host", "device"])
@pytest.mark.parametrize("ends", OPEN_ENDS)
def test_closing_a_line_under_the_outer_loops(
    backend: str, ends: tuple[int, ...], warm: bool, solver_atol: float
):
    """Each row is lightsim2grid's one-off solve with the loops, resumed from its contingency's or
    not; a row that solve does not converge on does not converge either."""
    from tests.python.helpers.topo_outer_warm_start import TOL_MVA, _case14_gen_moves

    grid = _case14_gen_moves()
    _set_ends(grid, "line", LINE, dict.fromkeys(ends))
    grid.tell_solver_need_reset()
    assert grid.ac_pf(np.full(grid.total_bus(), 1.04 + 0j), MAX_IT, TOL_MVA).size > 0
    subs = _subs(grid, "line", LINE)
    buses = {e: subs[e] for e in ends}
    n_ctg = len(OUTER_CTGS)
    ca = make_ca(grid, {"scheduling": "continuous"}, batch_size=4, outer_loops=True,
                 outer_loops_backend=backend, init_from_n_powerflow=False, ir_n_steps=1,
                 tol=TOL_MVA / grid.get_sn_mva(), strategy_warm_start=warm)
    ca.add_contingencies_by_branch_id(OUTER_CTGS)
    ca.set_actions([_action("line", LINE, buses)])
    ca.add_strategies([(c, [0]) for c in range(n_ctg)])
    ca.compute()
    assert not any(ca.get_batch_unsupported_reasons())
    V = batch_V_global(ca, 2 * n_ctg, grid.total_bus())
    status = ca.get_row_status()[n_ctg:]
    n_compared = 0
    for c, ctg in enumerate(OUTER_CTGS):
        V_ref = _outer_reference(grid, ctg, buses, warm)
        assert (status[c] == RowStatus.CONVERGED) == (V_ref is not None), f"contingency {ctg}"
        if V_ref is not None:
            assert_row_matches(V[n_ctg + c], V_ref, solver_atol)
            n_compared += 1
    assert n_compared >= 6


@needs_outer_loops
def test_closing_a_regulated_transformer_under_the_outer_loops_is_refused():
    """The loops' plan of the regulated transformers is the grid's: one it holds open is not in it.
    Without the loops its taps are fixed values, and it closes as any branch."""
    from gpusim2grid.contingency_analysis._strategies import compile_action
    from tests.python.helpers.outer_loops_batch import _tvc

    grid, trafo = _tvc()
    t = grid.get_trafos()[trafo]
    assert t.ratio_regulating or t.phase_regulating
    close = _action("trafo", trafo, {1: int(t.bus1_id), 2: int(t.bus2_id)})
    _set_ends(grid, "trafo", trafo, {2: None})
    n_lines = len(grid.get_lines())
    assert "tap changer regulates" in compile_action(grid, close, n_lines, outer_loops=True).unsupported
    assert not compile_action(grid, close, n_lines).unsupported


def test_closing_a_line_on_one_grid_of_several(solver_atol: float):
    """MultiGridContingencyAnalysisGPU: one snapshot holds the line open and closes it (on its own
    buses), the others are left alone; each row is lightsim2grid's on its own grid."""
    from gpusim2grid import MultiGridContingencyAnalysisGPU
    from tests.python.helpers.multi_grid import ieee14_series

    grids = [s.grid for s in ieee14_series(["base", "loads_up", "line_out"], n_busbar_per_sub=2)]
    out = [ln.id for ln in grids[2].get_lines() if not (ln.connected1 and ln.connected2)]
    assert len(out) == 1
    subs = _subs(grids[2], "line", out[0])
    mg = MultiGridContingencyAnalysisGPU(grids, nb_iter=MAX_IT, batch_size=BATCH)
    mg.add_contingencies_by_branch_id([[[], [0]] for _ in grids])
    mg.set_actions([[], [], [_action("line", out[0], subs)]])
    mg.add_strategies([[], [], [(0, [0]), (1, [0])]])
    mg.compute()
    assert not any(mg.get_batch_unsupported_reasons()[2])
    V = np.full((4, grids[2].total_bus()), np.nan + 0j)
    V[:, mg.batch_bus_ids(2)] = np.asarray(mg.get_V(2)).reshape(4, -1)
    for r, ctg in enumerate(([], [0])):
        V_ref, _ = oracle(grids[2], branches=ctg, apply=_closed("line", out[0], subs))
        assert_row_matches(V[2 + r], V_ref, solver_atol)
