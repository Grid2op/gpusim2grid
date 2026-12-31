# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Actions opening a branch at one end, side 1 or side 2: it stays energized from the other end. Every
branch of case14 at either side, against lightsim2grid's one-off solve (its own calls, not
``Action.apply_to``)."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from gpusim2grid import RowStatus
from gpusim2grid._gpusim2grid import have_ls2g_bridge, have_ls2g_outer_loops
from tests.python.helpers.common import requires_gpu
from tests.python.helpers.nonnull import nn
from tests.python.helpers.topo import (
    MAX_IT,
    assert_row_matches,
    batch_V_global,
    branch_id_of_trafo,
    ca_settings,
    case14,
    make_ca,
    oracle,
)
from tests.python.helpers.topo_branch_ends import _action, _set_ends, _solve

if TYPE_CHECKING:
    from lightsim2grid.lightsim2grid_cpp import LSGrid

pytestmark = [requires_gpu, pytest.mark.skipif(not have_ls2g_bridge, reason="needs the lightsim2grid bridge")]

BATCH: int = 16
LINE: int = 2
BRIDGE: tuple[str, int] = ("trafo", 3)  # bus 7 hangs by it: opening it islands the bus

#: (kind, element id, side)
End = tuple[str, int, int]


def _ends(grid: LSGrid) -> list[End]:
    return [(kind, el, side)
            for kind, n in (("line", len(grid.get_lines())), ("trafo", len(grid.get_trafos())))
            for el in range(n) for side in (1, 2)]


@pytest.mark.parametrize("settings", ca_settings())
def test_every_branch_opened_at_either_side(settings: dict[str, Any], solver_atol: float):
    """Its voltages are lightsim2grid's. Its flows read 0 at both ends, the documented convention of a
    branch a row opens (``add_contingency``), the charging current of the closed end included."""
    grid = case14()
    ends = _ends(grid)
    ca = make_ca(grid, settings, batch_size=BATCH, handle_disconnected_grid=True)
    ca.add_contingencies_by_branch_id([[]])
    ca.set_actions([_action(kind, el, {side: -1}) for kind, el, side in ends])
    ca.add_strategies([(0, [a]) for a in range(len(ends))])
    ca.compute()
    assert not any(ca.get_batch_unsupported_reasons())
    V = batch_V_global(ca, 1 + len(ends), grid.total_bus())
    ca.compute_flows()
    nb = nn(ca.n_branches)
    or_a, ex_a = ca.or_amps.to_numpy().reshape(-1, nb), ca.ex_amps.to_numpy().reshape(-1, nb)
    for r, (kind, el, side) in enumerate(ends, start=1):
        if (kind, el) == BRIDGE:  # lightsim2grid's one-off solve has no answer for the island
            assert np.isnan(V[r, 7]) and np.isfinite(V[r, :7]).all()
            continue
        V_ref, _ = oracle(grid, apply=lambda g, k=kind, e=el, s=side: _set_ends(g, k, e, {s: None}))
        assert_row_matches(V[r], V_ref, solver_atol)
        b = el if kind == "line" else branch_id_of_trafo(grid, el)
        assert or_a[r, b] == 0.0 and ex_a[r, b] == 0.0


@pytest.mark.parametrize("settings", ca_settings())
@pytest.mark.parametrize("side", [1, 2])
@pytest.mark.parametrize("other_end_opened_by", ["grid", "contingency", "action"])
def test_opening_the_last_closed_end_takes_the_line_out(
    settings: dict[str, Any], side: int, other_end_opened_by: str, solver_atol: float
):
    """The line's other end already open in the base case, opened by the contingency, or by a second
    action: with this end opened too, it is out, as when tripped."""
    grid = case14()
    closed = copy.deepcopy(grid)
    actions = [_action("line", LINE, {side: -1})]
    ctg: tuple[list[int], ...] = ([], [], [], [], [], [])
    if other_end_opened_by == "grid":
        _set_ends(grid, "line", LINE, {3 - side: None})
        _solve(grid)
    elif other_end_opened_by == "contingency":
        ctg[4 if side == 2 else 5].append(LINE)
    else:
        actions.append(_action("line", LINE, {3 - side: -1}))
    ca = make_ca(grid, settings, batch_size=BATCH)
    if other_end_opened_by == "contingency":
        ca.add_contingencies([ctg])
    else:
        ca.add_contingencies_by_branch_id([[]])
    ca.set_actions(actions)
    ca.add_strategies([(0, list(range(len(actions))))])
    ca.compute()
    assert not any(ca.get_batch_unsupported_reasons())
    V_ref, _ = oracle(closed, branches=[LINE])
    assert_row_matches(batch_V_global(ca, 2, grid.total_bus())[1], V_ref, solver_atol)
    ca.compute_flows()
    assert ca.or_amps.to_numpy().reshape(2, -1)[1, LINE] == 0.0
    assert ca.ex_amps.to_numpy().reshape(2, -1)[1, LINE] == 0.0


@pytest.mark.skipif(not have_ls2g_outer_loops, reason="needs lightsim2grid's outer loops")
@pytest.mark.parametrize("backend", ["host", "device"])
def test_either_side_under_the_outer_loops(backend: str, solver_atol: float):
    """From scratch, every branch at either side: lightsim2grid's one-off solve with its loops; a row
    it does not converge on does not converge either."""
    from tests.python.helpers.topo_outer_warm_start import TOL_MVA, _case14_gen_moves

    grid = _case14_gen_moves()
    ends = [e for e in _ends(grid) if e[:2] != BRIDGE]
    ca = make_ca(grid, {"scheduling": "continuous"}, batch_size=BATCH, outer_loops=True,
                 outer_loops_backend=backend, init_from_n_powerflow=False, ir_n_steps=1,
                 tol=TOL_MVA / grid.get_sn_mva(), strategy_warm_start=False)
    ca.add_contingencies_by_branch_id([[]])
    ca.set_actions([_action(kind, el, {side: -1}) for kind, el, side in ends])
    ca.add_strategies([(0, [a]) for a in range(len(ends))])
    ca.compute()
    V = batch_V_global(ca, 1 + len(ends), grid.total_bus())
    status = ca.get_row_status()
    n_compared = 0
    for r, (kind, el, side) in enumerate(ends, start=1):
        ref = copy.deepcopy(grid)
        _set_ends(ref, kind, el, {side: None})
        ref.tell_solver_need_reset()
        V_ref = ref.ac_pf(np.full(ref.total_bus(), 1.04 + 0j), MAX_IT, TOL_MVA)
        assert (status[r] == RowStatus.CONVERGED) == (V_ref.size > 0), (kind, el, side)
        if V_ref.size:
            on = np.asarray(ref.get_bus_status(), dtype=bool)
            assert_row_matches(V[r], np.where(on, V_ref, 0.0), solver_atol)
            n_compared += 1
    assert n_compared > len(ends) // 2
