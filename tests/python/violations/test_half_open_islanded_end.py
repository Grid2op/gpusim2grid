# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""A branch the grid holds open at one end only, whose open end's bus a contingency islands: its live
end still carries its charging current, checked against its limit. lightsim2grid keeps the bus an open
end was on, and that bus has no voltage any more."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pytest

from tests.python.helpers.common import requires_gpu
from tests.python.helpers.topo import MAX_IT, TOL, ca_settings, case14, make_ca, with_current_limits
from tests.python.helpers.topo_branch_ends import _set_ends, _solve

if TYPE_CHECKING:
    from lightsim2grid.lightsim2grid_cpp import LSGrid

    from gpusim2grid._typing import FloatArray

pytestmark = requires_gpu

BUS: int = 2  # (0-based) held by lines 2 (1-2) and 5 (2-3) alone, with a load and a generator


class Case(NamedTuple):
    half_open: int  # the line open at BUS
    open_side: int
    trip: int  # the other one: BUS is islanded


CASES = [pytest.param(Case(5, 1, 2), id="open_at_side_1"), pytest.param(Case(2, 2, 5), id="open_at_side_2")]


def _grid(case: Case) -> tuple[LSGrid, float]:
    """The grid, the half-open line's limits at half the current its live end has once BUS is islanded,
    and that current (A): lightsim2grid's, what stands on BUS taken out by hand
    (``consider_only_main_component`` takes the half-open line out too)."""
    grid = with_current_limits(case14(), 10.0)
    _set_ends(grid, "line", case.half_open, {case.open_side: None})
    _solve(grid)
    ref = copy.deepcopy(grid)
    ref.deactivate_powerline(case.trip)
    for load in ref.get_loads():
        if load.bus_id == BUS:
            ref.deactivate_load(load.id)
    for gen in ref.get_generators():
        if gen.bus_id == BUS:
            ref.deactivate_gen(gen.id)
    ref.tell_solver_need_reset()
    assert ref.ac_pf(np.ones(ref.total_bus(), dtype=complex), MAX_IT, TOL).size > 0
    res = ref.get_line_res2() if case.open_side == 1 else ref.get_line_res1()
    amps_ka = float(res[3][case.half_open])
    assert amps_ka > 1e-3
    for side, setter in ((1, grid.set_line_current_limit_side1), (2, grid.set_line_current_limit_side2)):
        limits = np.array([getattr(ln, f"limit_a{side}_ka") for ln in grid.get_lines()], dtype=float)
        limits[case.half_open] = 0.5 * amps_ka
        setter(limits)
    return grid, 1e3 * amps_ka


def _check(case: Case, amps: float, or_a: FloatArray, ex_a: FloatArray, violations: Any) -> None:
    live, dead = (ex_a, or_a) if case.open_side == 1 else (or_a, ex_a)
    np.testing.assert_allclose(live[case.half_open], amps, rtol=1e-5)
    assert dead[case.half_open] == 0.0
    mine = [(v.side, v.value) for v in violations
            if v.violation_type.name == "CURRENT" and v.element_type.name == "LINE"
            and v.element_id == case.half_open]
    assert [side for side, _ in mine] == [3 - case.open_side]
    np.testing.assert_allclose(1e3 * mine[0][1], amps, rtol=1e-5)


@pytest.mark.parametrize("settings", ca_settings())
@pytest.mark.parametrize("case", CASES)
def test_contingency_analysis(settings: dict[str, Any], case: Case):
    """Also the worst loading, on the device."""
    grid, amps = _grid(case)
    ca = make_ca(grid, settings, batch_size=4, handle_disconnected_grid=True, compute_limit_violations=True)
    ca.add_contingencies_by_branch_id([[], [case.trip]])
    ca.compute()
    rho, branch = ca.get_max_loading()
    ca.compute_flows()
    or_a, ex_a = ca.or_amps.to_numpy().reshape(2, -1), ca.ex_amps.to_numpy().reshape(2, -1)
    _check(case, amps, or_a[1], ex_a[1], ca.get_violations()[1])
    assert branch[1] == case.half_open
    np.testing.assert_allclose(rho[1], 2.0, rtol=1e-5)


@pytest.mark.parametrize("case", CASES)
def test_scenario_sweep(case: Case):
    from gpusim2grid import ScenarioSweepGPU

    grid, amps = _grid(case)
    sn_mva = float(grid.get_sn_mva())
    s_mva = sn_mva * np.asarray(grid.get_Sbus_solver())
    p_mw, q_mvar = np.tile(s_mva.real, (2, 1)), np.tile(s_mva.imag, (2, 1))
    ss = ScenarioSweepGPU(grid, nb_iter=MAX_IT, batch_size=4, handle_disconnected_grid=True,
                          compute_limit_violations=True)
    ss.set_injections(p_mw, q_mvar, sn_mva)
    ss.set_topology([[], [case.trip]])
    ss.compute()
    ss.compute_flows()
    or_a, ex_a = ss.or_amps.to_numpy().reshape(2, -1), ss.ex_amps.to_numpy().reshape(2, -1)
    _check(case, amps, or_a[1], ex_a[1], ss.get_violations()[1])


@pytest.mark.parametrize("case", CASES)
def test_several_grids(case: Case):
    from gpusim2grid import MultiGridContingencyAnalysisGPU

    grid, amps = _grid(case)
    grids = [with_current_limits(case14(), 10.0), grid]
    mg = MultiGridContingencyAnalysisGPU(grids, nb_iter=MAX_IT, batch_size=4, compute_limit_violations=True)
    mg.add_contingencies_by_branch_id([[[], [case.trip]]] * 2)
    mg.compute()
    or_a, ex_a = mg.get_flows(1)
    _check(case, amps, or_a[1], ex_a[1], mg.get_violations(1)[1])


@pytest.mark.parametrize("case", CASES)
def test_the_open_end_has_no_bus(case: Case):
    """The branch data read in Python, for the facades that do not go through the C++ bridge."""
    from gpusim2grid._ls2g_utils import extract_branch_data

    grid, _ = _grid(case)
    (branch_from, branch_to, *_rest), _, _ = extract_branch_data(grid)
    dead, live = (branch_from, branch_to) if case.open_side == 1 else (branch_to, branch_from)
    assert dead[case.half_open] == -1
    assert live[case.half_open] >= 0
    assert np.count_nonzero(np.concatenate([branch_from, branch_to]) == -1) == 1
