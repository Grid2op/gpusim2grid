# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/outer_loops/test_outer_loops_batch.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, TypedDict, cast

import numpy as np

from tests.python.helpers.slack import set_gens_can_join_slack

if TYPE_CHECKING:
    from lightsim2grid.lightsim2grid_cpp import ContingencyAnalysisCPP, InjectionSweepCPP, ScenarioSweepCPP
    from pandapower.auxiliary import pandapowerNet

    from gpusim2grid import ContingencyAnalysisGPU, InjectionSweepGPU, ScenarioSweepGPU
    from gpusim2grid._gpusim2grid import OuterRowResult
    from gpusim2grid._typing import ComplexArray, LSGrid, NDArray
    from gpusim2grid.contingency_analysis import LimitViolation

    OuterFacade = ContingencyAnalysisGPU | ScenarioSweepGPU | InjectionSweepGPU
    LsBatch = ScenarioSweepCPP | ContingencyAnalysisCPP | InjectionSweepCPP


OUTER: str = "NROuter_KLU"


MAX_IT: int = 30


TOL_MVA: float = 1e-8   # lightsim2grid's tol is in MVA: ||F||inf < tol / sn_mva


N_ROWS: int = 8


CONVERGED, MAX_ITER, DIVERGED, NOT_SIMULATED = 0, 1, 2, 3


OUTER_FAILED, OUTER_UNSTABLE, UNREALISTIC = 4, 5, 6



class _Ls2gName(Protocol):
    @property
    def name(self) -> str: ...


class _Ls2gViolation(Protocol):
    """What these checks read of lightsim2grid's LimitViolation (untyped binding)."""
    element_id: int
    violation_type: _Ls2gName
    value: float
    limit: float


def _case14(q_limit: float = 15., distributed: bool = True) -> LSGrid:
    """case14, its generators short of reactive power (ReactiveLimits switches
    buses PQ) and sharing the slack in proportion to their maximum output
    (DistributedSlack re-shares whatever a row changes in the balance) --
    lightsim2grid's own test grid (tests/test_outer_batch.py)."""
    import pandapower.networks as pn
    from lightsim2grid.network import init_from_pandapower
    net = cast("pandapowerNet", pn.case14())
    net.gen["min_q_mvar"] = -q_limit
    net.gen["max_q_mvar"] = q_limit
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        grid = init_from_pandapower(net)
    nb_gen = len(grid.get_generators())
    grid.set_gen_p_limits(np.zeros(nb_gen), np.full(nb_gen, 300.))
    if distributed:
        set_gens_can_join_slack(grid, [True] * nb_gen, np.full(nb_gen, 300.))
    grid.change_algorithm(OUTER)
    V = grid.ac_pf(np.full(grid.total_bus(), 1.04 + 0j), MAX_IT, TOL_MVA)
    assert V.size > 0
    return grid


class _Rows(TypedDict):
    """one batch's per-row inputs, (n_rows, n_elements) each, and the lines each row trips"""

    gen_p: NDArray[np.float64]
    load_p: NDArray[np.float64]
    load_q: NDArray[np.float64]
    lines: list[list[int]]


def _outer_results(facade: OuterFacade) -> list[OuterRowResult]:
    """get_outer_results() of a facade whose every row ran (a contingency analysis has None
    for a row it did not run)"""
    res = facade.get_outer_results()
    assert all(r is not None for r in res)
    return cast("list[OuterRowResult]", res)


def _rows(grid: LSGrid, n_rows: int = N_ROWS, trips: bool = True) -> _Rows:
    """load increase per row (+5 % each), line i + 1 tripped on row i"""
    gen_p = np.array([g.target_p_mw for g in grid.get_generators()])
    load_p = np.asarray(grid.get_load_target_p())
    load_q = np.array([ld.target_q_mvar for ld in grid.get_loads()], dtype=float)
    scale = 1. + 0.05 * np.arange(n_rows)
    rows: _Rows = {
        "gen_p": np.outer(np.ones(n_rows), gen_p),
        "load_p": np.outer(scale, load_p),
        "load_q": np.outer(np.ones(n_rows), load_q),
        "lines": [[i + 1] for i in range(n_rows)] if trips else [[] for _ in range(n_rows)],
    }
    return rows


def _V(sw: OuterFacade, grid: LSGrid, n_rows: int) -> ComplexArray:
    n_bus = grid.get_Ybus_solver().shape[0]
    return sw.V_results.to_numpy().reshape(n_rows, n_bus)


# --------------------------------------------------------------------------------------
# The two other facades, and init_from_n_powerflow (the rows resume from the "n" solve)
# --------------------------------------------------------------------------------------
def _v_batch(grid: LSGrid, init_from_n: bool) -> NDArray[np.complex128]:
    """what lightsim2grid's batch is given: rows that do not resume start from it
    (gpusim2grid's start: the grid's V); rows that do resume from the batch's own "n"
    solve, which must land where the grid's did -- so from the same start (flat 1.04)"""
    if init_from_n:
        return np.full(grid.total_bus(), 1.04 + 0j)
    return np.asarray(grid.get_V(), dtype=complex)


# --------------------------------------------------------------------------------------
# TransformerVoltageControl: a ratio tap changer's ratio a Newton unknown (BranchControl's
# ratio column and its group's rows), the low voltage generators frozen meanwhile;
# lightsim2grid's _tap_grid (ReactiveLimits too)
# --------------------------------------------------------------------------------------
def _tvc() -> tuple[LSGrid, int]:
    from tests.python.helpers import outer_model_cpu as cpu
    grid = cpu._tvc_grid("T4-9-1", 12.6, 0.1, reactive_limits=True, use_initial_tap_position=True,
                         max_controlled_nominal_voltage=120.)
    assert grid.ac_pf(np.full(grid.total_bus(), 1. + 0j), MAX_IT, 1e-10).size > 0
    t = next(i for i, tr in enumerate(grid.get_trafos()) if tr.name == "T4-9-1")
    return grid, t


def assert_outer_failure_records(
    grid: LSGrid, ls_row: Sequence[object], gpu_row: Sequence[LimitViolation], vm_atol: float
) -> None:
    """A row the outer loops rejected reports what lightsim2grid's batch reports (1.3.2):
    the same GRID entry (OUTER_LOOP_FAILED, UNREALISTIC_STATE or DIVERGENCE; value = limit =
    NaN), then for an unrealistic state one BUS UNREALISTIC_STATE entry per rejected bus, in
    the same order -- lightsim2grid's element_id the grid bus, ours the solver bus -- its
    voltage and the bound it crossed in kV (compared in pu, to ``vm_atol``)."""
    from gpusim2grid.contingency_analysis import LimitViolationType, ViolationElementType

    assert len(gpu_row) == len(ls_row), (gpu_row, ls_row)
    first = cast("_Ls2gViolation", ls_row[0])
    assert gpu_row[0].element_type == ViolationElementType.GRID
    assert gpu_row[0].violation_type.name == first.violation_type.name, (gpu_row[0], first.violation_type)
    assert np.isnan(gpu_row[0].value) and np.isnan(gpu_row[0].limit)
    to_grid = np.asarray(grid.id_ac_solver_to_me(), dtype=int)
    vn = np.asarray(grid.get_bus_vn_kv(), dtype=float)
    for ours, raw in zip(gpu_row[1:], ls_row[1:], strict=True):
        theirs = cast("_Ls2gViolation", raw)
        assert ours.element_type == ViolationElementType.BUS
        assert ours.violation_type == LimitViolationType.UNREALISTIC_STATE
        assert theirs.violation_type.name == "UNREALISTIC_STATE"
        bus = int(to_grid[ours.element_id])
        assert bus == int(theirs.element_id), (ours, theirs.element_id)
        np.testing.assert_allclose(ours.value / vn[bus], float(theirs.value) / vn[bus], rtol=0, atol=vm_atol)
        np.testing.assert_allclose(ours.limit / vn[bus], float(theirs.limit) / vn[bus], rtol=0, atol=vm_atol)
