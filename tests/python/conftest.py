# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Shared fixtures for gpusim2grid pytest suite (the shared helpers: tests/python/helpers/).

Grid: IEEE 14-bus (pandapower case14 → lightsim2grid).
Scope: session — the grid solve is expensive; all tests share the same objects.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from gpusim2grid._typing import ComplexArray, FloatArray, LSGrid
from tests.python.helpers.common import BaseCase, SolverWithFlows, Triplet, _is_fp32, branch_triplets

# ---------------------------------------------------------------------------
# Voltage / residual tolerances that depend on compiled precision
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def solver_atol() -> float:
    """Absolute tolerance for voltage magnitude / angle comparisons."""
    return 1e-4 if _is_fp32() else 1e-6


@pytest.fixture(scope="session")
def residual_atol() -> float:
    """Absolute tolerance for power-balance residual |F(V)|∞."""
    return 1e-4 if _is_fp32() else 1e-6


# ---------------------------------------------------------------------------
# Core lightsim2grid / pandapower grid
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def ieee14_grid() -> LSGrid:
    """lightsim2grid GridModel for the IEEE 14-bus network.

    Solver is set to KLU (same as the production pipeline) so that the
    reference voltages are as accurate as possible.
    """
    import pandapower.networks as pn

    try:
        from lightsim2grid.lightsim2grid_cpp import AlgorithmType
        from lightsim2grid.network import init_from_pandapower

        grid: LSGrid = init_from_pandapower(pn.case14())
        grid.change_algorithm(AlgorithmType.NR_KLU)
    except ImportError:
        # Older lightsim2grid API.
        from lightsim2grid.gridmodel import init_from_pandapower
        from lightsim2grid.solver import SolverType

        grid = init_from_pandapower(pn.case14())
        grid.change_solver(SolverType.KLU)  # pyright: ignore[reportCallIssue, reportArgumentType]  # older API
    return grid


@pytest.fixture(scope="session")
def ieee14_base_case(ieee14_grid: LSGrid) -> BaseCase:
    """Fully solved base-case for the IEEE 14-bus network.

    Returns a dict with:
      Ybus, dcYbus, Sbus, dcSbus, pv, pq, slack, slack_weights,
      v_init (DC-warm-started), v_ref (AC reference from lightsim2grid),
      v_init_dc (flat-start for DC), n_bus.
    """
    grid = ieee14_grid
    n_bus = grid.get_bus_vn_kv().shape[0]

    # --- DC warm-start ---
    v_init_dc = np.ones(n_bus, dtype=complex)
    v_init = grid.dc_pf(v_init_dc.copy(), 1, 1e-6)
    assert v_init.shape[0] == n_bus, "DC PF returned unexpected size"

    # --- AC reference (tight tolerance, many iterations) ---
    v_ref = grid.ac_pf(v_init.copy(), 20, 1e-8)
    assert v_ref.shape[0] == n_bus, "AC PF returned unexpected size"
    assert np.all(np.abs(v_ref) > 1e-6), "Reference AC solve produced zero voltages"

    # --- Matrices and index arrays ---
    Ybus: csc_matrix = grid.get_Ybus_solver().copy()
    Sbus: ComplexArray = grid.get_Sbus_solver().copy()
    dcYbus: csc_matrix = grid.get_dcYbus_solver().copy()
    dcSbus: FloatArray = grid.get_dcSbus_solver().copy()

    pv = grid.get_pv()
    pq = grid.get_pq()
    slack = grid.get_slack_ids()
    slack_weights = np.zeros(n_bus, dtype=float)
    slack_weights[slack] = 1.0 / slack.shape[0]

    return {
        "grid": grid,
        "n_bus": n_bus,
        "Ybus": Ybus,
        "Sbus": Sbus,
        "dcYbus": dcYbus,
        "dcSbus": dcSbus,
        "pv": pv,
        "pq": pq,
        "slack": slack,
        "slack_weights": slack_weights,
        "v_init_dc": v_init_dc,
        "v_init": v_init,
        "v_ref": v_ref,
    }


# ---------------------------------------------------------------------------
# Contingency helpers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def ieee14_contingencies(ieee14_grid: LSGrid) -> tuple[list[list[Triplet]], int, int]:
    """All N-1 contingencies for IEEE 14: one per line, then one per trafo.

    Returns (contingencies, n_lines, n_trafos).
    """
    grid = ieee14_grid
    lines = grid.get_lines()
    trafos = grid.get_trafos()
    n_lines = len(lines)
    n_trafos = len(trafos)

    contingencies = (
        [branch_triplets(grid, lid, is_powerline=True)  for lid in range(n_lines)] +
        [branch_triplets(grid, lid, is_powerline=False) for lid in range(n_trafos)]
    )
    return contingencies, n_lines, n_trafos


@pytest.fixture(scope="session")
def ieee14_cpu_n1_reference(ieee14_grid: LSGrid, ieee14_base_case: BaseCase) -> tuple[ComplexArray, int, int]:
    """Run ContingencyAnalysisCPP (lightsim2grid CPU reference) on IEEE 14.

    Returns (V_ref_2d, n_lines, n_trafos) where V_ref_2d has shape
    (n_contingencies, 2*n_bus) — lightsim2grid uses double-bus topology.
    """
    from lightsim2grid.contingencyAnalysis import ContingencyAnalysisCPP

    grid = ieee14_grid
    v_init = ieee14_base_case["v_init"]
    v_init_ca = 1. * v_init

    ca = ContingencyAnalysisCPP(grid)
    ca.add_all_n1()
    ca.compute(v_init_ca, 20, 1e-7)
    V_ref: ComplexArray = ca.get_voltages()          # shape: (n_ctg, 2*n_bus)

    lines = grid.get_lines()
    trafos = grid.get_trafos()
    return V_ref, len(lines), len(trafos)


# ---------------------------------------------------------------------------
# _ContingencyAnalysisSolver with branch flows (session-scoped)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def ieee14_solver_with_flows(ieee14_grid: LSGrid, ieee14_base_case: BaseCase) -> SolverWithFlows:
    """Run _ContingencyAnalysisSolver on IEEE 14 and compute branch flows.

    Returns a dict with:
      or_amps       — shape (n_ctg, n_branches), ampere flows at origin side
      residuals     — shape (n_ctg,)
      cont_branch_ids — list of [branch_id] per contingency (branch index = line
                        for lid < n_lines, trafo for lid >= n_lines)
      n_lines, n_trafos, n_branches
    """
    from gpusim2grid.contingency_analysis import _ContingencyAnalysisSolver

    grid = ieee14_grid
    d = ieee14_base_case

    lines  = grid.get_lines()
    trafos = grid.get_trafos()
    n_lines  = len(lines)
    n_trafos = len(trafos)
    n_branches = n_lines + n_trafos

    branch_from = np.concatenate((lines.get_bus_id_side_1(),  trafos.get_bus_id_side_1()))
    branch_to   = np.concatenate((lines.get_bus_id_side_2(),  trafos.get_bus_id_side_2()))
    yff_eff = np.concatenate((lines.get_yac_eff_11().copy(), trafos.get_yac_eff_11()))
    yft_eff = np.concatenate((lines.get_yac_eff_12().copy(), trafos.get_yac_eff_12()))
    ytf_eff = np.concatenate((lines.get_yac_eff_21().copy(), trafos.get_yac_eff_21()))
    ytt_eff = np.concatenate((lines.get_yac_eff_22().copy(), trafos.get_yac_eff_22()))
    vn_kv = grid.get_bus_vn_kv().copy()
    sn_mva = grid.get_sn_mva()

    cont_branch_ids: list[list[int]] = [[br] for br in range(n_lines)] + [[n_lines + t] for t in
    range(n_trafos)]

    solver = _ContingencyAnalysisSolver(
        d["Ybus"], d["v_init"].copy(), d["Sbus"],
        d["slack"], d["slack_weights"], d["pv"], d["pq"],
        batch_size=5, nb_iter=10, max_iter_base=10, tol_base=1e-6,
    )
    solver.set_branch_data(branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff, vn_kv, sn_mva)
    solver.build_contingencies(cont_branch_ids)
    solver.run()
    solver.compute_flows()

    or_amps   = solver.or_amps.to_numpy().reshape(n_branches, n_branches)
    residuals = solver.residuals.to_numpy()

    return {
        "or_amps":          or_amps,
        "residuals":        residuals,
        "cont_branch_ids":  cont_branch_ids,
        "n_lines":          n_lines,
        "n_trafos":         n_trafos,
        "n_branches":       n_branches,
    }
