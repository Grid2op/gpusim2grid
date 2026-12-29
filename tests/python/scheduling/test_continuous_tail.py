# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The tail of a continuous run with cuDSS (``cudss_tail``,
docs/dev_notes/outer_loops_performance.md, step 3; the own LU's, ``own_lu_tail``,
in test_own_lu.py).

Once the queue is empty and the live rows fit in ``nb_groups`` groups of
``group_size`` slots, they are moved into the first slots and the rounds run
on those groups only, the linear solve on a small cuDSS handle cycled over
them. Only where the rows sit and which handle factorizes them change, so every
row ends as without the tail: same status, same iteration count, same V up to
cuDSS's rounding. Small groups (1, 3) make the rows move and the groups cycle
as much as possible, so a per-slot buffer the move misses shows here -- for what these
rows use: Sbus and its slack correction, slack weights, masks, pins, gen_v / v_set, and
with the outer loops the model's slot state. HVDC, voltage-control groups and the
BranchControl / ShuntControl slots are not exercised by these grids.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import gpusim2grid._gpusim2grid as _cpp
from tests.python.helpers.common import requires_gpu
from tests.python.helpers.slack import join_slack

if TYPE_CHECKING:
    from gpusim2grid import ContingencyAnalysisGPU, InjectionSweepGPU, ScenarioSweepGPU
    from gpusim2grid._typing import ComplexArray, LSGrid, NDArray
    from gpusim2grid.enums import PrecisionName
    Outcome = tuple[NDArray[Any], NDArray[Any], ComplexArray]

pytestmark = requires_gpu

PREC: PrecisionName = "fp32" if _cpp.is_fp32 else "fp64"
CONVERGED, NOT_SIMULATED = 0, 3


def _grid(case: str, distributed: bool = False) -> LSGrid:
    import pandapower.networks as pn
    from lightsim2grid.lightsim2grid_cpp import AlgorithmType
    from lightsim2grid.network import init_from_pandapower

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = init_from_pandapower(getattr(pn, case)())
    if distributed:
        for g in grid.get_generators():
            join_slack(grid, g.id, 1.)
    grid.change_algorithm(AlgorithmType.NR_KLU)
    n = grid.get_bus_vn_kv().shape[0]
    V = grid.ac_pf(np.ones(n, dtype=complex), 30, 1e-10)
    assert V.shape[0] > 0
    return grid


@pytest.fixture(scope="module")
def case118() -> LSGrid:
    return _grid("case118")


def _same_rows(runs: dict[Any, Outcome], ref: Outcome, solver_atol: float) -> None:
    """every run: the reference's statuses and iterations; on its converged
    rows its NaN pattern and V (a row that never converges amplifies the other
    handle's rounding over its iterations: its last iterate is not compared)"""
    st0, it0, V0 = ref
    conv = st0 == CONVERGED
    for key, (st, it, V) in runs.items():
        np.testing.assert_array_equal(st, st0, err_msg=str(key))
        np.testing.assert_array_equal(it, it0, err_msg=str(key))
        np.testing.assert_array_equal(np.isnan(V[conv]), np.isnan(V0[conv]), err_msg=str(key))
        m = conv[:, None] & ~np.isnan(V0)
        np.testing.assert_allclose(V[m], V0[m], rtol=0, atol=solver_atol, err_msg=str(key))


def _outcome(obj: ContingencyAnalysisGPU | ScenarioSweepGPU | InjectionSweepGPU, n_rows: int) -> Outcome:
    return (np.asarray(obj.get_row_status()), np.asarray(obj.get_row_iterations()),
            obj.V_results.to_numpy().reshape(n_rows, -1))


# =============================================================================
# The three batch facades: the tail changes nothing but where the rows sit
# =============================================================================
def test_contingency_analysis(case118, solver_atol):
    """N-1 of case118 with handle_disconnected_grid (masked islands, NaN V)."""
    from gpusim2grid import ContingencyAnalysisGPU
    grid = case118
    nbr = len(grid.get_lines()) + len(grid.get_trafos())
    runs, timings = {}, {}
    # (nb_groups, group_size); (None, 15) is the default: floor((64 / 2) / 15) = 2 groups
    for mg, G in ((0, 15), (None, 15), (10 ** 6, 3), (10 ** 6, 1)):
        ca = ContingencyAnalysisGPU(grid, precision=PREC, nb_iter=10, scheduling="continuous",
                                    handle_disconnected_grid=True)
        ca.cudss_tail = {"nb_groups": mg, "group_size": G}
        ca.add_contingencies_by_branch_id([[i] for i in range(nbr)])
        ca.compute(batch_size=64)
        runs[(mg, G)] = _outcome(ca, nbr)
        timings[(mg, G)] = ca.timings
    ref = runs.pop((0, 15))
    # masked islands: rows solved (converged) with NaN at the buses they cut off
    assert np.any((ref[0] == CONVERGED)[:, None] & np.isnan(ref[2]))
    _same_rows(runs, ref, solver_atol)
    t_off = timings[(0, 15)]
    assert t_off.n_tail_rounds == 0 and t_off.n_slot_moves == 0
    assert t_off.t_main_phase_wall_ms > 0. and t_off.t_tail_phase_wall_ms == 0.
    assert t_off.n_main_row_rounds > 0 and t_off.n_tail_row_rounds == 0
    assert t_off.n_base_loads > 0 and t_off.n_base_loads_skipped == 0
    for key in runs:
        t = timings[key]
        assert t.n_rounds == t_off.n_rounds, key
        assert 0 < t.n_tail_rounds <= t.n_rounds and t.n_slot_moves > 0, key
        assert t.t_tail_phase_wall_ms > 0., key
        # the same rows, the same rounds: only where the tail starts differs
        assert t.n_tail_row_rounds > 0, key
        assert t.n_main_row_rounds + t.n_tail_row_rounds == t_off.n_main_row_rounds, key
        # a freed slot the compaction overwrites or drops gets no base-case load
        assert t.n_base_loads_skipped > 0, key
        assert t.n_base_loads + t.n_base_loads_skipped == t_off.n_base_loads, key
        rr = t.round_records
        assert len(rr["n_live"]) == t.n_rounds, key
        assert sum(rr["n_live"]) == t.n_main_row_rounds + t.n_tail_row_rounds, key
        assert sum(rr["n_moves"]) == t.n_slot_moves and sum(rr["n_load_base"]) == t.n_base_loads, key
        assert sum(rr["t_round_ms"]) <= t.t_driver_solve_wall_ms, key
        around = (t.t_sess_ref_ms + t.t_sess_source_ms + t.t_sess_prepass_ms + t.t_sess_driver_ctor_ms
                  + t.t_sess_overrides_ms + t.t_sess_after_ms)
        assert 0. < around <= t.t_session_run_wall_ms - t.t_driver_solve_wall_ms, key
        assert t.t_main_phase_wall_ms + t.t_tail_phase_wall_ms <= t.t_driver_solve_wall_ms, key
        assert t.occupancy > t_off.occupancy, key
        assert "tail_compact" in t.to_dict()["gpu_compute"]


def test_injection_sweep(case118, solver_atol):
    """Random injections on case118: with the tail on (groups of 3 and 1) every row ends with
    the statuses, iteration counts and V of the run without it."""
    from gpusim2grid import InjectionSweepGPU
    grid = case118
    n_rows = 40
    n_bus = grid.get_Ybus_solver().shape[0]
    sn = grid.get_sn_mva()
    Sbus = grid.get_Sbus_solver()
    rng = np.random.default_rng(0)
    scale = rng.uniform(0.6, 1.4, size=(n_rows, 1)) * rng.uniform(0.9, 1.1, size=(n_rows, n_bus))
    p, q = Sbus.real * sn * scale, Sbus.imag * sn * scale
    runs = {}
    for mg, G in ((0, 15), (10 ** 6, 3), (10 ** 6, 1)):
        sw = InjectionSweepGPU(grid, precision=PREC, nb_iter=10, scheduling="continuous")
        sw.cudss_tail = {"nb_groups": mg, "group_size": G}
        sw.set_injections(p, q, sn)
        sw.compute(batch_size=16)
        runs[(mg, G)] = _outcome(sw, n_rows)
        assert (sw.timings.n_tail_rounds > 0) == (mg > 0)
    _same_rows(runs, runs.pop((0, 15)), solver_atol)


def test_scenario_sweep(solver_atol):
    """Rows tripping a branch, cutting off a leaf bus with its generator (an
    island solved on the main component), disconnecting generators (a bus
    released PV -> PQ, the slack re-weighted) and moving set-points, with the
    lost power shared beforehand (redistribute_slack): per-slot Sbus with its
    correction, slack weights, masks, pins and v_set all move with their row."""
    from gpusim2grid import ScenarioSweepGPU
    grid = _grid("case14", distributed=True)
    gens = grid.get_generators()
    n_gen = len(gens)
    n_line = len(grid.get_lines())
    leaf = [ln.id for ln in grid.get_lines() if 7 in (ln.bus1_id, ln.bus2_id)]
    leaf += [n_line + t.id for t in grid.get_trafos() if 7 in (t.bus1_id, t.bus2_id)]
    others = list(range(1, n_gen))   # the generators a row may disconnect: all but the first
    load_p, load_q = (np.asarray(a, dtype=float) for a in grid.get_loads_res_full()[:2])
    gen_p = np.asarray(grid.get_gen_target_p(), dtype=float)

    kinds = ["plain", "trip", "island", "gen_off", "gen_v", "island+gen_v"] * 4
    n = len(kinds)
    topo = [[] for _ in range(n)]
    gen_off = np.zeros((n, n_gen), dtype=bool)
    gen_v = np.full((n, n_gen), np.nan)
    rng = np.random.default_rng(6)
    lp = np.repeat(load_p[None], n, 0) * rng.uniform(0.9, 1.1, (n, 1))
    lq = np.repeat(load_q[None], n, 0) * rng.uniform(0.9, 1.1, (n, 1))
    gp = np.repeat(gen_p[None], n, 0)
    for r, kind in enumerate(kinds):
        if kind == "trip":
            topo[r] = [3]
        if "island" in kind:
            topo[r] = list(leaf)
        if kind == "gen_off":
            gen_off[r, others[r % len(others)]] = True
        if "gen_v" in kind:
            gen_v[r, others[0]] = 1.03 + 0.001 * r

    runs = {}
    for mg, G in ((0, 15), (10 ** 6, 3), (10 ** 6, 1)):
        sw = ScenarioSweepGPU(grid, precision=PREC, nb_iter=10, handle_disconnected_grid=True,
                              redistribute_slack=True, scheduling="continuous")
        sw.cudss_tail = {"nb_groups": mg, "group_size": G}
        sw.set_injections_from_elements(lp, lq, gp)
        sw.set_topology(topo)
        sw.set_contingency_gens(gen_off)
        sw.set_gen_v(gen_v)
        sw.compute(batch_size=8)
        runs[(mg, G)] = _outcome(sw, n)
        assert (sw.timings.n_slot_moves > 0) == (mg > 0)
        if (mg, G) == (0, 15):
            # what the docstring promises happens: the island is masked (NaN), a disconnected
            # generator releases its bus, and the pre-pass shares what the rows lose
            leaf_bus = list(np.asarray(grid.id_ac_solver_to_me(), dtype=int)).index(7)
            V0 = runs[(mg, G)][2]
            for r, kind in enumerate(kinds):
                assert np.isnan(V0[r, leaf_bus]) == ("island" in kind), (r, kind)
            pv_to_pq = sw._inner._s.get_row_pv_to_pq()
            assert any(pv_to_pq[r] for r, kind in enumerate(kinds) if kind == "gen_off")
            mismatch = sw.get_slack_redistribution_report()["mismatch_mw"]
            assert all(abs(mismatch[r]) > 0. for r, kind in enumerate(kinds) if kind in ("island", "gen_off"))
    ref = runs.pop((0, 15))
    assert np.all(ref[0] == CONVERGED)
    _same_rows(runs, ref, solver_atol)


# =============================================================================
# The outer loops: the model's slot state moves with its row
# =============================================================================
@pytest.mark.skipif(not getattr(_cpp, "have_ls2g_outer_loops", False),
                    reason="gpusim2grid built against a lightsim2grid without NROuter_*")
@pytest.mark.skipif(bool(_cpp.is_fp32), reason="the outer loops run in double precision")
def test_outer_loops(solver_atol):
    """case14 short of reactive power, sharing the slack: the loops act on most rows,
    re-solving them in their slot, and with the tail on each row keeps its outer and Newton
    iteration counts and its decisions (the actions and elements; their values agree up
    to the other handle's rounding)."""
    from tests.python.helpers import outer_loops_batch as T
    from tests.python.helpers.outer_loops_batch import N_ROWS, _case14, _rows
    grid = _case14()
    rows = _rows(grid, n_rows=3 * N_ROWS)
    rows["lines"] = [[1 + i % 8] for i in range(3 * N_ROWS)]
    n = 3 * N_ROWS
    runs, res, loads = {}, {}, {}
    for mg, G in ((0, 15), (10 ** 6, 3), (10 ** 6, 1)):
        from gpusim2grid import ScenarioSweepGPU
        sw = ScenarioSweepGPU(grid, outer_loops=True, nb_iter=T.MAX_IT, init_from_n_powerflow=False,
                              tol=T.TOL_MVA / grid.get_sn_mva(), keep_outer_trace=True)
        sw.cudss_tail = {"nb_groups": mg, "group_size": G}
        sw.set_injections_from_elements(rows["load_p"], rows["load_q"], rows["gen_p"])
        sw.set_topology(rows["lines"])
        sw.compute(batch_size=8)
        runs[(mg, G)] = _outcome(sw, n)
        res[(mg, G)] = sw.get_outer_results()
        assert (sw.timings.n_slot_moves > 0) == (mg > 0)
        loads[(mg, G)] = sw.timings.n_base_loads + sw.timings.n_base_loads_skipped
        assert (sw.timings.n_base_loads_skipped > 0) == (mg > 0)
    assert sum(r.nb_outer_iterations > 0 for r in res[(0, 15)]) > n // 2
    assert len(set(loads.values())) == 1
    _same_rows(runs, runs.pop((0, 15)), solver_atol)
    for key in runs:
        for i in range(n):
            a, b = res[key][i], res[(0, 15)][i]
            assert a.nb_outer_iterations == b.nb_outer_iterations, (key, i)
            assert a.nb_nr_iterations == b.nb_nr_iterations, (key, i)
            strip = lambda ds: [d.split(", value=")[0] for d in ds]   # noqa: E731
            assert strip(a.decisions) == strip(b.decisions), (key, i)


# =============================================================================
# Settings
# =============================================================================
def test_settings_and_when_the_tail_stays_off(case118):
    from gpusim2grid import ContingencyAnalysisGPU, CudssTailOptions, OwnLuTailOptions
    grid = case118
    ca = ContingencyAnalysisGPU(grid, precision=PREC, nb_iter=10, scheduling="continuous")
    assert ca.cudss_tail == CudssTailOptions() and ca.own_lu_tail == OwnLuTailOptions()
    cfg = ca.solver._resolved_tail_config()
    assert (cfg.cudss.enabled, cfg.cudss.group_size, cfg.cudss.nb_groups) == (1, 15, -1)
    assert (cfg.own_lu.enabled, cfg.own_lu.decrease_start_free_slots,
            cfg.own_lu.decrease_step_size) == (1, 1, 1)
    for bad in ({"nb_groups": -1}, {"group_size": 0}):
        with pytest.raises(ValueError):
            ca.cudss_tail = bad
    for bad in ({"decrease_start_free_slots": 0}, {"decrease_step_size": 0}):
        with pytest.raises(ValueError):
            ca.own_lu_tail = bad
    with pytest.raises(ValueError, match="unknown cudss_tail options"):
        ca.cudss_tail = {"max_groups": 3}
    ca.add_contingencies_by_branch_id([[i] for i in range(40)])
    ca.cudss_tail.group_size = 2            # the kept object: next run
    # S <= group size: nothing to gain
    ca.compute(batch_size=2)
    assert ca.timings.n_tail_rounds == 0
    assert "group_size >= the batch's 2 slots" in ca.effective_options()["cudss_tail.enabled"].note
    # a policy keeping its factors across iterations: no tail
    ca.strategy = "direct_base_case_factors"
    ca.compute(batch_size=16)
    assert ca.timings.n_tail_rounds == 0
    assert ca.effective_options()["cudss_tail.enabled"].applied == "False"
    # a chunked run: no tail
    ca.strategy = "direct_refactor_every"
    ca.scheduling = "chunked"
    ca.compute(batch_size=16)
    assert ca.timings.n_tail_rounds == 0
    assert ca.effective_options()["cudss_tail.enabled"].note == "scheduling='chunked'"
    # the default nb_groups: floor((16 / 2) / 2) = 4 groups
    ca.scheduling = "continuous"
    ca.compute(batch_size=16)
    assert ca.timings.n_tail_rounds > 0
    rep = ca.effective_options()
    assert (rep["cudss_tail.nb_groups"].value, rep["cudss_tail.nb_groups"].applied) == ("None", "4")
    assert rep["cudss_tail.group_size"].origin == "argument"
    assert all(n % 2 == 0 and n <= 8 for n in ca.timings.round_records["n_cur"] if n < 16)
    # below 2 * group_size slots the default is no tail
    ca.cudss_tail = {"group_size": 9}
    ca.compute(batch_size=16)
    assert ca.timings.n_tail_rounds == 0
    assert "= 0" in ca.effective_options()["cudss_tail.enabled"].note
    ca.cudss_tail = {"group_size": 2, "enabled": False}
    ca.compute(batch_size=16)
    assert ca.timings.n_tail_rounds == 0
    # the own LU's settings have no effect with cuDSS: reported, not raised
    ca.cudss_tail = None
    ca.own_lu_tail = {"decrease_step_size": 3}
    ca.compute(batch_size=16)
    rep = ca.effective_options()
    assert rep["own_lu_tail.decrease_step_size"].applied == "-"
    assert any("own_lu_tail.decrease_step_size is given but has no effect" in w for w in rep.warnings)


def test_calibrate_tail_cudss(case118):
    from gpusim2grid import ContingencyAnalysisGPU
    ca = ContingencyAnalysisGPU(case118, precision=PREC, nb_iter=10, scheduling="continuous")
    ca.cudss_tail.group_size = 4
    c = ca.calibrate_tail_cudss(n_repeat=2, batch_size=32)
    assert (c.batch_size, c.group_size, c.n_repeat) == (32, 4, 2)
    assert c.t_full_ms > 0 and c.t_group_ms > 0
    assert c.nb_groups == int(np.floor(c.t_full_ms / c.t_group_ms))
    assert ca.cudss_tail.nb_groups is None          # measured, not set
    assert ca.calibrate_tail_cudss(n_repeat=1, batch_size=4).nb_groups == 0
    assert ca.calibrate_tail_cudss(n_repeat=1, batch_size=32, group_size=8).group_size == 8
    # cuDSS whatever the linear solver
    ca.linear_solver = "own_lu"
    assert ca.calibrate_tail_cudss(n_repeat=1, batch_size=32).t_group_ms > 0


# =============================================================================
# GPUSIM2GRID_COUNT_PIVOTS: the counters are the run's, every handle included
# =============================================================================
def _pivot_ca(grid: LSGrid, monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> ContingencyAnalysisGPU:
    from gpusim2grid import ContingencyAnalysisGPU
    monkeypatch.setenv("GPUSIM2GRID_COUNT_PIVOTS", "1")   # read when the driver's solvers are built
    nbr = len(grid.get_lines()) + len(grid.get_trafos())
    ca = ContingencyAnalysisGPU(grid, precision=PREC, nb_iter=10, handle_disconnected_grid=True, **kwargs)
    ca.add_contingencies_by_branch_id([[i] for i in range(nbr)])
    return ca


def test_pivot_counters_are_the_runs(case118, monkeypatch):
    """a run that reuses its driver reports its own factorizations, not the driver's whole life"""
    ca = _pivot_ca(case118, monkeypatch)
    ca.compute(batch_size=64)
    t1 = ca.timings
    ca.compute(batch_size=64)
    t2 = ca.timings
    assert ca.solver._s.driver_build_counter == 1   # the same driver
    assert t1.cudss_npivots_reads > 0
    assert t2.cudss_npivots_reads == t1.cudss_npivots_reads
    assert t2.cudss_npivots_total >= 0 and t2.cudss_npivots_max <= t2.cudss_npivots_total


def test_pivot_counters_count_the_tail(case118, monkeypatch):
    """a continuous run's tail factorizes on its own handle: its reads count too (one per round
    and group, so at least one per round)"""
    reads = {}
    for mg in (0, 10 ** 6):
        ca = _pivot_ca(case118, monkeypatch, scheduling="continuous")
        ca.cudss_tail = {"nb_groups": mg, "group_size": 3}
        ca.compute(batch_size=64)
        t = ca.timings
        assert (t.n_tail_rounds > 0) == (mg > 0)
        assert t.cudss_npivots_reads >= t.n_rounds, (mg, t.cudss_npivots_reads, t.n_rounds, t.n_tail_rounds)
        reads[mg] = t.cudss_npivots_reads
    assert reads[10 ** 6] > reads[0]
