# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The run options report against real runs (docs/dev_notes/run_options.md): what the
driver's solver read back (``LinearSolverApplied``) reaches ``effective_options()`` and the
run's timings, with the origins of the requested values; and what a run measured about
itself (``diagnostic_data()``, ``timings.diagnostics``). The host-side logic is in
test_run_options_report.py."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import gpusim2grid._gpusim2grid as _cpp
from tests.python.helpers.common import requires_gpu

if TYPE_CHECKING:
    from gpusim2grid import ContingencyAnalysisGPU
    from gpusim2grid._typing import ComplexArray, LSGrid, NDArray
    from gpusim2grid.enums import LinearSolverKindLike, PrecisionName

pytestmark = requires_gpu
PREC: PrecisionName = "fp32" if _cpp.is_fp32 else "fp64"

_VARS: tuple[str, ...] = (
    "GPUSIM2GRID_OWN_LU_TOP", "GPUSIM2GRID_OWN_LU_LOWRANK", "GPUSIM2GRID_OWN_LU_LOWRANK_MIN",
    "GPUSIM2GRID_OWN_LU_LOWRANK_MAX_MB", "GPUSIM2GRID_OWN_LU_LOWRANK_K", "GPUSIM2GRID_OWN_LU_EPS",
    "GPUSIM2GRID_COUNT_PIVOTS", "GPUSIM2GRID_OC_PROFILE", "GPUSIM2GRID_OWN_LU_LOWRANK_CHECK",
    "GPUSIM2GRID_DUMP_J", "GPUSIM2GRID_DUMP_J_MAX")


def _grid(case: str) -> LSGrid:
    import pandapower.networks as pn
    from lightsim2grid.lightsim2grid_cpp import AlgorithmType
    from lightsim2grid.network import init_from_pandapower
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = init_from_pandapower(getattr(pn, case)())
    grid.change_algorithm(AlgorithmType.NR_KLU)
    n = grid.get_bus_vn_kv().shape[0]
    assert grid.ac_pf(np.ones(n, dtype=complex), 30, 1e-10).shape[0] > 0
    return grid


@pytest.fixture(scope="module")
def case118() -> LSGrid:
    return _grid("case118")


@pytest.fixture(scope="module")
def case14() -> LSGrid:
    return _grid("case14")


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for k in _VARS:
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def _n1(grid: LSGrid, linear_solver: LinearSolverKindLike | None = None, **kw: Any) -> ContingencyAnalysisGPU:
    from gpusim2grid import ContingencyAnalysisGPU
    nbr = len(grid.get_lines()) + len(grid.get_trafos())
    kwargs: dict[str, Any] = dict(precision=PREC, nb_iter=10, handle_disconnected_grid=True, **kw)
    if linear_solver is not None:
        kwargs["linear_solver"] = linear_solver
    ca = ContingencyAnalysisGPU(grid, **kwargs)
    ca.add_contingencies_by_branch_id([[i] for i in range(nbr)])
    return ca


def _top_built(ca: ContingencyAnalysisGPU) -> bool:
    """own LU top is compiled in (fused_lu/ present): the solver reports top=True when asked."""
    return ca.effective_options()["own_lu.top"].applied == "True"


def test_cudss_default(case118, clean_env):
    ca = _n1(case118)
    before = ca.effective_options()
    assert before["linear_solver"].origin == "default"
    assert before["linear_solver"].note == "not run yet"
    ca.compute(batch_size=64)
    rep = ca.effective_options()
    ls = rep["linear_solver"]
    assert (ls.value, ls.origin, ls.applied) == ("cudss", "default", "cudss")
    assert rep["own_lu.top"].applied == "-"
    # the same rows travel with the run's timings
    d = ca.timings.to_dict()
    assert [r["name"] for r in d["options"]] == [e.name for e in rep]
    assert d["options"][0]["applied"] == "cudss"
    assert d["options_warnings"] == rep.warnings
    assert [r.name for r in ca.timings.options] == [e.name for e in rep]


def test_own_lu_argument_and_applied_values(case118, clean_env):
    clean_env.setenv("GPUSIM2GRID_OWN_LU_EPS", "1e-10")
    ca = _n1(case118, "own_lu")
    ca.compute(batch_size=64)
    rep = ca.effective_options()
    assert (rep["linear_solver"].origin, rep["linear_solver"].applied) == ("argument", "own_lu")
    eps = rep["own_lu.pivot_eps"]
    assert (eps.value, eps.origin, eps.applied) == ("1e-10", "env_var", "1e-10")
    assert rep["own_lu.top"].applied == "False"
    assert rep["own_lu.refine"].applied == "clamped"


def test_linear_solver_set_to_none_is_the_default(case118, clean_env):
    ca = _n1(case118, "own_lu")
    ca.linear_solver = None
    assert ca.linear_solver == "cudss"
    assert ca.effective_options()["linear_solver"].origin == "default"


@pytest.mark.skipif(bool(_cpp.is_fp32), reason="the low-rank first steps are FP64 only")
def test_low_rank_taken_is_counted(case118, clean_env):
    clean_env.setenv("GPUSIM2GRID_OWN_LU_TOP", "1")
    clean_env.setenv("GPUSIM2GRID_OWN_LU_LOWRANK", "1")
    ca = _n1(case118, "own_lu")
    ca.compute(batch_size=64)
    if not _top_built(ca):
        pytest.skip("own LU top not compiled in")
    rep = ca.effective_options()
    lr = rep["own_lu.low_rank"]
    assert (lr.value, lr.origin, lr.applied) == ("True", "env_var", "True")
    taken = int(lr.note.split(" of ")[0])
    assert taken > 0 and "took the path" in lr.note
    assert rep["own_lu.low_rank_max_rows"].applied == "12"
    assert not rep.warnings


@pytest.mark.skipif(bool(_cpp.is_fp32), reason="the low-rank first steps are FP64 only")
def test_low_rank_off_reports_its_reason(case118, clean_env):
    clean_env.setenv("GPUSIM2GRID_OWN_LU_TOP", "1")
    clean_env.setenv("GPUSIM2GRID_OWN_LU_LOWRANK", "1")
    clean_env.setenv("GPUSIM2GRID_OWN_LU_LOWRANK_MAX_MB", "0.001")
    ca = _n1(case118, "own_lu")
    ca.compute(batch_size=64)
    if not _top_built(ca):
        pytest.skip("own LU top not compiled in")
    lr = ca.effective_options()["own_lu.low_rank"]
    assert (lr.value, lr.applied) == ("True", "False")
    assert "exceeds low_rank_max_mb (0.001)" in lr.note


def test_variable_without_effect_warns(case118, clean_env):
    clean_env.setenv("GPUSIM2GRID_OWN_LU_TOP", "1")
    ca = _n1(case118)
    ca.compute(batch_size=64)
    rep = ca.effective_options()
    assert "GPUSIM2GRID_OWN_LU_TOP is set but has no effect: linear_solver is not 'own_lu'" in rep.warnings
    assert ca.timings.options_warnings == rep.warnings


def test_scenario_and_injection_sweeps_report_too(case14, clean_env):
    from gpusim2grid import InjectionSweepGPU, ScenarioSweepGPU
    Sbus = case14.get_Sbus_solver()
    sn = case14.get_sn_mva()
    scale = np.random.default_rng(0).uniform(0.95, 1.05, size=(8, Sbus.shape[0]))
    for cls in (InjectionSweepGPU, ScenarioSweepGPU):
        sw = cls(case14, precision=PREC, nb_iter=10, linear_solver="own_lu")
        sw.set_injections(Sbus.real * sn * scale, Sbus.imag * sn * scale, sn)
        sw.compute(batch_size=8)
        rep = sw.effective_options()
        assert rep["linear_solver"].applied == "own_lu", cls.__name__
        assert sw.timings.to_dict()["options"][0]["origin"] == "argument"


# ------------------------------------------------------------- OwnLuOptions (arguments)
def _rows(ca: ContingencyAnalysisGPU) -> tuple[NDArray[Any], NDArray[Any], ComplexArray]:
    return (np.asarray(ca.get_row_status()), np.asarray(ca.get_row_iterations()),
            ca.V_results.to_numpy())


@pytest.mark.skipif(bool(_cpp.is_fp32), reason="the low-rank first steps are FP64 only")
def test_low_rank_by_argument_equals_by_variable(case118, clean_env):
    """The same options through linear_solver_options or through the environment: the same
    solver, the same rows (bit for bit: the same arithmetic)."""
    from gpusim2grid import OwnLuOptions
    by_arg = _n1(case118, "own_lu", linear_solver_options=OwnLuOptions(top=True, low_rank=True))
    by_arg.compute(batch_size=64)
    if not _top_built(by_arg):
        pytest.skip("own LU top not compiled in")
    rep = by_arg.effective_options()
    lr = rep["own_lu.low_rank"]
    assert (lr.origin, lr.applied) == ("argument", "True") and "took the path" in lr.note
    assert rep["own_lu.top"].origin == "argument"

    clean_env.setenv("GPUSIM2GRID_OWN_LU_TOP", "1")
    clean_env.setenv("GPUSIM2GRID_OWN_LU_LOWRANK", "1")
    by_env = _n1(case118, "own_lu")
    by_env.compute(batch_size=64)
    assert by_env.effective_options()["own_lu.low_rank"].origin == "env_var"
    assert by_env.effective_options()["own_lu.low_rank"].note == lr.note
    a, b = _rows(by_arg), _rows(by_env)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    np.testing.assert_array_equal(a[2], b[2])


def test_argument_beats_the_variable(case118, clean_env):
    clean_env.setenv("GPUSIM2GRID_OWN_LU_TOP", "1")
    clean_env.setenv("GPUSIM2GRID_OWN_LU_EPS", "1e-10")
    ca = _n1(case118, "own_lu", linear_solver_options={"top": False, "pivot_eps": 1e-11})
    ca.compute(batch_size=64)
    rep = ca.effective_options()
    top, eps = rep["own_lu.top"], rep["own_lu.pivot_eps"]
    assert (top.origin, top.applied, top.overridden) == ("argument", "False",
                                                         ["env_var GPUSIM2GRID_OWN_LU_TOP=1"])
    assert (eps.value, eps.applied, eps.overridden) == ("1e-11", "1e-11",
                                                        ["env_var GPUSIM2GRID_OWN_LU_EPS=1e-10"])


def test_changing_a_field_takes_effect_on_the_next_run(case118, clean_env):
    """The OwnLuOptions object is kept: a field changed after the run reaches the next one,
    through a new driver; an unchanged one reuses the driver."""
    ca = _n1(case118, "own_lu")
    ca.compute(batch_size=64)
    s = ca._inner._s
    builds = s.driver_build_counter
    ca.compute(batch_size=64)
    assert s.driver_build_counter == builds                  # nothing changed: hot
    ca.linear_solver_options.pivot_eps = 1e-9
    ca.compute(batch_size=64)
    assert s.driver_build_counter == builds + 1               # a new driver for the new options
    eps = ca.effective_options()["own_lu.pivot_eps"]
    assert (eps.value, eps.origin, eps.applied) == ("1e-09", "argument", "1e-09")
    ca.linear_solver_options = None
    ca.compute(batch_size=64)
    assert ca.effective_options()["own_lu.pivot_eps"].origin == "default"


def test_own_lu_only_settings_leave_a_cudss_driver_alone(case118, clean_env):
    """What only the own LU reads (its options, the low-rank residual check) must not rebuild
    a cuDSS driver (a new ANALYSIS, the hot path lost); what cuDSS reads still does."""
    ca = _n1(case118, "cudss")
    ca.compute(batch_size=64)
    s = ca._inner._s
    builds = s.driver_build_counter
    ca.diagnostics.low_rank_check = True
    ca.linear_solver_options.pivot_eps = 1e-9
    ca.compute(batch_size=64)
    assert s.driver_build_counter == builds                  # hot
    ca.diagnostics.count_pivots = True                       # read by cuDSS too
    ca.compute(batch_size=64)
    assert s.driver_build_counter == builds + 1


def test_invalid_field_is_refused_at_the_next_run(case118, clean_env):
    ca = _n1(case118, "own_lu")
    ca.linear_solver_options.low_rank_max_rows = 40
    with pytest.raises(ValueError, match=r"low_rank_max_rows must be \[1, 16\]"):
        ca.compute(batch_size=64)


# ------------------------------------------------------------- one resolver (item 2)
def test_variables_changed_between_runs_take_effect(case118, clean_env):
    """The C++ reads none of the solver variables: each run resolves them afresh, the
    formerly read-once ones (PDL, plan cache, async timers) included."""
    clean_env.setenv("GPUSIM2GRID_OWN_LU_TOP", "1")
    clean_env.delenv("GPUSIM2GRID_TOP_LU_PDL", raising=False)
    clean_env.delenv("GPUSIM2GRID_ASYNC_TIMERS", raising=False)
    ca = _n1(case118, "own_lu")
    ca.compute(batch_size=64)
    if not _top_built(ca):
        pytest.skip("own LU top not compiled in")
    rep = ca.effective_options()
    # programmatic dependent launch needs sm_90 kernels (CI's T4 is sm_75): applied where it can be
    pdl_allowed, _ = _cpp._own_lu_top_pdl_probe()
    assert rep["own_lu.pdl"].applied == str(pdl_allowed) and rep["async_timers"].applied == "False"
    clean_env.setenv("GPUSIM2GRID_TOP_LU_PDL", "0")
    clean_env.setenv("GPUSIM2GRID_ASYNC_TIMERS", "1")
    clean_env.setenv("GPUSIM2GRID_OWN_LU_PLAN_CACHE", "0")
    try:
        ca.compute(batch_size=64)
        rep = ca.effective_options()
        assert (rep["own_lu.pdl"].origin, rep["own_lu.pdl"].applied) == ("env_var", "False")
        assert rep["own_lu.plan_cache"].applied == "False"
        assert rep["async_timers"].applied == "True"
        clean_env.setenv("GPUSIM2GRID_OWN_LU_TOP", "0")
        ca.compute(batch_size=64)
        assert ca.effective_options()["own_lu.top"].applied == "False"
    finally:
        clean_env.delenv("GPUSIM2GRID_ASYNC_TIMERS")
        clean_env.delenv("GPUSIM2GRID_OWN_LU_PLAN_CACHE")
        _cpp.set_async_timers(False)


def test_malformed_variable_is_refused_at_run(case118, clean_env):
    clean_env.setenv("GPUSIM2GRID_OWN_LU_LOWRANK_K", "abc")
    ca = _n1(case118, "own_lu")
    with pytest.raises(ValueError, match="GPUSIM2GRID_OWN_LU_LOWRANK_K='abc': expected an integer"):
        ca.compute(batch_size=64)


def test_malformed_own_lu_variable_leaves_a_cudss_run_alone(case118, clean_env):
    """The own LU variables do nothing with cuDSS: a stale malformed one is reported, not refused."""
    clean_env.setenv("GPUSIM2GRID_OWN_LU_LOWRANK_K", "abc")
    ca = _n1(case118, "cudss")
    ca.compute(batch_size=64)
    rep = ca.effective_options()
    assert rep["own_lu.low_rank_max_rows"].value == "invalid"
    assert any("ignored: linear_solver is not 'own_lu'" in w for w in rep.warnings), rep.warnings


def test_raw_benchmark_takes_a_config(case118, residual_atol):
    """A solver built without a session reads no variable: the raw benchmark takes the config."""
    from gpusim2grid import AcPfGPU
    pf = AcPfGPU(case118, precision=PREC)
    indptr, indices, data = (np.asarray(a) for a in pf._s.get_J())
    n = len(indptr) - 1
    cfg = _cpp.OwnLuConfig()
    cfg.pivot_eps = 1e-10
    r = _cpp.benchmark_cudss_batch_raw(n, indptr.tolist(), indices.tolist(), data.astype(float).tolist(), 8,
                                       n_refactorize=1, linear_solver=_cpp.LinearSolver.OwnLu,
                                       own_lu_config=cfg)
    assert r.n_nonfinite_slots == 0 and r.max_rel_residual < residual_atol


# --------------------------------------------------------------- process defaults (item 3)
@pytest.fixture
def no_defaults() -> Iterator[None]:
    import gpusim2grid
    gpusim2grid.reset_default_options()
    yield
    gpusim2grid.reset_default_options()
    _cpp.set_async_timers(False)


def test_process_defaults_reach_a_facade_built_before(case118, clean_env, no_defaults):
    import gpusim2grid
    ca = _n1(case118)                                  # linear_solver not given
    ca.compute(batch_size=64)
    assert ca.effective_options()["linear_solver"].applied == "cudss"
    gpusim2grid.set_default_options(linear_solver="own_lu", linear_solver_options={"pivot_eps": 1e-10})
    assert ca.linear_solver == "own_lu"
    ca.compute(batch_size=64)
    rep = ca.effective_options()
    assert (rep["linear_solver"].origin, rep["linear_solver"].applied) == ("process_default", "own_lu")
    assert (rep["own_lu.pivot_eps"].origin, rep["own_lu.pivot_eps"].applied) == ("process_default", "1e-10")
    # an argument beats the process default, field by field
    explicit = _n1(case118, "cudss", linear_solver_options={"pivot_eps": 1e-11})
    explicit.linear_solver = "own_lu"
    explicit.compute(batch_size=64)
    eps = explicit.effective_options()["own_lu.pivot_eps"]
    assert (eps.origin, eps.applied, eps.overridden) == ("argument", "1e-11", ["process_default 1e-10"])


def test_options_block_for_a_timed_region(case118, clean_env, no_defaults):
    import gpusim2grid
    ca = _n1(case118)
    with gpusim2grid.options(async_timers=True):
        ca.compute(batch_size=64)
        at = ca.effective_options()["async_timers"]
        assert (at.value, at.origin, at.applied) == ("True", "process_default", "True")
    ca.compute(batch_size=64)
    assert ca.effective_options()["async_timers"].applied == "False"


# ------------------------------------------------------------------- diagnostics as data
def test_diagnostics_travel_with_the_timings(case118, clean_env):
    """BatchedLu's launch structure is measured on every run, with nothing asked: it is in
    diagnostic_data(), timings.diagnostics and timings.to_dict()["diagnostics"] alike."""
    from gpusim2grid import DiagnosticsReport
    ca = _n1(case118, "own_lu", linear_solver_options={"top": False})
    assert len(ca.diagnostic_data()) == 0                      # before the first run
    ca.compute(batch_size=64)
    diag = ca.diagnostic_data()
    # the chunk capacity (rebalanced over the active rows)
    assert 0 < diag["forward/own_lu", "matrices"] <= 64
    assert diag["forward/own_lu", "factor launches"] > 0
    assert DiagnosticsReport.from_timings(ca.timings).to_list() == diag.to_list()
    assert ca.timings.to_dict()["diagnostics"] == diag.to_list()
    assert "forward/own_lu" in str(diag)
    # nothing costly by default: no time measured anywhere
    assert not any(e["unit"] == "ms" for e in diag)


def test_low_rank_counts_without_asking_and_profile_on_demand(case118, clean_env):
    """The low-rank path's counts are always there (they cost nothing: the classification
    already downloads them); its phase times only with Diagnostics(profile=True), the
    residual check with low_rank_check=True. The counters are the run's: a hot re-run
    reports its own."""
    opts = {"top": True, "low_rank": True}
    ca = _n1(case118, "own_lu", linear_solver_options=opts)
    ca.compute(batch_size=64)
    if not _top_built(ca):
        pytest.skip("own LU top not compiled in")
    if _cpp.is_fp32:
        pytest.skip("the low-rank path is FP64 only")
    d1 = ca.diagnostic_data()
    lr = d1.to_dict()["forward/low_rank"]
    ap = ca.solver._s.get_linear_solver_applied()
    assert lr["candidates"] == ap.low_rank_matrices_taken > 0
    assert lr["matrices classified"] == ap.low_rank_matrices_seen
    assert not any(k.startswith("phase:") or k.startswith("check:") for k in lr)
    note1 = ca.effective_options()["own_lu.low_rank"].note
    ca.compute(batch_size=64)                                   # hot: same driver, its own counts
    assert ca.solver._s.driver_build_counter == 1
    assert ca.diagnostic_data()["forward/low_rank", "candidates"] == lr["candidates"]
    # the report's too: this run's, not the driver's life
    ap2 = ca.solver._s.get_linear_solver_applied()
    assert (ap2.low_rank_matrices_taken, ap2.low_rank_matrices_seen, ap2.low_rank_factorizations) == \
        (ap.low_rank_matrices_taken, ap.low_rank_matrices_seen, ap.low_rank_factorizations)
    assert ca.effective_options()["own_lu.low_rank"].note == note1   # "N of M matrices took the path ..."
    ca.diagnostics = {"profile": True, "low_rank_check": True}    # a new driver
    ca.compute(batch_size=64)
    d3 = ca.diagnostic_data()
    phases = [e for e in d3.select("forward/low_rank") if e["name"].startswith("phase:")]
    assert phases and all(e["unit"] == "ms" and e["count"] > 0 for e in phases)
    assert d3["forward/low_rank", "check: worst residual, low-rank lanes"] >= 0
    # the check's own count against its threshold (top_lu.cu), not a bound of this test
    assert d3["forward/low_rank", "check: low-rank lanes above 1e-8"] == 0
    rep = ca.effective_options()
    assert (rep["diag.profile"].origin, rep["diag.profile"].value) == ("argument", "True")


def test_low_rank_candidates_are_the_matrices_taken(case118, clean_env):
    """"candidates" counts the matrices that took the path, as the report does; the candidates of
    a factorization with fewer than low_rank_min_matrices of them are factorized, counted apart.
    low_rank_max_rows=2 makes the full check stricter than the samples (most N-1 rows of case118
    change 3 or 4 rows): every factorization then has a few candidates, too few for a minimum of 32."""
    if _cpp.is_fp32:
        pytest.skip("the low-rank path is FP64 only")

    def run(min_matrices: int) -> tuple:
        opts = {"top": True, "low_rank": True, "low_rank_max_rows": 2, "low_rank_min_matrices": min_matrices}
        ca = _n1(case118, "own_lu", linear_solver_options=opts)
        ca.compute(batch_size=64)
        if not _top_built(ca):
            pytest.skip("own LU top not compiled in")
        d = ca.diagnostic_data()
        return (d["forward/low_rank", "kept by the samples"], d["forward/low_rank", "candidates"],
                d["forward/low_rank", "candidates factorized (fewer than low_rank_min_matrices)"],
                ca.solver._s.get_linear_solver_applied().low_rank_matrices_taken)

    kept, cand, short, taken = run(1)                    # every candidate takes the path
    assert 0 < cand == taken < kept and short == 0
    kept32, cand32, short32, taken32 = run(32)           # the same candidates, too few per factorization
    assert kept32 == kept and cand32 == 0 == taken32 and short32 == cand

def test_count_pivots_by_argument_or_variable(case118, clean_env):
    """count_pivots fills timings.cudss_npivots_* whichever way it is asked for, the
    argument winning over the variable."""
    ca = _n1(case118, "own_lu")
    ca.compute(batch_size=64)
    assert ca.timings.cudss_npivots_reads == 0
    ca.diagnostics.count_pivots = True                          # a field of the kept object
    ca.compute(batch_size=64)
    assert ca.timings.cudss_npivots_reads > 0
    clean_env.setenv("GPUSIM2GRID_COUNT_PIVOTS", "1")
    ca.diagnostics.count_pivots = False
    ca.compute(batch_size=64)
    assert ca.timings.cudss_npivots_reads == 0
    e = ca.effective_options()["diag.count_pivots"]
    assert (e.value, e.origin, e.overridden) == ("False", "argument", ["env_var GPUSIM2GRID_COUNT_PIVOTS=1"])
    ca.diagnostics = None
    ca.compute(batch_size=64)
    assert ca.timings.cudss_npivots_reads > 0
    assert ca.effective_options()["diag.count_pivots"].origin == "env_var"


def test_dump_j_by_argument(case118, clean_env, tmp_path):
    ca = _n1(case118, "own_lu", diagnostics={"dump_j": tmp_path, "dump_j_max": 1})
    ca.compute(batch_size=16)
    metas = list(tmp_path.glob("h*_meta.txt"))
    assert len(metas) == 1
    h = metas[0].name.split("_")[0]
    assert len(list(tmp_path.glob(f"{h}_vals_*"))) == 1
    assert ca.diagnostic_data()["forward/dump_j", f"{h}: J values dumped"] == 1


def test_retired_variable_is_reported(case118, clean_env):
    clean_env.setenv("GPUSIM2GRID_OWN_LU_STATS", "1")
    ca = _n1(case118)
    ca.compute(batch_size=64)
    assert any("GPUSIM2GRID_OWN_LU_STATS no longer does anything" in w
               for w in ca.effective_options().warnings)


def test_diagnostics_process_default(case118, clean_env, no_defaults):
    import gpusim2grid
    ca = _n1(case118, "own_lu")
    with gpusim2grid.options(diagnostics={"count_pivots": True}):
        ca.compute(batch_size=64)
        assert ca.timings.cudss_npivots_reads > 0
        assert ca.effective_options()["diag.count_pivots"].origin == "process_default"
    ca.compute(batch_size=64)
    assert ca.timings.cudss_npivots_reads == 0


@pytest.mark.skipif(not getattr(_cpp, "have_ls2g_outer_loops", False),
                    reason="gpusim2grid built against a lightsim2grid without NROuter_*")
@pytest.mark.skipif(bool(_cpp.is_fp32), reason="outer loops are FP64 only")
@pytest.mark.parametrize("backend", ["host", "device"])
def test_outer_profile_as_data(clean_env, backend):
    """Diagnostics(profile=True) times the outer-loop model's parts (what OC_PROFILE printed
    on stderr when the model was destroyed): per run, the counters reset once taken."""
    from gpusim2grid import ContingencyAnalysisGPU
    from tests.python.helpers.own_lu import _ieee118_outer
    grid = _ieee118_outer(False)
    sn = grid.get_sn_mva()
    ca = ContingencyAnalysisGPU(grid, precision=PREC, outer_loops=True, nb_iter=30, tol=1e-6 / sn,
                                outer_loops_backend=backend, diagnostics={"profile": True})
    ca.add_contingencies_by_branch_id([[0], [1], [2]])
    ca.compute(batch_size=3)
    d = ca.diagnostic_data()
    host = d.select("outer/host")
    timed = [e for e in host if e["unit"] == "ms"]
    assert timed and all(e["count"] > 0 for e in timed)
    if backend == "device":
        assert d.get("outer/device", "rows loaded through the host model") is not None
    ca.diagnostics.profile = False
    ca.compute(batch_size=3)
    assert len(ca.diagnostic_data().select("outer/host")) == 0
