# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The run options report against real runs (docs/dev_notes/run_options.md): what the
driver's solver read back (``LinearSolverApplied``) reaches ``effective_options()`` and the
run's timings, with the origins of the requested values. The host-side logic is in
test_run_options_report.py."""

import warnings

import numpy as np
import pytest

from conftest import requires_gpu
import gpusim2grid._gpusim2grid as _cpp

pytestmark = requires_gpu
PREC = "fp32" if _cpp.is_fp32 else "fp64"

_VARS = ("GPUSIM2GRID_OWN_LU_TOP", "GPUSIM2GRID_OWN_LU_LOWRANK", "GPUSIM2GRID_OWN_LU_LOWRANK_MIN",
         "GPUSIM2GRID_OWN_LU_LOWRANK_MAX_MB", "GPUSIM2GRID_OWN_LU_LOWRANK_K", "GPUSIM2GRID_OWN_LU_EPS")


def _grid(case):
    import pandapower.networks as pn
    from lightsim2grid.network import init_from_pandapower
    from lightsim2grid.lightsim2grid_cpp import AlgorithmType
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = init_from_pandapower(getattr(pn, case)())
    grid.change_algorithm(AlgorithmType.NR_KLU)
    n = grid.get_bus_vn_kv().shape[0]
    assert grid.ac_pf(np.ones(n, dtype=complex), 30, 1e-10).shape[0] > 0
    return grid


@pytest.fixture(scope="module")
def case118():
    return _grid("case118")


@pytest.fixture(scope="module")
def case14():
    return _grid("case14")


@pytest.fixture
def clean_env(monkeypatch):
    for k in _VARS:
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def _n1(grid, linear_solver=None, **kw):
    from gpusim2grid import ContingencyAnalysisGPU
    nbr = len(grid.get_lines()) + len(grid.get_trafos())
    kwargs = dict(precision=PREC, nb_iter=10, handle_disconnected_grid=True, **kw)
    if linear_solver is not None:
        kwargs["linear_solver"] = linear_solver
    ca = ContingencyAnalysisGPU(grid, **kwargs)
    ca.add_contingencies_by_branch_id([[i] for i in range(nbr)])
    return ca


def _top_built(ca):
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
def _rows(ca):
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
    assert (top.origin, top.applied, top.overridden) == ("argument", "False", ["env_var GPUSIM2GRID_OWN_LU_TOP=1"])
    assert (eps.value, eps.applied, eps.overridden) == ("1e-11", "1e-11", ["env_var GPUSIM2GRID_OWN_LU_EPS=1e-10"])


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
    assert rep["own_lu.pdl"].applied == "True" and rep["async_timers"].applied == "False"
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


def test_raw_benchmark_takes_a_config(case118, residual_atol):
    """A solver built without a session reads no variable: the raw benchmark takes the config."""
    from gpusim2grid import AcPfGPU
    pf = AcPfGPU(case118, precision=PREC)
    indptr, indices, data = (np.asarray(a) for a in pf._s.get_J())
    n = len(indptr) - 1
    cfg = _cpp.OwnLuConfig()
    cfg.pivot_eps = 1e-10
    r = _cpp.benchmark_cudss_batch_raw(n, indptr.tolist(), indices.tolist(), data.astype(float).tolist(), 8,
                                       n_refactorize=1, linear_solver=_cpp.LinearSolver.OwnLu, own_lu_config=cfg)
    assert r.n_nonfinite_slots == 0 and r.max_rel_residual < residual_atol


# --------------------------------------------------------------- process defaults (item 3)
@pytest.fixture
def no_defaults():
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
