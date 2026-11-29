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
