# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The run options report, host side (docs/dev_notes/run_options.md): the registry of
``gpusim2grid._options`` against the sources and the doc, its parsers against the C++
rules they mirror, the origins, and the report built from a fake solver read-back. No GPU:
these run on the GPU-less CI legs too (the GPU side is test_run_options_gpu.py)."""

import pathlib
import re
from types import SimpleNamespace

import pytest

from gpusim2grid import _options as opt
from gpusim2grid._options import Resolved, RunContext, build_report

ROOT = pathlib.Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------- registry vs the world
def _quoted_names_in_sources():
    pat = re.compile(r"""["'](GPUSIM2GRID_[A-Z0-9_]+)["']""")
    names = set()
    for d in ("src/_cpp", "src/gpusim2grid", "_build_backend"):
        for p in (ROOT / d).rglob("*"):
            if p.suffix in {".cu", ".cuh", ".cpp", ".hpp", ".h", ".py"} and "eigen" not in p.parts:
                names |= set(pat.findall(p.read_text(errors="replace")))
    return names


def test_registry_knows_every_variable_the_sources_read():
    """A variable the sources read but the registry does not know would be reported as
    "not a gpusim2grid variable" while it is one."""
    assert _quoted_names_in_sources() <= opt.known_env_names()


def test_registry_and_doc_list_the_same_variables():
    doc = set(re.findall(r"`(GPUSIM2GRID_[A-Z0-9_]+)`",
                         (ROOT / "docs" / "environment_variables.md").read_text()))
    assert doc == opt.known_env_names()


def test_registry_names_are_unique_and_grouped():
    names = [s.name for s in opt.REGISTRY]
    assert len(names) == len(set(names))
    assert {s.group for s in opt.REGISTRY} <= set(opt.GROUPS)
    envs = [s.env for s in opt.REGISTRY if s.env]
    assert len(envs) == len(set(envs))


# ------------------------------------------------------------ parsers (the C++ rules)
@pytest.mark.parametrize("s, v", [("12", 12), ("  -3", -3), ("12abc", 12), ("abc", 0), ("", 0), ("+7", 7)])
def test_atoi(s, v):
    assert opt._c_atoi(s) == v


@pytest.mark.parametrize("s, v", [("1e-3", 1e-3), ("1e-3x", 1e-3), (" 4096", 4096.0), ("x", 0.0), (".5", 0.5)])
def test_atof(s, v):
    assert opt._c_atof(s) == v


def test_flags_follow_the_cpp_tests():
    # e && *e && *e != '0'   (note: "false" is on -- the C++ only looks at the first character)
    assert [opt._flag(s) for s in ("", "0", "00", "1", "yes", "false")] == [False, False, False, True, True, True]
    # !(e && e[0] == '0')   (set to "" stays on)
    assert [opt._flag_default_on(s) for s in ("", "0", "1", "no")] == [True, False, True, True]
    # cudss_env_flag
    assert [opt._cudss_flag(s) for s in ("", "0", "false", "False", "FALSE", "1", "no")] == \
        [False, False, False, False, False, True, True]
    assert opt._refine("all") == "all" and opt._refine("ALL") == "clamped" and opt._refine("") == "clamped"


def test_clamped_ints():
    k = opt.spec("own_lu.low_rank_max_rows").parse
    assert (k("0"), k("12"), k("99"), k("abc")) == (1, 12, 16, 1)
    kf = opt.spec("own_lu.low_rank_max_rhs_rows").parse
    assert (kf("-1"), kf("0"), kf("20")) == (0, 0, 16)


# -------------------------------------------------------------------------- origins
def test_origin_default_when_nothing_is_set():
    r = opt.resolve("own_lu.top", {})
    assert (r.value, r.origin, r.overridden) == (False, "default", [])


def test_origin_env_var():
    r = opt.resolve("own_lu.low_rank_max_rows", {"GPUSIM2GRID_OWN_LU_LOWRANK_K": "6"})
    assert (r.value, r.origin) == (6, "env_var")


def test_origin_is_who_set_it_not_whether_it_differs():
    """An explicit value equal to the default is still that origin."""
    r = opt.resolve("own_lu.top", {"GPUSIM2GRID_OWN_LU_TOP": "0"})
    assert (r.value, r.origin) == (False, "env_var")
    r = opt.resolve("own_lu.top", {}, argument=False)
    assert (r.value, r.origin) == (False, "argument")


def test_precedence_and_overridden():
    env = {"GPUSIM2GRID_OWN_LU_TOP": "1"}
    r = opt.resolve("own_lu.top", env, argument=False, process_default=True)
    assert (r.value, r.origin) == (False, "argument")
    assert r.overridden == ["process_default True", "env_var GPUSIM2GRID_OWN_LU_TOP=1"]
    r = opt.resolve("own_lu.top", env, process_default=False)
    assert (r.value, r.origin, r.overridden) == (False, "process_default", ["env_var GPUSIM2GRID_OWN_LU_TOP=1"])


# --------------------------------------------------------------------------- report
def _applied(**kw):
    """A stand-in for _gpusim2grid.LinearSolverApplied."""
    a = dict(valid=True, solver="cudss", top=False, pivot_eps=float("nan"), refine_all=False, fuse=False,
             plan_cache=False, top_block=-1, top_block_large=-1, top_large_until=-1, top_fuse_until=-1,
             pdl=False, low_rank_requested=False, low_rank_armed=False, low_rank_reason="not requested",
             low_rank_max_rows=-1, low_rank_max_rhs_rows=-1, low_rank_min_matrices=-1,
             low_rank_max_mb=float("nan"), low_rank_factorizations=0, low_rank_matrices_seen=0,
             low_rank_matrices_taken=0)
    a.update(kw)
    return SimpleNamespace(**a)


def _own_top(**kw):
    base = dict(solver="own_lu", top=True, pivot_eps=1e-12, plan_cache=True, top_block=0, top_block_large=104,
                top_large_until=768, top_fuse_until=0, pdl=True)
    base.update(kw)
    return _applied(**base)


def test_report_cudss_defaults():
    rep = build_report(RunContext(Resolved("cudss", "default"), _applied()), environ={})
    assert rep["linear_solver"].origin == "default"
    assert rep["linear_solver"].applied == "cudss"
    top = rep["own_lu.top"]
    assert (top.value, top.origin, top.applied) == ("False", "default", "-")
    assert "not 'own_lu'" in top.note
    assert not rep.warnings
    # diagnostics and check modes appear only when set
    assert "diag.dump_j" not in rep and "check.outer_rl_plan" not in rep


def test_report_before_the_first_run():
    rep = build_report(RunContext(Resolved("own_lu", "argument"), _applied(valid=False)), environ={})
    assert rep["own_lu.top"].applied == "-" and rep["own_lu.top"].note == "not run yet"


def test_report_variable_without_effect_is_a_warning():
    env = {"GPUSIM2GRID_OWN_LU_TOP": "1"}
    rep = build_report(RunContext(Resolved("cudss", "argument"), _applied()), environ=env)
    assert rep["own_lu.top"].origin == "env_var"
    assert rep.warnings == ["GPUSIM2GRID_OWN_LU_TOP is set but has no effect: linear_solver is not 'own_lu'"]


def test_report_unknown_variable_suggests_the_close_one():
    env = {"GPUSIM2GRID_OWN_LU_LOWRNAK": "1", "GPUSIM2GRID_SOMETHING_ELSE": "x", "OTHER": "1"}
    rep = build_report(RunContext(Resolved("cudss", "default"), _applied()), environ=env)
    assert rep.warnings == [
        "GPUSIM2GRID_OWN_LU_LOWRNAK is set but is not a gpusim2grid variable (did you mean GPUSIM2GRID_OWN_LU_LOWRANK?)",
        "GPUSIM2GRID_SOMETHING_ELSE is set but is not a gpusim2grid variable",
    ]


def test_report_build_variables_are_known_but_not_reported():
    env = {"GPUSIM2GRID_SKIP_BUILD_CHECKS": "1", "GPUSIM2GRID_CUDA": "13"}
    rep = build_report(RunContext(Resolved("cudss", "default"), _applied()), environ=env)
    assert not rep.warnings
    assert not any(e.name.startswith("build.") for e in rep)


def test_report_low_rank_off_says_why():
    env = {"GPUSIM2GRID_OWN_LU_TOP": "1", "GPUSIM2GRID_OWN_LU_LOWRANK": "1", "GPUSIM2GRID_OWN_LU_LOWRANK_K": "6"}
    ap = _own_top(low_rank_requested=True, low_rank_max_mb=1.0,
                  low_rank_reason="the reference's inverse (2 MB) exceeds low_rank_max_mb (1)")
    rep = build_report(RunContext(Resolved("own_lu", "argument"), ap), environ=env)
    lr = rep["own_lu.low_rank"]
    assert (lr.value, lr.origin, lr.applied) == ("True", "env_var", "False")
    assert "exceeds low_rank_max_mb" in lr.note
    k = rep["own_lu.low_rank_max_rows"]
    assert (k.value, k.origin, k.applied, k.note) == ("6", "env_var", "-", "path off")
    assert not rep.warnings


def test_report_low_rank_taken_counts():
    env = {"GPUSIM2GRID_OWN_LU_TOP": "1", "GPUSIM2GRID_OWN_LU_LOWRANK": "1"}
    ap = _own_top(low_rank_requested=True, low_rank_armed=True, low_rank_reason="", low_rank_max_rows=12,
                  low_rank_max_rhs_rows=8, low_rank_min_matrices=32, low_rank_max_mb=4096.0,
                  low_rank_factorizations=3, low_rank_matrices_seen=500, low_rank_matrices_taken=180)
    rep = build_report(RunContext(Resolved("own_lu", "argument"), ap), environ=env)
    lr = rep["own_lu.low_rank"]
    assert lr.applied == "True"
    assert lr.note == "180 of 500 matrices took the path over 3 factorizations"
    assert rep["own_lu.low_rank_max_rows"].applied == "12"
    assert rep["own_lu.fuse"].applied == "-"      # BatchedLu's switch, not the top's
    assert rep["own_lu.top_block_large"].applied == "104"


def test_report_flags_an_applied_value_that_differs():
    """A read-once variable changed after the first read: the solver applied the first value."""
    env = {"GPUSIM2GRID_OWN_LU_TOP": "1", "GPUSIM2GRID_TOP_LU_PDL": "0"}
    rep = build_report(RunContext(Resolved("own_lu", "argument"), _own_top(pdl=True)), environ=env)
    pdl = rep["own_lu.pdl"]
    assert (pdl.value, pdl.applied, pdl.note) == ("False", "True", "applied differs from the requested value")


def test_report_dependent_diagnostics():
    env = {"GPUSIM2GRID_DUMP_J_MAX": "3", "GPUSIM2GRID_OWN_LU_LOWRANK_CHECK": ""}
    rep = build_report(RunContext(Resolved("own_lu", "argument"), _own_top()), environ=env)
    assert rep["diag.dump_j_max"].note == "no effect: diag.dump_j is not set"
    assert rep["diag.low_rank_check"].origin == "env_var"
    assert len(rep.warnings) == 2


def test_report_text_and_dicts():
    env = {"GPUSIM2GRID_OWN_LU_TOP": "1", "GPUSIM2GRID_OWN_LU_LOWRNAK": "1"}
    rep = build_report(RunContext(Resolved("own_lu", "argument"), _own_top()), environ=env)
    text = str(rep)
    first = text.splitlines()[0].split()
    assert first == ["option", "value", "origin", "applied", "note"]
    assert "GPUSIM2GRID_OWN_LU_TOP" in text and "warnings:" in text
    rows = rep.to_list()
    assert rows[0] == {"name": "linear_solver", "value": "own_lu", "origin": "argument", "env_name": "",
                       "applied": "own_lu", "note": "", "overridden": []}
