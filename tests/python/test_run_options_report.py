# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The run options report, host side (docs/dev_notes/run_options.md): the registry of
``gpusim2grid._options`` against the sources and the doc, its parsers (strict for the
options it resolves, mirroring the C++ rules for the check modes the C++ still reads), the
origins, the resolved configs, the report built from a fake solver read-back, and the
diagnostics report built from fake entries. No GPU:
these run on the GPU-less CI legs too (the GPU side is test_run_options_gpu.py)."""

from __future__ import annotations

import os
import pathlib
import re
from collections.abc import Iterator
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from gpusim2grid import _options as opt
from gpusim2grid._options import Resolved, RunContext, build_report

if TYPE_CHECKING:
    from gpusim2grid._gpusim2grid import DiagnosticEntry, LinearSolverApplied
    from gpusim2grid.contingency_analysis._scheduling import SchedulingEngineMixin

ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
# The GPU CI (Modal) has tests/python alone; the build legs run these on a full checkout.
needs_sources = pytest.mark.skipif(not (ROOT / "src" / "_cpp").is_dir(), reason="needs the source tree")


# ----------------------------------------------------------------- registry vs the world
def _quoted_names_in_sources() -> set[str]:
    pat = re.compile(r"""["'](GPUSIM2GRID_[A-Z0-9_]+)["']""")
    names: set[str] = set()
    for d in ("src/_cpp", "src/gpusim2grid", "_build_backend"):
        for p in (ROOT / d).rglob("*"):
            if p.suffix in {".cu", ".cuh", ".cpp", ".hpp", ".h", ".py"} and "eigen" not in p.parts:
                names |= set(pat.findall(p.read_text(errors="replace")))
    return names


@needs_sources
def test_registry_knows_every_variable_the_sources_read():
    """A variable the sources read but the registry does not know would be reported as
    "not a gpusim2grid variable" while it is one."""
    assert _quoted_names_in_sources() <= opt.known_env_names()


@needs_sources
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
def test_check_mode_flags_follow_the_cpp_tests():
    """The check modes are still read by the C++: their parsers are its rules."""
    # e && *e && *e != '0'   (note: "false" is on -- the C++ only looks at the first character)
    assert [opt._flag(s) for s in ("", "0", "00", "1", "yes", "false")] == [False, False, False,
                                                                            True, True, True]
    # cudss_env_flag
    assert [opt._cudss_flag(s) for s in ("", "0", "false", "False", "FALSE", "1", "no")] == \
        [False, False, False, False, False, True, True]


@pytest.mark.parametrize("env, raw, value", [
    ("GPUSIM2GRID_OWN_LU_TOP", "1", True), ("GPUSIM2GRID_OWN_LU_TOP", "Yes", True),
    ("GPUSIM2GRID_OWN_LU_TOP", " off ", False),
    ("GPUSIM2GRID_OWN_LU_TOP", "false", False),          # the C++'s first-character test made it True
    ("GPUSIM2GRID_OWN_LU_LOWRANK_K", "6", 6), ("GPUSIM2GRID_OWN_LU_LOWRANK_MAX_MB", "0.5", 0.5),
    ("GPUSIM2GRID_OWN_LU_IR", "ALL", "all"), ("GPUSIM2GRID_OWN_LU_EPS", "1e-9", 1e-9),
    ("GPUSIM2GRID_ASYNC_TIMERS", "on", True),
    ("GPUSIM2GRID_COUNT_PIVOTS", "true", True), ("GPUSIM2GRID_OC_PROFILE", "0", False),
    ("GPUSIM2GRID_DUMP_J", "/some/dir", "/some/dir"), ("GPUSIM2GRID_DUMP_J_MAX", "0", 0),
])
def test_strict_parsing(env, raw, value):
    name = next(s.name for s in opt.REGISTRY if s.env == env)
    r = opt.resolve(name, {env: raw})
    assert (r.value, r.origin) == (value, "env_var")


@pytest.mark.parametrize("env, raw, match", [
    ("GPUSIM2GRID_OWN_LU_LOWRANK_K", "abc", "expected an integer"),
    ("GPUSIM2GRID_OWN_LU_LOWRANK_K", "12abc", "expected an integer"),   # atoi read 12
    ("GPUSIM2GRID_OWN_LU_LOWRANK_K", "0", r"must be \[1, 16\]"),     # atoi then clamp made it 1
    ("GPUSIM2GRID_OWN_LU_LOWRANK_K", "99", r"must be \[1, 16\]"),
    ("GPUSIM2GRID_OWN_LU_TOP", "maybe", "expected 1/0"),
    ("GPUSIM2GRID_OWN_LU_IR", "some", "'clamped' or 'all'"),
    ("GPUSIM2GRID_OWN_LU_EPS", "-1", ">= 0.0"),
    ("GPUSIM2GRID_ASYNC_TIMERS", "2", "expected 1/0"),
    ("GPUSIM2GRID_OC_PROFILE", "2", "expected 1/0"),           # the C++'s first-character test: on
    ("GPUSIM2GRID_DUMP_J_MAX", "3x", "expected an integer"),   # atoi read 3
    ("GPUSIM2GRID_DUMP_J_MAX", "-1", ">= 0"),
])
def test_malformed_value_names_the_variable(env, raw, match):
    name = next(s.name for s in opt.REGISTRY if s.env == env)
    with pytest.raises(ValueError, match=f"{env}={raw!r}: .*{match}"):
        opt.resolve(name, {env: raw})


def test_empty_value_counts_as_not_set():
    r = opt.resolve("own_lu.pdl", {"GPUSIM2GRID_TOP_LU_PDL": ""})
    assert (r.value, r.origin) == (True, "default")
    # the C++ took any value
    r = opt.resolve("diag.low_rank_check", {"GPUSIM2GRID_OWN_LU_LOWRANK_CHECK": ""})
    assert (r.value, r.origin) == (False, "default")


def test_registry_defaults_are_the_cpp_ones():
    """What a solver built without a session (raw benchmark, C++ test) uses is what the
    report calls the default."""
    import math

    from gpusim2grid import _gpusim2grid as cpp
    cfg = cpp.OwnLuConfig()
    for name, _check in opt._OWN_LU_CHECKS.items():
        d = opt.spec(f"own_lu.{name}").default_value()
        if name == "refine":
            assert cfg.refine_all == (1 if d == "all" else 0)
        elif name == "pivot_eps":
            assert math.isnan(cfg.pivot_eps)        # NaN = the build's default
            assert d == (1e-5 if cpp.is_fp32 else 1e-12)
        else:
            assert getattr(cfg, name) == d, name
    diag = cpp.DiagnosticsConfig()
    for name, check in opt._DIAG_CHECKS.items():
        d = opt.spec(f"diag.{name}").default_value()
        assert getattr(diag, name) == (int(d) if check[0] == "bool" else d), name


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
    assert (r.value, r.origin, r.overridden) == (False, "process_default",
                                                 ["env_var GPUSIM2GRID_OWN_LU_TOP=1"])


def test_an_overridden_malformed_variable_is_not_parsed():
    """The argument (or the process default) wins: a variable it overrides is never used, so
    a malformed one must not refuse the run -- it is listed as overridden and ignored."""
    env = {"GPUSIM2GRID_OWN_LU_LOWRANK_K": "0"}
    r = opt.resolve("own_lu.low_rank_max_rows", env, argument=8)
    assert (r.value, r.origin) == (8, "argument")
    assert len(r.overridden) == 1 and r.overridden[0].startswith(
        "env_var GPUSIM2GRID_OWN_LU_LOWRANK_K=0 (malformed")
    r = opt.resolve("own_lu.low_rank_max_rows", env, process_default=6)
    assert (r.value, r.origin) == (6, "process_default")
    cfg = opt.resolve_own_lu_config(opt.OwnLuOptions(low_rank_max_rows=8), env)
    assert cfg.low_rank_max_rows == 8
    rep = build_report(RunContext(Resolved("own_lu", "argument"), _applied(valid=False),
                                  arguments=opt.own_lu_arguments(opt.OwnLuOptions(low_rank_max_rows=8))),
                       environ=env)
    k = rep["own_lu.low_rank_max_rows"]
    assert (k.value, k.origin) == ("8", "argument")
    assert any("GPUSIM2GRID_OWN_LU_LOWRANK_K" in w and "ignored" in w for w in rep.warnings), rep.warnings
    assert not any("a run refuses it" in w for w in rep.warnings)


# --------------------------------------------------------------------------- report
def _applied(**kw: Any) -> LinearSolverApplied:
    """A stand-in for _gpusim2grid.LinearSolverApplied."""
    a = dict(valid=True, solver="cudss", top=False, pivot_eps=float("nan"), refine_all=False, fuse=False,
             plan_cache=False, top_block=-1, top_block_large=-1, top_large_until=-1, top_fuse_until=-1,
             pdl=False, low_rank_requested=False, low_rank_armed=False, low_rank_reason="not requested",
             low_rank_max_rows=-1, low_rank_max_rhs_rows=-1, low_rank_min_matrices=-1,
             low_rank_max_mb=float("nan"), low_rank_factorizations=0, low_rank_matrices_seen=0,
             low_rank_matrices_taken=0)
    a.update(kw)
    return cast("LinearSolverApplied", SimpleNamespace(**a))   # duck-typed stand-in


def _own_top(**kw: Any) -> LinearSolverApplied:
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
        "GPUSIM2GRID_OWN_LU_LOWRNAK is set but is not a gpusim2grid variable "
        "(did you mean GPUSIM2GRID_OWN_LU_LOWRANK?)",
        "GPUSIM2GRID_SOMETHING_ELSE is set but is not a gpusim2grid variable",
    ]


def test_report_build_variables_are_known_but_not_reported():
    env = {"GPUSIM2GRID_SKIP_BUILD_CHECKS": "1", "GPUSIM2GRID_CUDA": "13"}
    rep = build_report(RunContext(Resolved("cudss", "default"), _applied()), environ=env)
    assert not rep.warnings
    assert not any(e.name.startswith("build.") for e in rep)


def test_report_low_rank_off_says_why():
    env = {"GPUSIM2GRID_OWN_LU_TOP": "1", "GPUSIM2GRID_OWN_LU_LOWRANK": "1",
           "GPUSIM2GRID_OWN_LU_LOWRANK_K": "6"}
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
    env = {"GPUSIM2GRID_DUMP_J_MAX": "3", "GPUSIM2GRID_OWN_LU_LOWRANK_CHECK": "1"}
    rep = build_report(RunContext(Resolved("own_lu", "argument"), _own_top()), environ=env)
    assert rep["diag.dump_j_max"].note == "no effect: diag.dump_j is not set"
    assert rep["diag.low_rank_check"].origin == "env_var"
    assert rep["diag.low_rank_check"].note == "no effect: own_lu.top is off"
    assert len(rep.warnings) == 2


def test_report_retired_variable_says_what_replaced_it():
    env = {"GPUSIM2GRID_OWN_LU_LOWRANK_STATS": "1", "GPUSIM2GRID_TOP_LU_STATS": "1"}
    rep = build_report(RunContext(Resolved("own_lu", "argument"), _own_top()), environ=env)
    assert len(rep.warnings) == 2
    assert all("no longer does anything" in w for w in rep.warnings)
    assert any("profile=True" in w for w in rep.warnings)
    assert not any("not a gpusim2grid variable" in w for w in rep.warnings)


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


# ------------------------------------------------------------- OwnLuOptions (arguments)
def test_own_lu_options_coercion():
    o = opt.coerce_own_lu_options({"top": True, "low_rank_max_rows": 6})
    assert isinstance(o, opt.OwnLuOptions) and o.given() == {"top": True, "low_rank_max_rows": 6}
    same = opt.OwnLuOptions(low_rank=True)
    assert opt.coerce_own_lu_options(same) is same      # kept: a later field change takes effect
    assert opt.coerce_own_lu_options(None).given() == {}
    with pytest.raises(ValueError, match="unknown linear_solver_options"):
        opt.coerce_own_lu_options({"lowrank": True})
    with pytest.raises(TypeError, match="must be an OwnLuOptions"):
        opt.coerce_own_lu_options("own_lu")  # pyright: ignore[reportArgumentType]  # deliberately wrong


@pytest.mark.parametrize("kw, err, match", [
    ({"top": "yes"}, TypeError, "linear_solver_options.top must be a bool"),
    ({"low_rank_max_rows": 0}, ValueError, r"low_rank_max_rows must be \[1, 16\]"),
    ({"low_rank_max_rows": 17}, ValueError, r"\[1, 16\]"),
    ({"low_rank_max_rows": 2.5}, TypeError, "must be an int"),
    ({"pivot_eps": -1.0}, ValueError, ">= 0.0"),
    ({"pivot_eps": float("nan")}, TypeError, "finite number"),
    ({"refine": "some"}, ValueError, "'clamped' or 'all'"),
    ({"top_block": -1}, ValueError, ">= 0"),
])
def test_own_lu_options_are_checked(kw, err, match):
    with pytest.raises(err, match=match):
        opt.check_own_lu_options(opt.OwnLuOptions(**kw))


def test_resolved_config_is_complete():
    env = {"GPUSIM2GRID_OWN_LU_LOWRANK": "1", "GPUSIM2GRID_OWN_LU_TOP": "1", "GPUSIM2GRID_TOP_LU_NB": "100"}
    cfg = opt.resolve_own_lu_config(opt.OwnLuOptions(top=False, refine="all", low_rank_max_mb=10), env)
    assert (cfg.top, cfg.low_rank, cfg.top_large_until) == (0, 1, 100)       # argument, variable, variable
    assert (cfg.refine_all, cfg.low_rank_max_mb) == (1, 10.0)
    assert (cfg.top_block_large, cfg.fuse, cfg.low_rank_max_rows) == (104, 1, 12)   # defaults
    assert cfg.pivot_eps == opt.spec("own_lu.pivot_eps").default_value()    # resolved, never NaN
    with pytest.raises(ValueError, match="GPUSIM2GRID_TOP_LU_NB='x'"):
        opt.resolve_own_lu_config(None, {"GPUSIM2GRID_TOP_LU_NB": "x"})


def test_report_shows_a_malformed_variable_without_raising():
    env = {"GPUSIM2GRID_OWN_LU_LOWRANK_K": "abc"}
    rep = build_report(RunContext(Resolved("own_lu", "argument"), _applied(valid=False)), environ=env)
    k = rep["own_lu.low_rank_max_rows"]
    assert (k.value, k.origin) == ("invalid", "env_var")
    assert "expected an integer" in k.note
    assert any("a run refuses it" in w for w in rep.warnings)


def test_report_argument_wins_over_the_variable():
    env = {"GPUSIM2GRID_OWN_LU_TOP": "1"}
    args = opt.own_lu_arguments(opt.OwnLuOptions(top=False))
    rep = build_report(RunContext(Resolved("own_lu", "argument"), _applied(solver="own_lu", pivot_eps=1e-12),
                                  arguments=args), environ=env)
    top = rep["own_lu.top"]
    assert (top.value, top.origin, top.applied) == ("False", "argument", "False")
    assert top.overridden == ["env_var GPUSIM2GRID_OWN_LU_TOP=1"]
    assert "overrides env_var GPUSIM2GRID_OWN_LU_TOP=1" in str(rep)


def test_report_argument_without_effect_warns():
    args = opt.own_lu_arguments(opt.OwnLuOptions(low_rank=True))
    rep = build_report(RunContext(Resolved("cudss", "default"), _applied(), arguments=args), environ={})
    assert rep.warnings == ["linear_solver_options.low_rank is given but has no effect: "
                            "linear_solver is not 'own_lu'"]


# --------------------------------------------------------------------- process defaults
@pytest.fixture
def no_defaults() -> Iterator[None]:
    opt.reset_default_options()
    yield
    opt.reset_default_options()


def test_set_get_reset(no_defaults):
    assert opt.get_default_options() == {}
    opt.set_default_options(linear_solver="own_lu", async_timers=True)
    assert opt.get_default_options() == {"linear_solver": "own_lu", "async_timers": True}
    opt.reset_default_options("async_timers")
    assert opt.get_default_options() == {"linear_solver": "own_lu"}
    opt.reset_default_options()
    assert opt.get_default_options() == {}
    with pytest.raises(ValueError, match="unknown default options"):
        opt.reset_default_options("linear_solver_option")


def test_own_lu_defaults_merge_field_by_field(no_defaults):
    opt.set_default_options(linear_solver_options=opt.OwnLuOptions(top=True, low_rank=True))
    opt.set_default_options(linear_solver_options={"low_rank": False, "pivot_eps": 1e-9})
    got = opt.get_default_options()["linear_solver_options"]
    assert got.given() == {"top": True, "low_rank": False, "pivot_eps": 1e-9}
    got.top = False                                   # a copy: the defaults do not move
    assert opt.get_default_options()["linear_solver_options"].top is True
    assert opt.process_default_values() == {"own_lu.top": True, "own_lu.low_rank": False,
                                            "own_lu.pivot_eps": 1e-9}


@pytest.mark.parametrize("kw, err",
                         [({"linear_solver": "klu"}, ValueError), ({"async_timers": "yes"}, TypeError),
                          ({"linear_solver_options": {"low_rank_max_rows": 99}}, ValueError)])
def test_defaults_are_checked_when_set(no_defaults, kw, err):
    with pytest.raises(err):
        opt.set_default_options(**kw)
    assert opt.get_default_options() == {}


def test_context_manager_restores_even_on_error(no_defaults):
    opt.set_default_options(linear_solver_options=opt.OwnLuOptions(top=True))
    with opt.options(async_timers=True, linear_solver_options={"low_rank": True}):
        assert opt.process_default_values() == {"async_timers": True, "own_lu.top": True,
                                                "own_lu.low_rank": True}
    assert opt.process_default_values() == {"own_lu.top": True}
    with pytest.raises(RuntimeError), opt.options(linear_solver="own_lu"):
        raise RuntimeError("boom")
    assert opt.get_default_options().keys() == {"linear_solver_options"}


@pytest.mark.parametrize("arg, pd, env, want", [
    (None, None, None, (False, "default", [])),
    (None, None, "1", (True, "env_var", [])),
    (None, True, None, (True, "process_default", [])),
    (None, False, "1", (False, "process_default", ["env_var GPUSIM2GRID_OWN_LU_TOP=1"])),
    (True, False, None, (True, "argument", ["process_default False"])),
    (False, True, "1", (False, "argument", ["process_default True", "env_var GPUSIM2GRID_OWN_LU_TOP=1"])),
])
def test_precedence_over_every_origin(arg, pd, env, want):
    r = opt.resolve("own_lu.top", {} if env is None else {"GPUSIM2GRID_OWN_LU_TOP": env},
                    argument=arg, process_default=pd)
    assert (r.value, r.origin, r.overridden) == want


def test_resolved_config_takes_the_process_defaults(no_defaults):
    opt.set_default_options(linear_solver_options={"top": True, "top_large_until": 50})
    env = {"GPUSIM2GRID_TOP_LU_NB": "100", "GPUSIM2GRID_TOP_LU_M_LARGE": "64"}
    cfg = opt.resolve_own_lu_config(opt.OwnLuOptions(top=False), env, opt.process_default_values())
    assert (cfg.top, cfg.top_large_until, cfg.top_block_large) == (0, 50, 64)   # argument, default, variable


def test_report_process_default_origin(no_defaults):
    opt.set_default_options(linear_solver_options={"low_rank": True})
    env = {"GPUSIM2GRID_OWN_LU_LOWRANK": "0"}
    ls = opt.resolve("linear_solver", {}, process_default="own_lu")
    rep = build_report(RunContext(ls, _applied(valid=False), process_defaults=opt.process_default_values()),
                       environ=env)
    assert rep["linear_solver"].origin == "process_default"
    lr = rep["own_lu.low_rank"]
    assert (lr.value, lr.origin, lr.overridden) == ("True", "process_default",
                                                    ["env_var GPUSIM2GRID_OWN_LU_LOWRANK=0"])


# ---------------------------------------------------------------------- Diagnostics
def test_diagnostics_coercion():
    d = opt.coerce_diagnostics({"profile": True, "dump_j": pathlib.Path("/x")})
    assert isinstance(d, opt.Diagnostics) and d.given() == {"profile": True, "dump_j": pathlib.Path("/x")}
    same = opt.Diagnostics(count_pivots=True)
    assert opt.coerce_diagnostics(same) is same                 # kept by reference
    assert opt.coerce_diagnostics(None).given() == {}
    with pytest.raises(ValueError, match="unknown diagnostics"):
        opt.coerce_diagnostics({"profil": True})
    with pytest.raises(TypeError, match="must be a Diagnostics"):
        opt.coerce_diagnostics(3)  # pyright: ignore[reportArgumentType]  # deliberately wrong


@pytest.mark.parametrize("kw, err, match", [
    ({"profile": 2}, TypeError, "diagnostics.profile must be a bool"),
    ({"dump_j": 3}, TypeError, "diagnostics.dump_j must be a directory"),
    ({"dump_j_max": -1}, ValueError, "diagnostics.dump_j_max must be >= 0"),
    ({"dump_j_max": 1.5}, TypeError, "must be an int"),
])
def test_diagnostics_are_checked(kw, err, match):
    with pytest.raises(err, match=match):
        opt.coerce_diagnostics(kw)


def test_resolved_diagnostics_config():
    pytest.importorskip("gpusim2grid._gpusim2grid")
    env = {"GPUSIM2GRID_OC_PROFILE": "1", "GPUSIM2GRID_DUMP_J": "/env", "GPUSIM2GRID_DUMP_J_MAX": "2"}
    cfg = opt.resolve_diagnostics_config(opt.Diagnostics(dump_j=pathlib.Path("/arg")), env,
                                         {"diag.count_pivots": True})
    assert (cfg.count_pivots, cfg.profile, cfg.low_rank_check) == (1, 1, 0)
    assert (cfg.dump_j, cfg.dump_j_max) == ("/arg", 2)          # argument > variable


def test_report_diagnostics_argument_origin_and_no_effect():
    ctx = RunContext(Resolved("cudss", "default"), _applied(),
                     arguments=opt.diagnostics_arguments(opt.Diagnostics(profile=True, low_rank_check=True)))
    rep = build_report(ctx, environ={"GPUSIM2GRID_OC_PROFILE": "0"})
    assert (rep["diag.profile"].value, rep["diag.profile"].origin) == ("True", "argument")
    assert rep["diag.profile"].overridden == ["env_var GPUSIM2GRID_OC_PROFILE=0"]
    assert rep["diag.low_rank_check"].note == "no effect: linear_solver is not 'own_lu'"
    assert rep.warnings == ["diagnostics.low_rank_check is given but has no effect: "
                            "linear_solver is not 'own_lu'"]
    assert "diag.dump_j" not in rep                              # not set: not listed


def test_diagnostics_process_defaults_merge(no_defaults):
    opt.set_default_options(diagnostics={"profile": True})
    opt.set_default_options(diagnostics=opt.Diagnostics(dump_j_max=0))
    assert opt.get_default_options()["diagnostics"] == opt.Diagnostics(profile=True, dump_j_max=0)
    assert opt.process_default_values() == {"diag.profile": True, "diag.dump_j_max": 0}
    with opt.options(diagnostics={"profile": False}):
        assert opt.process_default_values()["diag.profile"] is False
    assert opt.process_default_values()["diag.profile"] is True
    opt.reset_default_options("diagnostics")
    assert opt.get_default_options() == {}


def _fake_diag() -> list[DiagnosticEntry]:
    E = SimpleNamespace   # duck-typed stand-ins for _gpusim2grid.DiagnosticEntry
    return cast("list[DiagnosticEntry]", [E(source="forward/top_lu", name="factor below L0: launches",
                                            value=12.0, count=-1, unit=""),
            E(source="forward/low_rank", name="candidates", value=186.0, count=-1, unit=""),
            E(source="forward/low_rank", name="phase: inverse", value=1.25, count=3, unit="ms"),
            E(source="adjoint/own_lu", name="levels", value=40.0, count=-1, unit=""),
            E(source="outer/host", name="check ReactiveLimits", value=0.5, count=10, unit="ms")])


def test_diagnostics_report_access_and_text():
    rep = opt.DiagnosticsReport(_fake_diag())
    assert len(rep) == 5
    assert rep["forward/low_rank", "candidates"] == 186.0
    assert rep.get("forward/low_rank", "nothing", -1) == -1
    with pytest.raises(KeyError):
        rep["outer/device", "x"]
    assert ("outer/host", "check ReactiveLimits") in rep
    assert rep.sources() == ["forward/top_lu", "forward/low_rank", "adjoint/own_lu", "outer/host"]
    assert len(rep.select("forward")) == 3 and len(rep.select("forward/low_rank")) == 2
    assert rep.to_dict()["outer/host"] == {"check ReactiveLimits": 0.5}
    assert rep.to_list()[2] == {"source": "forward/low_rank", "name": "phase: inverse", "value": 1.25,
                                "count": 3, "unit": "ms"}
    text = str(rep)
    assert "forward/low_rank" in text and "1.250 ms  (3 calls)" in text and "186" in text
    assert str(opt.DiagnosticsReport()) == "(no diagnostics)"
    # what timings.to_dict()["diagnostics"] holds reads back the same
    assert opt.DiagnosticsReport(rep.to_list()).to_list() == rep.to_list()


# ------------------------------------------------------------ a run's configs (engines)
def _engine(linear_solver: str) -> SchedulingEngineMixin[Any]:
    """An engine as _push_run_options sees it: the mixin over a stand-in session."""
    from gpusim2grid import _gpusim2grid as cpp
    from gpusim2grid.contingency_analysis._scheduling import SchedulingEngineMixin

    class _Engine(SchedulingEngineMixin):
        _linear_solver_origin = "argument"

    e = _Engine()
    e._s = SimpleNamespace(linear_solver=getattr(cpp.LinearSolver, linear_solver),
                           reordering_alg=cpp.ReorderingAlg.Default, matching_alg=cpp.MatchingAlg.NoMatching)
    return e


def test_a_cudss_run_reads_no_own_lu_variable(monkeypatch):
    """The own LU options do nothing with linear_solver='cudss': their variables must not
    refuse its runs (a stale one, a typo'd value) nor change its config -- the report warns."""
    from gpusim2grid import _gpusim2grid as cpp
    monkeypatch.setenv("GPUSIM2GRID_OWN_LU_LOWRANK_K", "0")      # out of [1, 16]
    monkeypatch.setenv("GPUSIM2GRID_TOP_LU_PDL", "2")             # not 0 / 1
    monkeypatch.setenv("GPUSIM2GRID_OWN_LU_EPS", "1e-9")          # well formed: still not read
    e = _engine("Cudss")
    e._push_run_options()
    assert e._s.own_lu_config == cpp.OwnLuConfig()
    rep = build_report(RunContext(Resolved("cudss", "argument"), _applied()), environ=dict(os.environ))
    assert rep["own_lu.low_rank_max_rows"].value == "invalid"
    assert not any("a run refuses it" in w for w in rep.warnings), rep.warnings
    assert any(w.startswith("GPUSIM2GRID_OWN_LU_LOWRANK_K='0'") and "ignored" in w
               for w in rep.warnings), rep.warnings
    # the own LU still refuses them
    e = _engine("OwnLu")
    with pytest.raises(ValueError, match="GPUSIM2GRID_(OWN_LU_LOWRANK_K='0'|TOP_LU_PDL='2')"):
        e._push_run_options()
