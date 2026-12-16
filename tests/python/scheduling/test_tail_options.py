# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The continuous tail's settings, host side (``cudss_tail`` / ``own_lu_tail``,
src/_cpp/contingency/tail_config.hpp): the slot counts the driver runs on (the same
``make_tail_plan`` / ``tail_slots`` it calls), the option classes, their resolution and the
report built from a fake read-back. No GPU: these run on the GPU-less CI legs too (the GPU
side is test_continuous_tail.py and test_own_lu.py)."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

import gpusim2grid._gpusim2grid as _cpp
from gpusim2grid import CudssTailOptions, OwnLuTailOptions
from gpusim2grid import _options as opt
from gpusim2grid._options import Resolved, RunContext, build_report

if TYPE_CHECKING:
    from gpusim2grid._gpusim2grid import LinearSolverApplied, TailApplied, TailConfig


def _sizes(plan: Any, n_slots: int) -> list[int]:
    """The slot counts the rounds run on while the live rows leave one by one."""
    cur: int = n_slots
    out: list[int] = []
    for live in range(n_slots, 0, -1):
        s = _cpp.tail_slots(plan, cur, live)
        if s:
            assert s < cur and s >= live
            cur = s
            out.append(s)
    return out


def _own(f: int = 1, k: int = 1, enabled: int = 1) -> TailConfig:
    cfg = _cpp.TailConfig()
    cfg.own_lu.enabled, cfg.own_lu.decrease_start_free_slots, cfg.own_lu.decrease_step_size = enabled, f, k
    return cfg


# ------------------------------------------------------------------------- the rule
def test_own_lu_sizes_are_counted_from_the_start():
    """S = 100, one free slot, steps of 6: 99, 93, ..., 9, 3, then 1 -- not multiples of 6."""
    plan = _cpp.make_tail_plan(_own(1, 6), True, True, 100)
    assert (plan.on, plan.prefix, plan.first, plan.step) == (True, True, 99, 6)
    assert _sizes(plan, 100) == list(range(99, 2, -6)) + [1]
    # with 2 rows left the batch stays at 3 slots (they do not fit in 1)
    assert _cpp.tail_slots(plan, 3, 2) == 0 and _cpp.tail_slots(plan, 3, 1) == 1
    # several steps in one round when several rows leave at once
    assert _cpp.tail_slots(plan, 99, 80) == 81


def test_own_lu_default_follows_the_live_rows():
    plan = _cpp.make_tail_plan(_cpp.TailConfig(), True, True, 10)
    assert _sizes(plan, 10) == list(range(9, 0, -1))


def test_own_lu_start_waits_for_free_slots():
    plan = _cpp.make_tail_plan(_own(40, 7), True, True, 64)
    assert plan.first == 24
    assert _cpp.tail_slots(plan, 64, 25) == 0          # 39 free slots: not yet
    assert _sizes(plan, 64) == [24, 17, 10, 3, 1]


@pytest.mark.parametrize("cfg, own, refactor_every, n_slots, reason", [
    (_own(enabled=0), True, True, 64, "own_lu_tail.enabled is False"),
    (_own(64, 1), True, True, 64, "decrease_start_free_slots leaves no slot"),
    (_own(), True, False, 64, "strategy is not 'direct_refactor_every'"),
])
def test_own_lu_tail_off(cfg, own, refactor_every, n_slots, reason):
    plan = _cpp.make_tail_plan(cfg, own, refactor_every, n_slots)
    assert not plan.on and reason in plan.reason
    assert _cpp.tail_slots(plan, n_slots, 1) == 0


@pytest.mark.parametrize("nb_groups", [35, 1000, 2**30, 2**31 - 1])
def test_cudss_huge_nb_groups_means_whenever_the_rows_fit(nb_groups):
    """nb_groups larger than the batch holds (a natural way to say "no limit") starts the tail
    as soon as a group is free -- nb_groups * group_size overflowed an int, and a negative
    `first` never started it while the report said enabled."""
    cfg = _cpp.TailConfig()
    cfg.cudss.nb_groups = nb_groups
    plan = _cpp.make_tail_plan(cfg, False, True, 512)
    assert plan.on and plan.first >= 500, (plan.first, plan.nb_groups)
    assert _cpp.tail_slots(plan, 512, 500) == 510
    cfg.cudss.nb_groups = 35                         # ceil(512 / 15): every group
    assert _sizes(plan, 512) == _sizes(_cpp.make_tail_plan(cfg, False, True, 512), 512)


def test_cudss_default_starts_half_empty_in_groups_of_15():
    cfg = _cpp.TailConfig()
    assert (cfg.cudss.enabled, cfg.cudss.group_size, cfg.cudss.nb_groups) == (1, 15, -1)
    assert _cpp.default_cudss_tail_nb_groups(512, 15) == 17
    plan = _cpp.make_tail_plan(cfg, False, True, 512)
    assert (plan.on, plan.prefix, plan.nb_groups, plan.first, plan.step) == (True, False, 17, 255, 15)
    assert _cpp.tail_slots(plan, 512, 256) == 0              # more live rows than 17 groups hold
    assert _cpp.tail_slots(plan, 512, 255) == 255
    assert _cpp.tail_slots(plan, 255, 241) == 0 and _cpp.tail_slots(plan, 255, 240) == 240
    assert all(s % 15 == 0 for s in _sizes(plan, 512))
    assert _sizes(plan, 512)[-1] == 15


@pytest.mark.parametrize("n_slots, group_size, nb_groups, reason", [
    (29, 15, -1, "nb_groups = floor((29 slots / 2) / 15) = 0"),
    (64, 15, 0, "nb_groups is 0"),
    (15, 15, 3, "group_size >= the batch's 15 slots"),
])
def test_cudss_tail_off(n_slots, group_size, nb_groups, reason):
    cfg = _cpp.TailConfig()
    cfg.cudss.group_size, cfg.cudss.nb_groups = group_size, nb_groups
    plan = _cpp.make_tail_plan(cfg, False, True, n_slots)
    assert not plan.on and plan.reason == reason


def test_cudss_explicit_nb_groups():
    cfg = _cpp.TailConfig()
    cfg.cudss.group_size, cfg.cudss.nb_groups = 4, 3
    plan = _cpp.make_tail_plan(cfg, False, True, 64)
    assert _sizes(plan, 64) == [12, 8, 4]


def test_check_tail_config():
    for part, name in (("cudss", "group_size"), ("own_lu", "decrease_start_free_slots"),
                       ("own_lu", "decrease_step_size")):
        cfg = _cpp.TailConfig()
        setattr(getattr(cfg, part), name, 0)
        with pytest.raises(ValueError, match=name):
            _cpp.check_tail_config(cfg)
    cfg = _cpp.TailConfig()
    cfg.cudss.nb_groups = -2
    with pytest.raises(ValueError, match="nb_groups"):
        _cpp.check_tail_config(cfg)


# --------------------------------------------------------------------- the options
def test_registry_defaults_are_the_cpp_ones():
    cfg = _cpp.TailConfig()
    for prefix, part in (("cudss_tail", cfg.cudss), ("own_lu_tail", cfg.own_lu)):
        for name in ("enabled", "group_size", "nb_groups", "decrease_start_free_slots", "decrease_step_size"):
            if not hasattr(part, name):
                continue
            d = opt.spec(f"{prefix}.{name}").default_value()
            assert getattr(part, name) == (-1 if d is None else int(d)), (prefix, name)


def test_coercion_keeps_the_object_and_checks():
    o = OwnLuTailOptions(decrease_step_size=4)
    assert opt.coerce_own_lu_tail(o) is o
    assert opt.coerce_cudss_tail(None) == CudssTailOptions()
    assert opt.coerce_cudss_tail({"nb_groups": 0}).nb_groups == 0
    with pytest.raises(ValueError, match="unknown cudss_tail options"):
        opt.coerce_cudss_tail({"max_groups": 3})
    with pytest.raises(TypeError, match="cudss_tail must be a CudssTailOptions"):
        opt.coerce_cudss_tail(OwnLuTailOptions())  # pyright: ignore[reportArgumentType]  # deliberately wrong
    with pytest.raises(ValueError, match="own_lu_tail.decrease_step_size must be >= 1"):
        opt.coerce_own_lu_tail({"decrease_step_size": 0})
    with pytest.raises(TypeError, match="cudss_tail.group_size must be an int"):
        opt.coerce_cudss_tail({"group_size": 2.5})


@pytest.fixture
def no_defaults() -> Iterator[None]:
    opt.reset_default_options()
    yield
    opt.reset_default_options()


def test_resolved_config_argument_process_default_default(no_defaults):
    opt.set_default_options(cudss_tail={"group_size": 8}, own_lu_tail={"decrease_step_size": 5})
    cfg = opt.resolve_tail_config(CudssTailOptions(nb_groups=3), OwnLuTailOptions(decrease_step_size=2),
                                  opt.process_default_values())
    assert (cfg.cudss.enabled, cfg.cudss.group_size, cfg.cudss.nb_groups) == (1, 8, 3)
    assert (cfg.own_lu.decrease_start_free_slots, cfg.own_lu.decrease_step_size) == (1, 2)
    cfg = opt.resolve_tail_config(None, None)
    assert cfg == _cpp.TailConfig()                    # nb_groups None -> -1, the C++ default


def test_process_defaults_merge_field_by_field(no_defaults):
    opt.set_default_options(own_lu_tail=OwnLuTailOptions(decrease_step_size=4))
    opt.set_default_options(own_lu_tail={"enabled": False})
    assert opt.get_default_options()["own_lu_tail"].given() == {"enabled": False, "decrease_step_size": 4}
    with opt.options(cudss_tail={"nb_groups": 2}):
        assert opt.process_default_values()["cudss_tail.nb_groups"] == 2
    assert "cudss_tail" not in opt.get_default_options()
    opt.reset_default_options("own_lu_tail")
    assert opt.get_default_options() == {}


# ------------------------------------------------------------------------ the report
def _ls_applied(solver: str) -> LinearSolverApplied:
    # duck-typed stand-invalid=True, solver=solver, top=False, pivot_eps=1e-12, refine_all=False, fuse=True,
    return cast("LinearSolverApplied", SimpleNamespace(
                           plan_cache=True, top_block=-1, top_block_large=-1, top_large_until=-1,
                           top_fuse_until=-1, pdl=False, low_rank_requested=False, low_rank_armed=False,
                           low_rank_reason="", low_rank_max_rows=-1, low_rank_max_rhs_rows=-1,
                           low_rank_min_matrices=-1, low_rank_max_mb=0., low_rank_factorizations=0,
                           low_rank_matrices_seen=0, low_rank_matrices_taken=0))


def _tail_applied(**kw: Any) -> TailApplied:
    a = dict(valid=True, solver="cudss", on=True, reason="", n_slots=512, group_size=15, nb_groups=17,
             decrease_start_free_slots=0, decrease_step_size=0, entered_slots=255, entered_live=250,
             last_slots=15, rounds=30)
    a.update(kw)
    return cast("TailApplied", SimpleNamespace(**a))   # duck-typed stand-in


def test_report_cudss_default_tail():
    rep = build_report(RunContext(Resolved("cudss", "default"), _ls_applied("cudss"),
                                  tail_applied=_tail_applied()), environ={})
    e = rep["cudss_tail.nb_groups"]
    assert (e.value, e.origin, e.applied) == ("None", "default", "17")
    e = rep["cudss_tail.enabled"]
    assert e.applied == "True" and "250 live rows on 255 of 512 slots, down to 15, 30 rounds" in e.note
    assert rep["own_lu_tail.decrease_step_size"].applied == "-"
    assert "not 'own_lu'" in rep["own_lu_tail.decrease_step_size"].note
    assert not rep.warnings


def test_report_tail_off_says_why():
    ta = _tail_applied(on=False, reason="scheduling='chunked'", entered_slots=0)
    rep = build_report(RunContext(Resolved("cudss", "default"), _ls_applied("cudss"), tail_applied=ta),
                       environ={})
    assert (rep["cudss_tail.enabled"].applied, rep["cudss_tail.enabled"].note) == ("False",
                                                                                   "scheduling='chunked'")
    assert rep["cudss_tail.group_size"].applied == "-"


def test_report_own_lu_tail_and_a_cudss_argument_without_effect():
    ta = _tail_applied(solver="own_lu", group_size=0, nb_groups=0, decrease_start_free_slots=1,
                       decrease_step_size=6, entered_slots=99, entered_live=99, last_slots=1)
    args = opt.tail_arguments(CudssTailOptions(group_size=8), OwnLuTailOptions(decrease_step_size=6))
    rep = build_report(RunContext(Resolved("own_lu", "argument"), _ls_applied("own_lu"), arguments=args,
                                  tail_applied=ta), environ={})
    e = rep["own_lu_tail.decrease_step_size"]
    assert (e.value, e.origin, e.applied) == ("6", "argument", "6")
    assert rep["cudss_tail.group_size"].applied == "-"
    assert rep.warnings == ["cudss_tail.group_size is given but has no effect: linear_solver is not 'cudss'"]


def test_report_before_the_first_run():
    rep = build_report(RunContext(Resolved("cudss", "default"), _ls_applied("cudss"),
                                  tail_applied=cast("TailApplied", SimpleNamespace(valid=False))), environ={})
    assert rep["cudss_tail.enabled"].note == "not run yet"


# ------------------------------------------------------------- the names that are gone
_ENGINES = ("gpusim2grid.contingency_analysis._ContingencyAnalysisSolver",
            "gpusim2grid.injection_sweep._InjectionSweepSolver",
            "gpusim2grid.scenario_sweep._ScenarioSweepSolver")
_FACADES = ("gpusim2grid.ContingencyAnalysisGPU", "gpusim2grid.InjectionSweepGPU",
            "gpusim2grid.ScenarioSweepGPU")


def _bare(path: str) -> Any:
    """An instance of the class, its __init__ skipped (no grid, no GPU): only the class's
    attributes are looked at."""
    import importlib
    mod, cls = path.rsplit(".", 1)
    return object.__new__(getattr(importlib.import_module(mod), cls))


@pytest.mark.parametrize("path", _ENGINES + _FACADES)
@pytest.mark.parametrize("name, new", [("tail_max_groups", "cudss_tail"), ("tail_group_size", "cudss_tail")])
def test_removed_tail_settings_raise(path, name, new):
    """tail_max_groups / tail_group_size are gone: assigning one used to create a plain
    attribute that nothing read (``ca.tail_max_groups = 0`` left the tail on, silently).
    Reading or assigning it raises and names what replaced it."""
    obj = _bare(path)
    with pytest.raises(AttributeError, match=f"{new}.*own_lu_tail"):
        setattr(obj, name, 0)
    with pytest.raises(AttributeError, match=new):
        getattr(obj, name)
    assert name not in vars(obj)


@pytest.mark.parametrize("path", _ENGINES + _FACADES)
def test_removed_calibrate_tail_max_groups_raises(path):
    with pytest.raises(AttributeError, match="calibrate_tail_cudss"):
        _bare(path).calibrate_tail_max_groups()
