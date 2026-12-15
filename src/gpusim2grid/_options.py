# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Run options: one registry of every runtime option, and the report of a run.

See docs/dev_notes/run_options.md. Every option a batch run may use is listed once in
:data:`REGISTRY`, with the environment variable it is read from, how that variable is
parsed, its default and its group. :func:`build_report` turns the registry, the
environment and what the session's solver read back (``LinearSolverApplied``) into an
:class:`OptionsReport`: per option the requested value and its **origin** -- who set it,
not whether it differs from the default --, what the solver applied, a note, and warnings
for ``GPUSIM2GRID_*`` variables that are unknown (typos) or have no effect on the run.

Origins, from the strongest: ``"argument"`` (a constructor argument or attribute),
``"process_default"`` (set for the whole process), ``"env_var"`` (the ``GPUSIM2GRID_*``
variable), ``"default"`` (gpusim2grid's built-in value).

This module is the one resolver of the solver options (``own_lu.*``), of ``async_timers``
and of the diagnostics (``diag.*``): the engines hand the session a complete ``OwnLuConfig``
and ``DiagnosticsConfig`` and set the timers' mode before every run, and the C++ reads none
of these variables. Their values are parsed strictly (:func:`_strict_bool`, the ranges of
:data:`_OWN_LU_CHECKS` / :data:`_DIAG_CHECKS`): a malformed one is a ``ValueError`` naming the
variable, and an empty one counts as not set. The developer check modes are still read by
the C++ itself: their parsers mirror its rules (the flag tests), and they are only reported.

What a run measured about itself (the solvers' structure and counters, the low-rank path's,
the outer-loop models' profile) comes back as data: :class:`DiagnosticsReport`.

Host only: imports nothing compiled at module level, so the registry and the report are
tested without a GPU.
"""

from __future__ import annotations

import contextlib
import dataclasses
import difflib
import math
import numbers
import os
import threading
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar, cast

if TYPE_CHECKING:
    from ._gpusim2grid import (
        BatchTimings,
        DiagnosticEntry,
        DiagnosticsConfig,
        LinearSolverApplied,
        OptionRecord,
        OwnLuConfig,
        TailApplied,
        TailConfig,
    )
    from .enums import LinearSolverKindLike, LinearSolverKindName

ORIGINS: tuple[str, ...] = ("argument", "process_default", "env_var", "default")

# Groups: what an option is for (docs/dev_notes/run_options.md, "Who needs which variable").
# The report always lists the "solver", "tail" and "timing" options; it lists a "diagnostic"
# or "check" option only when something set it. "build" variables are known (no "unknown
# variable" warning) but never reported: they act at pip install / import time. The "tail"
# options (the continuous tail, CudssTailOptions / OwnLuTailOptions) have no variable.
GROUPS: tuple[str, ...] = ("solver", "tail", "timing", "diagnostic", "check", "build")


# ------------------------------------------------- parsers of the check modes (the C++ rules)
def _flag(s: str) -> bool:
    """``e && *e && *e != '0'``: set, non-empty, not starting with '0'."""
    return s != "" and s[0] != "0"


def _cudss_flag(s: str) -> bool:
    """``cudss_env_flag``: anything but "", "0", "false", "False", "FALSE"."""
    return s not in ("", "0", "false", "False", "FALSE")


_TRUE: tuple[str, ...] = ("1", "true", "yes", "on")
_FALSE: tuple[str, ...] = ("0", "false", "no", "off")


def _strict_bool(s: str) -> bool:
    """A flag the Python side resolves: 1/0, true/false, yes/no, on/off (any case)."""
    v = s.strip().lower()
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    raise ValueError("expected 1/0, true/false, yes/no or on/off")


def _own_lu_env(field_name: str) -> Callable[[str], Any]:
    """The strict parser of an ``own_lu.<field>`` variable: its OwnLuOptions field's type,
    then the same range check as the argument (:func:`check_own_lu_options`)."""
    def parse(s: str) -> Any:
        kind = _OWN_LU_CHECKS[field_name][0]
        v = s.strip()
        value: Any
        if kind == "bool":
            value = _strict_bool(v)
        elif kind == "choice":
            value = v.lower()
        elif kind == "int":
            try:
                value = int(v)
            except ValueError:
                raise ValueError("expected an integer") from None
        else:
            try:
                value = float(v)
            except ValueError:
                raise ValueError("expected a number") from None
        try:
            given: dict[str, Any] = {field_name: value}
            check_own_lu_options(OwnLuOptions(**given))
        except (TypeError, ValueError) as e:
            msg = str(e)   # "linear_solver_options.<field> must ...": keep what follows the field
            raise ValueError("must " + msg.split(" must ", 1)[1] if " must " in msg else msg) from None
        return value
    return parse


def _pivot_eps_default() -> float:
    from ._gpusim2grid import is_fp32
    return 1e-5 if is_fp32 else 1e-12


def _diag_env(field_name: str) -> Callable[[str], Any]:
    """The strict parser of a ``diag.<field>`` variable (its Diagnostics field's type)."""
    def parse(s: str) -> Any:
        kind = _DIAG_CHECKS[field_name][0]
        v = s.strip()
        if kind == "bool":
            return _strict_bool(v)
        if kind == "path":
            return v
        try:
            value = int(v)
        except ValueError:
            raise ValueError("expected an integer") from None
        if value < 0:
            raise ValueError("must be >= 0")
        return value
    return parse


# ------------------------------------------------------------------------ the registry
@dataclass(frozen=True)
class OptionSpec:
    """One runtime option. ``default`` may be a callable (evaluated when a report is
    built: the pivot clamp depends on the build's precision)."""
    name: str
    env: str | None
    group: str
    default: Any
    parse: Callable[[str], Any] | None = None
    doc: str = ""

    def default_value(self) -> Any:
        return self.default() if callable(self.default) else self.default


def _spec(name: str, env: str | None, group: str, default: Any,
          parse: Callable[[str], Any] | None = None, doc: str = "") -> OptionSpec:
    return OptionSpec(name, env, group, default, parse, doc)


REGISTRY: tuple[OptionSpec, ...] = (
    # --- linear solver
    _spec("linear_solver", None, "solver", "cudss", None,
          "who factorizes and solves the batch Jacobians"),
    _spec("own_lu.top", "GPUSIM2GRID_OWN_LU_TOP", "solver", False, _own_lu_env("top"),
          "own LU top: the last elimination levels factored in shared memory (prototype)"),
    _spec("own_lu.top_block", "GPUSIM2GRID_TOP_LU_M", "solver", 0, _own_lu_env("top_block"),
          "largest trailing block, 0 = as large as shared memory holds"),
    _spec("own_lu.top_block_large", "GPUSIM2GRID_TOP_LU_M_LARGE", "solver", 104,
          _own_lu_env("top_block_large"),
          "trailing block above top_large_until active matrices"),
    _spec("own_lu.top_large_until", "GPUSIM2GRID_TOP_LU_NB", "solver", 768, _own_lu_env("top_large_until"),
          "up to this many active matrices the large trailing block"),
    _spec("own_lu.top_fuse_until", "GPUSIM2GRID_TOP_LU_FUSE_NB", "solver", 0, _own_lu_env("top_fuse_until"),
          "narrow solve levels fused up to this many active matrices"),
    _spec("own_lu.pdl", "GPUSIM2GRID_TOP_LU_PDL", "solver", True, _own_lu_env("pdl"),
          "programmatic dependent launch"),
    _spec("own_lu.low_rank", "GPUSIM2GRID_OWN_LU_LOWRANK", "solver", False, _own_lu_env("low_rank"),
          "a row's first Newton iteration by a low-rank update (prototype, FP64, needs own_lu.top)"),
    _spec("own_lu.low_rank_max_rows", "GPUSIM2GRID_OWN_LU_LOWRANK_K", "solver", 12,
          _own_lu_env("low_rank_max_rows"),
          "most rows a matrix may differ from the reference by"),
    _spec("own_lu.low_rank_max_rhs_rows", "GPUSIM2GRID_OWN_LU_LOWRANK_KF", "solver", 8,
          _own_lu_env("low_rank_max_rhs_rows"),
          "up to this many right-hand-side rows off the reference's, no solve"),
    _spec("own_lu.low_rank_min_matrices", "GPUSIM2GRID_OWN_LU_LOWRANK_MIN", "solver", 32,
          _own_lu_env("low_rank_min_matrices"),
          "fewest matrices that must fit for the path to be taken"),
    _spec("own_lu.low_rank_max_mb", "GPUSIM2GRID_OWN_LU_LOWRANK_MAX_MB", "solver", 4096.0,
          _own_lu_env("low_rank_max_mb"),
          "the path stays off when the reference's inverse is larger"),
    _spec("own_lu.pivot_eps", "GPUSIM2GRID_OWN_LU_EPS", "solver", _pivot_eps_default,
          _own_lu_env("pivot_eps"),
          "relative pivot clamp"),
    _spec("own_lu.refine", "GPUSIM2GRID_OWN_LU_IR", "solver", "clamped", _own_lu_env("refine"),
          "what ir_n_steps refines: 'clamped' or 'all' matrices"),
    _spec("own_lu.fuse", "GPUSIM2GRID_OWN_LU_FUSE", "solver", True, _own_lu_env("fuse"),
          "BatchedLu: narrow solve levels fused"),
    _spec("own_lu.plan_cache", "GPUSIM2GRID_OWN_LU_PLAN_CACHE", "solver", True, _own_lu_env("plan_cache"),
          "symbolic plans kept process-wide"),
    # --- the continuous tail (no variable: arguments and process defaults only)
    _spec("cudss_tail.enabled", None, "tail", True, None,
          "cuDSS: the continuous tail on"),
    _spec("cudss_tail.group_size", None, "tail", 15, None,
          "cuDSS: matrices of the tail's handle, the slots it shrinks by"),
    _spec("cudss_tail.nb_groups", None, "tail", None, None,
          "cuDSS: the tail starts once the live rows fit in this many groups "
          "(None: floor((slots / 2) / group_size), half the batch free)"),
    _spec("own_lu_tail.enabled", None, "tail", True, None,
          "own LU: the continuous tail on"),
    _spec("own_lu_tail.decrease_start_free_slots", None, "tail", 1, None,
          "own LU: the batch starts decreasing once this many slots are free"),
    _spec("own_lu_tail.decrease_step_size", None, "tail", 1, None,
          "own LU: then by this many slots at a time"),
    # --- timing
    _spec("async_timers", "GPUSIM2GRID_ASYNC_TIMERS", "timing", False, lambda s: _strict_bool(s),
          "the per-phase timers stop waiting for the GPU (process-wide)"),
    # --- diagnostics (the ones that cost something; Diagnostics fields)
    _spec("diag.count_pivots", "GPUSIM2GRID_COUNT_PIVOTS", "diagnostic", False, _diag_env("count_pivots"),
          "pivots perturbed / clamped counted into timings.cudss_npivots_* (a host sync per factorization)"),
    _spec("diag.profile", "GPUSIM2GRID_OC_PROFILE", "diagnostic", False, _diag_env("profile"),
          "wall time of the outer-loop models' parts and of the low-rank phases (stream syncs)"),
    _spec("diag.low_rank_check", "GPUSIM2GRID_OWN_LU_LOWRANK_CHECK", "diagnostic", False,
          _diag_env("low_rank_check"), "every low-rank solve's residual (slow)"),
    _spec("diag.dump_j", "GPUSIM2GRID_DUMP_J", "diagnostic", "", _diag_env("dump_j"),
          "directory the batch solvers dump J into"),
    _spec("diag.dump_j_max", "GPUSIM2GRID_DUMP_J_MAX", "diagnostic", 8, _diag_env("dump_j_max"),
          "J values dumped per solver"),
    # --- developer check modes and experiments
    _spec("check.outer_device_template", "GPUSIM2GRID_OUTER_DEVICE_CHECK_TEMPLATE", "check", False, _flag,
          "device outer loops: template rows checked against the host load (slow)"),
    _spec("check.outer_rl_plan", "GPUSIM2GRID_OUTER_CHECK_RL_PLAN", "check", False, _flag,
          "outer loops: filtered plans checked against a full rebuild"),
    _spec("check.nd_no_postmove", "GPUSIM2GRID_ND_NO_POSTMOVE", "check", False, _flag,
          "reordering_alg='ls2g_constrained_nd': cuDSS's order unchanged"),
    _spec("check.cudss_block_diag", "GPUSIM2GRID_USE_BLOCKDIAG", "check", False, _cudss_flag,
          "cuDSS: one block-diagonal system per chunk (experimental)"),
    _spec("check.cudss_non_uniform", "GPUSIM2GRID_USE_BATCH_MODE", "check", False, _cudss_flag,
          "cuDSS: non-uniform batch (experimental)"),
    # --- build / import: known, never reported
    _spec("build.cuda", "GPUSIM2GRID_CUDA", "build", None),
    _spec("build.cudss_from_pypi", "GPUSIM2GRID_CUDSS_FROM_PYPI", "build", None),
    _spec("build.skip_build_checks", "GPUSIM2GRID_SKIP_BUILD_CHECKS", "build", None),
)

_BY_NAME: dict[str, OptionSpec] = {s.name: s for s in REGISTRY}
_BY_ENV: dict[str, OptionSpec] = {s.env: s for s in REGISTRY if s.env}

# Variables that no longer do anything: what they printed is always in the diagnostics now.
# Known (no "unknown variable" warning); the report says what replaced them.
RETIRED_ENV: dict[str, str] = {
    "GPUSIM2GRID_OWN_LU_STATS": "BatchedLu's launch widths are always in diagnostic_data() ('*/own_lu')",
    "GPUSIM2GRID_TOP_LU_STATS": "own LU top's launches are always in diagnostic_data() ('*/top_lu')",
    "GPUSIM2GRID_OWN_LU_LOWRANK_STATS": (
        "the low-rank counts are always in diagnostic_data() ('*/low_rank'); "
        "its phase times are Diagnostics(profile=True)"),
}


def spec(name: str) -> OptionSpec:
    """The registry entry of an option, by its dotted name."""
    return _BY_NAME[name]


def known_env_names() -> set[str]:
    """Every ``GPUSIM2GRID_*`` variable gpusim2grid knows (retired ones included)."""
    return set(_BY_ENV) | set(RETIRED_ENV)


# ---------------------------------------------------------------- OwnLuOptions (arguments)
@dataclass
class OwnLuOptions:
    """Options of ``linear_solver='own_lu'``, handed to the batch facades as
    ``linear_solver_options=`` (or assigned to that attribute; a ``dict`` with these keys
    is accepted too). Every field defaults to ``None``: not given here, so its
    ``GPUSIM2GRID_*`` variable decides, else the built-in default (shown in brackets). A
    given field wins over the variable. Mutable: the facade reads it at every run, so
    ``ca.linear_solver_options.low_rank = False`` takes effect on the next one (a new
    batch driver, as a ``linear_solver`` change). ``effective_options()`` shows what each
    run used and why.

    - ``top`` (bool) [False]: own LU top, the last elimination levels factored and solved
      in shared memory, one block per matrix (prototype). ``GPUSIM2GRID_OWN_LU_TOP``.
    - ``top_block`` (int >= 0) [0 = as large as shared memory holds]: the largest trailing
      block. ``GPUSIM2GRID_TOP_LU_M``.
    - ``top_block_large`` (int >= 0) [104]: the trailing block above ``top_large_until``
      active matrices. ``GPUSIM2GRID_TOP_LU_M_LARGE``.
    - ``top_large_until`` (int >= 0) [768]: up to this many active matrices the large
      trailing block. ``GPUSIM2GRID_TOP_LU_NB``.
    - ``top_fuse_until`` (int >= 0) [0]: the narrow solve levels fused up to this many
      active matrices. ``GPUSIM2GRID_TOP_LU_FUSE_NB``.
    - ``pdl`` (bool) [True]: own LU top's launches with programmatic dependent launch.
      ``GPUSIM2GRID_TOP_LU_PDL``.
    - ``low_rank`` (bool) [False]: with ``top``, FP64 builds: a matrix whose rows are a
      reference matrix's but for a few is not factorized, its solve is the reference's
      corrected by the Woodbury identity (a contingency row's first Newton iteration).
      Results to rounding. ``GPUSIM2GRID_OWN_LU_LOWRANK``.
    - ``low_rank_max_rows`` (int in [1, 16]) [12], ``low_rank_max_rhs_rows`` (int in
      [0, 16]) [8], ``low_rank_min_matrices`` (int >= 1) [32], ``low_rank_max_mb``
      (float > 0) [4096]: its parameters (``GPUSIM2GRID_OWN_LU_LOWRANK_K`` / ``_KF`` /
      ``_MIN`` / ``_MAX_MB``, docs/environment_variables.md).
    - ``pivot_eps`` (float >= 0) [1e-12, 1e-5 in FP32]: the relative pivot clamp.
      ``GPUSIM2GRID_OWN_LU_EPS``.
    - ``refine`` ('clamped' | 'all') ['clamped']: what ``ir_n_steps`` refines.
      ``GPUSIM2GRID_OWN_LU_IR``.
    - ``fuse`` (bool) [True]: BatchedLu (not ``top``): the runs of narrow solve levels
      fused. ``GPUSIM2GRID_OWN_LU_FUSE``.
    - ``plan_cache`` (bool) [True]: the symbolic plans kept process-wide per pattern.
      ``GPUSIM2GRID_OWN_LU_PLAN_CACHE``.
    """
    top: bool | None = None
    top_block: int | None = None
    top_block_large: int | None = None
    top_large_until: int | None = None
    top_fuse_until: int | None = None
    pdl: bool | None = None
    low_rank: bool | None = None
    low_rank_max_rows: int | None = None
    low_rank_max_rhs_rows: int | None = None
    low_rank_min_matrices: int | None = None
    low_rank_max_mb: float | None = None
    pivot_eps: float | None = None
    refine: str | None = None
    fuse: bool | None = None
    plan_cache: bool | None = None

    def given(self) -> dict[str, Any]:
        """The fields set here (not None)."""
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)
                if getattr(self, f.name) is not None}


# field -> (kind, lower bound, upper bound); every field's registry name is "own_lu.<field>"
_OWN_LU_CHECKS: dict[str, tuple[Any, ...]] = {
    "top": ("bool",), "pdl": ("bool",), "low_rank": ("bool",), "fuse": ("bool",), "plan_cache": ("bool",),
    "top_block": ("int", 0, None), "top_block_large": ("int", 0, None), "top_large_until": ("int", 0, None),
    "top_fuse_until": ("int", 0, None), "low_rank_max_rows": ("int", 1, 16),
    "low_rank_max_rhs_rows": ("int", 0, 16), "low_rank_min_matrices": ("int", 1, None),
    "low_rank_max_mb": ("float", 0.0, None), "pivot_eps": ("float", 0.0, None), "refine": ("choice",),
}


def coerce_own_lu_options(value: OwnLuOptionsArg) -> OwnLuOptions:
    """None -> an empty OwnLuOptions; a dict -> OwnLuOptions(**dict); an OwnLuOptions is
    kept as it is (the same object: changing a field later takes effect). Checked."""
    if value is None:
        value = OwnLuOptions()
    elif isinstance(value, Mapping):
        unknown = set(value) - {f.name for f in dataclasses.fields(OwnLuOptions)}
        if unknown:
            raise ValueError(f"unknown linear_solver_options {sorted(unknown)}; "
                             f"OwnLuOptions takes {[f.name for f in dataclasses.fields(OwnLuOptions)]}")
        value = OwnLuOptions(**value)
    elif not isinstance(value, OwnLuOptions):  # pyright: ignore[reportUnnecessaryIsInstance]  # untyped callers
        raise TypeError("linear_solver_options must be an OwnLuOptions, a dict or None, "
                        f"not {type(value).__name__}")
    check_own_lu_options(value)
    return value


def check_own_lu_options(opts: OwnLuOptions) -> None:
    """ValueError / TypeError naming the field when a given value is out of its range."""
    for name, value in opts.given().items():
        kind = _OWN_LU_CHECKS[name]
        where = f"linear_solver_options.{name}"
        if kind[0] == "bool":
            if not isinstance(value, (bool, numbers.Integral)) or value not in (0, 1):
                raise TypeError(f"{where} must be a bool, not {value!r}")
        elif kind[0] == "choice":
            if value not in ("clamped", "all"):
                raise ValueError(f"{where} must be 'clamped' or 'all', not {value!r}")
        else:
            # (pyright: bool is a registered Integral at run time, not in typeshed)
            ok = ((isinstance(value, numbers.Integral) and not isinstance(value, bool))  # pyright: ignore[reportUnnecessaryIsInstance]
                  if kind[0] == "int"
                  else (isinstance(value, numbers.Real) and not isinstance(value, bool)  # pyright: ignore[reportUnnecessaryIsInstance]
                        and math.isfinite(value)))
            if not ok:
                expected = "an int" if kind[0] == "int" else "a finite number"
                raise TypeError(f"{where} must be {expected}, not {value!r}")
            lo, hi = kind[1], kind[2]
            if (lo is not None and value < lo) or (hi is not None and value > hi):
                rng = f"[{lo}, {hi}]" if hi is not None else f">= {lo}"
                raise ValueError(f"{where} must be {rng}, not {value!r}")


def own_lu_arguments(opts: OwnLuOptions | None) -> dict[str, Any]:
    """{registry name: value} of the given fields: the report's "argument" origins."""
    if opts is None:
        return {}
    return {f"own_lu.{k}": (bool(v) if _OWN_LU_CHECKS[k][0] == "bool" else v)
            for k, v in opts.given().items()}


# -------------------------------------------------------------- Diagnostics (arguments)
@dataclass
class Diagnostics:
    """The diagnostics that cost something, handed to the batch facades as
    ``diagnostics=`` (and to :func:`set_default_options`). A field left None is not given:
    its ``GPUSIM2GRID_*`` variable decides, else the default (all off). What costs nothing --
    the solvers' launch structure, the low-rank path's counts, the J dump's -- is always
    measured: :meth:`diagnostic_data` on a facade, ``timings.diagnostics``.

    Fields (default):

    - ``count_pivots`` (bool) [False]: count the pivots cuDSS perturbs / the own LU clamps
      into ``timings.cudss_npivots_*`` (a host sync per factorization).
      ``GPUSIM2GRID_COUNT_PIVOTS``.
    - ``profile`` (bool) [False]: wall time and calls of the outer-loop models' parts
      (``'outer/host'``, ``'outer/device'``) and of the low-rank path's phases
      (``'*/low_rank'``, a stream sync per phase). ``GPUSIM2GRID_OC_PROFILE``.
    - ``low_rank_check`` (bool) [False]: every low-rank solve's residual, the worst per lane
      kind (slow). ``GPUSIM2GRID_OWN_LU_LOWRANK_CHECK``.
    - ``dump_j`` (str or path) [none]: a directory every batch solver dumps its Jacobian
      skeleton, orders and values into (files ``h<k>_*``). ``GPUSIM2GRID_DUMP_J``.
    - ``dump_j_max`` (int >= 0) [8]: J values dumped per solver (0: skeletons only).
      ``GPUSIM2GRID_DUMP_J_MAX``.
    """
    count_pivots: bool | None = None
    profile: bool | None = None
    low_rank_check: bool | None = None
    dump_j: str | os.PathLike[str] | None = None
    dump_j_max: int | None = None

    def given(self) -> dict[str, Any]:
        """The fields set here (not None)."""
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)
                if getattr(self, f.name) is not None}


# field -> (kind, lower bound); every field's registry name is "diag.<field>"
_DIAG_CHECKS: dict[str, tuple[Any, ...]] = {"count_pivots": ("bool",), "profile": ("bool",),
                                            "low_rank_check": ("bool",), "dump_j": ("path",),
                                            "dump_j_max": ("int", 0)}


def check_diagnostics(diag: Diagnostics) -> None:
    """ValueError / TypeError naming the field when a given value is not of its kind."""
    for name, value in diag.given().items():
        kind = _DIAG_CHECKS[name][0]
        where = f"diagnostics.{name}"
        if kind == "bool":
            if not isinstance(value, (bool, numbers.Integral)) or value not in (0, 1):
                raise TypeError(f"{where} must be a bool, not {value!r}")
        elif kind == "path":
            if not isinstance(value, (str, os.PathLike)):
                raise TypeError(f"{where} must be a directory (str or path), not {value!r}")
        else:
            if not isinstance(value, numbers.Integral) or isinstance(value, bool):  # pyright: ignore[reportUnnecessaryIsInstance]  # bool is a registered Integral
                raise TypeError(f"{where} must be an int, not {value!r}")
            if value < 0:
                raise ValueError(f"{where} must be >= 0, not {value!r}")


def coerce_diagnostics(value: DiagnosticsArg) -> Diagnostics:
    """None -> an empty Diagnostics; a dict -> Diagnostics(**dict); a Diagnostics is kept as
    it is (the same object: changing a field later takes effect). Checked."""
    if value is None:
        value = Diagnostics()
    elif isinstance(value, Mapping):
        names = [f.name for f in dataclasses.fields(Diagnostics)]
        unknown = set(value) - set(names)
        if unknown:
            raise ValueError(f"unknown diagnostics {sorted(unknown)}; Diagnostics takes {names}")
        value = Diagnostics(**value)
    elif not isinstance(value, Diagnostics):  # pyright: ignore[reportUnnecessaryIsInstance]  # untyped callers
        raise TypeError(f"diagnostics must be a Diagnostics, a dict or None, not {type(value).__name__}")
    check_diagnostics(value)
    return value


def diagnostics_arguments(diag: Diagnostics | None) -> dict[str, Any]:
    """{registry name: value} of the given fields: the report's "argument" origins."""
    if diag is None:
        return {}
    out: dict[str, Any] = {}
    for k, v in diag.given().items():
        kind = _DIAG_CHECKS[k][0]
        out[f"diag.{k}"] = bool(v) if kind == "bool" else (os.fspath(v) if kind == "path" else int(v))
    return out


def resolve_diagnostics_config(diag: Diagnostics | None, environ: Mapping[str, str] | None = None,
                               process_defaults: Mapping[str, Any] | None = None) -> DiagnosticsConfig:
    """The complete ``_gpusim2grid.DiagnosticsConfig`` a run hands its session: every field
    resolved, argument > process default > variable > default. ValueError on a malformed
    variable (naming it)."""
    from ._gpusim2grid import DiagnosticsConfig
    environ = os.environ if environ is None else environ
    process_defaults = process_defaults or {}
    args = diagnostics_arguments(diag)
    cfg = DiagnosticsConfig()
    for name, kind in _DIAG_CHECKS.items():
        key = f"diag.{name}"
        r = resolve(key, environ, args.get(key), process_defaults.get(key))
        if kind[0] == "bool":
            setattr(cfg, name, int(bool(r.value)))
        elif kind[0] == "path":
            setattr(cfg, name, os.fspath(r.value or ""))
        else:
            setattr(cfg, name, int(r.value))
    return cfg


# --------------------------------------------------- the continuous tail (arguments)
@dataclass
class CudssTailOptions:
    """The continuous tail with ``linear_solver='cudss'``, handed to the batch facades as
    ``cudss_tail=`` (or assigned to that attribute; a ``dict`` with these keys is accepted
    too). With ``scheduling='continuous'``, once the queue is empty the batch shrinks to
    the live rows by **whole groups of** ``group_size`` slots: every later round runs on
    those slots only, its linear solve on one more cuDSS handle of ``group_size`` matrices
    cycled over the groups. A field left None takes its default (shown in brackets); there
    is no environment variable. Mutable: read at every run, no new driver.

    - ``enabled`` (bool) [True].
    - ``group_size`` (int >= 1) [15]: matrices of the tail's handle, and the slots the batch
      shrinks by. cuDSS 0.8.0's uniform batch costs over an order of magnitude more from
      16 matrices on.
    - ``nb_groups`` (int >= 0) [None: ``floor((slots / 2) / group_size)``]: the tail starts
      once the live rows fit in this many groups (``slots`` = the batch's, ``min(batch_size,
      rows)``). The default starts it once half the batch is free; below ``2 * group_size``
      slots it is 0: no tail. More groups than the batch holds: as soon as a group is free
      (the report shows the clamped value). :meth:`calibrate_tail_cudss` measures a value
      for a grid on a GPU (never done automatically: a run must not depend on timings).

    Only with ``strategy='direct_refactor_every'``. A moved row's result is its own up to
    rounding. :meth:`effective_options` shows what a run did (``applied``)."""
    enabled: bool | None = None
    group_size: int | None = None
    nb_groups: int | None = None

    def given(self) -> dict[str, Any]:
        """The fields set here (not None)."""
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)
                if getattr(self, f.name) is not None}


@dataclass
class OwnLuTailOptions:
    """The continuous tail with ``linear_solver='own_lu'`` (own LU top included), handed to
    the batch facades as ``own_lu_tail=`` (or assigned to that attribute; a ``dict`` with
    these keys is accepted too). With ``scheduling='continuous'``, once the queue is empty
    the batch shrinks to the live rows and every later round runs on those slots only, its
    linear solve one call on the forward solver's first matrices (no second solver, any
    count). The slot counts it runs on are counted from the start: ``S - f``, ``S - f - k``,
    ``S - f - 2k``, ... while positive, then 1 (``S`` the batch's slots, ``f =
    decrease_start_free_slots``, ``k = decrease_step_size``); a round runs on the smallest
    of them that holds the live rows (``S = 100, f = 1, k = 6``: 99, 93, ..., 9, 3, 1). A
    field left None takes its default (shown in brackets); there is no environment
    variable. Mutable: read at every run, no new driver.

    - ``enabled`` (bool) [True].
    - ``decrease_start_free_slots`` (int >= 1) [1]: the batch starts decreasing once this
      many of its slots are free (a slot only stays free once the queue is empty). 1: as
      soon as the batch is not full.
    - ``decrease_step_size`` (int >= 1) [1]: then it decreases by this many slots at a time
      (each decrease moves the live rows of the slots it drops).

    Only with ``strategy='direct_refactor_every'``. A moved row's result is its own up to
    rounding. :meth:`effective_options` shows what a run did (``applied``)."""
    enabled: bool | None = None
    decrease_start_free_slots: int | None = None
    decrease_step_size: int | None = None

    def given(self) -> dict[str, Any]:
        """The fields set here (not None)."""
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)
                if getattr(self, f.name) is not None}


_TailOptions = CudssTailOptions | OwnLuTailOptions

#: what an argument taking each options class accepts: the class, a dict of its fields, None
OwnLuOptionsArg = OwnLuOptions | Mapping[str, Any] | None
DiagnosticsArg = Diagnostics | Mapping[str, Any] | None
CudssTailArg = CudssTailOptions | Mapping[str, Any] | None
OwnLuTailArg = OwnLuTailOptions | Mapping[str, Any] | None
_TailT = TypeVar("_TailT", CudssTailOptions, OwnLuTailOptions)

# class -> (argument name, registry prefix, {field: (kind, lower bound)})
_TAIL_KINDS: dict[type[_TailOptions], tuple[str, dict[str, tuple[Any, ...]]]] = {
    CudssTailOptions: ("cudss_tail", {"enabled": ("bool",), "group_size": ("int", 1),
                                      "nb_groups": ("int", 0)}),
    OwnLuTailOptions: ("own_lu_tail", {"enabled": ("bool",), "decrease_start_free_slots": ("int", 1),
                                       "decrease_step_size": ("int", 1)}),
}


def check_tail_options(opts: _TailOptions) -> None:
    """ValueError / TypeError naming the field when a given value is out of its range."""
    prefix, checks = _TAIL_KINDS[type(opts)]
    for name, value in opts.given().items():
        kind = checks[name]
        where = f"{prefix}.{name}"
        if kind[0] == "bool":
            if not isinstance(value, (bool, numbers.Integral)) or value not in (0, 1):
                raise TypeError(f"{where} must be a bool, not {value!r}")
        else:
            if not isinstance(value, numbers.Integral) or isinstance(value, bool):  # pyright: ignore[reportUnnecessaryIsInstance]  # bool is a registered Integral
                raise TypeError(f"{where} must be an int, not {value!r}")
            if value < kind[1]:
                raise ValueError(f"{where} must be >= {kind[1]}, not {value!r}")


def _coerce_tail(cls: type[_TailT], value: _TailT | Mapping[str, Any] | None) -> _TailT:
    prefix, _ = _TAIL_KINDS[cls]
    if value is None:
        value = cls()
    elif isinstance(value, Mapping):
        names = [f.name for f in dataclasses.fields(cls)]
        unknown = set(value) - set(names)
        if unknown:
            raise ValueError(f"unknown {prefix} options {sorted(unknown)}; {cls.__name__} takes {names}")
        value = cls(**value)
    elif not isinstance(value, cls):  # pyright: ignore[reportUnnecessaryIsInstance]  # untyped callers
        raise TypeError(f"{prefix} must be a {cls.__name__}, a dict or None, not {type(value).__name__}")
    check_tail_options(value)
    return value


def coerce_cudss_tail(value: CudssTailArg) -> CudssTailOptions:
    """None -> an empty CudssTailOptions (every default); a dict -> CudssTailOptions(**dict);
    a CudssTailOptions is kept as it is (the same object: changing a field later takes
    effect). Checked."""
    return _coerce_tail(CudssTailOptions, value)


def coerce_own_lu_tail(value: OwnLuTailArg) -> OwnLuTailOptions:
    """None -> an empty OwnLuTailOptions (every default); a dict -> OwnLuTailOptions(**dict);
    an OwnLuTailOptions is kept as it is. Checked."""
    return _coerce_tail(OwnLuTailOptions, value)


def tail_arguments(*opts: _TailOptions | None) -> dict[str, Any]:
    """{registry name: value} of the given fields of CudssTailOptions / OwnLuTailOptions
    (None skipped): the report's "argument" origins."""
    out: dict[str, Any] = {}
    for o in opts:
        if o is None:
            continue
        prefix, checks = _TAIL_KINDS[type(o)]
        for k, v in o.given().items():
            out[f"{prefix}.{k}"] = bool(v) if checks[k][0] == "bool" else int(v)
    return out


def resolve_tail_config(cudss_tail: CudssTailOptions | None, own_lu_tail: OwnLuTailOptions | None,
                        process_defaults: Mapping[str, Any] | None = None) -> TailConfig:
    """The complete ``_gpusim2grid.TailConfig`` a run hands its session: both solvers'
    settings, every field resolved (argument > process default > default; nb_groups None
    -> -1, the C++'s "floor((slots / 2) / group_size)")."""
    from ._gpusim2grid import TailConfig
    process_defaults = process_defaults or {}
    args = tail_arguments(cudss_tail, own_lu_tail)
    cfg = TailConfig()
    parts: tuple[tuple[type[_TailOptions], Any], ...] = ((CudssTailOptions, cfg.cudss),
                                                          (OwnLuTailOptions, cfg.own_lu))
    for cls, part in parts:
        prefix, checks = _TAIL_KINDS[cls]
        for name, kind in checks.items():
            key = f"{prefix}.{name}"
            r = resolve(key, {}, args.get(key), process_defaults.get(key))
            if kind[0] == "bool":
                setattr(part, name, int(bool(r.value)))
            else:
                setattr(part, name, -1 if r.value is None else int(r.value))
    return cfg


# ---------------------------------------------------------------------- process defaults
_PD_LOCK = threading.Lock()
# "linear_solver" -> str, "linear_solver_options" -> OwnLuOptions, "async_timers" -> bool,
# "diagnostics" -> Diagnostics, "cudss_tail" -> CudssTailOptions, "own_lu_tail" -> OwnLuTailOptions
_PD: dict[str, Any] = {}
_PD_KEYS: tuple[str, ...] = ("linear_solver", "linear_solver_options", "async_timers", "diagnostics",
                             "cudss_tail", "own_lu_tail")
_PD_DATACLASSES: tuple[type, ...] = (OwnLuOptions, Diagnostics, CudssTailOptions, OwnLuTailOptions)
_LINEAR_SOLVERS: tuple[LinearSolverKindName, ...] = ("cudss", "own_lu")


def _check_pd(linear_solver: LinearSolverKindLike | None, linear_solver_options: OwnLuOptionsArg,
              async_timers: bool | None, diagnostics: DiagnosticsArg = None,
              cudss_tail: CudssTailArg = None, own_lu_tail: OwnLuTailArg = None,
              ) -> tuple[OwnLuOptions | None, Diagnostics | None, CudssTailOptions | None,
                         OwnLuTailOptions | None]:
    """The checked copies (OwnLuOptions, Diagnostics, CudssTailOptions, OwnLuTailOptions) of
    what set_default_options was given."""
    if linear_solver is not None and linear_solver not in _LINEAR_SOLVERS:
        raise ValueError(f"linear_solver must be one of {list(_LINEAR_SOLVERS)}, not {linear_solver!r}")
    if async_timers is not None and not (isinstance(async_timers, (bool, numbers.Integral))  # pyright: ignore[reportUnnecessaryIsInstance]  # untyped callers
                                         and async_timers in (0, 1)):
        raise TypeError(f"async_timers must be a bool, not {async_timers!r}")
    own = (None if linear_solver_options is None
           else dataclasses.replace(coerce_own_lu_options(linear_solver_options)))
    diag = None if diagnostics is None else dataclasses.replace(coerce_diagnostics(diagnostics))
    ct = None if cudss_tail is None else dataclasses.replace(coerce_cudss_tail(cudss_tail))
    ot = None if own_lu_tail is None else dataclasses.replace(coerce_own_lu_tail(own_lu_tail))
    return own, diag, ct, ot


def set_default_options(*, linear_solver: LinearSolverKindLike | None = None,
                        linear_solver_options: OwnLuOptionsArg = None,
                        async_timers: bool | None = None, diagnostics: DiagnosticsArg = None,
                        cudss_tail: CudssTailArg = None, own_lu_tail: OwnLuTailArg = None) -> None:
    """Process-wide defaults of the run options, for every batch facade of this process
    (``ContingencyAnalysisGPU``, ``InjectionSweepGPU``, ``ScenarioSweepGPU``,
    ``BatchPowerFlow``) whose own argument leaves the option unset. They win over the
    ``GPUSIM2GRID_*`` variables and lose to the facade's arguments (origin
    ``"process_default"`` in :meth:`effective_options`). Read at every run, so a change
    reaches facades built before it.

    - ``linear_solver``: ``'cudss'`` or ``'own_lu'``, for facades built with
      ``linear_solver=None`` (the default).
    - ``linear_solver_options``: an :class:`OwnLuOptions` (or dict); merged field by field
      into the current defaults (a field left None keeps the current default), and under
      a facade's own ``linear_solver_options`` field by field too.
    - ``async_timers``: bool, the per-phase timers stop waiting for the GPU (process-wide
      by nature: there is no per-facade argument).
    - ``diagnostics``: a :class:`Diagnostics` (or dict); merged field by field like
      ``linear_solver_options``.
    - ``cudss_tail`` / ``own_lu_tail``: a :class:`CudssTailOptions` /
      :class:`OwnLuTailOptions` (or dict), the continuous tail of each linear solver;
      merged field by field like ``linear_solver_options``.

    An argument left None changes nothing; :func:`reset_default_options` removes them,
    :func:`options` sets them for a ``with`` block only."""
    own, diag, ct, ot = _check_pd(linear_solver, linear_solver_options, async_timers, diagnostics,
                                  cudss_tail, own_lu_tail)
    with _PD_LOCK:
        if linear_solver is not None:
            _PD["linear_solver"] = linear_solver
        if own is not None:
            merged = dataclasses.replace(_PD.get("linear_solver_options") or OwnLuOptions(), **own.given())
            _PD["linear_solver_options"] = merged
        if async_timers is not None:
            _PD["async_timers"] = bool(async_timers)
        if diag is not None:
            _PD["diagnostics"] = dataclasses.replace(_PD.get("diagnostics") or Diagnostics(), **diag.given())
        if ct is not None:
            _PD["cudss_tail"] = dataclasses.replace(_PD.get("cudss_tail") or CudssTailOptions(), **ct.given())
        if ot is not None:
            _PD["own_lu_tail"] = dataclasses.replace(_PD.get("own_lu_tail") or OwnLuTailOptions(),
                                                     **ot.given())


def get_default_options() -> dict[str, Any]:
    """The process defaults that are set (and nothing else), as given to
    :func:`set_default_options` (``linear_solver_options``, ``diagnostics`` and the tails
    copies)."""
    with _PD_LOCK:
        out = dict(_PD)
    for k in ("linear_solver_options", "diagnostics", "cudss_tail", "own_lu_tail"):
        if k in out:
            out[k] = dataclasses.replace(out[k])
    return out


def reset_default_options(*names: str) -> None:
    """Remove the named process defaults (``'linear_solver'``, ``'linear_solver_options'``,
    ``'async_timers'``, ``'diagnostics'``, ``'cudss_tail'``, ``'own_lu_tail'``), or all of
    them when none is named."""
    unknown = set(names) - set(_PD_KEYS)
    if unknown:
        raise ValueError(f"unknown default options {sorted(unknown)}; choose from {list(_PD_KEYS)}")
    with _PD_LOCK:
        for k in (names or _PD_KEYS):
            _PD.pop(k, None)


@contextlib.contextmanager
def options(*, linear_solver: LinearSolverKindLike | None = None,
            linear_solver_options: OwnLuOptionsArg = None,
            async_timers: bool | None = None, diagnostics: DiagnosticsArg = None,
            cudss_tail: CudssTailArg = None, own_lu_tail: OwnLuTailArg = None) -> Generator[None, None, None]:
    """``with gpusim2grid.options(...):`` -- :func:`set_default_options` for the block only:
    the defaults as they were are restored on exit, an exception included. Process-wide
    (not per thread)."""
    _check_pd(linear_solver, linear_solver_options, async_timers, diagnostics, cudss_tail, own_lu_tail)
    with _PD_LOCK:
        saved = {k: (dataclasses.replace(v) if isinstance(v, _PD_DATACLASSES) else v)
                 for k, v in _PD.items()}
    try:
        set_default_options(linear_solver=linear_solver, linear_solver_options=linear_solver_options,
                            async_timers=async_timers, diagnostics=diagnostics,
                            cudss_tail=cudss_tail, own_lu_tail=own_lu_tail)
        yield
    finally:
        with _PD_LOCK:
            _PD.clear()
            _PD.update(saved)


def process_default_values() -> dict[str, Any]:
    """The process defaults as {registry name: value} (what :func:`resolve` takes)."""
    with _PD_LOCK:
        out: dict[str, Any] = {}
        if "linear_solver" in _PD:
            out["linear_solver"] = _PD["linear_solver"]
        if "async_timers" in _PD:
            out["async_timers"] = _PD["async_timers"]
        own = _PD.get("linear_solver_options")
        diag = _PD.get("diagnostics")
        ct, ot = _PD.get("cudss_tail"), _PD.get("own_lu_tail")
    out.update(own_lu_arguments(own))
    out.update(diagnostics_arguments(diag))
    out.update(tail_arguments(ct, ot))
    return out


# --------------------------------------------------------------------------- resolution
@dataclass
class Resolved:
    value: Any
    origin: str
    overridden: list[str] = field(default_factory=list[str])


def resolve(name: str, environ: Mapping[str, str], argument: Any = None,
            process_default: Any = None) -> Resolved:
    """The value of one option and its origin: the first of argument, process default,
    environment variable and built-in default that is set (None = not set). The lower
    origins that were set too are listed in ``overridden``."""
    s = _BY_NAME[name]
    candidates: list[tuple[str, Any, str | None]] = []
    if argument is not None:
        candidates.append(("argument", argument, None))
    if process_default is not None:
        candidates.append(("process_default", process_default, None))
    if s.env and s.env in environ:
        raw = environ[s.env]
        python_resolved = s.group in ("solver", "timing", "diagnostic")
        if not (python_resolved and raw.strip() == ""):      # empty: not set
            label = f"{s.env}={raw}"
            try:
                value = s.parse(raw) if s.parse else raw
            except ValueError as e:
                if not candidates:       # the variable is the value used: a malformed one is refused
                    raise ValueError(f"{s.env}={raw!r}: {e}") from None
                # overridden, so never used: listed, not refused
                value, label = None, f"{label} (malformed, ignored: {e})"
            candidates.append(("env_var", value, label))
    if not candidates:
        return Resolved(s.default_value(), "default")
    origin, value, _ = candidates[0]
    overridden = [(f"env_var {label}" if o == "env_var" else f"{o} {_fmt(v)}")
                  for o, v, label in candidates[1:]]
    return Resolved(value, origin, overridden)


def resolve_own_lu_config(opts: OwnLuOptions | None, environ: Mapping[str, str] | None = None,
                          process_defaults: Mapping[str, Any] | None = None) -> OwnLuConfig:
    """The complete ``_gpusim2grid.OwnLuConfig`` a run hands its session: every field
    resolved, argument > process default > variable > default. ValueError on a malformed
    variable (naming it) or an out-of-range value."""
    from ._gpusim2grid import OwnLuConfig
    environ = os.environ if environ is None else environ
    process_defaults = process_defaults or {}
    args = own_lu_arguments(opts)
    cfg = OwnLuConfig()
    for name in _OWN_LU_CHECKS:
        key = f"own_lu.{name}"
        r = resolve(key, environ, args.get(key), process_defaults.get(key))
        kind = _OWN_LU_CHECKS[name][0]
        if name == "refine":
            cfg.refine_all = 1 if r.value == "all" else 0
        elif kind == "bool":
            setattr(cfg, name, int(bool(r.value)))
        elif kind == "int":
            setattr(cfg, name, int(r.value))
        else:
            setattr(cfg, name, float(r.value))
    return cfg


# ------------------------------------------------------------------------------- report
def _fmt(v: Any) -> str:
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        return f"{v:g}"
    if v is None:
        return "-"
    return str(v)


@dataclass
class OptionEntry:
    """One row of :class:`OptionsReport`."""
    name: str
    value: str
    origin: str
    env_name: str = ""
    applied: str = "-"
    note: str = ""
    overridden: list[str] = field(default_factory=list[str])

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "value": self.value, "origin": self.origin,
                "env_name": self.env_name, "applied": self.applied, "note": self.note,
                "overridden": list(self.overridden)}


class OptionsReport:
    """The options a run used: per option the requested value, its origin
    (``"argument"`` / ``"process_default"`` / ``"env_var"`` / ``"default"``), what the
    solver applied (``"-"``: no read-back, or the path did not run), a note; and
    ``warnings`` (unknown or ineffective ``GPUSIM2GRID_*`` variables). ``str()`` is a
    table; ``report["own_lu.top"]`` an entry; :meth:`to_list` plain dicts (what
    ``timings.to_dict()["options"]`` holds)."""

    def __init__(self, entries: Iterable[OptionEntry], warnings: Iterable[str] = ()) -> None:
        self.entries: list[OptionEntry] = list(entries)
        self.warnings: list[str] = list(warnings)

    def __getitem__(self, name: str) -> OptionEntry:
        for e in self.entries:
            if e.name == name:
                return e
        raise KeyError(name)

    def __contains__(self, name: str) -> bool:
        return any(e.name == name for e in self.entries)

    def __iter__(self) -> Iterator[OptionEntry]:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def to_list(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self.entries]

    def to_records(self) -> list[OptionRecord]:
        """The entries as ``_gpusim2grid.OptionRecord`` (what the session stores in its
        timings)."""
        from ._gpusim2grid import OptionRecord
        out: list[OptionRecord] = []
        for e in self.entries:
            r = OptionRecord()
            r.name, r.value, r.origin, r.env_name = e.name, e.value, e.origin, e.env_name
            r.applied, r.note, r.overridden = e.applied, e.note, list(e.overridden)
            out.append(r)
        return out

    @classmethod
    def from_timings(cls, timings: BatchTimings) -> OptionsReport:
        """The report a run stored in its ``BatchTimings``."""
        entries = [OptionEntry(r.name, r.value, r.origin, r.env_name, r.applied, r.note,
                               list(r.overridden)) for r in timings.options]
        return cls(entries, list(timings.options_warnings))

    def __str__(self) -> str:
        head = ("option", "value", "origin", "applied", "note")
        rows: list[tuple[str, str, str, str, str]] = []
        for e in self.entries:
            note = e.note
            if e.overridden:
                note = (note + "; " if note else "") + "overrides " + ", ".join(e.overridden)
            rows.append((e.name, e.value, e.origin, e.applied, note))
        widths = [max(len(head[i]), *(len(r[i]) for r in rows)) if rows else len(head[i])
                  for i in range(4)]
        def fmt(r: tuple[str, ...]) -> str:
            return "  ".join(c.ljust(w) for c, w in zip(r[:4], widths, strict=False)) + "  " + r[4]

        lines = [fmt(head).rstrip()] + [fmt(r).rstrip() for r in rows]
        if self.warnings:
            lines.append("warnings:")
            lines += [f"  {w}" for w in self.warnings]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"<OptionsReport: {len(self.entries)} options, {len(self.warnings)} warnings>\n{self}"


class DiagnosticsReport:
    """What a run measured about itself (``timings.diagnostics``), as data: per entry who
    measured it (``source``: ``'forward/own_lu'``, ``'forward/top_lu'``,
    ``'forward/low_rank'``, ``'tail/...'``, ``'adjoint/...'``, ``'outer/host'``,
    ``'outer/device'``), what (``name``), the ``value`` in ``unit`` (``''``: a count), and
    the calls behind a time or a maximum (``count``, -1: not applicable).

    The solvers' launch structure and the low-rank path's counts are always there; times
    need ``Diagnostics(profile=True)``, the low-rank residuals ``low_rank_check=True``.
    Counters are the run's (the adjoint's: those of the backward passes since the previous
    run). ``report["forward/low_rank", "candidates"]`` a value; :meth:`get` with a default;
    :meth:`to_dict` ``{source: {name: value}}``; :meth:`to_list` plain dicts (what
    ``timings.to_dict()["diagnostics"]`` holds); ``str()`` a table."""

    def __init__(self, entries: Iterable[dict[str, Any] | DiagnosticEntry] = ()) -> None:
        self.entries: list[dict[str, Any]] = [e if isinstance(e, dict) else
                        {"source": e.source, "name": e.name, "value": e.value, "count": e.count,
                         "unit": e.unit}
                        for e in entries]

    @classmethod
    def from_timings(cls, timings: BatchTimings) -> DiagnosticsReport:
        """The diagnostics a run stored in its ``BatchTimings``."""
        return cls(timings.diagnostics)

    def __getitem__(self, key: tuple[str, str]) -> Any:
        source, name = key
        for e in self.entries:
            if e["source"] == source and e["name"] == name:
                return e["value"]
        raise KeyError(key)

    def get(self, source: str, name: str, default: Any = None) -> Any:
        try:
            return self[source, name]
        except KeyError:
            return default

    def __contains__(self, key: tuple[str, str]) -> bool:
        return self.get(*key, default=None) is not None

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def sources(self) -> list[str]:
        """The sources present, in order."""
        out: list[str] = []
        for e in self.entries:
            if e["source"] not in out:
                out.append(e["source"])
        return out

    def select(self, source: str) -> DiagnosticsReport:
        """The entries of one source, or of every source under it (``'forward'``)."""
        return DiagnosticsReport([e for e in self.entries
                                  if e["source"] == source or e["source"].startswith(source + "/")])

    def to_dict(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for e in self.entries:
            out.setdefault(e["source"], {})[e["name"]] = e["value"]
        return out

    def to_list(self) -> list[dict[str, Any]]:
        return [dict(e) for e in self.entries]

    def __str__(self) -> str:
        if not self.entries:
            return "(no diagnostics)"
        lines: list[str] = []
        for src in self.sources():
            lines.append(src)
            rows: list[tuple[str, str, str]] = []
            for e in self.entries:
                if e["source"] != src:
                    continue
                v = e["value"]
                val = (f"{v:.3f}" if e["unit"] == "ms" else
                       (f"{int(v)}" if float(v).is_integer() and abs(v) < 1e15 else f"{v:.3g}"))
                if e["unit"]:
                    val += " " + e["unit"]
                extra = ""
                if e["count"] >= 0:
                    extra = f"({e['count']} calls)" if e["unit"] == "ms" else f"(of {e['count']})"
                rows.append((e["name"], val, extra))
            w0 = max(len(r[0]) for r in rows)
            w1 = max(len(r[1]) for r in rows)
            lines += [f"  {r[0].ljust(w0)}  {r[1].rjust(w1)}  {r[2]}".rstrip() for r in rows]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"<DiagnosticsReport: {len(self.entries)} entries>\n{self}"


@dataclass
class RunContext:
    """What a report needs to know of the session besides the options themselves."""
    linear_solver: Resolved
    applied: LinearSolverApplied | None = None
    reordering_alg: str | None = None   # the ReorderingAlg enum's name
    arguments: Mapping[str, Any] = field(default_factory=dict[str, Any])
    process_defaults: Mapping[str, Any] = field(default_factory=dict[str, Any])
    async_timers: bool | None = None    # what the timers run with (get_async_timers), None: unknown
    tail_applied: TailApplied | None = None


def _applied_text(name: str, ap: LinearSolverApplied) -> tuple[str, str]:
    """(applied, note) of one solver option, from LinearSolverApplied."""
    if name == "linear_solver":
        return ap.solver, ""
    if ap.solver != "own_lu":
        return "-", "linear_solver is not 'own_lu'"
    if name == "own_lu.top":
        return _fmt(ap.top), ""
    if name == "own_lu.pivot_eps":
        return _fmt(ap.pivot_eps), ""
    if name == "own_lu.refine":
        return ("all" if ap.refine_all else "clamped"), ""
    if name == "own_lu.plan_cache":
        return _fmt(ap.plan_cache), ""
    if name == "own_lu.fuse":
        return (_fmt(ap.fuse), "") if not ap.top else ("-", "BatchedLu only: own_lu.top is on")
    top_fields = {"own_lu.top_block": "top_block", "own_lu.top_block_large": "top_block_large",
                  "own_lu.top_large_until": "top_large_until", "own_lu.top_fuse_until": "top_fuse_until",
                  "own_lu.pdl": "pdl"}
    if name in top_fields:
        if not ap.top:
            return "-", "own_lu.top is off"
        return _fmt(getattr(ap, top_fields[name])), ""
    if name == "own_lu.low_rank":
        if not ap.low_rank_requested:
            return "False", ""
        if not ap.top:
            return "False", "needs own_lu.top"
        if not ap.low_rank_armed:
            return "False", ap.low_rank_reason
        if ap.low_rank_factorizations > 0:
            return "True", (f"{ap.low_rank_matrices_taken} of {ap.low_rank_matrices_seen} matrices took the "
                            f"path over {ap.low_rank_factorizations} factorizations")
        return "True", ""
    lr_fields = {"own_lu.low_rank_max_rows": "low_rank_max_rows",
                 "own_lu.low_rank_max_rhs_rows": "low_rank_max_rhs_rows",
                 "own_lu.low_rank_min_matrices": "low_rank_min_matrices",
                 "own_lu.low_rank_max_mb": "low_rank_max_mb"}
    if name in lr_fields:
        if not (ap.top and (ap.low_rank_armed or ap.low_rank_factorizations > 0)):
            return "-", "path off"
        return _fmt(getattr(ap, lr_fields[name])), ""
    return "-", ""


def _tail_applied_text(name: str, ta: TailApplied) -> tuple[str, str]:
    """(applied, note) of one tail option, from TailApplied (valid)."""
    prefix = name.split(".", 1)[0]
    mine = "cudss" if prefix == "cudss_tail" else "own_lu"
    if ta.solver != mine:
        return "-", f"linear_solver is not '{mine}'"
    if name.endswith(".enabled"):
        if not ta.on:
            return "False", ta.reason
        if ta.entered_slots > 0:
            return "True", (f"started with {ta.entered_live} live rows on {ta.entered_slots} of "
                            f"{ta.n_slots} slots, down to {ta.last_slots}, {ta.rounds} rounds")
        return "True", "never started: no slot was freed before the last rows left"
    if not ta.on:
        return "-", "tail off"
    field_name = name.split(".", 1)[1]
    return _fmt(int(getattr(ta, field_name))), ""


def _no_effect(name: str, values: Mapping[str, Any], ctx: RunContext) -> str | None:
    """Why a set option has no effect on this run (None: it may have one). Only for the
    dependencies the report can see."""
    own = values.get("linear_solver") == "own_lu"
    top = bool(values.get("own_lu.top"))
    lr = bool(values.get("own_lu.low_rank"))
    if (name.startswith("own_lu.") or name.startswith("own_lu_tail.") or name == "diag.low_rank_check") \
            and not own:
        return "linear_solver is not 'own_lu'"
    if name.startswith("cudss_tail.") and own:
        return "linear_solver is not 'cudss'"
    if name.startswith(("cudss_tail.", "own_lu_tail.")) and not name.endswith(".enabled"):
        prefix = name.split(".", 1)[0]
        if values.get(f"{prefix}.enabled") is False:
            return f"{prefix}.enabled is False"
    if name == "own_lu.fuse" and top:
        return "BatchedLu only: own_lu.top is on"
    if (name.startswith("own_lu.top_") or name in ("own_lu.pdl", "own_lu.low_rank")) and not top:
        return "own_lu.top is off"
    if (name.startswith("own_lu.low_rank_") or name == "diag.low_rank_check") and not top:
        return "own_lu.top is off"
    if (name.startswith("own_lu.low_rank_") or name == "diag.low_rank_check") and not lr:
        return "own_lu.low_rank is off"
    if name == "diag.dump_j_max" and not values.get("diag.dump_j"):
        return "diag.dump_j is not set"
    if (name == "check.nd_no_postmove" and ctx.reordering_alg is not None
            and ctx.reordering_alg != "Ls2gConstrainedNd"):
        return "reordering_alg is not 'ls2g_constrained_nd'"
    return None


def build_report(ctx: RunContext, environ: Mapping[str, str] | None = None) -> OptionsReport:
    """The report of a run (or of the next one, ``ctx.applied`` None or not valid)."""
    environ = os.environ if environ is None else environ
    resolved: dict[str, Resolved] = {"linear_solver": ctx.linear_solver}
    invalid: dict[str, str] = {}
    for s in REGISTRY:
        if s.group == "build" or s.name == "linear_solver":
            continue
        try:
            resolved[s.name] = resolve(s.name, environ, ctx.arguments.get(s.name),
                                       ctx.process_defaults.get(s.name))
        except ValueError as e:      # a malformed variable: the next run refuses it
            resolved[s.name] = Resolved(s.default_value(), "env_var")
            invalid[s.name] = str(e)
    values = {k: r.value for k, r in resolved.items()}
    ap = ctx.applied if (ctx.applied is not None and getattr(ctx.applied, "valid", False)) else None
    ta = (ctx.tail_applied if (ctx.tail_applied is not None and getattr(ctx.tail_applied, "valid", False))
          else None)

    entries: list[OptionEntry] = []
    warnings: list[str] = []
    for s in REGISTRY:
        if s.group == "build":
            continue
        r = resolved[s.name]
        if s.group in ("diagnostic", "check") and r.origin == "default":
            continue
        e = OptionEntry(s.name, "None" if (s.group == "tail" and r.value is None) else _fmt(r.value),
                        r.origin, s.env or "", "-", "", list(r.overridden))
        if s.name in invalid:
            e.value, e.note = "invalid", invalid[s.name]
            if s.name.startswith("own_lu.") and values.get("linear_solver") != "own_lu":
                # a cuDSS run reads no own LU variable
                warnings.append(f"{invalid[s.name]} (ignored: linear_solver is not 'own_lu')")
            else:
                warnings.append(f"{invalid[s.name]} (a run refuses it)")
            entries.append(e)
            continue
        if s.group == "solver":
            if ap is not None:
                e.applied, e.note = _applied_text(s.name, ap)
                if (not e.note and e.applied not in ("-", e.value)):
                    e.note = "applied differs from the requested value"
            elif ctx.applied is not None:
                e.note = "not run yet"
        if s.group == "tail":
            if ta is not None:
                e.applied, e.note = _tail_applied_text(s.name, ta)
            elif ctx.tail_applied is not None:
                e.note = "not run yet"
        if s.group == "timing" and ctx.async_timers is not None:
            e.applied = _fmt(bool(ctx.async_timers))
        if s.group == "check":
            e.note = e.note or "developer check mode"
        if r.origin != "default":
            why = _no_effect(s.name, values, ctx)
            if why is not None:
                if not e.note:
                    e.note = f"no effect: {why}"
                if r.origin == "env_var":
                    warnings.append(f"{s.env} is set but has no effect: {why}")
                elif r.origin == "argument" and s.name.startswith("own_lu."):
                    warnings.append(f"linear_solver_options.{s.name[len('own_lu.'):]} is given but has no "
                                    f"effect: {why}")
                elif r.origin == "argument" and s.name.startswith("diag."):
                    warnings.append(f"diagnostics.{s.name[len('diag.'):]} is given but has no effect: {why}")
                elif r.origin == "argument" and s.group == "tail":
                    warnings.append(f"{s.name} is given but has no effect: {why}")
        if r.origin == "env_var" and not e.note:
            e.note = f"{s.env}={environ[cast(str, s.env)]}"   # origin env_var: s.env is set
        for o in r.overridden:
            if o.startswith("env_var ") and "(malformed, ignored" in o:
                warnings.append(f"{o[len('env_var '):]}: overridden by the {r.origin.replace('_', ' ')}")
        entries.append(e)

    known = known_env_names()
    for k in sorted(environ):
        if k in RETIRED_ENV:
            warnings.append(f"{k} no longer does anything: {RETIRED_ENV[k]}")
        elif k.startswith("GPUSIM2GRID_") and k not in known:
            close = difflib.get_close_matches(k, sorted(set(_BY_ENV)), n=1, cutoff=0.85)
            hint = f" (did you mean {close[0]}?)" if close else ""
            warnings.append(f"{k} is set but is not a gpusim2grid variable{hint}")
    return OptionsReport(entries, warnings)
