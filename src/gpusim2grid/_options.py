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

This module is the one resolver of the solver options (``own_lu.*``) and of
``async_timers``: the engines hand the session a complete ``OwnLuConfig`` and set the timers'
mode before every run, and the C++ reads none of these variables. Their values are parsed
strictly (:func:`_strict_bool`, the ranges of :data:`_OWN_LU_CHECKS`): a malformed one is a
``ValueError`` naming the variable, and an empty one counts as not set. The diagnostics and
check modes are still read by the C++ itself: their parsers mirror its rules (``atoi``, the
flag tests), and they are only reported.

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
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

ORIGINS = ("argument", "process_default", "env_var", "default")

# Groups: what an option is for (docs/dev_notes/run_options.md, "Who needs which variable").
# The report always lists the "solver" and "timing" options; it lists a "diagnostic" or
# "check" option only when something set it. "build" variables are known (no "unknown
# variable" warning) but never reported: they act at pip install / import time.
GROUPS = ("solver", "timing", "diagnostic", "check", "build")


# ---------------------------------------------------------------- parsers (the C++ rules)
_INT = re.compile(r"\s*([+-]?\d+)")
_FLOAT = re.compile(r"\s*([+-]?(?:\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|inf(?:inity)?|nan))",
                    re.IGNORECASE)


def _c_atoi(s: str) -> int:
    """C's ``atoi``: leading spaces, a sign, digits up to the first other character; 0 when
    there are none."""
    m = _INT.match(s)
    return int(m.group(1)) if m else 0


def _c_atof(s: str) -> float:
    """C's ``atof`` (``strtod``): the longest numeric prefix, 0.0 when there is none."""
    m = _FLOAT.match(s)
    return float(m.group(1)) if m else 0.0


def _flag(s: str) -> bool:
    """``e && *e && *e != '0'``: set, non-empty, not starting with '0'."""
    return s != "" and s[0] != "0"


def _flag_default_on(s: str) -> bool:
    """``!(e && e[0] == '0')``: on unless it starts with '0'."""
    return not (s != "" and s[0] == "0")


def _set(s: str) -> bool:
    """Only whether the variable exists (any value, the empty one included)."""
    return True


def _cudss_flag(s: str) -> bool:
    """``cudss_env_flag``: anything but "", "0", "false", "False", "FALSE"."""
    return s not in ("", "0", "false", "False", "FALSE")


def _path(s: str) -> str:
    return s


_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")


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
    def parse(s: str):
        kind = _OWN_LU_CHECKS[field_name][0]
        v = s.strip()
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
            check_own_lu_options(OwnLuOptions(**{field_name: value}))
        except (TypeError, ValueError) as e:
            msg = str(e)   # "linear_solver_options.<field> must ...": keep what follows the field
            raise ValueError("must " + msg.split(" must ", 1)[1] if " must " in msg else msg) from None
        return value
    return parse


def _pivot_eps_default() -> float:
    from ._gpusim2grid import is_fp32
    return 1e-5 if is_fp32 else 1e-12


# ------------------------------------------------------------------------ the registry
@dataclass(frozen=True)
class OptionSpec:
    """One runtime option. ``default`` may be a callable (evaluated when a report is
    built: the pivot clamp depends on the build's precision)."""
    name: str
    env: Optional[str]
    group: str
    default: Any
    parse: Optional[Callable[[str], Any]] = None
    doc: str = ""

    def default_value(self):
        return self.default() if callable(self.default) else self.default


def _spec(name, env, group, default, parse=None, doc=""):
    return OptionSpec(name, env, group, default, parse, doc)


REGISTRY: tuple[OptionSpec, ...] = (
    # --- linear solver
    _spec("linear_solver", None, "solver", "cudss", None,
          "who factorizes and solves the batch Jacobians"),
    _spec("own_lu.top", "GPUSIM2GRID_OWN_LU_TOP", "solver", False, _own_lu_env("top"),
          "own LU top: the last elimination levels factored in shared memory (prototype)"),
    _spec("own_lu.top_block", "GPUSIM2GRID_TOP_LU_M", "solver", 0, _own_lu_env("top_block"),
          "largest trailing block, 0 = as large as shared memory holds"),
    _spec("own_lu.top_block_large", "GPUSIM2GRID_TOP_LU_M_LARGE", "solver", 104, _own_lu_env("top_block_large"),
          "trailing block above top_large_until active matrices"),
    _spec("own_lu.top_large_until", "GPUSIM2GRID_TOP_LU_NB", "solver", 768, _own_lu_env("top_large_until"),
          "up to this many active matrices the large trailing block"),
    _spec("own_lu.top_fuse_until", "GPUSIM2GRID_TOP_LU_FUSE_NB", "solver", 0, _own_lu_env("top_fuse_until"),
          "narrow solve levels fused up to this many active matrices"),
    _spec("own_lu.pdl", "GPUSIM2GRID_TOP_LU_PDL", "solver", True, _own_lu_env("pdl"),
          "programmatic dependent launch"),
    _spec("own_lu.low_rank", "GPUSIM2GRID_OWN_LU_LOWRANK", "solver", False, _own_lu_env("low_rank"),
          "a row's first Newton iteration by a low-rank update (prototype, FP64, needs own_lu.top)"),
    _spec("own_lu.low_rank_max_rows", "GPUSIM2GRID_OWN_LU_LOWRANK_K", "solver", 12, _own_lu_env("low_rank_max_rows"),
          "most rows a matrix may differ from the reference by"),
    _spec("own_lu.low_rank_max_rhs_rows", "GPUSIM2GRID_OWN_LU_LOWRANK_KF", "solver", 8, _own_lu_env("low_rank_max_rhs_rows"),
          "up to this many right-hand-side rows off the reference's, no solve"),
    _spec("own_lu.low_rank_min_matrices", "GPUSIM2GRID_OWN_LU_LOWRANK_MIN", "solver", 32, _own_lu_env("low_rank_min_matrices"),
          "fewest matrices that must fit for the path to be taken"),
    _spec("own_lu.low_rank_max_mb", "GPUSIM2GRID_OWN_LU_LOWRANK_MAX_MB", "solver", 4096.0, _own_lu_env("low_rank_max_mb"),
          "the path stays off when the reference's inverse is larger"),
    _spec("own_lu.pivot_eps", "GPUSIM2GRID_OWN_LU_EPS", "solver", _pivot_eps_default, _own_lu_env("pivot_eps"),
          "relative pivot clamp"),
    _spec("own_lu.refine", "GPUSIM2GRID_OWN_LU_IR", "solver", "clamped", _own_lu_env("refine"),
          "what ir_n_steps refines: 'clamped' or 'all' matrices"),
    _spec("own_lu.fuse", "GPUSIM2GRID_OWN_LU_FUSE", "solver", True, _own_lu_env("fuse"),
          "BatchedLu: narrow solve levels fused"),
    _spec("own_lu.plan_cache", "GPUSIM2GRID_OWN_LU_PLAN_CACHE", "solver", True, _own_lu_env("plan_cache"),
          "symbolic plans kept process-wide"),
    # --- timing
    _spec("async_timers", "GPUSIM2GRID_ASYNC_TIMERS", "timing", False, lambda s: _strict_bool(s),
          "the per-phase timers stop waiting for the GPU (process-wide)"),
    # --- diagnostics
    _spec("diag.count_pivots", "GPUSIM2GRID_COUNT_PIVOTS", "diagnostic", False, _cudss_flag,
          "pivots perturbed / clamped counted into timings.cudss_npivots_*"),
    _spec("diag.own_lu_stats", "GPUSIM2GRID_OWN_LU_STATS", "diagnostic", False, _flag,
          "BatchedLu prints its launch widths"),
    _spec("diag.top_lu_stats", "GPUSIM2GRID_TOP_LU_STATS", "diagnostic", False, _flag,
          "own LU top prints its launches"),
    _spec("diag.low_rank_stats", "GPUSIM2GRID_OWN_LU_LOWRANK_STATS", "diagnostic", False, _flag,
          "the low-rank path prints its counts and phase times"),
    _spec("diag.low_rank_check", "GPUSIM2GRID_OWN_LU_LOWRANK_CHECK", "diagnostic", False, _set,
          "with diag.low_rank_stats: prints the worst residuals"),
    _spec("diag.outer_profile", "GPUSIM2GRID_OC_PROFILE", "diagnostic", False, _flag,
          "the outer-loop model's profile on stderr"),
    _spec("diag.dump_j", "GPUSIM2GRID_DUMP_J", "diagnostic", "", _path,
          "directory the batch solvers dump J into"),
    _spec("diag.dump_j_max", "GPUSIM2GRID_DUMP_J_MAX", "diagnostic", 8, _c_atoi,
          "factorizations dumped per solver"),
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

_BY_NAME = {s.name: s for s in REGISTRY}
_BY_ENV = {s.env: s for s in REGISTRY if s.env}


def spec(name: str) -> OptionSpec:
    return _BY_NAME[name]


def known_env_names() -> set:
    return set(_BY_ENV)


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
    top: Optional[bool] = None
    top_block: Optional[int] = None
    top_block_large: Optional[int] = None
    top_large_until: Optional[int] = None
    top_fuse_until: Optional[int] = None
    pdl: Optional[bool] = None
    low_rank: Optional[bool] = None
    low_rank_max_rows: Optional[int] = None
    low_rank_max_rhs_rows: Optional[int] = None
    low_rank_min_matrices: Optional[int] = None
    low_rank_max_mb: Optional[float] = None
    pivot_eps: Optional[float] = None
    refine: Optional[str] = None
    fuse: Optional[bool] = None
    plan_cache: Optional[bool] = None

    def given(self) -> dict:
        """The fields set here (not None)."""
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)
                if getattr(self, f.name) is not None}


# field -> (kind, lower bound, upper bound); every field's registry name is "own_lu.<field>"
_OWN_LU_CHECKS = {
    "top": ("bool",), "pdl": ("bool",), "low_rank": ("bool",), "fuse": ("bool",), "plan_cache": ("bool",),
    "top_block": ("int", 0, None), "top_block_large": ("int", 0, None), "top_large_until": ("int", 0, None),
    "top_fuse_until": ("int", 0, None), "low_rank_max_rows": ("int", 1, 16),
    "low_rank_max_rhs_rows": ("int", 0, 16), "low_rank_min_matrices": ("int", 1, None),
    "low_rank_max_mb": ("float", 0.0, None), "pivot_eps": ("float", 0.0, None), "refine": ("choice",),
}


def coerce_own_lu_options(value) -> OwnLuOptions:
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
    elif not isinstance(value, OwnLuOptions):
        raise TypeError(f"linear_solver_options must be an OwnLuOptions, a dict or None, not {type(value).__name__}")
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
            ok = (isinstance(value, numbers.Integral) and not isinstance(value, bool)) if kind[0] == "int" \
                else (isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value))
            if not ok:
                raise TypeError(f"{where} must be {'an int' if kind[0] == 'int' else 'a finite number'}, not {value!r}")
            lo, hi = kind[1], kind[2]
            if (lo is not None and value < lo) or (hi is not None and value > hi):
                rng = f"[{lo}, {hi}]" if hi is not None else f">= {lo}"
                raise ValueError(f"{where} must be {rng}, not {value!r}")


def own_lu_arguments(opts: Optional[OwnLuOptions]) -> dict:
    """{registry name: value} of the given fields: the report's "argument" origins."""
    if opts is None:
        return {}
    return {f"own_lu.{k}": (bool(v) if _OWN_LU_CHECKS[k][0] == "bool" else v) for k, v in opts.given().items()}


# ---------------------------------------------------------------------- process defaults
_PD_LOCK = threading.Lock()
_PD: dict = {}            # "linear_solver" -> str, "linear_solver_options" -> OwnLuOptions, "async_timers" -> bool
_PD_KEYS = ("linear_solver", "linear_solver_options", "async_timers")
_LINEAR_SOLVERS = ("cudss", "own_lu")


def _check_pd(linear_solver, linear_solver_options, async_timers):
    if linear_solver is not None and linear_solver not in _LINEAR_SOLVERS:
        raise ValueError(f"linear_solver must be one of {list(_LINEAR_SOLVERS)}, not {linear_solver!r}")
    if async_timers is not None and not (isinstance(async_timers, (bool, numbers.Integral))
                                         and async_timers in (0, 1)):
        raise TypeError(f"async_timers must be a bool, not {async_timers!r}")
    return None if linear_solver_options is None else dataclasses.replace(coerce_own_lu_options(linear_solver_options))


def set_default_options(*, linear_solver=None, linear_solver_options=None, async_timers=None):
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

    An argument left None changes nothing; :func:`reset_default_options` removes them,
    :func:`options` sets them for a ``with`` block only."""
    own = _check_pd(linear_solver, linear_solver_options, async_timers)
    with _PD_LOCK:
        if linear_solver is not None:
            _PD["linear_solver"] = linear_solver
        if own is not None:
            merged = dataclasses.replace(_PD.get("linear_solver_options") or OwnLuOptions(), **own.given())
            _PD["linear_solver_options"] = merged
        if async_timers is not None:
            _PD["async_timers"] = bool(async_timers)


def get_default_options() -> dict:
    """The process defaults that are set (and nothing else), as given to
    :func:`set_default_options` (``linear_solver_options`` a copy)."""
    with _PD_LOCK:
        out = dict(_PD)
    if "linear_solver_options" in out:
        out["linear_solver_options"] = dataclasses.replace(out["linear_solver_options"])
    return out


def reset_default_options(*names):
    """Remove the named process defaults (``'linear_solver'``, ``'linear_solver_options'``,
    ``'async_timers'``), or all of them when none is named."""
    unknown = set(names) - set(_PD_KEYS)
    if unknown:
        raise ValueError(f"unknown default options {sorted(unknown)}; choose from {list(_PD_KEYS)}")
    with _PD_LOCK:
        for k in (names or _PD_KEYS):
            _PD.pop(k, None)


@contextlib.contextmanager
def options(*, linear_solver=None, linear_solver_options=None, async_timers=None):
    """``with gpusim2grid.options(...):`` -- :func:`set_default_options` for the block only:
    the defaults as they were are restored on exit, an exception included. Process-wide
    (not per thread)."""
    _check_pd(linear_solver, linear_solver_options, async_timers)
    with _PD_LOCK:
        saved = {k: (dataclasses.replace(v) if isinstance(v, OwnLuOptions) else v) for k, v in _PD.items()}
    try:
        set_default_options(linear_solver=linear_solver, linear_solver_options=linear_solver_options,
                            async_timers=async_timers)
        yield
    finally:
        with _PD_LOCK:
            _PD.clear()
            _PD.update(saved)


def process_default_values() -> dict:
    """The process defaults as {registry name: value} (what :func:`resolve` takes)."""
    with _PD_LOCK:
        out = {}
        if "linear_solver" in _PD:
            out["linear_solver"] = _PD["linear_solver"]
        if "async_timers" in _PD:
            out["async_timers"] = _PD["async_timers"]
        own = _PD.get("linear_solver_options")
    out.update(own_lu_arguments(own))
    return out


# --------------------------------------------------------------------------- resolution
@dataclass
class Resolved:
    value: Any
    origin: str
    overridden: list = field(default_factory=list)


def resolve(name: str, environ: Mapping[str, str], argument: Any = None,
            process_default: Any = None) -> Resolved:
    """The value of one option and its origin: the first of argument, process default,
    environment variable and built-in default that is set (None = not set). The lower
    origins that were set too are listed in ``overridden``."""
    s = _BY_NAME[name]
    candidates = []
    if argument is not None:
        candidates.append(("argument", argument, None))
    if process_default is not None:
        candidates.append(("process_default", process_default, None))
    if s.env and s.env in environ:
        raw = environ[s.env]
        python_resolved = s.group in ("solver", "timing")
        if not (python_resolved and raw.strip() == ""):      # empty: not set
            try:
                value = s.parse(raw) if s.parse else raw
            except ValueError as e:
                raise ValueError(f"{s.env}={raw!r}: {e}") from None
            candidates.append(("env_var", value, f"{s.env}={raw}"))
    if not candidates:
        return Resolved(s.default_value(), "default")
    origin, value, _ = candidates[0]
    overridden = [(f"env_var {label}" if o == "env_var" else f"{o} {_fmt(v)}")
                  for o, v, label in candidates[1:]]
    return Resolved(value, origin, overridden)


def resolve_own_lu_config(opts: Optional[OwnLuOptions], environ: Optional[Mapping[str, str]] = None,
                          process_defaults: Optional[Mapping[str, Any]] = None):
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
def _fmt(v) -> str:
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
    overridden: list = field(default_factory=list)

    def to_dict(self) -> dict:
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

    def __init__(self, entries, warnings=()):
        self.entries = list(entries)
        self.warnings = list(warnings)

    def __getitem__(self, name: str) -> OptionEntry:
        for e in self.entries:
            if e.name == name:
                return e
        raise KeyError(name)

    def __contains__(self, name: str) -> bool:
        return any(e.name == name for e in self.entries)

    def __iter__(self):
        return iter(self.entries)

    def __len__(self):
        return len(self.entries)

    def to_list(self) -> list:
        return [e.to_dict() for e in self.entries]

    def to_records(self):
        """The entries as ``_gpusim2grid.OptionRecord`` (what the session stores in its
        timings)."""
        from ._gpusim2grid import OptionRecord
        out = []
        for e in self.entries:
            r = OptionRecord()
            r.name, r.value, r.origin, r.env_name = e.name, e.value, e.origin, e.env_name
            r.applied, r.note, r.overridden = e.applied, e.note, list(e.overridden)
            out.append(r)
        return out

    @classmethod
    def from_timings(cls, timings) -> "OptionsReport":
        """The report a run stored in its ``BatchTimings``."""
        entries = [OptionEntry(r.name, r.value, r.origin, r.env_name, r.applied, r.note,
                               list(r.overridden)) for r in timings.options]
        return cls(entries, list(timings.options_warnings))

    def __str__(self) -> str:
        head = ("option", "value", "origin", "applied", "note")
        rows = []
        for e in self.entries:
            note = e.note
            if e.overridden:
                note = (note + "; " if note else "") + "overrides " + ", ".join(e.overridden)
            rows.append((e.name, e.value, e.origin, e.applied, note))
        widths = [max(len(head[i]), *(len(r[i]) for r in rows)) if rows else len(head[i])
                  for i in range(4)]
        fmt = lambda r: "  ".join(c.ljust(w) for c, w in zip(r[:4], widths)) + "  " + r[4]
        lines = [fmt(head).rstrip()] + [fmt(r).rstrip() for r in rows]
        if self.warnings:
            lines.append("warnings:")
            lines += [f"  {w}" for w in self.warnings]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"<OptionsReport: {len(self.entries)} options, {len(self.warnings)} warnings>\n{self}"


@dataclass
class RunContext:
    """What a report needs to know of the session besides the options themselves."""
    linear_solver: Resolved
    applied: Any = None             # _gpusim2grid.LinearSolverApplied, or None
    reordering_alg: Optional[str] = None   # the ReorderingAlg enum's name
    arguments: Mapping[str, Any] = field(default_factory=dict)
    process_defaults: Mapping[str, Any] = field(default_factory=dict)
    async_timers: Optional[bool] = None    # what the timers run with (get_async_timers), None: unknown


def _applied_text(name: str, ap) -> tuple[str, str]:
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


def _no_effect(name: str, values: Mapping[str, Any], ctx: RunContext) -> Optional[str]:
    """Why a set option has no effect on this run (None: it may have one). Only for the
    dependencies the report can see."""
    own = values.get("linear_solver") == "own_lu"
    top = bool(values.get("own_lu.top"))
    lr = bool(values.get("own_lu.low_rank"))
    if name.startswith("own_lu.") or name in ("diag.own_lu_stats", "diag.top_lu_stats",
                                              "diag.low_rank_stats", "diag.low_rank_check"):
        if not own:
            return "linear_solver is not 'own_lu'"
    if name in ("own_lu.fuse", "diag.own_lu_stats") and top:
        return "BatchedLu only: own_lu.top is on"
    if (name.startswith("own_lu.top_") or name in ("own_lu.pdl", "own_lu.low_rank", "diag.top_lu_stats")) and not top:
        return "own_lu.top is off"
    if (name.startswith("own_lu.low_rank_") or name in ("diag.low_rank_stats", "diag.low_rank_check")) and not top:
        return "own_lu.top is off"
    if (name.startswith("own_lu.low_rank_") or name in ("diag.low_rank_stats", "diag.low_rank_check")) and not lr:
        return "own_lu.low_rank is off"
    if name == "diag.low_rank_check" and not values.get("diag.low_rank_stats"):
        return "diag.low_rank_stats is off"
    if name == "diag.dump_j_max" and not values.get("diag.dump_j"):
        return "diag.dump_j is not set"
    if name == "check.nd_no_postmove" and ctx.reordering_alg is not None and ctx.reordering_alg != "Ls2gConstrainedNd":
        return "reordering_alg is not 'ls2g_constrained_nd'"
    return None


def build_report(ctx: RunContext, environ: Optional[Mapping[str, str]] = None) -> OptionsReport:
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

    entries, warnings = [], []
    for s in REGISTRY:
        if s.group == "build":
            continue
        r = resolved[s.name]
        if s.group in ("diagnostic", "check") and r.origin == "default":
            continue
        e = OptionEntry(s.name, _fmt(r.value), r.origin, s.env or "", "-", "", list(r.overridden))
        if s.name in invalid:
            e.value, e.note = "invalid", invalid[s.name]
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
        if r.origin == "env_var" and not e.note:
            e.note = f"{s.env}={environ[s.env]}"
        entries.append(e)

    known = known_env_names()
    for k in sorted(environ):
        if k.startswith("GPUSIM2GRID_") and k not in known:
            close = difflib.get_close_matches(k, sorted(known), n=1, cutoff=0.85)
            hint = f" (did you mean {close[0]}?)" if close else ""
            warnings.append(f"{k} is set but is not a gpusim2grid variable{hint}")
    return OptionsReport(entries, warnings)
