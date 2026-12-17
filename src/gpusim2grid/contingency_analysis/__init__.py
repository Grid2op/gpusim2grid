# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

from __future__ import annotations

__all__ = [
    "ViolationElementType",
    "LimitViolationType",
    "ViolationCategory",
    "violation_category",
    "LimitViolation",
    "ReactiveLimitsStatus",
    "RowStatus",
    "StrategyCondition",
    "ResultRows",
]

import operator
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from .._gpusim2grid import (
    ContingencyAnalysisSession as _ContingencyAnalysisSession,
)
from .._gpusim2grid import (
    ContingencySolverType as _ContingencySolverType,
)
from .._gpusim2grid import (
    MatchingAlg as _MatchingAlg,
)
from .._gpusim2grid import (
    PivotEpsilonAlg as _PivotEpsilonAlg,
)
from .._gpusim2grid import (
    ReorderingAlg as _ReorderingAlg,
)

# the facade mixins are re-exported for gpu_facade (``X as X``: an explicit re-export)
from ._limit_violations import (
    LimitViolation,
    LimitViolationsEngineMixin,
    LimitViolationType,
    ViolationCategory,
    ViolationElementType,
    violation_category,
)
from ._limit_violations import LimitViolationsFacadeMixin as LimitViolationsFacadeMixin
from ._physical_checks import PhysicalChecksEngineMixin
from ._physical_checks import PhysicalChecksFacadeMixin as PhysicalChecksFacadeMixin
from ._reactive_limits import ReactiveLimitsStatus
from ._scheduling import (
    OUTER_FAILURE_STATUSES,
    RowStatus,
    SchedulingEngineMixin,
    outer_failure_rows,
    outer_failure_violations,
    unrealistic_voltages_by_row,
)
from ._scheduling import SchedulingFacadeMixin as SchedulingFacadeMixin
from ._slack_redistribution import SlackRedistributionEngineMixin
from ._slack_redistribution import SlackRedistributionFacadeMixin as SlackRedistributionFacadeMixin

if TYPE_CHECKING:
    from scipy.sparse import spmatrix
    from typing_extensions import CapsuleType

    from .._gpusim2grid import BatchTimings
    from .._typing import BoolArray, ComplexArray, FloatArray, IntArray, IntLike, NDArray
    from ..enums import (
        MatchingAlgorithmLike,
        PivotEpsilonAlgorithmLike,
        ReorderingAlgorithmLike,
        StrategyLike,
    )
    from ._scheduling import SchedulingArg

def _normalize_device(device: object) -> int:
    """Normalize a device specifier (``int | str | None``) to an int for the C++ ctor.

    None  → -1  (use current device)
    int   → itself
    "cuda"     → 0
    "cuda:N"   → N
    """
    if device is None:
        return -1
    if isinstance(device, int):
        return device
    if device == "cuda":
        return 0
    if isinstance(device, str) and device.startswith("cuda:"):
        return int(device[5:])
    raise ValueError(
        f"Unrecognized device specifier {device!r}. "
        "Expected None, int, 'cuda', or 'cuda:N'.")


_STRATEGY_MAP: dict[str, _ContingencySolverType] = {
    'direct_refactor_every':    _ContingencySolverType.DirectRefactorEvery,
    'direct_base_case_factors': _ContingencySolverType.DirectBaseCaseFactors,
    'direct_iter0_only':        _ContingencySolverType.DirectIter0Only,
    'direct_refactor_every_n':  _ContingencySolverType.DirectRefactorEveryN,
}


# Shared with injection_sweep/__init__.py and acpf_nr/gpu_facade.py (imported
# from here, same as _normalize_device) rather than duplicated per-module like
# _STRATEGY_MAP above: CUDSS_CONFIG_REORDERING_ALG is a solver-wide concept,
# not specific to the batch/contingency workload.
_REORDERING_ALG_MAP: dict[str, _ReorderingAlg] = {
    'default':           _ReorderingAlg.Default,
    'btf_colamd':        _ReorderingAlg.BtfColamd,
    'colamd':            _ReorderingAlg.Colamd,
    'amd':               _ReorderingAlg.Amd,
    'nested_dissection': _ReorderingAlg.NestedDissection,
    'none':              _ReorderingAlg.NoReordering,
    # prototype, docs/dev_notes/batched_lu_and_constrained_ordering.md
    'ls2g_constrained':  _ReorderingAlg.Ls2gConstrained,
    'ls2g_constrained_nd': _ReorderingAlg.Ls2gConstrainedNd,
    'ls2g_constrained_minfill': _ReorderingAlg.Ls2gConstrainedMinFill,
}


def _resolve_reordering_alg(value: object) -> _ReorderingAlg:
    """Accept either a string (mapped via _REORDERING_ALG_MAP) or a raw
    ReorderingAlg value."""
    if isinstance(value, _ReorderingAlg):
        return value
    if isinstance(value, str):
        try:
            return _REORDERING_ALG_MAP[value]
        except KeyError:
            raise ValueError(
                f"Unknown reordering_alg {value!r}. "
                f"Choose from: {list(_REORDERING_ALG_MAP)}") from None
    raise TypeError(
        f"reordering_alg must be a str or ReorderingAlg, got {type(value).__name__}")


# Shared with injection_sweep/__init__.py and acpf_nr/gpu_facade.py, same
# rationale as _REORDERING_ALG_MAP above: CUDSS_CONFIG_MATCHING_ALG is also a
# solver-wide concept, not specific to the batch/contingency workload.
_MATCHING_ALG_MAP: dict[str, _MatchingAlg] = {
    'none':              _MatchingAlg.NoMatching,
    'max_diag_count':    _MatchingAlg.MaxDiagCount,
    'max_min_diag':      _MatchingAlg.MaxMinDiag,
    'max_min_diag_alt':  _MatchingAlg.MaxMinDiagAlt,
    'max_diag_sum':      _MatchingAlg.MaxDiagSum,
    'max_diag_product':  _MatchingAlg.MaxDiagProduct,
    'auto':              _MatchingAlg.Auto,
}


def _resolve_matching_alg(value: object) -> _MatchingAlg:
    """Accept either a string (mapped via _MATCHING_ALG_MAP) or a raw
    MatchingAlg value."""
    if isinstance(value, _MatchingAlg):
        return value
    if isinstance(value, str):
        try:
            return _MATCHING_ALG_MAP[value]
        except KeyError:
            raise ValueError(
                f"Unknown matching_alg {value!r}. "
                f"Choose from: {list(_MATCHING_ALG_MAP)}") from None
    raise TypeError(
        f"matching_alg must be a str or MatchingAlg, got {type(value).__name__}")


# Shared with injection_sweep/__init__.py and acpf_nr/gpu_facade.py, same
# rationale as _REORDERING_ALG_MAP/_MATCHING_ALG_MAP above:
# CUDSS_CONFIG_PIVOT_EPSILON_ALG is also a solver-wide concept, not specific
# to the batch/contingency workload.
_PIVOT_EPSILON_ALG_MAP: dict[str, _PivotEpsilonAlg] = {
    'default': _PivotEpsilonAlg.Default,
    'scaled':  _PivotEpsilonAlg.Scaled,
    'static':  _PivotEpsilonAlg.Static,
}


def _resolve_pivot_epsilon_alg(value: object) -> _PivotEpsilonAlg:
    """Accept either a string (mapped via _PIVOT_EPSILON_ALG_MAP) or a raw
    PivotEpsilonAlg value."""
    if isinstance(value, _PivotEpsilonAlg):
        return value
    if isinstance(value, str):
        try:
            return _PIVOT_EPSILON_ALG_MAP[value]
        except KeyError:
            raise ValueError(
                f"Unknown pivot_epsilon_alg {value!r}. "
                f"Choose from: {list(_PIVOT_EPSILON_ALG_MAP)}") from None
    raise TypeError(
        f"pivot_epsilon_alg must be a str or PivotEpsilonAlg, got "
        f"{type(value).__name__}")


def _check_ir_n_steps(value: IntLike) -> int:
    """cuDSS ``CUDSS_CONFIG_IR_N_STEPS``: a non-negative int (0 = no refinement)."""
    if isinstance(value, bool):
        raise TypeError("ir_n_steps must be an int, got bool")
    try:
        n = operator.index(value)
    except TypeError:
        raise TypeError(f"ir_n_steps must be an int, got {type(value).__name__}") from None
    if n < 0:
        raise ValueError(f"ir_n_steps must be >= 0, got {n}")
    return n


class DeviceBuffer:
    """Handle to GPU-resident data; transfers to host on demand via to_numpy()."""

    def __init__(self, fetch_fn: Callable[[], NDArray[Any]], shape: tuple[int, ...], dtype: str) -> None:
        self._fetch: Callable[[], NDArray[Any]] = fetch_fn
        self._shape: tuple[int, ...] = shape
        self._dtype: str = dtype

    def to_numpy(self) -> NDArray[Any]:
        """Copy data from device to host and return a numpy array."""
        return self._fetch()

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def dtype(self) -> str:
        return self._dtype

    def __repr__(self) -> str:
        return f"DeviceBuffer(shape={self._shape}, dtype={self._dtype!r})"


# imported by gpu_facade and the tests, never used here
class _ContingencyAnalysisSolver(PhysicalChecksEngineMixin[_ContingencyAnalysisSession],  # pyright: ignore[reportUnusedClass]
                                 SlackRedistributionEngineMixin[_ContingencyAnalysisSession],
                                 SchedulingEngineMixin[_ContingencyAnalysisSession],
                                 LimitViolationsEngineMixin[_ContingencyAnalysisSession]):
    """Stateful GPU N-k contingency analysis solver.

    Parameters
    ----------
    Ybus : scipy.sparse complex matrix (n_bus × n_bus)
        Base-case admittance matrix.
    Vinit : (n_bus,) complex128
        Initial voltage vector (flat-start or warm-start).
    Sbus : (n_bus,) complex128
        Scheduled complex power injections.
    slack_ids : (n_slack,) int32
        Slack bus indices.
    slack_weights : (n_slack,) float64
        Slack bus weights.
    pv : (n_pv,) int32
        PV bus indices.
    pq : (n_pq,) int32
        PQ bus indices.
    batch_size : int, optional
        Contingencies processed per GPU chunk (default: 100).
        Can be changed at any time via ``solver.batch_size = N``.
    nb_iter : int, optional
        Fixed NR iterations per chunk — no convergence check mid-loop
        (default: 4).  3–5 is typically sufficient.
        Can be changed at any time via ``solver.nb_iter = N``.
    max_iter_base : int, optional
        Max NR iterations for the base-case solve (default: 10).
        Only used at construction time.
    tol_base : float, optional
        Convergence tolerance ‖F‖∞ for the base-case solve (default: 1e-6).
        Only used at construction time.
    presolved_v : bool, optional
        If True, ``Vinit`` is trusted as already converged (e.g. lightsim2grid's
        CPU solve): the GPU base-case NR loop is skipped entirely after a single
        validation ``‖F(Vinit)‖∞`` check (raises ``RuntimeError`` if it fails).
        ``max_iter_base`` is then only used for reference/introspection, not to
        drive an iteration count. Default False.
    reordering_alg, matching_alg, pivot_epsilon_alg : str, optional
        cuDSS config, applied ONCE at construction to BOTH the base-case solve
        above and the batch solver's own copy (consumed by :meth:`run`) --
        single source of truth. The mutable properties of the same name only
        ever affect the latter afterward (the base-case solve is fixed once
        built). Defaults ``'default'``, ``'none'``, ``'default'``.
    debug_base_case : bool, optional
        Only meaningful with ``presolved_v=True`` and a MultiSlack/
        VoltageControl extension active (bridge/lightsim2grid ledger). Forces
        the pre-ground-truth cuDSS-solve derivation of the extension's running
        state for the base-case solve, even when lightsim2grid's own converged
        values are available -- an opt-in diagnostic (e.g. to keep testing
        cuDSS config choices in isolation). Default False.

    Notes
    -----
    The following properties are **mutable** and take effect on the next
    :meth:`run` call:

    - ``batch_size`` (*int*): Contingencies per GPU chunk.
    - ``nb_iter`` (*int*): NR iterations every contingency runs (chunked), or
      each contingency's budget (continuous).
    - ``scheduling`` (*str*), ``nb_iter_per_round`` (*int*), ``tol`` (*float*):
      chunked / continuous batching and the convergence tolerance of a row
      (see :class:`~gpusim2grid.contingency_analysis._scheduling.SchedulingEngineMixin`).
    - ``strategy`` (*str*): Linear-solve strategy.  One of
      ``'direct_refactor_every'`` (default), ``'direct_base_case_factors'``,
      ``'direct_iter0_only'``, ``'direct_refactor_every_n'``.
    - ``refactor_period`` (*int*): Period N for ``'direct_refactor_every_n'``
      (default 1, equivalent to ``'direct_refactor_every'``).
    - ``reordering_alg`` (*str*): cuDSS ``CUDSS_CONFIG_REORDERING_ALG`` choice.
      One of ``'default'`` (default), ``'amd'``, ``'nested_dissection'``,
      ``'none'``. ``'btf_colamd'``/``'colamd'`` are also accepted but cuDSS
      rejects them (``CUDSS_STATUS_NOT_SUPPORTED``) in this session's
      uniform-batch mode; they only work on ``AcPfGPU``'s single-system solve.
    - ``matching_alg`` (*str*): cuDSS ``CUDSS_CONFIG_MATCHING_ALG`` choice.
      ``'none'`` (default) is the only value cuDSS accepts in this session's
      uniform-batch mode -- every other value (``'max_diag_count'``,
      ``'max_min_diag'``, ``'max_min_diag_alt'``, ``'max_diag_sum'``,
      ``'max_diag_product'``, ``'auto'``) raises ``RuntimeError``
      (``CUDSS_STATUS_NOT_SUPPORTED``). They only work on ``AcPfGPU``'s
      single-system solve, and even there ``'max_diag_product'``/``'auto'``
      have been observed to silently produce NaN voltages.
    - ``pivot_epsilon_alg`` (*str*): cuDSS ``CUDSS_CONFIG_PIVOT_EPSILON_ALG``
      choice. One of ``'default'`` (default), ``'scaled'``, ``'static'``.
    - ``ir_n_steps`` (*int*): cuDSS ``CUDSS_CONFIG_IR_N_STEPS``, steps of
      iterative refinement per solve, base case and batch. Default 0 (none).
    - ``max_iter_base``, ``tol_base``: Stored for reference only; do not
      rerun the base case.
    - ``compute_limit_violations`` (*bool*): Fused per-chunk voltage/current/
      divergence check (see :meth:`set_limits`). Default False.
    - ``violation_tol`` (*float*), ``violation_capacity`` (*int*): DIVERGENCE
      tolerance and records kept per contingency AND per type -- the most
      severe ones (default 16).
    - ``violation_rel_tol`` (*float*): relative margin a value must clear
      past its limit to be reported (default 1e-9, lightsim2grid's name).

    Examples
    --------
    .. code-block:: python

        solver = _ContingencyAnalysisSolver(Ybus, Vinit, Sbus,
                                           slack_ids, slack_weights, pv, pq)
        solver.set_branch_data(branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff,
                               bus_vn_kv, sn_mva)
        solver.build_contingencies([[l] for l in range(n_lines)])
        solver.run()
        V   = solver.V_results.to_numpy()   # lazy D→H
        res = solver.residuals.to_numpy()
        solver.compute_flows()
        or_amps = solver.or_amps.to_numpy()
        ex_amps = solver.ex_amps.to_numpy()
        timings = solver.timings   # full timings after compute_flows()

        # Tune and re-run without rebuilding:
        solver.batch_size = 200
        solver.nb_iter    = 5
        solver.run()
        solver.compute_flows()
        timings2 = solver.timings
    """

    _s: _ContingencyAnalysisSession
    _max_iter_base: int
    _tol_base: float
    _strategy: StrategyLike
    _reordering_alg: ReorderingAlgorithmLike | _ReorderingAlg
    _matching_alg: MatchingAlgorithmLike | _MatchingAlg
    _pivot_epsilon_alg: PivotEpsilonAlgorithmLike | _PivotEpsilonAlg

    def __init__(self, Ybus: spmatrix, Vinit: ComplexArray, Sbus: ComplexArray,
                 slack_ids: IntArray, slack_weights: FloatArray, pv: IntArray, pq: IntArray,
                 batch_size: int = 100, nb_iter: int = 4, max_iter_base: int = 10, tol_base: float = 1e-6,
                 device: int | str | None = None, handle_disconnected_grid: bool = False,
                 presolved_v: bool = False,
                 reordering_alg: ReorderingAlgorithmLike | _ReorderingAlg = 'default',
                 matching_alg: MatchingAlgorithmLike | _MatchingAlg = 'none',
                 pivot_epsilon_alg: PivotEpsilonAlgorithmLike | _PivotEpsilonAlg = 'default',
                 ir_n_steps: IntLike = 0,
                 debug_base_case: bool = False,
                 scaling_max_voltage_change: bool = False, max_dVa: float = 0.5, max_dVm: float = 0.1,
                 scheduling: SchedulingArg = 'chunked', nb_iter_per_round: int = 1,
                 tol: float | None = None) -> None:
        self._max_iter_base = int(max_iter_base)
        self._tol_base = float(tol_base)
        self._strategy = 'direct_refactor_every'
        self._reordering_alg = reordering_alg
        self._matching_alg = matching_alg
        self._pivot_epsilon_alg = pivot_epsilon_alg
        # Single source of truth, set once at construction: forwarded to BOTH
        # the base-case solve (this call) AND the batch solver's own members
        # (consumed by run() -- see the reordering_alg/matching_alg/
        # pivot_epsilon_alg property setters below, which only ever affect
        # the latter, going forward).
        # the binding converts any numeric arrays (pybind11), its stub names the dtypes it converts to
        session_cls: Any = _ContingencyAnalysisSession
        self._s = session_cls(
            Ybus, Vinit, Sbus, slack_ids, slack_weights, pv, pq,
            int(batch_size), int(nb_iter), self._max_iter_base, self._tol_base,
            _normalize_device(device), presolved_v=bool(presolved_v),
            reordering_alg=_resolve_reordering_alg(reordering_alg),
            matching_alg=_resolve_matching_alg(matching_alg),
            pivot_epsilon_alg=_resolve_pivot_epsilon_alg(pivot_epsilon_alg),
            ir_n_steps=_check_ir_n_steps(ir_n_steps),
            debug_base_case=bool(debug_base_case),
            scaling_max_voltage_change=bool(scaling_max_voltage_change),
            max_dVa=float(max_dVa), max_dVm=float(max_dVm))
        self._s.handle_disconnected_grid = bool(handle_disconnected_grid)
        self._init_scheduling(scheduling, nb_iter_per_round, tol)

    @classmethod
    def _wrap_session(cls, session: _ContingencyAnalysisSession, max_iter_base: int = 1,
                      tol_base: float = 1e-6, strategy: StrategyLike = 'direct_refactor_every',
                      reordering_alg: ReorderingAlgorithmLike | _ReorderingAlg = 'default',
                      matching_alg: MatchingAlgorithmLike | _MatchingAlg = 'none',
                      pivot_epsilon_alg: PivotEpsilonAlgorithmLike | _PivotEpsilonAlg = 'default',
                      ) -> _ContingencyAnalysisSolver:
        """Wrap an already-constructed C++ ContingencyAnalysisSession.

        Used by the zero-copy lightsim2grid bridge, which builds the session in
        C++ directly from a solved LSGrid. Reuses all wrapper ergonomics.
        reordering_alg/matching_alg/pivot_epsilon_alg here are bookkeeping only
        (what the caller already passed to the C++ builder at construction) --
        purely so the Python-side property getters below report the truth;
        they do NOT re-apply these to the (already-built) session. Same for
        scaling_max_voltage_change/max_dVa/max_dVm -- no bookkeeping needed
        for those since they're read straight off self._s (a plain bool/float
        pair, unlike reordering_alg's str<->enum resolution).
        """
        self = cls.__new__(cls)
        self._s = session
        self._max_iter_base = int(max_iter_base)
        self._tol_base = float(tol_base)
        self._strategy = strategy
        self._reordering_alg = reordering_alg
        self._matching_alg = matching_alg
        self._pivot_epsilon_alg = pivot_epsilon_alg
        return self

    @property
    def batch_size(self) -> int:
        return self._s.batch_size

    @batch_size.setter
    def batch_size(self, value: int) -> None:
        self._s.batch_size = int(value)

    @property
    def nb_iter(self) -> int:
        return self._s.nb_iter

    @nb_iter.setter
    def nb_iter(self, value: int) -> None:
        self._s.nb_iter = int(value)

    @property
    def scaling_max_voltage_change(self) -> bool:
        """NR step-scaling (mirrors lightsim2grid's own
        MaxVoltageChangeScalingPolicy); bool, takes effect on the next run().
        Each batch slot gets its own alpha from its own max|dtheta|/max|dvm|.
        """
        return self._s.scaling_max_voltage_change

    @scaling_max_voltage_change.setter
    def scaling_max_voltage_change(self, value: bool) -> None:
        self._s.scaling_max_voltage_change = bool(value)

    @property
    def max_dVa(self) -> float:
        """MaxVoltageChangeScalingPolicy max angle step (rad); only
        meaningful with scaling_max_voltage_change=True."""
        return self._s.max_dVa

    @max_dVa.setter
    def max_dVa(self, value: float) -> None:
        self._s.max_dVa = float(value)

    @property
    def max_dVm(self) -> float:
        """MaxVoltageChangeScalingPolicy max voltage-magnitude step (pu);
        only meaningful with scaling_max_voltage_change=True."""
        return self._s.max_dVm

    @max_dVm.setter
    def max_dVm(self, value: float) -> None:
        self._s.max_dVm = float(value)

    @property
    def strategy(self) -> StrategyLike:
        """Linear-solve strategy (str). Takes effect on the next run()."""
        return self._strategy

    @strategy.setter
    def strategy(self, value: StrategyLike) -> None:
        if value not in _STRATEGY_MAP:
            raise ValueError(
                f"Unknown strategy {value!r}. "
                f"Choose from: {list(_STRATEGY_MAP)}")
        self._strategy = value
        self._s.strategy_type = _STRATEGY_MAP[value]

    @property
    def reordering_alg(self) -> ReorderingAlgorithmLike | _ReorderingAlg:
        """CUDSS_CONFIG_REORDERING_ALG choice (str or ReorderingAlg). Takes
        effect on the next run() (which always reruns cuDSS ANALYSIS).
        One of 'default' (default), 'btf_colamd', 'colamd', 'amd',
        'nested_dissection', 'none'.

        NOTE: cuDSS rejects 'btf_colamd'/'colamd' with CUDSS_STATUS_NOT_SUPPORTED
        in this session's uniform-batch mode -- only 'default', 'amd',
        'nested_dissection', 'none' are supported here. 'btf_colamd'/'colamd'
        work only on AcPfGPU's single-system solve."""
        return self._reordering_alg

    @reordering_alg.setter
    def reordering_alg(self, value: ReorderingAlgorithmLike | _ReorderingAlg) -> None:
        self._check_own_lu(reordering_alg=_resolve_reordering_alg(value))
        self._reordering_alg = value
        self._s.reordering_alg = _resolve_reordering_alg(value)

    @property
    def matching_alg(self) -> MatchingAlgorithmLike | _MatchingAlg:
        """CUDSS_CONFIG_MATCHING_ALG choice (str or MatchingAlg). Takes effect
        on the next run() (which always reruns cuDSS ANALYSIS).

        NOTE: 'none' (default) is the only value cuDSS accepts in this
        session's uniform-batch mode -- every other value raises RuntimeError
        (CUDSS_STATUS_NOT_SUPPORTED). They only work on AcPfGPU's
        single-system solve, and even there 'max_diag_product'/'auto' have
        been observed to silently produce NaN voltages."""
        return self._matching_alg

    @matching_alg.setter
    def matching_alg(self, value: MatchingAlgorithmLike | _MatchingAlg) -> None:
        self._check_own_lu(matching_alg=_resolve_matching_alg(value))
        self._matching_alg = value
        self._s.matching_alg = _resolve_matching_alg(value)

    @property
    def pivot_epsilon_alg(self) -> PivotEpsilonAlgorithmLike | _PivotEpsilonAlg:
        """CUDSS_CONFIG_PIVOT_EPSILON_ALG choice (str or PivotEpsilonAlg).
        Takes effect on the next run() (which always reruns cuDSS ANALYSIS).
        One of 'default' (default), 'scaled', 'static'."""
        return self._pivot_epsilon_alg

    @pivot_epsilon_alg.setter
    def pivot_epsilon_alg(self, value: PivotEpsilonAlgorithmLike | _PivotEpsilonAlg) -> None:
        self._pivot_epsilon_alg = value
        self._s.pivot_epsilon_alg = _resolve_pivot_epsilon_alg(value)

    @property
    def ir_n_steps(self) -> int:
        """cuDSS CUDSS_CONFIG_IR_N_STEPS: steps of iterative refinement per batch
        solve (int >= 0, 0 = none). Takes effect on the next run(); the base case
        keeps the construction value."""
        return self._s.ir_n_steps

    @ir_n_steps.setter
    def ir_n_steps(self, value: IntLike) -> None:
        self._s.ir_n_steps = _check_ir_n_steps(value)

    @property
    def handle_disconnected_grid(self) -> bool:
        """bool: solve the largest connected component of a split grid (masking the
        rest as NaN) instead of skipping the contingency. A voltage-control group
        whose controllers are all stranded releases the bus it regulates (their
        reactive power is pinned to 0). Contingencies that strand the angle
        reference, an HVDC droop end, or a regulated bus one of whose controllers
        stays live are still skipped. Incompatible with the
        'direct_base_case_factors' strategy. Takes effect on the next run()."""
        return self._s.handle_disconnected_grid

    @handle_disconnected_grid.setter
    def handle_disconnected_grid(self, value: bool) -> None:
        self._s.handle_disconnected_grid = bool(value)

    @property
    def refactor_period(self) -> int:
        """Refactor period N for 'direct_refactor_every_n'. Takes effect on the next run()."""
        return self._s.refactor_period

    @refactor_period.setter
    def refactor_period(self, value: int) -> None:
        self._s.refactor_period = int(value)

    @property
    def max_iter_base(self) -> int:
        return self._max_iter_base

    @max_iter_base.setter
    def max_iter_base(self, value: int) -> None:
        self._max_iter_base = int(value)

    @property
    def tol_base(self) -> float:
        return self._tol_base

    @tol_base.setter
    def tol_base(self, value: float) -> None:
        self._tol_base = float(value)

    @property
    def used_batch_size(self) -> int:
        return self._s.used_batch_size

    def set_branch_data(self, branch_from: IntArray, branch_to: IntArray,
                        yff_eff: ComplexArray, yft_eff: ComplexArray,
                        ytf_eff: ComplexArray, ytt_eff: ComplexArray,
                        bus_vn_kv: FloatArray, sn_mva: float) -> None:
        """Store π-model branch admittances.  Required before build_contingencies
        and compute_flows."""
        session: Any = self._s   # converts any numeric arrays (pybind11)
        session.set_branch_data(branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff,
                                bus_vn_kv, sn_mva)

    def build_contingencies(self, branch_ids_per_ctg: Sequence[Sequence[int]]) -> None:
        """Build contingencies from a list-of-lists of branch indices.

        Each inner list is the set of branch IDs to trip in that contingency.
        Requires set_branch_data() to have been called first.
        """
        self._s.build_contingencies(branch_ids_per_ctg)

    def build_contingencies_full(self, branch_ids_per_ctg: Sequence[Sequence[int]],
                                 shunt_ids_per_ctg: Sequence[Sequence[int]],
                                 load_ids_per_ctg: Sequence[Sequence[int]],
                                 gen_ids_per_ctg: Sequence[Sequence[int]],
                                 branch_ids_side1_per_ctg: Sequence[Sequence[int]] = (),
                                 branch_ids_side2_per_ctg: Sequence[Sequence[int]] = (),
                                 sgen_ids_per_ctg: Sequence[Sequence[int]] = (),
                                 storage_ids_per_ctg: Sequence[Sequence[int]] = (),
                                 svc_ids_per_ctg: Sequence[Sequence[int]] = (),
                                 hvdc_ids_per_ctg: Sequence[Sequence[int]] = ()) -> None:
        """Build contingencies tripping branches, shunts, loads and generators
        together: aligned list-of-lists, one entry per contingency (see
        ContingencyAnalysisSession.build_contingencies_full). The last two (empty,
        or one entry per contingency): the branches opened at that end only."""
        self._s.build_contingencies_full(branch_ids_per_ctg, shunt_ids_per_ctg,
                                         load_ids_per_ctg, gen_ids_per_ctg,
                                         list(branch_ids_side1_per_ctg), list(branch_ids_side2_per_ctg),
                                         list(sgen_ids_per_ctg), list(storage_ids_per_ctg),
                                         list(svc_ids_per_ctg), list(hvdc_ids_per_ctg))

    def get_batch_unsupported_reasons(self) -> list[str]:
        """list[str], per contingency: why the batch left it out (``""``: it did not).
        Such a row has NaN voltages and a ``BATCH_UNSUPPORTED`` violation."""
        return list(self._s.get_batch_unsupported_reasons())

    def run(self) -> None:
        """Run all contingencies.  Fills V_results and residuals on device.

        Does not return timings — call solver.timings after compute_flows()
        for a complete breakdown including flow computation time.
        """
        self._warn_tol_above_violation_tol()
        self._push_run_options()
        self._s.run()
        self._record_run_options()

    def compute_flows(self) -> None:
        """Compute branch flows for all contingencies from stored V_results.

        Tripped branches are zeroed device-side.
        Requires run() and set_branch_data() to have been called.
        """
        self._s.compute_flows()

    @property
    def compute_limit_violations(self) -> bool:
        """bool: fused per-chunk voltage/current/divergence check (see
        set_limits()). Mirrors lightsim2grid's ContingencyAnalysis flag of the
        same name. Writes only a bounded compact buffer -- never the full
        dense V_results/or_amps/ex_amps. Changing this clears any previously
        computed violation results. Default False. Takes effect on the next
        run()."""
        return self._s.compute_limit_violations

    @compute_limit_violations.setter
    def compute_limit_violations(self, value: bool) -> None:
        self._s.compute_limit_violations = bool(value)   # C++ setter handles the clear-on-change

    def set_limits(self, bus_vmin_kv: FloatArray, bus_vmax_kv: FloatArray,
                   branch_limit_a1_ka: FloatArray, branch_limit_a2_ka: FloatArray,
                   n_lines: int) -> None:
        """Configure per-bus voltage (kV) / per-branch current (kA) limits.

        NaN = not configured for that element (matches lightsim2grid's
        convention). Required before run() when compute_limit_violations is
        True. n_lines splits the lines-then-trafos branch ordering for
        LimitViolation.element_type/element_id de-concatenation.
        """
        session: Any = self._s   # converts any numeric arrays (pybind11)
        session.set_limits(bus_vmin_kv, bus_vmax_kv, branch_limit_a1_ka,
                           branch_limit_a2_ka, int(n_lines))

    def get_violations(self, rows: Sequence[int] | IntArray | None = None) -> list[list[LimitViolation]]:
        """list[list[LimitViolation]]: one entry per contingency (row order
        matches build_contingencies()'s input list); with ``rows`` (row
        indices), one entry per listed row, in that order (only those built). A not-simulated
        (disconnected / masked-skip) contingency gets a single GRID/
        NOT_SIMULATED entry (value=limit=nan -- the solver was never
        invoked, there is no residual to report); a non-converged one gets a
        single GRID/DIVERGENCE entry instead (value=residual, limit=tol), and
        one the outer loops gave up on (``RowStatus.OUTER_FAILED``,
        ``OUTER_UNSTABLE``, ``UNREALISTIC``) a GRID/DIVERGENCE entry with
        value=limit=nan, as lightsim2grid.
        Otherwise the records of a contingency come type after type -- CURRENT,
        then LOW_VOLTAGE, then HIGH_VOLTAGE -- each type holding its (at most
        violation_capacity) most severe violations, most severe first.
        Both mirror lightsim2grid's own ViolationElementType.GRID /
        LimitViolationType.{NOT_SIMULATED,DIVERGENCE}. Requires run() with
        compute_limit_violations=True."""
        if not self.compute_limit_violations:
            raise RuntimeError(
                "get_violations() requires compute_limit_violations=True "
                "(set solver.compute_limit_violations = True before run()).")
        counts = self._s.get_violation_count()
        etype  = self._s.get_violation_element_type()
        eid    = self._s.get_violation_element_id()
        side   = self._s.get_violation_side()
        vtype  = self._s.get_violation_type()
        value  = self._s.get_violation_value()
        limit  = self._s.get_violation_limit()
        # row c owns slots [c*stride, c*stride + count[c]) -- stride is
        # 3 * the violation_capacity of the run that produced the buffers
        stride = len(etype) // max(len(counts), 1)
        status = self._s.get_row_status()
        unreal = unrealistic_voltages_by_row(self._s, status)
        unsupported = self._s.get_batch_unsupported_reasons()
        out: list[list[LimitViolation]] = []
        for c in (range(len(counts)) if rows is None else rows):
            c = int(c)
            cnt = int(counts[c])
            if c < len(status) and int(status[c]) in OUTER_FAILURE_STATUSES:
                out.append(outer_failure_violations(int(status[c]), unreal.get(c, ())))
                continue
            if cnt < 0:
                # Pre-check (graph connectivity) dropped this contingency
                # before it ever reached check_limit_violations_kernel -- the
                # solver was never invoked (BatchPfDriver's d_violation_count
                # -1 sentinel). Never written by the kernel itself.
                out.append([LimitViolation(ViolationElementType.GRID, -1, 0,
                                            LimitViolationType.BATCH_UNSUPPORTED
                                            if c < len(unsupported) and unsupported[c]
                                            else LimitViolationType.NOT_SIMULATED,
                                            float('nan'), float('nan'))])
                continue
            base = c * stride
            out.append([
                LimitViolation(ViolationElementType(int(etype[base + i])), int(eid[base + i]),
                               int(side[base + i]), LimitViolationType(int(vtype[base + i])),
                               float(value[base + i]), float(limit[base + i]))
                for i in range(cnt)
            ])
        return out

    def get_violations_truncated(self) -> BoolArray:
        """(n_contingencies,) bool ndarray: True where more than
        violation_capacity violations of one type were found for that
        contingency (only the most severe were kept -- raise violation_capacity
        if this matters for your use case; get_violation_counts() has the
        exact totals). Requires run() with compute_limit_violations=True."""
        out = self._s.get_violation_truncated().astype(bool)
        out[outer_failure_rows(self._s, out.shape[0])] = False
        return out

    def get_violation_counts(self) -> dict[str, IntArray]:
        """dict of (n_contingencies,) int ndarrays with keys 'low_voltage',
        'high_voltage', 'current': the TRUE, uncapped count of violations of
        each type per contingency, -1 for a not-simulated (disconnected /
        masked-skip) contingency.

        Unlike get_violations()'s per-violation records (capped at
        violation_capacity), these totals are always exact -- they keep
        counting past the cap, so they remain reliable even when
        get_violations_truncated() is True for a contingency. Requires run()
        with compute_limit_violations=True."""
        if not self.compute_limit_violations:
            raise RuntimeError(
                "get_violation_counts() requires compute_limit_violations=True "
                "(set solver.compute_limit_violations = True before run()).")
        out: dict[str, IntArray] = {
            "low_voltage":  np.array(self._s.get_violation_count_low_voltage()),
            "high_voltage": np.array(self._s.get_violation_count_high_voltage()),
            "current":      np.array(self._s.get_violation_count_current()),
        }
        # a row the outer loops gave up on has one DIVERGENCE record and nothing counted
        # (get_violations), not the violations of the state they rejected
        failed = outer_failure_rows(self._s, out["current"].shape[0])
        for v in out.values():
            v[failed] = 0
        return out

    def converged(self, tol: float | None = None) -> BoolArray:
        """(n_contingencies,) bool ndarray: residual <= tol (defaults to
        violation_tol), False on a row the outer loops gave up on
        (``OUTER_FAILURE_STATUSES``). Independent of compute_limit_violations -- residuals
        are always O(n_contingencies) and always computed (see residuals);
        this does not require compute_limit_violations to be enabled."""
        t = self.violation_tol if tol is None else tol
        out = self.residuals.to_numpy() <= t
        # a row the outer loops gave up on solved its last inner powerflow, but is no solution
        out[outer_failure_rows(self._s, out.shape[0])] = False
        return out

    @property
    def V_results(self) -> DeviceBuffer:
        """DeviceBuffer: (n_contingencies * n_bus,) complex voltages."""
        n_ctg = self._s.n_contingencies
        n_bus = self._s.n_bus
        return DeviceBuffer(self._s.get_V_results, (n_ctg * n_bus,), 'complex128')

    @property
    def residuals(self) -> DeviceBuffer:
        """DeviceBuffer: (n_contingencies,) ‖F‖∞ residuals."""
        return DeviceBuffer(self._s.get_residuals, (self._s.n_contingencies,), 'float64')

    @property
    def or_amps(self) -> DeviceBuffer:
        """DeviceBuffer: (n_contingencies * n_branches,) origin terminal amps."""
        n_ctg = self._s.n_contingencies
        n_bra = self._s.n_branches
        return DeviceBuffer(self._s.get_or_amps, (n_ctg * n_bra,), 'float64')

    @property
    def ex_amps(self) -> DeviceBuffer:
        """DeviceBuffer: (n_contingencies * n_branches,) extremity terminal amps."""
        n_ctg = self._s.n_contingencies
        n_bra = self._s.n_branches
        return DeviceBuffer(self._s.get_ex_amps, (n_ctg * n_bra,), 'float64')

    @property
    def timings(self) -> BatchTimings:
        """ContingencyTimings from the most recent run()."""
        return self._s.get_timings()

    def v_base_dlpack(self) -> CapsuleType:
        """Zero-copy DLPack capsule of base-case voltages, shape [n_bus].

        Pass to ``torch.from_dlpack()`` or ``jax.dlpack.from_dlpack()`` for a
        zero-copy GPU tensor.  The tensor co-owns the base state it views: a
        ``run()`` that rebuilds the base state (the automatic reference slack
        moving, ``reference_slack='auto'``) leaves it showing the *previous*
        base case -- take a new capsule then.
        """
        return self._s.v_base_dlpack()

    def v_results_dlpack(self) -> CapsuleType:
        """Zero-copy DLPack capsule of batch voltages, shape [n_contingencies, n_bus].

        Requires ``run()`` to have been called.  The capsule aliases live GPU
        memory — calling ``run()`` again overwrites it in place.  Clone the
        tensor before a subsequent ``run()`` if a snapshot is needed.
        """
        return self._s.v_results_dlpack()


# Not in __all__: documented separately as gpusim2grid.ContingencyAnalysisGPU /
# gpusim2grid.optimize_reference_slack (see docs/api.rst) to avoid duplicate
# autodoc entries for the same classes/functions.
# at the end: gpu_facade imports this package (circular otherwise)
from ._strategies import ResultRows, StrategyCondition  # noqa: E402
from .gpu_facade import ContingencyAnalysisGPU as ContingencyAnalysisGPU  # noqa: E402
from .gpu_facade import optimize_reference_slack as optimize_reference_slack  # noqa: E402
