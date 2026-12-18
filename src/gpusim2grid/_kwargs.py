# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The keyword arguments of each entry point, as ``TypedDict``\\ s.

For a caller that builds them as a dict before passing them, so a type checker sees a
misspelt key or a wrong value::

    kw: ContingencyAnalysisKwargs = {"nb_iter": 30, "handle_disconnected_grid": True}
    if fast:
        kw["linear_solver"] = "own_lu"
    ca = ContingencyAnalysisGPU(grid, **kw)

Every key is optional (``total=False``): what is left out takes the constructor's default.
The constructors keep their explicit signatures, the reference for each argument's meaning;
``tests/python/type_checks/test_kwargs.py`` keeps the keys equal to their parameters and
pyright checks each value type against them. Where the entry points annotate a shared
argument differently, the group takes the narrower type (accepted by all of them).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._gpusim2grid import LinearSolver, MatchingAlg, PivotEpsilonAlg, ReorderingAlg
    from ._options import CudssTailArg, DiagnosticsArg, OwnLuOptionsArg, OwnLuTailArg
    from ._typing import IntLike, LSGrid
    from .contingency_analysis._scheduling import SchedulingArg
    from .contingency_analysis._strategies import StrategyConditionLike
    from .enums import (
        LinearSolverKindLike,
        MatchingAlgorithmLike,
        OuterLoopsBackendLike,
        PivotEpsilonAlgorithmLike,
        PrecisionLike,
        ReferenceSlackLike,
        ReorderingAlgorithmLike,
        StrategyLike,
    )
    from .multi_grid import GridKeys

__all__ = [
    "AcPfKwargs",
    "BatchPowerFlowKwargs",
    "MultiGridContingencyAnalysisKwargs",
    "ContingencyAnalysisKwargs",
    "InjectionSweepKwargs",
    "ScenarioSweepKwargs",
]


# -- groups shared by several entry points -------------------------------------------------


class _BaseCaseKwargs(TypedDict, total=False):
    """The base case's solve and the Newton step (every entry point)."""

    precision: PrecisionLike | None
    device: int | str | None
    init_from_n_powerflow: bool
    use_distributed_slack: bool
    scaling_max_voltage_change: bool | None
    max_dVa: float | None
    max_dVm: float | None


class _CudssKwargs(TypedDict, total=False):
    """cuDSS's analysis and its iterative refinement (every entry point)."""

    reordering_alg: ReorderingAlgorithmLike | ReorderingAlg
    matching_alg: MatchingAlgorithmLike | MatchingAlg
    pivot_epsilon_alg: PivotEpsilonAlgorithmLike | PivotEpsilonAlg
    ir_n_steps: IntLike


class _FacadeKwargs(TypedDict, total=False):
    """The four ``*GPU`` facades (not ``BatchPowerFlow``)."""

    use_bridge: bool | None
    debug_base_case: bool


class _BatchKwargs(TypedDict, total=False):
    """The batched solves: the three batch facades and ``BatchPowerFlow``."""

    nb_iter: int
    max_iter_base: int
    tol_base: float
    tol: float | None
    linear_solver: LinearSolverKindLike | None
    linear_solver_options: OwnLuOptionsArg
    diagnostics: DiagnosticsArg
    cudss_tail: CudssTailArg
    own_lu_tail: OwnLuTailArg
    scheduling: SchedulingArg | None
    nb_iter_per_round: int
    outer_loops: bool
    keep_outer_trace: bool
    outer_loops_backend: OuterLoopsBackendLike


# -- one per entry point -------------------------------------------------------------------


class AcPfKwargs(_BaseCaseKwargs, _CudssKwargs, _FacadeKwargs, total=False):
    """``AcPfGPU(grid, **kwargs)``."""

    max_iter: int
    tol: float


class ContingencyAnalysisKwargs(_BaseCaseKwargs, _CudssKwargs, _FacadeKwargs, _BatchKwargs, total=False):
    """``ContingencyAnalysisGPU(grid, **kwargs)``."""

    batch_size: IntLike
    handle_disconnected_grid: bool
    compute_limit_violations: bool
    violation_threshold: float
    violation_tol: float
    violation_rel_tol: float
    violation_capacity: IntLike
    compute_physical_violations: bool
    redistribute_slack: bool
    reference_slack: ReferenceSlackLike
    reactive_limits_outer_loop: bool
    outer_loop_min_last_chunk: int
    outer_loop_warm_start: bool
    outer_loop_nb_iter: int | None
    strategy_condition: StrategyConditionLike
    strategy_warm_start: bool


class InjectionSweepKwargs(_BaseCaseKwargs, _CudssKwargs, _FacadeKwargs, _BatchKwargs, total=False):
    """``InjectionSweepGPU(grid, **kwargs)``."""

    batch_size: IntLike
    auto_branch_data: bool
    compute_physical_violations: bool


class ScenarioSweepKwargs(_BaseCaseKwargs, _CudssKwargs, _FacadeKwargs, _BatchKwargs, total=False):
    """``ScenarioSweepGPU(grid, **kwargs)``."""

    batch_size: IntLike
    handle_disconnected_grid: bool
    compute_limit_violations: bool
    violation_threshold: float
    violation_tol: float
    violation_rel_tol: float
    violation_capacity: IntLike
    compute_physical_violations: bool
    redistribute_slack: bool
    reference_slack: ReferenceSlackLike


class BatchPowerFlowKwargs(_BaseCaseKwargs, _CudssKwargs, _BatchKwargs, total=False):
    """``BatchPowerFlow.from_lsgrid(grid, **kwargs)``."""

    handle_disconnected_grid: bool
    redistribute_slack: bool
    strategy: StrategyLike
    snapshot_jacobian: bool
    gen_v_conflict_tol: float
    batch_size: int | None


class MultiGridContingencyAnalysisKwargs(TypedDict, total=False):
    """``MultiGridContingencyAnalysisGPU(grids, **kwargs)``."""

    keys: Callable[[LSGrid], GridKeys]
    init_from_n_powerflow: bool
    batch_size: IntLike
    nb_iter: IntLike
    tol: float | None
    nb_iter_per_round: IntLike
    linear_solver: LinearSolverKindLike | LinearSolver | None
    ir_n_steps: IntLike
    linear_solver_options: OwnLuOptionsArg
    diagnostics: DiagnosticsArg
    cudss_tail: CudssTailArg
    own_lu_tail: OwnLuTailArg
    compute_limit_violations: bool
    violation_tol: float
    violation_rel_tol: float
    violation_capacity: IntLike
    violation_threshold: float
    max_iter_base: IntLike
    tol_base: float
    outer_loops: bool
    outer_loops_backend: OuterLoopsBackendLike
    strategy_condition: StrategyConditionLike
    strategy_warm_start: bool
    device: IntLike
