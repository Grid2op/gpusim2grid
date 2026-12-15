# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The string-valued options of the facades, as str enums.

    from gpusim2grid.enums import Strategy, Scheduling
    ca = ContingencyAnalysisGPU(grid, strategy=Strategy.DIRECT_REFACTOR_EVERY,
                                scheduling=Scheduling.CONTINUOUS)

A member *is* its string (``Strategy.DIRECT_ITER0_ONLY == "direct_iter0_only"``), so the
facades take either, and what they hand back compares equal to the string it always was.
They derive from a small ``StrEnum`` shim here, since ``enum.StrEnum`` needs Python 3.11.

Each enum has a ``*Name`` ``Literal`` alias of its values, for annotating a parameter that
takes the plain string too (``strategy: StrategyLike``): a type checker then flags a
misspelt string at the call site. ``tests/python/type_checks/test_enums.py`` keeps each alias
equal to its enum's values.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from ._outer_loops import OuterLoopsBackend

__all__ = [
    "LinearSolverKind",
    "LinearSolverKindLike",
    "LinearSolverKindName",
    "MatchingAlgorithm",
    "MatchingAlgorithmLike",
    "MatchingAlgorithmName",
    "OuterLoopsBackend",
    "OuterLoopsBackendLike",
    "OuterLoopsBackendName",
    "PivotEpsilonAlgorithm",
    "PivotEpsilonAlgorithmLike",
    "PivotEpsilonAlgorithmName",
    "Precision",
    "PrecisionLike",
    "PrecisionName",
    "ReferenceSlack",
    "ReferenceSlackLike",
    "ReferenceSlackName",
    "ReorderingAlgorithm",
    "ReorderingAlgorithmLike",
    "ReorderingAlgorithmName",
    "Scheduling",
    "SchedulingLike",
    "SchedulingName",
    "StrEnum",
    "Strategy",
    "StrategyLike",
    "StrategyName",
]


class StrEnum(str, Enum):  # noqa: UP042  # enum.StrEnum is 3.11+, the package supports 3.10
    """``enum.StrEnum`` for Python 3.10: ``str(member)`` and ``f"{member}"`` give the value."""

    def __str__(self) -> str:
        return str(self.value)

    def __format__(self, format_spec: str) -> str:
        return str(self.value).__format__(format_spec)


class Strategy(StrEnum):
    """``strategy``: when the batch's Newton refactorizes its Jacobian (CLAUDE.md, policies)."""

    DIRECT_REFACTOR_EVERY = "direct_refactor_every"  #: refactor every iteration (default)
    DIRECT_BASE_CASE_FACTORS = "direct_base_case_factors"  #: reuse the base case's LU
    DIRECT_ITER0_ONLY = "direct_iter0_only"  #: factor at iteration 0, then solve only
    DIRECT_REFACTOR_EVERY_N = "direct_refactor_every_n"  #: refactor every ``refactor_period``


class Scheduling(StrEnum):
    """``scheduling``: how the rows go through the batch."""

    CHUNKED = "chunked"  #: every slot of a chunk runs ``nb_iter`` iterations
    CONTINUOUS = "continuous"  #: a converged row leaves its slot, the next one takes it


class LinearSolverKind(StrEnum):
    """``linear_solver``: what factorizes the batch's Jacobians."""

    CUDSS = "cudss"  #: NVIDIA cuDSS (default)
    OWN_LU = "own_lu"  #: gpusim2grid's own batched LU (experimental)


class ReorderingAlgorithm(StrEnum):
    """``reordering_alg``: cuDSS ``CUDSS_CONFIG_REORDERING_ALG`` (and the own LU's order)."""

    DEFAULT = "default"
    BTF_COLAMD = "btf_colamd"  #: single system only
    COLAMD = "colamd"  #: single system only
    AMD = "amd"
    NESTED_DISSECTION = "nested_dissection"
    NONE = "none"
    LS2G_CONSTRAINED = "ls2g_constrained"
    LS2G_CONSTRAINED_ND = "ls2g_constrained_nd"
    LS2G_CONSTRAINED_MINFILL = "ls2g_constrained_minfill"


class MatchingAlgorithm(StrEnum):
    """``matching_alg``: cuDSS ``CUDSS_CONFIG_MATCHING_ALG``; only ``NONE`` is safe in batch mode."""

    NONE = "none"
    MAX_DIAG_COUNT = "max_diag_count"
    MAX_MIN_DIAG = "max_min_diag"
    MAX_MIN_DIAG_ALT = "max_min_diag_alt"
    MAX_DIAG_SUM = "max_diag_sum"
    MAX_DIAG_PRODUCT = "max_diag_product"
    AUTO = "auto"


class PivotEpsilonAlgorithm(StrEnum):
    """``pivot_epsilon_alg``: cuDSS ``CUDSS_CONFIG_PIVOT_EPSILON_ALG``."""

    DEFAULT = "default"
    SCALED = "scaled"
    STATIC = "static"


class ReferenceSlack(StrEnum):
    """``reference_slack``: which slack bus is the batch's angle reference."""

    AUTO = "auto"  #: the participant stranded by the fewest rows (default)
    GRID = "grid"  #: the grid's own, fixed


class Precision(StrEnum):
    """``precision``: the floating-point precision a caller expects of the build."""

    FP32 = "fp32"
    FP64 = "fp64"


StrategyName = Literal[
    "direct_refactor_every", "direct_base_case_factors", "direct_iter0_only", "direct_refactor_every_n"
]
SchedulingName = Literal["chunked", "continuous"]
LinearSolverKindName = Literal["cudss", "own_lu"]
ReorderingAlgorithmName = Literal[
    "default",
    "btf_colamd",
    "colamd",
    "amd",
    "nested_dissection",
    "none",
    "ls2g_constrained",
    "ls2g_constrained_nd",
    "ls2g_constrained_minfill",
]
MatchingAlgorithmName = Literal[
    "none", "max_diag_count", "max_min_diag", "max_min_diag_alt", "max_diag_sum", "max_diag_product", "auto"
]
PivotEpsilonAlgorithmName = Literal["default", "scaled", "static"]
ReferenceSlackName = Literal["auto", "grid"]
PrecisionName = Literal["fp32", "fp64"]
OuterLoopsBackendName = Literal["host", "device"]

StrategyLike = Strategy | StrategyName
SchedulingLike = Scheduling | SchedulingName
LinearSolverKindLike = LinearSolverKind | LinearSolverKindName
ReorderingAlgorithmLike = ReorderingAlgorithm | ReorderingAlgorithmName
MatchingAlgorithmLike = MatchingAlgorithm | MatchingAlgorithmName
PivotEpsilonAlgorithmLike = PivotEpsilonAlgorithm | PivotEpsilonAlgorithmName
ReferenceSlackLike = ReferenceSlack | ReferenceSlackName
PrecisionLike = Precision | PrecisionName
OuterLoopsBackendLike = OuterLoopsBackend | OuterLoopsBackendName
