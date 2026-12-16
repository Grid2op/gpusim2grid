# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""gpusim2grid.enums: each ``*Name`` Literal lists exactly its enum's values, and the
string -> C++ maps the facades resolve options with are keyed on those values. No GPU."""

from __future__ import annotations

from enum import Enum
from typing import Any, get_args

import pytest

from gpusim2grid import enums
from gpusim2grid.contingency_analysis import (
    _MATCHING_ALG_MAP,
    _PIVOT_EPSILON_ALG_MAP,
    _REORDERING_ALG_MAP,
)
from gpusim2grid.contingency_analysis import _STRATEGY_MAP as _CA_STRATEGY_MAP
from gpusim2grid.injection_sweep import _STRATEGY_MAP as _IS_STRATEGY_MAP

PAIRS: list[tuple[type[Enum], Any]] = [
    (enums.Strategy, enums.StrategyName),
    (enums.Scheduling, enums.SchedulingName),
    (enums.LinearSolverKind, enums.LinearSolverKindName),
    (enums.ReorderingAlgorithm, enums.ReorderingAlgorithmName),
    (enums.MatchingAlgorithm, enums.MatchingAlgorithmName),
    (enums.PivotEpsilonAlgorithm, enums.PivotEpsilonAlgorithmName),
    (enums.ReferenceSlack, enums.ReferenceSlackName),
    (enums.Precision, enums.PrecisionName),
    (enums.OuterLoopsBackend, enums.OuterLoopsBackendName),
]


def _values(enum_cls: type[Enum]) -> set[str]:
    return {str(m.value) for m in enum_cls}


@pytest.mark.parametrize(("enum_cls", "literal"), PAIRS, ids=[e.__name__ for e, _ in PAIRS])
def test_literal_lists_the_enum_values(enum_cls: type[Enum], literal: Any):
    assert set(get_args(literal)) == _values(enum_cls)


@pytest.mark.parametrize(("enum_cls", "_literal"), PAIRS, ids=[e.__name__ for e, _ in PAIRS])
def test_member_is_its_string(enum_cls: type[Enum], _literal: Any):
    for member in enum_cls:
        assert member == member.value
        assert str(member) == member.value
        assert f"{member}" == member.value
        assert enum_cls(member.value) is member


@pytest.mark.parametrize(
    ("enum_cls", "mapping"),
    [
        (enums.Strategy, _CA_STRATEGY_MAP),
        (enums.Strategy, _IS_STRATEGY_MAP),
        (enums.ReorderingAlgorithm, _REORDERING_ALG_MAP),
        (enums.MatchingAlgorithm, _MATCHING_ALG_MAP),
        (enums.PivotEpsilonAlgorithm, _PIVOT_EPSILON_ALG_MAP),
    ],
    ids=["ca_strategy", "is_strategy", "reordering", "matching", "pivot_epsilon"],
)
def test_option_maps_are_keyed_on_the_enum_values(enum_cls: type[Enum], mapping: dict[Any, Any]):
    assert {str(k) for k in mapping} == _values(enum_cls)
    for member in enum_cls:  # a member resolves like its string
        assert mapping[member] is mapping[member.value]


def test_enums_exported_at_top_level():
    import gpusim2grid

    for enum_cls, _ in PAIRS:
        assert getattr(gpusim2grid, enum_cls.__name__) is enum_cls
