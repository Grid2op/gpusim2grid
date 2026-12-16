# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""``set_violation_increase_thresholds``: lightsim2grid's method of the same name, rule and
defaults (its PR #331), shared by ``ContingencyAnalysisGPU`` and ``ScenarioSweepGPU``.

A violation the base case ("n") also has -- same element, same side, same type -- is reported
by a row only when it is worse than there by a margin, ``margin = min(abs, prop * value_n)``::

    CURRENT, HIGH_VOLTAGE   value > value_n + margin
    LOW_VOLTAGE             value < value_n - margin

The six thresholds default to ``-inf`` (every violation reported). The rule is applied in
``check_limit_violations_kernel``, before the records are ranked and counted, so the capacity,
the truncation flag and the per-type totals only see the violations reported. The kernel gets it
as one cutoff per element (``violation_cutoffs``): ``value_n + margin`` (``value_n - margin`` for
LOW_VOLTAGE) where "n" has that violation, ``-inf`` (``+inf``) elsewhere. The "n" violations
are ``get_violations_n()``'s, computed again at every ``compute()`` that filters."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable
from typing import Any, Protocol

import numpy as np

from ._limit_violations import LimitViolation, LimitViolationType, ViolationElementType

__all__ = [
    "REPORT_ALL",
    "ViolationIncreaseFacadeMixin",
    "ViolationIncreaseThresholds",
    "check_increase_thresholds",
    "violation_cutoffs",
]

#: a threshold's default: a margin of -inf, every violation is reported
REPORT_ALL = -math.inf

_KINDS = ("flow", "high_voltage", "low_voltage")


@dataclasses.dataclass(frozen=True)
class ViolationIncreaseThresholds:
    """The six thresholds of :meth:`set_violation_increase_thresholds` (kA for ``flow_abs``, kV
    for the voltages, the ``_prop`` ones a fraction of the value in "n")."""

    flow_prop: float = REPORT_ALL
    flow_abs: float = REPORT_ALL
    high_voltage_prop: float = REPORT_ALL
    high_voltage_abs: float = REPORT_ALL
    low_voltage_prop: float = REPORT_ALL
    low_voltage_abs: float = REPORT_ALL

    def can_filter(self) -> bool:
        """False when nothing can be left out (every threshold at its default)."""
        return self != ViolationIncreaseThresholds()

    def margin(self, kind: str, value_n: float) -> float:
        """The margin of a violation of ``kind`` (``flow`` / ``high_voltage`` / ``low_voltage``)
        whose value in "n" is ``value_n``: ``min(abs, prop * value_n)``, ``-inf`` at the
        default; an infinite ``prop`` is out of the min, even for a ``value_n`` of 0."""
        prop = getattr(self, f"{kind}_prop")
        abs_ = getattr(self, f"{kind}_abs")
        if prop == REPORT_ALL:
            return REPORT_ALL
        if prop == math.inf:
            return abs_
        return min(abs_, prop * value_n)

    def to_report(self, violation_type: int, value: float, value_n: float) -> bool:
        """Is a violation of ``value`` to be reported, its value in "n" being ``value_n``?
        (lightsim2grid's ``ViolationIncreaseThresholds::to_report``, for the tests: the kernel
        compares with :func:`violation_cutoffs`' values.)"""
        vt = LimitViolationType(int(violation_type))
        if vt == LimitViolationType.CURRENT:
            return value > value_n + self.margin("flow", value_n)
        if vt == LimitViolationType.HIGH_VOLTAGE:
            return value > value_n + self.margin("high_voltage", value_n)
        if vt == LimitViolationType.LOW_VOLTAGE:
            return value < value_n - self.margin("low_voltage", value_n)
        return True


def check_increase_thresholds(**values: Any) -> ViolationIncreaseThresholds:
    """The six thresholds as :class:`ViolationIncreaseThresholds`, else ``ValueError`` with
    lightsim2grid's messages: each is ``-inf`` or a number ``>= 0`` (``inf`` allowed), and the two
    of a kind are ``-inf`` together (the smaller margin is used: one left at ``-inf`` would
    silently disable the other)."""
    fun = "set_violation_increase_thresholds"
    out: dict[str, float] = {}
    for kind in _KINDS:
        for suffix in ("_prop", "_abs"):
            name = kind + suffix
            raw = values[name]
            try:
                val = float(raw)
            except (TypeError, ValueError):
                raise ValueError(f"{fun}: `{name}` should be a number >= 0. (infinity allowed), or "
                                 f"-infinity to report every violation (got {raw!r}).") from None
            if not (val >= 0. or val == REPORT_ALL):
                raise ValueError(f"{fun}: `{name}` should be a number >= 0. (infinity allowed), or "
                                 f"-infinity to report every violation (got {val}).")
            out[name] = val
        if (out[kind + "_prop"] == REPORT_ALL) != (out[kind + "_abs"] == REPORT_ALL):
            raise ValueError(
                f"{fun}: `{kind}_prop` and `{kind}_abs` go together, and only one of them was given. "
                "The smaller of the two margins is used, and the default (-infinity) reports every "
                "violation: pass +infinity for the one you do not want to use.")
    return ViolationIncreaseThresholds(**out)


def violation_cutoffs(
    thresholds: ViolationIncreaseThresholds,
    violations_n: Iterable[LimitViolation],
    n_bus: int,
    n_branches: int,
    n_lines: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(bus_low_kv, bus_high_kv, branch_side1_ka, branch_side2_ka): what a row's violation must
    pass to be reported (``set_violation_cutoffs``). LOW_VOLTAGE when ``value < bus_low_kv``,
    HIGH_VOLTAGE when ``value > bus_high_kv``, CURRENT when ``value > branch_side*_ka``;
    ``+inf`` / ``-inf`` where the "n" records ``violations_n`` have no such violation. Bus ids in
    the solver numbering of the records, branches lines-then-trafos."""
    bus_low = np.full(int(n_bus), math.inf)
    bus_high = np.full(int(n_bus), -math.inf)
    side1 = np.full(int(n_branches), -math.inf)
    side2 = np.full(int(n_branches), -math.inf)
    for v in violations_n:
        vt = v.violation_type
        value_n = float(v.value)
        if vt == LimitViolationType.CURRENT:
            branch = v.element_id + (n_lines if v.element_type == ViolationElementType.TRAFO else 0)
            (side1 if v.side == 1 else side2)[branch] = value_n + thresholds.margin("flow", value_n)
        elif vt == LimitViolationType.HIGH_VOLTAGE:
            bus_high[v.element_id] = value_n + thresholds.margin("high_voltage", value_n)
        elif vt == LimitViolationType.LOW_VOLTAGE:
            bus_low[v.element_id] = value_n - thresholds.margin("low_voltage", value_n)
    return bus_low, bus_high, side1, side2


class IncreaseHost(Protocol):
    """What ``ViolationIncreaseFacadeMixin`` needs of its facade."""

    @property
    def _inner(self) -> Any: ...
    @property
    def _grid(self) -> Any: ...

    _violation_increase: ViolationIncreaseThresholds
    _violation_cutoffs_set: bool

    def get_violations_n(self) -> list[LimitViolation]: ...
    def _configured_limits(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]: ...


class ViolationIncreaseFacadeMixin:
    """``set_violation_increase_thresholds`` on a batch facade (``ContingencyAnalysisGPU``,
    ``ScenarioSweepGPU``): the facade calls ``_push_violation_cutoffs()`` in ``compute()``,
    after its limits are pushed."""

    _violation_increase: ViolationIncreaseThresholds = ViolationIncreaseThresholds()
    _violation_cutoffs_set: bool = False

    def set_violation_increase_thresholds(
        self,
        flow_prop: float = REPORT_ALL,
        flow_abs: float = REPORT_ALL,
        high_voltage_prop: float = REPORT_ALL,
        high_voltage_abs: float = REPORT_ALL,
        low_voltage_prop: float = REPORT_ALL,
        low_voltage_abs: float = REPORT_ALL,
    ) -> None:
        """Leave out of a row's violations the ones the base case ("n") already has, unless the
        row makes them worse by more than a margin -- lightsim2grid's method of the same name,
        arguments, defaults and rule. Two thresholds per kind of violation, a relative one
        (``_prop``, a fraction of the value in "n") and an absolute one (``_abs``, kA for
        ``flow_abs``, kV for the voltages); the smaller of the two margins is used. A violation
        the base case also has (same type, element and side) is reported only when::

            CURRENT        value > value_n + min(flow_abs, flow_prop * value_n)
            HIGH_VOLTAGE   value > value_n + min(high_voltage_abs, high_voltage_prop * value_n)
            LOW_VOLTAGE    value < value_n - min(low_voltage_abs, low_voltage_prop * value_n)

        A violation "n" does not have is always reported, and so are the DIVERGENCE /
        NOT_SIMULATED entries. A left-out violation is not counted either
        (:meth:`get_violation_counts`) and takes no record slot: the ``violation_capacity``
        records of a type are the most severe of those reported.

        Every threshold defaults to ``-inf``: everything is reported. A call sets the six, so an
        argument left out goes back to that default (a call without argument removes the
        filter). The two of a kind go together: giving one alone raises ``ValueError``, pass
        ``inf`` for the other. Both at ``inf``: a violation "n" has is never reported again.
        Both at ``0``: reported as soon as it is worse, which rounding is enough for -- prefer a
        small value such as ``1e-6``.

        The values in "n" are :meth:`get_violations_n`'s (``violation_threshold`` and
        ``violation_rel_tol`` applied), so this needs a grid (not the array mode). Only used
        with ``compute_limit_violations``; takes effect on the next :meth:`compute`."""
        self._violation_increase = check_increase_thresholds(
            flow_prop=flow_prop, flow_abs=flow_abs,
            high_voltage_prop=high_voltage_prop, high_voltage_abs=high_voltage_abs,
            low_voltage_prop=low_voltage_prop, low_voltage_abs=low_voltage_abs)

    def get_violation_increase_thresholds(self) -> dict[str, float]:
        """The thresholds set by :meth:`set_violation_increase_thresholds`, as a dictionary with
        the names of its arguments."""
        return dataclasses.asdict(self._violation_increase)

    def _push_violation_cutoffs(self: IncreaseHost) -> None:
        """Hand the session the cutoffs of the current thresholds (none when they cannot filter
        or the limits are not checked)."""
        t = self._violation_increase
        if not (t.can_filter() and self._inner.compute_limit_violations):
            if self._violation_cutoffs_set:
                empty = np.zeros(0)
                self._inner.set_violation_cutoffs(empty, empty, empty, empty)
                self._violation_cutoffs_set = False
            return
        if self._grid is None:
            raise RuntimeError(
                "set_violation_increase_thresholds compares with the base case's violations "
                "(get_violations_n), which needs a lightsim2grid grid: not available in array mode")
        vmin, _, a1, _, n_lines = self._configured_limits()
        cut = violation_cutoffs(t, self.get_violations_n(), len(vmin), len(a1), int(n_lines))
        self._inner.set_violation_cutoffs(*cut)
        self._violation_cutoffs_set = True
