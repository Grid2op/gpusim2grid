# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""``set_violation_increase_thresholds``: lightsim2grid's method of the same name, rule and
defaults (its PR #331), on ``ContingencyAnalysisGPU`` and ``ScenarioSweepGPU``.

A violation the base case ("n") also has is reported by a row only when it is worse than there
by ``min(abs, prop * value_n)``. The rule is applied in the kernel, before the records are
ranked and counted. Checked: the rule and the validation without a GPU; on the GPU, the records
against lightsim2grid's ``ContingencyAnalysisCPP`` with the same thresholds, against the rule
written again in Python over the unfiltered records (counts and the capacity included), and the
default / clearing paths.
"""

from __future__ import annotations

import copy
import math
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from conftest import requires_gpu
from gpusim2grid.contingency_analysis._limit_violations import (
    LimitViolation,
    LimitViolationType,
    ViolationElementType,
)
from gpusim2grid.contingency_analysis._violation_increase import (
    ViolationIncreaseThresholds,
    check_increase_thresholds,
    violation_cutoffs,
)

if TYPE_CHECKING:
    from lightsim2grid.lightsim2grid_cpp import LSGrid

MAX_IT: int = 30
TOL: float = 1e-10
INF: float = math.inf
#: (element_type, element_id, side, violation_type) of a violation record
ViolationKey = tuple[int, int, int, int]

#: thresholds that leave out some of the violations "n" has and keep others on this grid
#: (relative, absolute, both, and "never again")
THRESHOLDS: dict[str, dict[str, float]] = {
    "prop": dict(flow_prop=0.05, flow_abs=INF, high_voltage_prop=0.002, high_voltage_abs=INF,
                 low_voltage_prop=0.002, low_voltage_abs=INF),
    "abs": dict(flow_prop=INF, flow_abs=0.01, high_voltage_prop=INF, high_voltage_abs=0.2,
                low_voltage_prop=INF, low_voltage_abs=0.2),
    "min": dict(flow_prop=0.05, flow_abs=0.01, high_voltage_prop=0.002, high_voltage_abs=0.5,
                low_voltage_prop=0.01, low_voltage_abs=0.2),
    "never": dict(flow_prop=INF, flow_abs=INF, high_voltage_prop=INF, high_voltage_abs=INF,
                  low_voltage_prop=INF, low_voltage_abs=INF),
}
ALL_NAMES = ("flow_prop", "flow_abs", "high_voltage_prop", "high_voltage_abs",
             "low_voltage_prop", "low_voltage_abs")


# --------------------------------------------------------------------------- host only
def _ls2g_rule(t: dict[str, float], vt: int, value: float, value_n: float) -> bool:
    """lightsim2grid's ``to_report``, written from its documentation."""
    def margin(kind: str) -> float:
        prop, abs_ = t[kind + "_prop"], t[kind + "_abs"]
        if prop == -INF:
            return -INF
        return abs_ if prop == INF else min(abs_, prop * value_n)

    if vt == LimitViolationType.CURRENT:
        return value > value_n + margin("flow")
    if vt == LimitViolationType.HIGH_VOLTAGE:
        return value > value_n + margin("high_voltage")
    return value < value_n - margin("low_voltage")


@pytest.mark.parametrize("name", list(THRESHOLDS) + ["default"])
def test_cutoffs_are_the_rule(name: str):
    """The kernel's comparison with its cutoff decides as lightsim2grid's rule, for every type,
    on and around the margin."""
    t = THRESHOLDS.get(name, {k: -INF for k in ALL_NAMES})
    thr = check_increase_thresholds(**t)
    rng = np.random.default_rng(0)
    n_bus, n_lines, n_trafos = 6, 4, 3
    n_branches = n_lines + n_trafos
    viol_n = [
        LimitViolation(ViolationElementType.BUS, 1, 0, LimitViolationType.HIGH_VOLTAGE, 145.2, 145.0),
        LimitViolation(ViolationElementType.BUS, 4, 0, LimitViolationType.LOW_VOLTAGE, 61.0, 62.0),
        LimitViolation(ViolationElementType.LINE, 2, 1, LimitViolationType.CURRENT, 0.83, 0.8),
        LimitViolation(ViolationElementType.TRAFO, 1, 2, LimitViolationType.CURRENT, 1.4, 1.2),
    ]
    low, high, s1, s2 = violation_cutoffs(thr, viol_n, n_bus, n_branches, n_lines)
    by_key = {(int(v.element_type), v.element_id, v.side, int(v.violation_type)): v.value for v in viol_n}

    def kernel_reports(et: int, eid: int, side: int, vt: int, value: float) -> bool:
        if vt == LimitViolationType.LOW_VOLTAGE:
            return value < low[eid]
        if vt == LimitViolationType.HIGH_VOLTAGE:
            return value > high[eid]
        branch = eid + (n_lines if et == ViolationElementType.TRAFO else 0)
        return value > (s1 if side == 1 else s2)[branch]

    cases = [(int(ViolationElementType.BUS), b, 0, int(vt)) for b in range(n_bus)
             for vt in (LimitViolationType.LOW_VOLTAGE, LimitViolationType.HIGH_VOLTAGE)]
    cases += [(int(et), e, s, int(LimitViolationType.CURRENT))
              for et, n in ((ViolationElementType.LINE, n_lines), (ViolationElementType.TRAFO, n_trafos))
              for e in range(n) for s in (1, 2)]
    for key in cases:
        value_n = by_key.get(key)
        base = 100.0 if value_n is None else value_n
        for value in list(base * (1 + rng.uniform(-0.05, 0.05, 20))) + [base]:
            expected = True if value_n is None else _ls2g_rule(t, key[3], value, value_n)
            assert kernel_reports(*key, value) == expected, (key, value)
            if value_n is not None:
                assert thr.to_report(key[3], value, value_n) == expected


def test_thresholds_validation():
    """lightsim2grid's checks: -inf or >= 0 (inf allowed), the two of a kind together."""
    assert not check_increase_thresholds(**{k: -INF for k in ALL_NAMES}).can_filter()
    assert ViolationIncreaseThresholds() == check_increase_thresholds(**{k: -INF for k in ALL_NAMES})
    assert check_increase_thresholds(**THRESHOLDS["min"]).can_filter()
    for kind in ("flow", "high_voltage", "low_voltage"):
        for given in ("_prop", "_abs"):
            t = {k: -INF for k in ALL_NAMES}
            t[kind + given] = 0.1
            with pytest.raises(ValueError, match="go together"):
                check_increase_thresholds(**t)
        for bad in (-0.1, math.nan, "x", None):
            t = {k: -INF for k in ALL_NAMES}
            t[kind + "_prop"], t[kind + "_abs"] = bad, INF
            with pytest.raises(ValueError, match="should be a number"):
                check_increase_thresholds(**t)


# --------------------------------------------------------------------------- GPU
def _grid() -> LSGrid:
    """IEEE 14 with violations in "n" of the three types: the even lines' side 1 limited at 0.95 x
    their base current (the others at 1.15 x), the buses below 1.04 pu with vmin just above
    their voltage, the others in [0.97, 1.05] x nominal (some generator buses above)."""
    import pandapower.networks as pn
    from lightsim2grid.network import init_from_pandapower

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        grid = init_from_pandapower(pn.case14())
    grid.change_algorithm("NR_KLU")
    V: np.ndarray = grid.ac_pf(np.ones(grid.total_bus(), dtype=complex), MAX_IT, TOL)
    assert V.shape[0] > 0
    i_or: np.ndarray = np.asarray(grid.get_line_res1()[3])
    i_ex: np.ndarray = np.asarray(grid.get_line_res2()[3])
    k1 = np.where(np.arange(len(i_or)) % 2 == 0, 0.95, 1.15)
    grid.set_line_current_limit_side1(k1 * i_or)
    grid.set_line_current_limit_side2(1.15 * i_ex)
    vn: np.ndarray = np.asarray(grid.get_bus_vn_kv())
    vm: np.ndarray = np.abs(np.asarray(grid.get_V()))
    low_bus = vm < 1.04
    grid.set_bus_voltage_limits(np.where(low_bus, (vm + 0.004) * vn, 0.97 * vn),
                                np.where(low_bus, 1.1 * vn, 1.05 * vn))
    return grid


def _solved_copy(grid: LSGrid) -> LSGrid:
    """A deep copy, solved again (a copy does not keep its solver's state)."""
    g = copy.deepcopy(grid)
    g.tell_solver_need_reset()
    V: np.ndarray = g.ac_pf(np.asarray(grid.get_V(), dtype=complex), MAX_IT, TOL)
    assert V.shape[0] > 0
    return g


def _keys(records: list[Any]) -> set[ViolationKey]:
    return {(int(v.element_type), int(v.element_id), int(v.side), int(v.violation_type)) for v in records}


def _ls2g(grid: LSGrid, thresholds: dict[str, float] | None) -> list[set[ViolationKey]]:
    """lightsim2grid's violations per N-1 line contingency, in line order."""
    from lightsim2grid.lightsim2grid_cpp import ContingencyAnalysisCPP

    if not hasattr(ContingencyAnalysisCPP, "set_violation_increase_thresholds"):
        pytest.skip("this lightsim2grid has no set_violation_increase_thresholds (PR #331, 1.3.2)")
    n_lines: int = len(grid.get_lines())
    ca = ContingencyAnalysisCPP(_solved_copy(grid))
    # flags first: toggling compute_limit_violations clears lightsim2grid's contingency list
    ca.compute_limit_violations = True
    if thresholds is not None:
        ca.set_violation_increase_thresholds(**thresholds)
    for line_id in range(n_lines):
        ca.add_n1(line_id)
    defaults: list[list[int]] = [sorted(int(x) for x in d) for d in ca.my_defaults()]
    order: list[int] = [defaults.index([b]) for b in range(n_lines)]
    ca.compute(np.asarray(grid.get_V(), dtype=complex), MAX_IT, TOL)
    rows: list[Any] = ca.get_violations()
    return [_keys(rows[i]) for i in order]


def _gpu(grid: LSGrid, thresholds: dict[str, float] | None, cls_name: str = "ContingencyAnalysisGPU",
         capacity: int = 128) -> Any:
    import gpusim2grid

    n_lines: int = len(grid.get_lines())
    obj = getattr(gpusim2grid, cls_name)(grid, nb_iter=MAX_IT, compute_limit_violations=True)
    obj.violation_capacity = capacity
    if thresholds is not None:
        obj.set_violation_increase_thresholds(**thresholds)
    if cls_name == "ContingencyAnalysisGPU":
        obj.add_contingencies_by_branch_id([[b] for b in range(n_lines)])
    else:
        load_p: np.ndarray = np.asarray(grid.get_load_target_p(), dtype=float)
        load_q: np.ndarray = np.array([ld.target_q_mvar for ld in grid.get_loads()], dtype=float)
        gen_p: np.ndarray = np.asarray(grid.get_gen_target_p(), dtype=float)
        obj.set_injections_from_elements(
            np.tile(load_p, (n_lines, 1)), np.tile(load_q, (n_lines, 1)), np.tile(gen_p, (n_lines, 1))
        )
        obj.set_topology([[b] for b in range(n_lines)])
    obj.compute(batch_size=n_lines)
    return obj


def _filtered_by_rule(rows: list[list[Any]], viol_n: list[Any], t: dict[str, float]) -> list[set[ViolationKey]]:
    """The unfiltered records ``rows`` with lightsim2grid's rule applied in Python."""
    value_n = {(int(v.element_type), int(v.element_id), int(v.side), int(v.violation_type)): v.value
               for v in viol_n}
    out: list[set[ViolationKey]] = []
    for row in rows:
        keep: set[ViolationKey] = set()
        for v in row:
            k = (int(v.element_type), int(v.element_id), int(v.side), int(v.violation_type))
            if k not in value_n or _ls2g_rule(t, k[3], v.value, value_n[k]):
                keep.add(k)
        out.append(keep)
    return out


@requires_gpu
def test_grid_has_violations_in_n():
    """The fixture is what the other tests need: "n" violations of each of the three types."""
    obj = _gpu(_grid(), None)
    types = {int(v.violation_type) for v in obj.get_violations_n()}
    assert types == {int(LimitViolationType.CURRENT), int(LimitViolationType.HIGH_VOLTAGE),
                     int(LimitViolationType.LOW_VOLTAGE)}


@requires_gpu
@pytest.mark.parametrize("name", list(THRESHOLDS))
@pytest.mark.parametrize("cls_name", ["ContingencyAnalysisGPU", "ScenarioSweepGPU"])
def test_matches_lightsim2grid(cls_name: str, name: str):
    """Every N-1 line contingency of the grid: the records lightsim2grid's
    ``ContingencyAnalysisCPP`` reports with the same thresholds; and the filter does leave some
    out (without it, lightsim2grid reports more)."""
    grid = _grid()
    ref = _ls2g(grid, THRESHOLDS[name])
    got = [_keys(r) for r in _gpu(grid, THRESHOLDS[name], cls_name).get_violations()]
    assert got == ref
    unfiltered = _ls2g(grid, None)
    assert all(g <= u for g, u in zip(got, unfiltered))
    assert sum(map(len, got)) < sum(map(len, unfiltered))


@requires_gpu
@pytest.mark.parametrize("name", ["prop", "min"])
@pytest.mark.parametrize("cls_name", ["ContingencyAnalysisGPU", "ScenarioSweepGPU"])
def test_is_the_rule_on_the_unfiltered_records(cls_name: str, name: str):
    """The records with the filter are the unfiltered ones the rule keeps, compared with the
    values of ``get_violations_n()``; ``get_violation_counts`` counts those only."""
    grid = _grid()
    t = THRESHOLDS[name]
    plain = _gpu(grid, None, cls_name)
    expected = _filtered_by_rule(plain.get_violations(), plain.get_violations_n(), t)
    obj = _gpu(grid, t, cls_name)
    assert [_keys(r) for r in obj.get_violations()] == expected
    counts = obj.get_violation_counts()
    for key, vt in (("current", LimitViolationType.CURRENT), ("high_voltage", LimitViolationType.HIGH_VOLTAGE),
                    ("low_voltage", LimitViolationType.LOW_VOLTAGE)):
        np.testing.assert_array_equal(counts[key], [sum(k[3] == vt for k in row) for row in expected])
    assert not obj.get_violations_truncated().any()


@requires_gpu
def test_capacity_keeps_the_most_severe_reported():
    """With room for one record per type, a row keeps the most severe of the violations
    REPORTED: a left-out violation of "n" never takes the slot. ``truncated`` says that some
    type had more than one reported."""
    grid = _grid()
    t = THRESHOLDS["min"]
    full = _gpu(grid, t)
    one = _gpu(grid, t, capacity=1)
    for row_full, row_one, trunc in zip(full.get_violations(), one.get_violations(),
                                        one.get_violations_truncated()):
        by_type: dict[int, list[Any]] = {}
        for v in row_full:
            by_type.setdefault(int(v.violation_type), []).append(v)
        expected = {(int(v.element_type), int(v.element_id), int(v.side), int(v.violation_type))
                    for vs in by_type.values()
                    for v in [max(vs, key=lambda v: abs(v.value / v.limit - 1.0))]}
        assert _keys(row_one) == expected
        assert bool(trunc) == any(len(vs) > 1 for vs in by_type.values())


@requires_gpu
@pytest.mark.parametrize("cls_name", ["ContingencyAnalysisGPU", "ScenarioSweepGPU"])
def test_default_and_clear(cls_name: str):
    """Default: everything reported, the thresholds read back as -inf. A call without argument
    removes the filter on the same object (the session's cutoffs are cleared), and the
    getter gives what was set."""
    grid = _grid()
    plain = _gpu(grid, None, cls_name)
    assert plain.get_violation_increase_thresholds() == {k: -INF for k in ALL_NAMES}
    ref = [_keys(r) for r in plain.get_violations()]

    obj = _gpu(grid, THRESHOLDS["never"], cls_name)
    assert obj.get_violation_increase_thresholds() == THRESHOLDS["never"]
    filtered = [_keys(r) for r in obj.get_violations()]
    assert filtered != ref
    obj.set_violation_increase_thresholds()
    obj.compute(batch_size=len(ref))
    assert [_keys(r) for r in obj.get_violations()] == ref
    obj.set_violation_increase_thresholds(**THRESHOLDS["never"])
    obj.compute(batch_size=len(ref))
    assert [_keys(r) for r in obj.get_violations()] == filtered
    # get_violations_n always lists the whole base case
    assert _keys(obj.get_violations_n()) == _keys(plain.get_violations_n())


@requires_gpu
def test_violations_n_checks_the_limits_given():
    """``get_violations_n`` (the values the filter compares with) checks the limits the batch
    checks: those given to ``set_limits``, not the grid's."""
    import gpusim2grid

    grid = _grid()
    ca = gpusim2grid.ContingencyAnalysisGPU(grid, nb_iter=MAX_IT, compute_limit_violations=True)
    vn: np.ndarray = np.asarray(grid.get_bus_vn_kv())
    n_bus: int = len(grid.get_V_solver())
    n_branches: int = len(grid.get_lines()) + len(grid.get_trafos())
    nan_b = np.full(n_branches, np.nan)
    # every bus above 0.9 x nominal violates, no current limit
    ca.set_limits(np.full(n_bus, 0.5 * vn.min()), np.full(n_bus, 0.9 * vn.min()), nan_b, nan_b,
                  len(grid.get_lines()))
    got = ca.get_violations_n()
    assert {int(v.violation_type) for v in got} == {int(LimitViolationType.HIGH_VOLTAGE)}
    assert len(got) == n_bus
