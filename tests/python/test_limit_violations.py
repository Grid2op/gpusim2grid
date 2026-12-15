# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""compute_limit_violations: fused on-device per-contingency voltage /
current / divergence check.

Mirrors lightsim2grid's ``ContingencyAnalysis.compute_limit_violations`` flag
(same name/semantics), but computed fused into each chunk's power flow on the
GPU rather than as a per-contingency CPU loop — see
``check_limit_violations_kernel`` (contingency/violation_kernels.cu) and
``ContingencyAnalysisSession::set_limits()``. Only a bounded, per-contingency
compact buffer (``O(n_contingencies * violation_capacity)``) is ever produced
for the batch case; the dense ``V_results``/``or_amps``/``ex_amps`` are never
required just to compute violations.

The pre-contingency ("n") case is a single voltage vector, not a batch, and
is computed in pure Python/numpy (``compute_violations_n``) — no GPU/memory
concern there, so it is exercised separately (and does not need
``requires_gpu``, though it's still guarded here since it lives in a
GPU-focused module for discoverability).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from _typing_helpers import nn

from conftest import requires_gpu

if TYPE_CHECKING:
    from gpusim2grid._typing import LSGrid
    from gpusim2grid.contingency_analysis import _ContingencyAnalysisSolver

pytestmark = requires_gpu


# ---------------------------------------------------------------------------
# Pure-numpy unit test of the classification math (no GPU needed)
# ---------------------------------------------------------------------------

def test_compute_violations_n_classification():
    """Hand-built synthetic case exercising every LimitViolationType,
    including the "not configured" (None) skip paths, with no GPU/grid."""
    from gpusim2grid.contingency_analysis._limit_violations import (
        LimitViolationType,
        ViolationElementType,
        compute_violations_n,
    )

    # 2-bus, 1-branch toy system. V in pu; bus_vn_kv chosen so vm_kv is
    # trivial to reason about (vn_kv=100 -> vm_kv = |V|*100).
    V = np.array([1.10 + 0j, 0.80 + 0j])          # bus 0: 110 kV, bus 1: 80 kV
    bus_vn_kv   = np.array([100.0, 100.0])
    bus_vmin_kv = np.array([90.0, np.nan])         # bus 0: no low-voltage violation; bus 1: unconfigured
    bus_vmax_kv = np.array([105.0, np.nan])        # bus 0: 110 > 105 -> HIGH_VOLTAGE

    branch_from = np.array([0])
    branch_to   = np.array([1])
    # yff_eff/yft_eff/ytf_eff/ytt_eff chosen so I_or is large enough to exceed limit_a1_ka;
    # keep it simple: a pure shunt-like self-admittance at "from", nothing
    # at "to" (I_or = yff_eff*V_from, I_ex = 0).
    yff_eff = np.array([1.0 + 0j])
    yft_eff = np.array([0.0 + 0j])
    ytf_eff = np.array([0.0 + 0j])
    ytt_eff = np.array([0.0 + 0j])
    sn_mva = 100.0
    limit_a1_ka = np.array([1e-6])   # guaranteed to be exceeded
    limit_a2_ka = np.array([np.nan]) # not configured -> no ex-side check

    violations = compute_violations_n(
        V, bus_vn_kv, bus_vmin_kv, bus_vmax_kv,
        branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff,
        limit_a1_ka, limit_a2_ka, sn_mva, n_lines=1)

    types_seen = {(v.element_type, v.violation_type) for v in violations}
    assert (ViolationElementType.BUS, LimitViolationType.HIGH_VOLTAGE) in types_seen
    assert (ViolationElementType.LINE, LimitViolationType.CURRENT) in types_seen
    # bus 1 has no limit configured (NaN/NaN) -> never reported
    assert not any(v.element_type == ViolationElementType.BUS and v.element_id == 1
                   for v in violations)
    # side/element_id sanity for the current violation
    cur = next(v for v in violations if v.violation_type == LimitViolationType.CURRENT)
    assert cur.element_id == 0 and cur.side == 1

    # DIVERGENCE (finite residual > tol) short-circuits everything else.
    diverged = compute_violations_n(
        V, bus_vn_kv, bus_vmin_kv, bus_vmax_kv,
        branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff,
        limit_a1_ka, limit_a2_ka, sn_mva, n_lines=1,
        residual=1.0, tol=1e-6)
    assert len(diverged) == 1
    assert diverged[0].element_type == ViolationElementType.GRID
    assert diverged[0].violation_type == LimitViolationType.DIVERGENCE
    assert diverged[0].element_id == -1
    assert diverged[0].value == 1.0 and diverged[0].limit == 1e-6

    # A NaN residual (solver ran but the result is unusable) is ALSO
    # DIVERGENCE, not silently dropped -- there is no NOT_SIMULATED path for
    # compute_violations_n (see its own docstring).
    nan_residual = compute_violations_n(
        V, bus_vn_kv, bus_vmin_kv, bus_vmax_kv,
        branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff,
        limit_a1_ka, limit_a2_ka, sn_mva, n_lines=1,
        residual=np.nan, tol=1e-6)
    assert len(nan_residual) == 1
    assert nan_residual[0].element_type == ViolationElementType.GRID
    assert nan_residual[0].violation_type == LimitViolationType.DIVERGENCE
    assert nan_residual[0].element_id == -1
    assert np.isnan(nan_residual[0].value) and nan_residual[0].limit == 1e-6

    # None limits (nothing configured at all) -> no violations, no crash.
    empty = compute_violations_n(
        V, bus_vn_kv, None, None,
        branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff,
        None, None, sn_mva, n_lines=1)
    assert empty == []


# ---------------------------------------------------------------------------
# GPU-backed helpers
# ---------------------------------------------------------------------------

def _build_solver(ieee14_grid: LSGrid, ieee14_base_case: dict[str, Any], cont_branch_ids: list[list[int]], *,
                  batch_size: int = 8, nb_iter: int = 10, violation_capacity: int = 16,
                  violation_tol: float = 1e-6) -> tuple[_ContingencyAnalysisSolver, int, int]:
    """Fresh _ContingencyAnalysisSolver (array API) for IEEE 14, branch data +
    contingencies set, NOT yet run(). Callers configure limits / run().
    """
    from gpusim2grid.contingency_analysis import _ContingencyAnalysisSolver

    from conftest import branch_data_arrays

    grid = ieee14_grid
    d = ieee14_base_case
    branch_data, n_lines, n_trafos = branch_data_arrays(grid)

    solver = _ContingencyAnalysisSolver(
        d["Ybus"], d["v_init"].copy(), d["Sbus"],
        d["slack"], d["slack_weights"], d["pv"], d["pq"],
        batch_size=batch_size, nb_iter=nb_iter, max_iter_base=10, tol_base=1e-6)
    solver.set_branch_data(*branch_data)
    solver.build_contingencies(cont_branch_ids)
    solver.violation_capacity = violation_capacity
    solver.violation_tol = violation_tol
    return solver, n_lines, n_trafos


@requires_gpu
def test_no_limits_configured_gives_empty_violations(ieee14_grid, ieee14_base_case):
    """Default case14 has no bus/branch limits configured anywhere: every
    converged contingency reports [], and converged() matches finite/small
    residuals."""
    cont_branch_ids = [[0], [1], [2]]
    solver, n_lines, _ = _build_solver(ieee14_grid, ieee14_base_case, cont_branch_ids)

    n_bus = ieee14_base_case["n_bus"]
    bus_vmin_kv = np.full(n_bus, np.nan)
    bus_vmax_kv = np.full(n_bus, np.nan)
    n_branches_total = solver._s.n_branches
    limit_a1_ka = np.full(n_branches_total, np.nan)
    limit_a2_ka = np.full(n_branches_total, np.nan)

    solver.set_limits(bus_vmin_kv, bus_vmax_kv, limit_a1_ka, limit_a2_ka, n_lines)
    solver.compute_limit_violations = True
    solver.run()

    converged = solver.converged()
    violations = solver.get_violations()
    assert len(violations) == len(cont_branch_ids)
    for c in range(len(cont_branch_ids)):
        if converged[c]:
            assert violations[c] == []
        else:
            # Either genuinely diverged (solved, residual > tol) or dropped
            # by the pre-check before ever being solved (residual == NaN) --
            # IEEE14 single-line trips may hit either, so accept both.
            assert len(violations[c]) == 1
            assert violations[c][0].violation_type.name in ("DIVERGENCE", "NOT_SIMULATED")


@requires_gpu
def test_tight_limits_reproduce_low_high_voltage_and_current(ieee14_grid, ieee14_base_case):
    """Deliberately tight, but derived-from-actual-values, limits reproduce a
    LOW_VOLTAGE, a HIGH_VOLTAGE and a CURRENT violation on the same
    contingency, with reported values matching the unconstrained dense path."""
    from gpusim2grid.contingency_analysis._limit_violations import LimitViolationType

    cont_branch_ids = [[0]]

    # Pass 1 (unconstrained): read the actual converged values to derive
    # guaranteed-to-violate thresholds (no fragile numeric luck).
    baseline, n_lines, _ = _build_solver(ieee14_grid, ieee14_base_case, cont_branch_ids)
    baseline.run()
    baseline.compute_flows()
    n_bus = ieee14_base_case["n_bus"]
    n_branches = baseline._s.n_branches
    V0 = baseline.V_results.to_numpy().reshape(1, n_bus)[0]
    or_amps0 = baseline.or_amps.to_numpy().reshape(1, n_branches)[0]
    vn_kv = ieee14_grid.get_bus_vn_kv()
    vm_kv0 = np.abs(V0) * vn_kv
    assert np.isfinite(baseline.residuals.to_numpy()[0]), "contingency 0 must converge for this test"

    bus_low, bus_high = 0, 1
    assert bus_low != bus_high
    # Use a branch NOT tripped by this contingency (a tripped branch's amps
    # are zeroed device-side, so its current would trivially never violate).
    branch_l = next(br for br in range(n_branches) if br not in cont_branch_ids[0])

    bus_vmin_kv = np.full(n_bus, np.nan)
    bus_vmax_kv = np.full(n_bus, np.nan)
    bus_vmin_kv[bus_low] = vm_kv0[bus_low] + 1.0     # observed is below this -> LOW_VOLTAGE
    bus_vmax_kv[bus_high] = vm_kv0[bus_high] - 1.0   # observed is above this -> HIGH_VOLTAGE

    limit_a1_ka = np.full(n_branches, np.nan)
    limit_a2_ka = np.full(n_branches, np.nan)
    or_ka0 = or_amps0 * 1e-3
    limit_a1_ka[branch_l] = or_ka0[branch_l] * 0.5   # guaranteed to be exceeded

    # Pass 2: same contingency, now with tight limits configured.
    solver, _, _ = _build_solver(ieee14_grid, ieee14_base_case, cont_branch_ids)
    solver.set_limits(bus_vmin_kv, bus_vmax_kv, limit_a1_ka, limit_a2_ka, n_lines)
    solver.compute_limit_violations = True
    solver.run()

    violations = solver.get_violations()[0]
    by_type = {v.violation_type: v for v in violations}
    assert LimitViolationType.LOW_VOLTAGE in by_type
    assert LimitViolationType.HIGH_VOLTAGE in by_type
    assert LimitViolationType.CURRENT in by_type

    # Current is checked before voltage in the kernel (thermal/current
    # violations are first-order, voltage second-order) -- the CURRENT entry
    # must appear before both voltage entries in get_violations()'s order.
    types_in_order = [v.violation_type for v in violations]
    assert types_in_order.index(LimitViolationType.CURRENT) < \
        types_in_order.index(LimitViolationType.LOW_VOLTAGE)
    assert types_in_order.index(LimitViolationType.CURRENT) < \
        types_in_order.index(LimitViolationType.HIGH_VOLTAGE)

    lv = by_type[LimitViolationType.LOW_VOLTAGE]
    assert lv.element_id == bus_low
    np.testing.assert_allclose(lv.value, vm_kv0[bus_low], rtol=1e-5)

    hv = by_type[LimitViolationType.HIGH_VOLTAGE]
    assert hv.element_id == bus_high
    np.testing.assert_allclose(hv.value, vm_kv0[bus_high], rtol=1e-5)

    cur = by_type[LimitViolationType.CURRENT]
    assert cur.side == 1
    np.testing.assert_allclose(cur.value, or_ka0[branch_l], rtol=1e-5)

    # Uncapped per-type totals agree with the detail-record counts (nothing
    # was truncated in this test: 1 low + 1 high + 1 current).
    counts = solver.get_violation_counts()
    assert counts["low_voltage"][0] == 1
    assert counts["high_voltage"][0] == 1
    assert counts["current"][0] == 1


@requires_gpu
def test_diverged_via_tight_violation_tol(ieee14_grid, ieee14_base_case):
    """An absurdly tight violation_tol turns every (otherwise converged)
    contingency into a single GRID/DIVERGENCE entry -- isolates the
    divergence path from actual solver (non-)convergence, precision-agnostic."""
    from gpusim2grid.contingency_analysis._limit_violations import (
        LimitViolationType,
        ViolationElementType,
    )

    cont_branch_ids = [[0], [1]]
    solver, n_lines, _ = _build_solver(ieee14_grid, ieee14_base_case, cont_branch_ids,
                                      violation_tol=1e-30)
    n_bus = ieee14_base_case["n_bus"]
    n_branches = solver._s.n_branches
    solver.set_limits(np.full(n_bus, np.nan), np.full(n_bus, np.nan),
                      np.full(n_branches, np.nan), np.full(n_branches, np.nan), n_lines)
    solver.compute_limit_violations = True
    solver.run()

    residuals = solver.residuals.to_numpy()
    violations = solver.get_violations()
    for c in range(len(cont_branch_ids)):
        assert len(violations[c]) == 1
        v = violations[c][0]
        assert v.element_type == ViolationElementType.GRID
        assert v.violation_type == LimitViolationType.DIVERGENCE
        assert v.element_id == -1
        np.testing.assert_allclose(v.value, residuals[c], rtol=1e-6)
        assert v.limit == pytest.approx(1e-30)


@requires_gpu
def test_truncation(ieee14_grid, ieee14_base_case):
    """violation_capacity=1 with >=2 simultaneous violations: truncated flag
    set, and the one kept record is a valid (not garbage) entry."""
    cont_branch_ids = [[0]]
    baseline, n_lines, _ = _build_solver(ieee14_grid, ieee14_base_case, cont_branch_ids)
    # Read n_branches BEFORE run(): once solver_ exists, n_branches() reports
    # the driver's own n_branches_, which is only populated by a driver-level
    # branch-data upload (compute_flows() or the compute_limit_violations
    # path) -- neither of which this baseline run triggers.
    n_branches = baseline._s.n_branches
    baseline.run()
    n_bus = ieee14_base_case["n_bus"]
    V0 = baseline.V_results.to_numpy().reshape(1, n_bus)[0]
    assert np.all(np.isfinite(V0)), "contingency 0 must converge for this test"
    vn_kv = ieee14_grid.get_bus_vn_kv()
    vm_kv0 = np.abs(V0) * vn_kv

    # Tight vmax on every bus -> every bus violates HIGH_VOLTAGE.
    bus_vmax_kv = vm_kv0 - 1.0
    bus_vmin_kv = np.full(n_bus, np.nan)

    solver, _, _ = _build_solver(ieee14_grid, ieee14_base_case, cont_branch_ids,
                                 violation_capacity=1)
    solver.set_limits(bus_vmin_kv, bus_vmax_kv,
                      np.full(n_branches, np.nan), np.full(n_branches, np.nan), n_lines)
    solver.compute_limit_violations = True
    solver.run()

    assert n_bus > 1, "need >=2 violations to exercise truncation with capacity=1"
    truncated = solver.get_violations_truncated()
    assert truncated[0]
    violations = solver.get_violations()[0]
    assert len(violations) == 1
    assert violations[0].violation_type.name == "HIGH_VOLTAGE"

    # The uncapped per-type totals must stay exact (every bus violates
    # HIGH_VOLTAGE here) even though the detail-record buffer only kept 1 --
    # this is the whole point of tracking them separately from
    # get_violation_count()/get_violations(), which are capped at K.
    counts = solver.get_violation_counts()
    assert counts["high_voltage"][0] == n_bus
    assert counts["low_voltage"][0] == 0
    assert counts["current"][0] == 0


@requires_gpu
def test_truncation_keeps_most_severe_per_type(ieee14_grid, ieee14_base_case):
    """violation_capacity is per TYPE: with several violations of each type,
    the kept records are, for CURRENT, LOW_VOLTAGE and HIGH_VOLTAGE each, the
    violation_capacity of largest |value / limit - 1|, most severe first, the
    types one after the other in that order -- checked against an uncapped
    run of the same batch."""
    from gpusim2grid.contingency_analysis import LimitViolationType
    cont_branch_ids = [[0], [3], [5]]
    baseline, n_lines, _ = _build_solver(ieee14_grid, ieee14_base_case, cont_branch_ids)
    n_branches = baseline._s.n_branches
    baseline.run()
    n_bus = ieee14_base_case["n_bus"]
    V0 = baseline.V_results.to_numpy().reshape(len(cont_branch_ids), n_bus)[0]
    assert np.all(np.isfinite(V0))
    vm_kv0 = np.abs(V0) * ieee14_grid.get_bus_vn_kv()

    # even buses: vmax below the solved voltage, odd ones: vmin above it, each
    # by a different margin (so every row has several of both, no tie)
    rng = np.random.default_rng(0)
    bus_vmin_kv = np.full(n_bus, np.nan)
    bus_vmax_kv = np.full(n_bus, np.nan)
    even, odd = np.arange(0, n_bus, 2), np.arange(1, n_bus, 2)
    bus_vmax_kv[even] = vm_kv0[even] * (1. - rng.uniform(0.01, 0.2, even.size))
    bus_vmin_kv[odd] = vm_kv0[odd] * (1. + rng.uniform(0.01, 0.2, odd.size))
    # tiny, varied current limits: most branch ends violate
    limit_a1_ka = rng.uniform(1e-3, 5e-2, n_branches)
    limit_a2_ka = rng.uniform(1e-3, 5e-2, n_branches)

    def run(capacity: int) -> _ContingencyAnalysisSolver:
        solver, _, _ = _build_solver(ieee14_grid, ieee14_base_case, cont_branch_ids,
                                     violation_capacity=capacity)
        solver.set_limits(bus_vmin_kv, bus_vmax_kv, limit_a1_ka, limit_a2_ka, n_lines)
        solver.compute_limit_violations = True
        solver.run()
        return solver

    full = run(n_bus + 2 * n_branches)   # nothing dropped
    assert not full.get_violations_truncated().any()
    K = 2
    capped = run(K)
    trunc = capped.get_violations_truncated()
    order = [LimitViolationType.CURRENT, LimitViolationType.LOW_VOLTAGE,
             LimitViolationType.HIGH_VOLTAGE]
    def sev(v: Any) -> float:
        return abs(v.value / v.limit - 1.)

    def key(v: Any) -> tuple[int, int, int, int]:
        return (int(v.element_type), v.element_id, v.side, int(v.violation_type))

    for r, (all_rows, kept) in enumerate(zip(full.get_violations(), capped.get_violations(), strict=False)):
        expected, n_of = [], []
        for t in order:
            of_type = [v for v in all_rows if v.violation_type == t]
            n_of.append(len(of_type))
            expected += sorted(of_type, key=sev, reverse=True)[:K]
        assert min(n_of) > K, f"row {r}: the test needs more than K violations of each type"
        assert [key(v) for v in kept] == [key(v) for v in expected], f"row {r}"
        np.testing.assert_allclose([v.value for v in kept], [v.value for v in expected], rtol=1e-9)
        assert trunc[r]
    # the exact per-type totals do not depend on the capacity
    for name, got in capped.get_violation_counts().items():
        np.testing.assert_array_equal(got, full.get_violation_counts()[name])


_TYPE_ORDER: tuple[str, ...] = ("CURRENT", "LOW_VOLTAGE", "HIGH_VOLTAGE")


def _scan_key(v: Any, n_lines: int) -> int:
    """The kernel's scan order inside a type: branch (lines then trafos) then
    side for CURRENT, bus for the voltage types."""
    if v.violation_type.name == "CURRENT":
        br = v.element_id + (n_lines if v.element_type.name == "TRAFO" else 0)
        return 2 * br + (v.side - 1)
    return v.element_id


def _ranked(records: Sequence[Any], n_lines: int, K: int | None = None) -> list[Any]:
    """The documented record order: types CURRENT, LOW_VOLTAGE, HIGH_VOLTAGE,
    each sorted by |value/limit - 1| largest first, ties in scan order, the K
    first of each type kept (all of them with K=None)."""
    out: list[Any] = []
    for t in _TYPE_ORDER:
        of_type = [v for v in records if v.violation_type.name == t]
        with np.errstate(divide="ignore"):
            of_type.sort(key=lambda v: (-abs(np.float64(v.value) / v.limit - 1.),
                                        _scan_key(v, n_lines)))
        out += of_type if K is None else of_type[:K]
    return out


def _record_key(v: Any) -> tuple[int, int, int, int]:
    return (int(v.element_type), v.element_id, v.side, int(v.violation_type))


# threads per block of check_limit_violations_kernel (VIOL_BLOCK, violation_kernels.cuh)
VIOL_BLOCK = 256


@requires_gpu
def test_truncation_ties_keep_scan_order(ieee14_grid, ieee14_base_case, solver_atol, residual_atol):
    """Equal severities are kept, and ranked, in scan order. A 0 kA limit
    gives a CURRENT severity of +inf, vmax = 0 a HIGH_VOLTAGE one of +inf and
    vmin = +inf a LOW_VOLTAGE one of exactly 1, so each type has a run of ties
    at the top, the other elements (finite margins) below it. With K inside
    the tie run the kept records are its first K in scan order; with K past
    it, the whole run then the most severe of the rest -- K = 2 is inside every
    type's run, the next K past the voltage runs only, the last past the CURRENT
    run too. Every bus violates on every row, and a type is truncated exactly
    when it has more than K records."""
    cont_branch_ids = [[0], [3], [5]]
    baseline, n_lines, _ = _build_solver(ieee14_grid, ieee14_base_case, cont_branch_ids,
                                         violation_tol=residual_atol)
    n_branches = baseline._s.n_branches
    baseline.run()
    n_bus = ieee14_base_case["n_bus"]
    V0 = baseline.V_results.to_numpy().reshape(len(cont_branch_ids), n_bus)[0]
    assert np.all(np.isfinite(V0))
    vm_kv0 = np.abs(V0) * ieee14_grid.get_bus_vn_kv()

    rng = np.random.default_rng(1)
    even, odd = np.arange(0, n_bus, 2), np.arange(1, n_bus, 2)
    bus_vmin_kv = np.full(n_bus, np.nan)
    bus_vmax_kv = np.full(n_bus, np.nan)
    bus_vmax_kv[even] = vm_kv0[even] * (1. - rng.uniform(0.01, 0.2, even.size))
    bus_vmax_kv[even[::2]] = 0.               # HIGH_VOLTAGE ties at +inf
    bus_vmin_kv[odd] = vm_kv0[odd] * (1. + rng.uniform(0.01, 0.2, odd.size))
    bus_vmin_kv[odd[::2]] = np.inf            # LOW_VOLTAGE ties at 1
    limit_a1_ka = rng.uniform(1e-3, 5e-2, n_branches)
    limit_a2_ka = rng.uniform(1e-3, 5e-2, n_branches)
    limit_a1_ka[1::3] = 0.                    # CURRENT ties at +inf
    limit_a2_ka[::4] = 0.

    def run(capacity: int) -> _ContingencyAnalysisSolver:
        solver, _, _ = _build_solver(ieee14_grid, ieee14_base_case, cont_branch_ids,
                                     violation_capacity=capacity,
                                     violation_tol=residual_atol)
        solver.set_limits(bus_vmin_kv, bus_vmax_kv, limit_a1_ka, limit_a2_ka, n_lines)
        solver.compute_limit_violations = True
        solver.run()
        return solver

    full = run(n_bus + 2 * n_branches)
    assert not full.get_violations_truncated().any()
    counts = full.get_violation_counts()
    # every bus violates
    np.testing.assert_array_equal(counts["low_voltage"] + counts["high_voltage"], n_bus)
    n_ties = [len(odd[::2]), len(even[::2])]   # LOW, HIGH ties per row
    n_current_ties = max(sum(1 for v in row if v.violation_type.name == "CURRENT" and v.limit == 0.)
                         for row in full.get_violations())
    assert n_current_ties > max(n_ties) + 2
    for K in (2, max(n_ties) + 2, n_current_ties + 2):
        capped = run(K)
        for r, (all_rows, kept) in enumerate(zip(full.get_violations(), capped.get_violations(),
                                                 strict=False)):
            assert all_rows, f"row {r} must converge with violations"
            # the uncapped list is itself in the documented order
            assert [_record_key(v) for v in all_rows] == \
                [_record_key(v) for v in _ranked(all_rows, n_lines)], f"row {r}"
            expected = _ranked(all_rows, n_lines, K)
            assert [_record_key(v) for v in kept] == [_record_key(v) for v in expected], \
                f"row {r}, K={K}"
            # two sessions agree to rounding only
            np.testing.assert_allclose([v.value for v in kept], [v.value for v in expected],
                                       rtol=solver_atol)
            np.testing.assert_array_equal([v.limit for v in kept], [v.limit for v in expected])
        for name, got in capped.get_violation_counts().items():
            np.testing.assert_array_equal(got, full.get_violation_counts()[name])
        over = np.max([counts[k] for k in ("low_voltage", "high_voltage", "current")], axis=0) > K
        np.testing.assert_array_equal(capped.get_violations_truncated(), over)


@pytest.fixture(scope="module")
def case300() -> tuple[LSGrid, dict[str, Any]]:
    """pandapower case300 (300 buses, 411 branches): more elements than one
    block of the violation kernel has threads."""
    import warnings

    import pandapower.networks as pn
    from lightsim2grid.lightsim2grid_cpp import AlgorithmType
    from lightsim2grid.network import init_from_pandapower
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = init_from_pandapower(pn.case300())
    grid.change_algorithm(AlgorithmType.NR_KLU)
    n_bus = grid.get_bus_vn_kv().shape[0]
    v_init = grid.dc_pf(np.ones(n_bus, dtype=complex), 1, 1e-6)
    assert grid.ac_pf(v_init.copy(), 30, 1e-8).shape[0] == n_bus
    slack = grid.get_slack_ids()
    slack_weights = np.zeros(n_bus)
    slack_weights[slack] = 1.0 / slack.shape[0]
    d = {"n_bus": n_bus, "Ybus": grid.get_Ybus_solver().copy(),
         "Sbus": grid.get_Sbus_solver().copy(), "pv": grid.get_pv(), "pq": grid.get_pq(),
         "slack": slack, "slack_weights": slack_weights, "v_init": v_init}
    return grid, d


@requires_gpu
def test_truncation_multi_tile_matches_numpy(case300, solver_atol, residual_atol):
    """A grid with more buses and branches than the kernel's block has
    threads: every row's uncapped records are compute_violations_n's on that
    row's voltages (tripped branch excluded) -- up to the elements within
    rounding of their limit, which either may report -- in the documented
    order, and the capped ones are their K most severe per type."""
    from gpusim2grid.contingency_analysis._limit_violations import compute_violations_n

    from conftest import branch_data_arrays
    grid, d = case300
    # an FP32 Newton stalls a few times residual_atol above it on case300
    violation_tol = 10. * residual_atol
    branch_data, n_lines, _ = branch_data_arrays(grid)
    cont_branch_ids = [[1], [8], [14], [n_lines + 27]]   # none disconnects the grid
    baseline, _, _ = _build_solver(grid, d, cont_branch_ids, batch_size=4,
                                   violation_tol=violation_tol)
    n_branches = baseline._s.n_branches
    assert n_branches > VIOL_BLOCK and d["n_bus"] > VIOL_BLOCK
    baseline.run()
    n_bus = d["n_bus"]
    V = baseline.V_results.to_numpy().reshape(len(cont_branch_ids), n_bus)
    assert np.all(np.isfinite(V)) and np.all(baseline.converged()), "every row must converge for this test"
    vn_kv = grid.get_bus_vn_kv()
    vm_kv0 = np.abs(V[0]) * vn_kv

    rng = np.random.default_rng(2)
    bus_vmin_kv = vm_kv0 * (1. + rng.uniform(-0.05, 0.05, n_bus))
    bus_vmax_kv = vm_kv0 * (1. + rng.uniform(-0.05, 0.05, n_bus))
    bus_vmax_kv[bus_vmax_kv < bus_vmin_kv] = np.nan
    bus_vmin_kv[rng.random(n_bus) < 0.1] = np.nan
    limit_a1_ka = rng.uniform(0., 0.5, n_branches)
    limit_a2_ka = rng.uniform(0., 0.5, n_branches)
    limit_a1_ka[rng.random(n_branches) < 0.1] = np.nan

    def run(capacity: int) -> _ContingencyAnalysisSolver:
        solver, _, _ = _build_solver(grid, d, cont_branch_ids, batch_size=4,
                                     violation_capacity=capacity, violation_tol=violation_tol)
        solver.set_limits(bus_vmin_kv, bus_vmax_kv, limit_a1_ka, limit_a2_ka, n_lines)
        solver.compute_limit_violations = True
        solver.run()
        return solver

    full = run(n_bus + 2 * n_branches)
    assert not full.get_violations_truncated().any()
    sn_mva = branch_data[-1]
    for r, all_rows in enumerate(full.get_violations()):
        a1, a2 = limit_a1_ka.copy(), limit_a2_ka.copy()
        a1[cont_branch_ids[r]] = np.nan
        a2[cont_branch_ids[r]] = np.nan
        ref = compute_violations_n(V[r], vn_kv, bus_vmin_kv, bus_vmax_kv, *branch_data[:6],
                                   a1, a2, sn_mva, n_lines)
        ref = {_record_key(v): v for v in ref}
        got = {_record_key(v): v for v in all_rows}
        assert len(got) == len(all_rows)
        # an element within rounding of its limit may be on either side: what violates
        # limits tightened by m is reported, what is reported violates limits loosened by m
        m = 10. * solver_atol
        strict = {_record_key(v) for v in compute_violations_n(
            V[r], vn_kv, bus_vmin_kv * (1. + m), bus_vmax_kv * (1. - m), *branch_data[:6],
            a1 * (1. - m), a2 * (1. - m), sn_mva, n_lines)}
        loose = {_record_key(v) for v in compute_violations_n(
            V[r], vn_kv, bus_vmin_kv * (1. - m), bus_vmax_kv * (1. + m), *branch_data[:6],
            a1 * (1. + m), a2 * (1. + m), sn_mva, n_lines)}
        assert strict <= set(got) <= loose, f"row {r}"
        ref = {k: v for k, v in ref.items() if k in got}
        for k, v in got.items():
            # a branch current is a difference of two products: FP32 loses digits there
            np.testing.assert_allclose(v.value, ref[k].value, rtol=solver_atol, atol=solver_atol)
        assert [_record_key(v) for v in all_rows] == \
            [_record_key(v) for v in _ranked(all_rows, n_lines)], f"row {r}"
    counts = full.get_violation_counts()
    assert min(counts["current"].min(), counts["low_voltage"].min(),
               counts["high_voltage"].min()) > 20
    for K in (1, 5, 20):
        capped = run(K)
        for r, (all_rows, kept) in enumerate(zip(full.get_violations(), capped.get_violations(),
                                                 strict=False)):
            expected = _ranked(all_rows, n_lines, K)
            assert [_record_key(v) for v in kept] == [_record_key(v) for v in expected], \
                f"row {r}, K={K}"
            np.testing.assert_allclose([v.value for v in kept], [v.value for v in expected],
                                       rtol=solver_atol)
        for name, got in capped.get_violation_counts().items():
            np.testing.assert_array_equal(got, counts[name])
        assert capped.get_violations_truncated().all()


@requires_gpu
def test_compute_limit_violations_clear_on_change(ieee14_grid, ieee14_base_case):
    """Mirrors lightsim2grid's set_compute_limit_violations: no-op if
    unchanged, else clears previous results; get_violation_*() raises after
    the flag is toggled off until the next run()."""
    cont_branch_ids = [[0]]
    solver, n_lines, _ = _build_solver(ieee14_grid, ieee14_base_case, cont_branch_ids)
    n_bus = ieee14_base_case["n_bus"]
    n_branches = solver._s.n_branches
    solver.set_limits(np.full(n_bus, np.nan), np.full(n_bus, np.nan),
                      np.full(n_branches, np.nan), np.full(n_branches, np.nan), n_lines)

    solver.compute_limit_violations = True
    solver.run()
    solver.get_violations()   # does not raise

    solver.compute_limit_violations = False
    with pytest.raises(RuntimeError):
        solver.get_violations()

    solver.compute_limit_violations = True
    with pytest.raises(Exception):  # noqa: B017  # the binding's C++ exception, whichever type pybind maps it to
        # limits/results were cleared by the flag toggle; get_violation_* on
        # the C++ session raises until run() is called again.
        solver._s.get_violation_count()

    solver.run()
    solver.get_violations()   # works again after re-running


@requires_gpu
def test_handle_disconnected_grid_masks_excluded_from_violations(solver_atol):
    """A masked (islanded, frozen) bus never appears in get_violations() for
    the contingency that masks it, even with a limit tight enough that it
    would otherwise trivially violate -- the fused kernel's NaN-propagation
    exclusion (see check_limit_violations_kernel) verified end-to-end through
    the actual device masking path, not just the classification math."""
    from gpusim2grid import ContingencyAnalysisGPU
    from gpusim2grid._gpusim2grid import have_ls2g_bridge

    from test_handle_disconnected_grid import _solved_spur_grid

    if not have_ls2g_bridge:
        pytest.skip("handle_disconnected_grid needs the lightsim2grid C++ bridge")

    grid, n_bus, spur_line_id, spur_bus = _solved_spur_grid(distributed_slack=False)

    ca = ContingencyAnalysisGPU(grid, handle_disconnected_grid=True,
                                precision=None, nb_iter=15, tol_base=1e-10)
    n_lines = len(grid.get_lines())
    n_branches = nn(ca.n_branches)
    # Tight vmin high enough to violate every live bus AND the masked bus (if
    # it were checked) -- the masked bus's NaN voltage must exclude it.
    bus_vmin_kv = np.full(n_bus, 1e6)   # kV -- absurdly high, guaranteed "violation" if checked
    bus_vmax_kv = np.full(n_bus, np.nan)
    limit_a1_ka = np.full(n_branches, np.nan)
    limit_a2_ka = np.full(n_branches, np.nan)
    ca.solver._s.set_limits(bus_vmin_kv, bus_vmax_kv, limit_a1_ka, limit_a2_ka, n_lines)
    ca.compute_limit_violations = True

    ca.add_contingencies_by_branch_id([[int(spur_line_id)]])
    ca.compute(batch_size=8)

    assert np.isfinite(ca.last_residuals()[0]), "masked contingency must actually be solved, not skipped"
    violations = ca.get_violations()[0]
    assert not any(v.element_id == spur_bus for v in violations), \
        "masked (islanded) bus must be excluded from violations, not reported"
    # Every OTHER bus legitimately violates the absurd vmin.
    other_buses = {v.element_id for v in violations if v.violation_type.name == "LOW_VOLTAGE"}
    assert spur_bus not in other_buses
    assert len(other_buses) >= 1, \
        "the absurd vmin must still flag the live buses -- an empty violation " \
        "list would make the exclusion check above vacuous"


@requires_gpu
def test_not_simulated_contingency_reports_grid_entry():
    """With handle_disconnected_grid OFF (default), a contingency that would
    disconnect the grid is dropped by the pre-check before ever reaching
    check_limit_violations_kernel (residual/V stay NaN -- see
    test_handle_disconnected_grid.test_flag_off_skips_the_contingency).
    get_violations() must surface this as a single GRID/NOT_SIMULATED entry
    (value=limit=nan, the solver was never invoked), not silently as []."""
    from gpusim2grid import ContingencyAnalysisGPU
    from gpusim2grid._gpusim2grid import have_ls2g_bridge
    from gpusim2grid.contingency_analysis._limit_violations import (
        LimitViolationType,
        ViolationElementType,
    )

    from test_handle_disconnected_grid import _solved_spur_grid

    if not have_ls2g_bridge:
        pytest.skip("this setup needs the lightsim2grid C++ bridge")

    grid, n_bus, spur_line_id, _ = _solved_spur_grid(distributed_slack=False)

    ca = ContingencyAnalysisGPU(grid, handle_disconnected_grid=False,
                                precision=None, nb_iter=15, tol_base=1e-10)
    n_lines = len(grid.get_lines())
    n_branches = nn(ca.n_branches)
    ca.solver._s.set_limits(np.full(n_bus, np.nan), np.full(n_bus, np.nan),
                            np.full(n_branches, np.nan), np.full(n_branches, np.nan),
                            n_lines)
    ca.compute_limit_violations = True

    ca.add_contingencies_by_branch_id([[int(spur_line_id)]])
    ca.compute(batch_size=8)

    assert np.isnan(ca.last_residuals()[0]), "contingency must be pre-check-dropped, not solved"
    violations = ca.get_violations()[0]
    assert len(violations) == 1
    v = violations[0]
    assert v.element_type == ViolationElementType.GRID
    assert v.violation_type == LimitViolationType.NOT_SIMULATED
    assert v.element_id == -1
    assert np.isnan(v.value) and np.isnan(v.limit)


@requires_gpu
def test_set_limits_from_grid_without_configured_limits(ieee14_base_case):
    """A grid whose current limits were never configured (lightsim2grid then
    returns EMPTY limit vectors, not NaN-filled ones) must still give
    n_lines + n_trafos NaN entries, so set_limits_from_grid() works and the
    fused check reports no violation."""
    from gpusim2grid import ContingencyAnalysisGPU, ScenarioSweepGPU
    grid = ieee14_base_case["grid"]
    n_branch = len(grid.get_lines()) + len(grid.get_trafos())
    sw = ScenarioSweepGPU(grid, nb_iter=6, tol_base=1e-10)
    _, _, a1, a2, n_lines = sw._extract_limits_arrays()
    assert a1.shape == (n_branch,) and a2.shape == (n_branch,)
    assert np.all(np.isnan(a1)) and np.all(np.isnan(a2))
    assert n_lines == len(grid.get_lines())
    sw.set_limits_from_grid()
    sw.compute_limit_violations = True
    load_p, load_q = grid.get_loads_res_full()[:2]
    gen_p = np.asarray(grid.get_gen_target_p())
    rep = lambda a: np.repeat(np.asarray(a)[None, :], 2, axis=0)   # noqa: E731
    sw.set_injections_from_elements(rep(load_p), rep(load_q), rep(gen_p))
    sw.compute(batch_size=2)
    assert sw.get_violations() == [[], []]
    # the constructor-time path (bridge factory) must accept it too
    ca = ContingencyAnalysisGPU(grid, nb_iter=6, tol_base=1e-10, compute_limit_violations=True)
    assert ca is not None


# ---------------------------------------------------------------------------
# violation_rel_tol: a value ON its limit up to rounding is not a violation
# ---------------------------------------------------------------------------

def _is_fp32() -> bool:
    try:
        from gpusim2grid._gpusim2grid import is_fp32 as _fp32
        return bool(_fp32)
    except ImportError:
        return False


def test_compute_violations_n_rel_tol():
    """the numpy "n" check applies the same relative margin as the kernel and
    lightsim2grid: v > vmax*(1+tol), v < vmin*(1-tol), ka > limit*(1+tol)."""
    from gpusim2grid.contingency_analysis._limit_violations import compute_violations_n

    V = np.array([1.0 + 0j, 1.0 + 0j])
    vn = np.array([100.0, 100.0])
    z = np.array([0.0 + 0j])
    yff = np.array([1.0 + 0j])
    # the current the check computes on side 1, harvested with a limit it exceeds
    ka = compute_violations_n(V, vn, None, None, np.array([0]), np.array([1]),
                              yff, z, z, z, np.array([1e-9]), np.array([np.nan]),
                              100.0, 1)[0].value
    # bus 0 is 5e-10 above its vmax, bus 1 5e-10 below its vmin, the branch
    # 5e-10 above its limit: all within the default 1e-9
    vmax = np.array([100.0 / (1. + 5e-10), np.nan])
    vmin = np.array([np.nan, 100.0 / (1. - 5e-10)])
    lim1 = np.array([ka / (1. + 5e-10)])
    args = (V, vn, vmin, vmax, np.array([0]), np.array([1]), yff, z, z, z,
            lim1, np.array([np.nan]), 100.0, 1)
    assert compute_violations_n(*args) == []
    strict = compute_violations_n(*args, rel_tol=0.)
    assert sorted(v.violation_type.name for v in strict) == ["CURRENT", "HIGH_VOLTAGE", "LOW_VOLTAGE"]
    assert len(compute_violations_n(*args, rel_tol=1e-10)) == 3


@requires_gpu
def test_violation_rel_tol_on_the_limit(ieee14_grid, ieee14_base_case):
    """the fused kernel: a LOW_VOLTAGE, a HIGH_VOLTAGE and a CURRENT placed
    5e-10 (relative) past their limits are not reported with the default
    violation_rel_tol (1e-9) and are with 0 (bare strict comparison) or a
    smaller tolerance. The values are harvested from the kernel itself, so
    they are exactly what it compares."""
    from gpusim2grid.contingency_analysis._limit_violations import LimitViolationType
    if _is_fp32():
        pytest.skip("an FP32 build cannot resolve a 5e-10 relative margin")

    cont = [[0]]
    n_bus = ieee14_base_case["n_bus"]
    bus_low, bus_high = 0, 1

    def run(vmin: Any, vmax: Any, lim1: Any, rel_tol: float | None = None) -> tuple[list[Any], int]:
        solver, n_lines, _ = _build_solver(ieee14_grid, ieee14_base_case, cont)
        n_br = solver._s.n_branches
        if rel_tol is not None:
            solver.violation_rel_tol = rel_tol
        solver.set_limits(vmin, vmax, lim1, np.full(n_br, np.nan), n_lines)
        solver.compute_limit_violations = True
        solver.run()
        return solver.get_violations()[0], n_br

    # harvest: limits every value clearly violates
    solver, _, _ = _build_solver(ieee14_grid, ieee14_base_case, cont)
    n_br = solver._s.n_branches
    branch_l = next(br for br in range(n_br) if br not in cont[0])
    vmin = np.full(n_bus, np.nan)
    vmax = np.full(n_bus, np.nan)
    vmin[bus_low] = 1e6
    vmax[bus_high] = 1e-6
    lim1 = np.full(n_br, np.nan)
    lim1[branch_l] = 1e-9
    viol, _ = run(vmin, vmax, lim1)
    got = {(v.violation_type, v.element_id): v.value for v in viol}
    v_low = got[(LimitViolationType.LOW_VOLTAGE, bus_low)]
    v_high = got[(LimitViolationType.HIGH_VOLTAGE, bus_high)]
    ka = next(v.value for v in viol if v.violation_type == LimitViolationType.CURRENT
              and v.side == 1)

    # 5e-10 past each limit
    vmin[bus_low] = v_low / (1. - 5e-10)
    vmax[bus_high] = v_high / (1. + 5e-10)
    lim1[branch_l] = ka / (1. + 5e-10)
    kinds = lambda viol: sorted(v.violation_type.name for v in viol)  # noqa: E731
    assert run(vmin, vmax, lim1)[0] == [], "within the default 1e-9"
    assert kinds(run(vmin, vmax, lim1, rel_tol=0.)[0]) == ["CURRENT", "HIGH_VOLTAGE", "LOW_VOLTAGE"]
    assert kinds(run(vmin, vmax, lim1, rel_tol=1e-10)[0]) == ["CURRENT", "HIGH_VOLTAGE", "LOW_VOLTAGE"]
    # on the limit as harvested: two sessions agree only to ~1e-15 (batched
    # reductions), so a bare strict comparison may flip either way -- exactly
    # the flip the default tolerance absorbs
    vmin[bus_low], vmax[bus_high], lim1[branch_l] = v_low, v_high, ka
    assert run(vmin, vmax, lim1)[0] == []


@requires_gpu
def test_violation_rel_tol_property():
    """default 1e-9 (lightsim2grid's), validated to [0, 1[ on the engine and
    the facade, and the facade forwards it (also to get_violations_n)."""
    import pandapower.networks as pn
    from lightsim2grid.network import init_from_pandapower

    from gpusim2grid import ContingencyAnalysisGPU, ScenarioSweepGPU

    grid = init_from_pandapower(pn.case14())
    V = grid.ac_pf(np.ones(len(grid.get_bus_vn_kv()), dtype=complex), 10, 1e-8)
    assert V.shape[0] > 0
    for cls in (ContingencyAnalysisGPU, ScenarioSweepGPU):
        obj = cls(grid, compute_limit_violations=True)
        assert obj.violation_rel_tol == 1e-9
        assert obj.solver.violation_rel_tol == 1e-9
        for bad in (-1e-9, 1., 2.):
            with pytest.raises(ValueError):
                obj.violation_rel_tol = bad
        obj.violation_rel_tol = 0.
        assert obj.solver.violation_rel_tol == 0.
        assert obj.solver._s.violation_rel_tol == 0.

    # get_violations_n uses it: put bus 0's vmax 5e-10 below its voltage
    vn = grid.get_bus_vn_kv()
    vm_kv = np.abs(grid.get_V()) * vn
    vmax = np.full(vn.shape, np.nan)
    vmax[0] = vm_kv[0] / (1. + 5e-10)
    grid.set_bus_voltage_limits(np.full(vn.shape, np.nan), vmax)
    ca = ContingencyAnalysisGPU(grid, compute_limit_violations=True)
    assert [v for v in ca.get_violations_n() if v.element_type.name == "BUS"] == []
    ca.violation_rel_tol = 0.
    assert [v.violation_type.name for v in ca.get_violations_n()
            if v.element_type.name == "BUS"] == ["HIGH_VOLTAGE"]
