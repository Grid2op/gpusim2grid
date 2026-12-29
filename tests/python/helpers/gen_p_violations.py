# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/violations/test_gen_p_violations.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from tests.python.helpers.bus_q_violations import (
    MAX_IT,
    TOL,
    _solve,
)
from tests.python.helpers.slack import join_slack

if TYPE_CHECKING:
    from gpusim2grid._typing import ComplexArray, LSGrid, NDArray


#: one active record: (element type, element id, LOW_P / HIGH_P, value, limit)
PRecord = tuple[int, int, int, float, float]


GEN, STO = 5, 6          # ViolationElementType.GENERATOR / STORAGE


HIGH_P, LOW_P = 7, 8     # LimitViolationType


def _ac_pf_res_p(grid: LSGrid) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """every machine's converged active power as a single ac_pf publishes it,
    GENERATOR convention (a storage unit's res_p_mw negated): the number the
    check re-derives. Leaves the grid solved."""
    V = grid.ac_pf(np.full(grid.total_bus(), 1.0 + 0j), MAX_IT, TOL)
    assert V.shape[0] > 0
    gens = np.array([g.res_p_mw for g in grid.get_generators()])
    stos = np.array([-s.res_p_mw for s in grid.get_storages()])
    return gens, stos


def _case14_shared_slack(margin_mw: float = 0.05) -> tuple[LSGrid, ComplexArray]:
    """pandapower case14 with the slack SHARED between the ext_grid (the last
    generator of the loader) and two pandapower generators (gens 1 and 2,
    weights 2 / 1, the ext_grid keeping 1), every participant given an active
    range ``margin_mw`` around its base-case output: any N-1 that changes the
    losses pushes some of them out. Returns (grid, v0)."""
    pn = pytest.importorskip("pandapower.networks")
    from lightsim2grid.network import init_from_pandapower
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        grid = init_from_pandapower(pn.case14())
    join_slack(grid, 1, 2.)
    join_slack(grid, 2, 1.)
    grid.tell_solver_need_reset()
    gens_p, _ = _ac_pf_res_p(grid)
    gens = grid.get_generators()
    n_gen = len(gens)
    assert sum(g.is_slack for g in gens) == 3
    pmin = np.full(n_gen, np.nan)
    pmax = np.full(n_gen, np.nan)
    for g in range(n_gen):
        if gens[g].is_slack:
            pmin[g] = gens_p[g] - margin_mw
            pmax[g] = gens_p[g] + margin_mw
    grid.set_gen_p_limits(pmin, pmax)
    grid.tell_solver_need_reset()
    v0 = _solve(grid)
    return grid, v0


# ------------------------------------------------------------------ helpers
def _p_records(rows: Sequence[Sequence[Any]]) -> list[list[PRecord]]:
    """[(element_type, element_id, type, value, limit)] per row, the active
    records only (the bus reactive ones and a generator's PQ -> PV release
    ones share the report)."""
    return [[(int(v.element_type), int(v.element_id), int(v.violation_type),
              float(v.value), float(v.limit))
             for v in row if int(v.element_type) in (GEN, STO)
             and int(v.violation_type) in (LOW_P, HIGH_P)] for row in rows]


def _assert_ranked(rows: Sequence[Sequence[PRecord]]) -> None:
    """gpusim2grid's documented order: LOW_P records, then HIGH_P ones
    (generators and storage units ranked together), each type sorted by
    |value - limit|, largest first."""
    group = {LOW_P: 0, HIGH_P: 1}
    for r, row in enumerate(rows):
        groups = [group[x[2]] for x in row]
        assert groups == sorted(groups), f"row {r}: types not grouped LOW_P then HIGH_P: {row}"
        for x, y in zip(row, row[1:], strict=False):
            if x[2] == y[2]:
                assert abs(x[3] - x[4]) >= abs(y[3] - y[4]), f"row {r}: not most severe first: {row}"


def _assert_same(ref: Sequence[Sequence[PRecord]], got: Sequence[Sequence[PRecord]], atol_mw: float) -> None:
    """Same records as lightsim2grid (which reports them in container order;
    ours are ranked by type and severity, so compared as sets)."""
    assert len(ref) == len(got)
    _assert_ranked(got)
    for r, (a, b) in enumerate(zip(ref, got, strict=False)):
        a, b = sorted(a), sorted(b)
        assert [x[:3] for x in a] == [x[:3] for x in b], f"row {r}: {a} vs {b}"
        for x, y in zip(a, b, strict=False):
            np.testing.assert_allclose(y[3], x[3], atol=atol_mw, err_msg=f"row {r} value")
            np.testing.assert_allclose(y[4], x[4], atol=atol_mw, err_msg=f"row {r} limit")


def _mw_atol(grid: LSGrid, solver_atol: float) -> float:
    return 50. * float(grid.get_sn_mva()) * solver_atol
