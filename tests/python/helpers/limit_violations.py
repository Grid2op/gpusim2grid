# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/violations/test_limit_violations.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from gpusim2grid._typing import LSGrid
    from gpusim2grid.contingency_analysis import _ContingencyAnalysisSolver


def _build_solver(ieee14_grid: LSGrid, ieee14_base_case: dict[str, Any], cont_branch_ids: list[list[int]], *,
                  batch_size: int = 8, nb_iter: int = 10, violation_capacity: int = 16,
                  violation_tol: float = 1e-6) -> tuple[_ContingencyAnalysisSolver, int, int]:
    """Fresh _ContingencyAnalysisSolver (array API) for IEEE 14, branch data +
    contingencies set, NOT yet run(). Callers configure limits / run().
    """
    from gpusim2grid.contingency_analysis import _ContingencyAnalysisSolver
    from tests.python.helpers.common import branch_data_arrays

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
