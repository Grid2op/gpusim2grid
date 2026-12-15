# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/violations/test_bus_q_violations.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from gpusim2grid._typing import BoolArray, LSGrid, NDArray


MAX_IT, TOL = 20, 1e-11


# ------------------------------------------------------------------ grids
def _solve(grid: LSGrid) -> NDArray[np.complex128]:
    from lightsim2grid.lightsim2grid_cpp import AlgorithmType
    grid.change_algorithm(AlgorithmType.NR_KLU)
    v0 = np.full(grid.total_bus(), grid.get_init_vm_pu() + 0j)
    V = grid.ac_pf(v0.copy(), MAX_IT, TOL)
    assert V.shape[0] > 0, "lightsim2grid diverged"
    return v0


# ------------------------------------------------------------------ helpers
def _ls_physical(computer: Any) -> list[list[Any]]:
    """lightsim2grid's per-row physical report, whichever name the installed
    build has (compute_physical_violations, or PR #206's first
    compute_physical_violations)."""
    if hasattr(computer, "get_physical_violations"):
        return computer.get_physical_violations()
    return computer.get_bus_q_violations()


def _ls_physical_n(computer: Any) -> list[Any]:
    if hasattr(computer, "get_physical_violations_n"):
        return computer.get_physical_violations_n()
    return computer.get_bus_q_violations_n()


def _ls_enable(computer: Any, tol: float) -> None:
    if hasattr(computer, "compute_physical_violations"):
        computer.compute_physical_violations = True
        computer.physical_violation_tol_mva = tol
    else:   # PR #206's first naming
        computer.compute_bus_q_violations = True
        computer.bus_q_violation_tol_mvar = tol


class _Ref:
    """lightsim2grid's ContingencyAnalysisCPP report, put back in the CALLER's
    contingency order (the C++ object keeps its own, ``my_defaults()``)."""
    def __init__(self, ca: Any, contingencies: Sequence[Sequence[int]]) -> None:
        defaults = [sorted(int(x) for x in c) for c in ca.my_defaults()]
        order = [defaults.index(sorted(int(x) for x in c)) for c in contingencies]
        rows = _ls_physical(ca)
        conv = ca.converged_mask()
        self.rows = [rows[i] for i in order]
        self.converged = np.asarray([conv[i] for i in order], dtype=bool)
        self.rows_n = _ls_physical_n(ca)

    def get_physical_violations(self) -> list[list[Any]]:
        return self.rows

    def get_physical_violations_n(self) -> list[Any]:
        return self.rows_n

    def converged_mask(self) -> BoolArray:
        return self.converged


def _all_n1(grid: LSGrid) -> list[list[int]]:
    return [[i] for i in range(len(grid.get_lines()) + len(grid.get_trafos()))]


# ---------------------------------------------------------- scenario sweep
def _elements(grid: LSGrid) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    load_p, load_q = grid.get_loads_res_full()[:2]
    return (np.asarray(load_p, dtype=np.float64), np.asarray(load_q, dtype=np.float64),
            np.asarray(grid.get_gen_target_p(), dtype=np.float64))
