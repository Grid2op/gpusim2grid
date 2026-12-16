# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/contingency/test_contingency_injections.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

from gpusim2grid._gpusim2grid import is_fp32
from gpusim2grid._typing import ComplexArray, LSGrid, NDArray

MAX_IT: int = 20


TOL: float = 1e-10


# the GPU base case's tolerance: 1e-10 cannot be reached in FP32, which keeps the default
GPU_TOL: dict[str, Any] = {} if is_fp32 else {"tol_base": TOL}


# (branches, shunts, loads, generators) per contingency, on pandapower's case14:
# its shunt (bus 9), loads, and generators 1 and 2, each the only one regulating its bus
#: (branches, shunts, loads, generators[, branches opened at side 1, at side 2])
Trip = tuple[tuple[int, ...], ...]


def _make_grid(algo: str = "NR_KLU") -> tuple[LSGrid, NDArray[np.complex128]]:
    import pandapower.networks as pn
    from lightsim2grid.network import init_from_pandapower

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid: LSGrid = init_from_pandapower(pn.case14())
    grid.change_algorithm(algo)
    n_bus = grid.get_bus_vn_kv().shape[0]
    v0 = grid.dc_pf(np.ones(n_bus, dtype=complex), 1, 1e-6)
    v_ref = grid.ac_pf(v0.copy(), MAX_IT, TOL)
    assert v_ref.shape[0] > 0
    return grid, v_ref


def _ls_rows(ls: Any, trips: Sequence[Sequence[Sequence[int]]]) -> ComplexArray:
    """lightsim2grid's voltages of `trips`, in their order (its rows follow
    my_contingencies())"""
    conts = ls.my_contingencies()
    row = {tuple(tuple(el) for el in c): k for k, c in enumerate(conts)}
    V = np.asarray(ls.get_voltages())
    # my_contingencies' tuples grew with lightsim2grid: 6 lists (the branches opened at one end
    # only as the fifth and sixth), 10 in 1.3.1 (+ static generators, storage units, SVCs, hvdc
    # lines). Pad each trip to the length this version returns.
    n = len(conts[0])
    assert all(len(t) <= n for t in trips)
    return V[[row[tuple(tuple(sorted(el)) for el in (tuple(t) + ((),) * n)[:n])] for t in trips]]
