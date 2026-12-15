# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/linear_solver/test_own_lu.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

if TYPE_CHECKING:
    from gpusim2grid._typing import ComplexArray, LSGrid, NDArray

    #: (statuses, iterations, V) of a run's rows
    Outcome = tuple[NDArray[Any], NDArray[Any], ComplexArray]


def _ieee118_outer(min_fill: bool) -> LSGrid:
    """pypowsybl's ieee118 on NROuter_KLU (it declares ordering constraints),
    its Newton set to lightsim2grid's minimum-fill order or not, solved. AMD
    and MinFill give it different fills."""
    pp = pytest.importorskip("pypowsybl")
    from lightsim2grid.network.from_pypowsybl import init as init_from_pypowsybl
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        grid = init_from_pypowsybl(pp.network.create_ieee118(), sort_index=False, buses_for_sub=False)
    grid.change_algorithm("NROuter_KLU")
    if min_fill:
        cfg = grid.get_ac_algo_config()
        ip = list(cfg.int_params)
        ip[4] |= 2   # bit 1 of the ordering flags: FillReducingOrdering.MinFill
        cfg.int_params = ip
        grid.set_ac_algo_config(cfg)
    assert grid.ac_pf(np.full(grid.total_bus(), 1.0 + 0j), 30, 1e-6).size
    return grid
