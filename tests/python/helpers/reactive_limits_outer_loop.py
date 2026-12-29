# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/outer_loops/test_reactive_limits_outer_loop.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from tests.python.helpers.slack import join_slack

if TYPE_CHECKING:
    from gpusim2grid._typing import LSGrid, NDArray


VN_KV: float = 138.


LINES: list[tuple[int, int]] = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (1, 4), (2, 6), (6, 7),
                                (7, 3), (0, 6), (5, 7)]


LOADS: list[tuple[int, float, float]] = [(3, 60., 25.), (4, 50., 20.), (5, 40., 15.), (6, 30., 10.),
                                         (7, 45., 18.)]


# (bus, p_mw, vm_pu, q_mvar, voltage_regulator_on, min_q, max_q)
#: (bus, target_p_mw, target_vm_pu, target_q_mvar, voltage_regulator_on, min_q_mvar, max_q_mvar)
GenRow = tuple[int, float, float, float, bool, float, float]


GENS: list[GenRow] = [
    (0, 0., 1.03, 0., True, -500., 500.),   # the slack
    (2, 60., 1.04, 0., True, 30., 56.),     # PV, narrow range
    (4, 20., 1.005, -8., False, -8., 30.),  # PQ frozen at min_q, flagged can_be_pv
    (7, 30., 1.02, 0., True, 15., 30.),     # PV, narrow range
]


CAN_BE_PV = (False, False, True, False)


TOL_MVA, TOL_VM = 1e-3, 1e-4


def _build(gens: Sequence[Sequence[Any]] = GENS,
           can_be_pv: Sequence[bool] = CAN_BE_PV) -> tuple[LSGrid, NDArray[np.complex128]]:
    from lightsim2grid.lightsim2grid_cpp import LSGrid
    grid = LSGrid()
    grid.set_sn_mva(100.)
    grid.set_init_vm_pu(1.0)
    n_bus = 8
    grid.init_bus(n_bus, 1, np.full(n_bus, VN_KV), 0, 0)
    grid.init_powerlines(np.full(len(LINES), 0.01), np.full(len(LINES), 0.08),
                         np.full(len(LINES), 0.02j),
                         np.array([a for a, _ in LINES]), np.array([b for _, b in LINES]))
    grid.init_loads(np.array([ld[1] for ld in LOADS]), np.array([ld[2] for ld in LOADS]),
                    np.array([ld[0] for ld in LOADS]))
    grid.init_generators_full(np.array([g[1] for g in gens]), np.array([g[2] for g in gens]),
                              np.array([g[3] for g in gens]), [g[4] for g in gens],
                              np.array([g[5] for g in gens]), np.array([g[6] for g in gens]),
                              np.array([g[0] for g in gens]))
    grid.set_gen_can_be_pv(np.array(can_be_pv))  # pyright: ignore[reportArgumentType]  # pybind takes an ndarray for a std::vector
    join_slack(grid, 0, 1.)
    grid.tell_solver_need_reset()
    V = grid.ac_pf(np.full(n_bus, 1.0 + 0j), 30, 1e-12)
    assert V.shape[0] > 0
    return grid, V
