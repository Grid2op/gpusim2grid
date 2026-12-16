# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/scenario_sweep/test_gen_v.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from gpusim2grid._typing import LSGrid


def _ieee14_with_colocated_pq_gen() -> tuple[LSGrid, int, int]:
    """pypowsybl IEEE 14 with a non voltage-regulating generator (target_v 0)
    on the bus of the regulating B2-G. Returns (solved grid, id of B2-G, id of
    the added generator)."""
    pytest.importorskip("pypowsybl")
    import warnings

    import pypowsybl.network as ppn
    from lightsim2grid.lightsim2grid_cpp import AlgorithmType
    from lightsim2grid.network import init_from_pypowsybl
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = ppn.create_ieee14()  # pyright: ignore[reportPrivateImportUsage]  # not in pypowsybl's __all__
        net.create_generators(id="G_PQ", voltage_level_id="VL2", bus_id="B2",
                              target_p=5., target_q=3., target_v=0.,
                              voltage_regulator_on=False, min_p=0., max_p=100.)
        grid = init_from_pypowsybl(net, gen_slack_id=0, sort_index=False)
    grid.change_algorithm(AlgorithmType.NR_KLU)
    n_bus = grid.total_bus()
    assert grid.ac_pf(np.ones(n_bus, dtype=complex), 30, 1e-10).shape[0] == n_bus
    names = [g.name for g in grid.get_generators()]
    return grid, names.index("B2-G"), names.index("G_PQ")
