# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/differentiable/test_diff_augmented.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, cast

import pytest

from tests.python.helpers.augmented_features import (
    _solve_with_fallback,
)

if TYPE_CHECKING:
    from pandapower.auxiliary import pandapowerNet

    from gpusim2grid._typing import LSGrid


def _solved_remote_gen_grid() -> LSGrid:
    """case14 with generator 3 (bus 7) remotely regulating bus 9 (bordered
    VoltageControl), ac-solved (mirrors test_augmented_features.py)."""
    pytest.importorskip("pandapower")
    import pandapower.networks as pn
    from lightsim2grid.gridmodel import init_from_pandapower

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = cast("pandapowerNet", pn.case14())
        model = init_from_pandapower(net)
        if not hasattr(model, "set_gen_regulated_bus"):
            pytest.skip("this lightsim2grid build has no set_gen_regulated_bus")
        model.set_gen_regulated_bus(3, 9)   # gen 3 (bus 7) regulates bus 9
        model.tell_solver_need_reset()
        _solve_with_fallback(model, net.bus.shape[0])
    return model
