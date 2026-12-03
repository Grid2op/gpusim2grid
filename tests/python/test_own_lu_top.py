# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""own_lu with its trailing block in shared memory (``GPUSIM2GRID_OWN_LU_TOP=1``,
``src/_cpp/fused_lu/``): what several solvers of one process share."""

import warnings

import numpy as np
import pytest

from conftest import parity_tol, requires_gpu
import gpusim2grid._gpusim2grid as _cpp

pytestmark = [
    requires_gpu,
    pytest.mark.skipif(bool(_cpp.is_fp32), reason="the parity bounds are FP64 ones"),
]


@pytest.fixture(autouse=True)
def own_lu_top(monkeypatch):
    monkeypatch.setenv("GPUSIM2GRID_OWN_LU_TOP", "1")


def _n1(case):
    """An N-1 analysis of a pandapower case on own_lu, not run yet."""
    import pandapower.networks as pn
    from lightsim2grid.network import init_from_pandapower
    from gpusim2grid import ContingencyAnalysisGPU
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = init_from_pandapower(getattr(pn, case)())
    n = grid.get_bus_vn_kv().shape[0]
    assert grid.ac_pf(np.ones(n, dtype=complex), 30, 1e-10).shape[0] > 0
    ca = ContingencyAnalysisGPU(grid, precision="fp64", nb_iter=10, scheduling="chunked",
                                handle_disconnected_grid=True, linear_solver="own_lu")
    ca.add_contingencies_by_branch_id([[i] for i in range(len(grid.get_lines()))])
    return ca


def test_a_smaller_solver_does_not_lower_the_shared_memory_limit():
    """The kernels' dynamic shared memory limit is the process', not the solver's: a solver of a smaller
    grid, built while a larger one is alive, must not lower it under what the larger one launches with
    (its next run failed with "invalid argument")."""
    large = _n1("case118")
    large.compute(batch_size=64)
    V = large.V_results.to_numpy().copy()
    small = _n1("case14")
    small.compute(batch_size=8)
    large.compute(batch_size=64)
    again = large.V_results.to_numpy()
    assert np.isfinite(V).any()
    np.testing.assert_array_equal(np.isfinite(again), np.isfinite(V))
    np.testing.assert_allclose(again[np.isfinite(V)], V[np.isfinite(V)], rtol=0, atol=parity_tol("state"))


def test_no_early_start_without_the_wait():
    """Programmatic dependent launch lets a kernel start before its predecessor has finished: only right
    when the kernel waits for it, which is compiled for sm_90 and later only. A build for older GPUs
    (CI's sm_75) run on a newer one starts early and reads unfinished factors."""
    allowed, waits = _cpp._own_lu_top_pdl_probe()
    assert allowed == waits
