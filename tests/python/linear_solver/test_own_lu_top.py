# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""own_lu with its trailing block in shared memory (``GPUSIM2GRID_OWN_LU_TOP=1``,
``src/_cpp/fused_lu/``): what several solvers of one process share."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
import pytest

import gpusim2grid._gpusim2grid as _cpp
from tests.python.helpers.common import parity_tol, requires_gpu

if TYPE_CHECKING:
    from gpusim2grid import ContingencyAnalysisGPU

pytestmark = [
    requires_gpu,
    pytest.mark.skipif(bool(_cpp.is_fp32), reason="the parity bounds are FP64 ones"),
]


@pytest.fixture(autouse=True)
def own_lu_top(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GPUSIM2GRID_OWN_LU_TOP", "1")


def _n1(case: str, batch_size: int) -> ContingencyAnalysisGPU:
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
                                handle_disconnected_grid=True, linear_solver="own_lu", batch_size=batch_size)
    ca.add_contingencies_by_branch_id([[i] for i in range(len(grid.get_lines()))])
    return ca


def test_a_smaller_solver_does_not_lower_the_shared_memory_limit():
    """The kernels' dynamic shared memory limit is the process', not the solver's: a solver of a smaller
    grid, built while a larger one is alive, must not lower it under what the larger one launches with
    (its next run failed with "invalid argument")."""
    large = _n1("case118", batch_size=64)
    large.compute()
    V = large.V_results.to_numpy().copy()
    small = _n1("case14", batch_size=8)
    small.compute()
    large.compute()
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


def test_clear_solver_cache_gives_the_device_memory_back():
    """The trailing blocks' index arrays are kept per Jacobian pattern after the solvers using them are gone;
    clear_solver_cache() frees them."""
    torch = pytest.importorskip("torch")
    sp = pytest.importorskip("scipy.sparse")
    import gpusim2grid

    def solve(n: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        A = sp.coo_matrix((np.ones(3 * n), (rng.integers(0, n, 3 * n), rng.integers(0, n, 3 * n))),
                          shape=(n, n))
        A = (A + A.T + sp.diags([40.] * n)).tocsr()
        A.sort_indices()
        cfg = _cpp.OwnLuConfig()
        cfg.top = 1   # the raw benchmark reads no variable
        r = _cpp.benchmark_cudss_batch_raw(n, A.indptr.tolist(), A.indices.tolist(), A.data.tolist(), 4,
                                           n_refactorize=1, linear_solver=_cpp.LinearSolver.OwnLu,
                                           own_lu_config=cfg)
        assert r.n_nonfinite_slots == 0

    def free_mb() -> float:
        return torch.cuda.mem_get_info()[0] / 1e6

    solve(100, 0)
    # the free memory is the whole device's: another process allocating meanwhile moves it, so
    # one undisturbed attempt is enough
    seen: list[tuple[float, float]] = []
    for _ in range(10):
        gpusim2grid.clear_solver_cache()
        before = free_mb()
        solve(700, 1)
        kept = before - free_mb()             # for the next session on this pattern
        gpusim2grid.clear_solver_cache()
        left = before - free_mb()
        seen.append((kept, left))
        if kept > 10. and abs(left) < 5.:     # kept, then given back
            break
    else:
        pytest.fail(f"never kept then given back (MB kept, MB left): {seen}")
    solve(700, 1)                             # and built again when needed
    gpusim2grid.clear_solver_cache()


def test_clear_solver_cache_leaves_a_live_session_alone():
    """A session alive when the cache is cleared keeps the arrays it shared with it."""
    import gpusim2grid
    ca = _n1("case118", batch_size=64)
    ca.compute()
    V = ca.V_results.to_numpy().copy()
    gpusim2grid.clear_solver_cache()
    ca.compute()
    ok = np.isfinite(V)
    assert ok.any()
    np.testing.assert_allclose(ca.V_results.to_numpy()[ok], V[ok], rtol=0, atol=parity_tol("state"))
