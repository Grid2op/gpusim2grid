# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Which matrices ``ir_n_steps`` refines with ``linear_solver='own_lu'``: the ones whose factorization met a
pivot small enough to spoil their solution, whether it was clamped or not."""

import pytest

from conftest import requires_gpu
import gpusim2grid._gpusim2grid as _cpp

pytestmark = [
    requires_gpu,
    pytest.mark.skipif(bool(_cpp.is_fp32), reason="pivots between the two FP64 cutoffs"),
    pytest.mark.parametrize("top", ["0", "1"], ids=["own_lu", "own_lu_top"]),
]


def _residuals(pivot):
    """Relative residual with 0, 1 and 2 refinement steps, on a saddle matrix of that first pivot (max|A| = 2)."""
    M = (3, [0, 3, 6, 9], [0, 1, 2] * 3, [pivot, 1., 2., 1., 1., 0., 2., 0., 1.])
    out = []
    for ir in (0, 1, 2):
        r = _cpp.benchmark_cudss_batch_raw(*M, 4, n_refactorize=1, ir_n_steps=ir,
                                           reordering_alg=_cpp.ReorderingAlg.NoReordering,
                                           linear_solver=_cpp.LinearSolver.OwnLu)
        assert r.n_nonfinite_slots == 0
        out.append(r.max_rel_residual)
    return out


@pytest.mark.parametrize("pivot", [3e-12, 1e-11, 1e-10])
def test_a_tiny_pivot_above_the_clamp_is_refined(top, pivot, monkeypatch):
    """Just above the clamp (1e-12 of max|A|) nothing is clamped, yet the elimination loses most digits."""
    monkeypatch.setenv("GPUSIM2GRID_OWN_LU_TOP", top)
    monkeypatch.delenv("GPUSIM2GRID_OWN_LU_EPS", raising=False)
    monkeypatch.delenv("GPUSIM2GRID_OWN_LU_IR", raising=False)
    r0, _, r2 = _residuals(pivot)
    assert r0 > 1e-9                  # the pivot spoils the plain solve
    assert r2 < 1e-3 * r0, (r0, r2)   # refined


@pytest.mark.parametrize("pivot", [1e-13, 3e-12])
def test_without_a_clamp_a_tiny_pivot_is_refined(top, pivot, monkeypatch):
    """GPUSIM2GRID_OWN_LU_EPS=0 clamps nothing: the count of clamped pivots then says nothing."""
    monkeypatch.setenv("GPUSIM2GRID_OWN_LU_TOP", top)
    monkeypatch.setenv("GPUSIM2GRID_OWN_LU_EPS", "0")
    monkeypatch.delenv("GPUSIM2GRID_OWN_LU_IR", raising=False)
    r0, _, r2 = _residuals(pivot)
    assert r0 > 1e-9
    assert r2 < 1e-3 * r0, (r0, r2)
