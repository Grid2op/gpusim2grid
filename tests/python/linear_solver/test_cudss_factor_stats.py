# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""cuDSS factor statistics (CUDSS_DATA_LU_NNZ / CUDSS_DATA_MEMORY_ESTIMATES).

Surfaced on every batch session's timings (``cudss_lu_nnz``, ``cudss_mem_*``)
and by ``benchmark_cudss_batch_raw``, which runs the driver's own
``CudssBatchSolver`` on an arbitrary CSR matrix.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

import pytest
import scipy.sparse as sp

from tests.python.helpers.common import branch_data_arrays, requires_gpu

if TYPE_CHECKING:
    import numpy as np

    from gpusim2grid._gpusim2grid import CudssBatchBenchResult
    from gpusim2grid._typing import NDArray

    class _Csr(Protocol):
        """what the tests read off a scipy CSR matrix (scipy's stubs type these Optional)"""

        shape: tuple[int, int]
        nnz: int
        indptr: NDArray[np.int32]
        indices: NDArray[np.int32]
        data: NDArray[np.float64]

pytestmark = requires_gpu


def _random_system(n: int = 200, seed: int = 0) -> _Csr:
    # scipy's stubs list `rng` only; `random_state` is still accepted
    A = sp.random(n, n, density=0.02, random_state=seed, format="csr") + 5.0 * sp.eye(n)  # pyright: ignore[reportCallIssue]
    A = sp.csr_matrix(A)
    A.sort_indices()
    return cast("_Csr", A)


def _bench(A: _Csr, batch_size: int, n_refactorize: int = 2) -> CudssBatchBenchResult:
    from gpusim2grid import _gpusim2grid as _c
    return _c.benchmark_cudss_batch_raw(
        A.shape[0], A.indptr.tolist(), A.indices.tolist(), A.data.tolist(),
        batch_size, n_refactorize)


def test_benchmark_raw_solves_and_reports_fill_in(solver_atol):
    A = _random_system()
    r = _bench(A, batch_size=4)
    assert r.dim == A.shape[0] and r.nnz == A.nnz and r.batch_size == 4
    assert r.n_nonfinite_slots == 0
    assert r.max_rel_residual < solver_atol
    # the factors hold at least the matrix itself
    assert r.lu_nnz >= A.nnz
    assert r.mem_device_peak >= r.mem_device_permanent > 0
    assert min(r.analysis_ms, r.factorize_ms, r.refactorize_ms, r.solve_ms) > 0.0


def test_lu_nnz_is_per_system():
    A = _random_system()
    assert _bench(A, batch_size=1).lu_nnz == _bench(A, batch_size=16).lu_nnz


def test_lu_nnz_grows_with_fill_in():
    # a dense row + column (arrow pointing the wrong way for no reordering)
    # can only add fill-in, never remove it
    A = _random_system()
    n = A.shape[0]
    B = sp.lil_matrix(A)
    B[0, :] = 1.0
    B[:, 0] = 1.0
    B[0, 0] = 10.0 * n
    B = sp.csr_matrix(B)
    B.sort_indices()
    assert _bench(cast("_Csr", B), batch_size=2).lu_nnz > _bench(A, batch_size=2).lu_nnz


@pytest.mark.parametrize("n_groups", [2, 5])
def test_benchmark_raw_cycles_one_handle_over_groups(n_groups, residual_atol):
    # one handle of 3 matrices pointed at each slice in turn (bind_slice), as
    # the continuous tail does; slice g's rhs is (g + 1)·A·1: a slice solved
    # against another's data, or left unsolved, fails the residual check
    from gpusim2grid import _gpusim2grid as _c
    A = _random_system()
    r = _c.benchmark_cudss_batch_raw(
        A.shape[0], A.indptr.tolist(), A.indices.tolist(), A.data.tolist(),
        3, 2, n_groups=n_groups)
    assert r.n_groups == n_groups
    assert r.n_nonfinite_slots == 0
    assert r.max_rel_residual < residual_atol
    assert r.group_cycle_ms > 0.0


@pytest.mark.parametrize("launch", ["serial", "streams", "threads"])
def test_benchmark_raw_independent_handles(launch, residual_atol):
    # handle h solves slice h, whose rhs is (h + 1)·A·1: a handle solving
    # another's slice, or a slice left unsolved, fails the residual check
    from gpusim2grid import _gpusim2grid as _c
    A = _random_system()
    r = _c.benchmark_cudss_batch_raw(
        A.shape[0], A.indptr.tolist(), A.indices.tolist(), A.data.tolist(),
        3, 2, n_handles=4, handle_launch=launch)
    assert r.n_handles == 4 and r.handle_launch == launch
    assert r.n_nonfinite_slots == 0
    assert r.max_rel_residual < residual_atol
    assert r.handle_round_ms > 0.0 and r.handle_setup_ms > 0.0


def test_benchmark_raw_handle_options_are_validated():
    """n_groups and n_handles cannot be combined, and handle_launch must be one of
    'serial' / 'streams' / 'threads'."""
    from gpusim2grid import _gpusim2grid as _c
    A = _random_system()
    args = (A.shape[0], A.indptr.tolist(), A.indices.tolist(), A.data.tolist(), 2, 1)
    with pytest.raises(RuntimeError, match="exclusive"):
        _c.benchmark_cudss_batch_raw(*args, n_groups=2, n_handles=2)
    with pytest.raises(RuntimeError, match="handle_launch"):
        _c.benchmark_cudss_batch_raw(*args, n_handles=2, handle_launch="fibers")


def test_session_timings_carry_factor_stats(ieee14_grid, ieee14_base_case):
    from gpusim2grid.contingency_analysis import _ContingencyAnalysisSolver

    d = ieee14_base_case
    solver = _ContingencyAnalysisSolver(
        d["Ybus"], d["v_init"].copy(), d["Sbus"],
        d["slack"], d["slack_weights"], d["pv"], d["pq"],
        batch_size=4, nb_iter=4, max_iter_base=10, tol_base=1e-6,
    )
    branch_data, n_lines, _ = branch_data_arrays(ieee14_grid)
    solver.set_branch_data(*branch_data)
    solver.build_contingencies([[c] for c in range(min(n_lines, 8))])
    solver.run()
    t = solver.timings
    assert t.cudss_lu_nnz > 0
    assert t.cudss_mem_device_peak_bytes >= t.cudss_mem_device_permanent_bytes > 0
    assert t.cudss_mem_host_peak_bytes >= 0
