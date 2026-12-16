# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/conftest.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix

from gpusim2grid._typing import ComplexArray, FloatArray, IntArray, LSGrid

if TYPE_CHECKING:
    from gpusim2grid._ls2g_utils import BranchDataArgs


#: one Ybus entry of a branch: (row, col, real part, imaginary part)
Triplet = tuple[int, int, float, float]


class BaseCase(TypedDict):
    """``ieee14_base_case``: the solved IEEE 14 base case."""

    grid: LSGrid
    n_bus: int
    Ybus: csc_matrix
    Sbus: ComplexArray
    dcYbus: csc_matrix
    dcSbus: FloatArray
    pv: IntArray
    pq: IntArray
    slack: IntArray
    slack_weights: FloatArray
    v_init_dc: ComplexArray
    v_init: ComplexArray
    v_ref: ComplexArray


class SolverWithFlows(TypedDict):
    """``ieee14_solver_with_flows``: N-1 branch flows of the GPU solver on IEEE 14."""

    or_amps: FloatArray
    residuals: FloatArray
    cont_branch_ids: list[list[int]]
    n_lines: int
    n_trafos: int
    n_branches: int


def _cuda_device_count() -> int:
    """Number of visible CUDA devices, via the driver API (0 if no driver).

    The extension links the CUDA runtime statically, so it imports fine on a
    machine with no GPU/driver at all (e.g. the CI build job); only a device
    query tells the two apart.
    """
    import ctypes

    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return 0
    if libcuda.cuInit(0) != 0:
        return 0
    count = ctypes.c_int(0)
    if libcuda.cuDeviceGetCount(ctypes.byref(count)) != 0:
        return 0
    return count.value


def _gpu_available() -> bool:
    try:
        import gpusim2grid._gpusim2grid  # noqa: F401
    except (ImportError, ModuleNotFoundError):
        return False
    return _cuda_device_count() > 0


requires_gpu = pytest.mark.skipif(
    not _gpu_available(),
    reason="gpusim2grid C extension not installed / no CUDA GPU",
)


def _is_fp32() -> bool:
    """True when the extension was compiled with GPUSIM2GRID_REAL_FLOAT=ON."""
    try:
        from gpusim2grid._gpusim2grid import is_fp32 as _compiled_fp32
        return bool(_compiled_fp32)
    except (ImportError, AttributeError):
        return os.environ.get("CUDA_REAL_FLOAT", "0") not in ("", "0")


# ---------------------------------------------------------------------------
# Parity tolerances: two paths of the SAME algorithm (see CLAUDE.md, Tests)
# ---------------------------------------------------------------------------
# solver_atol / residual_atol compare against a reference solved by another
# solver: what the NR tolerance leaves. Two paths of one algorithm
# (outer_loops_backend='host' vs 'device', a fused vs unfused kernel, two
# sessions) differ by rounding only -- reduction order, FMA, the device's libm --
# which Newton amplifies by the Jacobian's conditioning: far below that. One
# value per kind of quantity, stated for FP64: a test using them skips FP32
# builds, which have no rounding-level bound worth stating.
PARITY_TOL_FP64: dict[str, float] = {
    # the same arithmetic in the same order on both sides (the lockstep harness:
    # both outer models fed the same inner solves; one path run twice): last bits
    "lockstep": 1e-12,
    # ... and the MW targets that arithmetic moves (sums of shares over units)
    "lockstep_mw": 1e-9,
    # a converged state from two paths whose reductions differ: V (pu, rad), and
    # relatively what is computed from it (flows, the values a decision compares)
    "state": 1e-9,
    # MW targets the loops moved from such a state (shares of a slack mismatch)
    "mw": 1e-6,
    # adjoint gradients through such a state (a cuDSS solve of J^T on each side)
    "gradient": 1e-8,
}


def parity_tol(kind: str) -> float:
    """The parity tolerance of `kind` (PARITY_TOL_FP64); raises in an FP32 build,
    where the test using it must be skipped."""
    if _is_fp32():
        raise RuntimeError("parity tolerances are FP64 ones: skip this test on an FP32 build")
    return PARITY_TOL_FP64[kind]


def branch_triplets(gridmodel: LSGrid, branch_id: int, *, is_powerline: bool = True) -> list[Triplet]:
    """Return the four (row, col, yr, yi) Ybus entries for a branch.

    These entries represent the admittance contribution of the branch.
    Subtracting them from Ybus simulates an N-1 disconnection.
    """
    branch = (gridmodel.get_lines() if is_powerline else gridmodel.get_trafos())[branch_id]
    i, j = branch.bus1_id, branch.bus2_id
    return [
        (i, i, branch.yac_eff_11.real, branch.yac_eff_11.imag),
        (j, j, branch.yac_eff_22.real, branch.yac_eff_22.imag),
        (i, j, branch.yac_eff_12.real, branch.yac_eff_12.imag),
        (j, i, branch.yac_eff_21.real, branch.yac_eff_21.imag),
    ]


def branch_data_arrays(grid: LSGrid) -> tuple[BranchDataArgs, int, int]:
    """_ContingencyAnalysisSolver.set_branch_data args (effective π-model
    admittances) plus (n_lines, n_trafos).

    Branch index c < n_lines is line c; c >= n_lines is trafo (c - n_lines) —
    the lines-then-trafos order used by build_contingencies([[c], ...]) and by
    lightsim2grid's add_all_n1().
    """
    lines  = grid.get_lines()
    trafos = grid.get_trafos()
    branch_from = np.concatenate((lines.get_bus_id_side_1(),  trafos.get_bus_id_side_1()))
    branch_to   = np.concatenate((lines.get_bus_id_side_2(),  trafos.get_bus_id_side_2()))
    yff_eff = np.concatenate((lines.get_yac_eff_11().copy(), trafos.get_yac_eff_11().copy()))
    yft_eff = np.concatenate((lines.get_yac_eff_12().copy(), trafos.get_yac_eff_12().copy()))
    ytf_eff = np.concatenate((lines.get_yac_eff_21().copy(), trafos.get_yac_eff_21().copy()))
    ytt_eff = np.concatenate((lines.get_yac_eff_22().copy(), trafos.get_yac_eff_22().copy()))
    vn_kv  = grid.get_bus_vn_kv().copy()
    sn_mva = grid.get_sn_mva()
    branch_data: BranchDataArgs = (branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff, vn_kv, sn_mva)
    return branch_data, len(lines), len(trafos)


def branch_eff_triplet(branch_data: BranchDataArgs, c: int) -> list[Triplet]:
    """The four (row, col, yr, yi) Ybus entries for branch c, built from the
    effective admittances in branch_data.  Subtracting them from Ybus removes
    branch c — matching the patch _ContingencyAnalysisSolver applies internally.
    """
    branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff = branch_data[:6]
    i, j = int(branch_from[c]), int(branch_to[c])
    return [
        (i, i, float(yff_eff[c].real), float(yff_eff[c].imag)),
        (j, j, float(ytt_eff[c].real), float(ytt_eff[c].imag)),
        (i, j, float(yft_eff[c].real), float(yft_eff[c].imag)),
        (j, i, float(ytf_eff[c].real), float(ytf_eff[c].imag)),
    ]


def compute_pq_mismatch(
    Ybus: csr_matrix,
    V: ComplexArray,
    Sbus: ComplexArray,
    pv: IntArray,
    pq: IntArray,
) -> FloatArray:
    """Return the NR mismatch vector F = [ΔP_pvpq | ΔQ_pq] (pu)."""
    Ibus = Ybus @ V
    Scalc = V * np.conj(Ibus)
    mis = Scalc - Sbus
    pvpq = np.r_[pv, pq]
    return np.r_[mis[pvpq].real, mis[pq].imag]
