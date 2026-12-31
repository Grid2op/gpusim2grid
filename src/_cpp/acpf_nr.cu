// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// =============================================================================
// acpf_nr.cu  —  AC Newton-Raphson power flow, refactored around AcPfNrState
// =============================================================================
//
// Structure
// ---------
//   §1  Thrust functors        (AbsFunctor)
//   §2  CPU helper             (build_J_structure)
//   §3  AcPfNrState constructor  (Phase 0: setup + ANALYSIS + NR loop)
//   §4  AcPfNrState::copy_V_to_host
//   §5  acpf_nr_gpu()            (thin public wrapper, Python-facing)
//   §6  AcPfNrSession            (stateful wrapper for DLPack zero-copy export)
//   §7  AcPfNrState::resolve / ensure_JT / solve_JT  (re-solve + adjoint primitive)
//
// Device kernels (fill_FP, fill_FQ, fill_J, update_Va, update_Vm,
//                 compute_residuals) live in acpf_nr_kernels.cuh and are
// shared with contingency_solver.cu; called here with actual_batch=1.
//
// Stream discipline
// -----------------
//   Every GPU operation is enqueued on cs (the CudaStream member):
//     • cuSPARSE SpMV  — handle bound via cusparseSetStream(spmv.handle, cs)
//     • cuDSS phases   — handle bound via cudssSetStream(dss.handle, cs)
//     • Thrust reductions — thrust::cuda::par.on(cs)
//     • Custom kernels — launched with <<<grid, BS, 0, cs>>>
//
//   Alpha/beta scalars for cuSPARSE are host-side (h_cplx_one / h_cplx_zero),
//   which requires CUSPARSE_POINTER_MODE_HOST.  No CudaDeviceScalar needed.
//
//   The broad cudaDeviceSynchronize() between update_Va and update_Vm is
//   replaced by a narrow event sync (e_va_done) that only blocks until that
//   one point on cs is reached, leaving other streams free.
//
//   No cudaDeviceSynchronize() after cuDSS factorize/solve: everything after is
//   ordered on cs, and every host read of device data synchronises by itself
//   (thrust reductions and copies). Do not rely on timer.stop_ms() for that: it
//   does not wait under GPUSIM2GRID_ASYNC_TIMERS=1.
//
// See acpf_nr_state.cuh for the full class declaration and design notes.
// =============================================================================

#include "user_ordering.hpp"   // prototype: ls2g_constrained_perm
#include "own_lu/lu_order.hpp"
#include "acpf_nr_state.cuh"
#include "acpf_nr.hpp"
#include "acpf_nr_kernels.cuh"
#include "nr_iter_step.cuh"
#include "ledger_data.hpp"

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/transform_reduce.h>
#include <thrust/functional.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/scatter.h>

#include <cusparse.h>
#include <cudss.h>

#include <Eigen/SparseCore>

#include <algorithm>   // std::sort, std::lower_bound, std::max
#include <stdexcept>
#include <string>      // std::to_string
#include <chrono>
#include <iostream>
#include <vector>
#include <cassert>
#include <cmath>       // isnan / NAN (NanMaxFunctor)

// ---------------------------------------------------------------------------
// Error-checking macros — throw on failure so the AcPfNrState constructor
// unwinds cleanly through RAII destructors.
// ---------------------------------------------------------------------------
#define CHK_CUDA_AC(call)                                                      \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess)                                                 \
            throw std::runtime_error(                                          \
                std::string("[acpf_nr] CUDA error: ")                          \
                + cudaGetErrorString(_e));                                     \
    } while(0)

#define CHK_CSP_AC(call)                                                       \
    do {                                                                       \
        cusparseStatus_t _s = (call);                                          \
        if (_s != CUSPARSE_STATUS_SUCCESS)                                     \
            throw std::runtime_error(                                          \
                std::string("[acpf_nr] cuSPARSE error: ")                      \
                + cusparseGetErrorString(_s));                                 \
    } while(0)

#define CHK_DSS_AC(call)                                                       \
    do {                                                                       \
        cudssStatus_t _s = (call);                                             \
        if (_s != CUDSS_STATUS_SUCCESS)                                        \
            throw std::runtime_error(                                          \
                std::string("[acpf_nr] cuDSS error, status=")                  \
                + std::to_string(_s));                                         \
    } while(0)

// BS = 256 is defined in nr_iter_step.cuh (included above).

// =============================================================================
// §1  Thrust functors  (named structs required for C++14 / nvcc compatibility)
// =============================================================================

struct AbsFunctor {
    __host__ __device__
    cuda_real_type operator()(cuda_real_type x) const { return fabs(x); }
};

// NaN-propagating max for the ‖F‖∞ reductions below. thrust::maximum is
// `a < b ? b : a`, which drops a NaN `b`: an all-NaN F would reduce to the
// initial 0 and read as converged. Same sticky-NaN rule as the batched
// compute_residuals_kernel.
struct NanMaxFunctor {
    __host__ __device__
    cuda_real_type operator()(cuda_real_type a, cuda_real_type b) const {
        return (isnan(a) || isnan(b)) ? cuda_real_type(NAN) : (b > a ? b : a);
    }
};

// =============================================================================
// §2  CPU helper: build_J_structure
//   Derives the J CSR sparsity skeleton and the four dS scatter maps from the
//   RowMajor Ybus restricted to the pvpq/pq subsets (the feature-free layout:
//   P/theta on sorted(pvpq) at rows/cols [0, n_pvpq), Q/vm on pq in input
//   order at [n_pvpq, dim_J)).
//
//   The CSR arrays are written directly with two counting sorts -- bucket the
//   contributions by J column, then scatter them into their rows, which hands
//   every row its column indices already sorted -- and each contribution's
//   value position is recorded at the moment its row entry is written. This
//   replaces Eigen's setFromTriplets + makeCompressed (a temporary matrix, a
//   duplicate-collapse pass, a transpose) followed by 4 * nnz(Ybus) binary
//   searches to find where each contribution landed -- the same technique as
//   lightsim2grid's NRSystem::build_J_sparsity. No two contributions share a
//   coefficient in this layout (distinct Ybus entries map to distinct
//   (row, col) pairs), which the debug build asserts.
// =============================================================================
static void build_J_structure(
    std::vector<int>& J_outer,
    std::vector<int>& J_inner,
    std::vector<int>& map_j11,
    std::vector<int>& map_j12,
    std::vector<int>& map_j21,
    std::vector<int>& map_j22,
    const Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor>& Ybus,
    const Eigen::VectorXi& pvpq,
    const Eigen::VectorXi& pq)
{
    const int n_bus  = Ybus.rows();
    const int n_pvpq = pvpq.size();
    const int n_pq   = pq.size();
    const int dim_J  = n_pvpq + n_pq;
    const int nnz_Y  = Ybus.nonZeros();

    std::vector<int> pvpq_inv(n_bus, -1), pq_inv(n_bus, -1);
    for (int i = 0; i < n_pvpq; ++i) pvpq_inv[pvpq(i)] = i;
    for (int i = 0; i < n_pq;   ++i) pq_inv[pq(i)]     = i;

    // One contribution per (Ybus entry, J block): the J coefficient it lands
    // on and which scatter map (0: j11, 1: j12, 2: j21, 3: j22) records it.
    // The per-column histogram is counted along the way.
    struct Contrib { int jrow, jcol, ybus_k; int which; };
    std::vector<Contrib> cntrb;
    cntrb.reserve(static_cast<size_t>(4) * nnz_Y);
    std::vector<int> col_ptr(static_cast<size_t>(dim_J) + 1, 0);

    int k = 0;
    for (int outer = 0; outer < Ybus.outerSize(); ++outer) {
        for (Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor>::InnerIterator
             it(Ybus, outer); it; ++it, ++k)
        {
            const int i = (int)it.row(), j = (int)it.col();
            const int ri = pvpq_inv[i], rq = pq_inv[i];
            const int ci = pvpq_inv[j], cq = pq_inv[j];
            if (ri >= 0 && ci >= 0) { cntrb.push_back({ri,          ci,          k, 0}); ++col_ptr[ci + 1]; }
            if (ri >= 0 && cq >= 0) { cntrb.push_back({ri,          n_pvpq + cq, k, 1}); ++col_ptr[n_pvpq + cq + 1]; }
            if (rq >= 0 && ci >= 0) { cntrb.push_back({n_pvpq + rq, ci,          k, 2}); ++col_ptr[ci + 1]; }
            if (rq >= 0 && cq >= 0) { cntrb.push_back({n_pvpq + rq, n_pvpq + cq, k, 3}); ++col_ptr[n_pvpq + cq + 1]; }
        }
    }
    const int n_ent = static_cast<int>(cntrb.size());

    // ---- 1. bucket the contributions by J column ---------------------------
    for (int c = 0; c < dim_J; ++c) col_ptr[c + 1] += col_ptr[c];
    std::vector<int> by_col(static_cast<size_t>(n_ent));
    {
        std::vector<int> head(col_ptr.begin(), col_ptr.end() - 1);
        for (int e = 0; e < n_ent; ++e) by_col[head[cntrb[e].jcol]++] = e;
    }

    // ---- 2. row starts, then scatter in increasing column order -----------
    // Walking the column buckets in order hands every row its entries sorted
    // by column, and the position each entry gets is the one its scatter map
    // needs.
    J_outer.assign(static_cast<size_t>(dim_J) + 1, 0);
    for (int e = 0; e < n_ent; ++e) ++J_outer[cntrb[e].jrow + 1];
    for (int r = 0; r < dim_J; ++r) J_outer[r + 1] += J_outer[r];
    const int nnz_J = J_outer[dim_J];
    J_inner.resize(static_cast<size_t>(nnz_J));

    map_j11.assign(nnz_Y, -1);
    map_j12.assign(nnz_Y, -1);
    map_j21.assign(nnz_Y, -1);
    map_j22.assign(nnz_Y, -1);

    std::vector<int> head(J_outer.begin(), J_outer.end() - 1);
    for (int p = 0; p < n_ent; ++p) {
        const Contrib& c   = cntrb[by_col[p]];
        const int      pos = head[c.jrow]++;
        J_inner[pos] = c.jcol;
        switch (c.which) {
            case 0: map_j11[c.ybus_k] = pos; break;
            case 1: map_j12[c.ybus_k] = pos; break;
            case 2: map_j21[c.ybus_k] = pos; break;
            default: map_j22[c.ybus_k] = pos; break;
        }
    }

#ifndef NDEBUG
    // What the device-side fill and cuDSS are entitled to assume: every row
    // filled exactly to its end, column indices strictly increasing (a repeat
    // would be a coefficient claimed by two contributions).
    for (int r = 0; r < dim_J; ++r) {
        assert(head[r] == J_outer[r + 1] && "a J row was not filled to its end");
        for (int p = J_outer[r] + 1; p < J_outer[r + 1]; ++p)
            assert(J_inner[p - 1] < J_inner[p] && "J column indices must be strictly increasing");
    }
#endif
}

// =============================================================================
// §2b  CPU helper: build_scatter_maps_aug
//   Augmented-Jacobian counterpart of build_J_structure: the J sparsity skeleton
//   is GIVEN (read off lightsim2grid's solved NRSystem, RowMajor CSR), and the
//   four dS scatter maps are resolved against it using the NRLedger bus→row/col
//   maps. Each Ybus(i,j) contributes up to four entries:
//     J(p_row(i), theta_col(j)) ← Re(dS/dVa)   [map_j11]
//     J(p_row(i), vm_col(j))    ← Re(dS/dVm)   [map_j12]
//     J(q_row(i), theta_col(j)) ← Im(dS/dVa)   [map_j21]
//     J(q_row(i), vm_col(j))    ← Im(dS/dVm)   [map_j22]
//   A -1 in any ledger map drops that contribution (e.g. the reference slack has
//   no theta column). Mirrors NRSystem::build_J_sparsity's generic dS pass.
//
//   Positions are looked up through a dense column → value-position table of
//   one J row at a time: the row a bus' P (then Q) equation lives in is
//   unpacked once, every Ybus entry of that bus reads its two positions off
//   the table, and the row is cleared again. O(nnz_J + 4 nnz_Y) in total,
//   instead of a binary search per contribution.
// =============================================================================
static void build_scatter_maps_aug(
    std::vector<int>& map_j11,
    std::vector<int>& map_j12,
    std::vector<int>& map_j21,
    std::vector<int>& map_j22,
    const std::vector<int>& J_outer,
    const std::vector<int>& J_inner,
    const Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor>& Ybus,
    const std::vector<int>& p_row_of_bus,
    const std::vector<int>& q_row_of_bus,
    const std::vector<int>& theta_col_of_bus,
    const std::vector<int>& vm_col_of_bus)
{
    const int nnz_Y = Ybus.nonZeros();
    const int dim_J = static_cast<int>(J_outer.size()) - 1;
    map_j11.assign(nnz_Y, -1);
    map_j12.assign(nnz_Y, -1);
    map_j21.assign(nnz_Y, -1);
    map_j22.assign(nnz_Y, -1);

    std::vector<int> pos_of_col(static_cast<size_t>(dim_J), -1);
    auto unpack = [&](int row) {
        for (int p = J_outer[row]; p < J_outer[row + 1]; ++p) pos_of_col[J_inner[p]] = p;
    };
    auto clear = [&](int row) {
        for (int p = J_outer[row]; p < J_outer[row + 1]; ++p) pos_of_col[J_inner[p]] = -1;
    };

    // Ybus is compressed (it was converted to RowMajor by assignment), so
    // its CSR arrays index the nnz positions directly: bus i's entries are
    // [Y_outer[i], Y_outer[i+1]), visited twice below (P row, then Q row).
    assert(Ybus.isCompressed() && "build_scatter_maps_aug expects a compressed RowMajor Ybus");
    const int* Y_outer = Ybus.outerIndexPtr();
    const int* Y_inner = Ybus.innerIndexPtr();
    for (int i = 0; i < Ybus.outerSize(); ++i) {
        const int ri = p_row_of_bus[i], rq = q_row_of_bus[i];
        if (ri >= 0) {
            unpack(ri);
            for (int k = Y_outer[i]; k < Y_outer[i + 1]; ++k) {
                const int j  = Y_inner[k];
                const int ci = theta_col_of_bus[j], cq = vm_col_of_bus[j];
                if (ci >= 0) map_j11[k] = pos_of_col[ci];
                if (cq >= 0) map_j12[k] = pos_of_col[cq];
            }
            clear(ri);
        }
        if (rq >= 0) {
            unpack(rq);
            for (int k = Y_outer[i]; k < Y_outer[i + 1]; ++k) {
                const int j  = Y_inner[k];
                const int ci = theta_col_of_bus[j], cq = vm_col_of_bus[j];
                if (ci >= 0) map_j21[k] = pos_of_col[ci];
                if (cq >= 0) map_j22[k] = pos_of_col[cq];
            }
            clear(rq);
        }
    }
}

// =============================================================================
// §2c  Single-system NR loop helpers  (shared by the ctor and resolve())
// =============================================================================

// CtlGroupsDevice from a ledger's groups (BranchControl's ratio groups, ShuntControl's groups):
// per group its regulated bus, that bus' Vm column, its target, its members (entries of the
// control, whose unknowns are `entry_col`) and one row per member; the J positions resolved
// against the skeleton (J_outer / J_inner, CSR)
static void build_ctl_groups(CtlGroupsDevice& out, const std::vector<int>& bus, const std::vector<int>& vm_col,
                             const std::vector<double>& target, const std::vector<std::vector<int>>& members,
                             const std::vector<std::vector<int>>& rows, const std::vector<int>& entry_col,
                             const int* J_outer, const int* J_inner, cudaStream_t cs)
{
    auto find_pos = [&](int row, int col) -> int {
        if (row < 0 || col < 0) return -1;
        const int* b = J_inner + J_outer[row];
        const int* e = J_inner + J_outer[row + 1];
        const int* it = std::lower_bound(b, e, col);
        return (it == e || *it != col) ? -1 : static_cast<int>(it - J_inner);
    };
    out.n_grp = static_cast<int>(bus.size());
    std::vector<int> gs{0}, gm, gr, gjvm, gjs, gjc;
    std::vector<cuda_real_type> gt;
    for (int g = 0; g < out.n_grp; ++g) {
        const auto& mem = members[static_cast<size_t>(g)];
        const auto& rw = rows[static_cast<size_t>(g)];
        if (rw.size() != mem.size())
            throw std::runtime_error("AcPfNrState: a control group's rows are not its members'");
        const int n = static_cast<int>(mem.size());
        gjs.push_back(static_cast<int>(gjc.size()));
        for (int j = 0; j < n; ++j) {
            gm.push_back(mem[static_cast<size_t>(j)]);
            gr.push_back(rw[static_cast<size_t>(j)]);
            gjvm.push_back(find_pos(rw[static_cast<size_t>(j)], vm_col[static_cast<size_t>(g)]));
            for (int m = 0; m < n; ++m)
                gjc.push_back(find_pos(rw[static_cast<size_t>(j)], entry_col[static_cast<size_t>(mem[static_cast<size_t>(m)])]));
        }
        gs.push_back(static_cast<int>(gm.size()));
        gt.push_back(static_cast<cuda_real_type>(target[static_cast<size_t>(g)]));
    }
    std::vector<int> gb = bus;
    // placeholders keep the pointers valid when there is no group
    if (gm.empty()) { gm.push_back(-1); gr.push_back(-1); gjvm.push_back(-1); gjc.push_back(-1); }
    if (gjs.empty()) gjs.push_back(0);
    if (gt.empty()) gt.push_back(0);
    if (gb.empty()) gb.push_back(-1);
    upload_h2d(out.start, gs.data(), gs.size(), cs);
    upload_h2d(out.member, gm.data(), gm.size(), cs);
    upload_h2d(out.row, gr.data(), gr.size(), cs);
    upload_h2d(out.jvm, gjvm.data(), gjvm.size(), cs);
    upload_h2d(out.jstart, gjs.data(), gjs.size(), cs);
    upload_h2d(out.jcol, gjc.data(), gjc.size(), cs);
    upload_h2d(out.bus, gb.data(), gb.size(), cs);
    upload_h2d(out.target, gt.data(), gt.size(), cs);
}

// Non-owning pointer bundle — views into the single-system device vectors.
// Not const: the NR step-scaling and pin fields are set via post-init
// assignment (positional aggregate init can't skip over the trailing
// handle_disconnected_grid masking fields, which this single-system state
// never uses). The step-scaling scratch (d_scale_max_d{theta,vm}) must
// already be sized when scaling is on (the ctor does it).
static NrIterBuffers make_single_system_buffers(AcPfNrState& s)
{
    NrIterBuffers buf {
        thrust::raw_pointer_cast(s.d_J_values.data()),
        thrust::raw_pointer_cast(s.d_V.data()),
        thrust::raw_pointer_cast(s.d_Ibus.data()),
        thrust::raw_pointer_cast(s.d_F.data()),
        thrust::raw_pointer_cast(s.d_dx.data()),
        thrust::raw_pointer_cast(s.d_Ybus_values.data()),
        thrust::raw_pointer_cast(s.d_Ybus_outer.data()),
        thrust::raw_pointer_cast(s.d_Ybus_inner.data()),
        thrust::raw_pointer_cast(s.d_map_j11.data()),
        thrust::raw_pointer_cast(s.d_map_j12.data()),
        thrust::raw_pointer_cast(s.d_map_j21.data()),
        thrust::raw_pointer_cast(s.d_map_j22.data()),
        thrust::raw_pointer_cast(s.d_p_buses.data()),
        thrust::raw_pointer_cast(s.d_p_rows.data()),
        s.n_p,
        thrust::raw_pointer_cast(s.d_q_buses.data()),
        thrust::raw_pointer_cast(s.d_q_rows.data()),
        s.n_q,
        thrust::raw_pointer_cast(s.d_theta_buses.data()),
        thrust::raw_pointer_cast(s.d_theta_cols.data()),
        s.n_theta,
        thrust::raw_pointer_cast(s.d_vm_buses.data()),
        thrust::raw_pointer_cast(s.d_vm_cols.data()),
        s.n_vm,
        thrust::raw_pointer_cast(s.d_Sbus.data()),
        /*sbus_stride=*/0,   // single-system NR: shared Sbus
        // MultiSlack (inactive: slack_col=-1, empty vectors → nullptr; kernels skipped)
        s.slack_col,
        s.n_slack,
        thrust::raw_pointer_cast(s.d_slack_prow.data()),
        thrust::raw_pointer_cast(s.d_slack_w.data()),
        thrust::raw_pointer_cast(s.d_slack_feat_pos.data()),
        thrust::raw_pointer_cast(s.d_slack_absorbed.data()),
        // HVDC angle-droop (inactive when n_hvdc==0; kernels + J-zeroing skipped)
        s.n_hvdc,
        /*zero_J_before_fill=*/(s.n_hvdc > 0),
        thrust::raw_pointer_cast(s.d_hvdc_bus1.data()),
        thrust::raw_pointer_cast(s.d_hvdc_bus2.data()),
        thrust::raw_pointer_cast(s.d_hvdc_status.data()),
        thrust::raw_pointer_cast(s.d_hvdc_p0.data()),
        thrust::raw_pointer_cast(s.d_hvdc_k.data()),
        thrust::raw_pointer_cast(s.d_hvdc_lf1.data()),
        thrust::raw_pointer_cast(s.d_hvdc_lf2.data()),
        thrust::raw_pointer_cast(s.d_hvdc_r.data()),
        thrust::raw_pointer_cast(s.d_hvdc_pmax12.data()),
        thrust::raw_pointer_cast(s.d_hvdc_pmax21.data()),
        thrust::raw_pointer_cast(s.d_hvdc_prow1.data()),
        thrust::raw_pointer_cast(s.d_hvdc_prow2.data()),
        thrust::raw_pointer_cast(s.d_hvdc_h11.data()),
        thrust::raw_pointer_cast(s.d_hvdc_h12.data()),
        thrust::raw_pointer_cast(s.d_hvdc_h21.data()),
        thrust::raw_pointer_cast(s.d_hvdc_h22.data()),
        // VoltageControl (inactive when n_vc_ctrl==0; kernels skipped)
        s.n_vc_ctrl,
        s.n_vc_grp,
        s.n_vc_share,
        s.n_vc_feat,
        thrust::raw_pointer_cast(s.d_vc_qrow.data()),
        thrust::raw_pointer_cast(s.d_vc_qcol.data()),
        thrust::raw_pointer_cast(s.d_vc_slope.data()),
        thrust::raw_pointer_cast(s.d_vc_reg_bus.data()),
        thrust::raw_pointer_cast(s.d_vc_vrow.data()),
        thrust::raw_pointer_cast(s.d_vc_grp_start.data()),
        thrust::raw_pointer_cast(s.d_vc_grp_count.data()),
        thrust::raw_pointer_cast(s.d_vc_vset.data()),
        thrust::raw_pointer_cast(s.d_vc_sh_row.data()),
        thrust::raw_pointer_cast(s.d_vc_sh_first.data()),
        thrust::raw_pointer_cast(s.d_vc_sh_other.data()),
        thrust::raw_pointer_cast(s.d_vc_sh_wfirst.data()),
        thrust::raw_pointer_cast(s.d_vc_sh_wother.data()),
        thrust::raw_pointer_cast(s.d_vc_feat_pos.data()),
        thrust::raw_pointer_cast(s.d_vc_feat_val.data()),
        thrust::raw_pointer_cast(s.d_vc_q.data()),
    };

    // NR step-scaling (MaxVoltageChange) -- see acpf_nr_state.cuh's own doc on
    // the constructor params. Off by default; the scratch buffers stay empty
    // (buf.d_scale_max_d{theta,vm} stay nullptr) unless enabled, matching
    // every other opt-in extension of the state.
    buf.scaling_max_voltage_change = s.scaling_max_voltage_change_;
    buf.max_dVa = static_cast<cuda_real_type>(s.max_dVa_);
    buf.max_dVm = static_cast<cuda_real_type>(s.max_dVm_);
    if (s.scaling_max_voltage_change_) {
        buf.d_scale_max_dtheta = thrust::raw_pointer_cast(s.d_scale_max_dtheta.data());
        buf.d_scale_max_dvm    = thrust::raw_pointer_cast(s.d_scale_max_dvm.data());
    }

    // Switchable Vm buses: their Q rows stay identity-pinned in this base
    // solve (see h_switchable_buses' own doc). Reuses the batch mask fields
    // with slot 0; no-op (null / 0) on every un-extended ledger.
    if (s.n_pin > 0) {
        buf.d_J_outer_mask = thrust::raw_pointer_cast(s.d_J_outer.data());
        buf.d_J_inner_mask = thrust::raw_pointer_cast(s.d_J_inner.data());
        buf.d_mask_slot    = thrust::raw_pointer_cast(s.d_pin_slot.data());
        buf.d_mask_row     = thrust::raw_pointer_cast(s.d_pin_row.data());
        buf.d_mask_diag    = thrust::raw_pointer_cast(s.d_pin_diag.data());
        buf.n_mask_rows    = s.n_pin;
    }
    // BranchControl: the base solve's own state (nothing patched into its Ybus)
    if (s.n_bc > 0) {
        buf.bc   = s.bc_static();
        buf.bcs  = s.bc_base_slots();
    }
    if (s.n_sc > 0) {
        buf.sc   = s.sc_static();
        buf.scs  = s.sc_base_slots();
    }
    // Held controllers: offset out of the mismatch, pinned in this base solve.
    if (s.has_vc_held) {
        buf.d_vc_qoff    = thrust::raw_pointer_cast(s.d_vc_qoff.data());
        buf.d_vcp_slot   = thrust::raw_pointer_cast(s.d_hold_vcp_slot.data());
        buf.d_vcp_row    = thrust::raw_pointer_cast(s.d_hold_vcp_row.data());
        buf.d_vcp_ctrl   = thrust::raw_pointer_cast(s.d_hold_vcp_ctrl.data());
        buf.d_vcp_target = thrust::raw_pointer_cast(s.d_hold_vcp_target.data());
        buf.n_vcp        = s.n_hold_vcp;
        if (s.n_hold_jov > 0) {
            buf.d_jov_slot = thrust::raw_pointer_cast(s.d_hold_jov_slot.data());
            buf.d_jov_pos  = thrust::raw_pointer_cast(s.d_hold_jov_pos.data());
            buf.d_jov_val  = thrust::raw_pointer_cast(s.d_hold_jov_val.data());
            buf.n_jov      = s.n_hold_jov;
        }
    }
    return buf;
}

// The Newton-Raphson loop proper, from whatever d_V / d_Sbus / extension
// state the caller left: FACTORIZATION at iteration 0, REFACTORIZATION after
// (ANALYSIS must already be done). Accumulates into t (nb_iter, converged and
// the per-phase totals).
//
//   Convergence is checked AFTER each full NR step (option B): nr_iter_step
//   runs SpMV + fill_F + fill_J + factorize + solve + update_V, and the
//   mismatch left in d_F is tested immediately after.
//
//   Trade-off: the iteration on which ‖F‖∞ first drops below tol has
//   already performed a fill_J + factorize + solve + update_V that was
//   technically unnecessary (dx ≈ 0 for a converged system).  This is
//   acceptable: one extra factorize per solve call is negligible compared
//   to the overall NR cost, and it keeps the loop body uniform with
//   contingency_solver.cu.
static void run_single_system_nr(AcPfNrState& s, const NrIterBuffers& buf,
                                 int max_iter, eigen_real_type tol,
                                 CudaTimer& timer, AcPfTimings& t)
{
    for (int iter = 0; iter < max_iter; ++iter)
    {
        t.nb_iter++;

        NrIterTimings step;
        nr_iter_step(s.spmv, s.dss, s.dss_A, s.dss_x, s.dss_b, buf,
                     s.n_bus, s.n_pvpq, s.n_pq, s.dim_J, s.nnz_Y, s.nnz_J,
                     /*actual_batch=*/1, s.cs, timer,
                     /*first_factorize=*/(iter == 0), step);
        t.t_spmv            += step.t_spmv;
        t.t_fill_F          += step.t_fill_F;
        t.t_fill_J          += step.t_fill_J;
        t.t_first_factorize += step.t_first_factorize;
        t.t_refactorize     += step.t_refactorize;
        if (iter > 0) t.n_refactorize++;
        t.t_solve           += step.t_solve;
        t.t_update_V        += step.t_update_V;

        // ‖F‖∞ convergence check on the mismatch left by nr_iter_step.
        // d_F holds −[ΔP, ΔQ] of the just-updated V; no extra SpMV needed.
        timer.start();
        cuda_real_type norm_F = thrust::transform_reduce(
            thrust::cuda::par.on(s.cs),
            s.d_F.begin(), s.d_F.end(),
            AbsFunctor{},
            cuda_real_type(0.),
            NanMaxFunctor{});
        t.t_mismatch += timer.stop_ms();

        if (norm_F < static_cast<cuda_real_type>(tol)) {
            t.converged = true;
            break;
        }
    }
    // §4.8 (post-loop final check) is no longer needed: nr_iter_step always
    // recomputes d_F before the convergence test above, so t.converged is
    // accurate whether the loop exited via break or by exhausting max_iter.
}

// =============================================================================
// §4  AcPfNrState constructor
// =============================================================================

AcPfNrState::AcPfNrState(
    const Eigen::SparseMatrix<eigen_cplx_type>& Ybus,
    Eigen::Ref<const CplxVect>                  Vinit,
    Eigen::Ref<const CplxVect>                  Sbus_host,
    Eigen::Ref<const Eigen::VectorXi>           pv,
    Eigen::Ref<const Eigen::VectorXi>           pq_in,
    int                                         max_iter,
    eigen_real_type                             tol,
    int                                         device,
    const LedgerData*                           ledger,
    bool                                         presolved_v,
    bool                                         diag_stop_before_state_correction,
    ReorderingAlg                                reordering_alg,
    MatchingAlg                                  matching_alg,
    PivotEpsilonAlg                              pivot_epsilon_alg,
    int                                          ir_n_steps,
    bool                                         debug_base_case,
    bool                                         base_case_only,
    bool                                         scaling_max_voltage_change,
    double                                       max_dVa,
    double                                       max_dVm)
{
    reordering_alg_    = reordering_alg;
    matching_alg_      = matching_alg;
    pivot_epsilon_alg_ = pivot_epsilon_alg;
    ir_n_steps_        = ir_n_steps;
    debug_base_case_   = debug_base_case;
    base_case_only_    = base_case_only;
    max_iter_          = max_iter;
    tol_               = tol;
    scaling_max_voltage_change_ = scaling_max_voltage_change;
    max_dVa_           = max_dVa;
    max_dVm_           = max_dVm;

    // Wall clock for the mixed CPU+GPU init phase; chrono is appropriate here
    // because the work is heterogeneous (CPU preprocessing + device uploads +
    // ANALYSIS launch). Started BEFORE device selection: cudaGetDevice() below
    // is typically the first CUDA driver call in a process, which triggers
    // lazy CUDA context creation -- an expensive (up to ~1s) one-time cost
    // that would otherwise land entirely outside any timed region.
    auto t_wall_start = std::chrono::steady_clock::now();

    // Everything that ran before this body: member construction, dominated by
    // cs's cudaStreamCreate() lazily creating the CUDA context on a process'
    // first CUDA call (tens of ms, one-time, size-independent). Charged to
    // t_context_init_ms below alongside the cuSPARSE/cuDSS setup so it can't
    // masquerade as solve time -- see AcPfNrState::ctor_clock_.
    const double t_pre_body_ms = ms_since(ctor_clock_.t0);

    // =========================================================================
    // Device selection — must happen before any stream/allocation.
    // =========================================================================
    if (device >= 0) {
        int count = 0;
        CHK_CUDA_AC(cudaGetDeviceCount(&count));
        if (device >= count)
            throw std::runtime_error(
                "[acpf_nr] device index " + std::to_string(device)
                + " out of range (device count = " + std::to_string(count) + ")");
        CHK_CUDA_AC(cudaSetDevice(device));
    }
    CHK_CUDA_AC(cudaGetDevice(&device_id_));

    // =========================================================================
    // 4.1  Scalar dimensions
    // =========================================================================
    n_bus  = Ybus.rows();
    n_pv   = pv.size();
    n_pq   = pq_in.size();
    n_pvpq = n_pv + n_pq;
    dim_J  = n_pvpq + n_pq;
    nnz_Y  = Ybus.nonZeros();

    // =========================================================================
    // 4.2  CPU preprocessing
    // =========================================================================

    // pvpq = sorted union of pv and pq (slack buses absent)
    Eigen::VectorXi pvpq_host(n_pvpq);
    pvpq_host << pv, pq_in;
    std::sort(pvpq_host.data(), pvpq_host.data() + n_pvpq);

    // *** Must convert to RowMajor BEFORE building scatter maps ***
    // build_J_structure iterates in CSR (outer=row) order; passing a ColMajor
    // matrix would produce incorrect scatter maps (the bug that was fixed
    // previously by introducing Ybus_rm).
    Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor> Ybus_rm = Ybus;

    // Augmented J skeleton (RowMajor CSR) + dS scatter maps + NRLedger pair lists.
    // Two sources:
    //   • ledger == nullptr → trivial feature-free ledger built from pv/pq (the
    //     skeleton is derived from Ybus by build_J_structure; legacy layout).
    //   • ledger != nullptr → the augmented skeleton + ledger maps read off a
    //     solved lightsim2grid grid; the dS maps are resolved against it.
    std::vector<int> h_map_j11, h_map_j12, h_map_j21, h_map_j22;
    std::vector<int> J_outer_h, J_inner_h;
    std::vector<int> p_buses, p_rows, q_buses, q_rows;
    std::vector<int> theta_buses, theta_cols, vm_buses, vm_cols;

    if (ledger == nullptr) {
        if (reordering_alg_ == ReorderingAlg::Ls2gConstrained
            || reordering_alg_ == ReorderingAlg::Ls2gConstrainedNd
            || reordering_alg_ == ReorderingAlg::Ls2gConstrainedMinFill)
            throw std::runtime_error("reordering_alg 'ls2g_constrained[_nd|_minfill]' needs a lightsim2grid "
                                     "grid (its ordering constraints), not array mode");
        build_J_structure(J_outer_h, J_inner_h,
                          h_map_j11, h_map_j12, h_map_j21, h_map_j22,
                          Ybus_rm, pvpq_host, pq_in);
        dim_J = n_pvpq + n_pq;
        nnz_J = static_cast<int>(J_inner_h.size());

        // Trivial ledger pair lists: P/theta on sorted(pvpq) at rows/cols
        // [0,n_pvpq); Q/vm on pq (input order) at [n_pvpq, dim_J).
        p_buses.resize(n_pvpq); p_rows.resize(n_pvpq);
        q_buses.resize(n_pq);   q_rows.resize(n_pq);
        for (int i = 0; i < n_pvpq; ++i) { p_buses[i] = pvpq_host(i); p_rows[i] = i; }
        for (int i = 0; i < n_pq;   ++i) { q_buses[i] = pq_in(i);     q_rows[i] = n_pvpq + i; }
        theta_buses = p_buses; theta_cols = p_rows;   // theta == P buses (feature-free)
        vm_buses    = q_buses; vm_cols    = q_rows;   // vm    == Q buses
    } else {
        dim_J     = ledger->dim_J;
        J_outer_h = ledger->J_outer;
        J_inner_h = ledger->J_inner;
        nnz_J     = static_cast<int>(J_inner_h.size());
        build_scatter_maps_aug(h_map_j11, h_map_j12, h_map_j21, h_map_j22,
                               J_outer_h, J_inner_h, Ybus_rm,
                               ledger->p_row_of_bus, ledger->q_row_of_bus,
                               ledger->theta_col_of_bus, ledger->vm_col_of_bus);

        // Ledger pair lists, taken DIRECTLY from NRLedger's compact (bus, row/col)
        // registration lists -- NOT reconstructed from the bus-keyed maps. The
        // bus-keyed maps only ever hold the LAST registration per bus ("last
        // registration wins"), so reconstructing pair lists from them silently
        // drops any row/col that was registered but later shadowed there (e.g. a
        // MultiSlack "free_vm_slack" participant bus reused by another
        // extension). lightsim2grid's own NRSystem::_residual() /
        // _compute_trial_V() iterate these exact compact lists, so this must
        // match to reproduce every contribution (see NRLedger's "Multiplicity
        // rules").
        p_buses = ledger->p_buses;         p_rows = ledger->p_rows;
        q_buses = ledger->q_buses;         q_rows = ledger->q_rows;
        theta_buses = ledger->theta_buses; theta_cols = ledger->theta_cols;
        vm_buses = ledger->vm_buses;       vm_cols = ledger->vm_cols;
    }
    n_p = (int)p_buses.size(); n_q = (int)q_buses.size();
    n_theta = (int)theta_buses.size(); n_vm = (int)vm_buses.size();

    // Host-side masking tables for the handle_disconnected_grid mode (solve the
    // largest connected component, mask the rest). Reconstruct the bus→row/col
    // maps from the ledger pair lists and resolve the identity-diagonal nnz
    // position of each bus' (p_row, theta_col) / (q_row, vm_col) against the J
    // skeleton just assembled. Cheap (size n_bus) and always built.
    {
        h_theta_col_of_bus.assign(n_bus, -1);
        h_vm_col_of_bus.assign(n_bus, -1);
        h_p_row_of_bus.assign(n_bus, -1);
        h_q_row_of_bus.assign(n_bus, -1);
        h_p_diag_pos.assign(n_bus, -1);
        h_q_diag_pos.assign(n_bus, -1);
        fused_V_ok = true;
        for (int i = 0; i < n_theta; ++i) {
            if (h_theta_col_of_bus[theta_buses[i]] >= 0) fused_V_ok = false;
            h_theta_col_of_bus[theta_buses[i]] = theta_cols[i];
        }
        for (int i = 0; i < n_vm; ++i) {
            if (h_vm_col_of_bus[vm_buses[i]] >= 0) fused_V_ok = false;
            h_vm_col_of_bus[vm_buses[i]] = vm_cols[i];
        }
        if (fused_V_ok && n_bus > 0) {
            upload_h2d(d_theta_col_of_bus, h_theta_col_of_bus.data(), n_bus, cs);
            upload_h2d(d_vm_col_of_bus, h_vm_col_of_bus.data(), n_bus, cs);
        }
        // (fused_F_ok: no bus owns two P rows or two Q rows, see the upload below)
        fused_F_ok = true;
        for (int i = 0; i < n_p; ++i) {
            int& r = h_p_row_of_bus[p_buses[i]];
            if (r >= 0) fused_F_ok = false;
            r = p_rows[i];
        }
        for (int i = 0; i < n_q; ++i) {
            int& r = h_q_row_of_bus[q_buses[i]];
            if (r >= 0) fused_F_ok = false;
            r = q_rows[i];
        }
        auto find_J_pos = [&](int row, int col) -> int {
            if (row < 0 || col < 0) return -1;
            const int s = J_outer_h[row], e = J_outer_h[row + 1];
            const int* inner = J_inner_h.data();
            const int* it = std::lower_bound(inner + s, inner + e, col);
            if (it == inner + e || *it != col) return -1;
            return static_cast<int>(it - inner);
        };
        for (int bus = 0; bus < n_bus; ++bus) {
            h_p_diag_pos[bus] = find_J_pos(h_p_row_of_bus[bus], h_theta_col_of_bus[bus]);
            h_q_diag_pos[bus] = find_J_pos(h_q_row_of_bus[bus], h_vm_col_of_bus[bus]);
        }

        // Switchable Vm buses: identity-pin their (appended) Q rows for this
        // base solve -- the base case is lightsim2grid's PV labelling, which
        // the rows of a batch may release per slot but the "n" case never
        // does (lightsim2grid runs its warm-up solve pinned too).
        h_switchable_buses.clear();
        if (ledger != nullptr) h_switchable_buses = ledger->switchable_vm_buses;
        std::vector<int> h_pin_slot, h_pin_row, h_pin_diag;
        h_sw_qrow.assign(h_switchable_buses.size(), -1);
        h_sw_qdiag.assign(h_switchable_buses.size(), -1);
        for (size_t k = 0; k < h_switchable_buses.size(); ++k) {
            const int bus = h_switchable_buses[k];
            if (bus < 0 || bus >= n_bus || h_q_row_of_bus[bus] < 0) continue;
            h_sw_qrow[k]  = h_q_row_of_bus[bus];
            h_sw_qdiag[k] = h_q_diag_pos[bus];
            h_pin_slot.push_back(0);
            h_pin_row.push_back(h_q_row_of_bus[bus]);
            h_pin_diag.push_back(h_q_diag_pos[bus]);
        }
        // Spare buses of the topology actions' union pattern (extend_ledger_union, the last
        // n_spare_buses): no element in the base case, an all-zero Ybus row -- both their P
        // and their Q rows identity-pinned in the base solve (F 0 there: the base residual
        // is unchanged). The batch rows mask them per row (Contingency::empty_buses).
        std::vector<int> spares;
        if (ledger != nullptr) {
            spares = ledger->spare_buses;   // by id (a grid's on a multi-grid union), else the last ones
            if (spares.empty())
                for (int bus = n_bus - ledger->n_spare_buses; bus < n_bus; ++bus) spares.push_back(bus);
        }
        for (int bus : spares) {
            if (bus < 0 || bus >= n_bus) throw std::invalid_argument("AcPfNrState: a spare bus out of range");
            if (h_p_row_of_bus[bus] >= 0 && h_p_diag_pos[bus] >= 0) {
                h_pin_slot.push_back(0);
                h_pin_row.push_back(h_p_row_of_bus[bus]);
                h_pin_diag.push_back(h_p_diag_pos[bus]);
            }
            if (h_q_row_of_bus[bus] >= 0 && h_q_diag_pos[bus] >= 0) {
                h_pin_slot.push_back(0);
                h_pin_row.push_back(h_q_row_of_bus[bus]);
                h_pin_diag.push_back(h_q_diag_pos[bus]);
            }
        }
        // A grid on a multi-grid union pattern: the union rows it does not have, each an
        // identity on its absent column (LedgerData::absent_rows / absent_cols)
        if (ledger != nullptr) {
            if (ledger->absent_rows.size() != ledger->absent_cols.size())
                throw std::invalid_argument("AcPfNrState: absent_rows and absent_cols differ in length");
            for (size_t k = 0; k < ledger->absent_rows.size(); ++k) {
                const int r = ledger->absent_rows[k];
                const int pos = find_J_pos(r, ledger->absent_cols[k]);
                if (pos < 0)
                    throw std::invalid_argument("AcPfNrState: an absent (row, column) pair is not in the pattern");
                h_pin_slot.push_back(0);
                h_pin_row.push_back(r);
                h_pin_diag.push_back(pos);
            }
        }
        n_pin = static_cast<int>(h_pin_slot.size());
        if (n_pin > 0) {
            upload_h2d(d_pin_slot, h_pin_slot.data(), n_pin, cs);
            upload_h2d(d_pin_row,  h_pin_row.data(),  n_pin, cs);
            upload_h2d(d_pin_diag, h_pin_diag.data(), n_pin, cs);
        }
        if (!h_sw_qrow.empty()) {
            upload_h2d(d_sw_qrow,  h_sw_qrow.data(),  h_sw_qrow.size(),  cs);
            upload_h2d(d_sw_qdiag, h_sw_qdiag.data(), h_sw_qdiag.size(), cs);
        }
    }

    timings.t_build_J_ms = ms_since(t_wall_start);

    // =========================================================================
    // 4.3  Upload to device  (all on stream cs)
    //
    //   upload_h2d / copy_d2d / zero_d (from cuda_utils.h) wrap
    //   cudaMemcpyAsync / cudaMemsetAsync so every transfer is explicitly
    //   stream-ordered.  thrust::copy with par.on(cs) is NOT used here:
    //   thrust routes all copies involving raw pointers through the GPU
    //   code path (treating them as D→D) regardless of where the data
    //   actually lives, which causes cudaErrorInvalidValue at runtime.
    // =========================================================================

    auto t_upload_start = std::chrono::steady_clock::now();

    // Bus-index arrays (H→D)
    upload_h2d(d_pvpq, pvpq_host.data(),       n_pvpq, cs);
    upload_h2d(d_pq,   pq_in.data(),           n_pq,   cs);

    // NRLedger pair lists (H→D)
    upload_h2d(d_p_buses,     p_buses.data(),     n_p,     cs);
    upload_h2d(d_p_rows,      p_rows.data(),      n_p,     cs);
    upload_h2d(d_q_buses,     q_buses.data(),     n_q,     cs);
    upload_h2d(d_q_rows,      q_rows.data(),      n_q,     cs);
    upload_h2d(d_theta_buses, theta_buses.data(), n_theta, cs);
    upload_h2d(d_theta_cols,  theta_cols.data(),  n_theta, cs);
    upload_h2d(d_vm_buses,    vm_buses.data(),    n_vm,    cs);
    upload_h2d(d_vm_cols,     vm_cols.data(),     n_vm,    cs);
    {
        // Per-bus P / Q rows (the host maps above, last pair wins): the batched
        // adjoint's gen_v term reads them, and the fused SpMV + fill_F of the
        // batch loop too, but only when each bus owns at most one P row and one
        // Q row (fused_F_ok; the ledger's compact lists normally guarantee it;
        // otherwise the batch keeps cuSPARSE + fill_FP / fill_FQ, which write
        // every pair).
        upload_h2d(d_p_row_of_bus, h_p_row_of_bus.data(), n_bus, cs);
        upload_h2d(d_q_row_of_bus, h_q_row_of_bus.data(), n_bus, cs);
        if (fused_F_ok) {
            // Buses by Ybus row length (stable): a warp of the fused kernel
            // then holds rows of (nearly) one length instead of waiting for
            // its longest row (2.7x the useful FP64 work on case2869).
            std::vector<int> order(n_bus);
            for (int i = 0; i < n_bus; ++i) order[i] = i;
            const int* yo = Ybus_rm.outerIndexPtr();
            std::stable_sort(order.begin(), order.end(),
                             [yo](int a, int b) { return yo[a + 1] - yo[a] < yo[b + 1] - yo[b]; });
            upload_h2d(d_bus_order, order.data(), n_bus, cs);
        }
    }

    // Scatter maps (H→D)
    upload_h2d(d_map_j11, h_map_j11.data(), nnz_Y, cs);
    upload_h2d(d_map_j12, h_map_j12.data(), nnz_Y, cs);
    upload_h2d(d_map_j21, h_map_j21.data(), nnz_Y, cs);
    upload_h2d(d_map_j22, h_map_j22.data(), nnz_Y, cs);
    {
        std::vector<char> mapped(static_cast<size_t>(nnz_J), 0);
        for (const std::vector<int>* m : {&h_map_j11, &h_map_j12, &h_map_j21, &h_map_j22})
            for (int p : *m)
                if (p >= 0) mapped[static_cast<size_t>(p)] = 1;
        std::vector<int> unmapped;
        for (int p = 0; p < nnz_J; ++p)
            if (!mapped[static_cast<size_t>(p)]) unmapped.push_back(p);
        if (!unmapped.empty()) upload_h2d(d_J_unmapped_pos, unmapped.data(), unmapped.size(), cs);
        else d_J_unmapped_pos.clear();
    }

    // MultiSlack feature data (distributed slack in the Jacobian). Slack
    // participants are the buses with a nonzero slack weight; each owns a P row
    // in the augmented ledger. We stamp J(slack_p_row, slack_col) = weight and
    // adjust the P mismatch by slack_absorbed·weight (see the MultiSlack kernels).
    if (ledger != nullptr && ledger->has_multislack()) {
        slack_col = ledger->slack_col;
        std::vector<int>            h_prow, h_feat_pos;
        std::vector<cuda_real_type> h_w;
        // resolve a feature position via lower_bound on the (RowMajor) skeleton
        auto find_J_pos = [&](int row, int col) -> int {
            const int s = J_outer_h[row], e = J_outer_h[row + 1];
            const int* in = J_inner_h.data();
            auto it = std::lower_bound(in + s, in + e, col);
            return (it == in + e || *it != col) ? -1 : static_cast<int>(it - in);
        };
        // the participants: every bus with an entry in the slack_absorbed column, whatever its
        // weight -- the reference, the buses of the units that can join the slack (0 for one
        // held at a bound), an NROuterDist_* ledger's reserved ones (the weights then per slot)
        std::vector<int> buses;
        if (!ledger->slack_participant_buses.empty()) {
            buses = ledger->slack_participant_buses;
        } else {
            for (int bus = 0; bus < n_bus; ++bus)
                if (ledger->p_row_of_bus[bus] >= 0 && find_J_pos(ledger->p_row_of_bus[bus], slack_col) >= 0)
                    buses.push_back(bus);
        }
        h_slack_bus.clear();
        for (int bus : buses) {
            const double w = static_cast<size_t>(bus) < ledger->slack_weights.size() ? ledger->slack_weights[bus] : 0.0;
            const int prow = ledger->p_row_of_bus[bus];
            if (prow < 0) continue;   // defensive: a weighted bus must own a P row
            const int pos = find_J_pos(prow, slack_col);
            if (pos < 0)
                throw std::runtime_error("AcPfNrState: slack participant bus " + std::to_string(bus) +
                                         " has no entry in the slack_absorbed column of J");
            h_prow.push_back(prow);
            h_w.push_back(static_cast<cuda_real_type>(w));
            h_feat_pos.push_back(pos);
            h_slack_bus.push_back(bus);
        }
        n_slack = static_cast<int>(h_prow.size());
        upload_h2d(d_slack_prow,     h_prow.data(),     n_slack, cs);
        upload_h2d(d_slack_w,        h_w.data(),        n_slack, cs);
        upload_h2d(d_slack_feat_pos, h_feat_pos.data(), n_slack, cs);
        h_slack_w = h_w;

        // slack_absorbed initial value = Re(Σ Sbus) (mirrors MultiSlack::update_state)
        cuda_real_type sa0 = static_cast<cuda_real_type>(0.);
        for (int i = 0; i < n_bus; ++i) sa0 += static_cast<cuda_real_type>(Sbus_host(i).real());
        slack_absorbed0_ = sa0;
        std::vector<cuda_real_type> h_sa(1, sa0);
        upload_h2d(d_slack_absorbed, h_sa.data(), 1, cs);
    }

    // HVDC angle-droop: per-line raw data + the end P rows / theta-col feature J
    // positions derived from the ledger maps + skeleton. (mirrors Hvdc::register_in
    // / declare_feature_entries; an end at a slack drops the missing row/col.)
    n_hvdc_frz = ledger != nullptr ? static_cast<int>(ledger->hvdc_frz_bus1.size()) : 0;
    if (n_hvdc_frz > 0) {
        auto to_real = [](const std::vector<double>& v) {
            return std::vector<cuda_real_type>(v.begin(), v.end());
        };
        const std::vector<cuda_real_type> p0 = to_real(ledger->hvdc_frz_p0), kk = to_real(ledger->hvdc_frz_k),
                                          lim = to_real(ledger->hvdc_frz_limit);
        upload_h2d(d_hvdc_frz_bus1,  ledger->hvdc_frz_bus1.data(), n_hvdc_frz, cs);
        upload_h2d(d_hvdc_frz_bus2,  ledger->hvdc_frz_bus2.data(), n_hvdc_frz, cs);
        upload_h2d(d_hvdc_frz_dir,   ledger->hvdc_frz_dir.data(),  n_hvdc_frz, cs);
        upload_h2d(d_hvdc_frz_id,    ledger->hvdc_frz_id.data(),   n_hvdc_frz, cs);
        upload_h2d(d_hvdc_frz_p0,    p0.data(),  n_hvdc_frz, cs);
        upload_h2d(d_hvdc_frz_k,     kk.data(),  n_hvdc_frz, cs);
        upload_h2d(d_hvdc_frz_limit, lim.data(), n_hvdc_frz, cs);
    }
    if (ledger != nullptr && ledger->has_hvdc()) {
        // Defensive filter: a droop line should NEVER reach here with either
        // side individually open -- lightsim2grid's own
        // disconnect_if_not_in_main_component clears droop_enabled_ (dropping
        // the line from the ledger entirely) as soon as one converter leaves
        // the main synchronous component, since theta1/theta2 across an open
        // converter is meaningless (the remote angle is unknown/unsolved).
        // Still, exclude any line that fails this invariant rather than
        // silently computing a garbage theta-dependent injection on a
        // perfectly good in-main bus -- see HvdcDroopSolverData::connected1/2
        // in lightsim2grid. Empty connected1/connected2 (older ledger
        // sources) means "not checked" -- keep all lines, unfiltered.
        const int nh_raw = ledger->n_hvdc();
        std::vector<int> keep;
        keep.reserve(nh_raw);
        const bool have_connectivity = (static_cast<int>(ledger->hvdc_connected1.size()) == nh_raw) &&
                                       (static_cast<int>(ledger->hvdc_connected2.size()) == nh_raw);
        for (int e = 0; e < nh_raw; ++e) {
            if (have_connectivity && (!ledger->hvdc_connected1[e] || !ledger->hvdc_connected2[e])) continue;
            keep.push_back(e);
        }
        n_hvdc = static_cast<int>(keep.size());
        if (n_hvdc > 0) {
        auto to_real = [](const std::vector<double>& v) {
            return std::vector<cuda_real_type>(v.begin(), v.end());
        };
        std::vector<cuda_real_type> p0_all=to_real(ledger->hvdc_p0), kk_all=to_real(ledger->hvdc_k),
            lf1_all=to_real(ledger->hvdc_lf1), lf2_all=to_real(ledger->hvdc_lf2),
            rr_all=to_real(ledger->hvdc_r), pm12_all=to_real(ledger->hvdc_pmax12),
            pm21_all=to_real(ledger->hvdc_pmax21);
        std::vector<int> bus1(n_hvdc), bus2(n_hvdc), status(n_hvdc), hid(n_hvdc);
        const bool have_ids = static_cast<int>(ledger->hvdc_id.size()) == nh_raw;
        std::vector<cuda_real_type> p0(n_hvdc), kk(n_hvdc), lf1(n_hvdc), lf2(n_hvdc),
            rr(n_hvdc), pm12(n_hvdc), pm21(n_hvdc);
        for (int i = 0; i < n_hvdc; ++i) {
            const int e = keep[i];
            bus1[i] = ledger->hvdc_bus1[e]; bus2[i] = ledger->hvdc_bus2[e]; status[i] = ledger->hvdc_status[e];
            hid[i]  = have_ids ? ledger->hvdc_id[e] : e;
            p0[i] = p0_all[e]; kk[i] = kk_all[e]; lf1[i] = lf1_all[e]; lf2[i] = lf2_all[e];
            rr[i] = rr_all[e]; pm12[i] = pm12_all[e]; pm21[i] = pm21_all[e];
        }
        upload_h2d(d_hvdc_bus1,   bus1.data(),   n_hvdc, cs);
        upload_h2d(d_hvdc_bus2,   bus2.data(),   n_hvdc, cs);
        upload_h2d(d_hvdc_status, status.data(), n_hvdc, cs);
        upload_h2d(d_hvdc_id,     hid.data(),    n_hvdc, cs);
        h_hvdc_id = hid;
        h_hvdc_status = status;
        upload_h2d(d_hvdc_p0,     p0.data(),   n_hvdc, cs);
        upload_h2d(d_hvdc_k,      kk.data(),   n_hvdc, cs);
        upload_h2d(d_hvdc_lf1,    lf1.data(),  n_hvdc, cs);
        upload_h2d(d_hvdc_lf2,    lf2.data(),  n_hvdc, cs);
        upload_h2d(d_hvdc_r,      rr.data(),   n_hvdc, cs);
        upload_h2d(d_hvdc_pmax12, pm12.data(), n_hvdc, cs);
        upload_h2d(d_hvdc_pmax21, pm21.data(), n_hvdc, cs);

        auto find_J_pos = [&](int row, int col) -> int {
            if (row < 0 || col < 0) return -1;
            const int s = J_outer_h[row], e = J_outer_h[row + 1];
            const int* in = J_inner_h.data();
            auto it = std::lower_bound(in + s, in + e, col);
            return (it == in + e || *it != col) ? -1 : static_cast<int>(it - in);
        };
        std::vector<int> prow1(n_hvdc), prow2(n_hvdc),
                         h11(n_hvdc), h12(n_hvdc), h21(n_hvdc), h22(n_hvdc);
        for (int i = 0; i < n_hvdc; ++i) {
            const int b1 = bus1[i], b2 = bus2[i];
            const int pr1 = ledger->p_row_of_bus[b1], pr2 = ledger->p_row_of_bus[b2];
            const int tc1 = ledger->theta_col_of_bus[b1], tc2 = ledger->theta_col_of_bus[b2];
            prow1[i] = pr1; prow2[i] = pr2;
            h11[i] = find_J_pos(pr1, tc1);
            h12[i] = find_J_pos(pr1, tc2);
            h21[i] = find_J_pos(pr2, tc1);
            h22[i] = find_J_pos(pr2, tc2);
        }
        upload_h2d(d_hvdc_prow1, prow1.data(), n_hvdc, cs);
        upload_h2d(d_hvdc_prow2, prow2.data(), n_hvdc, cs);
        upload_h2d(d_hvdc_h11, h11.data(), n_hvdc, cs);
        upload_h2d(d_hvdc_h12, h12.data(), n_hvdc, cs);
        upload_h2d(d_hvdc_h21, h21.data(), n_hvdc, cs);
        upload_h2d(d_hvdc_h22, h22.data(), n_hvdc, cs);
        }
    }

    // VoltageControl (remote gen + SVC), bordered formulation. The q columns and
    // q/vm rows come from the ledger maps; the custom rows (1 voltage + N-1 sharing
    // per group) are the LAST n_controllers rows, allocated v_row then share_rows
    // per group (the only custom-row source, registered last). Feature entries are
    // constant → flattened to (pos, value) pairs stamped each fill_J.
    if (ledger != nullptr && ledger->has_voltage_control()) {
        n_vc_ctrl  = ledger->vc_n_controllers();
        n_vc_grp   = ledger->vc_n_groups();
        n_vc_share = n_vc_ctrl - n_vc_grp;

        auto find_J_pos = [&](int row, int col) -> int {
            if (row < 0 || col < 0) return -1;
            const int s = J_outer_h[row], e = J_outer_h[row + 1];
            const int* in = J_inner_h.data();
            auto it = std::lower_bound(in + s, in + e, col);
            return (it == in + e || *it != col) ? -1 : static_cast<int>(it - in);
        };

        // per-controller q row / q col and slope. qrow is correctly shared via
        // the bus-keyed map (one physical Q-balance equation per bus); qcol
        // MUST come from the per-controller vc_q_col (NOT the bus-keyed
        // q_col_of_bus, which only keeps the LAST controller registered at a
        // given bus and silently collides whenever two controllers regulate
        // reactive power from the same bus -- see LedgerData::vc_q_col's doc).
        std::vector<int> qrow(n_vc_ctrl), qcol(n_vc_ctrl);
        std::vector<cuda_real_type> slope(n_vc_ctrl);
        for (int j = 0; j < n_vc_ctrl; ++j) {
            const int bus = ledger->vc_bus[j];
            qrow[j] = ledger->q_row_of_bus[bus];
            qcol[j] = ledger->vc_q_col[j];
            slope[j] = static_cast<cuda_real_type>(ledger->vc_slope[j]);
        }

        // the custom rows: explicit (LedgerData::vc_v_rows / vc_share_rows,
        // frozen by ledger_extend.hpp before any row was appended at the end)
        // or, on an un-extended ledger, reconstructed as the contiguous block
        // [dim_J - n_vc_ctrl, dim_J), ordered per group (v_row, then count-1
        // sharing rows) -- lightsim2grid's own layout.
        std::vector<int> vrow(n_vc_grp);
        std::vector<std::vector<int> > share(n_vc_grp);
        if (!ledger->vc_v_rows.empty()) {
            vrow  = ledger->vc_v_rows;
            share = ledger->vc_share_rows;
        } else {
            int cursor = dim_J - n_vc_ctrl;
            for (int g = 0; g < n_vc_grp; ++g) {
                vrow[g] = cursor++;
                const int cnt = ledger->vc_grp_count[g];
                for (int k = 0; k < cnt - 1; ++k) share[g].push_back(cursor++);
            }
        }

        // per-group device arrays
        std::vector<cuda_real_type> vset(n_vc_grp);
        for (int g = 0; g < n_vc_grp; ++g) vset[g] = static_cast<cuda_real_type>(ledger->vc_v_set[g]);
        upload_h2d(d_vc_qrow,      qrow.data(),                 n_vc_ctrl, cs);
        upload_h2d(d_vc_qcol,      qcol.data(),                 n_vc_ctrl, cs);
        upload_h2d(d_vc_slope,     slope.data(),                n_vc_ctrl, cs);
        upload_h2d(d_vc_reg_bus,   ledger->vc_reg_bus.data(),   n_vc_grp,  cs);
        upload_h2d(d_vc_vrow,      vrow.data(),                 n_vc_grp,  cs);
        upload_h2d(d_vc_grp_start, ledger->vc_grp_start.data(), n_vc_grp,  cs);
        upload_h2d(d_vc_grp_count, ledger->vc_grp_count.data(), n_vc_grp,  cs);
        upload_h2d(d_vc_vset,      vset.data(),                 n_vc_grp,  cs);

        // per-sharing-row device arrays + constant feature (pos, value) pairs
        std::vector<int> sh_row, sh_first, sh_other;
        std::vector<cuda_real_type> sh_wfirst, sh_wother;
        std::vector<int> feat_pos;
        std::vector<cuda_real_type> feat_val;
        auto push_feat = [&](int pos, cuda_real_type val) {
            if (pos >= 0) { feat_pos.push_back(pos); feat_val.push_back(val); }
        };
        for (int j = 0; j < n_vc_ctrl; ++j) {
            push_feat(find_J_pos(qrow[j], qcol[j]), static_cast<cuda_real_type>(-1.));  // (q_row, q_col)
            if (ledger->vc_kind[j] == 1)  // SVC slope coupling (v_row, q_col)
                push_feat(find_J_pos(vrow[ledger->vc_group[j]], qcol[j]), slope[j]);
            else if (j == ledger->vc_grp_start[ledger->vc_group[j]])
                // first (non-SVC) controller of its group: the (v_row, q_col)
                // slot exists only when the ledger reserved it
                // (reserve_stranded_controller_slots); stamp its normal value 0
                // every fill so the per-slot stranded override (value 1) always
                // starts from a known state. push_feat skips a missing slot.
                push_feat(find_J_pos(vrow[ledger->vc_group[j]], qcol[j]),
                          static_cast<cuda_real_type>(0.));
        }
        h_vc_vrow = vrow;
        h_vc_vrow_qcol_pos.assign(n_vc_grp, -1);
        h_vc_vrow_vmcol_pos.assign(n_vc_grp, -1);
        h_vc_ctrl_vrow_qcol_pos.assign(n_vc_ctrl, -1);
        h_vc_ctrl_sh_row.assign(n_vc_ctrl, -1);
        h_vc_ctrl_sh_self_pos.assign(n_vc_ctrl, -1);
        h_vc_ctrl_sh_first_pos.assign(n_vc_ctrl, -1);
        for (int j = 0; j < n_vc_ctrl; ++j)
            h_vc_ctrl_vrow_qcol_pos[j] = find_J_pos(vrow[ledger->vc_group[j]], qcol[j]);
        for (int g = 0; g < n_vc_grp; ++g) {
            const int vmcol = ledger->vm_col_of_bus[ledger->vc_reg_bus[g]];
            h_vc_vrow_vmcol_pos[g] = find_J_pos(vrow[g], vmcol);
            h_vc_vrow_qcol_pos[g]  = find_J_pos(vrow[g], qcol[ledger->vc_grp_start[g]]);
            push_feat(find_J_pos(vrow[g], vmcol), static_cast<cuda_real_type>(1.));      // (v_row, vm_col)
            const int first = ledger->vc_grp_start[g];
            const cuda_real_type w_first = static_cast<cuda_real_type>(ledger->vc_weight[first]);
            for (int k = 0; k < ledger->vc_grp_count[g] - 1; ++k) {
                const int other = first + (k + 1);
                const cuda_real_type w_other = static_cast<cuda_real_type>(ledger->vc_weight[other]);
                const int row = share[g][k];
                sh_row.push_back(row); sh_first.push_back(first); sh_other.push_back(other);
                sh_wfirst.push_back(w_first); sh_wother.push_back(w_other);
                h_vc_ctrl_sh_row[other]       = row;
                h_vc_ctrl_sh_self_pos[other]  = find_J_pos(row, qcol[other]);
                h_vc_ctrl_sh_first_pos[other] = find_J_pos(row, qcol[first]);
                push_feat(find_J_pos(row, qcol[other]), w_first);   // (share_row, q_col_{k+1})
                push_feat(find_J_pos(row, qcol[first]), -w_other);  // (share_row, q_col_1)
            }
        }
        n_vc_feat = static_cast<int>(feat_pos.size());

        // the outer loops' may_hold_ formulation: every position it writes per slot
        // (see vc_hold_fill_J_kernel), read off lightsim2grid's union pattern
        vc_may_hold = ledger->outer_loops || ledger->vc_may_trip;
        if (vc_may_hold) {
            std::vector<cuda_real_type> w(n_vc_ctrl);
            std::vector<int> sh_row_c(n_vc_ctrl, -1);
            h_vch_rowpos_off.assign(n_vc_ctrl, -1);
            h_vch_rowpos.clear();
            for (int j = 0; j < n_vc_ctrl; ++j) w[j] = static_cast<cuda_real_type>(ledger->vc_weight[j]);
            for (int g = 0; g < n_vc_grp; ++g) {
                const int first = ledger->vc_grp_start[g];
                const int cnt   = ledger->vc_grp_count[g];
                for (int k = 0; k < cnt - 1; ++k) {
                    const int j = first + (k + 1);
                    sh_row_c[j] = share[g][k];
                    h_vch_rowpos_off[j] = static_cast<int>(h_vch_rowpos.size());
                    for (int o = 0; o < cnt; ++o)
                        h_vch_rowpos.push_back(find_J_pos(share[g][k], qcol[first + o]));
                }
            }
            if (h_vch_rowpos.empty()) h_vch_rowpos.push_back(-1);   // never read; keeps the pointer valid
            upload_h2d(d_vc_weight,      w.data(),                       n_vc_ctrl, cs);
            upload_h2d(d_vch_slope_pos,  h_vc_ctrl_vrow_qcol_pos.data(), n_vc_ctrl, cs);
            upload_h2d(d_vch_vm_pos,     h_vc_vrow_vmcol_pos.data(),     n_vc_grp,  cs);
            upload_h2d(d_vch_sh_row,     sh_row_c.data(),                n_vc_ctrl, cs);
            upload_h2d(d_vch_rowpos_off, h_vch_rowpos_off.data(),        n_vc_ctrl, cs);
            upload_h2d(d_vch_rowpos,     h_vch_rowpos.data(),            h_vch_rowpos.size(), cs);
        }
        if (n_vc_share > 0) {
            upload_h2d(d_vc_sh_row,    sh_row.data(),    n_vc_share, cs);
            upload_h2d(d_vc_sh_first,  sh_first.data(),  n_vc_share, cs);
            upload_h2d(d_vc_sh_other,  sh_other.data(),  n_vc_share, cs);
            upload_h2d(d_vc_sh_wfirst, sh_wfirst.data(), n_vc_share, cs);
            upload_h2d(d_vc_sh_wother, sh_wother.data(), n_vc_share, cs);
        }
        upload_h2d(d_vc_feat_pos, feat_pos.data(), n_vc_feat, cs);
        upload_h2d(d_vc_feat_val, feat_val.data(), n_vc_feat, cs);

        // running reactive injection per controller, reset to 0 each solve
        d_vc_q.resize(n_vc_ctrl);
        zero_d(d_vc_q, cs);

        // lightsim2grid's held controllers (set_hold_frozen_regulators): their frozen
        // output, offset out of the mismatch, is where they start; this base solve
        // pins them the way a batch row does (build_mask_entries' vcp / jov rewrite:
        // a group's first controller through its voltage row -- only when every
        // controller is held --, any other one through its sharing row)
        h_vc_held.assign(n_vc_ctrl, 0);
        h_vc_q_held.assign(n_vc_ctrl, 0.);
        has_vc_held = false;
        if (static_cast<int>(ledger->vc_held.size()) == n_vc_ctrl &&
            static_cast<int>(ledger->vc_q_held.size()) == n_vc_ctrl) {
            for (int j = 0; j < n_vc_ctrl; ++j) {
                h_vc_held[j] = ledger->vc_held[j] ? 1 : 0;
                h_vc_q_held[j] = ledger->vc_held[j] ? ledger->vc_q_held[j] : 0.;
                has_vc_held = has_vc_held || h_vc_held[j];
            }
        }
        if (has_vc_held) {
            std::vector<cuda_real_type> qoff(n_vc_ctrl);
            for (int j = 0; j < n_vc_ctrl; ++j) qoff[j] = static_cast<cuda_real_type>(h_vc_q_held[j]);
            upload_h2d(d_vc_qoff, qoff.data(), n_vc_ctrl, cs);
            copy_d2d(d_vc_q, d_vc_qoff, cs);
            std::vector<int> vs, vr, vc, js, jp;
            std::vector<cuda_real_type> vt, jv;
            auto jov = [&](int pos, cuda_real_type val) {
                if (pos < 0) return;
                js.push_back(0); jp.push_back(pos); jv.push_back(val);
            };
            for (int j = 0; j < n_vc_ctrl; ++j) {
                if (!h_vc_held[j]) continue;
                const int g = ledger->vc_group[j];
                const int first = ledger->vc_grp_start[g];
                int row;
                if (j == first) {
                    row = h_vc_vrow[g];
                    jov(h_vc_vrow_qcol_pos[g], 1);
                    jov(h_vc_vrow_vmcol_pos[g], 0);
                    for (int k = first + 1; k < first + ledger->vc_grp_count[g]; ++k)
                        jov(h_vc_ctrl_vrow_qcol_pos[k], 0);
                } else {
                    row = h_vc_ctrl_sh_row[j];
                    jov(h_vc_ctrl_sh_self_pos[j], 1);
                    jov(h_vc_ctrl_sh_first_pos[j], 0);
                }
                vs.push_back(0); vr.push_back(row); vc.push_back(j);
                vt.push_back(static_cast<cuda_real_type>(h_vc_q_held[j]));
            }
            n_hold_vcp = static_cast<int>(vs.size());
            n_hold_jov = static_cast<int>(js.size());
            upload_h2d(d_hold_vcp_slot, vs.data(), vs.size(), cs);
            upload_h2d(d_hold_vcp_row, vr.data(), vr.size(), cs);
            upload_h2d(d_hold_vcp_ctrl, vc.data(), vc.size(), cs);
            upload_h2d(d_hold_vcp_target, vt.data(), vt.size(), cs);
            if (n_hold_jov > 0) {
                upload_h2d(d_hold_jov_slot, js.data(), js.size(), cs);
                upload_h2d(d_hold_jov_pos, jp.data(), jp.size(), cs);
                upload_h2d(d_hold_jov_val, jv.data(), jv.size(), cs);
            }
        }
    }

    // BranchControl (outer loops: PhaseControl, TransformerVoltageControl): per
    // transformer, its Ybus value positions, the J positions of its shift column / row,
    // its grid data; and the base solve's own state (one slot, at the grid's taps, its
    // controls off -- this base solve trusts V0 and patches nothing)
    if (ledger != nullptr && ledger->n_bc() > 0) {
        n_bc = ledger->n_bc();
        h_bc_trafo = ledger->bc_trafo;
        bc_n_lines = ledger->bc_n_lines;
        auto find_pos = [](const int* outer, const int* inner, int row, int col) -> int {
            if (row < 0 || col < 0) return -1;
            const int* b = inner + outer[row];
            const int* e = inner + outer[row + 1];
            const int* it = std::lower_bound(b, e, col);
            return (it == e || *it != col) ? -1 : static_cast<int>(it - inner);
        };
        std::vector<int> ypos(4 * static_cast<size_t>(n_bc)), jpos(9 * static_cast<size_t>(n_bc), -1),
                         row(n_bc, -1), col(n_bc, -1), rcol(n_bc, -1),
                         jpos_r(4 * static_cast<size_t>(n_bc), -1);
        for (int e = 0; e < n_bc; ++e) {
            const int b1 = ledger->bc_bus1[e], b2 = ledger->bc_bus2[e];
            const int yp[4] = {find_pos(Ybus_rm.outerIndexPtr(), Ybus_rm.innerIndexPtr(), b1, b1),
                               find_pos(Ybus_rm.outerIndexPtr(), Ybus_rm.innerIndexPtr(), b1, b2),
                               find_pos(Ybus_rm.outerIndexPtr(), Ybus_rm.innerIndexPtr(), b2, b1),
                               find_pos(Ybus_rm.outerIndexPtr(), Ybus_rm.innerIndexPtr(), b2, b2)};
            for (int k = 0; k < 4; ++k) {
                if (yp[k] < 0)
                    throw std::runtime_error("AcPfNrState: a BranchControl transformer has no Ybus coefficient");
                ypos[4 * e + k] = yp[k];
            }
            const int c = ledger->bc_shift_col[e], r = ledger->bc_shift_row[e];
            const int* Jo = J_outer_h.data();
            const int* Ji = J_inner_h.data();
            const int p1 = ledger->p_row_of_bus[b1], q1 = ledger->q_row_of_bus[b1];
            const int p2 = ledger->p_row_of_bus[b2], q2 = ledger->q_row_of_bus[b2];
            const int rc = ledger->bc_ratio_col[e];
            if (rc >= 0) {
                rcol[e] = rc;
                jpos_r[4 * e + 0] = find_pos(Jo, Ji, p1, rc);
                jpos_r[4 * e + 1] = find_pos(Jo, Ji, q1, rc);
                jpos_r[4 * e + 2] = find_pos(Jo, Ji, p2, rc);
                jpos_r[4 * e + 3] = find_pos(Jo, Ji, q2, rc);
            }
            if (c < 0) continue;
            col[e] = c;
            row[e] = r;
            const int jp[9] = {find_pos(Jo, Ji, p1, c), find_pos(Jo, Ji, q1, c),
                               find_pos(Jo, Ji, p2, c), find_pos(Jo, Ji, q2, c),
                               find_pos(Jo, Ji, r, c),
                               find_pos(Jo, Ji, r, ledger->theta_col_of_bus[b1]),
                               find_pos(Jo, Ji, r, ledger->theta_col_of_bus[b2]),
                               find_pos(Jo, Ji, r, ledger->vm_col_of_bus[b1]),
                               find_pos(Jo, Ji, r, ledger->vm_col_of_bus[b2])};
            if (jp[4] < 0)
                throw std::runtime_error("AcPfNrState: a phase shifter's row has no entry on its shift column");
            for (int k = 0; k < 9; ++k) jpos[9 * e + k] = jp[k];
        }
        auto to_real = [](const std::vector<double>& v) {
            return std::vector<cuda_real_type>(v.begin(), v.end());
        };
        auto to_cplx = [](const std::vector<double>& v) {
            std::vector<cudaComplexType> out(v.size() / 2);
            for (size_t k = 0; k < out.size(); ++k)
                out[k] = CudaFunHelper::my_make_cuComplex(static_cast<cuda_real_type>(v[2 * k]),
                                                          static_cast<cuda_real_type>(v[2 * k + 1]));
            return out;
        };
        upload_h2d(d_bc_b1, ledger->bc_bus1.data(), n_bc, cs);
        upload_h2d(d_bc_b2, ledger->bc_bus2.data(), n_bc, cs);
        upload_h2d(d_bc_side, ledger->bc_side.data(), n_bc, cs);
        upload_h2d(d_bc_row, row.data(), n_bc, cs);
        upload_h2d(d_bc_col, col.data(), n_bc, cs);
        upload_h2d(d_bc_ypos, ypos.data(), ypos.size(), cs);
        upload_h2d(d_bc_jpos, jpos.data(), jpos.size(), cs);
        upload_h2d(d_bc_rcol, rcol.data(), n_bc, cs);
        upload_h2d(d_bc_jpos_r, jpos_r.data(), jpos_r.size(), cs);
        // the solved ratio groups (BranchControl's RatioGroup)
        build_ctl_groups(bc_groups, ledger->bc_grp_bus, ledger->bc_grp_vm_col, ledger->bc_grp_target,
                         ledger->bc_grp_members, ledger->bc_grp_rows, ledger->bc_ratio_col,
                         J_outer_h.data(), J_inner_h.data(), cs);
        const auto sign = to_real(ledger->bc_sign), rexp = to_real(ledger->bc_rexp),
                   pt = to_real(ledger->bc_p_target), at = to_real(ledger->bc_a_tap0),
                   rt = to_real(ledger->bc_rho_tap0);
        upload_h2d(d_bc_sign, sign.data(), n_bc, cs);
        upload_h2d(d_bc_rexp, rexp.data(), n_bc, cs);
        upload_h2d(d_bc_p_target, pt.data(), n_bc, cs);
        upload_h2d(d_bc_a_tap0, at.data(), n_bc, cs);
        upload_h2d(d_bc_rho_tap0, rt.data(), n_bc, cs);
        const auto tap0 = to_cplx(ledger->bc_tap0), yeff0 = to_cplx(ledger->bc_yeff0);
        upload_h2d(d_bc_tap0, tap0.data(), tap0.size(), cs);
        upload_h2d(d_bc_yeff0, yeff0.data(), yeff0.size(), cs);
        // the base solve's state: BranchControl::_reset at the grid's taps
        d_bcs_a.assign(at.begin(), at.end());
        d_bcs_a_target.assign(at.begin(), at.end());
        d_bcs_a_tap.assign(at.begin(), at.end());
        d_bcs_rho.assign(rt.begin(), rt.end());
        d_bcs_rho_tap.assign(rt.begin(), rt.end());
        d_bcs_tap.assign(tap0.begin(), tap0.end());
        d_bcs_applied.assign(yeff0.begin(), yeff0.end());
        d_bcs_rho_target.assign(rt.begin(), rt.end());
        d_bcs_on.assign(static_cast<size_t>(n_bc), 0);
        d_bcs_ron.assign(static_cast<size_t>(n_bc), 0);
        d_bcs_out.assign(static_cast<size_t>(n_bc), 0);
    }

    // ShuntControl (outer loops: ShuntVoltageControl): per controller its bus' Ybus diagonal
    // position, the J position of its column in its bus' Q row, the grid's susceptance; its
    // groups; and the base solve's own state (nothing patched into its Ybus)
    if (ledger != nullptr && ledger->n_sc() > 0) {
        n_sc = ledger->n_sc();
        std::vector<int> jq(n_sc, -1), ypos(n_sc, -1);
        auto find_pos = [](const int* outer, const int* inner, int row, int col) -> int {
            if (row < 0 || col < 0) return -1;
            const int* b = inner + outer[row];
            const int* e = inner + outer[row + 1];
            const int* it = std::lower_bound(b, e, col);
            return (it == e || *it != col) ? -1 : static_cast<int>(it - inner);
        };
        for (int e = 0; e < n_sc; ++e) {
            const int bus = ledger->sc_bus[e];
            ypos[e] = find_pos(Ybus_rm.outerIndexPtr(), Ybus_rm.innerIndexPtr(), bus, bus);
            if (ypos[e] < 0) throw std::runtime_error("AcPfNrState: a shunt controller's bus has no Ybus diagonal");
            jq[e] = find_pos(J_outer_h.data(), J_inner_h.data(), ledger->sc_q_row[e], ledger->sc_col[e]);
        }
        const std::vector<cuda_real_type> b0(ledger->sc_b0.begin(), ledger->sc_b0.end());
        upload_h2d(d_sc_bus, ledger->sc_bus.data(), n_sc, cs);
        upload_h2d(d_sc_col, ledger->sc_col.data(), n_sc, cs);
        upload_h2d(d_sc_jq, jq.data(), n_sc, cs);
        upload_h2d(d_sc_ypos, ypos.data(), n_sc, cs);
        upload_h2d(d_sc_b0, b0.data(), n_sc, cs);
        build_ctl_groups(sc_groups, ledger->sc_grp_bus, ledger->sc_grp_vm_col, ledger->sc_grp_target,
                         ledger->sc_grp_members, ledger->sc_grp_rows, ledger->sc_col,
                         J_outer_h.data(), J_inner_h.data(), cs);
        d_scs_b.assign(b0.begin(), b0.end());
        d_scs_b_applied.assign(b0.begin(), b0.end());
        d_scs_b_target.assign(b0.begin(), b0.end());
        d_scs_on.assign(static_cast<size_t>(n_sc), 0);
    }

    // Ybus (RowMajor CSR, FP32 complex)  (H→D)
    {
        thrust::host_vector<cudaComplexType> h_yv(nnz_Y);
        for (int i = 0; i < nnz_Y; ++i)
            h_yv[i] = CudaFunHelper::my_make_cuComplex(
                static_cast<cuda_real_type>(Ybus_rm.valuePtr()[i].real()),
                static_cast<cuda_real_type>(Ybus_rm.valuePtr()[i].imag()));
        upload_h2d(d_Ybus_values, h_yv.data(),              nnz_Y,                  cs);
        upload_h2d(d_Ybus_outer,  Ybus_rm.outerIndexPtr(),  Ybus_rm.outerSize() + 1, cs);
        upload_h2d(d_Ybus_inner,  Ybus_rm.innerIndexPtr(),  nnz_Y,                  cs);
    }

    // Sbus  (H→D)
    {
        thrust::host_vector<cudaComplexType> h_s(n_bus);
        for (int i = 0; i < n_bus; ++i)
            h_s[i] = CudaFunHelper::my_make_cuComplex(
                static_cast<cuda_real_type>(Sbus_host(i).real()),
                static_cast<cuda_real_type>(Sbus_host(i).imag()));
        upload_h2d(d_Sbus, h_s.data(), n_bus, cs);
    }

    // V (initial)  (H→D)
    {
        thrust::host_vector<cudaComplexType> h_v(n_bus);
        for (int i = 0; i < n_bus; ++i)
            h_v[i] = CudaFunHelper::my_make_cuComplex(
                static_cast<cuda_real_type>(Vinit(i).real()),
                static_cast<cuda_real_type>(Vinit(i).imag()));
        upload_h2d(d_V, h_v.data(), n_bus, cs);
    }

    // Working vectors — allocate then zero-fill on cs
    //   d_Ibus: overwritten by the first SpMV before it is read; no fill needed.
    d_Ibus.resize(n_bus);
    d_F.resize(dim_J);   zero_d(d_F,  cs);
    d_dx.resize(dim_J);  zero_d(d_dx, cs);

    // Jacobian skeleton (H→D) — augmented or trivial, both in J_outer_h/J_inner_h
    upload_h2d(d_J_outer, J_outer_h.data(), dim_J + 1, cs);
    upload_h2d(d_J_inner, J_inner_h.data(), nnz_J,     cs);
    // own LU (linear_solver OwnLu): the skeleton and the grid's ordering
    // constraints, for own_lu_perm() (orders computed on first use only)
    h_ord_ledger = std::make_shared<LedgerData>();
    h_ord_ledger->dim_J   = dim_J;
    h_ord_ledger->J_outer = J_outer_h;
    h_ord_ledger->J_inner = J_inner_h;
    if (ledger != nullptr && ledger->ord_constraints_read) {
        h_ord_ledger->ord_constraints_read = true;
        h_ord_ledger->ord_follow_ptr = ledger->ord_follow_ptr;
        h_ord_ledger->ord_follow     = ledger->ord_follow;
        h_ord_ledger->ord_lead_ptr   = ledger->ord_lead_ptr;
        h_ord_ledger->ord_lead       = ledger->ord_lead;
        h_ord_ledger->ord_in_order   = ledger->ord_in_order;
        h_ord_ledger->ord_fill_reducing = ledger->ord_fill_reducing;
    }
    // the construction value's constrained order, now: a grid without lightsim2grid's
    // ordering constraints is refused here rather than at the first run (user_perm
    // computes any other alg a session is later switched to on first use)
    (void)user_perm(reordering_alg_);
    d_J_values.resize(nnz_J);  zero_d(d_J_values, cs);

    timings.t_upload_ms = ms_since(t_upload_start);

    // =========================================================================
    // 4.4  cuSPARSE SpMV descriptor  (Ybus · d_V → d_Ibus)
    //
    //   CUSPARSE_POINTER_MODE_HOST: alpha/beta are host-side constants
    //   (h_cplx_one / h_cplx_zero from cu_complex_utils.h).
    //   This avoids the CudaDeviceScalar used in the original code and
    //   sidesteps the device-pointer aliasing bug that caused silent
    //   context corruption.
    //
    //   Timed (through the end of 4.5 below) into timings.t_context_init_ms:
    //   on a process' first CUDA call these dlopen + PTX-JIT the cuSPARSE/
    //   cuDSS backends and create the CUDA context itself, which can dwarf
    //   every other phase regardless of grid size. Keeping it in its own
    //   sub-phase stops that one-time warm-up from being reported as base-case
    //   solve time (see AcPfTimings::t_context_init_ms and warmup()).
    // =========================================================================
    auto t_ctx_start = std::chrono::steady_clock::now();

    CHK_CSP_AC(cusparseCreate(&spmv.handle));
    CHK_CSP_AC(cusparseSetPointerMode(spmv.handle, CUSPARSE_POINTER_MODE_HOST));
    CHK_CSP_AC(cusparseSetStream(spmv.handle, cs));  // bind to our stream

    CHK_CSP_AC(cusparseCreateConstCsr(
        &spmv.mat, n_bus, n_bus, nnz_Y,
        thrust::raw_pointer_cast(d_Ybus_outer.data()),
        thrust::raw_pointer_cast(d_Ybus_inner.data()),
        thrust::raw_pointer_cast(d_Ybus_values.data()),
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_BASE_ZERO, CUDA_C_TYPE));

    CHK_CSP_AC(cusparseCreateConstDnVec(
        &spmv.vec_x, n_bus,
        thrust::raw_pointer_cast(d_V.data()), CUDA_C_TYPE));

    CHK_CSP_AC(cusparseCreateDnVec(
        &spmv.vec_y, n_bus,
        thrust::raw_pointer_cast(d_Ibus.data()), CUDA_C_TYPE));

    CHK_CSP_AC(cusparseSpMV_bufferSize(
        spmv.handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &h_cplx_one, spmv.mat, spmv.vec_x,
        &h_cplx_zero, spmv.vec_y,
        CUDA_C_TYPE, CUSPARSE_SPMV_ALG_DEFAULT, &spmv.buf.size));

    if (spmv.buf.size > 0)
        CHK_CUDA_AC(cudaMalloc(&spmv.buf.ptr, spmv.buf.size));

    // =========================================================================
    // Decide whether this construction needs a cuDSS context at all.
    //
    //   has_ext_state : MultiSlack and/or VoltageControl is active (slack_col/
    //                   n_vc_ctrl are already set above from the ledger).
    //   need_solve    : the has_ext_state one-shot correction in the
    //                   presolved_v block below still needs an actual cuDSS
    //                   solve -- either there's no CPU ground truth to seed
    //                   slack_absorbed/vc_q from (array/tuple mode, or a
    //                   ledger that simply never computed it), or the caller
    //                   explicitly asked to bypass ground truth via
    //                   debug_base_case_ (diagnostic: re-derive via cuDSS
    //                   instead of trusting lightsim2grid's converged state).
    //   need_cudss    : whether ANYTHING in this AcPfNrState needs a cuDSS
    //                   context. Always true for the normal iterative loop
    //                   (!presolved_v) and for AcPfNrSession (base_case_only_
    //                   ==false -- it's the production solver and must keep a
    //                   factorization alive for resolve()/solve_JT()). For
    //                   ContingencyAnalysisSession's/InjectionSweepSession's
    //                   base_state_ (base_case_only_==true) under presolved_v
    //                   with ground truth available, this is false: fill_J
    //                   alone (no factorize) already gives d_J_values_base,
    //                   which is all the direct_base_case_factors strategy
    //                   ever reads from this object (it does its own
    //                   independent factor() on the BATCH solver -- see
    //                   policy_base_case_factors.cuh).
    // =========================================================================
    const bool has_ext_state = (slack_col >= 0) || (n_vc_ctrl > 0);
    // Defensive: only trust vc_q_gt as ground truth if its size actually
    // matches n_vc_ctrl (both ultimately derived from the same ledger, so
    // this should always hold -- see LedgerData's own doc -- but a device
    // upload sized from a mismatched host vector would silently corrupt
    // adjacent GPU memory instead of failing loudly, so this is cheap
    // insurance, not just a diagnostic).
    const bool ledger_has_gt = (ledger != nullptr) && ledger->has_ext_state_ground_truth &&
        (n_vc_ctrl == 0 || static_cast<int>(ledger->vc_q_gt.size()) == n_vc_ctrl);
    const bool need_solve    = has_ext_state && (debug_base_case_ || !ledger_has_gt);
    const bool need_cudss    = !presolved_v || !base_case_only_ || need_solve;

    // =========================================================================
    // 4.5  cuDSS context + ANALYSIS  (symbolic factorisation, paid once) --
    //      skipped entirely when !need_cudss (see above).
    // =========================================================================
    if (need_cudss) {
        CHK_DSS_AC(cudssCreate(&dss.handle));
        CHK_DSS_AC(cudssSetStream(dss.handle, cs));  // bind to our stream
        CHK_DSS_AC(cudssConfigCreate(&dss.config));
        CHK_DSS_AC(cudssDataCreate(dss.handle, &dss.data));
        dss.set_reordering_alg(reordering_alg_);
        dss.set_matching_alg(matching_alg_);
        dss.set_pivot_epsilon_alg(pivot_epsilon_alg_);
        dss.set_ir_n_steps(ir_n_steps_);

        // Sparse J descriptor — values pointer is updated each iteration via
        // cudssMatrixSetValues(); the shape and structure pointers are fixed.
        dss_A.create_csr(dim_J, nnz_J,
            thrust::raw_pointer_cast(d_J_outer.data()),
            thrust::raw_pointer_cast(d_J_inner.data()),
            thrust::raw_pointer_cast(d_J_values.data()));

        // Dense dx (solution) and F (RHS)
        dss_x.create_dn(dim_J, thrust::raw_pointer_cast(d_dx.data()));
        dss_b.create_dn(dim_J, thrust::raw_pointer_cast(d_F.data()));
    }

    timings.t_context_init_ms = t_pre_body_ms + ms_since(t_ctx_start);

    // t_init_ms captured HERE (not right after the H→D uploads above): it must
    // also cover the cuSPARSE SpMV descriptor and, when created, the cuDSS
    // handle/config/data/matrix-descriptor creation just above -- on a
    // process' first CUDA call these dlopen + PTX-JIT the cuSPARSE/cuDSS
    // backends, which can dominate total wall time and would otherwise land
    // in a completely untimed gap.  Measured from ctor_clock_ (not
    // t_wall_start) so it also covers member construction / CUDA-context
    // creation, keeping t_context_init_ms a strict subset of it -- consumers
    // subtract both it and t_build_J_ms (see
    // AcPfTimings::t_host_to_device_ms()).
    timings.t_init_ms = ms_since(ctor_clock_.t0);

    // ANALYSIS: reordering + symbolic factorisation. Skipped along with the
    // rest of the cuDSS context above when !need_cudss.
    // Wall-clock timing via chrono (mixed CPU/GPU work; a CUDA event pair
    // would only capture the GPU tail). analyze() runs on stream cs, so
    // synchronize before sampling the end time -- otherwise the wall-clock
    // could stop while ANALYSIS is still in flight on the GPU.
    if (need_cudss) {
        auto t_analyse = std::chrono::steady_clock::now();
        dss.analyze(dss_A, dss_x, dss_b);
        cs.synchronize();
        timings.t_analyze_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_analyse).count();
    }

    // Ledger-extraction check_solution() timing (measured before this object
    // even existed, in extract_ledger_data() -- see LedgerData). Copied in
    // for visibility only; see AcPfTimings::t_ground_truth_check_ms.
    if (ledger != nullptr)
        timings.t_ground_truth_check_ms = ledger->t_ground_truth_check_ms;

    // =========================================================================
    // 4.6  Newton-Raphson loop  (all computation on cs; see run_single_system_nr)
    // =========================================================================

    // NR step-scaling scratch (size 1, single-system) -- only when enabled.
    if (scaling_max_voltage_change_) {
        d_scale_max_dtheta.resize(1);
        d_scale_max_dvm.resize(1);
    }
    NrIterBuffers buf = make_single_system_buffers(*this);

    CudaTimer timer(cs);  // stream-aware: events recorded on cs

    if (presolved_v) {
        // =====================================================================
        // Presolved-V fast path (init_from_n_powerflow)
        //
        //   Vinit is trusted to already be converged (e.g. lightsim2grid's CPU
        //   KLU solve). Run steps ①-④ once at Vinit — fill_F/fill_J/FACTORIZE —
        //   to validate ‖F(Vinit)‖∞ and prepare J's factors for ensure_JT() /
        //   the direct_base_case_factors batch strategy. d_V itself is NEVER
        //   touched by update_Va/update_Vm in this branch: it stays bit-identical
        //   to the caller-supplied Vinit instead of being perturbed by the
        //   needless solve+update_V the max_iter=1 path used to always perform
        //   (see the trade-off note above nr_iter_step's normal loop below).
        //
        //   Caveat -- extension running state: MultiSlack (slack_absorbed) and
        //   VoltageControl (vc_q) hold state that is NOT a function of V alone
        //   (e.g. a distributed-slack participant's P row measures how much
        //   power the slack must additionally supply beyond its scheduled
        //   Sbus -- that quantity is itself an unknown, not implied by V).
        //   slack_absorbed actually starts at Re(ΣSbus) (see above), vc_q at
        //   zero -- neither is generally right even when V0 is electrically
        //   exact, so a fill_F at (Vinit, stale state) can show a large
        //   residual purely from that. When such an extension is active we
        //   prefer seeding it directly from lightsim2grid's own converged
        //   ground truth (LedgerData::slack_absorbed_gt/vc_q_gt, populated by
        //   extract_ledger_data() after its own check_solution() precondition
        //   -- see ls2g_bridge.cpp), needing no cuDSS at all. Only when that
        //   ground truth isn't available (array/tuple mode) or the caller
        //   explicitly requested debug_base_case_ do we fall back to deriving
        //   it with ONE linear solve (mirroring exactly how lightsim2grid's
        //   own NR loop updates slack_absorbed/vc_q each iteration:
        //   `state += dx(state_col)`), applying ONLY the feature-state kernels
        //   (nr_feature_update) -- never update_Va_kernel/update_Vm_kernel --
        //   so V still never moves either way.
        // =====================================================================
        NrIterTimings step;
        nr_iter_step_prepare(spmv, dss, dss_A, dss_x, dss_b, buf,
                             n_bus, n_pvpq, n_pq, dim_J, nnz_Y, nnz_J,
                             /*actual_batch=*/1, cs, timer,
                             /*first_factorize=*/true, step,
                             /*use_cudss=*/need_cudss);
        timings.t_spmv            += step.t_spmv;
        timings.t_fill_F          += step.t_fill_F;
        timings.t_fill_J          += step.t_fill_J;
        timings.t_first_factorize += step.t_first_factorize;

        if (diag_stop_before_state_correction) {
            // d_F = F(Vinit, state=0), d_J_values = J(Vinit): both already
            // fully populated by nr_iter_step_prepare above. Return without
            // running the cuDSS-based state correction or the throwing
            // residual check -- get_F()/get_J() expose these for an external
            // (e.g. scipy) solve of the SAME linear system.
            timings.nb_iter = 0;
            timings.converged = true;  // not actually checked in this mode
            return;
        }

        if (need_solve) {
            // No ground truth available, or debug_base_case_ explicitly
            // requested bypassing it: derive slack_absorbed/vc_q via cuDSS.
            timer.start();
            dss.solve(dss_A, dss_x, dss_b);
            timings.t_solve += timer.stop_ms();

            timer.start();
            nr_feature_update(buf, dim_J, /*batch=*/1, cs);
            timings.t_update_V += timer.stop_ms();  // feature-state only; d_V untouched

            // Ibus is unchanged (V didn't move): refresh F with the corrected
            // feature state without redoing SpMV/fill_J/factorize.
            nr_iter_step_fill_F(buf, n_bus, dim_J, nnz_J, /*actual_batch=*/1, cs, timer, step);
            timings.t_fill_F += step.t_fill_F;
        } else if (has_ext_state) {
            // Ground truth available (from a solved lightsim2grid grid, whose
            // own state satisfies check_solution()'s precondition) -- seed
            // slack_absorbed/vc_q directly instead of deriving them via cuDSS.
            // No solve, no factorize, no cuDSS context touched at all.
            if (slack_col >= 0) {
                std::vector<cuda_real_type> h_sa(
                    1, static_cast<cuda_real_type>(ledger->slack_absorbed_gt));
                upload_h2d(d_slack_absorbed, h_sa.data(), 1, cs);
            }
            if (n_vc_ctrl > 0) {
                std::vector<cuda_real_type> h_vcq(
                    ledger->vc_q_gt.begin(), ledger->vc_q_gt.end());
                upload_h2d(d_vc_q, h_vcq.data(), n_vc_ctrl, cs);
            }

            // Ibus is unchanged (V didn't move): refresh F with the seeded
            // feature state without redoing SpMV/fill_J/factorize.
            nr_iter_step_fill_F(buf, n_bus, dim_J, nnz_J, /*actual_batch=*/1, cs, timer, step);
            timings.t_fill_F += step.t_fill_F;
        }
        // else: no extension active at all -- nothing to correct, d_F from
        // nr_iter_step_prepare's own fill_F is already the right residual.

        timer.start();
        cuda_real_type norm_F0 = thrust::transform_reduce(
            thrust::cuda::par.on(cs),
            d_F.begin(), d_F.end(),
            AbsFunctor{},
            cuda_real_type(0.),
            NanMaxFunctor{});
        timings.t_mismatch += timer.stop_ms();

        // Guard against tol being tuned for lightsim2grid's FP64 CPU check
        // while the GPU build is FP32 — casting V0 to complex64 alone can push
        // the FP32 residual above a tight FP64 tol even though nothing is wrong.
#ifdef GPUSIM2GRID_REAL_FLOAT
        constexpr cuda_real_type kPresolvedFloor = 1e-4f;
#else
        constexpr cuda_real_type kPresolvedFloor = 1e-10;
#endif
        const cuda_real_type effective_tol =
            std::max(static_cast<cuda_real_type>(tol), kPresolvedFloor);

        timings.nb_iter = 0;
        timings.converged = (norm_F0 < effective_tol);
        if (!timings.converged) {
            throw std::runtime_error(
                "[acpf_nr] presolved_v=true (init_from_n_powerflow) but "
                "||F(V0)||_inf = " + std::to_string(norm_F0) +
                " exceeds effective_tol = " + std::to_string(effective_tol) +
                " (tol=" + std::to_string(tol) + "). The supplied voltage is "
                "not converged for this Ybus/Sbus/ledger -- disable "
                "init_from_n_powerflow or re-check the CPU base-case solve.");
        }
        // d_V left untouched at Vinit; d_J_values holds J(Vinit), already
        // factorized via dss -- ready for ensure_JT() and the
        // direct_base_case_factors batch strategy.
    } else {
        run_single_system_nr(*this, buf, max_iter, tol, timer, timings);
    }

    // =========================================================================
    // 4.9  Snapshot base-case solution (D→D, on cs)
    //
    //   copy_d2d (cuda_utils.h) wraps cudaMemcpyAsync(DeviceToDevice) and
    //   keeps the copies ordered after all NR work on cs.
    // =========================================================================
    copy_d2d(d_V_base,        d_V,        cs);
    copy_d2d(d_J_values_base, d_J_values, cs);

    // cuDSS context intentionally left alive:
    //   ContingencyAnalysisSolver will call REFACTORIZATION / SOLVE directly
    //   on dss / dss_A / dss_b / dss_x, amortising ANALYSIS across the batch.

    // Jᵀ for the adjoint solve (implicit function theorem) is NOT built here:
    // the first solve_JT() builds it (ensure_JT()). A forward-only caller --
    // most of them, and every base_case_only_ instance -- never pays for its
    // own cuDSS context, ANALYSIS and FACTORIZATION.
}

// =============================================================================
// §5  AcPfNrState::copy_V_to_host
// =============================================================================

void AcPfNrState::copy_V_to_host(Eigen::Ref<CplxVect> V_out) const
{
    // Synchronise cs before the D→H transfer.  The host_vector assignment
    // below uses the default stream; without this sync it could race ahead
    // of any pending work on cs and read stale device data.
    cs.synchronize();

    auto t_copy_start = std::chrono::steady_clock::now();
    thrust::host_vector<cudaComplexType> h_V = d_V;   // D→H, default stream
    V_out.resize(n_bus);
    for (int i = 0; i < n_bus; ++i)
        V_out(i) = eigen_cplx_type(
            static_cast<eigen_real_type>(h_V[i].x),
            static_cast<eigen_real_type>(h_V[i].y));
    timings.t_copy_v_to_host_ms = ms_since(t_copy_start);
}

// =============================================================================
// §6  acpf_nr_gpu  —  thin public wrapper  (Python-facing)
// =============================================================================

AcPfTimings acpf_nr_gpu(
    Eigen::Ref<CplxVect>                        V_out,
    const Eigen::SparseMatrix<eigen_cplx_type>& Ybus,
    Eigen::Ref<const CplxVect>                  Vinit,
    Eigen::Ref<const CplxVect>                  Sbus,
    Eigen::Ref<const Eigen::VectorXi>           slack_ids,
    Eigen::Ref<const RealVect>                  slack_weights,
    Eigen::Ref<const Eigen::VectorXi>           pv,
    Eigen::Ref<const Eigen::VectorXi>           pq,
    int                                         max_iter,
    eigen_real_type                             tol,
    int                                         /*nb_solve*/,  // unused for now
    int                                         device
)
{
    (void)slack_ids;
    (void)slack_weights;

    AcPfNrState state(Ybus, Vinit, Sbus, pv, pq, max_iter, tol, device);
    state.copy_V_to_host(V_out);
    return state.timings;
}

// =============================================================================
// §7  AcPfNrSession  —  stateful wrapper; keeps AcPfNrState alive for DLPack
// =============================================================================

AcPfNrSession::AcPfNrSession(
    const Eigen::SparseMatrix<eigen_cplx_type>& Ybus,
    Eigen::Ref<const CplxVect>                  Vinit,
    Eigen::Ref<const CplxVect>                  Sbus,
    Eigen::Ref<const Eigen::VectorXi>           slack_ids,
    Eigen::Ref<const RealVect>                  slack_weights,
    Eigen::Ref<const Eigen::VectorXi>           pv,
    Eigen::Ref<const Eigen::VectorXi>           pq,
    int                                         max_iter,
    eigen_real_type                             tol,
    int                                         device,
    const LedgerData*                           ledger,
    bool                                         presolved_v,
    bool                                         diag_stop_before_state_correction,
    ReorderingAlg                                reordering_alg,
    MatchingAlg                                  matching_alg,
    PivotEpsilonAlg                              pivot_epsilon_alg,
    int                                          ir_n_steps,
    bool                                         debug_base_case,
    bool                                         scaling_max_voltage_change,
    double                                       max_dVa,
    double                                       max_dVm
)
{
    (void)slack_ids;
    (void)slack_weights;
    state_ = std::make_shared<AcPfNrState>(Ybus, Vinit, Sbus, pv, pq,
                                            max_iter, tol, device, ledger,
                                            presolved_v, diag_stop_before_state_correction,
                                            reordering_alg, matching_alg,
                                            pivot_epsilon_alg, ir_n_steps, debug_base_case,
                                            /*base_case_only=*/false,
                                            scaling_max_voltage_change, max_dVa, max_dVm);
}

// =============================================================================
// §7  AcPfNrState::resolve — the NR loop again, on everything already built
// =============================================================================

AcPfTimings AcPfNrState::resolve(Eigen::Ref<const CplxVect> Vinit,
                                 const CplxVect*            Sbus_host,
                                 int                        max_iter,
                                 eigen_real_type            tol)
{
    if (dss.handle == nullptr)
        throw std::runtime_error(
            "[acpf_nr] resolve(): this state has no cuDSS context "
            "(a batch session's base-case-only state)");
    if (Vinit.size() != n_bus)
        throw std::runtime_error(
            "[acpf_nr] resolve(): Vinit has size " + std::to_string(Vinit.size())
            + ", expected n_bus = " + std::to_string(n_bus));
    if (Sbus_host != nullptr && Sbus_host->size() != n_bus)
        throw std::runtime_error(
            "[acpf_nr] resolve(): Sbus has size " + std::to_string(Sbus_host->size())
            + ", expected n_bus = " + std::to_string(n_bus));
    if (max_iter < 0) max_iter = max_iter_;
    if (tol < 0)      tol      = tol_;

    // A fresh record: nothing one-time (context, structure, ANALYSIS) is paid
    // here, so those fields stay 0, like a reused batch run (mark_reused).
    AcPfTimings t;
    auto t_upload_start = std::chrono::steady_clock::now();

    // Same sizes as at construction: upload_h2d's resize is a no-op, so the
    // pointers the cuSPARSE / cuDSS descriptors hold stay valid.
    {
        thrust::host_vector<cudaComplexType> h_v(n_bus);
        for (int i = 0; i < n_bus; ++i)
            h_v[i] = CudaFunHelper::my_make_cuComplex(
                static_cast<cuda_real_type>(Vinit(i).real()),
                static_cast<cuda_real_type>(Vinit(i).imag()));
        upload_h2d(d_V, h_v.data(), n_bus, cs);
    }
    if (Sbus_host != nullptr) {
        thrust::host_vector<cudaComplexType> h_s(n_bus);
        cuda_real_type sa0 = static_cast<cuda_real_type>(0.);
        for (int i = 0; i < n_bus; ++i) {
            h_s[i] = CudaFunHelper::my_make_cuComplex(
                static_cast<cuda_real_type>((*Sbus_host)(i).real()),
                static_cast<cuda_real_type>((*Sbus_host)(i).imag()));
            sa0 += static_cast<cuda_real_type>((*Sbus_host)(i).real());  // same sum as the ctor
        }
        upload_h2d(d_Sbus, h_s.data(), n_bus, cs);
        slack_absorbed0_ = sa0;
    }

    // Extension running state restarts where the ctor starts it.
    if (slack_col >= 0) {
        std::vector<cuda_real_type> h_sa(1, slack_absorbed0_);
        upload_h2d(d_slack_absorbed, h_sa.data(), 1, cs);
    }
    if (n_vc_ctrl > 0) zero_d(d_vc_q, cs);
    cs.synchronize();
    t.t_upload_ms = ms_since(t_upload_start);
    t.t_init_ms   = t.t_upload_ms;   // t_host_to_device_ms() = t_init_ms - build_J - context

    NrIterBuffers buf = make_single_system_buffers(*this);
    CudaTimer timer(cs);
    run_single_system_nr(*this, buf, max_iter, tol, timer, t);

    copy_d2d(d_V_base,        d_V,        cs);
    copy_d2d(d_J_values_base, d_J_values, cs);
    jt_factored_ = false;   // the converged J moved: Jᵀ is refactorized on demand
    cs.synchronize();

    timings = t;
    return t;
}

// =============================================================================
// §7b AcPfNrState adjoint helpers — ensure_JT() and solve_JT()
//
// cuDSS 0.7 exposes CUDSS_CONFIG_SOLVE_MODE for a future transpose mode but
// documents "Other values are not supported" — only 0 (forward solve) works.
// We therefore build Jᵀ explicitly: its CSR skeleton by a host counting sort
// of J's (rows come out sorted, so it is the CSC of J), once, together with
// the position map d_J_to_JT; its values are J's scattered through that map
// (the same scheme as BatchAdjoint). It is factored with a dedicated
// CudssContext. All of it is built by the first solve_JT() -- never by the
// ctor -- and only the FACTORIZATION is redone after a resolve().
// =============================================================================

void AcPfNrState::ensure_JT()
{
    if (jt_factored_) return;
    if (static_cast<int>(d_J_values_base.size()) != nnz_J || dss.handle == nullptr)
        throw std::runtime_error(
            "[acpf_nr] solve_JT(): no converged Jacobian on this state (a "
            "diagnostic early-stop session or a base-case-only state)");

    // Wall-clock (host transpose + uploads + a cuDSS analyze/factorize on the
    // transposed system); synchronized before sampling the end time.
    auto t_prep_start = std::chrono::steady_clock::now();

    if (!jt_analyzed_) {
        thrust::host_vector<int> h_outer(d_J_outer);
        thrust::host_vector<int> h_inner(d_J_inner);
        std::vector<int> h_JT_outer(static_cast<size_t>(dim_J) + 1, 0);
        std::vector<int> h_JT_inner(static_cast<size_t>(nnz_J), 0);
        std::vector<int> h_map(static_cast<size_t>(nnz_J), 0);
        for (int p = 0; p < nnz_J; ++p) ++h_JT_outer[static_cast<size_t>(h_inner[p]) + 1];
        for (int j = 0; j < dim_J; ++j) h_JT_outer[static_cast<size_t>(j) + 1] += h_JT_outer[static_cast<size_t>(j)];
        std::vector<int> fill(h_JT_outer.begin(), h_JT_outer.end() - 1);
        for (int i = 0; i < dim_J; ++i)
            for (int p = h_outer[i]; p < h_outer[i + 1]; ++p) {
                const int pos = fill[static_cast<size_t>(h_inner[p])]++;
                h_JT_inner[static_cast<size_t>(pos)] = i;
                h_map[static_cast<size_t>(p)] = pos;
            }
        upload_h2d(d_JT_outer, h_JT_outer.data(), h_JT_outer.size(), cs);
        upload_h2d(d_JT_inner, h_JT_inner.data(), h_JT_inner.size(), cs);
        upload_h2d(d_J_to_JT,  h_map.data(),      h_map.size(),      cs);
        d_JT_values.resize(nnz_J);
        d_JT_rhs.resize(dim_J);   zero_d(d_JT_rhs, cs);
        d_JT_sol.resize(dim_J);   zero_d(d_JT_sol, cs);
    }

    thrust::scatter(thrust::cuda::par.on(cs),
                    d_J_values_base.begin(), d_J_values_base.end(),
                    d_J_to_JT.begin(), d_JT_values.begin());

    if (!jt_analyzed_) {
        // Stream must be bound immediately after cudssCreate and before
        // cudssConfigCreate / cudssDataCreate (mirrors the pattern for dss).
        CHK_DSS_AC(cudssCreate(&dss_T.handle));
        CHK_DSS_AC(cudssSetStream(dss_T.handle, cs));
        CHK_DSS_AC(cudssConfigCreate(&dss_T.config));
        CHK_DSS_AC(cudssDataCreate(dss_T.handle, &dss_T.data));
        dss_T.set_reordering_alg(reordering_alg_);
        dss_T.set_matching_alg(matching_alg_);
        dss_T.set_pivot_epsilon_alg(pivot_epsilon_alg_);
        dss_T.set_ir_n_steps(ir_n_steps_);

        dss_AT.create_csr(static_cast<int64_t>(dim_J),
                          static_cast<int64_t>(nnz_J),
                          thrust::raw_pointer_cast(d_JT_outer.data()),
                          thrust::raw_pointer_cast(d_JT_inner.data()),
                          thrust::raw_pointer_cast(d_JT_values.data()));
        dss_bT.create_dn(static_cast<int64_t>(dim_J),
                         thrust::raw_pointer_cast(d_JT_rhs.data()));
        dss_xT.create_dn(static_cast<int64_t>(dim_J),
                         thrust::raw_pointer_cast(d_JT_sol.data()));

        dss_T.analyze(dss_AT, dss_xT, dss_bT);
        jt_analyzed_ = true;
    } else {
        dss_AT.set_values(thrust::raw_pointer_cast(d_JT_values.data()));
    }
    dss_T.factorize(dss_AT, dss_xT, dss_bT);

    cs.synchronize();
    timings.t_prepare_jt_ms += ms_since(t_prep_start);
    jt_factored_ = true;
}

void AcPfNrState::solve_JT(const cuda_real_type* d_rhs, cuda_real_type* d_sol)
{
    ensure_JT();

    cuda_real_type* d_JT_rhs_ptr = thrust::raw_pointer_cast(d_JT_rhs.data());
    cuda_real_type* d_JT_sol_ptr = thrust::raw_pointer_cast(d_JT_sol.data());

    // Copy caller's rhs into the internal d_JT_rhs buffer (D→D, stream-ordered)
    CHK_CUDA_AC(cudaMemcpyAsync(
        d_JT_rhs_ptr, d_rhs,
        static_cast<std::size_t>(dim_J) * sizeof(cuda_real_type),
        cudaMemcpyDeviceToDevice, cs));

    // Update the RHS pointer in the descriptor (values in d_JT_rhs may change
    // between backward calls even though the sparsity pattern is fixed).
    dss_bT.set_values(d_JT_rhs_ptr);

    // Solve Jᵀ λ = rhs;  solution written to d_JT_sol.
    dss_T.solve(dss_AT, dss_xT, dss_bT);

    // Copy solution out to caller's buffer (D→D, stream-ordered)
    if (d_sol != d_JT_sol_ptr)
        CHK_CUDA_AC(cudaMemcpyAsync(
            d_sol, d_JT_sol_ptr,
            static_cast<std::size_t>(dim_J) * sizeof(cuda_real_type),
            cudaMemcpyDeviceToDevice, cs));
}

AcPfTimings AcPfNrSession::resolve(Eigen::Ref<const CplxVect> Vinit,
                                   const CplxVect*            Sbus,
                                   int                        max_iter,
                                   eigen_real_type            tol)
{
    return state_->resolve(Vinit, Sbus, max_iter, tol);
}

AcPfTimings AcPfNrSession::timings() const {
    return state_->timings;
}

CplxVect AcPfNrSession::get_v() const {
    CplxVect out(state_->n_bus);
    state_->copy_V_to_host(out);
    return out;
}

int AcPfNrSession::n_pvpq() const { return state_->n_pvpq; }
int AcPfNrSession::n_pq()   const { return state_->n_pq; }
int AcPfNrSession::dim_J()  const { return state_->dim_J; }

std::vector<int> AcPfNrSession::pvpq() const {
    thrust::host_vector<int> h(state_->d_pvpq);
    return std::vector<int>(h.begin(), h.end());
}

std::vector<int> AcPfNrSession::pq() const {
    thrust::host_vector<int> h(state_->d_pq);
    return std::vector<int>(h.begin(), h.end());
}

std::vector<int> AcPfNrSession::p_row_of_bus()     const { return state_->h_p_row_of_bus; }
std::vector<int> AcPfNrSession::q_row_of_bus()     const { return state_->h_q_row_of_bus; }
std::vector<int> AcPfNrSession::theta_col_of_bus() const { return state_->h_theta_col_of_bus; }
std::vector<int> AcPfNrSession::vm_col_of_bus()    const { return state_->h_vm_col_of_bus; }

std::vector<double> AcPfNrSession::get_F() const {
    thrust::host_vector<cuda_real_type> h_F(state_->d_F);
    return std::vector<double>(h_F.begin(), h_F.end());
}

std::vector<double> AcPfNrSession::solve_cudss(const std::vector<double>& rhs) const {
    auto& s = *state_;
    if (static_cast<int>(rhs.size()) != s.dim_J)
        throw std::runtime_error(
            "solve_cudss: rhs size (" + std::to_string(rhs.size()) +
            ") must equal dim_J (" + std::to_string(s.dim_J) + ")");
    std::vector<cuda_real_type> h_rhs(rhs.begin(), rhs.end());
    upload_h2d(s.d_F, h_rhs.data(), s.dim_J, s.cs);
    s.dss.solve(s.dss_A, s.dss_x, s.dss_b);
    thrust::host_vector<cuda_real_type> h_dx(s.d_dx);
    return std::vector<double>(h_dx.begin(), h_dx.end());
}

std::vector<double> AcPfNrSession::residual(const std::vector<double>& dx,
                                            const std::vector<double>& rhs) const {
    auto& s = *state_;
    if (static_cast<int>(dx.size()) != s.dim_J || static_cast<int>(rhs.size()) != s.dim_J)
        throw std::runtime_error("residual: dx and rhs must both have length dim_J");
    thrust::host_vector<int>            h_outer(s.d_J_outer);
    thrust::host_vector<int>            h_inner(s.d_J_inner);
    thrust::host_vector<cuda_real_type> h_vals(s.d_J_values);
    std::vector<double> res(s.dim_J, 0.0);
    for (int row = 0; row < s.dim_J; ++row) {
        double acc = 0.0;
        for (int p = h_outer[row]; p < h_outer[row + 1]; ++p)
            acc += static_cast<double>(h_vals[p]) * dx[h_inner[p]];
        res[row] = acc - rhs[row];
    }
    return res;
}

std::tuple<std::vector<int>, std::vector<int>, std::vector<double>> AcPfNrSession::get_J() const {
    thrust::host_vector<int>            h_outer(state_->d_J_outer);
    thrust::host_vector<int>            h_inner(state_->d_J_inner);
    thrust::host_vector<cuda_real_type> h_vals(state_->d_J_values);
    return {
        std::vector<int>(h_outer.begin(), h_outer.end()),
        std::vector<int>(h_inner.begin(), h_inner.end()),
        std::vector<double>(h_vals.begin(), h_vals.end())
    };
}
// own LU: its elimination order (acpf_nr_state.cuh, own_lu/lu_order.hpp)
// lightsim2grid's constrained order of this J skeleton for `alg` (the batch
// solvers' user permutation, acpf_nr_state.cuh); nullptr for any other alg.
// Computed on first use, once per alg: reordering_alg is mutable on the
// sessions, so the order cannot be the construction value's.
const std::vector<int>* AcPfNrState::user_perm(ReorderingAlg alg) const
{
    if (alg != ReorderingAlg::Ls2gConstrained && alg != ReorderingAlg::Ls2gConstrainedNd
        && alg != ReorderingAlg::Ls2gConstrainedMinFill)
        return nullptr;
    auto it = user_perms_.find(static_cast<int>(alg));
    if (it != user_perms_.end()) return &it->second;
    if (!h_ord_ledger)
        throw std::logic_error("AcPfNrState::user_perm: no J skeleton kept");
    const LedgerData& led = *h_ord_ledger;
    std::vector<int> perm;
    if (alg == ReorderingAlg::Ls2gConstrained) {
        perm = ls2g_constrained_perm(led);   // prototype, throws if unavailable
    } else if (alg == ReorderingAlg::Ls2gConstrainedMinFill) {
        perm = ls2g_constrained_perm(led, Ls2gFillReducing::MinFill);
    } else {
        // prototype: cuDSS's own order of this skeleton, post-moved by lightsim2grid's
        // constraints (GPUSIM2GRID_ND_NO_POSTMOVE, diagnostic: cuDSS's order unchanged)
        std::vector<int> nd = cudss_reorder_perm(dim_J, static_cast<int>(led.J_inner.size()),
                                                 thrust::raw_pointer_cast(d_J_outer.data()),
                                                 thrust::raw_pointer_cast(d_J_inner.data()), cs,
                                                 ReorderingAlg::Default);
        const char* raw = std::getenv("GPUSIM2GRID_ND_NO_POSTMOVE");
        perm = (raw && raw[0] && raw[0] != '0') ? std::move(nd) : apply_ordering_constraints(std::move(nd), led);
    }
    return &user_perms_.emplace(static_cast<int>(alg), std::move(perm)).first->second;
}

const std::vector<int>& AcPfNrState::own_lu_perm(ReorderingAlg alg) const
{
    auto it = own_lu_perms_.find(static_cast<int>(alg));
    if (it != own_lu_perms_.end()) return it->second;
    if (!h_ord_ledger)
        throw std::logic_error("AcPfNrState::own_lu_perm: no J skeleton kept");
    const std::vector<int>* up = user_perm(alg);
    std::vector<int> perm = own_lu::choose_order(alg, h_ord_ledger->dim_J, h_ord_ledger->J_outer,
                                                 h_ord_ledger->J_inner, h_ord_ledger.get(),
                                                 up ? *up : std::vector<int>{});
    return own_lu_perms_.emplace(static_cast<int>(alg), std::move(perm)).first->second;
}

// =============================================================================
// AcPfNrState::adopt_snapshot_features -- see the header
// =============================================================================
namespace {

// dst = [snaps.size() x n_max]: row p the n_p entries of snapshot p's member, then `pad`.
template <typename T>
void pad_rows(thrust::device_vector<T>& dst, const std::vector<const AcPfNrState*>& snaps,
              thrust::device_vector<T> AcPfNrState::* member, int AcPfNrState::* count_of,
              int n_max, T pad, const char* what)
{
    const size_t P = snaps.size();
    thrust::device_vector<T> out(P * static_cast<size_t>(n_max), pad);
    for (size_t p = 0; p < P; ++p) {
        const thrust::device_vector<T>& src = snaps[p]->*member;
        const int n = snaps[p]->*count_of;
        if (n == 0) continue;
        if (static_cast<int>(src.size()) < n)
            throw std::logic_error(std::string("adopt_snapshot_features: ") + what + " shorter than its count");
        cudaMemcpy(thrust::raw_pointer_cast(out.data()) + p * static_cast<size_t>(n_max),
                   thrust::raw_pointer_cast(src.data()), sizeof(T) * static_cast<size_t>(n), cudaMemcpyDeviceToDevice);
    }
    dst.swap(out);
}

}  // namespace

void AcPfNrState::adopt_snapshot_features(const std::vector<const AcPfNrState*>& snaps)
{
    if (snaps.empty()) throw std::invalid_argument("adopt_snapshot_features: no snapshot");
    int n_h = 0, n_c = 0, n_g = 0, n_s = 0, n_f = 0;
    for (const AcPfNrState* b : snaps) {
        if (b->dim_J != dim_J || b->nnz_J != nnz_J)
            throw std::invalid_argument("adopt_snapshot_features: a snapshot off this state's system");
        if (b->n_bc > 0 || b->n_sc > 0)
            throw std::invalid_argument("adopt_snapshot_features: BranchControl / ShuntControl are not supported "
                                        "in a multi-grid batch yet");
        b->cs.synchronize();
        n_h = std::max(n_h, b->n_hvdc);
        n_c = std::max(n_c, b->n_vc_ctrl);
        n_g = std::max(n_g, b->n_vc_grp);
        n_s = std::max(n_s, b->n_vc_share);
        n_f = std::max(n_f, b->n_vc_feat);
    }
    using S = AcPfNrState;
    const cuda_real_type z = 0;
    pad_rows(d_hvdc_bus1, snaps, &S::d_hvdc_bus1, &S::n_hvdc, n_h, 0, "hvdc bus1");
    pad_rows(d_hvdc_bus2, snaps, &S::d_hvdc_bus2, &S::n_hvdc, n_h, 0, "hvdc bus2");
    pad_rows(d_hvdc_status, snaps, &S::d_hvdc_status, &S::n_hvdc, n_h, 0, "hvdc status");
    for (auto m : {&S::d_hvdc_p0, &S::d_hvdc_k, &S::d_hvdc_lf1, &S::d_hvdc_lf2, &S::d_hvdc_r,
                   &S::d_hvdc_pmax12, &S::d_hvdc_pmax21})
        pad_rows(this->*m, snaps, m, &S::n_hvdc, n_h, z, "hvdc parameter");
    for (auto m : {&S::d_hvdc_prow1, &S::d_hvdc_prow2, &S::d_hvdc_h11, &S::d_hvdc_h12, &S::d_hvdc_h21, &S::d_hvdc_h22})
        pad_rows(this->*m, snaps, m, &S::n_hvdc, n_h, -1, "hvdc row / position");
    pad_rows(d_vc_qrow, snaps, &S::d_vc_qrow, &S::n_vc_ctrl, n_c, -1, "vc q row");
    pad_rows(d_vc_qcol, snaps, &S::d_vc_qcol, &S::n_vc_ctrl, n_c, -1, "vc q col");
    pad_rows(d_vc_slope, snaps, &S::d_vc_slope, &S::n_vc_ctrl, n_c, z, "vc slope");
    pad_rows(d_vc_reg_bus, snaps, &S::d_vc_reg_bus, &S::n_vc_grp, n_g, 0, "vc regulated bus");
    pad_rows(d_vc_vrow, snaps, &S::d_vc_vrow, &S::n_vc_grp, n_g, -1, "vc voltage row");
    pad_rows(d_vc_grp_start, snaps, &S::d_vc_grp_start, &S::n_vc_grp, n_g, 0, "vc group start");
    pad_rows(d_vc_grp_count, snaps, &S::d_vc_grp_count, &S::n_vc_grp, n_g, 0, "vc group count");
    pad_rows(d_vc_vset, snaps, &S::d_vc_vset, &S::n_vc_grp, n_g, z, "vc set-point");
    pad_rows(d_vc_sh_row, snaps, &S::d_vc_sh_row, &S::n_vc_share, n_s, -1, "vc sharing row");
    pad_rows(d_vc_sh_first, snaps, &S::d_vc_sh_first, &S::n_vc_share, n_s, 0, "vc sharing first");
    pad_rows(d_vc_sh_other, snaps, &S::d_vc_sh_other, &S::n_vc_share, n_s, 0, "vc sharing other");
    pad_rows(d_vc_sh_wfirst, snaps, &S::d_vc_sh_wfirst, &S::n_vc_share, n_s, z, "vc sharing weight");
    pad_rows(d_vc_sh_wother, snaps, &S::d_vc_sh_wother, &S::n_vc_share, n_s, z, "vc sharing weight");
    pad_rows(d_vc_feat_pos, snaps, &S::d_vc_feat_pos, &S::n_vc_feat, n_f, -1, "vc feature position");
    pad_rows(d_vc_feat_val, snaps, &S::d_vc_feat_val, &S::n_vc_feat, n_f, z, "vc feature value");
    // the hold formulation (outer loops): its J positions and rows by snapshot too; d_vch_rowpos is
    // every snapshot's list end to end, each snapshot's offsets shifted to its part
    bool hold = false;
    for (const AcPfNrState* b : snaps) hold = hold || b->vc_may_hold;
    if (hold) {
        for (const AcPfNrState* b : snaps)
            if (b->n_vc_ctrl > 0 && !b->vc_may_hold)
                throw std::invalid_argument("adopt_snapshot_features: every grid holds its controllers, or none");
        pad_rows(d_vch_slope_pos, snaps, &S::d_vch_slope_pos, &S::n_vc_ctrl, n_c, -1, "vc hold slope position");
        pad_rows(d_vch_sh_row, snaps, &S::d_vch_sh_row, &S::n_vc_ctrl, n_c, -1, "vc hold sharing row");
        pad_rows(d_vc_weight, snaps, &S::d_vc_weight, &S::n_vc_ctrl, n_c, z, "vc weight");
        pad_rows(d_vch_vm_pos, snaps, &S::d_vch_vm_pos, &S::n_vc_grp, n_g, -1, "vc hold vm position");
        std::vector<int> off_all(snaps.size() * static_cast<size_t>(n_c), -1), pos_all;
        for (size_t p = 0; p < snaps.size(); ++p) {
            const AcPfNrState& b = *snaps[p];
            if (b.n_vc_ctrl == 0) continue;
            std::vector<int> off(b.d_vch_rowpos_off.size()), pos(b.d_vch_rowpos.size());
            thrust::copy(b.d_vch_rowpos_off.begin(), b.d_vch_rowpos_off.end(), off.begin());
            thrust::copy(b.d_vch_rowpos.begin(), b.d_vch_rowpos.end(), pos.begin());
            const int shift = static_cast<int>(pos_all.size());
            for (int j = 0; j < b.n_vc_ctrl && static_cast<size_t>(j) < off.size(); ++j)
                if (off[static_cast<size_t>(j)] >= 0)
                    off_all[p * static_cast<size_t>(n_c) + static_cast<size_t>(j)] = off[static_cast<size_t>(j)] + shift;
            pos_all.insert(pos_all.end(), pos.begin(), pos.end());
        }
        if (pos_all.empty()) pos_all.push_back(-1);
        d_vch_rowpos_off.assign(off_all.begin(), off_all.end());
        d_vch_rowpos.assign(pos_all.begin(), pos_all.end());
        vc_may_hold = true;
    }
    // held controllers (set_hold_frozen_regulators): each grid's frozen outputs, 0 for a grid
    // holding none (its model never plan-holds one: qoff only offsets the mismatch there)
    bool held = false;
    for (const AcPfNrState* b : snaps) held = held || b->has_vc_held;
    if (held) {
        std::vector<cuda_real_type> q(snaps.size() * static_cast<size_t>(n_c), z);
        for (size_t p = 0; p < snaps.size(); ++p) {
            const AcPfNrState& b = *snaps[p];
            if (!b.has_vc_held) continue;
            std::vector<cuda_real_type> h(b.d_vc_qoff.size());
            thrust::copy(b.d_vc_qoff.begin(), b.d_vc_qoff.end(), h.begin());
            for (int j = 0; j < b.n_vc_ctrl && static_cast<size_t>(j) < h.size(); ++j)
                q[p * static_cast<size_t>(n_c) + static_cast<size_t>(j)] = h[static_cast<size_t>(j)];
        }
        d_vc_qoff.assign(q.begin(), q.end());
        has_vc_held = true;
        h_vc_held.clear();
        h_vc_q_held.clear();
    } else {
        has_vc_held = false;
    }
    n_hvdc = n_h;
    n_vc_ctrl = n_c;
    n_vc_grp = n_g;
    n_vc_share = n_s;
    n_vc_feat = n_f;
    h_hvdc_status.clear();
    d_hvdc_id.clear();
    h_hvdc_id.clear();
    d_vc_q.assign(static_cast<size_t>(n_c), z);
    multi_snapshot_features = true;
}
