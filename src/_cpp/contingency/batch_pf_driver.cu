// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// =============================================================================
// contingency/batch_pf_driver.cu
//
// Out-of-line method definitions for BatchPfDriver<BatchSource> + explicit
// template instantiations for the two supported sources.
// =============================================================================

#include "batch_pf_driver.cuh"

#include <type_traits>
#include "batch_sources/contingency_batch.cuh"
#include "batch_sources/injection_batch.cuh"
#include "batch_sources/scenario_sweep_batch.cuh"
#include "driver.cuh"                       // run_nr_loop<Policy>
#include "../acpf_nr_kernels.cuh"
#include "../nr_iter_step.cuh"              // NrIterBuffers, BS
#include "../batch_dims_check.hpp"          // check_batch_stride
#include "violation_kernels.cuh"            // check_limit_violations_kernel
#include "../outer/outer_kernels.cuh"       // the outer loops' per-slot controls
#include "slot_ranges.hpp"                  // slot_upload_ranges
#include "../nvtx_range.hpp"                // nsys ranges of the continuous round
#include "../outer/device_outer_model.hpp"  // outer_loops_backend='device'

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/fill.h>
#include <thrust/execution_policy.h>

#include <cusparse.h>
#include <cudss.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <type_traits>
#include <vector>
#include <limits>
#include <stdexcept>
#include <string>
#include <algorithm>

// =============================================================================
// Error-checking macros (scoped local — same pattern as contingency_solver.cu)
// =============================================================================
#define CHK_CUDA_BPF(call)                                                    \
    do {                                                                      \
        cudaError_t _e = (call);                                              \
        if (_e != cudaSuccess)                                                \
            throw std::runtime_error(                                         \
                std::string("[batch_pf] CUDA: ") + cudaGetErrorString(_e));   \
    } while(0)

#define CHK_CSP_BPF(call)                                                     \
    do {                                                                      \
        cusparseStatus_t _s = (call);                                         \
        if (_s != CUSPARSE_STATUS_SUCCESS)                                    \
            throw std::runtime_error(                                         \
                std::string("[batch_pf] cuSPARSE: ")                          \
                + cusparseGetErrorString(_s));                                \
    } while(0)

namespace {
inline double bpf_ms_since(const std::chrono::steady_clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
}
}

// =============================================================================
// blockdiag_csr_kernel
//   Block-diagonal CSR structure of the batched Ybus, written from the
//   single-system arrays already on the device: row (b*n_bus + r) starts at
//   b*nnz + outer[r], entry (b*nnz + i) sits in column b*n_bus + inner[i], and
//   the last row pointer is batch_size*nnz. The inner array is batch_size*nnz
//   ints -- close to a gigabyte at a 10k batch on a 7k-bus grid -- so it is
//   generated where it lives rather than built on the host (a quarter of a
//   second of scattered writes) and pushed through a pageable H→D copy.
//   batch_size*nnz and batch_size*n_bus fit an int (check_batch_stride).
// =============================================================================
__global__ void blockdiag_csr_kernel(
    int n_bus, int nnz, int batch_size,
    const int* __restrict__ outer, const int* __restrict__ inner,
    int* __restrict__ batch_outer, int* __restrict__ batch_inner)
{
    const long long tid     = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    const long long n_outer = static_cast<long long>(batch_size) * n_bus + 1;
    const long long n_inner = static_cast<long long>(batch_size) * nnz;
    if (tid < n_inner) {
        const int b = static_cast<int>(tid / nnz);
        const int i = static_cast<int>(tid - static_cast<long long>(b) * nnz);
        batch_inner[tid] = inner[i] + b * n_bus;
    }
    if (tid < n_outer) {
        if (tid == n_outer - 1) {
            batch_outer[tid] = batch_size * nnz;
        } else {
            const int b = static_cast<int>(tid / n_bus);
            const int r = static_cast<int>(tid - static_cast<long long>(b) * n_bus);
            batch_outer[tid] = outer[r] + b * nnz;
        }
    }
}

// Declared in strategies/cudss_batch_solver.cuh: the same skeleton, for the
// Jacobian of the experimental block-diagonal cuDSS mode.
void cudss_blockdiag_csr(int n, int nnz, int batch,
                         const int* outer, const int* inner,
                         int* batch_outer, int* batch_inner,
                         cudaStream_t cs)
{
    const long long n_outer = static_cast<long long>(batch) * n + 1;
    const long long n_inner = static_cast<long long>(batch) * nnz;
    blockdiag_csr_kernel<<<nr_grid_size(std::max(n_outer, n_inner), BS), BS, 0, cs>>>(
        n, nnz, batch, outer, inner, batch_outer, batch_inner);
    CHK_CUDA_BPF(cudaGetLastError());
}

// =============================================================================
// Constructor
// =============================================================================
template <typename BatchSource>
BatchPfDriver<BatchSource>::BatchPfDriver(
    AcPfNrState&          base_state,
    BatchSource           source,
    int                   n_contingencies_in,
    int                   batch_size,
    int                   nb_iter,
    ContingencySolverType strategy_type,
    int                   refactor_period,
    ReorderingAlg         reordering_alg,
    MatchingAlg           matching_alg,
    PivotEpsilonAlg       pivot_epsilon_alg,
    int                   ir_n_steps,
    bool                  scaling_max_voltage_change,
    double                max_dVa,
    double                max_dVm,
    BatchScheduling       scheduling,
    int                   nb_iter_per_round,
    double                tol,
    LinearSolver          linear_solver,
    const OwnLuConfig&    own_lu,
    const DiagnosticsConfig& diagnostics)
    : base(base_state)
    , source_(std::move(source))
    , n_contingencies(n_contingencies_in)
    , n_active_(source_.n_active())
    , batch_size_(batch_size)
    , nb_iter_(nb_iter)
      // Chunks are formed over the ACTIVE set: disconnected contingencies are
      // compacted out by the source and never occupy a batch slot.
    , n_chunks_((source_.n_active() + batch_size - 1) / batch_size)
    , scaling_max_voltage_change_(scaling_max_voltage_change)
    , max_dVa_(static_cast<cuda_real_type>(max_dVa))
    , max_dVm_(static_cast<cuda_real_type>(max_dVm))
    , reordering_alg_(reordering_alg)
    , matching_alg_(matching_alg)
    , pivot_epsilon_alg_(pivot_epsilon_alg)
    , ir_n_steps_(ir_n_steps)
    , linear_solver_kind_(linear_solver)
    , own_lu_cfg_(own_lu)
    , diag_cfg_(diagnostics)
    , scheduling_(scheduling)
    , nb_iter_per_round_(nb_iter_per_round)
    , tol_(tol)
{
    // Pin this driver's stream and allocations to the same device as base.
    CHK_CUDA_BPF(cudaSetDevice(base.device_id_));

    check_low_rank_strategy(linear_solver, strategy_type, own_lu);

    // The continuous schedule's refusals, before any allocation / ANALYSIS.
    if (scheduling_ == BatchScheduling::Continuous) {
        check_continuous_scheduling(strategy_type, nb_iter_, nb_iter_per_round_, tol_);
    }

    // Emplace the requested policy alternative.
    if (strategy_type == ContingencySolverType::DirectBaseCaseFactors)
        policy_.template emplace<PolicyBaseCaseFactors>();
    else if (strategy_type == ContingencySolverType::DirectIter0Only)
        policy_.template emplace<PolicyIter0Only>();
    else if (strategy_type == ContingencySolverType::DirectRefactorEveryN)
        policy_.template emplace<PolicyRefactorEveryN>(refactor_period);
    // else: leave as default-constructed PolicyRefactorEvery

    base.cs.synchronize();

    const int n_bus  = base.n_bus;
    const int n_pq   = base.n_pq;  (void)n_pq;
    const int n_pvpq = base.n_pvpq; (void)n_pvpq;
    const int dim_J  = base.dim_J;
    const int nnz_Y  = base.nnz_Y;
    const int nnz_J  = base.nnz_J;

    // -------------------------------------------------------------------------
    // Reject batch_size * per-system-stride combinations that hit a hard
    // 32-bit index limit still standing after the ptrdiff_t widening of
    // gpusim2grid's own kernels/launch arithmetic (see the "tid/b widened to
    // ptrdiff_t" comments in acpf_nr_kernels.cu, nr_iter_step.cuh, driver.cuh):
    //   - n_bus, nnz_Y: blockdiag_csr_kernel (below) writes ONE literal
    //     block-diagonal Ybus matrix and BatchPfDriver hands its outer/inner
    //     arrays to cusparseCreateConstCsr with CUSPARSE_INDEX_32I explicitly
    //     -- a hard cuSPARSE requirement gpusim2grid's own arithmetic cannot
    //     lift (see batch_dims_check.hpp's own doc).
    //   - nnz_J, dim_J: our own fill/update/feature kernels are now 64-bit
    //     safe at any batch_size, but cuDSS's own internal indexing into the
    //     batched d_J_values_batch/d_F_batch/d_dx_batch buffers (via
    //     CUDSS_CONFIG_UBATCH_SIZE) is closed-source and unverified at these
    //     scales -- kept as a safety margin, not a known corruption vector.
    // n_contingencies-scaled products (copy_results_to_host, branch-flow and
    // violation output buffers) no longer need this guard: those loops and
    // kernels were widened to 64-bit alongside the rest of this pass.
    // -------------------------------------------------------------------------
    check_batch_stride("BatchPfDriver", "batch_size", batch_size_, "nnz_J", nnz_J);
    check_batch_stride("BatchPfDriver", "batch_size", batch_size_, "dim_J", dim_J);
    check_batch_stride("BatchPfDriver", "batch_size", batch_size_, "n_bus", n_bus);
    check_batch_stride("BatchPfDriver", "batch_size", batch_size_, "nnz_Y", nnz_Y);

    // Source-owned host preprocessing time was captured in the source ctor.
    // Nothing else on the host: the block-diagonal CSR structure below is
    // generated on the device.
    t_preprocess_ms_ = source_.cpu_preprocess_ms();

    // -------------------------------------------------------------------------
    // Block-diagonal CSR structure (outer/inner only; values are tiled per
    // chunk by ContingencyBatch/ScenarioSweepBatch or once at construction by
    // InjectionBatch) + chunk-sized working buffers, all under the t_alloc_ms_
    // wall-clock window.
    // -------------------------------------------------------------------------
    {
        auto t_alloc_start = std::chrono::steady_clock::now();

        // The block-diagonal CSR only serves cuSPARSE's SpMV, i.e. a ledger the fused
        // SpMV + mismatch kernel cannot take (AcPfNrState::fused_F_ok false); the
        // fused path never reads it (batch × nnz_Y ints: ~1 GB at a 10k batch on a
        // 7k-bus grid). Built with spmv_batch below.
        if (!base.fused_F_ok) {
            const long long n_batch_outer = static_cast<long long>(batch_size_) * n_bus + 1;
            const long long n_batch_inner = static_cast<long long>(batch_size_) * nnz_Y;
            d_Ybus_batch_outer.resize(static_cast<size_t>(n_batch_outer));
            d_Ybus_batch_inner.resize(static_cast<size_t>(n_batch_inner));
            blockdiag_csr_kernel<<<nr_grid_size(std::max(n_batch_outer, n_batch_inner), BS), BS, 0, cs>>>(
                n_bus, nnz_Y, batch_size_,
                thrust::raw_pointer_cast(base.d_Ybus_outer.data()),
                thrust::raw_pointer_cast(base.d_Ybus_inner.data()),
                thrust::raw_pointer_cast(d_Ybus_batch_outer.data()),
                thrust::raw_pointer_cast(d_Ybus_batch_inner.data()));
            CHK_CUDA_BPF(cudaGetLastError());
        }

        d_V_batch.resize(static_cast<size_t>(batch_size_) * n_bus);
        d_Ybus_values_batch.resize(static_cast<size_t>(batch_size_) * nnz_Y);
        d_Ibus_batch.resize(static_cast<size_t>(batch_size_) * n_bus);
        d_F_batch.resize(static_cast<size_t>(batch_size_) * dim_J);
        d_dx_batch.resize(static_cast<size_t>(batch_size_) * dim_J);
        d_J_values_batch.resize(static_cast<size_t>(batch_size_) * nnz_J);

        // Per-slot augmented-feature running state (allocated only when active).
        if (base.slack_col >= 0)
            d_slack_absorbed_batch.resize(batch_size_);
        if (base.n_vc_ctrl > 0)
            d_vc_q_batch.resize(static_cast<size_t>(batch_size_) * base.n_vc_ctrl);

        // NR step-scaling scratch (one max|dtheta|/max|dvm| pair per slot).
        if (scaling_max_voltage_change_) {
            d_scale_max_dtheta_batch.resize(batch_size_);
            d_scale_max_dvm_batch.resize(batch_size_);
        }

        d_V_results.resize(static_cast<size_t>(n_contingencies) * n_bus);
        d_residuals.resize(n_contingencies, cuda_real_type(0));

        // Slot schedule staging (see the members' doc).
        h_sched_.resize(static_cast<size_t>(4) * batch_size_);
        d_sched_.resize(static_cast<size_t>(4) * batch_size_);
        h_slot_res_.resize(static_cast<size_t>(batch_size_));
        h_move_.resize(static_cast<size_t>(2) * batch_size_);
        d_move_.resize(static_cast<size_t>(2) * batch_size_);
        d_slot_res_.resize(static_cast<size_t>(batch_size_));
        h_check0_.resize(static_cast<size_t>(batch_size_));
        h_skip0_.resize(static_cast<size_t>(batch_size_));
        d_check0_.resize(static_cast<size_t>(batch_size_));
        d_skip0_.resize(static_cast<size_t>(batch_size_));
        d_res0_.resize(static_cast<size_t>(batch_size_));
        // F once per round: only the continuous schedule binds it (_solve_continuous's
        // bind_f_cache), and the schedule is fixed for this driver's life. A chunked
        // driver would carry batch_size × n_bus × 2 reals for nothing (~1 GB at a
        // 10k batch on a 7k-bus grid in FP64).
        if (base.fused_F_ok && scheduling_ == BatchScheduling::Continuous) {
            d_F_raw_.resize(static_cast<size_t>(batch_size_) * base.n_bus * 2);
            h_fclean_.resize(static_cast<size_t>(batch_size_));
            d_fclean_.resize(static_cast<size_t>(batch_size_));
        }
        sched_done_.record(cs);

        cs.synchronize();
        t_alloc_ms_ = bpf_ms_since(t_alloc_start);
    }

    // -------------------------------------------------------------------------
    // cuSPARSE block-diagonal SpMV descriptor (for the maximum batch_size).
    // The last chunk may be smaller, but the descriptor stays valid since the
    // block structure is identical within each block. Only without the fused
    // kernel (see the block-diagonal CSR above): nr_spmv_fill_F, the one caller
    // of an SpMV, takes the fused path whenever the buffers carry the row maps.
    // -------------------------------------------------------------------------
    if (!base.fused_F_ok) _build_spmv(spmv_batch, batch_size_);

    // -------------------------------------------------------------------------
    // cuDSS uniform-batch context + ANALYSIS + policy init
    // -------------------------------------------------------------------------
    auto t_cudss_start = std::chrono::steady_clock::now();

    linear_solver_.initialize(
        batch_size_,
        dim_J, nnz_J,
        thrust::raw_pointer_cast(base.d_J_outer.data()),
        thrust::raw_pointer_cast(base.d_J_inner.data()),
        thrust::raw_pointer_cast(d_J_values_batch.data()),
        thrust::raw_pointer_cast(d_F_batch.data()),
        thrust::raw_pointer_cast(d_dx_batch.data()),
        cs,
        reordering_alg,
        matching_alg,
        pivot_epsilon_alg,
        ir_n_steps,
        _solver_perm(),             // prototype: ReorderingAlg::Ls2gConstrained; own LU's order
        linear_solver_kind_,
        &own_lu_cfg_,
        &diag_cfg_);

    std::visit([&](auto& policy) {
        policy.initialize_from_base(
            linear_solver_, base,
            thrust::raw_pointer_cast(d_J_values_batch.data()),
            batch_size_, nnz_J, cs);
    }, policy_);

    cs.synchronize();
    // Split the cuDSS context creation (first-touch dlopen/JIT on the first
    // cuDSS use in the process) out of the ANALYSIS cost -- see
    // CudssBatchSolver::context_init_ms() and BatchTimings::t_context_init_ms.
    t_context_init_ms_ = linear_solver_.context_init_ms();
    t_analysis_ms_ = bpf_ms_since(t_cudss_start) - t_context_init_ms_;
    linear_solver_.refresh_factor_stats();   // after the timer: host queries only

    // -------------------------------------------------------------------------
    // Source-specific one-time setup (flat-patch/mask H→D upload for
    // ContingencyBatch; full Sbus_all H→D upload + one-time Ybus D→D tiling
    // for InjectionBatch). Timed separately from cuDSS ANALYSIS above so
    // t_analysis_ms_ isn't a mix of unrelated GPU compute + transfer.
    // -------------------------------------------------------------------------
    auto t_source_start = std::chrono::steady_clock::now();
    {
        BatchPfDriverContext ctx = make_context();
        source_.initialize(ctx, cs);
    }
    cs.synchronize();
    t_source_init_ms_ = bpf_ms_since(t_source_start);
}

// =============================================================================
// make_context
// =============================================================================
template <typename BatchSource>
BatchPfDriverContext BatchPfDriver<BatchSource>::make_context()
{
    return BatchPfDriverContext{
        base,
        thrust::raw_pointer_cast(d_V_batch.data()),
        thrust::raw_pointer_cast(d_Ybus_values_batch.data()),
        batch_size_,
        base.n_bus,
        base.nnz_Y,
    };
}

// =============================================================================
// copy_results_to_host
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::copy_results_to_host(
    CplxVect& V_out, RealVect& res_out) const
{
    cs.synchronize();
    const int n_bus = base.n_bus;

    // Pure host loop (no cuSPARSE/cuDSS 32-bit index constraint involved) --
    // widened to a 64-bit count so n_contingencies * n_bus itself, computed
    // once here, can't silently wrap before V_out.resize()/the loop bound
    // even sees it.
    const long long n_v = static_cast<long long>(n_contingencies) * n_bus;
    thrust::host_vector<cudaComplexType> h_V = d_V_results;
    V_out.resize(n_v);
    for (long long i = 0; i < n_v; ++i)
        V_out(i) = eigen_cplx_type(
            static_cast<eigen_real_type>(h_V[i].x),
            static_cast<eigen_real_type>(h_V[i].y));

    thrust::host_vector<cuda_real_type> h_res = d_residuals;
    res_out.resize(n_contingencies);
    for (int i = 0; i < n_contingencies; ++i)
        res_out(i) = static_cast<eigen_real_type>(h_res[i]);
}

// =============================================================================
// upload_branch_admittances  /  set_branch_data  /  copy_flow_results_to_host
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::upload_branch_admittances(
    Eigen::Ref<const Eigen::VectorXi> branch_from,
    Eigen::Ref<const Eigen::VectorXi> branch_to,
    Eigen::Ref<const CplxVect>        yff_eff,
    Eigen::Ref<const CplxVect>        yft_eff,
    Eigen::Ref<const CplxVect>        ytf_eff,
    Eigen::Ref<const CplxVect>        ytt_eff,
    Eigen::Ref<const RealVect>        bus_vn_kv,
    double                            sn_mva)
{
    n_branches_ = static_cast<int>(branch_from.size());

    // No check_batch_stride guard needed here: compute_branch_flows_kernel's
    // and check_limit_violations_kernel's n_branches_-scaled offsets, and
    // copy_flow_results_to_host's host loop, were all widened to 64-bit
    // alongside the rest of this pass -- neither cuSPARSE nor cuDSS is
    // involved on this path (see the constructor's own check_batch_stride
    // calls for the ones that still are).

    auto t_upload_start = std::chrono::steady_clock::now();
    {
        std::vector<int> h_from(n_branches_), h_to(n_branches_);
        for (int l = 0; l < n_branches_; ++l) {
            h_from[l] = branch_from(l);
            h_to[l]   = branch_to(l);
        }
        upload_h2d(d_branch_from, h_from.data(), n_branches_, cs);
        upload_h2d(d_branch_to,   h_to.data(),   n_branches_, cs);

        const double sqrt3 = std::sqrt(3.0);
        // One current base per terminal: |I| in pu is converted to A with the
        // nominal voltage of the bus the terminal sits on (as lightsim2grid
        // does), so on a transformer (or any branch joining two voltage
        // levels) the two sides get different bases.
        std::vector<cuda_real_type> h_base(n_branches_), h_base_ex(n_branches_);
        for (int l = 0; l < n_branches_; ++l) {
            // An endpoint can be -1 (Kron-reduced / half-open-line endpoint,
            // see check_limit_violations_kernel's own bf/bt>=0 guard) --
            // bus_vn_kv(-1) is an out-of-bounds read (UB, not caught by
            // Eigen without assertions), and if it happens to read something
            // near zero it makes the base +inf, which then poisons the
            // *live* side's reported current (ka_or/ka_ex = finite * inf)
            // into an "infinite" CURRENT violation. Fall back to the other
            // endpoint, which is always valid when this one isn't (a
            // branch can't have both ends Kron-reduced and still appear
            // here). The current on the -1 side itself is 0 in the kernels,
            // so its base only has to be finite.
            const int vn_bus_or = (h_from[l] >= 0) ? h_from[l] : h_to[l];
            const int vn_bus_ex = (h_to[l]   >= 0) ? h_to[l]   : h_from[l];
            const double vn_or = (vn_bus_or >= 0) ? bus_vn_kv(vn_bus_or) : 0.0;
            const double vn_ex = (vn_bus_ex >= 0) ? bus_vn_kv(vn_bus_ex) : 0.0;
            h_base[l] = (vn_bus_or >= 0)
                ? static_cast<cuda_real_type>(sn_mva * 1e6 / (sqrt3 * vn_or * 1e3))
                : cuda_real_type(0);
            h_base_ex[l] = (vn_bus_ex >= 0)
                ? static_cast<cuda_real_type>(sn_mva * 1e6 / (sqrt3 * vn_ex * 1e3))
                : cuda_real_type(0);
        }
        upload_h2d(d_base_current_A, h_base.data(), n_branches_, cs);
        upload_h2d(d_base_current_ex_A, h_base_ex.data(), n_branches_, cs);
    }

    {
        std::vector<cudaComplexType> h_yff_eff(n_branches_), h_yft_eff(n_branches_),
                                     h_ytf_eff(n_branches_), h_ytt_eff(n_branches_);
        for (int l = 0; l < n_branches_; ++l) {
            h_yff_eff[l] = CudaFunHelper::my_make_cuComplex(
                static_cast<cuda_real_type>(yff_eff(l).real()),
                static_cast<cuda_real_type>(yff_eff(l).imag()));
            h_yft_eff[l] = CudaFunHelper::my_make_cuComplex(
                static_cast<cuda_real_type>(yft_eff(l).real()),
                static_cast<cuda_real_type>(yft_eff(l).imag()));
            h_ytf_eff[l] = CudaFunHelper::my_make_cuComplex(
                static_cast<cuda_real_type>(ytf_eff(l).real()),
                static_cast<cuda_real_type>(ytf_eff(l).imag()));
            h_ytt_eff[l] = CudaFunHelper::my_make_cuComplex(
                static_cast<cuda_real_type>(ytt_eff(l).real()),
                static_cast<cuda_real_type>(ytt_eff(l).imag()));
        }
        upload_h2d(d_yff_eff, h_yff_eff.data(), n_branches_, cs);
        upload_h2d(d_yft_eff, h_yft_eff.data(), n_branches_, cs);
        upload_h2d(d_ytf_eff, h_ytf_eff.data(), n_branches_, cs);
        upload_h2d(d_ytt_eff, h_ytt_eff.data(), n_branches_, cs);
    }

    // Full per-bus nominal kV (distinct from the per-branch-endpoint use above
    // folded into d_base_current_A): needed by the fused compute_limit_violations
    // kernel's bus-voltage check, which visits every bus, not just branch ends.
    {
        const int n_bus = base.n_bus;
        std::vector<cuda_real_type> h_bus_vn(n_bus);
        for (int b = 0; b < n_bus; ++b)
            h_bus_vn[b] = static_cast<cuda_real_type>(bus_vn_kv(b));
        upload_h2d(d_bus_vn_kv, h_bus_vn.data(), n_bus, cs);
    }

    cs.synchronize();
    t_branch_data_upload_ms_ = bpf_ms_since(t_upload_start);
    _has_branch_admittances = true;
}

template <typename BatchSource>
void BatchPfDriver<BatchSource>::upload_snapshot_branch_admittances(
    int n_snap,
    Eigen::Ref<const Eigen::VectorXi> branch_from,
    Eigen::Ref<const Eigen::VectorXi> branch_to,
    Eigen::Ref<const CplxVect>        yff_eff,
    Eigen::Ref<const CplxVect>        yft_eff,
    Eigen::Ref<const CplxVect>        ytf_eff,
    Eigen::Ref<const CplxVect>        ytt_eff,
    Eigen::Ref<const RealVect>        bus_vn_kv,
    double                            sn_mva)
{
    const int n_bus = base.n_bus;
    if (n_snap < 1 || branch_from.size() % n_snap != 0)
        throw std::invalid_argument("upload_snapshot_branch_admittances: branch arrays not [n_snap x n_branch]");
    const int nb = static_cast<int>(branch_from.size() / n_snap);
    const Eigen::Index n_all = branch_from.size();
    if (branch_to.size() != n_all || yff_eff.size() != n_all || yft_eff.size() != n_all ||
        ytf_eff.size() != n_all || ytt_eff.size() != n_all ||
        bus_vn_kv.size() != static_cast<Eigen::Index>(n_snap) * n_bus)
        throw std::invalid_argument("upload_snapshot_branch_admittances: sizes differ");
    const auto t_upload_start = std::chrono::steady_clock::now();
    const double sqrt3 = std::sqrt(3.0);
    std::vector<int> h_from(static_cast<size_t>(n_all)), h_to(static_cast<size_t>(n_all));
    std::vector<cuda_real_type> h_base(static_cast<size_t>(n_all)), h_base_ex(static_cast<size_t>(n_all));
    std::vector<cudaComplexType> y[4];
    for (auto& v : y) v.resize(static_cast<size_t>(n_all));
    const Eigen::Ref<const CplxVect>* src[4] = {&yff_eff, &yft_eff, &ytf_eff, &ytt_eff};
    for (Eigen::Index k = 0; k < n_all; ++k) {
        const size_t i = static_cast<size_t>(k);
        const Eigen::Index off = (k / nb) * n_bus;   // this grid's buses
        h_from[i] = branch_from(k);
        h_to[i] = branch_to(k);
        // as upload_branch_admittances: a -1 end takes the other end's nominal voltage
        const int vb_or = h_from[i] >= 0 ? h_from[i] : h_to[i];
        const int vb_ex = h_to[i] >= 0 ? h_to[i] : h_from[i];
        h_base[i] = vb_or >= 0 ? static_cast<cuda_real_type>(sn_mva * 1e6 / (sqrt3 * bus_vn_kv(off + vb_or) * 1e3))
                               : cuda_real_type(0);
        h_base_ex[i] = vb_ex >= 0 ? static_cast<cuda_real_type>(sn_mva * 1e6 / (sqrt3 * bus_vn_kv(off + vb_ex) * 1e3))
                                  : cuda_real_type(0);
        for (int j = 0; j < 4; ++j) {
            const auto v = (*src[j])(k);
            y[j][i] = CudaFunHelper::my_make_cuComplex(static_cast<cuda_real_type>(v.real()),
                                                       static_cast<cuda_real_type>(v.imag()));
        }
    }
    std::vector<cuda_real_type> h_vn(static_cast<size_t>(bus_vn_kv.size()));
    for (Eigen::Index b = 0; b < bus_vn_kv.size(); ++b) h_vn[static_cast<size_t>(b)] = static_cast<cuda_real_type>(bus_vn_kv(b));
    const int n = static_cast<int>(n_all);
    upload_h2d(d_branch_from, h_from.data(), n, cs);
    upload_h2d(d_branch_to, h_to.data(), n, cs);
    upload_h2d(d_base_current_A, h_base.data(), n, cs);
    upload_h2d(d_base_current_ex_A, h_base_ex.data(), n, cs);
    upload_h2d(d_yff_eff, y[0].data(), n, cs);
    upload_h2d(d_yft_eff, y[1].data(), n, cs);
    upload_h2d(d_ytf_eff, y[2].data(), n, cs);
    upload_h2d(d_ytt_eff, y[3].data(), n, cs);
    upload_h2d(d_bus_vn_kv, h_vn.data(), static_cast<int>(h_vn.size()), cs);
    cs.synchronize();
    n_branches_ = nb;
    n_snap_ = n_snap;
    snap_bus_stride_ = n_bus;
    snap_branch_stride_ = nb;
    t_branch_data_upload_ms_ = bpf_ms_since(t_upload_start);
    _has_branch_admittances = true;
}

template <typename BatchSource>
void BatchPfDriver<BatchSource>::set_branch_data(
    Eigen::Ref<const Eigen::VectorXi> branch_from,
    Eigen::Ref<const Eigen::VectorXi> branch_to,
    Eigen::Ref<const CplxVect>        yff_eff,
    Eigen::Ref<const CplxVect>        yft_eff,
    Eigen::Ref<const CplxVect>        ytf_eff,
    Eigen::Ref<const CplxVect>        ytt_eff,
    Eigen::Ref<const RealVect>        bus_vn_kv,
    double                            sn_mva)
{
    upload_branch_admittances(branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff, bus_vn_kv, sn_mva);

    d_or_amps_results.assign(
        static_cast<size_t>(n_contingencies) * n_branches_, cuda_real_type(0));
    d_ex_amps_results.assign(
        static_cast<size_t>(n_contingencies) * n_branches_, cuda_real_type(0));

    _has_branch_data = true;
}

// =============================================================================
// set_violation_limits  (compute_limit_violations)
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::set_violation_limits(
    Eigen::Ref<const RealVect> bus_vmin_kv,
    Eigen::Ref<const RealVect> bus_vmax_kv,
    Eigen::Ref<const RealVect> branch_limit_a1_ka,
    Eigen::Ref<const RealVect> branch_limit_a2_ka,
    double tol,
    double rel_tol,
    int    K,
    int    n_lines)
{
    // K < 1 leaves the compact output empty while the kernel still writes a
    // diverged row's DIVERGENCE record at its slice's first slot
    if (K < 1)
        throw std::invalid_argument(
            "BatchPfDriver::set_violation_limits: violation_capacity must be >= 1, got " + std::to_string(K));
    if (!_has_branch_admittances)
        throw std::runtime_error(
            "BatchPfDriver::set_violation_limits: call upload_branch_admittances "
            "(via ContingencyAnalysisSession::set_branch_data) before enabling "
            "compute_limit_violations.");

    // No check_batch_stride guard needed here: check_limit_violations_kernel's
    // out_c * K output-slice offset was widened to 64-bit (ptrdiff_t)
    // alongside the rest of this pass, and the n_contingencies*K output
    // buffers below are already sized via a size_t-safe assign().

    auto t_setup_start = std::chrono::steady_clock::now();

    // a multi-grid batch: every grid's limits, one after the other (n_snap_ grids)
    const int n_bus = base.n_bus * n_snap_;
    const int n_br = n_branches_ * n_snap_;
    auto to_dev = [&](thrust::device_vector<cuda_real_type>& d,
                       Eigen::Ref<const RealVect> h, int n) {
        if (h.size() < n)
            throw std::invalid_argument("BatchPfDriver::set_violation_limits: a limit array is too short");
        std::vector<cuda_real_type> tmp(n);
        for (int i = 0; i < n; ++i) tmp[i] = static_cast<cuda_real_type>(h(i));
        upload_h2d(d, tmp.data(), n, cs);
    };
    to_dev(d_bus_vmin_kv, bus_vmin_kv, n_bus);
    to_dev(d_bus_vmax_kv, bus_vmax_kv, n_bus);
    to_dev(d_branch_limit_a1_ka, branch_limit_a1_ka, n_br);
    to_dev(d_branch_limit_a2_ka, branch_limit_a2_ka, n_br);

    violation_tol_      = static_cast<cuda_real_type>(tol);
    violation_rel_tol_  = static_cast<cuda_real_type>(rel_tol);
    violation_capacity_ = K;
    n_lines_            = n_lines;

    // K records kept per row AND per type (check_limit_violations_kernel)
    const size_t n_out = static_cast<size_t>(n_contingencies) * static_cast<size_t>(N_OPERATIONAL_VIOLATION_GROUPS * K);
    d_viol_element_type.assign(n_out, 0);
    d_viol_element_id.assign(n_out, 0);
    d_viol_side.assign(n_out, 0);
    d_viol_type.assign(n_out, 0);
    d_viol_value.assign(n_out, cuda_real_type(0));
    d_viol_limit.assign(n_out, cuda_real_type(0));
    // -1 sentinel: "not yet simulated" (overwritten by every active slot's own
    // chunk write; slots never revisited by _solve_chunk -- e.g. disconnected/
    // masked-skip contingencies excluded from the active set -- keep -1).
    d_violation_count.assign(static_cast<size_t>(n_contingencies), -1);
    d_violation_truncated.assign(static_cast<size_t>(n_contingencies), 0);
    d_violation_count_low_voltage.assign(static_cast<size_t>(n_contingencies), -1);
    d_violation_count_high_voltage.assign(static_cast<size_t>(n_contingencies), -1);
    d_violation_count_current.assign(static_cast<size_t>(n_contingencies), -1);

    cs.synchronize();
    t_violation_setup_ms_ = bpf_ms_since(t_setup_start);
    _fused_violations_enabled = true;
}

// =============================================================================
// set_bus_q_check / run_bus_q_check_n  (compute_physical_violations)
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::set_bus_q_check(
    const BusQPlanData& plan, double tol_mvar, int K_q, double residual_tol,
    const unsigned char* d_gen_off, int n_gen)
{
    plan.validate(base.n_bus);
    if (K_q <= 0)
        throw std::runtime_error("BatchPfDriver::set_bus_q_check: K_q (physical_violation_capacity) must be > 0.");
    if (!(tol_mvar >= 0.) || !std::isfinite(tol_mvar))
        throw std::runtime_error("BatchPfDriver::set_bus_q_check: tol_mvar must be a finite, non-negative number.");
    if (d_gen_off != nullptr && n_gen > 0) {
        for (int p = 0; p < plan.n_gen_entries(); ++p)
            if (plan.gen_id(p) >= n_gen)
                throw std::runtime_error(
                    "BatchPfDriver::set_bus_q_check: a generator id of the plan is outside the "
                    "generator-contingency mask's columns.");
    }

    auto t_setup_start = std::chrono::steady_clock::now();

    auto to_dev_r = [&](thrust::device_vector<cuda_real_type>& d, const RealVect& h) {
        std::vector<cuda_real_type> tmp(static_cast<size_t>(h.size()));
        for (Eigen::Index i = 0; i < h.size(); ++i) tmp[static_cast<size_t>(i)] = static_cast<cuda_real_type>(h(i));
        upload_h2d(d, tmp.data(), static_cast<int>(h.size()), cs);
    };
    auto to_dev_i = [&](thrust::device_vector<int>& d, const Eigen::VectorXi& h) {
        upload_h2d(d, h.data(), static_cast<int>(h.size()), cs);
    };
    to_dev_i(d_bq_bus_solver, plan.bus_solver);
    to_dev_i(d_bq_n_fixed,    plan.n_fixed);
    to_dev_i(d_bq_gen_start,  plan.gen_start);
    to_dev_i(d_bq_gen_id,     plan.gen_id);
    to_dev_r(d_bq_qmin_fixed, plan.qmin_fixed_mvar);
    to_dev_r(d_bq_qmax_fixed, plan.qmax_fixed_mvar);
    to_dev_r(d_bq_bmin_sum,   plan.bmin_sum_pu);
    to_dev_r(d_bq_bmax_sum,   plan.bmax_sum_pu);
    to_dev_r(d_bq_gen_qmin,   plan.gen_qmin_mvar);
    to_dev_r(d_bq_gen_qmax,   plan.gen_qmax_mvar);

    // a skip mask uploaded for another plan no longer lines up
    if (bus_q_skip_stride_ != 0 && bus_q_skip_stride_ != plan.n_check) {
        d_bq_row_skip.clear();
        d_bq_row_skip.shrink_to_fit();
        bus_q_skip_stride_ = 0;
    }

    bus_q_n_check_      = plan.n_check;
    bus_q_capacity_     = K_q;
    bus_q_n_gen_        = (d_gen_off != nullptr) ? n_gen : 0;
    d_bq_gen_off_       = (n_gen > 0) ? d_gen_off : nullptr;
    bus_q_tol_mvar_     = static_cast<cuda_real_type>(tol_mvar);
    bus_q_sn_mva_       = static_cast<cuda_real_type>(plan.sn_mva);
    bus_q_residual_tol_ = static_cast<cuda_real_type>(residual_tol);

    // K_q records kept per row AND per type (check_bus_q_violations_kernel)
    const size_t row_q = static_cast<size_t>(N_BUS_Q_VIOLATION_GROUPS * K_q);
    const size_t n_out = static_cast<size_t>(n_contingencies) * row_q;
    d_bq_out_bus_id.assign(n_out, 0);
    d_bq_out_type.assign(n_out, 0);
    d_bq_out_value.assign(n_out, cuda_real_type(0));
    d_bq_out_limit.assign(n_out, cuda_real_type(0));
    // -1 sentinel: "never simulated" (a slot compacted out of the active set);
    // every simulated row overwrites it with 0..K_q.
    d_bq_count.assign(static_cast<size_t>(n_contingencies), -1);
    d_bq_truncated.assign(static_cast<size_t>(n_contingencies), 0);
    d_bq_n_bus_id.assign(row_q, 0);
    d_bq_n_type.assign(row_q, 0);
    d_bq_n_value.assign(row_q, cuda_real_type(0));
    d_bq_n_limit.assign(row_q, cuda_real_type(0));
    d_bq_n_count.assign(1, 0);
    d_bq_n_truncated.assign(1, 0);

    cs.synchronize();
    t_bus_q_setup_ms_ = bpf_ms_since(t_setup_start);
    _bus_q_enabled = true;
}

template <typename BatchSource>
void BatchPfDriver<BatchSource>::run_bus_q_check_n()
{
    if (!_bus_q_enabled)
        throw std::runtime_error("BatchPfDriver::run_bus_q_check_n: call set_bus_q_check first.");
    auto t_start = std::chrono::steady_clock::now();
    check_bus_q_violations_kernel<<<1, BS, 0, cs>>>(
        thrust::raw_pointer_cast(base.d_V_base.data()),
        thrust::raw_pointer_cast(base.d_Ybus_values.data()),
        thrust::raw_pointer_cast(base.d_Ybus_outer.data()),
        thrust::raw_pointer_cast(base.d_Ybus_inner.data()),
        thrust::raw_pointer_cast(base.d_Sbus.data()), /*sbus_stride=*/0,
        /*d_residuals=*/nullptr, bus_q_residual_tol_,
        bus_q_n_check_,
        thrust::raw_pointer_cast(d_bq_bus_solver.data()),
        thrust::raw_pointer_cast(d_bq_qmin_fixed.data()),
        thrust::raw_pointer_cast(d_bq_qmax_fixed.data()),
        thrust::raw_pointer_cast(d_bq_n_fixed.data()),
        thrust::raw_pointer_cast(d_bq_bmin_sum.data()),
        thrust::raw_pointer_cast(d_bq_bmax_sum.data()),
        thrust::raw_pointer_cast(d_bq_gen_start.data()),
        thrust::raw_pointer_cast(d_bq_gen_id.data()),
        thrust::raw_pointer_cast(d_bq_gen_qmin.data()),
        thrust::raw_pointer_cast(d_bq_gen_qmax.data()),
        /*d_gen_off=*/nullptr, /*n_gen=*/0,
        /*d_row_skip=*/nullptr, /*skip_stride=*/0,
        bus_q_sn_mva_, bus_q_tol_mvar_,
        base.n_bus, base.nnz_Y,
        /*c_start=*/0, /*actual_batch=*/1, bus_q_capacity_,
        /*d_result_map=*/nullptr, /*d_slot_active=*/nullptr,
        thrust::raw_pointer_cast(d_bq_n_bus_id.data()),
        thrust::raw_pointer_cast(d_bq_n_type.data()),
        thrust::raw_pointer_cast(d_bq_n_value.data()),
        thrust::raw_pointer_cast(d_bq_n_limit.data()),
        thrust::raw_pointer_cast(d_bq_n_count.data()),
        thrust::raw_pointer_cast(d_bq_n_truncated.data()));
    CHK_CUDA_BPF(cudaGetLastError());
    cs.synchronize();
    t_bus_q_setup_ms_ += bpf_ms_since(t_start);
}

// =============================================================================
// set_hvdc_p_check / run_hvdc_p_check_n  (compute_physical_violations)
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::set_hvdc_p_check(double tol_mw, double sn_mva, int K_p, double residual_tol)
{
    if (K_p <= 0)
        throw std::runtime_error("BatchPfDriver::set_hvdc_p_check: K_p (physical_violation_capacity) must be > 0.");
    if (!(tol_mw >= 0.) || !std::isfinite(tol_mw))
        throw std::runtime_error("BatchPfDriver::set_hvdc_p_check: tol_mw must be a finite, non-negative number.");
    if (!(sn_mva > 0.))
        throw std::runtime_error("BatchPfDriver::set_hvdc_p_check: sn_mva must be > 0.");

    auto t_setup_start = std::chrono::steady_clock::now();
    hvdc_p_capacity_     = K_p;
    hvdc_p_tol_pu_       = static_cast<cuda_real_type>(tol_mw / sn_mva);
    hvdc_p_sn_mva_       = static_cast<cuda_real_type>(sn_mva);
    hvdc_p_residual_tol_ = static_cast<cuda_real_type>(residual_tol);

    const size_t row_p = static_cast<size_t>(N_HVDC_P_VIOLATION_GROUPS * K_p);
    const size_t n_out = static_cast<size_t>(n_contingencies) * row_p;
    d_hp_out_hvdc_id.assign(n_out, 0);
    d_hp_out_side.assign(n_out, 0);
    d_hp_out_type.assign(n_out, 0);
    d_hp_out_value.assign(n_out, cuda_real_type(0));
    d_hp_out_limit.assign(n_out, cuda_real_type(0));
    d_hp_count.assign(static_cast<size_t>(n_contingencies), -1);   // see set_bus_q_check
    d_hp_truncated.assign(static_cast<size_t>(n_contingencies), 0);
    d_hp_n_hvdc_id.assign(row_p, 0);
    d_hp_n_side.assign(row_p, 0);
    d_hp_n_type.assign(row_p, 0);
    d_hp_n_value.assign(row_p, cuda_real_type(0));
    d_hp_n_limit.assign(row_p, cuda_real_type(0));
    d_hp_n_count.assign(1, 0);
    d_hp_n_truncated.assign(1, 0);

    cs.synchronize();
    t_hvdc_p_setup_ms_ = bpf_ms_since(t_setup_start);
    _hvdc_p_enabled = true;
}

template <typename BatchSource>
void BatchPfDriver<BatchSource>::run_hvdc_p_check_n()
{
    if (!_hvdc_p_enabled)
        throw std::runtime_error("BatchPfDriver::run_hvdc_p_check_n: call set_hvdc_p_check first.");
    auto t_start = std::chrono::steady_clock::now();
    check_hvdc_p_violations_kernel<<<1, BS, 0, cs>>>(
        thrust::raw_pointer_cast(base.d_V_base.data()),
        /*d_residuals=*/nullptr, hvdc_p_residual_tol_,
        base.n_hvdc,
        thrust::raw_pointer_cast(base.d_hvdc_bus1.data()),
        thrust::raw_pointer_cast(base.d_hvdc_bus2.data()),
        thrust::raw_pointer_cast(base.d_hvdc_status.data()),
        thrust::raw_pointer_cast(base.d_hvdc_p0.data()),
        thrust::raw_pointer_cast(base.d_hvdc_k.data()),
        thrust::raw_pointer_cast(base.d_hvdc_lf1.data()),
        thrust::raw_pointer_cast(base.d_hvdc_lf2.data()),
        thrust::raw_pointer_cast(base.d_hvdc_r.data()),
        thrust::raw_pointer_cast(base.d_hvdc_pmax12.data()),
        thrust::raw_pointer_cast(base.d_hvdc_pmax21.data()),
        thrust::raw_pointer_cast(base.d_hvdc_id.data()),
        base.n_hvdc_frz,
        thrust::raw_pointer_cast(base.d_hvdc_frz_bus1.data()),
        thrust::raw_pointer_cast(base.d_hvdc_frz_bus2.data()),
        thrust::raw_pointer_cast(base.d_hvdc_frz_dir.data()),
        thrust::raw_pointer_cast(base.d_hvdc_frz_id.data()),
        thrust::raw_pointer_cast(base.d_hvdc_frz_p0.data()),
        thrust::raw_pointer_cast(base.d_hvdc_frz_k.data()),
        thrust::raw_pointer_cast(base.d_hvdc_frz_limit.data()),
        hvdc_p_sn_mva_, hvdc_p_tol_pu_,
        base.n_bus,
        /*c_start=*/0, /*actual_batch=*/1, hvdc_p_capacity_,
        /*d_result_map=*/nullptr, /*d_slot_active=*/nullptr,
        thrust::raw_pointer_cast(d_hp_n_hvdc_id.data()),
        thrust::raw_pointer_cast(d_hp_n_side.data()),
        thrust::raw_pointer_cast(d_hp_n_type.data()),
        thrust::raw_pointer_cast(d_hp_n_value.data()),
        thrust::raw_pointer_cast(d_hp_n_limit.data()),
        thrust::raw_pointer_cast(d_hp_n_count.data()),
        thrust::raw_pointer_cast(d_hp_n_truncated.data()));
    CHK_CUDA_BPF(cudaGetLastError());
    cs.synchronize();
    t_hvdc_p_setup_ms_ += bpf_ms_since(t_start);
}

// =============================================================================
// set_gen_p_check / upload_gen_p_targets / run_gen_p_check_n
// (compute_physical_violations, lightsim2grid's GenPCheck.hpp parity)
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::set_gen_p_check(
    const GenPPlanData& plan, double tol_mw, int K_g, double residual_tol,
    const unsigned char* d_gen_off, int n_gen)
{
    plan.validate(base.n_bus);
    if (K_g <= 0)
        throw std::runtime_error("BatchPfDriver::set_gen_p_check: K_g (physical_violation_capacity) must be > 0.");
    if (!(tol_mw >= 0.) || !std::isfinite(tol_mw))
        throw std::runtime_error("BatchPfDriver::set_gen_p_check: tol_mw must be a finite, non-negative number.");
    if (d_gen_off != nullptr && n_gen > 0) {
        auto check = [&](int type, int id) {
            if (type == 5 && id >= n_gen)
                throw std::runtime_error(
                    "BatchPfDriver::set_gen_p_check: a generator id of the plan is outside the "
                    "generator-contingency mask's columns.");
        };
        for (int k = 0; k < plan.n_entries; ++k) check(plan.el_type(k), plan.el_id(k));
        for (int q = 0; q < plan.n_part; ++q)    check(plan.part_el_type(q), plan.part_el_id(q));
    }

    auto t_setup_start = std::chrono::steady_clock::now();

    // Regroup the participants per bus: a CSR over the distinct participating
    // buses (sorted), so that a row can sum the live raw participation of one
    // bus in O(machines on that bus) instead of scanning every participant.
    std::vector<int> order(static_cast<size_t>(plan.n_part));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return plan.part_bus_solver(a) < plan.part_bus_solver(b);
    });
    std::vector<int> part_bus, part_start, part_el_type, part_el_id;
    std::vector<cuda_real_type> part_weight;
    for (size_t i = 0; i < order.size(); ++i) {
        const int idx = order[i];
        const int b   = plan.part_bus_solver(idx);
        if (part_bus.empty() || part_bus.back() != b) {
            part_bus.push_back(b);
            part_start.push_back(static_cast<int>(i));
        }
        part_el_type.push_back(plan.part_el_type(idx));
        part_el_id.push_back(plan.part_el_id(idx));
        part_weight.push_back(static_cast<cuda_real_type>(plan.part_weight(idx)));
    }
    part_start.push_back(plan.n_part);
    std::vector<int> bus_slot(static_cast<size_t>(plan.n_entries), -1);
    for (int k = 0; k < plan.n_entries; ++k) {
        const int b = plan.bus_solver(k);
        auto it = std::lower_bound(part_bus.begin(), part_bus.end(), b);
        if (it != part_bus.end() && *it == b)
            bus_slot[static_cast<size_t>(k)] = static_cast<int>(it - part_bus.begin());
    }

    auto to_dev_r = [&](thrust::device_vector<cuda_real_type>& d, const RealVect& h) {
        std::vector<cuda_real_type> tmp(static_cast<size_t>(h.size()));
        for (Eigen::Index i = 0; i < h.size(); ++i) tmp[static_cast<size_t>(i)] = static_cast<cuda_real_type>(h(i));
        upload_h2d(d, tmp.data(), static_cast<int>(h.size()), cs);
    };
    auto to_dev_i = [&](thrust::device_vector<int>& d, const Eigen::VectorXi& h) {
        upload_h2d(d, h.data(), static_cast<int>(h.size()), cs);
    };
    to_dev_i(d_gp_el_type,     plan.el_type);
    to_dev_i(d_gp_el_id,       plan.el_id);
    to_dev_i(d_gp_bus_solver,  plan.bus_solver);
    to_dev_r(d_gp_weight,      plan.slack_weight);
    to_dev_r(d_gp_min_p,       plan.min_p_mw);
    to_dev_r(d_gp_max_p,       plan.max_p_mw);
    to_dev_r(d_gp_target_base, plan.target_p_mw);
    upload_h2d(d_gp_bus_slot,     bus_slot.data(),     static_cast<int>(bus_slot.size()),     cs);
    upload_h2d(d_gp_part_bus,     part_bus.data(),     static_cast<int>(part_bus.size()),     cs);
    upload_h2d(d_gp_part_start,   part_start.data(),   static_cast<int>(part_start.size()),   cs);
    upload_h2d(d_gp_part_el_type, part_el_type.data(), static_cast<int>(part_el_type.size()), cs);
    upload_h2d(d_gp_part_el_id,   part_el_id.data(),   static_cast<int>(part_el_id.size()),   cs);
    upload_h2d(d_gp_part_weight,  part_weight.data(),  static_cast<int>(part_weight.size()),  cs);

    // per-row set-points uploaded for another plan no longer line up
    if (gen_p_target_stride_ != 0 && gen_p_target_stride_ != plan.n_entries) {
        d_gp_targets.clear();
        d_gp_targets.shrink_to_fit();
        gen_p_target_stride_ = 0;
    }

    gen_p_n_entries_    = plan.n_entries;
    gen_p_n_part_bus_   = static_cast<int>(part_bus.size());
    gen_p_capacity_     = K_g;
    gen_p_n_gen_        = (d_gen_off != nullptr) ? n_gen : 0;
    d_gp_gen_off_       = (n_gen > 0) ? d_gen_off : nullptr;
    gen_p_tol_mw_       = static_cast<cuda_real_type>(tol_mw);
    gen_p_sn_mva_       = static_cast<cuda_real_type>(plan.sn_mva);
    gen_p_residual_tol_ = static_cast<cuda_real_type>(residual_tol);

    const size_t row_g = static_cast<size_t>(N_GEN_P_VIOLATION_GROUPS * K_g);
    const size_t n_out = static_cast<size_t>(n_contingencies) * row_g;
    d_gp_out_element_type.assign(n_out, 0);
    d_gp_out_element_id.assign(n_out, 0);
    d_gp_out_type.assign(n_out, 0);
    d_gp_out_value.assign(n_out, cuda_real_type(0));
    d_gp_out_limit.assign(n_out, cuda_real_type(0));
    d_gp_count.assign(static_cast<size_t>(n_contingencies), -1);   // see set_bus_q_check
    d_gp_truncated.assign(static_cast<size_t>(n_contingencies), 0);
    d_gp_n_element_type.assign(row_g, 0);
    d_gp_n_element_id.assign(row_g, 0);
    d_gp_n_type.assign(row_g, 0);
    d_gp_n_value.assign(row_g, cuda_real_type(0));
    d_gp_n_limit.assign(row_g, cuda_real_type(0));
    d_gp_n_count.assign(1, 0);
    d_gp_n_truncated.assign(1, 0);

    cs.synchronize();
    t_gen_p_setup_ms_ = bpf_ms_since(t_setup_start);
    _gen_p_enabled = true;
}

template <typename BatchSource>
void BatchPfDriver<BatchSource>::upload_gen_p_targets(const RealMatRM& targets)
{
    if (!_gen_p_enabled)
        throw std::runtime_error("BatchPfDriver::upload_gen_p_targets: call set_gen_p_check first.");
    auto t_start = std::chrono::steady_clock::now();
    if (targets.size() == 0) {
        d_gp_targets.clear();
        d_gp_targets.shrink_to_fit();
        gen_p_target_stride_ = 0;
        return;
    }
    if (static_cast<int>(targets.cols()) != gen_p_n_entries_)
        throw std::runtime_error(
            "set_gen_p_targets: the per-row set-points have " + std::to_string(targets.cols()) +
            " columns, but the active-power plan has " + std::to_string(gen_p_n_entries_) +
            " entries (one column per entry of the plan, in its order; call "
            "set_gen_p_targets again after changing the plan).");
    if (static_cast<int>(targets.rows()) != n_contingencies)
        throw std::runtime_error(
            "set_gen_p_targets: the per-row set-points have " + std::to_string(targets.rows()) +
            " rows, but the batch has " + std::to_string(n_contingencies) + " rows.");
    std::vector<cuda_real_type> tmp(static_cast<size_t>(targets.size()));
    const eigen_real_type* src = targets.data();   // row-major, contiguous
    for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = static_cast<cuda_real_type>(src[i]);
    upload_h2d(d_gp_targets, tmp.data(), static_cast<int>(tmp.size()), cs);
    gen_p_target_stride_ = static_cast<int>(targets.cols());
    cs.synchronize();
    t_gen_p_setup_ms_ += bpf_ms_since(t_start);
}

template <typename BatchSource>
void BatchPfDriver<BatchSource>::upload_gen_p_no_share(const std::vector<unsigned char>& gen_mask, int n_gen,
                                                       const std::vector<unsigned char>& sto_mask, int n_sto)
{
    auto t_start = std::chrono::steady_clock::now();
    auto put = [&](thrust::device_vector<unsigned char>& d, int& cols,
                   const std::vector<unsigned char>& h, int n, const char* what) {
        if (h.empty() || n <= 0) {
            d.clear();
            d.shrink_to_fit();
            cols = 0;
            return;
        }
        if (static_cast<long long>(h.size()) != static_cast<long long>(n_contingencies) * n)
            throw std::runtime_error(std::string("BatchPfDriver::upload_gen_p_no_share: the ") + what +
                                     " mask must be (n_rows x n) in ORIGINAL row order.");
        upload_h2d(d, h.data(), h.size(), cs);
        cols = n;
    };
    put(d_gp_no_share_gen, gen_p_ns_gen_, gen_mask, n_gen, "generator");
    put(d_gp_no_share_sto, gen_p_ns_sto_, sto_mask, n_sto, "storage");
    cs.synchronize();
    t_gen_p_setup_ms_ += bpf_ms_since(t_start);
}

template <typename BatchSource>
void BatchPfDriver<BatchSource>::upload_gen_p_row_weights(const SlackWeightRows& w)
{
    auto t_start = std::chrono::steady_clock::now();
    auto put = [&](const SlackWeightRows::Family& fam, thrust::device_vector<int>& d_col,
                   thrust::device_vector<cuda_real_type>& d_w, int& n, int& stride) {
        if (fam.empty()) {
            d_col.clear(); d_col.shrink_to_fit();
            d_w.clear(); d_w.shrink_to_fit();
            n = stride = 0;
            return;
        }
        if (fam.w.rows() != n_contingencies)
            throw std::runtime_error("BatchPfDriver::upload_gen_p_row_weights: the weights must have one row per "
                                     "scenario (ORIGINAL order).");
        std::vector<cuda_real_type> h(static_cast<size_t>(fam.w.size()));
        for (Eigen::Index k = 0; k < fam.w.size(); ++k) h[static_cast<size_t>(k)] = static_cast<cuda_real_type>(fam.w.data()[k]);
        upload_h2d(d_col, fam.col_of_el.data(), fam.col_of_el.size(), cs);
        upload_h2d(d_w, h.data(), h.size(), cs);
        n = static_cast<int>(fam.col_of_el.size());
        stride = static_cast<int>(fam.w.cols());
        cs.synchronize();   // the staging vector dies here
    };
    put(w.gen, d_gp_rw_gen_col, d_gp_rw_gen, gen_p_rw_gen_n_, gen_p_rw_gen_stride_);
    put(w.sto, d_gp_rw_sto_col, d_gp_rw_sto, gen_p_rw_sto_n_, gen_p_rw_sto_stride_);
    t_gen_p_setup_ms_ += bpf_ms_since(t_start);
}

template <typename BatchSource>
void BatchPfDriver<BatchSource>::run_gen_p_check_n()
{
    if (!_gen_p_enabled)
        throw std::runtime_error("BatchPfDriver::run_gen_p_check_n: call set_gen_p_check first.");
    auto t_start = std::chrono::steady_clock::now();
    check_gen_p_violations_kernel<<<1, BS, 0, cs>>>(
        thrust::raw_pointer_cast(base.d_V_base.data()),
        thrust::raw_pointer_cast(base.d_Ybus_values.data()),
        thrust::raw_pointer_cast(base.d_Ybus_outer.data()),
        thrust::raw_pointer_cast(base.d_Ybus_inner.data()),
        thrust::raw_pointer_cast(base.d_Sbus.data()), /*sbus_stride=*/0,
        /*d_residuals=*/nullptr, gen_p_residual_tol_,
        base.n_hvdc,
        thrust::raw_pointer_cast(base.d_hvdc_bus1.data()),
        thrust::raw_pointer_cast(base.d_hvdc_bus2.data()),
        thrust::raw_pointer_cast(base.d_hvdc_status.data()),
        thrust::raw_pointer_cast(base.d_hvdc_p0.data()),
        thrust::raw_pointer_cast(base.d_hvdc_k.data()),
        thrust::raw_pointer_cast(base.d_hvdc_lf1.data()),
        thrust::raw_pointer_cast(base.d_hvdc_lf2.data()),
        thrust::raw_pointer_cast(base.d_hvdc_r.data()),
        thrust::raw_pointer_cast(base.d_hvdc_pmax12.data()),
        thrust::raw_pointer_cast(base.d_hvdc_pmax21.data()),
        gen_p_n_entries_,
        thrust::raw_pointer_cast(d_gp_el_type.data()),
        thrust::raw_pointer_cast(d_gp_el_id.data()),
        thrust::raw_pointer_cast(d_gp_bus_solver.data()),
        thrust::raw_pointer_cast(d_gp_bus_slot.data()),
        thrust::raw_pointer_cast(d_gp_weight.data()),
        thrust::raw_pointer_cast(d_gp_min_p.data()),
        thrust::raw_pointer_cast(d_gp_max_p.data()),
        thrust::raw_pointer_cast(d_gp_target_base.data()),
        gen_p_n_part_bus_,
        thrust::raw_pointer_cast(d_gp_part_bus.data()),
        thrust::raw_pointer_cast(d_gp_part_start.data()),
        thrust::raw_pointer_cast(d_gp_part_el_type.data()),
        thrust::raw_pointer_cast(d_gp_part_el_id.data()),
        thrust::raw_pointer_cast(d_gp_part_weight.data()),
        /*d_gen_off=*/nullptr, /*n_gen=*/0,
        /*d_targets=*/nullptr, /*target_stride=*/0,
        /*d_no_share_gen=*/nullptr, 0, /*d_no_share_sto=*/nullptr, 0,
        /*d_rw_gen_col=*/nullptr, 0, /*d_rw_gen=*/nullptr, 0, /*d_rw_sto_col=*/nullptr, 0, /*d_rw_sto=*/nullptr, 0,
        gen_p_sn_mva_, gen_p_tol_mw_,
        base.n_bus, base.nnz_Y,
        /*c_start=*/0, /*actual_batch=*/1, gen_p_capacity_,
        /*d_result_map=*/nullptr, /*d_slot_active=*/nullptr,
        thrust::raw_pointer_cast(d_gp_n_element_type.data()),
        thrust::raw_pointer_cast(d_gp_n_element_id.data()),
        thrust::raw_pointer_cast(d_gp_n_type.data()),
        thrust::raw_pointer_cast(d_gp_n_value.data()),
        thrust::raw_pointer_cast(d_gp_n_limit.data()),
        thrust::raw_pointer_cast(d_gp_n_count.data()),
        thrust::raw_pointer_cast(d_gp_n_truncated.data()));
    CHK_CUDA_BPF(cudaGetLastError());
    cs.synchronize();
    t_gen_p_setup_ms_ += bpf_ms_since(t_start);
}

// =============================================================================
// set_gen_pv_release_check / upload_gen_pv_release_targets /
// run_gen_pv_release_check_n (compute_physical_violations, lightsim2grid's
// GenPvReleaseCheck.hpp parity)
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::set_gen_pv_release_check(
    const GenPvReleasePlanData& plan, double tol_vm_pu, int K_r, double residual_tol,
    const unsigned char* d_gen_off, int n_gen)
{
    plan.validate(base.n_bus);
    if (K_r <= 0)
        throw std::runtime_error("BatchPfDriver::set_gen_pv_release_check: K_r (physical_violation_capacity) must be > 0.");
    if (!(tol_vm_pu >= 0.) || !std::isfinite(tol_vm_pu))
        throw std::runtime_error("BatchPfDriver::set_gen_pv_release_check: tol_vm_pu must be a finite, non-negative number.");
    if (d_gen_off != nullptr && n_gen > 0)
        for (int k = 0; k < plan.n_entries; ++k)
            if (plan.is_generator(k) && plan.gen_id(k) >= n_gen)
                throw std::runtime_error(
                    "BatchPfDriver::set_gen_pv_release_check: a generator id of the plan is outside "
                    "the generator-contingency mask's columns.");

    auto t_setup_start = std::chrono::steady_clock::now();
    auto to_dev_r = [&](thrust::device_vector<cuda_real_type>& d, const RealVect& h) {
        std::vector<cuda_real_type> tmp(static_cast<size_t>(h.size()));
        for (Eigen::Index i = 0; i < h.size(); ++i) tmp[static_cast<size_t>(i)] = static_cast<cuda_real_type>(h(i));
        upload_h2d(d, tmp.data(), static_cast<int>(h.size()), cs);
    };
    auto to_dev_i = [&](thrust::device_vector<int>& d, const Eigen::VectorXi& h) {
        upload_h2d(d, h.data(), static_cast<int>(h.size()), cs);
    };
    to_dev_i(d_gr_gen_id,      plan.gen_id);
    to_dev_i(d_gr_reg_bus,     plan.reg_bus_solver);
    to_dev_i(d_gr_gen_bus,     plan.gen_bus_solver);
    to_dev_i(d_gr_at_min,      plan.at_min);
    to_dev_r(d_gr_target_base, plan.target_vm_pu);
    to_dev_r(d_gr_vn_kv,       plan.vn_kv);
    if (plan.el_type.size() != 0) {
        to_dev_i(d_gr_el_type, plan.el_type);
    } else {
        d_gr_el_type.clear();
        d_gr_el_type.shrink_to_fit();
    }
    if (plan.standby.size() != 0) {
        to_dev_i(d_gr_standby, plan.standby);
    } else {
        d_gr_standby.clear();
        d_gr_standby.shrink_to_fit();
    }
    if (plan.side.size() != 0) {
        to_dev_i(d_gr_side, plan.side);
    } else {
        d_gr_side.clear();
        d_gr_side.shrink_to_fit();
    }

    // per-row targets uploaded for another plan no longer line up
    if (gen_pv_release_target_stride_ != 0 && gen_pv_release_target_stride_ != plan.n_entries) {
        d_gr_targets.clear();
        d_gr_targets.shrink_to_fit();
        gen_pv_release_target_stride_ = 0;
    }
    if (gen_pv_release_skip_stride_ != 0 && gen_pv_release_skip_stride_ != plan.n_entries) {
        d_gr_row_skip.clear();
        d_gr_row_skip.shrink_to_fit();
        gen_pv_release_skip_stride_ = 0;
    }

    gen_pv_release_n_entries_    = plan.n_entries;
    gen_pv_release_capacity_     = K_r;
    gen_pv_release_n_gen_        = (d_gen_off != nullptr) ? n_gen : 0;
    d_gr_gen_off_                = (n_gen > 0) ? d_gen_off : nullptr;
    gen_pv_release_tol_vm_pu_    = static_cast<cuda_real_type>(tol_vm_pu);
    gen_pv_release_residual_tol_ = static_cast<cuda_real_type>(residual_tol);

    const size_t row_r = static_cast<size_t>(N_GEN_PV_RELEASE_VIOLATION_GROUPS * K_r);
    const size_t n_out = static_cast<size_t>(n_contingencies) * row_r;
    d_gr_out_gen_id.assign(n_out, 0);
    d_gr_out_type.assign(n_out, 0);
    d_gr_out_el_type.assign(n_out, 0);
    d_gr_out_side.assign(n_out, 0);
    d_gr_out_value.assign(n_out, cuda_real_type(0));
    d_gr_out_limit.assign(n_out, cuda_real_type(0));
    d_gr_count.assign(static_cast<size_t>(n_contingencies), -1);   // see set_bus_q_check
    d_gr_truncated.assign(static_cast<size_t>(n_contingencies), 0);
    d_gr_n_gen_id.assign(row_r, 0);
    d_gr_n_type.assign(row_r, 0);
    d_gr_n_el_type.assign(row_r, 0);
    d_gr_n_side.assign(row_r, 0);
    d_gr_n_value.assign(row_r, cuda_real_type(0));
    d_gr_n_limit.assign(row_r, cuda_real_type(0));
    d_gr_n_count.assign(1, 0);
    d_gr_n_truncated.assign(1, 0);

    cs.synchronize();
    t_gen_pv_release_setup_ms_ = bpf_ms_since(t_setup_start);
    _gen_pv_release_enabled = true;
}

template <typename BatchSource>
void BatchPfDriver<BatchSource>::upload_gen_pv_release_targets(const RealMatRM& targets)
{
    if (!_gen_pv_release_enabled)
        throw std::runtime_error("BatchPfDriver::upload_gen_pv_release_targets: call set_gen_pv_release_check first.");
    auto t_start = std::chrono::steady_clock::now();
    if (targets.size() == 0) {
        d_gr_targets.clear();
        d_gr_targets.shrink_to_fit();
        gen_pv_release_target_stride_ = 0;
        return;
    }
    if (static_cast<int>(targets.cols()) != gen_pv_release_n_entries_)
        throw std::runtime_error(
            "set_gen_pv_release_targets: the per-row targets have " + std::to_string(targets.cols()) +
            " columns, but the release plan has " + std::to_string(gen_pv_release_n_entries_) +
            " entries (one column per entry of the plan, in its order; call "
            "set_gen_pv_release_targets again after changing the plan).");
    if (static_cast<int>(targets.rows()) != n_contingencies)
        throw std::runtime_error(
            "set_gen_pv_release_targets: the per-row targets have " + std::to_string(targets.rows()) +
            " rows, but the batch has " + std::to_string(n_contingencies) + " rows.");
    std::vector<cuda_real_type> tmp(static_cast<size_t>(targets.size()));
    const eigen_real_type* src = targets.data();   // row-major, contiguous
    for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = static_cast<cuda_real_type>(src[i]);
    upload_h2d(d_gr_targets, tmp.data(), static_cast<int>(tmp.size()), cs);
    gen_pv_release_target_stride_ = static_cast<int>(targets.cols());
    cs.synchronize();
    t_gen_pv_release_setup_ms_ += bpf_ms_since(t_start);
}

// Shared by the two per-row skip masks below: validate the (n_contingencies x
// n_entries) shape, upload, or drop on an empty mask.
namespace {
inline void bpf_upload_row_skip(thrust::device_vector<unsigned char>& d, int& stride,
                                const std::vector<unsigned char>& mask, int n_cols,
                                int n_entries, int n_rows, cudaStream_t cs, const char* who)
{
    if (mask.empty()) {
        d.clear();
        d.shrink_to_fit();
        stride = 0;
        return;
    }
    if (n_cols != n_entries)
        throw std::runtime_error(std::string(who) + ": the skip mask has " + std::to_string(n_cols) +
            " columns, but the plan has " + std::to_string(n_entries) + " entries.");
    if (static_cast<long long>(mask.size()) != static_cast<long long>(n_rows) * n_cols)
        throw std::runtime_error(std::string(who) + ": the skip mask has " +
            std::to_string(mask.size()) + " entries, expected n_rows (" + std::to_string(n_rows) +
            ") x " + std::to_string(n_cols) + ".");
    upload_h2d(d, mask.data(), mask.size(), cs);
    stride = n_cols;
}
}  // namespace

template <typename BatchSource>
void BatchPfDriver<BatchSource>::upload_bus_q_row_skip(const std::vector<unsigned char>& mask, int n_cols)
{
    if (!_bus_q_enabled)
        throw std::runtime_error("BatchPfDriver::upload_bus_q_row_skip: call set_bus_q_check first.");
    bpf_upload_row_skip(d_bq_row_skip, bus_q_skip_stride_, mask, n_cols, bus_q_n_check_,
                        n_contingencies, cs, "set_bus_q_row_skip");
    cs.synchronize();
}

template <typename BatchSource>
void BatchPfDriver<BatchSource>::upload_gen_pv_release_row_skip(const std::vector<unsigned char>& mask,
                                                                int n_cols)
{
    if (!_gen_pv_release_enabled)
        throw std::runtime_error("BatchPfDriver::upload_gen_pv_release_row_skip: call set_gen_pv_release_check first.");
    bpf_upload_row_skip(d_gr_row_skip, gen_pv_release_skip_stride_, mask, n_cols,
                        gen_pv_release_n_entries_, n_contingencies, cs,
                        "set_gen_pv_release_row_skip");
    cs.synchronize();
}

template <typename BatchSource>
void BatchPfDriver<BatchSource>::run_gen_pv_release_check_n()
{
    if (!_gen_pv_release_enabled)
        throw std::runtime_error("BatchPfDriver::run_gen_pv_release_check_n: call set_gen_pv_release_check first.");
    auto t_start = std::chrono::steady_clock::now();
    check_gen_pv_release_violations_kernel<<<1, BS, 0, cs>>>(
        thrust::raw_pointer_cast(base.d_V_base.data()),
        /*d_residuals=*/nullptr, gen_pv_release_residual_tol_,
        gen_pv_release_n_entries_,
        thrust::raw_pointer_cast(d_gr_gen_id.data()),
        thrust::raw_pointer_cast(d_gr_reg_bus.data()),
        thrust::raw_pointer_cast(d_gr_gen_bus.data()),
        thrust::raw_pointer_cast(d_gr_at_min.data()),
        thrust::raw_pointer_cast(d_gr_target_base.data()),
        thrust::raw_pointer_cast(d_gr_vn_kv.data()),
        d_gr_el_type.empty() ? nullptr : thrust::raw_pointer_cast(d_gr_el_type.data()),
        d_gr_standby.empty() ? nullptr : thrust::raw_pointer_cast(d_gr_standby.data()),
        d_gr_side.empty() ? nullptr : thrust::raw_pointer_cast(d_gr_side.data()),
        /*d_gen_off=*/nullptr, /*n_gen=*/0,
        /*d_targets=*/nullptr, /*target_stride=*/0,
        /*d_row_skip=*/nullptr, /*skip_stride=*/0,
        gen_pv_release_tol_vm_pu_,
        base.n_bus,
        /*c_start=*/0, /*actual_batch=*/1, gen_pv_release_capacity_,
        /*d_result_map=*/nullptr, /*d_slot_active=*/nullptr,
        thrust::raw_pointer_cast(d_gr_n_gen_id.data()),
        thrust::raw_pointer_cast(d_gr_n_type.data()),
        thrust::raw_pointer_cast(d_gr_n_el_type.data()),
        thrust::raw_pointer_cast(d_gr_n_side.data()),
        thrust::raw_pointer_cast(d_gr_n_value.data()),
        thrust::raw_pointer_cast(d_gr_n_limit.data()),
        thrust::raw_pointer_cast(d_gr_n_count.data()),
        thrust::raw_pointer_cast(d_gr_n_truncated.data()));
    CHK_CUDA_BPF(cudaGetLastError());
    cs.synchronize();
    t_gen_pv_release_setup_ms_ += bpf_ms_since(t_start);
}

template <typename BatchSource>
void BatchPfDriver<BatchSource>::copy_flow_results_to_host(
    RealVect& or_amps_out, RealVect& ex_amps_out) const
{
    if (!_has_branch_data) {
        or_amps_out.resize(0);
        ex_amps_out.resize(0);
        return;
    }

    cs.synchronize();
    // Pure host loop -- widened to a 64-bit count for the same reason as
    // copy_results_to_host's n_v above.
    const long long n = static_cast<long long>(n_contingencies) * n_branches_;
    thrust::host_vector<cuda_real_type> h_or = d_or_amps_results;
    thrust::host_vector<cuda_real_type> h_ex = d_ex_amps_results;

    or_amps_out.resize(n);
    ex_amps_out.resize(n);
    for (long long i = 0; i < n; ++i) {
        or_amps_out(i) = static_cast<eigen_real_type>(h_or[i]);
        ex_amps_out(i) = static_cast<eigen_real_type>(h_ex[i]);
    }
}

// =============================================================================
// solve
// =============================================================================
template <typename BatchSource>
BatchTimings BatchPfDriver<BatchSource>::solve()
{
    const auto t_solve0 = std::chrono::steady_clock::now();
    BatchTimings t;
    ++n_solves_;
    const bool continuous = (scheduling_ == BatchScheduling::Continuous);
    last_continuous_ = continuous;
    if (continuous) {
        const ContingencySolverType strategy =
            std::holds_alternative<PolicyIter0Only>(policy_)      ? ContingencySolverType::DirectIter0Only
          : std::holds_alternative<PolicyRefactorEveryN>(policy_) ? ContingencySolverType::DirectRefactorEveryN
          : ContingencySolverType::DirectRefactorEvery;
        check_continuous_scheduling(strategy, nb_iter_, nb_iter_per_round_, tol_);
    }
    if (outer_hook_ != nullptr && !continuous)
        throw std::runtime_error("[batch_pf] the outer loops run on the continuous schedule only");
    if (keep_final_jacobian_ && !continuous && n_chunks_ > 1)
        throw std::runtime_error(
            "[batch_pf] keep_final_jacobian requires the whole batch to be "
            "solved in ONE chunk (only the last chunk's Jacobian survives in "
            "the chunk buffer): raise batch_size to at least the number of "
            "active elements (" + std::to_string(n_active_) + ").");
    t.n_contingencies  = n_contingencies;
    t.n_chunks         = continuous ? 0 : n_chunks_;
    t.chunk_size       = batch_size_;
    t.nb_iter          = nb_iter_;
    t.scheduling        = static_cast<int>(scheduling_);
    t.nb_iter_per_round = continuous ? nb_iter_per_round_ : 0;

    // Per-row outcome, ORIGINAL row order: rows the pre-check dropped stay
    // NOT_SIMULATED; the active -> original map is needed on the host.
    row_iters_.assign(static_cast<size_t>(n_contingencies), 0);
    row_status_.assign(static_cast<size_t>(n_contingencies),
                       static_cast<int>(RowStatus::NotSimulated));
    h_a2o_.clear();
    if (const int* d_map = source_.d_result_map()) {
        h_a2o_.resize(static_cast<size_t>(n_active_));
        if (n_active_ > 0)
            CHK_CUDA_BPF(cudaMemcpyAsync(h_a2o_.data(), d_map,
                                         static_cast<size_t>(n_active_) * sizeof(int),
                                         cudaMemcpyDeviceToHost, cs));
        cs.synchronize();
    }
    t.t_preprocess_ms  = t_preprocess_ms_;
    t.t_alloc_ms       = t_alloc_ms_;
    t.t_analysis_ms    = t_analysis_ms_;
    t.t_source_init_ms = t_source_init_ms_;
    t.t_context_init_ms = t_context_init_ms_;

    // When the source has compacted disconnected contingencies out of the batch
    // (n_active_ < n_contingencies), the chunk loop only writes the connected
    // result slots.  Pre-fill the full result buffers with NaN so the dropped
    // (disconnected) slots are reported as NaN, matching the historic contract.
    if (n_active_ < n_contingencies || row_feed_ != nullptr) {   // a feed may never load some rows
        static const cuda_real_type nan_r =
            std::numeric_limits<cuda_real_type>::quiet_NaN();
        const cudaComplexType nan_c = { nan_r, nan_r };
        thrust::fill(thrust::cuda::par.on(static_cast<cudaStream_t>(cs)),
                     d_V_results.begin(), d_V_results.end(), nan_c);
        thrust::fill(thrust::cuda::par.on(static_cast<cudaStream_t>(cs)),
                     d_residuals.begin(), d_residuals.end(), nan_r);
    }

    // GPUSIM2GRID_COUNT_PIVOTS: the counters are this run's (a reused driver
    // keeps its handles), the tail's handle included (a new one starts at 0)
    linear_solver_.reset_pivot_counts();
    if (tail_solver_) tail_solver_->reset_pivot_counts();

    // Chunk loop runs over the ACTIVE set (c_start / actual_batch in active-slot
    // space); _solve_chunk scatters each result to its original index.
    // Per-chunk ANALYSIS of the non-uniform cuDSS modes (0 in uniform mode).
    const double t_chunk_analysis_start = linear_solver_.analysis_ms();
    spmv_live_ = nullptr;   // the full batch's (a continuous tail swaps it for its rounds)
    if (continuous) {
        _solve_continuous(t);
    } else {
        tail_applied_ = TailApplied{};
        tail_applied_.valid   = true;
        tail_applied_.solver  = linear_solver_.has_active_prefix() ? "own_lu" : "cudss";
        tail_applied_.reason  = "scheduling='chunked'";
        tail_applied_.n_slots = batch_size_;
        for (int chunk = 0; chunk < n_chunks_; ++chunk) {
            const int c_start      = chunk * batch_size_;
            const int actual_batch = std::min(batch_size_, n_active_ - c_start);
            _solve_chunk(c_start, actual_batch, t);
        }
    }
    t.t_analysis_ms += linear_solver_.analysis_ms() - t_chunk_analysis_start;

    const CudssFactorStats& fs = linear_solver_.factor_stats();
    t.cudss_lu_nnz                     = fs.lu_nnz;
    t.cudss_mem_device_permanent_bytes = fs.mem_device_permanent;
    t.cudss_mem_device_peak_bytes      = fs.mem_device_peak;
    t.cudss_mem_host_permanent_bytes   = fs.mem_host_permanent;
    t.cudss_mem_host_peak_bytes        = fs.mem_host_peak;
    t.cudss_user_perm_honoured         = fs.user_perm_honoured;
    t.cudss_npivots_total              = fs.npivots_total;
    t.cudss_npivots_max                = fs.npivots_max;
    t.cudss_npivots_reads              = fs.npivots_reads;
    if (tail_solver_) {   // the continuous tail factorizes on its own handle
        const CudssFactorStats& ts = tail_solver_->factor_stats();
        if (ts.npivots_total >= 0) {
            t.cudss_npivots_total = std::max(t.cudss_npivots_total, 0LL) + ts.npivots_total;
            t.cudss_npivots_max   = std::max(t.cudss_npivots_max, ts.npivots_max);
        }
        t.cudss_npivots_reads += ts.npivots_reads;
    }

    cs.synchronize();

    // Chunked schedule: every simulated row ran nb_iter iterations; its status
    // follows from its final residual (the continuous schedule recorded both
    // as each row left).
    if (!continuous && n_active_ > 0) {
        std::vector<cuda_real_type> res(static_cast<size_t>(n_contingencies));
        CHK_CUDA_BPF(cudaMemcpy(res.data(), thrust::raw_pointer_cast(d_residuals.data()),
                                res.size() * sizeof(cuda_real_type), cudaMemcpyDeviceToHost));
        for (int a = 0; a < n_active_; ++a) {
            const int o = _orig_row(a);
            const double r = static_cast<double>(res[static_cast<size_t>(o)]);
            row_iters_[static_cast<size_t>(o)] = nb_iter_;
            row_status_[static_cast<size_t>(o)] = static_cast<int>(
                !std::isfinite(r) ? RowStatus::Diverged
              : r < tol_          ? RowStatus::Converged
                                  : RowStatus::MaxIter);
        }
    }
    t.t_driver_solve_wall_ms = ms_since(t_solve0);
    return t;
}

// =============================================================================
// _make_nr_buffers — the non-owning pointer bundle the NR loop and the
// post-solve kernels read: the chunk buffers, base's shared single-system
// data, the source's Sbus, the per-slot feature state and the step-scaling
// scratch. The source's per-slot mask / weight / v_set slices are attached by
// the caller (source_.fill_*_buffers).
// =============================================================================
template <typename BatchSource>
NrIterBuffers BatchPfDriver<BatchSource>::_make_nr_buffers()
{
    BatchPfDriverContext ctx = make_context();
    const cudaComplexType* d_Sbus = source_.d_Sbus_ptr(ctx);
    const int sbus_stride = source_.sbus_stride(base.n_bus);   // may depend on the source's own state

    NrIterBuffers buf {
        thrust::raw_pointer_cast(d_J_values_batch.data()),
        thrust::raw_pointer_cast(d_V_batch.data()),
        thrust::raw_pointer_cast(d_Ibus_batch.data()),
        thrust::raw_pointer_cast(d_F_batch.data()),
        thrust::raw_pointer_cast(d_dx_batch.data()),
        thrust::raw_pointer_cast(d_Ybus_values_batch.data()),
        thrust::raw_pointer_cast(base.d_Ybus_outer.data()),
        thrust::raw_pointer_cast(base.d_Ybus_inner.data()),
        thrust::raw_pointer_cast(base.d_map_j11.data()),
        thrust::raw_pointer_cast(base.d_map_j12.data()),
        thrust::raw_pointer_cast(base.d_map_j21.data()),
        thrust::raw_pointer_cast(base.d_map_j22.data()),
        thrust::raw_pointer_cast(base.d_p_buses.data()),
        thrust::raw_pointer_cast(base.d_p_rows.data()),
        base.n_p,
        thrust::raw_pointer_cast(base.d_q_buses.data()),
        thrust::raw_pointer_cast(base.d_q_rows.data()),
        base.n_q,
        thrust::raw_pointer_cast(base.d_theta_buses.data()),
        thrust::raw_pointer_cast(base.d_theta_cols.data()),
        base.n_theta,
        thrust::raw_pointer_cast(base.d_vm_buses.data()),
        thrust::raw_pointer_cast(base.d_vm_cols.data()),
        base.n_vm,
        d_Sbus,
        sbus_stride,
        // ---- MultiSlack (shared feature data on base; per-slot state here) ----
        base.slack_col,
        base.n_slack,
        thrust::raw_pointer_cast(base.d_slack_prow.data()),
        thrust::raw_pointer_cast(base.d_slack_w.data()),
        thrust::raw_pointer_cast(base.d_slack_feat_pos.data()),
        thrust::raw_pointer_cast(d_slack_absorbed_batch.data()),
        // ---- HVDC angle-droop (all shared on base) ----
        base.n_hvdc,
        /*zero_J_before_fill=*/(base.n_hvdc > 0 || base.multi_snapshot_features),
        thrust::raw_pointer_cast(base.d_hvdc_bus1.data()),
        thrust::raw_pointer_cast(base.d_hvdc_bus2.data()),
        thrust::raw_pointer_cast(base.d_hvdc_status.data()),
        thrust::raw_pointer_cast(base.d_hvdc_p0.data()),
        thrust::raw_pointer_cast(base.d_hvdc_k.data()),
        thrust::raw_pointer_cast(base.d_hvdc_lf1.data()),
        thrust::raw_pointer_cast(base.d_hvdc_lf2.data()),
        thrust::raw_pointer_cast(base.d_hvdc_r.data()),
        thrust::raw_pointer_cast(base.d_hvdc_pmax12.data()),
        thrust::raw_pointer_cast(base.d_hvdc_pmax21.data()),
        thrust::raw_pointer_cast(base.d_hvdc_prow1.data()),
        thrust::raw_pointer_cast(base.d_hvdc_prow2.data()),
        thrust::raw_pointer_cast(base.d_hvdc_h11.data()),
        thrust::raw_pointer_cast(base.d_hvdc_h12.data()),
        thrust::raw_pointer_cast(base.d_hvdc_h21.data()),
        thrust::raw_pointer_cast(base.d_hvdc_h22.data()),
        // ---- VoltageControl (shared feature data on base; per-slot q here) ----
        base.n_vc_ctrl,
        base.n_vc_grp,
        base.n_vc_share,
        base.n_vc_feat,
        thrust::raw_pointer_cast(base.d_vc_qrow.data()),
        thrust::raw_pointer_cast(base.d_vc_qcol.data()),
        thrust::raw_pointer_cast(base.d_vc_slope.data()),
        thrust::raw_pointer_cast(base.d_vc_reg_bus.data()),
        thrust::raw_pointer_cast(base.d_vc_vrow.data()),
        thrust::raw_pointer_cast(base.d_vc_grp_start.data()),
        thrust::raw_pointer_cast(base.d_vc_grp_count.data()),
        thrust::raw_pointer_cast(base.d_vc_vset.data()),
        thrust::raw_pointer_cast(base.d_vc_sh_row.data()),
        thrust::raw_pointer_cast(base.d_vc_sh_first.data()),
        thrust::raw_pointer_cast(base.d_vc_sh_other.data()),
        thrust::raw_pointer_cast(base.d_vc_sh_wfirst.data()),
        thrust::raw_pointer_cast(base.d_vc_sh_wother.data()),
        thrust::raw_pointer_cast(base.d_vc_feat_pos.data()),
        thrust::raw_pointer_cast(base.d_vc_feat_val.data()),
        thrust::raw_pointer_cast(d_vc_q_batch.data()),
    };
    if (base.fused_F_ok) {   // see spmv_fill_F_kernel
        buf.d_p_row_of_bus = thrust::raw_pointer_cast(base.d_p_row_of_bus.data());
        buf.d_q_row_of_bus = thrust::raw_pointer_cast(base.d_q_row_of_bus.data());
        // Buses by Ybus row length (AcPfNrState::d_bus_order): a warp holds rows of (nearly) one length
        // instead of waiting for its longest. Each bus's sum is the same, in the same order: the same
        // bits. It once came with the shared Ybus only (the per-slot one's reads are less coalesced
        // that way), but it pays there too: PtFige N-1 at batch 4096, residual phase 47 -> 42 ms.
        buf.d_bus_order = thrust::raw_pointer_cast(base.d_bus_order.data());
        // Every slot the same Ybus: the source's own tile, and nothing patches
        // a slot (BranchControl / ShuntControl only exist with the outer loops).
        if (BatchSource::ybus_same_in_every_slot() && outer_hook_ == nullptr
            && base.n_bc == 0 && base.n_sc == 0)
            buf.ybus_shared = true;
    }

    if (base.fused_V_ok) {   // V in one pass (update_V_fused_kernel)
        buf.d_theta_col_of_bus = thrust::raw_pointer_cast(base.d_theta_col_of_bus.data());
        buf.d_vm_col_of_bus = thrust::raw_pointer_cast(base.d_vm_col_of_bus.data());
    }
    if (buf.zero_J_before_fill) {   // only what fill_J does not overwrite (see nr_feature_zero_J)
        buf.n_J_zero_pos = static_cast<int>(base.d_J_unmapped_pos.size());
        buf.d_J_zero_pos = buf.n_J_zero_pos > 0 ? thrust::raw_pointer_cast(base.d_J_unmapped_pos.data()) : nullptr;
    }

    // NR step-scaling (MaxVoltageChange) -- off (nullptr scratch) unless
    // enabled, matching every other opt-in extension above.
    buf.scaling_max_voltage_change = scaling_max_voltage_change_;
    buf.max_dVa = max_dVa_;
    buf.max_dVm = max_dVm_;
    if (scaling_max_voltage_change_) {
        buf.d_scale_max_dtheta = thrust::raw_pointer_cast(d_scale_max_dtheta_batch.data());
        buf.d_scale_max_dvm    = thrust::raw_pointer_cast(d_scale_max_dvm_batch.data());
    }

    // Held controllers (lightsim2grid's set_hold_frozen_regulators): their
    // frozen output is offset out of the mismatch (it is in Sbus already).
    if (base.has_vc_held)
        buf.d_vc_qoff = thrust::raw_pointer_cast(base.d_vc_qoff.data());

    // a batch whose rows trip controllers of a group: the holding formulation's positions,
    // its per-slot state being the source's (SlotVcHold)
    if (outer_hook_ == nullptr && base.n_vc_ctrl > 0 && base.vc_may_hold) {
        buf.d_vc_weight      = thrust::raw_pointer_cast(base.d_vc_weight.data());
        buf.d_vch_slope_pos  = thrust::raw_pointer_cast(base.d_vch_slope_pos.data());
        buf.d_vch_vm_pos     = thrust::raw_pointer_cast(base.d_vch_vm_pos.data());
        buf.d_vch_sh_row     = thrust::raw_pointer_cast(base.d_vch_sh_row.data());
        buf.d_vch_rowpos_off = thrust::raw_pointer_cast(base.d_vch_rowpos_off.data());
        buf.d_vch_rowpos     = thrust::raw_pointer_cast(base.d_vch_rowpos.data());
    }

    buf.d_J_inner_mask = thrust::raw_pointer_cast(base.d_J_inner.data());

    // The outer loops: every slot's own control state (see _oc_setup).
    if (outer_hook_ != nullptr && oc_stride_ > 0) {   // _oc_setup ran
        const outer::Layout& Lo = outer_hook_->layout();
        const int n_pin = static_cast<int>(Lo.pin_bus.size());
        if (n_pin > 0) {
            buf.n_oc_pin       = n_pin;
            buf.d_oc_pin_row   = thrust::raw_pointer_cast(base.d_sw_qrow.data());
            buf.d_oc_pin_diag  = thrust::raw_pointer_cast(base.d_sw_qdiag.data());
            buf.d_oc_pin       = thrust::raw_pointer_cast(d_oc_pin_.data());
            buf.d_J_outer_mask = thrust::raw_pointer_cast(base.d_J_outer.data());
        }
        if (base.n_vc_ctrl > 0 && base.vc_may_hold) {
            buf.vc_may_hold      = true;
            buf.d_oc_held_q      = thrust::raw_pointer_cast(d_oc_held_q_.data());
            buf.d_oc_plan_held   = thrust::raw_pointer_cast(d_oc_plan_held_.data());
            buf.d_vc_weight      = thrust::raw_pointer_cast(base.d_vc_weight.data());
            buf.d_vch_slope_pos  = thrust::raw_pointer_cast(base.d_vch_slope_pos.data());
            buf.d_vch_vm_pos     = thrust::raw_pointer_cast(base.d_vch_vm_pos.data());
            buf.d_vch_sh_row     = thrust::raw_pointer_cast(base.d_vch_sh_row.data());
            buf.d_vch_rowpos_off = thrust::raw_pointer_cast(base.d_vch_rowpos_off.data());
            buf.d_vch_rowpos     = thrust::raw_pointer_cast(base.d_vch_rowpos.data());
            buf.d_vc_vset        = thrust::raw_pointer_cast(d_oc_vset_.data());
            buf.vc_vset_stride   = base.n_vc_grp;
        }
        if (base.n_hvdc > 0) {
            buf.d_hvdc_status      = thrust::raw_pointer_cast(d_oc_hvdc_.data());
            buf.hvdc_status_stride = base.n_hvdc;
        }
        if (base.n_bc > 0 || base.n_sc > 0) {
            buf.d_Ybus_values_mut = thrust::raw_pointer_cast(d_Ybus_values_batch.data());
            buf.nnz_Y_bc = base.nnz_Y;
        }
        if (base.n_bc > 0) {
            buf.bc = base.bc_static();
            buf.bcs = _bc_slots();
        }
        if (base.n_sc > 0) {
            buf.sc = base.sc_static();
            buf.scs = _sc_slots();
        }
    }
    return buf;
}

template <typename BatchSource>
void BatchPfDriver<BatchSource>::override_outer_trafo_flows()
{
    const int n_lines = base.bc_n_lines;
    if (outer_hook_ == nullptr || base.n_bc == 0) return;
    std::vector<int> rows, branches;
    std::vector<cudaComplexType> blk;
    std::vector<int> t;
    std::vector<double> b;
    for (int r = 0; r < outer_hook_->n_rows(); ++r) {
        outer_hook_->row_trafo_blocks(r, t, b);
        for (size_t k = 0; k < t.size(); ++k) {
            rows.push_back(r);
            branches.push_back(n_lines + t[k]);
            for (int q = 0; q < 4; ++q)
                blk.push_back(CudaFunHelper::my_make_cuComplex(static_cast<cuda_real_type>(b[8 * k + 2 * q]),
                                                               static_cast<cuda_real_type>(b[8 * k + 2 * q + 1])));
        }
    }
    if (rows.empty()) return;
    thrust::device_vector<int> d_rows, d_br;
    thrust::device_vector<cudaComplexType> d_blk;
    upload_h2d(d_rows, rows.data(), rows.size(), cs);
    upload_h2d(d_br, branches.data(), branches.size(), cs);
    upload_h2d(d_blk, blk.data(), blk.size(), cs);
    const int n = static_cast<int>(rows.size());
    override_branch_flows_kernel<<<(n + BS - 1) / BS, BS, 0, cs>>>(
        thrust::raw_pointer_cast(d_V_results.data()),
        thrust::raw_pointer_cast(d_rows.data()), thrust::raw_pointer_cast(d_br.data()),
        thrust::raw_pointer_cast(d_blk.data()),
        thrust::raw_pointer_cast(d_branch_from.data()), thrust::raw_pointer_cast(d_branch_to.data()),
        thrust::raw_pointer_cast(d_base_current_A.data()), thrust::raw_pointer_cast(d_base_current_ex_A.data()),
        thrust::raw_pointer_cast(d_or_amps_results.data()), thrust::raw_pointer_cast(d_ex_amps_results.data()),
        base.n_bus, n_branches_, n, /*d_ft=*/nullptr, /*d_base=*/nullptr);
    CHK_CUDA_BPF(cudaGetLastError());
    cs.synchronize();   // the staging vectors die here
}

template <typename BatchSource>
ScSlots BatchPfDriver<BatchSource>::_sc_slots()
{
    ScSlots b;
    b.b = thrust::raw_pointer_cast(d_sc_b_.data());
    b.b_applied = thrust::raw_pointer_cast(d_sc_b_applied_.data());
    b.b_target = thrust::raw_pointer_cast(d_sc_b_target_.data());
    b.on = thrust::raw_pointer_cast(d_sc_on_.data());
    return b;
}

template <typename BatchSource>
BcSlots BatchPfDriver<BatchSource>::_bc_slots()
{
    BcSlots b;
    b.a = thrust::raw_pointer_cast(d_bc_a_.data());
    b.rho = thrust::raw_pointer_cast(d_bc_rho_.data());
    b.a_target = thrust::raw_pointer_cast(d_bc_a_target_.data());
    b.a_tap = thrust::raw_pointer_cast(d_bc_a_tap_.data());
    b.rho_tap = thrust::raw_pointer_cast(d_bc_rho_tap_.data());
    b.tap = thrust::raw_pointer_cast(d_bc_tap_.data());
    b.applied = thrust::raw_pointer_cast(d_bc_applied_.data());
    b.on = thrust::raw_pointer_cast(d_bc_on_.data());
    b.out = thrust::raw_pointer_cast(d_bc_out_.data());
    b.rho_target = thrust::raw_pointer_cast(d_bc_rho_target_.data());
    b.ron = thrust::raw_pointer_cast(d_bc_ron_.data());
    return b;
}

// =============================================================================
// The outer loops (outer/outer_hook.hpp): the per-slot control state.
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::_oc_setup()
{
    const outer::Layout& Lo = outer_hook_->layout();
    const int S = batch_size_;
    const int n_pin = static_cast<int>(Lo.pin_bus.size());
    if (n_pin != static_cast<int>(base.h_sw_qrow.size()))
        throw std::runtime_error("[batch_pf] outer loops: the model's switchable buses ("
                                 + std::to_string(n_pin) + ") are not the ledger's ("
                                 + std::to_string(base.h_sw_qrow.size()) + ")");
    if (Lo.n_ctrl != base.n_vc_ctrl || Lo.n_grp != base.n_vc_grp || Lo.n_hvdc != base.n_hvdc)
        throw std::runtime_error("[batch_pf] outer loops: the model's layout does not match the base state");
    if (base.n_vc_ctrl > 0 && !base.vc_may_hold)
        throw std::runtime_error("[batch_pf] outer loops need the ledger of an NROuter_* solve (LedgerData::outer_loops)");
    if (Lo.n_bc != base.n_bc || Lo.n_sc != base.n_sc)
        throw std::runtime_error("[batch_pf] outer loops: the model's transformers / shunt controllers are not the base state's");
    if (Lo.slack_bus != base.h_slack_bus && !(Lo.slack_bus.empty() && base.slack_col < 0))
        throw std::runtime_error("[batch_pf] outer loops: the model's slack participants are not the base state's");
    const int n_sw = static_cast<int>(Lo.slack_bus.size());
    // the mirrors restart from their defaults, the device arrays do not: the next
    // _oc_write_controls uploads them whole
    oc_mirrors_on_device_ = false;
    h_oc_slack_w_.assign(static_cast<size_t>(S) * n_sw, cuda_real_type(0));
    d_oc_slack_w_.resize(std::max<size_t>(h_oc_slack_w_.size(), 1));
    h_oc_pin_.assign(static_cast<size_t>(S) * n_pin, 1);
    h_oc_held_q_.assign(static_cast<size_t>(S) * Lo.n_ctrl, std::numeric_limits<cuda_real_type>::quiet_NaN());
    h_oc_plan_held_.assign(static_cast<size_t>(S) * Lo.n_ctrl, 0);
    h_oc_vset_.assign(static_cast<size_t>(S) * Lo.n_grp, cuda_real_type(0));
    h_oc_hvdc_.assign(static_cast<size_t>(S) * Lo.n_hvdc, 0);
    // placeholders keep the pointers valid when a family is empty
    d_oc_pin_.resize(std::max<size_t>(h_oc_pin_.size(), 1));
    d_oc_held_q_.resize(std::max<size_t>(h_oc_held_q_.size(), 1));
    d_oc_plan_held_.resize(std::max<size_t>(h_oc_plan_held_.size(), 1));
    d_oc_vset_.resize(std::max<size_t>(h_oc_vset_.size(), 1));
    d_oc_hvdc_.resize(std::max<size_t>(h_oc_hvdc_.size(), 1));

    if (base.n_bc > 0) {
        const size_t n = static_cast<size_t>(S) * base.n_bc;
        d_bc_a_.resize(n); d_bc_rho_.resize(n); d_bc_a_target_.resize(n);
        d_bc_a_tap_.resize(n); d_bc_rho_tap_.resize(n);
        d_bc_tap_.resize(4 * n); d_bc_applied_.resize(4 * n);
        d_bc_rho_target_.resize(n);
        d_bc_on_.assign(n, 0); d_bc_out_.assign(n, 0); d_bc_ron_.assign(n, 0);
    }
    if (base.n_sc > 0) {
        const size_t n = static_cast<size_t>(S) * base.n_sc;
        d_sc_b_.resize(n); d_sc_b_applied_.resize(n); d_sc_b_target_.resize(n);
        d_sc_on_.assign(n, 0);
    }
    const int n_watch = static_cast<int>(Lo.watch_bus.size());
    // ... then BranchControl's shifts and ratios, ShuntControl's susceptances, slack_absorbed,
    // the unrealistic flag
    oc_stride_ = 6 * n_watch + Lo.n_ctrl + 2 * base.n_bc + base.n_sc + 2;
    std::vector<int> watch = Lo.watch_bus;
    if (watch.empty()) watch.push_back(0);
    upload_h2d(d_oc_watch_, watch.data(), watch.size(), cs);
    std::vector<int> cand = Lo.realistic_bus, cand_pin(Lo.realistic_bus.size(), -1);
    for (size_t c = 0; c < cand.size(); ++c) {
        auto it = std::lower_bound(Lo.pin_bus.begin(), Lo.pin_bus.end(), cand[c]);
        if (it != Lo.pin_bus.end() && *it == cand[c])
            cand_pin[c] = static_cast<int>(it - Lo.pin_bus.begin());
    }
    if (cand.empty()) { cand.push_back(0); cand_pin.push_back(-1); }
    upload_h2d(d_oc_cand_bus_, cand.data(), cand.size(), cs);
    upload_h2d(d_oc_cand_pin_, cand_pin.data(), cand_pin.size(), cs);
    d_oc_list_.resize(S);
    d_oc_gather_.resize(static_cast<size_t>(S) * oc_stride_);
    // Only the host model downloads the gather (the device one reads d_oc_gather_ in place, see
    // _oc_gather): a pinned S x oc_stride buffer was a ~15 ms cudaMallocHost at every driver build.
    if (dynamic_cast<outer::DeviceOuterHook*>(outer_hook_) == nullptr)
        h_oc_gather_.resize(static_cast<size_t>(S) * oc_stride_);
}

template <typename BatchSource>
void BatchPfDriver<BatchSource>::_oc_write_controls(const std::vector<int>& slots, bool reload_sbus)
{
    if (slots.empty()) return;
    if (auto* dev = dynamic_cast<outer::DeviceOuterHook*>(outer_hook_)) {
        _oc_write_controls_device(dev, slots, reload_sbus);
        return;
    }
    const outer::Layout& Lo = outer_hook_->layout();
    const int n_pin = static_cast<int>(Lo.pin_bus.size());
    const int n_bus = base.n_bus;
    std::vector<int> ds_slot, ds_bus, vr_slot, vr_bus;
    std::vector<cuda_real_type> ds_p, ds_q, vr_vm;
    for (int s : slots) {
        const outer::SlotControls& c = outer_hook_->controls(s);
        for (int k = 0; k < n_pin; ++k)
            h_oc_pin_[static_cast<size_t>(s) * n_pin + k] = c.pin[static_cast<size_t>(k)];
        for (int j = 0; j < Lo.n_ctrl; ++j) {
            h_oc_held_q_[static_cast<size_t>(s) * Lo.n_ctrl + j] = static_cast<cuda_real_type>(c.held_q[static_cast<size_t>(j)]);
            h_oc_plan_held_[static_cast<size_t>(s) * Lo.n_ctrl + j] = c.plan_held[static_cast<size_t>(j)];
        }
        for (int g = 0; g < Lo.n_grp; ++g)
            h_oc_vset_[static_cast<size_t>(s) * Lo.n_grp + g] = static_cast<cuda_real_type>(c.v_set[static_cast<size_t>(g)]);
        for (int e = 0; e < Lo.n_hvdc; ++e)
            h_oc_hvdc_[static_cast<size_t>(s) * Lo.n_hvdc + e] = c.hvdc_status[static_cast<size_t>(e)];
        const size_t n_sw = Lo.slack_bus.size();
        for (size_t k = 0; k < n_sw && k < c.slack_w.size(); ++k)
            h_oc_slack_w_[static_cast<size_t>(s) * n_sw + k] = static_cast<cuda_real_type>(c.slack_w[k]);
        for (size_t k = 0; k < c.sbus_bus.size(); ++k) {
            ds_slot.push_back(s); ds_bus.push_back(c.sbus_bus[k]);
            ds_p.push_back(static_cast<cuda_real_type>(c.sbus_dp[k]));
            ds_q.push_back(static_cast<cuda_real_type>(c.sbus_dq[k]));
        }
        for (size_t k = 0; k < c.vm_reset_bus.size(); ++k) {
            vr_slot.push_back(s); vr_bus.push_back(c.vm_reset_bus[k]);
            vr_vm.push_back(static_cast<cuda_real_type>(c.vm_reset_vm[k]));
        }
    }
    // The dense arrays: the rows of the listed slots only (a few kB per slot, times
    // thousands of slots when uploaded whole, twice a round). The mirrors hold what the
    // device holds for every other slot once a whole upload made them agree
    // (oc_mirrors_on_device_; _compact_tail then moves both), so the list goes up as a
    // few contiguous slot ranges, the slots between two listed ones riding along.
    {
        std::vector<std::pair<int, int>> ranges;
        if (oc_mirrors_on_device_) ranges = slot_upload_ranges(slots);
        else                       ranges.emplace_back(0, batch_size_ - 1);
        auto upload_rows = [&](auto& d, const auto& h, size_t w) {
            if (w == 0 || h.empty()) return;
            using T = typename std::remove_reference<decltype(h)>::type::value_type;
            for (const auto& r : ranges) {
                const size_t off = static_cast<size_t>(r.first) * w;
                const size_t cnt = static_cast<size_t>(r.second - r.first + 1) * w;
                CHK_CUDA_BPF(cudaMemcpyAsync(thrust::raw_pointer_cast(d.data()) + off, h.data() + off,
                                             cnt * sizeof(T), cudaMemcpyHostToDevice, cs));
            }
        };
        upload_rows(d_oc_pin_, h_oc_pin_, static_cast<size_t>(n_pin));
        upload_rows(d_oc_held_q_, h_oc_held_q_, static_cast<size_t>(Lo.n_ctrl));
        upload_rows(d_oc_plan_held_, h_oc_plan_held_, static_cast<size_t>(Lo.n_ctrl));
        upload_rows(d_oc_vset_, h_oc_vset_, static_cast<size_t>(Lo.n_grp));
        upload_rows(d_oc_hvdc_, h_oc_hvdc_, static_cast<size_t>(Lo.n_hvdc));
        upload_rows(d_oc_slack_w_, h_oc_slack_w_, Lo.slack_bus.size());
        oc_mirrors_on_device_ = true;
    }

    // Sbus: the row's own (re-read on a re-entry), then its correction
    NrIterBuffers buf = _make_nr_buffers();
    if (buf.sbus_stride != n_bus)
        throw std::runtime_error("[batch_pf] outer loops need a per-slot Sbus (a scenario sweep)");
    cudaComplexType* d_Sbus = const_cast<cudaComplexType*>(buf.d_Sbus);
    if (reload_sbus) {
        // the slots as a load list (staging block free: the caller uploaded it already)
        std::vector<int> rows(slots.size());
        for (size_t i = 0; i < slots.size(); ++i) rows[i] = h_slot_row()[slots[i]];
        thrust::device_vector<int> d_ls(slots.begin(), slots.end()), d_lr(rows.begin(), rows.end());
        SlotLoadView L;
        L.n = static_cast<int>(slots.size());
        L.d_slot = thrust::raw_pointer_cast(d_ls.data());
        L.d_row  = thrust::raw_pointer_cast(d_lr.data());
        L.h_slot = slots.data();
        L.h_row  = rows.data();
        L.chunk  = -1;
        L.n_real = L.n;
        BatchPfDriverContext ctx = make_context();
        source_.reload_sbus(ctx, L, cs);
        cs.synchronize();   // d_ls / d_lr die here
    }
    if (!ds_slot.empty()) {
        upload_h2d(d_oc_ds_slot_, ds_slot.data(), ds_slot.size(), cs);
        upload_h2d(d_oc_ds_bus_,  ds_bus.data(),  ds_bus.size(),  cs);
        upload_h2d(d_oc_ds_p_,    ds_p.data(),    ds_p.size(),    cs);
        upload_h2d(d_oc_ds_q_,    ds_q.data(),    ds_q.size(),    cs);
        const int n = static_cast<int>(ds_slot.size());
        oc_sbus_delta_kernel<<<(n + BS - 1) / BS, BS, 0, cs>>>(
            d_Sbus, thrust::raw_pointer_cast(d_oc_ds_slot_.data()),
            thrust::raw_pointer_cast(d_oc_ds_bus_.data()),
            thrust::raw_pointer_cast(d_oc_ds_p_.data()),
            thrust::raw_pointer_cast(d_oc_ds_q_.data()), n, n_bus);
    }
    if (!vr_slot.empty()) {
        upload_h2d(d_oc_vr_slot_, vr_slot.data(), vr_slot.size(), cs);
        upload_h2d(d_oc_vr_bus_,  vr_bus.data(),  vr_bus.size(),  cs);
        upload_h2d(d_oc_vr_vm_,   vr_vm.data(),   vr_vm.size(),   cs);
        const int n = static_cast<int>(vr_slot.size());
        apply_vm_reseed_kernel<<<(n + BS - 1) / BS, BS, 0, cs>>>(
            thrust::raw_pointer_cast(d_V_batch.data()),
            thrust::raw_pointer_cast(d_oc_vr_slot_.data()),
            thrust::raw_pointer_cast(d_oc_vr_bus_.data()),
            thrust::raw_pointer_cast(d_oc_vr_vm_.data()), n, n_bus);
    }
    // BranchControl: what the loops asked of the slots' transformers (a fresh load first
    // resets them to the grid's taps), then their blocks patched into the slots' Ybus
    if (base.n_bc > 0) {
        const int nb = base.n_bc;
        const size_t n = slots.size() * static_cast<size_t>(nb);
        std::vector<unsigned char> out(n, 0), retap(n, 0);
        std::vector<cudaComplexType> tap(4 * n);
        std::vector<cuda_real_type> a_tap(n), rho_tap(n);
        std::vector<signed char> ctl(n, -1), rctl(n, -1);
        for (size_t i = 0; i < slots.size(); ++i) {
            const outer::SlotControls& c = outer_hook_->controls(slots[i]);
            for (int e = 0; e < nb; ++e) {
                const size_t k = i * nb + static_cast<size_t>(e);
                out[k] = c.bc_out[static_cast<size_t>(e)];
                ctl[k] = c.bc_ctl[static_cast<size_t>(e)];
                rctl[k] = c.bc_rctl[static_cast<size_t>(e)];
                a_tap[k] = static_cast<cuda_real_type>(c.bc_a_tap[static_cast<size_t>(e)]);
                rho_tap[k] = static_cast<cuda_real_type>(c.bc_rho_tap[static_cast<size_t>(e)]);
                for (int q = 0; q < 4; ++q)
                    tap[4 * k + static_cast<size_t>(q)] = CudaFunHelper::my_make_cuComplex(
                        static_cast<cuda_real_type>(c.bc_tap[8 * static_cast<size_t>(e) + 2 * q]),
                        static_cast<cuda_real_type>(c.bc_tap[8 * static_cast<size_t>(e) + 2 * q + 1]));
            }
            for (int e : c.bc_retap) retap[i * nb + static_cast<size_t>(e)] = 1;
        }
        upload_h2d(d_bc_list_, slots.data(), slots.size(), cs);
        upload_h2d(d_bc_in_out_, out.data(), n, cs);
        upload_h2d(d_bc_in_retap_, retap.data(), n, cs);
        upload_h2d(d_bc_in_tap_, tap.data(), tap.size(), cs);
        upload_h2d(d_bc_in_a_tap_, a_tap.data(), n, cs);
        upload_h2d(d_bc_in_rho_tap_, rho_tap.data(), n, cs);
        upload_h2d(d_bc_in_ctl_, ctl.data(), n, cs);
        upload_h2d(d_bc_in_rctl_, rctl.data(), n, cs);
        bc_controls_kernel<<<nr_grid_size(static_cast<long long>(slots.size()), BS), BS, 0, cs>>>(
            thrust::raw_pointer_cast(d_Ybus_values_batch.data()), base.bc_static(), _bc_slots(),
            thrust::raw_pointer_cast(d_bc_list_.data()), static_cast<int>(slots.size()),
            /*fresh=*/!reload_sbus,
            thrust::raw_pointer_cast(d_bc_in_out_.data()),
            thrust::raw_pointer_cast(d_bc_in_retap_.data()),
            thrust::raw_pointer_cast(d_bc_in_tap_.data()),
            thrust::raw_pointer_cast(d_bc_in_a_tap_.data()),
            thrust::raw_pointer_cast(d_bc_in_rho_tap_.data()),
            thrust::raw_pointer_cast(d_bc_in_ctl_.data()),
            thrust::raw_pointer_cast(d_bc_in_rctl_.data()),
            base.nnz_Y);
        CHK_CUDA_BPF(cudaGetLastError());
        cs.synchronize();   // the staging vectors above die here
    }
    // ShuntControl: the same for the shunt controllers (a fresh load first resets them to the
    // grid's sections)
    if (base.n_sc > 0) {
        const int ns = base.n_sc;
        const size_t n = slots.size() * static_cast<size_t>(ns);
        std::vector<unsigned char> set(n, 0);
        std::vector<cuda_real_type> b_new(n, 0);
        std::vector<signed char> ctl(n, -1);
        for (size_t i = 0; i < slots.size(); ++i) {
            const outer::SlotControls& c = outer_hook_->controls(slots[i]);
            for (int e = 0; e < ns; ++e) {
                const size_t k = i * ns + static_cast<size_t>(e);
                ctl[k] = c.sc_ctl[static_cast<size_t>(e)];
                b_new[k] = static_cast<cuda_real_type>(c.sc_b_new[static_cast<size_t>(e)]);
            }
            for (int e : c.sc_set) set[i * ns + static_cast<size_t>(e)] = 1;
        }
        upload_h2d(d_bc_list_, slots.data(), slots.size(), cs);
        upload_h2d(d_sc_in_set_, set.data(), n, cs);
        upload_h2d(d_sc_in_b_, b_new.data(), n, cs);
        upload_h2d(d_sc_in_ctl_, ctl.data(), n, cs);
        sc_controls_kernel<<<nr_grid_size(static_cast<long long>(n), BS), BS, 0, cs>>>(
            thrust::raw_pointer_cast(d_Ybus_values_batch.data()), base.sc_static(), _sc_slots(),
            thrust::raw_pointer_cast(d_bc_list_.data()), static_cast<int>(slots.size()),
            /*fresh=*/!reload_sbus,
            thrust::raw_pointer_cast(d_sc_in_set_.data()),
            thrust::raw_pointer_cast(d_sc_in_b_.data()),
            thrust::raw_pointer_cast(d_sc_in_ctl_.data()),
            base.nnz_Y);
        CHK_CUDA_BPF(cudaGetLastError());
        cs.synchronize();   // the staging vectors above die here
    }
    CHK_CUDA_BPF(cudaGetLastError());
    // the host vectors above are read by asynchronous copies
    cs.synchronize();
    // the slots' one-shot edits (|V| resets, re-taps) are applied
    for (int s : slots) outer_hook_->clear_vm_reset(s);
}

namespace {

// The device outer model works in double (DeviceOuterHook's ControlTargets, the gathered rows decide()
// and export_points() read): it takes the driver's own real_t buffers, which only an FP64 build can
// hand it -- decided here at compile time, never by reinterpreting a float array as double. An FP32
// build refuses a device hook before any of this runs (_solve_continuous; the facades at
// construction), so its instantiation only throws.
template <typename T>
std::conditional_t<std::is_const_v<T>, const double, double>* device_model_f64(T* p)
{
    if constexpr (std::is_same_v<std::remove_cv_t<T>, double>) {
        return p;
    } else {
        (void)p;
        throw std::logic_error("[batch_pf] the device outer model in an FP32 build (refused before it runs)");
    }
}
// ... and a complex array as its (re, im) doubles (cuDoubleComplex is a double2: re then im)
template <typename T>
double* device_model_f64_pairs(T* p)
{
    if constexpr (std::is_same_v<T, cuDoubleComplex>) {
        static_assert(sizeof(cuDoubleComplex) == 2 * sizeof(double), "cuDoubleComplex as (re, im) doubles");
        return reinterpret_cast<double*>(p);
    } else {
        (void)p;
        throw std::logic_error("[batch_pf] the device outer model in an FP32 build (refused before it runs)");
    }
}

}  // namespace

// outer_loops_backend='device': the controls come from the device model's own arrays, never through
// the host (DeviceOuterHook::write_controls); the Sbus correction and the |V| resets are applied by
// the same kernels as on the host path, over its fixed per-slot blocks (unused entries: bus -1).
template <typename BatchSource>
void BatchPfDriver<BatchSource>::_oc_write_controls_device(outer::DeviceOuterHook* dev, const std::vector<int>& slots,
                                                           bool reload_sbus)
{
    const int n_bus = base.n_bus;
    NrIterBuffers buf = _make_nr_buffers();
    if (buf.sbus_stride != n_bus)
        throw std::runtime_error("[batch_pf] outer loops need a per-slot Sbus (a scenario sweep)");
    cudaComplexType* d_Sbus = const_cast<cudaComplexType*>(buf.d_Sbus);
    const int n = static_cast<int>(slots.size());
    upload_h2d_grow(d_oc_wsl_, slots.data(), slots.size(), cs);   // persistent: no allocation per call
    auto& d_sl = d_oc_wsl_;
    std::vector<int> rows;
    if (reload_sbus) {
        g2g_nvtx::Range nv("device controls: Sbus re-read");
        rows.resize(slots.size());
        for (size_t i = 0; i < slots.size(); ++i) rows[i] = h_slot_row()[slots[i]];
        upload_h2d_grow(d_oc_wlr_, rows.data(), rows.size(), cs);
        SlotLoadView L;
        L.n = n;
        L.d_slot = thrust::raw_pointer_cast(d_sl.data());
        L.d_row  = thrust::raw_pointer_cast(d_oc_wlr_.data());
        L.h_slot = slots.data();
        L.h_row  = rows.data();
        L.chunk  = -1;
        L.n_real = L.n;
        BatchPfDriverContext ctx = make_context();
        source_.reload_sbus(ctx, L, cs);
    }
    g2g_nvtx::Range nv_write("device controls: write + apply");
    const size_t nb = static_cast<size_t>(n) * static_cast<size_t>(dev->sbus_block());
    const size_t nv = static_cast<size_t>(n) * static_cast<size_t>(dev->vm_reset_block());
    // amortised growth: a thrust resize value-initialises (a fill that synchronises)
    if (d_oc_ds_slot_.size() < nb) {
        const size_t c = nb + nb / 2 + 64;
        d_oc_ds_slot_.resize(c); d_oc_ds_bus_.resize(c); d_oc_ds_p_.resize(c); d_oc_ds_q_.resize(c);
    }
    if (d_oc_vr_slot_.size() < nv) {
        const size_t c = nv + nv / 2 + 64;
        d_oc_vr_slot_.resize(c); d_oc_vr_bus_.resize(c); d_oc_vr_vm_.resize(c);
    }
    outer::DeviceOuterHook::ControlTargets t;
    t.pin = thrust::raw_pointer_cast(d_oc_pin_.data());
    t.held_q = device_model_f64(thrust::raw_pointer_cast(d_oc_held_q_.data()));
    t.plan_held = thrust::raw_pointer_cast(d_oc_plan_held_.data());
    t.v_set = device_model_f64(thrust::raw_pointer_cast(d_oc_vset_.data()));
    t.hvdc = thrust::raw_pointer_cast(d_oc_hvdc_.data());
    t.ds_slot = thrust::raw_pointer_cast(d_oc_ds_slot_.data());
    t.ds_bus = thrust::raw_pointer_cast(d_oc_ds_bus_.data());
    t.ds_p = device_model_f64(thrust::raw_pointer_cast(d_oc_ds_p_.data()));
    t.ds_q = device_model_f64(thrust::raw_pointer_cast(d_oc_ds_q_.data()));
    t.vr_slot = thrust::raw_pointer_cast(d_oc_vr_slot_.data());
    t.vr_bus = thrust::raw_pointer_cast(d_oc_vr_bus_.data());
    t.vr_vm = device_model_f64(thrust::raw_pointer_cast(d_oc_vr_vm_.data()));
    if (!outer_hook_->layout().slack_bus.empty())
        t.slack_w = device_model_f64(thrust::raw_pointer_cast(d_oc_slack_w_.data()));
    const size_t nbcs = static_cast<size_t>(n) * static_cast<size_t>(base.n_bc);
    if (nbcs > 0) {
        if (d_bc_in_out_.size() < nbcs) {   // amortised growth
            const size_t c = nbcs + nbcs / 2 + 64;
            d_bc_in_out_.resize(c); d_bc_in_retap_.resize(c); d_bc_in_tap_.resize(4 * c); d_bc_in_a_tap_.resize(c);
            d_bc_in_rho_tap_.resize(c); d_bc_in_ctl_.resize(c); d_bc_in_rctl_.resize(c);
        }
        t.bc_out = thrust::raw_pointer_cast(d_bc_in_out_.data());
        t.bc_retap = thrust::raw_pointer_cast(d_bc_in_retap_.data());
        t.bc_tap = device_model_f64_pairs(thrust::raw_pointer_cast(d_bc_in_tap_.data()));
        t.bc_a_tap = device_model_f64(thrust::raw_pointer_cast(d_bc_in_a_tap_.data()));
        t.bc_rho_tap = device_model_f64(thrust::raw_pointer_cast(d_bc_in_rho_tap_.data()));
        t.bc_ctl = thrust::raw_pointer_cast(d_bc_in_ctl_.data());
        t.bc_rctl = thrust::raw_pointer_cast(d_bc_in_rctl_.data());
    }
    const size_t nsc = static_cast<size_t>(n) * static_cast<size_t>(base.n_sc);
    if (nsc > 0) {
        if (d_sc_in_set_.size() < nsc) {   // amortised growth (a resize fills, which synchronises)
            const size_t c = nsc + nsc / 2 + 64;
            d_sc_in_set_.resize(c); d_sc_in_b_.resize(c); d_sc_in_ctl_.resize(c);
        }
        t.sc_set = thrust::raw_pointer_cast(d_sc_in_set_.data());
        t.sc_b_new = device_model_f64(thrust::raw_pointer_cast(d_sc_in_b_.data()));
        t.sc_ctl = thrust::raw_pointer_cast(d_sc_in_ctl_.data());
    }
    dev->write_controls(n, thrust::raw_pointer_cast(d_sl.data()), slots.data(), t, static_cast<cudaStream_t>(cs));
    // BranchControl: the transformers' taps and controls into each slot's Ybus (a fresh load first
    // resets them to the grid's taps), then ShuntControl's
    if (nbcs > 0)
        bc_controls_kernel<<<nr_grid_size(static_cast<long long>(n), BS), BS, 0, cs>>>(
            thrust::raw_pointer_cast(d_Ybus_values_batch.data()), base.bc_static(), _bc_slots(),
            thrust::raw_pointer_cast(d_sl.data()), n, /*fresh=*/!reload_sbus,
            thrust::raw_pointer_cast(d_bc_in_out_.data()), thrust::raw_pointer_cast(d_bc_in_retap_.data()),
            thrust::raw_pointer_cast(d_bc_in_tap_.data()), thrust::raw_pointer_cast(d_bc_in_a_tap_.data()),
            thrust::raw_pointer_cast(d_bc_in_rho_tap_.data()), thrust::raw_pointer_cast(d_bc_in_ctl_.data()),
            thrust::raw_pointer_cast(d_bc_in_rctl_.data()), base.nnz_Y);
    // ShuntControl: the sections and controls into each slot's Ybus (a fresh load first resets it)
    if (nsc > 0)
        sc_controls_kernel<<<nr_grid_size(static_cast<long long>(nsc), BS), BS, 0, cs>>>(
            thrust::raw_pointer_cast(d_Ybus_values_batch.data()), base.sc_static(), _sc_slots(),
            thrust::raw_pointer_cast(d_sl.data()), n, /*fresh=*/!reload_sbus,
            thrust::raw_pointer_cast(d_sc_in_set_.data()), thrust::raw_pointer_cast(d_sc_in_b_.data()),
            thrust::raw_pointer_cast(d_sc_in_ctl_.data()), base.nnz_Y);
    if (nb > 0)
        oc_sbus_delta_kernel<<<nr_grid_size(static_cast<long long>(nb), BS), BS, 0, cs>>>(
            d_Sbus, t.ds_slot, t.ds_bus, thrust::raw_pointer_cast(d_oc_ds_p_.data()),
            thrust::raw_pointer_cast(d_oc_ds_q_.data()), static_cast<int>(nb), n_bus);
    if (nv > 0)
        apply_vm_reseed_kernel<<<nr_grid_size(static_cast<long long>(nv), BS), BS, 0, cs>>>(
            thrust::raw_pointer_cast(d_V_batch.data()), t.vr_slot, t.vr_bus,
            thrust::raw_pointer_cast(d_oc_vr_vm_.data()), static_cast<int>(nv), n_bus);
    CHK_CUDA_BPF(cudaGetLastError());
    // no synchronisation: everything above is stream-ordered and the host lists were staged by
    // their (pageable) uploads before those returned
    // the host mirrors no longer hold what the device holds (see _oc_write_controls)
    oc_mirrors_on_device_ = false;
}

template <typename BatchSource>
void BatchPfDriver<BatchSource>::_oc_record_unrealistic(const std::vector<RowStatus>& leave_st, int S,
                                                        const NrIterBuffers& buf)
{
    std::vector<int> slots, rows;
    for (int s = 0; s < S; ++s) {
        const int a = h_evict()[s];
        if (a < 0 || leave_st[static_cast<size_t>(s)] != RowStatus::Unrealistic) continue;
        slots.push_back(s);
        rows.push_back(_orig_row(a));
    }
    const outer::Layout& Lo = outer_hook_->layout();
    const int n = static_cast<int>(slots.size());
    const int n_cand = static_cast<int>(Lo.realistic_bus.size());
    if (n == 0 || n_cand == 0) return;
    // rare (rejected rows only): plain buffers, one sync
    thrust::device_vector<int> d_slots(static_cast<size_t>(n)), d_n(static_cast<size_t>(n));
    thrust::device_vector<int> d_bus(static_cast<size_t>(n) * n_cand);
    thrust::device_vector<cuda_real_type> d_vm(static_cast<size_t>(n) * n_cand), d_lim(static_cast<size_t>(n) * n_cand);
    CHK_CUDA_BPF(cudaMemcpyAsync(thrust::raw_pointer_cast(d_slots.data()), slots.data(),
                                 static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice, cs));
    oc_unrealistic_list_kernel<<<nr_grid_size(n, BS), BS, 0, cs>>>(
        thrust::raw_pointer_cast(d_n.data()), thrust::raw_pointer_cast(d_bus.data()),
        thrust::raw_pointer_cast(d_vm.data()), thrust::raw_pointer_cast(d_lim.data()), buf.d_V,
        Lo.pin_bus.empty() ? nullptr : thrust::raw_pointer_cast(d_oc_pin_.data()),
        thrust::raw_pointer_cast(d_oc_cand_bus_.data()),
        thrust::raw_pointer_cast(d_oc_cand_pin_.data()),
        thrust::raw_pointer_cast(d_slots.data()),
        n, n_cand, static_cast<int>(Lo.pin_bus.size()), base.n_bus,
        static_cast<cuda_real_type>(Lo.min_realistic_v), static_cast<cuda_real_type>(Lo.max_realistic_v));
    CHK_CUDA_BPF(cudaGetLastError());
    std::vector<int> h_n(static_cast<size_t>(n)), h_bus(d_bus.size());
    std::vector<cuda_real_type> h_vm(d_vm.size()), h_lim(d_lim.size());
    CHK_CUDA_BPF(cudaMemcpyAsync(h_n.data(), thrust::raw_pointer_cast(d_n.data()), h_n.size() * sizeof(int), cudaMemcpyDeviceToHost, cs));
    CHK_CUDA_BPF(cudaMemcpyAsync(h_bus.data(), thrust::raw_pointer_cast(d_bus.data()), h_bus.size() * sizeof(int), cudaMemcpyDeviceToHost, cs));
    CHK_CUDA_BPF(cudaMemcpyAsync(h_vm.data(), thrust::raw_pointer_cast(d_vm.data()), h_vm.size() * sizeof(cuda_real_type), cudaMemcpyDeviceToHost, cs));
    CHK_CUDA_BPF(cudaMemcpyAsync(h_lim.data(), thrust::raw_pointer_cast(d_lim.data()), h_lim.size() * sizeof(cuda_real_type), cudaMemcpyDeviceToHost, cs));
    cs.synchronize();
    for (int i = 0; i < n; ++i) {
        std::vector<outer::UnrealisticVoltage> v;
        for (int k = 0; k < h_n[static_cast<size_t>(i)]; ++k) {
            const size_t o = static_cast<size_t>(i) * static_cast<size_t>(n_cand) + static_cast<size_t>(k);
            const int bus = h_bus[o];
            const auto it = std::lower_bound(Lo.realistic_bus.begin(), Lo.realistic_bus.end(), bus);
            const size_t c = static_cast<size_t>(it - Lo.realistic_bus.begin());
            const double vn = (it != Lo.realistic_bus.end() && *it == bus && c < Lo.realistic_vn_kv.size())
                              ? Lo.realistic_vn_kv[c] : 0.;
            v.push_back(outer::UnrealisticVoltage{bus, static_cast<double>(h_vm[o]), static_cast<double>(h_lim[o]), vn});
        }
        outer_hook_->set_unrealistic_voltages(rows[static_cast<size_t>(i)], std::move(v));
    }
}

template<class BatchSource>
void BatchPfDriver<BatchSource>::_oc_gather(const std::vector<int>& slots, const NrIterBuffers& buf, bool download)
{
    const outer::Layout& Lo = outer_hook_->layout();
    const int n = static_cast<int>(slots.size());
    if (n == 0) return;
    const int n_watch = static_cast<int>(Lo.watch_bus.size());
    upload_h2d_grow(d_oc_list_, slots.data(), slots.size(), cs);   // grow-only: no fill per round
    const int per = n_watch + Lo.n_ctrl;
    if (per > 0)
        oc_gather_kernel<<<nr_grid_size((long long)n * per, BS), BS, 0, cs>>>(
            thrust::raw_pointer_cast(d_oc_gather_.data()),
            buf.d_V, buf.d_Ibus, buf.d_Sbus, buf.sbus_stride, buf.d_vc_q,
            thrust::raw_pointer_cast(d_oc_list_.data()),
            thrust::raw_pointer_cast(d_oc_watch_.data()),
            n, n_watch, Lo.n_ctrl, base.n_bus, oc_stride_);
    oc_unrealistic_kernel<<<n, BS, 0, cs>>>(
        thrust::raw_pointer_cast(d_oc_gather_.data()), buf.d_V,
        base.slack_col >= 0 ? thrust::raw_pointer_cast(d_slack_absorbed_batch.data()) : nullptr,
        Lo.pin_bus.empty() ? nullptr : thrust::raw_pointer_cast(d_oc_pin_.data()),
        thrust::raw_pointer_cast(d_oc_cand_bus_.data()),
        thrust::raw_pointer_cast(d_oc_cand_pin_.data()),
        thrust::raw_pointer_cast(d_oc_list_.data()),
        n, static_cast<int>(Lo.realistic_bus.size()), static_cast<int>(Lo.pin_bus.size()),
        base.n_bus, oc_stride_,
        static_cast<cuda_real_type>(Lo.min_realistic_v), static_cast<cuda_real_type>(Lo.max_realistic_v));
    if (base.n_bc > 0)
        bc_gather_kernel<<<nr_grid_size(static_cast<long long>(n) * base.n_bc, BS), BS, 0, cs>>>(
            thrust::raw_pointer_cast(d_oc_gather_.data()), base.bc_static(), _bc_slots(),
            thrust::raw_pointer_cast(d_oc_list_.data()), n, 6 * n_watch + Lo.n_ctrl, oc_stride_);
    if (base.n_sc > 0)
        sc_gather_kernel<<<nr_grid_size(static_cast<long long>(n) * base.n_sc, BS), BS, 0, cs>>>(
            thrust::raw_pointer_cast(d_oc_gather_.data()), base.sc_static(), _sc_slots(),
            thrust::raw_pointer_cast(d_oc_list_.data()), n, 6 * n_watch + Lo.n_ctrl + 2 * base.n_bc, oc_stride_);
    CHK_CUDA_BPF(cudaGetLastError());
    if (!download) return;   // the device outer model reads d_oc_gather_ in place
    CHK_CUDA_BPF(cudaMemcpyAsync(h_oc_gather_.ptr, thrust::raw_pointer_cast(d_oc_gather_.data()),
                                 static_cast<size_t>(n) * oc_stride_ * sizeof(cuda_real_type),
                                 cudaMemcpyDeviceToHost, cs));
    cs.synchronize();
}

// =============================================================================
// _init_slot_state — the per-slot Newton unknowns beyond V, for the slots
// being loaded: slack_absorbed = Re(Σ Sbus_slot) (the slot's Sbus is loaded
// already); controller reactive injection = 0, or the output a held
// controller holds. A slot that stays keeps its own: they are part of its
// Newton iterate.
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::_init_slot_state(const NrIterBuffers& buf, const SlotLoadView& L)
{
    if (L.n <= 0) return;
    if (base.slack_col >= 0)
        init_slack_absorbed_slots_kernel<cudaComplexType, cuda_real_type>
            <<<(L.n + BS - 1) / BS, BS, 0, cs>>>(
            thrust::raw_pointer_cast(d_slack_absorbed_batch.data()),
            buf.d_Sbus, buf.sbus_stride, base.n_bus, L.d_slot, L.n);
    if (base.has_vc_held && base.multi_snapshot_features) {
        // a multi-grid batch: each slot's own grid's frozen outputs ([P x n_vc_ctrl])
        bool done = false;
        if constexpr (std::is_same_v<BatchSource, ContingencyBatch>)
            done = source_.gather_by_snapshot(thrust::raw_pointer_cast(d_vc_q_batch.data()),
                                              thrust::raw_pointer_cast(base.d_vc_qoff.data()),
                                              base.n_vc_ctrl, L, cs);
        if (!done) throw std::logic_error("_init_slot_state: per-snapshot held outputs without snapshot slots");
    } else if (base.has_vc_held) {
        launch_gather_rows_to_slots(thrust::raw_pointer_cast(d_vc_q_batch.data()),
                                    static_cast<const cuda_real_type*>(nullptr),
                                    thrust::raw_pointer_cast(base.d_vc_qoff.data()),
                                    L, base.n_vc_ctrl, cs);
    } else if (base.n_vc_ctrl > 0) {
        launch_fill_slots(thrust::raw_pointer_cast(d_vc_q_batch.data()),
                          static_cast<cuda_real_type>(0), L, base.n_vc_ctrl, cs);
    }
}

// =============================================================================
// Slot schedule staging helpers
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::_upload_sched()
{
    CHK_CUDA_BPF(cudaMemcpyAsync(thrust::raw_pointer_cast(d_sched_.data()), h_sched_.ptr,
                                 static_cast<size_t>(4) * batch_size_ * sizeof(int),
                                 cudaMemcpyHostToDevice, cs));
    sched_done_.record(cs);
}

template <typename BatchSource>
SlotLoadView BatchPfDriver<BatchSource>::_load_view(int n_load, int chunk, int n_real)
{
    SlotLoadView L;
    L.n      = n_load;
    L.d_slot = d_load_slot();
    L.d_row  = d_load_row();
    L.h_slot = h_load_slot();
    L.h_row  = h_load_row();
    L.chunk  = chunk;
    L.n_real = n_real;
    return L;
}

template <typename BatchSource>
SlotTableView BatchPfDriver<BatchSource>::_table_view(int chunk)
{
    SlotTableView T;
    T.S          = batch_size_;
    T.d_slot_row = d_slot_row();
    T.h_slot_row = h_slot_row();
    T.chunk      = chunk;
    return T;
}

template <typename BatchSource>
void BatchPfDriver<BatchSource>::_load(const SlotLoadView& L, CudaTimer& timer, BatchTimings& t)
{
    BatchPfDriverContext ctx = make_context();
    source_.load_slots(ctx, L, cs, timer, t);
    _init_slot_state(_make_nr_buffers(), L);
}

template <typename BatchSource>
NrIterBuffers BatchPfDriver<BatchSource>::_bound_nr_buffers(const SlotTableView& T)
{
    NrIterBuffers buf = _make_nr_buffers();
    // handle_disconnected_grid masks, per-slot distributed-slack weights and
    // VoltageControl set-points of the slots' rows (no-ops for what the source
    // does not carry; base's shared arrays, stride 0, otherwise).
    source_.bind_slots(buf, T, thrust::raw_pointer_cast(base.d_J_outer.data()), cs);
    // the outer loops own each slot's v_set (the row's gen_v on a group is in it, with
    // the standby SVCs their loops switch on): it wins over the source's
    if (outer_hook_ != nullptr && oc_stride_ > 0 && base.n_vc_ctrl > 0 && base.vc_may_hold) {
        buf.d_vc_vset      = thrust::raw_pointer_cast(d_oc_vset_.data());
        buf.vc_vset_stride = base.n_vc_grp;
    }
    // ... and, around a distributed-slack Newton, each slot's slack weights (its parked units
    // at 0): they win over the source's per-row ones
    if (outer_hook_ != nullptr && oc_stride_ > 0 && base.n_slack > 0 && !outer_hook_->layout().slack_bus.empty()) {
        buf.d_slack_w      = thrust::raw_pointer_cast(d_oc_slack_w_.data());
        buf.slack_w_stride = base.n_slack;
    }
    return buf;
}

// =============================================================================
// _residual_pass — final SpMV + fill_F (+ feature mismatch, + the same row
// rewrites the NR loop applies, so the frozen component and the pinned rows
// do not pollute it) + per-slot ‖F‖∞ over the first n_slots slots, written to
// d_out at d_result_map[a] (a = d_slot_active[s], or c_start + s when null).
// The SpMV covers the whole padded batch (the converged-J refill reads it).
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::_residual_pass(const NrIterBuffers& buf, int n_slots,
                                                cuda_real_type* d_out, int c_start,
                                                const int* d_result_map,
                                                const int* d_slot_active,
                                                CudaTimer& timer, BatchTimings& t,
                                                int n_spmv, bool use_clean)
{
    const int n_bus = base.n_bus;
    const int dim_J = base.dim_J;
    const int nnz_J = base.nnz_J;
    timer.start();
    {
        // SpMV + the P/Q rows of F (buf's d_F / d_V / d_Ibus are d_F_batch /
        // d_V_batch / d_Ibus_batch). The fused kernel covers n_spmv slots only
        // (cuSPARSE's SpMV, the fallback, always the descriptor's whole batch).
        nr_spmv_fill_F(_spmv(), buf, n_bus, base.nnz_Y, dim_J,
                       n_spmv < 0 ? n_slots : n_spmv, cs, /*store_raw=*/true, use_clean);

        if (n_slots > 0) {
            // Augmented-feature contributions to the final residual (slack /
            // HVDC mismatch + VC bordered custom rows), using the converged state.
            nr_feature_mismatch(buf, n_bus, dim_J, n_slots, cs);
            // handle_disconnected_grid / PV pins / stranded controllers: the
            // same row rewrites the NR loop applied, so the frozen component
            // and the pinned rows do not pollute the ‖F‖∞ residual.
            nr_apply_F_masks(buf, nnz_J, dim_J, n_slots, cs);

            compute_residuals_kernel<<<
                n_slots, BS,
                static_cast<size_t>(BS) * sizeof(cuda_real_type), cs>>>(
                d_out,
                thrust::raw_pointer_cast(d_F_batch.data()),
                dim_J, n_slots, c_start, d_result_map, d_slot_active);
        }
    }
    t.t_residual += timer.stop_ms();
}

// =============================================================================
// _check_before_first_step — continuous schedule with outer loops, before a
// round: lightsim2grid's NRAlgo::newton checks its residual before its first
// step (after recalibrating a distributed slack's slack_absorbed from it,
// NRSystem::calibrate_slack_absorbed), so an inner solve that starts converged
// -- a re-solve after DistributedSlack moved the units' targets by less than
// the tolerance, typically -- takes none. The slots starting an inner solve
// (a live row, no iteration yet: just loaded or re-solved in place) are
// checked the same way, and those already below tol take no step this round
// (NrIterBuffers::d_skip_step); the residual pass after it then finds them
// converged with 0 iterations. Without this the GPU stepped once more: about
// the tolerance on V, enough for the loops to decide otherwise at a loose one.
// The other slots are left alone (calibrating them would let a slot stop
// where lightsim2grid's Newton goes on). Returns whether some slot was checked
// (d_skip0_ then holds the flags).
// =============================================================================
template <typename BatchSource>
bool BatchPfDriver<BatchSource>::_check_before_first_step(NrIterBuffers& buf, int n_cur,
                                                          const std::vector<int>& iters,
                                                          CudaTimer& timer, BatchTimings& t)
{
    int n_check = 0;
    for (int s = 0; s < n_cur; ++s) {
        const int c = (h_slot_row()[s] >= 0 && iters[static_cast<size_t>(s)] == 0) ? 1 : 0;
        h_check0_[static_cast<size_t>(s)] = c;
        n_check += c;
    }
    buf.d_skip_step = nullptr;
    if (n_check == 0) return false;
    int* d_check = thrust::raw_pointer_cast(d_check0_.data());
    int* d_skip  = thrust::raw_pointer_cast(d_skip0_.data());
    cuda_real_type* d_res = thrust::raw_pointer_cast(d_res0_.data());
    CHK_CUDA_BPF(cudaMemcpyAsync(d_check, h_check0_.ptr, static_cast<size_t>(n_cur) * sizeof(int),
                                 cudaMemcpyHostToDevice, cs));
    // F at the current V (the residual pass's own sequence; ‖F‖∞ unused when recalibrated).
    // With the F cache (buf bound to it), the slots nothing changed since the last
    // residual pass (h_fclean_: every staying slot) copy their P/Q rows back instead of
    // recomputing them, the others are computed and stored -- so afterwards every slot's
    // rows are the cache's (d_fclean_ all 1 on return; the caller must not upload
    // h_fclean_ again before the round's sync: this upload may still read it). The
    // previous upload of the flags retired at the last round's sync.
    const bool f_cache = buf.d_F_raw != nullptr && buf.d_F_clean != nullptr;
    if (f_cache)
        CHK_CUDA_BPF(cudaMemcpyAsync(thrust::raw_pointer_cast(d_fclean_.data()), h_fclean_.ptr,
                                     static_cast<size_t>(n_cur) * sizeof(int),
                                     cudaMemcpyHostToDevice, cs));
    _residual_pass(buf, n_cur, d_res, /*c_start=*/0, nullptr, nullptr, timer, t,
                   /*n_spmv=*/-1, /*use_clean=*/f_cache);
    if (f_cache)   // par_nosync: stream-ordered, no host wait (thrust's par synchronises the stream)
        thrust::fill(thrust::cuda::par_nosync.on(static_cast<cudaStream_t>(cs)),
                     d_fclean_.begin(), d_fclean_.begin() + n_cur, 1);
    if (buf.slack_col >= 0 && buf.n_slack > 0) {
        calibrate_slack_absorbed_slots_kernel<cuda_real_type><<<n_cur, BS, 0, cs>>>(
            buf.d_slack_absorbed, buf.d_F, buf.d_p_rows, buf.n_p, buf.d_slack_w, buf.slack_w_stride,
            buf.n_slack, base.dim_J, d_check, n_cur);
        // V did not move, so the P/Q rows are the cache's: only the feature mismatch
        // (slack_absorbed's share), the masks and ‖F‖∞ are redone
        _residual_pass(buf, n_cur, d_res, /*c_start=*/0, nullptr, nullptr, timer, t,
                       /*n_spmv=*/-1, /*use_clean=*/f_cache);
    }
    skip_converged_slots_kernel<cuda_real_type><<<(n_cur + BS - 1) / BS, BS, 0, cs>>>(
        d_skip, d_check, d_res, static_cast<double>(tol_), n_cur);
    buf.d_skip_step = d_skip;
    return true;
}

// =============================================================================
// _evict — everything done to a finished slot, in this order: its masked
// buses' voltages to NaN (in place: the slot must be reloaded before it
// iterates again), the fused limit / physical checks on its converged state,
// the store of its V and its branch flows. Over the first n_slots slots, each
// written at its original row (d_slot_active / c_start as in _residual_pass);
// d_residuals must already hold the rows' residuals (the checks read it).
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::_evict(const NrIterBuffers& buf, int n_slots, int c_start,
                                        const int* d_slot_active,
                                        CudaTimer& timer, BatchTimings& t)
{
    const int n_bus = base.n_bus;
    const int nnz_Y = base.nnz_Y;
    const int* d_result_map = source_.d_result_map();

    timer.start();
    if (n_slots > 0) {
        // handle_disconnected_grid: report the frozen (masked) buses' voltages as
        // NaN before the result store (no-op when the mode is off).
        nr_mask_v_nan(buf, n_bus, cs, d_slot_active);
    }
    t.t_store_V += timer.stop_ms();

    // compute_limit_violations: fused per-contingency voltage/current/
    // divergence check, reading d_V_batch (chunk-local, post mask-NaN)
    // directly -- never touches d_V_results or any O(n_slots*n_branches)
    // buffer. d_residuals already holds this chunk's just-written residuals
    // (step ④ above). No-op (skipped entirely) unless set_violation_limits()
    // was called -- timed separately into t_violation_check so it isn't
    // folded into t_store_V's "D→D copy" cost.
    if (n_slots > 0 && _fused_violations_enabled) {
        timer.start();
        const TrippedBranchTable trip = source_.tripped_branch_table();
        // the transformers the outer loops handle: their block is the slot's own
        const bool bc_branches = outer_hook_ != nullptr && base.n_bc > 0 && d_slot_active != nullptr;
        if (bc_branches && d_branch_bc_.size() != static_cast<size_t>(n_branches_)) {
            std::vector<int> map(static_cast<size_t>(n_branches_), -1);
            for (int e = 0; e < base.n_bc; ++e) {
                const int l = base.bc_n_lines + base.h_bc_trafo[static_cast<size_t>(e)];
                if (l >= 0 && l < n_branches_) map[static_cast<size_t>(l)] = e;
            }
            d_branch_bc_.assign(map.begin(), map.end());
        }
        const size_t n_scratch = static_cast<size_t>(n_slots)
                               * static_cast<size_t>(N_OPERATIONAL_VIOLATION_GROUPS * violation_capacity_);
        if (d_viol_scratch_key_.size() < n_scratch) {
            d_viol_scratch_real_.resize(3 * n_scratch);
            d_viol_scratch_key_.resize(n_scratch);
        }
        // one block per slot (see violation_kernels.cuh)
        check_limit_violations_kernel<<<n_slots, VIOL_BLOCK, 0, cs>>>(
            thrust::raw_pointer_cast(d_V_batch.data()),
            thrust::raw_pointer_cast(d_residuals.data()),
            violation_tol_,
            violation_rel_tol_,
            thrust::raw_pointer_cast(d_bus_vn_kv.data()),
            thrust::raw_pointer_cast(d_bus_vmin_kv.data()),
            thrust::raw_pointer_cast(d_bus_vmax_kv.data()),
            thrust::raw_pointer_cast(d_branch_from.data()),
            thrust::raw_pointer_cast(d_branch_to.data()),
            thrust::raw_pointer_cast(d_yff_eff.data()),
            thrust::raw_pointer_cast(d_yft_eff.data()),
            thrust::raw_pointer_cast(d_ytf_eff.data()),
            thrust::raw_pointer_cast(d_ytt_eff.data()),
            thrust::raw_pointer_cast(d_base_current_A.data()),
            thrust::raw_pointer_cast(d_base_current_ex_A.data()),
            thrust::raw_pointer_cast(d_branch_limit_a1_ka.data()),
            thrust::raw_pointer_cast(d_branch_limit_a2_ka.data()),
            trip,
            n_bus, n_branches_, n_lines_,
            c_start, n_slots, violation_capacity_,
            d_result_map, d_slot_active,
            thrust::raw_pointer_cast(d_viol_element_type.data()),
            thrust::raw_pointer_cast(d_viol_element_id.data()),
            thrust::raw_pointer_cast(d_viol_side.data()),
            thrust::raw_pointer_cast(d_viol_type.data()),
            thrust::raw_pointer_cast(d_viol_value.data()),
            thrust::raw_pointer_cast(d_viol_limit.data()),
            thrust::raw_pointer_cast(d_violation_count.data()),
            thrust::raw_pointer_cast(d_violation_truncated.data()),
            thrust::raw_pointer_cast(d_violation_count_low_voltage.data()),
            thrust::raw_pointer_cast(d_violation_count_high_voltage.data()),
            thrust::raw_pointer_cast(d_violation_count_current.data()),
            thrust::raw_pointer_cast(d_viol_scratch_real_.data()),
            thrust::raw_pointer_cast(d_viol_scratch_key_.data()),
            bc_branches ? thrust::raw_pointer_cast(d_branch_bc_.data()) : nullptr,
            bc_branches ? thrust::raw_pointer_cast(d_bc_applied_.data()) : nullptr,
            base.n_bc,
            n_snap_ > 1 || snap_branch_stride_ > 0 ? buf.d_slot_snap : nullptr,
            snap_bus_stride_, snap_branch_stride_);
        CHK_CUDA_BPF(cudaGetLastError());
        t.t_violation_check += timer.stop_ms();
    }

    // compute_physical_violations: the per-bus reactive-capability check on the
    // converged, post mask-NaN chunk voltages, this chunk's patched Ybus values
    // and its Sbus (shared or per slot, see sbus_stride). Launched whenever the
    // check is on -- even with an empty plan -- so every simulated row gets a
    // count (0), distinct from the -1 "never simulated" sentinel.
    if (n_slots > 0 && _bus_q_enabled) {
        timer.start();
        check_bus_q_violations_kernel<<<(n_slots + BS - 1) / BS, BS, 0, cs>>>(
            thrust::raw_pointer_cast(d_V_batch.data()),
            thrust::raw_pointer_cast(d_Ybus_values_batch.data()),
            thrust::raw_pointer_cast(base.d_Ybus_outer.data()),
            thrust::raw_pointer_cast(base.d_Ybus_inner.data()),
            buf.d_Sbus, buf.sbus_stride,
            thrust::raw_pointer_cast(d_residuals.data()), bus_q_residual_tol_,
            bus_q_n_check_,
            thrust::raw_pointer_cast(d_bq_bus_solver.data()),
            thrust::raw_pointer_cast(d_bq_qmin_fixed.data()),
            thrust::raw_pointer_cast(d_bq_qmax_fixed.data()),
            thrust::raw_pointer_cast(d_bq_n_fixed.data()),
            thrust::raw_pointer_cast(d_bq_bmin_sum.data()),
            thrust::raw_pointer_cast(d_bq_bmax_sum.data()),
            thrust::raw_pointer_cast(d_bq_gen_start.data()),
            thrust::raw_pointer_cast(d_bq_gen_id.data()),
            thrust::raw_pointer_cast(d_bq_gen_qmin.data()),
            thrust::raw_pointer_cast(d_bq_gen_qmax.data()),
            d_bq_gen_off_, bus_q_n_gen_,
            has_bus_q_row_skip() ? thrust::raw_pointer_cast(d_bq_row_skip.data()) : nullptr,
            bus_q_skip_stride_,
            bus_q_sn_mva_, bus_q_tol_mvar_,
            n_bus, nnz_Y,
            c_start, n_slots, bus_q_capacity_,
            d_result_map, d_slot_active,
            thrust::raw_pointer_cast(d_bq_out_bus_id.data()),
            thrust::raw_pointer_cast(d_bq_out_type.data()),
            thrust::raw_pointer_cast(d_bq_out_value.data()),
            thrust::raw_pointer_cast(d_bq_out_limit.data()),
            thrust::raw_pointer_cast(d_bq_count.data()),
            thrust::raw_pointer_cast(d_bq_truncated.data()));
        CHK_CUDA_BPF(cudaGetLastError());
        t.t_bus_q_check += timer.stop_ms();
    }

    // compute_physical_violations: droop P-saturation check on the same voltages
    // (the per-line data is the base state's own, shared across slots).
    if (n_slots > 0 && _hvdc_p_enabled) {
        timer.start();
        check_hvdc_p_violations_kernel<<<(n_slots + BS - 1) / BS, BS, 0, cs>>>(
            thrust::raw_pointer_cast(d_V_batch.data()),
            thrust::raw_pointer_cast(d_residuals.data()), hvdc_p_residual_tol_,
            base.n_hvdc,
            thrust::raw_pointer_cast(base.d_hvdc_bus1.data()),
            thrust::raw_pointer_cast(base.d_hvdc_bus2.data()),
            thrust::raw_pointer_cast(base.d_hvdc_status.data()),
            thrust::raw_pointer_cast(base.d_hvdc_p0.data()),
            thrust::raw_pointer_cast(base.d_hvdc_k.data()),
            thrust::raw_pointer_cast(base.d_hvdc_lf1.data()),
            thrust::raw_pointer_cast(base.d_hvdc_lf2.data()),
            thrust::raw_pointer_cast(base.d_hvdc_r.data()),
            thrust::raw_pointer_cast(base.d_hvdc_pmax12.data()),
            thrust::raw_pointer_cast(base.d_hvdc_pmax21.data()),
            thrust::raw_pointer_cast(base.d_hvdc_id.data()),
            base.n_hvdc_frz,
            thrust::raw_pointer_cast(base.d_hvdc_frz_bus1.data()),
            thrust::raw_pointer_cast(base.d_hvdc_frz_bus2.data()),
            thrust::raw_pointer_cast(base.d_hvdc_frz_dir.data()),
            thrust::raw_pointer_cast(base.d_hvdc_frz_id.data()),
            thrust::raw_pointer_cast(base.d_hvdc_frz_p0.data()),
            thrust::raw_pointer_cast(base.d_hvdc_frz_k.data()),
            thrust::raw_pointer_cast(base.d_hvdc_frz_limit.data()),
            hvdc_p_sn_mva_, hvdc_p_tol_pu_,
            n_bus,
            c_start, n_slots, hvdc_p_capacity_,
            d_result_map, d_slot_active,
            thrust::raw_pointer_cast(d_hp_out_hvdc_id.data()),
            thrust::raw_pointer_cast(d_hp_out_side.data()),
            thrust::raw_pointer_cast(d_hp_out_type.data()),
            thrust::raw_pointer_cast(d_hp_out_value.data()),
            thrust::raw_pointer_cast(d_hp_out_limit.data()),
            thrust::raw_pointer_cast(d_hp_count.data()),
            thrust::raw_pointer_cast(d_hp_truncated.data()));
        CHK_CUDA_BPF(cudaGetLastError());
        t.t_hvdc_p_check += timer.stop_ms();
    }

    // compute_physical_violations: the per-machine active power of the
    // distributed slack (generators and storage units), on the same voltages,
    // this chunk's patched Ybus values and its Sbus.
    if (n_slots > 0 && _gen_p_enabled) {
        timer.start();
        check_gen_p_violations_kernel<<<(n_slots + BS - 1) / BS, BS, 0, cs>>>(
            thrust::raw_pointer_cast(d_V_batch.data()),
            thrust::raw_pointer_cast(d_Ybus_values_batch.data()),
            thrust::raw_pointer_cast(base.d_Ybus_outer.data()),
            thrust::raw_pointer_cast(base.d_Ybus_inner.data()),
            buf.d_Sbus, buf.sbus_stride,
            thrust::raw_pointer_cast(d_residuals.data()), gen_p_residual_tol_,
            base.n_hvdc,
            thrust::raw_pointer_cast(base.d_hvdc_bus1.data()),
            thrust::raw_pointer_cast(base.d_hvdc_bus2.data()),
            thrust::raw_pointer_cast(base.d_hvdc_status.data()),
            thrust::raw_pointer_cast(base.d_hvdc_p0.data()),
            thrust::raw_pointer_cast(base.d_hvdc_k.data()),
            thrust::raw_pointer_cast(base.d_hvdc_lf1.data()),
            thrust::raw_pointer_cast(base.d_hvdc_lf2.data()),
            thrust::raw_pointer_cast(base.d_hvdc_r.data()),
            thrust::raw_pointer_cast(base.d_hvdc_pmax12.data()),
            thrust::raw_pointer_cast(base.d_hvdc_pmax21.data()),
            gen_p_n_entries_,
            thrust::raw_pointer_cast(d_gp_el_type.data()),
            thrust::raw_pointer_cast(d_gp_el_id.data()),
            thrust::raw_pointer_cast(d_gp_bus_solver.data()),
            thrust::raw_pointer_cast(d_gp_bus_slot.data()),
            thrust::raw_pointer_cast(d_gp_weight.data()),
            thrust::raw_pointer_cast(d_gp_min_p.data()),
            thrust::raw_pointer_cast(d_gp_max_p.data()),
            thrust::raw_pointer_cast(d_gp_target_base.data()),
            gen_p_n_part_bus_,
            thrust::raw_pointer_cast(d_gp_part_bus.data()),
            thrust::raw_pointer_cast(d_gp_part_start.data()),
            thrust::raw_pointer_cast(d_gp_part_el_type.data()),
            thrust::raw_pointer_cast(d_gp_part_el_id.data()),
            thrust::raw_pointer_cast(d_gp_part_weight.data()),
            d_gp_gen_off_, gen_p_n_gen_,
            has_gen_p_targets() ? thrust::raw_pointer_cast(d_gp_targets.data()) : nullptr,
            gen_p_target_stride_,
            gen_p_ns_gen_ > 0 ? thrust::raw_pointer_cast(d_gp_no_share_gen.data()) : nullptr,
            gen_p_ns_gen_,
            gen_p_ns_sto_ > 0 ? thrust::raw_pointer_cast(d_gp_no_share_sto.data()) : nullptr,
            gen_p_ns_sto_,
            gen_p_rw_gen_n_ > 0 ? thrust::raw_pointer_cast(d_gp_rw_gen_col.data()) : nullptr, gen_p_rw_gen_n_,
            gen_p_rw_gen_n_ > 0 ? thrust::raw_pointer_cast(d_gp_rw_gen.data()) : nullptr, gen_p_rw_gen_stride_,
            gen_p_rw_sto_n_ > 0 ? thrust::raw_pointer_cast(d_gp_rw_sto_col.data()) : nullptr, gen_p_rw_sto_n_,
            gen_p_rw_sto_n_ > 0 ? thrust::raw_pointer_cast(d_gp_rw_sto.data()) : nullptr, gen_p_rw_sto_stride_,
            gen_p_sn_mva_, gen_p_tol_mw_,
            n_bus, nnz_Y,
            c_start, n_slots, gen_p_capacity_,
            d_result_map, d_slot_active,
            thrust::raw_pointer_cast(d_gp_out_element_type.data()),
            thrust::raw_pointer_cast(d_gp_out_element_id.data()),
            thrust::raw_pointer_cast(d_gp_out_type.data()),
            thrust::raw_pointer_cast(d_gp_out_value.data()),
            thrust::raw_pointer_cast(d_gp_out_limit.data()),
            thrust::raw_pointer_cast(d_gp_count.data()),
            thrust::raw_pointer_cast(d_gp_truncated.data()));
        CHK_CUDA_BPF(cudaGetLastError());
        t.t_gen_p_check += timer.stop_ms();
    }

    // compute_physical_violations: the PQ -> PV release of the generators the
    // caller flagged as pinned at a reactive limit, on the same voltages.
    if (n_slots > 0 && _gen_pv_release_enabled) {
        timer.start();
        check_gen_pv_release_violations_kernel<<<(n_slots + BS - 1) / BS, BS, 0, cs>>>(
            thrust::raw_pointer_cast(d_V_batch.data()),
            thrust::raw_pointer_cast(d_residuals.data()), gen_pv_release_residual_tol_,
            gen_pv_release_n_entries_,
            thrust::raw_pointer_cast(d_gr_gen_id.data()),
            thrust::raw_pointer_cast(d_gr_reg_bus.data()),
            thrust::raw_pointer_cast(d_gr_gen_bus.data()),
            thrust::raw_pointer_cast(d_gr_at_min.data()),
            thrust::raw_pointer_cast(d_gr_target_base.data()),
            thrust::raw_pointer_cast(d_gr_vn_kv.data()),
            d_gr_el_type.empty() ? nullptr : thrust::raw_pointer_cast(d_gr_el_type.data()),
            d_gr_standby.empty() ? nullptr : thrust::raw_pointer_cast(d_gr_standby.data()),
            d_gr_side.empty() ? nullptr : thrust::raw_pointer_cast(d_gr_side.data()),
            d_gr_gen_off_, gen_pv_release_n_gen_,
            has_gen_pv_release_targets() ? thrust::raw_pointer_cast(d_gr_targets.data()) : nullptr,
            gen_pv_release_target_stride_,
            has_gen_pv_release_row_skip() ? thrust::raw_pointer_cast(d_gr_row_skip.data()) : nullptr,
            gen_pv_release_skip_stride_,
            gen_pv_release_tol_vm_pu_,
            n_bus,
            c_start, n_slots, gen_pv_release_capacity_,
            d_result_map, d_slot_active,
            thrust::raw_pointer_cast(d_gr_out_gen_id.data()),
            thrust::raw_pointer_cast(d_gr_out_type.data()),
            thrust::raw_pointer_cast(d_gr_out_el_type.data()),
            thrust::raw_pointer_cast(d_gr_out_side.data()),
            thrust::raw_pointer_cast(d_gr_out_value.data()),
            thrust::raw_pointer_cast(d_gr_out_limit.data()),
            thrust::raw_pointer_cast(d_gr_count.data()),
            thrust::raw_pointer_cast(d_gr_truncated.data()));
        CHK_CUDA_BPF(cudaGetLastError());
        t.t_gen_pv_release_check += timer.stop_ms();
    }

    timer.start();
    if (n_slots > 0) {
        if (d_result_map || d_slot_active) {
            scatter_V_results_kernel<<<nr_grid_size((long long)n_slots * n_bus, BS), BS, 0, cs>>>(
                thrust::raw_pointer_cast(d_V_results.data()),
                thrust::raw_pointer_cast(d_V_batch.data()),
                d_result_map, c_start, n_bus, n_slots, d_slot_active);
            CHK_CUDA_BPF(cudaGetLastError());
        } else {
            CHK_CUDA_BPF(cudaMemcpyAsync(
                thrust::raw_pointer_cast(d_V_results.data())
                    + static_cast<ptrdiff_t>(c_start) * n_bus,
                thrust::raw_pointer_cast(d_V_batch.data()),
                static_cast<size_t>(n_slots) * n_bus * sizeof(cudaComplexType),
                cudaMemcpyDeviceToDevice, cs));
        }
    }
    t.t_store_V += timer.stop_ms();

    // -------------------------------------------------------------------------
    // ⑥  Optional branch-flow computation
    // -------------------------------------------------------------------------
    if (_has_branch_data && n_slots > 0) {
        timer.start();
        compute_branch_flows_kernel<<<nr_grid_size((long long)n_slots * n_branches_, BS), BS, 0, cs>>>(
            thrust::raw_pointer_cast(d_V_batch.data()),
            thrust::raw_pointer_cast(d_branch_from.data()),
            thrust::raw_pointer_cast(d_branch_to.data()),
            thrust::raw_pointer_cast(d_yff_eff.data()),
            thrust::raw_pointer_cast(d_yft_eff.data()),
            thrust::raw_pointer_cast(d_ytf_eff.data()),
            thrust::raw_pointer_cast(d_ytt_eff.data()),
            thrust::raw_pointer_cast(d_base_current_A.data()),
            thrust::raw_pointer_cast(d_base_current_ex_A.data()),
            thrust::raw_pointer_cast(d_or_amps_results.data()),
            thrust::raw_pointer_cast(d_ex_amps_results.data()),
            n_bus, n_branches_, c_start, n_slots, d_result_map, d_slot_active);
        CHK_CUDA_BPF(cudaGetLastError());
        t.t_flow_computation += timer.stop_ms();
    }
}

// =============================================================================
// _build_spmv — the block-diagonal Ybus·V SpMV over the first n_slots slots
// into `sp`: its handle is created once (bound to cs), its descriptors are
// replaced. A prefix of the block-diagonal skeleton is a valid CSR as is, so
// the continuous tail's SpMV is this one over its first slots.
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::_build_spmv(CuSpMV& sp, int n_slots)
{
    if (sp.handle == nullptr) {
        CHK_CSP_BPF(cusparseCreate(&sp.handle));
        CHK_CSP_BPF(cusparseSetPointerMode(sp.handle, CUSPARSE_POINTER_MODE_HOST));
        CHK_CSP_BPF(cusparseSetStream(sp.handle, cs));
    }
    if (sp.vec_y) { cusparseDestroyDnVec(sp.vec_y);  sp.vec_y = nullptr; }
    if (sp.vec_x) { cusparseDestroyDnVec(sp.vec_x);  sp.vec_x = nullptr; }
    if (sp.mat)   { cusparseDestroySpMat(sp.mat);    sp.mat   = nullptr; }

    const int bd_rows = n_slots * base.n_bus;
    const int bd_nnz  = n_slots * base.nnz_Y;
    CHK_CSP_BPF(cusparseCreateConstCsr(
        &sp.mat,
        bd_rows, bd_rows, bd_nnz,
        thrust::raw_pointer_cast(d_Ybus_batch_outer.data()),
        thrust::raw_pointer_cast(d_Ybus_batch_inner.data()),
        thrust::raw_pointer_cast(d_Ybus_values_batch.data()),
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_BASE_ZERO, CUDA_C_TYPE));
    CHK_CSP_BPF(cusparseCreateConstDnVec(
        &sp.vec_x, bd_rows, thrust::raw_pointer_cast(d_V_batch.data()), CUDA_C_TYPE));
    CHK_CSP_BPF(cusparseCreateDnVec(
        &sp.vec_y, bd_rows, thrust::raw_pointer_cast(d_Ibus_batch.data()), CUDA_C_TYPE));

    size_t need = 0;
    CHK_CSP_BPF(cusparseSpMV_bufferSize(
        sp.handle,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &h_cplx_one, sp.mat, sp.vec_x,
        &h_cplx_zero, sp.vec_y,
        CUDA_C_TYPE, CUSPARSE_SPMV_ALG_DEFAULT,
        &need));
    if (need > sp.buf.size) {
        if (sp.buf.ptr) CHK_CUDA_BPF(cudaFree(sp.buf.ptr));
        sp.buf.ptr  = nullptr;
        sp.buf.size = 0;
        CHK_CUDA_BPF(cudaMalloc(&sp.buf.ptr, need));
        sp.buf.size = need;
    }
}

// =============================================================================
// _tail_solve — the continuous tail's linear solve over its first n_slots
// slots. cuDSS: n_slots / group_size groups on the handle analysed for
// group_size matrices (built on first use, rebuilt when the group size
// changed), on the driver's own J / F / dx buffers and with the forward's
// cuDSS configuration. The own LU builds nothing: the forward's solver runs on
// its first n_slots matrices (TailSolve::prefix, one "group" of n_slots).
// =============================================================================
template <typename BatchSource>
TailSolve BatchPfDriver<BatchSource>::_tail_solve(const TailPlan& plan, int n_slots)
{
    if (plan.prefix) {
        TailSolve ts;
        ts.solver   = &linear_solver_;
        ts.G        = 1;
        ts.n_groups = n_slots;
        ts.dim_J    = base.dim_J;
        ts.nnz_J    = base.nnz_J;
        ts.prefix   = true;
        return ts;
    }
    const int G = plan.step;
    if (!tail_solver_ || tail_solver_G_ != G) {
        tail_solver_.reset();
        tail_solver_ = std::make_unique<CudssBatchSolver>();
        tail_solver_->initialize(
            G, base.dim_J, base.nnz_J,
            thrust::raw_pointer_cast(base.d_J_outer.data()),
            thrust::raw_pointer_cast(base.d_J_inner.data()),
            thrust::raw_pointer_cast(d_J_values_batch.data()),
            thrust::raw_pointer_cast(d_F_batch.data()),
            thrust::raw_pointer_cast(d_dx_batch.data()),
            cs, reordering_alg_, matching_alg_, pivot_epsilon_alg_, ir_n_steps_,
            _solver_perm(), linear_solver_kind_, &own_lu_cfg_, &diag_cfg_);
        tail_solver_G_ = G;
    }
    TailSolve ts;
    ts.solver   = tail_solver_.get();
    ts.G        = G;
    ts.n_groups = n_slots / G;
    ts.dim_J    = base.dim_J;
    ts.nnz_J    = base.nnz_J;
    return ts;
}

// =============================================================================
// _compact_tail — every live row of a slot in [n_keep, n_cur) moves into a
// phantom slot below n_keep (n_keep >= the live rows: there are enough), so
// the rounds can run on the first n_keep slots. What moves is everything a
// row's next iterations read or carry that lives per slot: V, its Ybus (the
// contingency patches and the outer loops' tap / shunt stamps, with what they
// record as stamped), slack_absorbed, the controllers' Q, the source's
// per-slot rows (Sbus with its corrections, slack weights, v_set), the outer
// controls (device and host mirrors, BranchControl / ShuntControl state) and
// the outer model's slot; the host's iteration counter and slot table. J, F,
// dx and Ibus are rebuilt every iteration. The vacated slot keeps a copy of
// the row (a valid, finite system: it is never reloaded, never iterated
// again) and becomes a phantom. The mask streams follow the new slot table at
// the next _bound_nr_buffers. A NEW per-slot buffer must be added here.
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::_compact_tail(int n_keep, int n_cur, std::vector<int>& iters,
                                               BatchTimings& t)
{
    const int S = batch_size_;
    int* slot_row = h_slot_row();
    int* from = h_move_.ptr;
    int* to   = h_move_.ptr + S;
    int n = 0;
    for (int s = n_keep, p = 0; s < n_cur; ++s) {
        if (slot_row[s] < 0) continue;
        while (slot_row[p] >= 0) ++p;
        from[n] = s;
        to[n]   = p++;
        ++n;
    }
    if (n == 0) return;

    _wait_sched_upload();   // the slot table is rewritten below
    for (int i = 0; i < n; ++i) {
        slot_row[to[i]]   = slot_row[from[i]];
        slot_row[from[i]] = -1;
        iters[static_cast<size_t>(to[i])]   = iters[static_cast<size_t>(from[i])];
        iters[static_cast<size_t>(from[i])] = 0;
    }
    int* d_from = thrust::raw_pointer_cast(d_move_.data());
    int* d_to   = d_from + S;
    CHK_CUDA_BPF(cudaMemcpyAsync(d_from, from, static_cast<size_t>(n) * sizeof(int),
                                 cudaMemcpyHostToDevice, cs));
    CHK_CUDA_BPF(cudaMemcpyAsync(d_to, to, static_cast<size_t>(n) * sizeof(int),
                                 cudaMemcpyHostToDevice, cs));
    SlotMoveView M;
    M.n = n; M.d_from = d_from; M.d_to = d_to; M.h_from = from; M.h_to = to;

    auto raw = [](auto& v) { return thrust::raw_pointer_cast(v.data()); };
    launch_move_slot_rows(raw(d_V_batch), base.n_bus, M, cs);
    launch_move_slot_rows(raw(d_Ybus_values_batch), base.nnz_Y, M, cs);
    if (!d_slack_absorbed_batch.empty()) launch_move_slot_rows(raw(d_slack_absorbed_batch), 1, M, cs);
    if (!d_vc_q_batch.empty())           launch_move_slot_rows(raw(d_vc_q_batch), base.n_vc_ctrl, M, cs);
    source_.move_slots(M, base.n_bus, cs);

    if (outer_hook_ != nullptr && oc_stride_ > 0) {
        const outer::Layout& Lo = outer_hook_->layout();
        const int n_pin = static_cast<int>(Lo.pin_bus.size());
        // the host mirrors with the device arrays: _oc_write_controls only uploads the
        // slots it is given, and relies on the two agreeing everywhere else
        auto move_host = [&](auto& h, int w) {
            if (w <= 0) return;
            for (int i = 0; i < n; ++i)
                std::copy_n(h.begin() + static_cast<ptrdiff_t>(from[i]) * w, w,
                            h.begin() + static_cast<ptrdiff_t>(to[i]) * w);
        };
        move_host(h_oc_pin_, n_pin);
        move_host(h_oc_held_q_, Lo.n_ctrl);
        move_host(h_oc_plan_held_, Lo.n_ctrl);
        move_host(h_oc_vset_, Lo.n_grp);
        move_host(h_oc_hvdc_, Lo.n_hvdc);
        const int n_sw = static_cast<int>(Lo.slack_bus.size());
        move_host(h_oc_slack_w_, n_sw);
        if (n_sw > 0)      launch_move_slot_rows(raw(d_oc_slack_w_), n_sw, M, cs);
        if (n_pin > 0)     launch_move_slot_rows(raw(d_oc_pin_), n_pin, M, cs);
        if (Lo.n_ctrl > 0) {
            launch_move_slot_rows(raw(d_oc_held_q_), Lo.n_ctrl, M, cs);
            launch_move_slot_rows(raw(d_oc_plan_held_), Lo.n_ctrl, M, cs);
        }
        if (Lo.n_grp > 0)  launch_move_slot_rows(raw(d_oc_vset_), Lo.n_grp, M, cs);
        if (Lo.n_hvdc > 0) launch_move_slot_rows(raw(d_oc_hvdc_), Lo.n_hvdc, M, cs);
        if (base.n_bc > 0) {
            const int w = base.n_bc;
            launch_move_slot_rows(raw(d_bc_a_), w, M, cs);
            launch_move_slot_rows(raw(d_bc_rho_), w, M, cs);
            launch_move_slot_rows(raw(d_bc_a_target_), w, M, cs);
            launch_move_slot_rows(raw(d_bc_a_tap_), w, M, cs);
            launch_move_slot_rows(raw(d_bc_rho_tap_), w, M, cs);
            launch_move_slot_rows(raw(d_bc_rho_target_), w, M, cs);
            launch_move_slot_rows(raw(d_bc_tap_), 4 * w, M, cs);
            launch_move_slot_rows(raw(d_bc_applied_), 4 * w, M, cs);
            launch_move_slot_rows(raw(d_bc_on_), w, M, cs);
            launch_move_slot_rows(raw(d_bc_out_), w, M, cs);
            launch_move_slot_rows(raw(d_bc_ron_), w, M, cs);
        }
        if (base.n_sc > 0) {
            const int w = base.n_sc;
            launch_move_slot_rows(raw(d_sc_b_), w, M, cs);
            launch_move_slot_rows(raw(d_sc_b_applied_), w, M, cs);
            launch_move_slot_rows(raw(d_sc_b_target_), w, M, cs);
            launch_move_slot_rows(raw(d_sc_on_), w, M, cs);
        }
        if (auto* dev = dynamic_cast<outer::DeviceOuterHook*>(outer_hook_))   // one launch per pool
            dev->move_slots(M.n, M.d_from, M.d_to, M.h_from, M.h_to);
        else
            for (int i = 0; i < n; ++i) outer_hook_->move(from[i], to[i]);
    }
    CHK_CUDA_BPF(cudaGetLastError());
    _upload_sched();   // the new slot table
    t.n_slot_moves += n;
}

// =============================================================================
// The outer-loop adjoint store (keep_outer_adjoint_): each active row's last
// per-slot state, saved when it leaves its slot, put back by the adjoint.
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::_oa_alloc()
{
    const outer::Layout& Lo = outer_hook_->layout();
    const size_t n = static_cast<size_t>(std::max(n_active_, 1));
    auto sized = [n](auto& v, int w) { v.resize(n * static_cast<size_t>(std::max(w, 1))); };
    sized(oa_.pin, static_cast<int>(Lo.pin_bus.size()));
    sized(oa_.held_q, Lo.n_ctrl);
    sized(oa_.plan_held, Lo.n_ctrl);
    sized(oa_.vset, Lo.n_grp);
    sized(oa_.hvdc, Lo.n_hvdc);
    sized(oa_.slack_w, static_cast<int>(Lo.slack_bus.size()));
    sized(oa_.bc_a, base.n_bc);
    sized(oa_.bc_rho, base.n_bc);
    sized(oa_.bc_applied, 4 * base.n_bc);
    sized(oa_.bc_on, base.n_bc);
    sized(oa_.bc_ron, base.n_bc);
    sized(oa_.bc_out, base.n_bc);
    sized(oa_.sc_b, base.n_sc);
    sized(oa_.sc_b_applied, base.n_sc);
    sized(oa_.sc_on, base.n_sc);
}

template <typename BatchSource>
void BatchPfDriver<BatchSource>::_oa_save(const int* d_evict, int n_slots)
{
    const outer::Layout& Lo = outer_hook_->layout();
    auto raw = [](auto& v) { return thrust::raw_pointer_cast(v.data()); };
    auto save = [&](auto& store, auto& slots, int w) {
        if (w > 0) launch_scatter_slots_to_rows(raw(store), raw(slots), d_evict, n_slots, w, cs);
    };
    save(oa_.pin, d_oc_pin_, static_cast<int>(Lo.pin_bus.size()));
    save(oa_.held_q, d_oc_held_q_, Lo.n_ctrl);
    save(oa_.plan_held, d_oc_plan_held_, Lo.n_ctrl);
    save(oa_.vset, d_oc_vset_, Lo.n_grp);
    save(oa_.hvdc, d_oc_hvdc_, Lo.n_hvdc);
    save(oa_.slack_w, d_oc_slack_w_, static_cast<int>(Lo.slack_bus.size()));
    if (base.n_bc > 0) {
        save(oa_.bc_a, d_bc_a_, base.n_bc);
        save(oa_.bc_rho, d_bc_rho_, base.n_bc);
        save(oa_.bc_applied, d_bc_applied_, 4 * base.n_bc);
        save(oa_.bc_on, d_bc_on_, base.n_bc);
        save(oa_.bc_ron, d_bc_ron_, base.n_bc);
        save(oa_.bc_out, d_bc_out_, base.n_bc);
    }
    if (base.n_sc > 0) {
        save(oa_.sc_b, d_sc_b_, base.n_sc);
        save(oa_.sc_b_applied, d_sc_b_applied_, base.n_sc);
        save(oa_.sc_on, d_sc_on_, base.n_sc);
    }
    CHK_CUDA_BPF(cudaGetLastError());
}

template <typename BatchSource>
void BatchPfDriver<BatchSource>::_oa_load(const SlotLoadView& L)
{
    const outer::Layout& Lo = outer_hook_->layout();
    auto raw = [](auto& v) { return thrust::raw_pointer_cast(v.data()); };
    auto load = [&](auto& slots, auto& store, int w) {
        using T = typename std::remove_reference<decltype(slots)>::type::value_type;
        if (w > 0) launch_gather_rows_to_slots<T>(raw(slots), raw(store), nullptr, L, w, cs);
    };
    // the device arrays now hold the rows' saved state, not the host mirrors'
    oc_mirrors_on_device_ = false;
    load(d_oc_pin_, oa_.pin, static_cast<int>(Lo.pin_bus.size()));
    load(d_oc_held_q_, oa_.held_q, Lo.n_ctrl);
    load(d_oc_plan_held_, oa_.plan_held, Lo.n_ctrl);
    load(d_oc_vset_, oa_.vset, Lo.n_grp);
    load(d_oc_hvdc_, oa_.hvdc, Lo.n_hvdc);
    load(d_oc_slack_w_, oa_.slack_w, static_cast<int>(Lo.slack_bus.size()));
    if (base.n_bc > 0) {
        load(d_bc_a_, oa_.bc_a, base.n_bc);
        load(d_bc_rho_, oa_.bc_rho, base.n_bc);
        load(d_bc_applied_, oa_.bc_applied, 4 * base.n_bc);
        load(d_bc_on_, oa_.bc_on, base.n_bc);
        load(d_bc_ron_, oa_.bc_ron, base.n_bc);
        load(d_bc_out_, oa_.bc_out, base.n_bc);
        // the slots' Ybus, reloaded with the container's blocks: the blocks the rows stamped
        bc_stamp_applied_kernel<<<nr_grid_size(static_cast<long long>(L.n_real), BS), BS, 0, cs>>>(
            thrust::raw_pointer_cast(d_Ybus_values_batch.data()), base.bc_static(), _bc_slots(),
            base.nnz_Y, L.n_real);
    }
    if (base.n_sc > 0) {
        load(d_sc_b_, oa_.sc_b, base.n_sc);
        load(d_sc_b_applied_, oa_.sc_b_applied, base.n_sc);
        load(d_sc_on_, oa_.sc_on, base.n_sc);
        sc_stamp_applied_kernel<<<nr_grid_size(static_cast<long long>(L.n_real) * base.n_sc, BS), BS, 0, cs>>>(
            thrust::raw_pointer_cast(d_Ybus_values_batch.data()), base.sc_static(), _sc_slots(),
            base.nnz_Y, L.n_real);
    }
    CHK_CUDA_BPF(cudaGetLastError());
}

// =============================================================================
// _solve_continuous — the continuous schedule (docs/dev_notes/
// continuous_batching.md). S = batch_size_ slots, filled from the queue of
// active rows in order; every round runs k = nb_iter_per_round_ Newton
// iterations on all of them, then one residual pass and ONE D->H of the S
// residuals. On the host, each slot holding a row:
//     residual not finite -> DIVERGED, leaves
//     residual < tol_     -> CONVERGED, leaves
//     iterations >= nb_iter_ (the row's budget) -> MAX_ITER, leaves
//     otherwise stays, with its V and Newton state.
// A leaving row gets its residual, its NaN mask, its checks, its V and its
// flows written at its original row (_evict through the eviction map), and
// its slot is reloaded at once: with the next queued row, else with the base
// case (required: the slot holds the old row's NaN mask / divergent state) --
// unless the tail is about to overwrite it with a moved row or drop it from
// the rounds, in which case the slot is never read again as it stands.
// Rows are loaded in active order into the freed slots in increasing slot
// order, so a row's trajectory depends on that row alone. A loaded row always
// runs at least k iterations (it is first checked after its first round).
// The tail (tail_, PolicyRefactorEvery; contingency/tail_config.hpp): once the
// queue is empty and tail_slots gives a slot count n_cur below the current
// one -- cuDSS: whole groups of group_size slots, at most nb_groups of them;
// own LU: S - f, S - f - k, ... then 1 --, the live rows are moved into the
// first n_cur slots (_compact_tail) and every later round runs on those slots
// only (the Newton kernels, the prefix SpMV, the residual pass, the
// evictions), its linear solve on the group_size-matrix handle cycled over the
// groups (TailSolve) -- with the own LU, on the forward's solver restricted to
// its first n_cur matrices. n_cur only shrinks: the live rows only leave. A moved row's
// trajectory is its own up to rounding (another handle factorizes it; with
// the own LU, ~1e-14 on case118 from the prefix SpMV).
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::_solve_continuous(BatchTimings& t)
{
    const int S      = batch_size_;
    const int k      = nb_iter_per_round_;
    const int budget = nb_iter_;
    const int dim_J  = base.dim_J;
    const int nnz_Y  = base.nnz_Y;
    const int nnz_J  = base.nnz_J;
    const int* d_result_map = source_.d_result_map();
    outer::OuterHook* hook = outer_hook_;
    // outer_loops_backend='device': the batched entry points (docs/outer_loops_on_device.md, M3)
    outer::DeviceOuterHook* dev_hook = dynamic_cast<outer::DeviceOuterHook*>(hook);
    if (dev_hook != nullptr && !std::is_same<cuda_real_type, double>::value)
        throw std::runtime_error("outer_loops_backend='device' needs an FP64 build");
    if (dev_hook != nullptr) dev_hook->set_stream(static_cast<cudaStream_t>(cs));

    CudaTimer timer(cs);
    std::vector<int> iters(static_cast<size_t>(S), 0);
    int       q      = 0;     // next active row of the queue
    int       rounds = 0;
    long long useful = 0;     // row-iterations spent on real rows
    long long run    = 0;     // slot-iterations run (n_cur per round)

    // the tail: the slots the rounds run on (S, then tail_slots' counts), its solve
    const TailPlan tail_plan = make_tail_plan(tail_, linear_solver_.has_active_prefix(),
                                              std::holds_alternative<PolicyRefactorEvery>(policy_), S);
    tail_applied_ = TailApplied{};
    tail_applied_.valid   = true;
    tail_applied_.solver  = tail_plan.prefix ? "own_lu" : "cudss";
    tail_applied_.on      = tail_plan.on;
    tail_applied_.reason  = tail_plan.reason;
    tail_applied_.n_slots = S;
    if (tail_plan.prefix) {
        tail_applied_.decrease_start_free_slots = tail_.own_lu.decrease_start_free_slots;
        tail_applied_.decrease_step_size        = tail_.own_lu.decrease_step_size;
    } else {
        tail_applied_.group_size = tail_.cudss.group_size;
        tail_applied_.nb_groups  = tail_plan.nb_groups;
    }
    int       n_cur   = S;
    bool      in_tail = false;
    TailSolve tail;
    std::chrono::steady_clock::time_point t_tail_start;   // its first compaction
    spmv_live_ = nullptr;
    // F once per round (NrIterBuffers::d_F_raw): the slots whose F the residual
    // pass computed at their current state. Cleared for a slot loaded, re-solved
    // by the outer loops or moved by the tail between that pass and the next round.
    const bool f_cache = !d_F_raw_.empty();
    auto set_clean = [&](int from, int to, int v) {
        if (f_cache) std::fill(h_fclean_.ptr + from, h_fclean_.ptr + to, v);
    };
    auto bind_f_cache = [&](NrIterBuffers& b) {
        if (!f_cache) return;
        b.d_F_raw   = thrust::raw_pointer_cast(d_F_raw_.data());
        b.d_F_clean = thrust::raw_pointer_cast(d_fclean_.data());
    };
    set_clean(0, S, 0);
    // Once the queue is empty: shrink the rounds to the groups the live rows
    // fit in, when there are few enough of them and that is fewer slots.
    // (the groups to shrink to, 0 = no shrink)
    // the queue: the active rows in order, or the feed's (RowFeed)
    RowFeed* feed = row_feed_;
    auto next_row = [&]() { return feed != nullptr ? feed->next() : (q < n_active_ ? q++ : -1); };
    auto more_rows = [&]() { return feed != nullptr ? feed->more() : q < n_active_; };
    // (the slot count to shrink to, 0 = no shrink)
    auto tail_target = [&](int n_live) {
        if (more_rows()) return 0;
        return tail_slots(tail_plan, n_cur, n_live);
    };
    auto enter_tail = [&](int n_live) {
        const int n_new = tail_target(n_live);
        if (n_new == 0) return;
        const auto t_c0 = std::chrono::steady_clock::now();
        if (!in_tail) {
            t_tail_start = t_c0;
            tail_applied_.entered_slots = n_new;
            tail_applied_.entered_live  = n_live;
        }
        tail_applied_.last_slots = n_new;
        _compact_tail(n_new, n_cur, iters, t);
        set_clean(0, S, 0);   // rows moved: every slot's F is recomputed
        n_cur = n_new;
        if (!base.fused_F_ok) {   // the fused kernel takes its slot count as is
            if (!spmv_tail_) spmv_tail_ = std::make_unique<CuSpMV>();
            if (spmv_tail_n_ != n_cur) {
                _build_spmv(*spmv_tail_, n_cur);
                spmv_tail_n_ = n_cur;
            }
            spmv_live_ = spmv_tail_.get();
        }
        tail       = _tail_solve(tail_plan, n_cur);
        in_tail    = true;
        t.t_tail_compact += TimingEntry{0., ms_since(t_c0)};
    };

    oa_.ready = false;
    if (hook != nullptr) {
        g2g_nvtx::Range nv("oc_begin");
        const auto t_l0 = std::chrono::steady_clock::now();
        _oc_setup();
        if (keep_outer_adjoint_) _oa_alloc();
        hook->set_keep_adjoint(keep_outer_adjoint_);
        hook->begin(S, n_contingencies);
        hook->clear_unrealistic_voltages(n_contingencies);
        t.t_oc_load += TimingEntry{0., ms_since(t_l0)};
    }

    // One record per round, from the differences of the cumulative timers.
    t.round_records.clear();
    auto cumulative = [&]() {
        RoundRecord c;
        const TimingEntry nr = t.t_spmv + t.t_fill_F + t.t_fill_J + t.t_first_factorize
                               + t.t_refactorize + t.t_solve + t.t_update_V;
        c.t_newton_wall_ms = nr.wall_ms;
        c.t_newton_gpu_ms  = nr.gpu_ms;
        c.t_residual_ms    = t.t_residual.wall_ms;
        c.t_res_sync_ms    = t.t_sched_res_sync.wall_ms;
        c.t_gather_ms      = t.t_oc_gather.wall_ms;
        c.t_decide_ms      = t.t_oc_decide.wall_ms;
        c.t_load_ms        = t.t_oc_load.wall_ms;
        c.t_controls_ms    = t.t_oc_controls.wall_ms;
        c.t_compact_ms     = t.t_tail_compact.wall_ms;
        c.n_moves          = t.n_slot_moves;
        c.n_load_base      = static_cast<int>(t.n_base_loads);
        return c;
    };
    RoundRecord rec_prev = cumulative();
    auto t_round0 = std::chrono::steady_clock::now();
    int rec_n_cur = 0, rec_n_live = 0;
    auto push_round = [&](int n_leave, int n_resolve, int n_load_real) {
        const RoundRecord now = cumulative();
        RoundRecord r;
        r.n_cur = rec_n_cur;  r.n_live = rec_n_live;  r.n_leave = n_leave;
        r.n_resolve = n_resolve;  r.n_load_real = n_load_real;
        r.n_load_base = now.n_load_base - rec_prev.n_load_base;
        r.n_moves = now.n_moves - rec_prev.n_moves;
        r.t_round_ms = ms_since(t_round0);
        r.t_newton_wall_ms = now.t_newton_wall_ms - rec_prev.t_newton_wall_ms;
        r.t_newton_gpu_ms = now.t_newton_gpu_ms - rec_prev.t_newton_gpu_ms;
        r.t_residual_ms = now.t_residual_ms - rec_prev.t_residual_ms;
        r.t_res_sync_ms = now.t_res_sync_ms - rec_prev.t_res_sync_ms;
        r.t_gather_ms = now.t_gather_ms - rec_prev.t_gather_ms;
        r.t_decide_ms = now.t_decide_ms - rec_prev.t_decide_ms;
        r.t_load_ms = now.t_load_ms - rec_prev.t_load_ms;
        r.t_controls_ms = now.t_controls_ms - rec_prev.t_controls_ms;
        r.t_compact_ms = now.t_compact_ms - rec_prev.t_compact_ms;
        t.round_records.push_back(r);
        rec_prev = now;
        t_round0 = std::chrono::steady_clock::now();
    };

    // Initial load: every slot (the queue's first rows, phantoms past its end).
    const auto t_rounds_start = std::chrono::steady_clock::now();
    _wait_sched_upload();
    int n_live = 0;
    for (int s = 0; s < S; ++s) {
        const int row = next_row();
        h_load_slot()[s] = s;
        h_load_row()[s]  = row;
        h_evict()[s]     = -1;
        h_slot_row()[s]  = row;
        if (row >= 0) ++n_live;
    }
    if (n_live == 0) {   // nothing to solve
        // ... and no row's control state to keep: the adjoint of such a run is zero on
        // every row (solve_JT_batch walks no active row), as without the outer loops
        oa_.ready = hook != nullptr && keep_outer_adjoint_;
        return;
    }
    _upload_sched();
    _load(_load_view(S, -1, n_live), timer, t);
    if (hook != nullptr) {
        const auto t_l0 = std::chrono::steady_clock::now();
        g2g_nvtx::push("oc_load");
        std::vector<int> all(static_cast<size_t>(S)), all_rows(static_cast<size_t>(S));
        for (int s = 0; s < S; ++s) {
            all[static_cast<size_t>(s)] = s;
            const int a = h_slot_row()[s];
            all_rows[static_cast<size_t>(s)] = a >= 0 ? _orig_row(a) : -1;
            if (dev_hook == nullptr) hook->load(s, all_rows[static_cast<size_t>(s)]);
        }
        if (dev_hook != nullptr) {
            const long long before = dev_hook->n_host_loads();
            dev_hook->load_rows(all, all_rows);
            t.n_oc_host_loads += dev_hook->n_host_loads() - before;
        } else {
            t.n_oc_host_loads += S;
        }
        g2g_nvtx::pop();
        const auto t_c0 = std::chrono::steady_clock::now();
        t.t_oc_load += TimingEntry{0., std::chrono::duration<double, std::milli>(t_c0 - t_l0).count()};
        g2g_nvtx::push("oc_controls");
        _oc_write_controls(all, /*reload_sbus=*/false);
        g2g_nvtx::pop();
        t.t_oc_controls += TimingEntry{0., ms_since(t_c0)};
    }
    enter_tail(n_live);   // fewer rows than slots: the queue is empty already
    NrIterBuffers buf = _bound_nr_buffers(_table_view(-1));
    bind_f_cache(buf);

    std::vector<int> reenter, conv, loaded;
    std::vector<RowStatus> leave_st(static_cast<size_t>(S));
    std::vector<double> gbuf;
    while (n_live > 0) {
        g2g_nvtx::Range nv_round(in_tail ? "round (tail)" : "round");
        rec_n_cur  = n_cur;
        rec_n_live = n_live;
        // the check leaves every slot's flag at 1 on the device (its passes stored or
        // copied every slot's F) and may still be reading h_fclean_: no upload then
        const bool checked0 = hook != nullptr && _check_before_first_step(buf, n_cur, iters, timer, t);
        if (f_cache && !checked0)   // (the previous upload retired at the last round's sync)
            CHK_CUDA_BPF(cudaMemcpyAsync(thrust::raw_pointer_cast(d_fclean_.data()), h_fclean_.ptr,
                                         static_cast<size_t>(n_cur) * sizeof(int),
                                         cudaMemcpyHostToDevice, cs));
        std::visit([&](auto& policy) {
            run_nr_loop(
                policy, linear_solver_, _spmv(), buf,
                base.n_bus, base.n_pvpq, base.n_pq, dim_J, nnz_Y, nnz_J,
                /*batch_size=*/n_cur, /*nb_iter=*/k, cs, timer, t,
                in_tail ? &tail : nullptr);
        }, policy_);
        ++rounds;
        run += n_cur;
        if (in_tail) ++t.n_tail_rounds;
        (in_tail ? t.n_tail_row_rounds : t.n_main_row_rounds) += n_live;

        // Per-slot residual at the current V, slot order.
        _residual_pass(buf, n_cur, thrust::raw_pointer_cast(d_slot_res_.data()), /*c_start=*/0,
                       /*d_result_map=*/nullptr, /*d_slot_active=*/nullptr, timer, t);

        // ---- host: decisions, eviction map, load list --------------------
        const auto t_sched0 = std::chrono::steady_clock::now();
        CHK_CUDA_BPF(cudaMemcpyAsync(h_slot_res_.ptr, thrust::raw_pointer_cast(d_slot_res_.data()),
                                     static_cast<size_t>(n_cur) * sizeof(cuda_real_type),
                                     cudaMemcpyDeviceToHost, cs));
        if (checked0)
            CHK_CUDA_BPF(cudaMemcpyAsync(h_skip0_.ptr, thrust::raw_pointer_cast(d_skip0_.data()),
                                         static_cast<size_t>(n_cur) * sizeof(int),
                                         cudaMemcpyDeviceToHost, cs));
        buf.d_skip_step = nullptr;
        cs.synchronize();   // also retires the previous H->D of the staging block
        set_clean(0, n_cur, 1);   // the residual pass stored every slot's F
        const auto t_sched1 = std::chrono::steady_clock::now();
        t.t_sched_res_sync += TimingEntry{0., std::chrono::duration<double, std::milli>(t_sched1 - t_sched0).count()};

        int n_leave = 0;
        reenter.clear();
        conv.clear();
        for (int s = 0; s < S; ++s) {
            h_evict()[s] = -1;
            const int a = h_slot_row()[s];
            if (a < 0) continue;
            const double r = static_cast<double>(h_slot_res_[static_cast<size_t>(s)]);
            // a slot converged before its first step took none (its V did not
            // move, so the round's residual is the check's: below tol)
            const bool no_step = checked0 && s < n_cur && h_skip0_[static_cast<size_t>(s)] != 0 && r < tol_;
            if (!no_step) {
                iters[static_cast<size_t>(s)] += k;
                useful += k;
            }
            RowStatus st;
            if (!std::isfinite(r))                          st = RowStatus::Diverged;
            else if (r < tol_)                              st = RowStatus::Converged;
            else if (iters[static_cast<size_t>(s)] >= budget) st = RowStatus::MaxIter;
            else continue;   // stays
            leave_st[static_cast<size_t>(s)] = st;
            h_evict()[s] = a;
            if (hook != nullptr && st == RowStatus::Converged) conv.push_back(s);
        }
        // The outer loops decide on every inner solve that ended: the row
        // re-solves in place (its loops acted) or leaves for good.
        if (hook != nullptr) {
            const outer::Layout& Lo = hook->layout();
            const int n_watch = static_cast<int>(Lo.watch_bus.size());
            const auto t_g0 = std::chrono::steady_clock::now();
            g2g_nvtx::push("oc_gather");
            _oc_gather(conv, buf, /*download=*/dev_hook == nullptr);
            g2g_nvtx::pop();
            const auto t_g1 = std::chrono::steady_clock::now();
            g2g_nvtx::push("oc_decide");
            t.t_oc_gather += TimingEntry{0., std::chrono::duration<double, std::milli>(t_g1 - t_g0).count()};
            gbuf.resize(static_cast<size_t>(oc_stride_));
            size_t ci = 0;
            if (dev_hook != nullptr) {
                // every leaving slot decided in one launch, on the gathered rows the device holds
                std::vector<int> ls, lc, ln, li, lg, lr;
                int gi = 0;
                for (int s = 0; s < S; ++s) {
                    if (h_evict()[s] < 0) continue;
                    lr.push_back(_orig_row(h_evict()[s]));
                    const RowStatus st = leave_st[static_cast<size_t>(s)];
                    const bool converged = st == RowStatus::Converged;
                    ls.push_back(s); lc.push_back(converged ? 1 : 0); ln.push_back(iters[static_cast<size_t>(s)]);
                    li.push_back(static_cast<int>(st)); lg.push_back(converged ? gi++ : -1);
                }
                const int nd = static_cast<int>(ls.size());
                std::vector<int> pack;
                for (auto* v : {&ls, &lc, &ln, &li, &lg}) pack.insert(pack.end(), v->begin(), v->end());
                // (persistent buffers: an allocation per round would sync the device)
                upload_h2d_grow(d_oc_dec_in_, pack.data(), pack.size(), cs);
                if (d_oc_dec_out_.size() < 2 * static_cast<size_t>(std::max(nd, 1)))
                    d_oc_dec_out_.resize(2 * static_cast<size_t>(std::max(nd, 1)));
                int* p = thrust::raw_pointer_cast(d_oc_dec_in_.data());
                int* q = thrust::raw_pointer_cast(d_oc_dec_out_.data());
                dev_hook->decide(nd, p, p + nd, p + 2 * nd, p + 3 * nd, p + 4 * nd,
                                 device_model_f64(thrust::raw_pointer_cast(d_oc_gather_.data())),
                                 oc_stride_, q, q + nd, static_cast<cudaStream_t>(cs));
                std::vector<int> out(2 * static_cast<size_t>(nd));
                if (nd > 0)
                    CHK_CUDA_BPF(cudaMemcpyAsync(out.data(), q, out.size() * sizeof(int), cudaMemcpyDeviceToHost, cs));
                cs.synchronize();
                // the points other rows resume from, read off the finished slots before they are reused
                dev_hook->export_points(nd, ls.data(), lr.data(), out.data(), out.data() + nd, lg.data(),
                                        device_model_f64(thrust::raw_pointer_cast(d_oc_gather_.data())),
                                        oc_stride_);
                for (int i = 0; i < nd; ++i) {
                    const int s = ls[static_cast<size_t>(i)];
                    const int next = out[static_cast<size_t>(i)], status = out[static_cast<size_t>(nd + i)];
                    if (next == 2) throw std::runtime_error(outer::device_outer_error(s, status));
                    if (next == 0) {
                        h_evict()[s] = -1;          // the row stays in its slot
                        iters[static_cast<size_t>(s)] = 0;
                        reenter.push_back(s);
                    } else {
                        leave_st[static_cast<size_t>(s)] = static_cast<RowStatus>(status);
                    }
                }
            }
            for (int s = 0; dev_hook == nullptr && s < S; ++s) {
                if (h_evict()[s] < 0) continue;
                const RowStatus st = leave_st[static_cast<size_t>(s)];
                const bool converged = st == RowStatus::Converged;
                outer::SlotData data;
                if (converged) {
                    const cuda_real_type* g = h_oc_gather_.ptr + ci * oc_stride_;
                    for (int x = 0; x < oc_stride_; ++x) gbuf[static_cast<size_t>(x)] = static_cast<double>(g[x]);
                    ++ci;
                    data.v_re  = gbuf.data();
                    data.v_im  = gbuf.data() + n_watch;
                    data.s_re  = gbuf.data() + 2 * n_watch;
                    data.s_im  = gbuf.data() + 3 * n_watch;
                    data.sb_re = gbuf.data() + 4 * n_watch;
                    data.sb_im = gbuf.data() + 5 * n_watch;
                    data.vc_q  = gbuf.data() + 6 * n_watch;
                    data.bc_a  = gbuf.data() + 6 * n_watch + Lo.n_ctrl;
                    data.bc_rho = data.bc_a + base.n_bc;
                    data.sc_b   = data.bc_rho + base.n_bc;
                    data.slack_absorbed = gbuf[static_cast<size_t>(oc_stride_ - 2)];
                    data.unrealistic = gbuf[static_cast<size_t>(oc_stride_ - 1)] != 0.;
                }
                int final_status = static_cast<int>(st);
                const outer::Next next = hook->on_solved(
                    s, converged, iters[static_cast<size_t>(s)], static_cast<int>(st),
                    converged ? &data : nullptr, final_status);
                if (next == outer::Next::Resolve) {
                    h_evict()[s] = -1;          // the row stays in its slot
                    iters[static_cast<size_t>(s)] = 0;
                    reenter.push_back(s);
                } else {
                    leave_st[static_cast<size_t>(s)] = static_cast<RowStatus>(final_status);
                }
            }
            g2g_nvtx::pop();
            t.t_oc_decide += TimingEntry{0., std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_g1).count()};
        }
        if (outer_hook_ != nullptr) _oc_record_unrealistic(leave_st, S, buf);
        for (int s = 0; s < S; ++s) {
            const int a = h_evict()[s];
            if (a < 0) continue;
            ++n_leave;
            const size_t o = static_cast<size_t>(_orig_row(a));
            row_iters_[o]  = iters[static_cast<size_t>(s)];
            row_status_[o] = static_cast<int>(leave_st[static_cast<size_t>(s)]);
        }
        int n_load = 0, n_load_real = 0;
        loaded.clear();
        if (n_leave > 0) {
            for (int s = 0; s < S; ++s) {
                if (h_evict()[s] < 0) continue;
                const int row = next_row();
                h_slot_row()[s] = row;
                iters[static_cast<size_t>(s)] = 0;
                if (row < 0) continue;
                h_load_slot()[n_load] = s;
                h_load_row()[n_load]  = row;
                ++n_load;
                ++n_load_real;
                loaded.push_back(s);
            }
            n_live += n_load_real - n_leave;
            // The freed slots the queue did not fill. enter_tail, right after the load,
            // moves the rows of [n_keep, n_cur) into the lowest empty slots below n_keep
            // and stops running the others: only an empty slot it leaves below n_keep
            // is iterated as it stands and needs the base case.
            if (n_live > 0) {
                const int n_tail = tail_target(n_live);
                const int n_keep = n_tail > 0 ? n_tail : n_cur;
                int n_moved_in = 0;
                for (int s = n_keep; s < n_cur; ++s) n_moved_in += h_slot_row()[s] >= 0;
                for (int s = 0; s < n_cur; ++s) {
                    if (h_slot_row()[s] >= 0) continue;
                    const bool freed = h_evict()[s] >= 0;
                    if (s < n_keep && n_moved_in > 0) {
                        --n_moved_in;
                        t.n_base_loads_skipped += freed;
                    } else if (s >= n_keep) {
                        t.n_base_loads_skipped += freed;
                    } else if (freed) {
                        h_load_slot()[n_load] = s;
                        h_load_row()[n_load]  = -1;
                        ++n_load;
                        ++t.n_base_loads;
                        loaded.push_back(s);
                    }
                }
            }
            _upload_sched();
        }
        t.t_schedule += TimingEntry{0., std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_sched0).count()};
        for (int s : reenter) set_clean(s, s + 1, 0);
        for (int s : loaded)  set_clean(s, s + 1, 0);
        if (!reenter.empty()) {
            const auto t_c0 = std::chrono::steady_clock::now();
            g2g_nvtx::Range nv("oc_controls (re-solve)");
            _oc_write_controls(reenter, /*reload_sbus=*/true);
            t.t_oc_controls += TimingEntry{0., std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_c0).count()};
        }
        if (n_leave == 0) {
            push_round(n_leave, static_cast<int>(reenter.size()), n_load_real);
            continue;
        }

        // ---- eviction of the leaving slots -------------------------------
        // Their residuals into d_residuals at their original rows (d_F is
        // still this round's: nothing touched it since the residual pass);
        // the checks read them. (A re-entering row rewrote only its own Sbus
        // and controls: d_F, d_V of the leaving slots are untouched.)
        timer.start();
        compute_residuals_kernel<<<n_cur, BS, static_cast<size_t>(BS) * sizeof(cuda_real_type), cs>>>(
            thrust::raw_pointer_cast(d_residuals.data()),
            thrust::raw_pointer_cast(d_F_batch.data()),
            dim_J, n_cur, /*c_start=*/0, d_result_map, d_evict());
        t.t_residual += timer.stop_ms();
        _evict(buf, n_cur, /*c_start=*/0, d_evict(), timer, t);
        // the leaving rows' last control state, for the adjoint (before it is restored below)
        if (hook != nullptr && keep_outer_adjoint_) _oa_save(d_evict(), n_cur);
        // the transformers the leaving rows' loops moved: their slots' Ybus back to the
        // grid's blocks (a source that never reloads Ybus, an injection sweep, reuses it)
        if (hook != nullptr && base.n_bc > 0)
            bc_restore_kernel<<<nr_grid_size(static_cast<long long>(n_cur), BS), BS, 0, cs>>>(
                thrust::raw_pointer_cast(d_Ybus_values_batch.data()), base.bc_static(), _bc_slots(),
                d_evict(), base.nnz_Y, n_cur);
        if (hook != nullptr && base.n_sc > 0)
            sc_restore_kernel<<<nr_grid_size(static_cast<long long>(n_cur) * base.n_sc, BS), BS, 0, cs>>>(
                thrust::raw_pointer_cast(d_Ybus_values_batch.data()), base.sc_static(), _sc_slots(),
                d_evict(), base.nnz_Y, n_cur);

        // ---- a feed: what the leaving rows release, into the empty slots ----------
        // (the running width's: a slot the queue left empty, a phantom; the tail waits for
        // the feed, so the width is the full batch while it may produce rows)
        if (feed != nullptr) {
            std::vector<int> left;
            for (int s = 0; s < S; ++s)
                if (h_evict()[s] >= 0) left.push_back(h_evict()[s]);
            feed->finished(left, cs);   // reads this round's stored results: synchronizes cs
            bool topped = false;
            for (int s = 0; s < n_cur; ++s) {
                if (h_slot_row()[s] >= 0) continue;
                const int row = feed->next();
                if (row < 0) break;
                h_slot_row()[s] = row;
                iters[static_cast<size_t>(s)] = 0;
                set_clean(s, s + 1, 0);   // a new row: the stored F is the previous row's
                ++n_live;
                topped = true;
                int i = 0;
                while (i < n_load && h_load_slot()[i] != s) ++i;
                if (i < n_load) {          // a base load of this round: the row instead
                    h_load_row()[i] = row;
                    --t.n_base_loads;
                } else {
                    h_load_slot()[n_load] = s;
                    h_load_row()[n_load]  = row;
                    ++n_load;
                    loaded.push_back(s);
                }
                ++n_load_real;
            }
            if (topped) _upload_sched();
        }

        // ---- refill the freed slots ---------------------------------------
        if (n_live == 0) {        // everything left; no round follows
            push_round(n_leave, static_cast<int>(reenter.size()), n_load_real);
            break;
        }
        if (n_load > 0) _load(_load_view(n_load, -1, n_load_real), timer, t);
        if (hook != nullptr && n_load > 0) {
            const auto t_l0 = std::chrono::steady_clock::now();
            g2g_nvtx::push("oc_load");
            std::vector<int> loaded_rows;
            for (int s : loaded) {
                const int a = h_slot_row()[s];
                loaded_rows.push_back(a >= 0 ? _orig_row(a) : -1);
                if (dev_hook == nullptr) hook->load(s, loaded_rows.back());
            }
            if (dev_hook != nullptr) {
                const long long before = dev_hook->n_host_loads();
                dev_hook->load_rows(loaded, loaded_rows);
                t.n_oc_host_loads += dev_hook->n_host_loads() - before;
            } else {
                t.n_oc_host_loads += static_cast<long long>(loaded.size());
            }
            g2g_nvtx::pop();
            const auto t_c0 = std::chrono::steady_clock::now();
            t.t_oc_load += TimingEntry{0., std::chrono::duration<double, std::milli>(t_c0 - t_l0).count()};
            g2g_nvtx::Range nv("oc_controls");
            _oc_write_controls(loaded, /*reload_sbus=*/false);
            t.t_oc_controls += TimingEntry{0., std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_c0).count()};
        }
        enter_tail(n_live);
        buf = _bound_nr_buffers(_table_view(-1));
        bind_f_cache(buf);
        push_round(n_leave, static_cast<int>(reenter.size()), n_load_real);
    }
    {
        const auto t_rounds_end = std::chrono::steady_clock::now();
        const auto span_ms = [](auto from, auto to) { return std::chrono::duration<double, std::milli>(to - from).count(); };
        t.t_main_phase_wall_ms = span_ms(t_rounds_start, in_tail ? t_tail_start : t_rounds_end);
        t.t_tail_phase_wall_ms = in_tail ? span_ms(t_tail_start, t_rounds_end) : 0.;
        tail_applied_.rounds   = static_cast<int>(t.n_tail_rounds);
    }
    spmv_live_ = nullptr;

    // every slot's Ybus back to the grid's blocks (the phantom slots' too)
    if (hook != nullptr && base.n_bc > 0) {
        bc_restore_kernel<<<nr_grid_size(static_cast<long long>(S), BS), BS, 0, cs>>>(
            thrust::raw_pointer_cast(d_Ybus_values_batch.data()), base.bc_static(), _bc_slots(),
            /*d_evict=*/nullptr, base.nnz_Y, S);
        CHK_CUDA_BPF(cudaGetLastError());
    }
    if (hook != nullptr && base.n_sc > 0) {
        sc_restore_kernel<<<nr_grid_size(static_cast<long long>(S) * base.n_sc, BS), BS, 0, cs>>>(
            thrust::raw_pointer_cast(d_Ybus_values_batch.data()), base.sc_static(), _sc_slots(),
            /*d_evict=*/nullptr, base.nnz_Y, S);
        CHK_CUDA_BPF(cudaGetLastError());
    }

    oa_.ready = hook != nullptr && keep_outer_adjoint_;
    t.n_rounds  = rounds;
    t.occupancy = run > 0
        ? static_cast<double>(useful) / (static_cast<double>(run) * k) : 0.;
}

// =============================================================================
// _solve_chunk — one chunk of the chunked schedule: prepare every slot (rows
// [c_start, c_start + actual_batch) of the active set, phantom tail = base
// case), nb_iter fixed NR iterations, then the residual and the eviction of
// every real slot.
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::_solve_chunk(
    int c_start, int actual_batch, BatchTimings& t)
{
    const int n_bus  = base.n_bus;
    const int n_pvpq = base.n_pvpq;
    const int n_pq   = base.n_pq;
    const int dim_J  = base.dim_J;
    const int nnz_Y  = base.nnz_Y;
    const int nnz_J  = base.nnz_J;

    const int chunk = c_start / batch_size_;

    CudaTimer timer(cs);

    // -------------------------------------------------------------------------
    // ①②  Load every slot: slot i <- active row c_start + i, the phantom tail
    //      (i >= actual_batch) <- the base case. The source fills V (+ Ybus
    //      tile and patches, gen_v, ...) and Sbus; the driver the per-slot
    //      Newton state. The NR loop runs over the full padded batch.
    // -------------------------------------------------------------------------
    _wait_sched_upload();
    for (int i = 0; i < batch_size_; ++i) {
        const int row = i < actual_batch ? c_start + i : -1;
        h_load_slot()[i] = i;
        h_load_row()[i]  = row;
        h_evict()[i]     = -1;
        h_slot_row()[i]  = row;
    }
    _upload_sched();
    _load(_load_view(batch_size_, chunk, actual_batch), timer, t);

    // -------------------------------------------------------------------------
    // ③  Fixed NR loop
    // -------------------------------------------------------------------------
    NrIterBuffers buf = _bound_nr_buffers(_table_view(chunk));

    std::visit([&](auto& policy) {
        run_nr_loop(
            policy, linear_solver_, spmv_batch, buf,
            n_bus, n_pvpq, n_pq, dim_J, nnz_Y, nnz_J,
            /*batch_size=*/batch_size_,
            /*nb_iter=*/nb_iter_,
            cs, timer, t);
    }, policy_);

    // -------------------------------------------------------------------------
    // ④  Post-loop: final SpMV + fill_F + per-element ‖F‖∞ (the SpMV over the
    //     whole padded batch when ④b refills J there)
    // -------------------------------------------------------------------------
    _residual_pass(buf, actual_batch, thrust::raw_pointer_cast(d_residuals.data()),
                   c_start, source_.d_result_map(), /*d_slot_active=*/nullptr, timer, t,
                   /*n_spmv=*/keep_final_jacobian_ ? batch_size_ : actual_batch);

    // -------------------------------------------------------------------------
    // ④b Converged Jacobian (opt-in, differentiable wrapper): the loop left
    //     J(V_{nb_iter-1}) in d_J_values_batch; refill it at V_final using the
    //     SpMV output of step ④ (d_Ibus_batch = Ybus · V_final for the whole
    //     padded batch, phantom slots included). Same fill sequence as the loop -- one definition
    //     (nr_fill_J_at_current_V). Must run BEFORE step ⑤'s NaN masking of
    //     d_V_batch. The forward factors are untouched (cuDSS keeps them in
    //     its own data object); the batched adjoint reads the values later.
    // -------------------------------------------------------------------------
    if (keep_final_jacobian_) {
        timer.start();
        nr_fill_J_at_current_V(buf, n_bus, dim_J, nnz_Y, nnz_J, batch_size_, cs);
        t.t_fill_J += timer.stop_ms();
    }

    // ⑤  NaN mask, limit / physical checks, store V, flows.
    _evict(buf, actual_batch, c_start, /*d_slot_active=*/nullptr, timer, t);
}

// =============================================================================
// Batched adjoint kernels
// =============================================================================

// JT_values[b*nnz + perm[i]] = J_values[b*nnz + i] for every slot b: the
// value permutation of the shared J→Jᵀ position map (BatchAdjoint::d_J_to_JT).
__global__ void transpose_gather_values_kernel(
          cuda_real_type* __restrict__ dst,
    const cuda_real_type* __restrict__ src,
    const int*            __restrict__ perm,
    int nnz, int batch)
{
    const ptrdiff_t tid = static_cast<ptrdiff_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const ptrdiff_t b   = tid / nnz;
    const int       i   = static_cast<int>(tid % nnz);
    if (b >= batch) return;
    dst[b * nnz + perm[i]] = src[b * nnz + i];
}

// Zero the adjoint vector at this chunk's identity rows (handle_disconnected_
// grid masked P/Q rows and the PV-pinned Q rows of generator contingencies).
// An identity row r = e_c decouples: λ_r appears in the single Jᵀ equation of
// its column c, so it absorbs x̄_c − Σ_{r'≠r} J[r',c] λ_{r'} and every other λ
// is exactly the reduced (unpinned) system's. That λ_r is not a real
// sensitivity -- the equation is frozen, F_r ≡ 0 whatever Sbus -- and it must
// not reach the outputs: as λ_{q_k} it would be reported as a Q gradient at a
// bus whose Q equation is off, and gen_v_adjoint_kernel would contract it
// with ∂Q_k/∂Vm_j for every neighbour j (a row the bare system never has).
// For a masked row the value is already 0 (its column carries no live entry).
__global__ void zero_identity_rows_kernel(
          cuda_real_type* __restrict__ d_sol,       // [batch × dim_J] (slot order)
    const int*            __restrict__ d_mask_slot,
    const int*            __restrict__ d_mask_row,
    int dim_J, int n_entries)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_entries) return;
    d_sol[static_cast<ptrdiff_t>(d_mask_slot[i]) * dim_J + d_mask_row[i]] = cuda_real_type(0);
}

// The same for the Q rows the outer loops kept pinned (a switchable bus still PV in
// the row's last solve, oc_pin_rows_kernel), slots [0, n): lightsim2grid's
// AdjointSolveInfo::pinned_buses.
__global__ void zero_pinned_rows_kernel(
          cuda_real_type* __restrict__ d_sol,       // [batch × dim_J] (slot order)
    const unsigned char*  __restrict__ d_pin,       // [S × n_pin]
    const int*            __restrict__ d_qrow,      // [n_pin]
    int dim_J, int n_pin, int n)
{
    const ptrdiff_t tid = static_cast<ptrdiff_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= static_cast<ptrdiff_t>(n) * n_pin) return;
    const ptrdiff_t s = tid / n_pin;
    const int k = static_cast<int>(tid % n_pin);
    if (d_pin[tid]) d_sol[s * dim_J + d_qrow[k]] = cuda_real_type(0);
}

// gen_v adjoint: for every (slot, Vm-fixed bus k) the contraction of the
// adjoint vector with the dS_calc/dVm_k column (which J never stores for a
// Vm-fixed bus):
//   λ̃_i = λ[p_row(i)] + j λ[q_row(i)]      (0 where the bus owns no row)
//   w_i  = conj(λ̃_i) V_i
//   g_k  = − Re( e^{−jθ_k} · Σ_{i∈col k} conj(Y_ik) w_i + conj(λ̃_k) e^{jθ_k} conj(I_k) )
// Y_ik is read through the Ybus transpose-position map (row k's pattern is
// column k's pattern: the pattern is symmetric); I_k = Σ_j Y_kj V_j is
// recomputed inline from row k. Non-finite V (masked buses) count as 0; a
// non-finite V_k gives g_k = 0. The minus sign is the implicit-function
// sign: dx/dVm_k = −J⁻¹ c_k (see _batch_pf.py's docstring).
__global__ void gen_v_adjoint_kernel(
          cuda_real_type*  __restrict__ d_gvm,          // [batch × n_bus] out (slot order)
    const cuda_real_type*  __restrict__ d_lam,          // [batch × dim_J] (slot order)
    const cudaComplexType* __restrict__ d_V,            // [batch × n_bus] (slot order)
    const cudaComplexType* __restrict__ d_Yvals,        // [batch × nnz_Y] (slot order)
    const int*             __restrict__ d_Y_outer,
    const int*             __restrict__ d_Y_inner,
    const int*             __restrict__ d_YT_pos,
    const int*             __restrict__ d_p_row_of_bus,
    const int*             __restrict__ d_q_row_of_bus,
    const char*            __restrict__ d_is_vm_fixed,
    int n_bus, int nnz_Y, int dim_J, int batch)
{
    const ptrdiff_t tid = static_cast<ptrdiff_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const ptrdiff_t b   = tid / n_bus;
    const int       k   = static_cast<int>(tid % n_bus);
    if (b >= batch) return;

    cuda_real_type g = 0;
    if (d_is_vm_fixed[k]) {
        const cudaComplexType* V  = d_V + b * n_bus;
        const cudaComplexType* Yv = d_Yvals + b * nnz_Y;
        const cuda_real_type*  lam = d_lam + b * dim_J;

        auto lam_tilde = [&](int i) -> cudaComplexType {
            const int pr = d_p_row_of_bus[i], qr = d_q_row_of_bus[i];
            return CudaFunHelper::my_make_cuComplex(
                pr >= 0 ? lam[pr] : cuda_real_type(0),
                qr >= 0 ? lam[qr] : cuda_real_type(0));
        };
        auto finite_or_zero = [](cudaComplexType v) -> cudaComplexType {
            if (!isfinite(v.x) || !isfinite(v.y))
                return CudaFunHelper::my_make_cuComplex(cuda_real_type(0), cuda_real_type(0));
            return v;
        };

        const cudaComplexType Vk = V[k];
        const cuda_real_type  mag = CudaFunHelper::my_cuCabs(Vk);
        if (isfinite(Vk.x) && isfinite(Vk.y) && mag > cuda_real_type(0)) {
            const cudaComplexType e = CudaFunHelper::my_make_cuComplex(Vk.x / mag, Vk.y / mag);
            cudaComplexType Ik  = CudaFunHelper::my_make_cuComplex(cuda_real_type(0), cuda_real_type(0));
            cudaComplexType acc = Ik;
            for (int p = d_Y_outer[k]; p < d_Y_outer[k + 1]; ++p) {
                const int j = d_Y_inner[p];
                const cudaComplexType Vj = finite_or_zero(V[j]);
                Ik = CudaFunHelper::my_cuCadd(Ik, CudaFunHelper::my_cuCmul(Yv[p], Vj));
                const int pT = d_YT_pos[p];
                if (pT >= 0) {
                    const cudaComplexType Yjk = Yv[pT];
                    const cudaComplexType wj  = CudaFunHelper::my_cuCmul(
                        CudaFunHelper::my_cuConj(lam_tilde(j)), Vj);
                    acc = CudaFunHelper::my_cuCadd(acc,
                        CudaFunHelper::my_cuCmul(CudaFunHelper::my_cuConj(Yjk), wj));
                }
            }
            const cudaComplexType t1 = CudaFunHelper::my_cuCmul(CudaFunHelper::my_cuConj(e), acc);
            const cudaComplexType t2 = CudaFunHelper::my_cuCmul(
                CudaFunHelper::my_cuCmul(CudaFunHelper::my_cuConj(lam_tilde(k)), e),
                CudaFunHelper::my_cuConj(Ik));
            g = -(t1.x + t2.x);
        }
    }
    d_gvm[b * n_bus + k] = g;
}

// =============================================================================
// _prepare_adjoint — first solve_JT_batch() call only.
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::_prepare_adjoint()
{
    auto t_build_start = std::chrono::steady_clock::now();
    adjoint_ = std::make_unique<BatchAdjoint>();
    BatchAdjoint& A = *adjoint_;

    const int dim_J = base.dim_J;
    const int nnz_J = base.nnz_J;

    // Host transpose of the shared J skeleton: counting sort over columns.
    thrust::host_vector<int> h_outer(base.d_J_outer);
    thrust::host_vector<int> h_inner(base.d_J_inner);
    std::vector<int> h_JT_outer(static_cast<size_t>(dim_J) + 1, 0);
    std::vector<int> h_JT_inner(static_cast<size_t>(nnz_J), 0);
    std::vector<int> h_map(static_cast<size_t>(nnz_J), 0);
    for (int p = 0; p < nnz_J; ++p) ++h_JT_outer[static_cast<size_t>(h_inner[p]) + 1];
    for (int j = 0; j < dim_J; ++j) h_JT_outer[static_cast<size_t>(j) + 1] += h_JT_outer[static_cast<size_t>(j)];
    std::vector<int> fill(h_JT_outer.begin(), h_JT_outer.end() - 1);
    for (int i = 0; i < dim_J; ++i)
        for (int p = h_outer[i]; p < h_outer[i + 1]; ++p) {
            const int j   = h_inner[p];
            const int pos = fill[static_cast<size_t>(j)]++;
            h_JT_inner[static_cast<size_t>(pos)] = i;   // rows come out sorted
            h_map[static_cast<size_t>(p)] = pos;
        }
    upload_h2d(A.d_JT_outer, h_JT_outer.data(), h_JT_outer.size(), cs);
    upload_h2d(A.d_JT_inner, h_JT_inner.data(), h_JT_inner.size(), cs);
    upload_h2d(A.d_J_to_JT,  h_map.data(),      h_map.size(),      cs);

    A.d_JT_values.resize(static_cast<size_t>(batch_size_) * nnz_J);
    A.d_rhs.resize(static_cast<size_t>(batch_size_) * dim_J);
    A.d_sol.resize(static_cast<size_t>(batch_size_) * dim_J);
    A.d_sol_full.resize(static_cast<size_t>(n_contingencies) * dim_J);
    zero_d(A.d_rhs, cs);
    zero_d(A.d_sol, cs);
    zero_d(A.d_sol_full, cs);

    // Second uniform-batch cuDSS context over the transposed skeleton, same
    // config as the forward (so a reordering workaround applies to both).
    A.solver.initialize(
        batch_size_, dim_J, nnz_J,
        thrust::raw_pointer_cast(A.d_JT_outer.data()),
        thrust::raw_pointer_cast(A.d_JT_inner.data()),
        thrust::raw_pointer_cast(A.d_JT_values.data()),
        thrust::raw_pointer_cast(A.d_rhs.data()),
        thrust::raw_pointer_cast(A.d_sol.data()),
        cs, reordering_alg_, matching_alg_, pivot_epsilon_alg_, ir_n_steps_,
        _solver_perm(), linear_solver_kind_, &own_lu_cfg_, &diag_cfg_);  // symmetric: valid for J^T too
    A.n_analysis = 1;
    cs.synchronize();
    A.t_build_ms = bpf_ms_since(t_build_start);
}

template <typename BatchSource>
void BatchPfDriver<BatchSource>::_prepare_gen_v_adjoint(const std::vector<char>& is_vm_fixed_bus)
{
    BatchAdjoint& A = *adjoint_;
    const int n_bus = base.n_bus;
    const int nnz_Y = base.nnz_Y;
    if (static_cast<int>(is_vm_fixed_bus.size()) != n_bus)
        throw std::runtime_error(
            "[batch_pf] solve_JT_batch: is_vm_fixed_bus must have n_bus entries");

    // Ybus transpose-position map: for entry p = (i, j), the position of
    // (j, i) in the same CSR (−1 if the pattern is not symmetric there).
    thrust::host_vector<int> h_outer(base.d_Ybus_outer);
    thrust::host_vector<int> h_inner(base.d_Ybus_inner);
    std::vector<int> h_pos(static_cast<size_t>(nnz_Y), -1);
    for (int i = 0; i < n_bus; ++i)
        for (int p = h_outer[i]; p < h_outer[i + 1]; ++p) {
            const int j = h_inner[p];
            // binary search for column i in row j (rows are column-sorted)
            int lo = h_outer[j], hi = h_outer[j + 1] - 1;
            while (lo <= hi) {
                const int mid = (lo + hi) / 2;
                const int c   = h_inner[mid];
                if (c == i)     { h_pos[static_cast<size_t>(p)] = mid; break; }
                else if (c < i) lo = mid + 1;
                else            hi = mid - 1;
            }
        }
    upload_h2d(A.d_Ybus_T_pos, h_pos.data(), h_pos.size(), cs);
    upload_h2d(A.d_is_vm_fixed_bus, is_vm_fixed_bus.data(), is_vm_fixed_bus.size(), cs);
    A.d_gvm.resize(static_cast<size_t>(batch_size_) * n_bus);
    A.d_gvm_full.resize(static_cast<size_t>(n_contingencies) * n_bus);
    zero_d(A.d_gvm, cs);
    zero_d(A.d_gvm_full, cs);
    cs.synchronize();
    A.gen_v_ready = true;
}

// =============================================================================
// _factor_JT — Jᵀ values of every slot from J's (d_J_slots: [capacity ×
// nnz_J], slot order), then FACTORIZE on the first call of the driver's life,
// REFACTORIZE afterwards.
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::_factor_JT(const cuda_real_type* d_J_slots, CudaTimer& timer)
{
    BatchAdjoint& A = *adjoint_;
    const int nnz_J = base.nnz_J;
    transpose_gather_values_kernel<<<
        nr_grid_size((long long)batch_size_ * nnz_J, BS), BS, 0, cs>>>(
        thrust::raw_pointer_cast(A.d_JT_values.data()), d_J_slots,
        thrust::raw_pointer_cast(A.d_J_to_JT.data()), nnz_J, batch_size_);
    CHK_CUDA_BPF(cudaGetLastError());
    A.solver.set_values(thrust::raw_pointer_cast(A.d_JT_values.data()));
    A.solver.prepare_factorization();
    timer.start();
    if (!A.factorized) {
        A.solver.factor();
        A.t_first_factorize += timer.stop_ms();
        ++A.n_factorize;
        A.factorized = true;
    } else {
        A.solver.refactor();
        A.t_refactorize += timer.stop_ms();
        ++A.n_refactorize;
    }
}

// dst[s * n_bus + b] = src[r * n_bus + b] for s < n, r = map[c0 + s] (c0 + s
// when map is null), wherever that source entry is finite; a non-finite one
// (a bus handle_disconnected_grid masked: NaN in the results) leaves dst
// alone.
__global__ void overlay_finite_rows_kernel(
          cudaComplexType* __restrict__ dst,
    const cudaComplexType* __restrict__ src,
    const int*             __restrict__ map,
    int c0, int n_bus, int n)
{
    const ptrdiff_t tid = static_cast<ptrdiff_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const ptrdiff_t s   = tid / n_bus;
    const int       b   = static_cast<int>(tid % n_bus);
    if (s >= n) return;
    const ptrdiff_t r = map ? map[c0 + s] : c0 + s;
    const cudaComplexType v = src[r * n_bus + b];
    if (isfinite(v.x) && isfinite(v.y)) dst[s * n_bus + b] = v;
}

// =============================================================================
// _solve_JT_rebuilt — solve_JT_batch after a continuous solve(). The active
// rows are taken S at a time; for adjoint chunk c (rows c0 = c*S ..):
//   ① the source's load path fills the slots with the rows (phantom tail =
//      base case): the patched Ybus values, the per-slot slack weights, and
//      the starting V -- which a masked bus never left (identity row, dx = 0);
//   ② the rows' converged V over it, finite entries only, so d_V_batch is the
//      row's final state, entry for entry;
//   ③ SpMV + nr_fill_J_at_current_V with the rows' mask streams bound: the
//      J the forward's last fill would have produced at that V (J reads
//      neither Sbus nor slack_absorbed / controller Q), then Jᵀ and its
//      factorization;
//   ④ rhs gather, solve, identity rows dropped, scatter to original rows;
//   ⑤ gen_v contraction on the rows' NaN-masked V and the reloaded Ybus.
// The Jᵀ factors of a single-chunk call on this driver's own V survive for a
// second backward on the same forward (as in the chunked path).
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::_solve_JT_rebuilt(const cuda_real_type*    d_rhs_orig,
                                                   bool                     want_gen_v_grad,
                                                   const cudaComplexType*   d_V_ext_orig,
                                                   const std::vector<char>& is_vm_fixed_bus)
{
    BatchAdjoint& A = *adjoint_;
    const int S     = batch_size_;
    const int n_bus = base.n_bus;
    const int dim_J = base.dim_J;
    const int nnz_Y = base.nnz_Y;
    const int nnz_J = base.nnz_J;
    const int* d_map = source_.d_result_map();   // nullptr → identity
    const cudaComplexType* d_V_src =
        d_V_ext_orig ? d_V_ext_orig : thrust::raw_pointer_cast(d_V_results.data());
    const int n_adj_chunks = (n_active_ + S - 1) / S;
    const bool reuse = A.factorized && n_adj_chunks == 1 && d_V_ext_orig == nullptr
                    && A.factorized_for_solve == n_solves_;
    // the outer loops: each row's J is the one of its last inner solve, every decision of
    // its loops held (lightsim2grid's adjoint through them), from the state saved by row
    const bool with_outer = outer_hook_ != nullptr && oc_stride_ > 0;
    if (with_outer && !oa_.ready)
        throw std::runtime_error(
            "[batch_pf] solve_JT_batch: the outer loops' forward did not keep the rows' control "
            "state -- run() it with keep_final_jacobian (BatchPowerFlow does)");

    CudaTimer timer(cs);
    BatchTimings t_load;   // the reloads belong to no run()'s timings
    zero_d(A.d_sol_full, cs);
    if (want_gen_v_grad) {
        if (!A.gen_v_ready) _prepare_gen_v_adjoint(is_vm_fixed_bus);
        A.d_V_ext_slots.resize(static_cast<size_t>(S) * n_bus);
        zero_d(A.d_gvm_full, cs);
    }

    for (int c = 0; c < n_adj_chunks; ++c) {
        const int c0 = c * S;
        const int n  = std::min(S, n_active_ - c0);
        // rows c0 .. c0+n-1 of an ORIGINAL-order array: through the map, or
        // the slice starting at row c0 when the map is the identity
        const int* map_c = d_map ? d_map + c0 : nullptr;
        auto rows_of = [&](auto* p, int width) {
            return d_map ? p : p + static_cast<ptrdiff_t>(c0) * width;
        };

        // ① + ②
        timer.start();
        _wait_sched_upload();
        for (int s = 0; s < S; ++s) {
            const int row = s < n ? c0 + s : -1;
            h_load_slot()[s] = s;
            h_load_row()[s]  = row;
            h_evict()[s]     = -1;
            h_slot_row()[s]  = row;
        }
        _upload_sched();
        {
            BatchPfDriverContext ctx = make_context();
            CudaTimer load_timer(cs);
            source_.load_slots(ctx, _load_view(S, -1, n), cs, load_timer, t_load);
        }
        overlay_finite_rows_kernel<<<nr_grid_size((long long)n * n_bus, BS), BS, 0, cs>>>(
            thrust::raw_pointer_cast(d_V_batch.data()),
            d_V_src, d_map, c0, n_bus, n);
        CHK_CUDA_BPF(cudaGetLastError());
        // with the outer loops: each row's last control state, its blocks stamped in Ybus
        if (with_outer) _oa_load(_load_view(S, -1, n));
        const NrIterBuffers buf = _bound_nr_buffers(_table_view(-1));

        // ③
        if (!reuse) {
            // Ibus = Ybus · V as the forward computes it (the fused kernel, which also
            // rewrites the slots' F: unused here; cuSPARSE without it)
            nr_spmv_fill_F(spmv_batch, buf, n_bus, nnz_Y, dim_J, S, cs);
            nr_fill_J_at_current_V(buf, n_bus, dim_J, nnz_Y, nnz_J, S, cs);
            CHK_CUDA_BPF(cudaGetLastError());
        }
        A.t_rebuild_J += timer.stop_ms();
        if (!reuse) _factor_JT(thrust::raw_pointer_cast(d_J_values_batch.data()), timer);

        // ④
        zero_d(A.d_rhs, cs);
        launch_gather_rows(thrust::raw_pointer_cast(A.d_rhs.data()), rows_of(d_rhs_orig, dim_J),
                           map_c, dim_J, n, /*zero_nonfinite=*/true, cs);
        CHK_CUDA_BPF(cudaGetLastError());
        timer.start();
        A.solver.solve();
        A.t_solve += timer.stop_ms();
        ++A.n_solve;
        if (buf.n_mask_rows > 0) {
            zero_identity_rows_kernel<<<(buf.n_mask_rows + BS - 1) / BS, BS, 0, cs>>>(
                thrust::raw_pointer_cast(A.d_sol.data()),
                buf.d_mask_slot, buf.d_mask_row, dim_J, buf.n_mask_rows);
            CHK_CUDA_BPF(cudaGetLastError());
        }
        if (with_outer && buf.n_oc_pin > 0) {
            zero_pinned_rows_kernel<<<nr_grid_size((long long)n * buf.n_oc_pin, BS), BS, 0, cs>>>(
                thrust::raw_pointer_cast(A.d_sol.data()), buf.d_oc_pin, buf.d_oc_pin_row,
                dim_J, buf.n_oc_pin, n);
            CHK_CUDA_BPF(cudaGetLastError());
        }
        launch_scatter_rows(rows_of(thrust::raw_pointer_cast(A.d_sol_full.data()), dim_J),
                            thrust::raw_pointer_cast(A.d_sol.data()), map_c, dim_J, n, cs);
        CHK_CUDA_BPF(cudaGetLastError());

        // ⑤
        if (want_gen_v_grad) {
            launch_gather_rows(thrust::raw_pointer_cast(A.d_V_ext_slots.data()),
                               rows_of(d_V_src, n_bus), map_c, n_bus, n,
                               /*zero_nonfinite=*/false, cs);
            gen_v_adjoint_kernel<<<nr_grid_size((long long)n * n_bus, BS), BS, 0, cs>>>(
                thrust::raw_pointer_cast(A.d_gvm.data()),
                thrust::raw_pointer_cast(A.d_sol.data()),
                thrust::raw_pointer_cast(A.d_V_ext_slots.data()),
                thrust::raw_pointer_cast(d_Ybus_values_batch.data()),
                thrust::raw_pointer_cast(base.d_Ybus_outer.data()),
                thrust::raw_pointer_cast(base.d_Ybus_inner.data()),
                thrust::raw_pointer_cast(A.d_Ybus_T_pos.data()),
                thrust::raw_pointer_cast(base.d_p_row_of_bus.data()),
                thrust::raw_pointer_cast(base.d_q_row_of_bus.data()),
                thrust::raw_pointer_cast(A.d_is_vm_fixed_bus.data()),
                n_bus, nnz_Y, dim_J, n);
            CHK_CUDA_BPF(cudaGetLastError());
            launch_scatter_rows(rows_of(thrust::raw_pointer_cast(A.d_gvm_full.data()), n_bus),
                                thrust::raw_pointer_cast(A.d_gvm.data()), map_c, n_bus, n, cs);
            CHK_CUDA_BPF(cudaGetLastError());
        }
        // the slots' Ybus back to the container's blocks, their state with it
        if (with_outer && base.n_bc > 0)
            bc_restore_kernel<<<nr_grid_size(static_cast<long long>(n), BS), BS, 0, cs>>>(
                thrust::raw_pointer_cast(d_Ybus_values_batch.data()), base.bc_static(), _bc_slots(),
                /*d_evict=*/nullptr, base.nnz_Y, n);
        if (with_outer && base.n_sc > 0)
            sc_restore_kernel<<<nr_grid_size(static_cast<long long>(n) * base.n_sc, BS), BS, 0, cs>>>(
                thrust::raw_pointer_cast(d_Ybus_values_batch.data()), base.sc_static(), _sc_slots(),
                /*d_evict=*/nullptr, base.nnz_Y, n);
        CHK_CUDA_BPF(cudaGetLastError());
    }
    A.factorized_for_solve = (n_adj_chunks == 1 && d_V_ext_orig == nullptr) ? n_solves_ : -1;
    cs.synchronize();
}

// =============================================================================
// solve_JT_batch
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::solve_JT_batch(
    const cuda_real_type*    d_rhs_orig,
    const cuda_real_type*    d_J_ext,
    bool                     want_gen_v_grad,
    const cudaComplexType*   d_Ybus_ext,
    const cudaComplexType*   d_V_ext_orig,
    const std::vector<char>& is_vm_fixed_bus)
{
    if (n_solves_ == 0)
        throw std::runtime_error(
            "[batch_pf] solve_JT_batch: call solve() (a forward run) first");
    if (last_continuous_ && (d_J_ext != nullptr || d_Ybus_ext != nullptr))
        throw std::invalid_argument(
            "[batch_pf] solve_JT_batch: after a continuous run the adjoint rebuilds "
            "each row's Jacobian from its converged V -- pass the V snapshot, not "
            "J / Ybus ones");
    // Every adjoint buffer (rhs, λ, the Jᵀ values, the gen_v scratch) holds
    // ONE chunk: a forward split over several chunks has no single J to
    // transpose, and gathering its n_active rows would write past them --
    // with the driver's own J (keep_final_jacobian refuses that forward) and
    // with a caller-supplied snapshot alike. (A continuous run rebuilds J
    // S rows at a time instead, see _solve_JT_rebuilt.)
    if (!last_continuous_ && n_active_ > batch_size_)
        throw std::runtime_error(
            "[batch_pf] solve_JT_batch: the last forward ran in several chunks ("
            + std::to_string(n_active_) + " active rows, chunk capacity "
            + std::to_string(batch_size_) + "); the adjoint needs one chunk -- raise "
            "batch_size to at least the number of scenarios (or set "
            "fixed_batch_capacity) and run() again");
    if (!adjoint_) _prepare_adjoint();
    if (last_continuous_) {
        _solve_JT_rebuilt(d_rhs_orig, want_gen_v_grad, d_V_ext_orig, is_vm_fixed_bus);
        return;
    }
    BatchAdjoint& A = *adjoint_;

    const int dim_J = base.dim_J;
    const int n_bus = base.n_bus;
    const int nnz_Y = base.nnz_Y;
    const int* d_map = source_.d_result_map();   // nullptr → identity
    CudaTimer timer(cs);

    // ① Permute J → Jᵀ values and (re)factorize, unless this driver's own J
    //    was already permuted + factorized since its last solve() (a second
    //    backward on the same forward, e.g. retain_graph=True).
    const bool own_J = (d_J_ext == nullptr);
    const bool need_refactor = !A.factorized || !own_J || A.factorized_for_solve != n_solves_;
    if (need_refactor) {
        _factor_JT(own_J ? thrust::raw_pointer_cast(d_J_values_batch.data()) : d_J_ext, timer);
        A.factorized_for_solve = own_J ? n_solves_ : -1;
    }

    // ② Right-hand side: original order → slot order (non-finite → 0), phantom
    //    slots zero (their base-case Jᵀ then yields λ = 0).
    zero_d(A.d_rhs, cs);
    launch_gather_rows(thrust::raw_pointer_cast(A.d_rhs.data()), d_rhs_orig, d_map,
                       dim_J, n_active_, /*zero_nonfinite=*/true, cs);
    CHK_CUDA_BPF(cudaGetLastError());

    // ③ Solve, drop the identity-row components (see zero_identity_rows_kernel;
    //    the driver is one chunk here -- keep_final_jacobian requires it -- so
    //    the slot table of the forward's chunk 0 is the whole batch) and
    //    scatter back to original order.
    timer.start();
    A.solver.solve();
    A.t_solve += timer.stop_ms();
    ++A.n_solve;
    {
        NrIterBuffers mb{};
        source_.bind_slots(mb, _table_view(/*chunk=*/0),
                           thrust::raw_pointer_cast(base.d_J_outer.data()), cs);
        if (mb.n_mask_rows > 0) {
            zero_identity_rows_kernel<<<(mb.n_mask_rows + BS - 1) / BS, BS, 0, cs>>>(
                thrust::raw_pointer_cast(A.d_sol.data()),
                mb.d_mask_slot, mb.d_mask_row, dim_J, mb.n_mask_rows);
            CHK_CUDA_BPF(cudaGetLastError());
        }
    }
    zero_d(A.d_sol_full, cs);
    launch_scatter_rows(thrust::raw_pointer_cast(A.d_sol_full.data()),
                        thrust::raw_pointer_cast(A.d_sol.data()), d_map,
                        dim_J, n_active_, cs);
    CHK_CUDA_BPF(cudaGetLastError());

    // ④ gen_v contraction (optional).
    if (want_gen_v_grad) {
        if (!A.gen_v_ready) _prepare_gen_v_adjoint(is_vm_fixed_bus);
        const cudaComplexType* d_V_slots;
        if (d_V_ext_orig) {
            A.d_V_ext_slots.resize(static_cast<size_t>(batch_size_) * n_bus);
            launch_gather_rows(thrust::raw_pointer_cast(A.d_V_ext_slots.data()), d_V_ext_orig,
                               d_map, n_bus, n_active_, /*zero_nonfinite=*/false, cs);
            d_V_slots = thrust::raw_pointer_cast(A.d_V_ext_slots.data());
        } else {
            d_V_slots = thrust::raw_pointer_cast(d_V_batch.data());
        }
        const cudaComplexType* d_Y_slots =
            d_Ybus_ext ? d_Ybus_ext : thrust::raw_pointer_cast(d_Ybus_values_batch.data());
        gen_v_adjoint_kernel<<<nr_grid_size((long long)n_active_ * n_bus, BS), BS, 0, cs>>>(
            thrust::raw_pointer_cast(A.d_gvm.data()),
            thrust::raw_pointer_cast(A.d_sol.data()),
            d_V_slots, d_Y_slots,
            thrust::raw_pointer_cast(base.d_Ybus_outer.data()),
            thrust::raw_pointer_cast(base.d_Ybus_inner.data()),
            thrust::raw_pointer_cast(A.d_Ybus_T_pos.data()),
            thrust::raw_pointer_cast(base.d_p_row_of_bus.data()),
            thrust::raw_pointer_cast(base.d_q_row_of_bus.data()),
            thrust::raw_pointer_cast(A.d_is_vm_fixed_bus.data()),
            n_bus, nnz_Y, dim_J, n_active_);
        CHK_CUDA_BPF(cudaGetLastError());
        zero_d(A.d_gvm_full, cs);
        launch_scatter_rows(thrust::raw_pointer_cast(A.d_gvm_full.data()),
                            thrust::raw_pointer_cast(A.d_gvm.data()), d_map,
                            n_bus, n_active_, cs);
        CHK_CUDA_BPF(cudaGetLastError());
    }

    cs.synchronize();
}

// =============================================================================
// Explicit template instantiations
// =============================================================================
// =============================================================================
// reset_physical_outputs / disable_physical_checks  (physical_checks::before_solve)
// =============================================================================
template <typename BatchSource>
void BatchPfDriver<BatchSource>::reset_physical_outputs()
{
    auto reseed = [&](thrust::device_vector<int>& count, thrust::device_vector<int>& truncated) {
        thrust::fill(thrust::cuda::par.on(static_cast<cudaStream_t>(cs)), count.begin(), count.end(), -1);
        thrust::fill(thrust::cuda::par.on(static_cast<cudaStream_t>(cs)), truncated.begin(), truncated.end(), 0);
    };
    if (_bus_q_enabled)          reseed(d_bq_count, d_bq_truncated);
    if (_hvdc_p_enabled)         reseed(d_hp_count, d_hp_truncated);
    if (_gen_p_enabled)          reseed(d_gp_count, d_gp_truncated);
    if (_gen_pv_release_enabled) reseed(d_gr_count, d_gr_truncated);
}

template <typename BatchSource>
void BatchPfDriver<BatchSource>::disable_physical_checks()
{
    _bus_q_enabled          = false;
    _hvdc_p_enabled         = false;
    _gen_p_enabled          = false;
    _gen_pv_release_enabled = false;
    phys_setup_valid_       = false;
}

template struct BatchPfDriver<ContingencyBatch>;
template struct BatchPfDriver<InjectionBatch>;
template struct BatchPfDriver<ScenarioSweepBatch>;