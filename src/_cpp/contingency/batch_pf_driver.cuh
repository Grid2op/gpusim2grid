// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#ifndef BATCH_PF_DRIVER_CUH
#define BATCH_PF_DRIVER_CUH

// =============================================================================
// contingency/batch_pf_driver.cuh
//
// Templated batched-PF chunk driver — shared by N-k contingency analysis and
// the injection sweep.  Parameterised by a small NON-VIRTUAL BatchSource
// policy that owns the per-chunk perturbation:
//
//   ContingencyBatch : tile V + tile Ybus + apply per-element patches.
//                      Sbus is the shared base-case (sbus_stride = 0).
//   InjectionBatch   : tile V only (Ybus tiled once at construction).
//                      Sbus is per-scenario (sbus_stride = n_bus).
//
// All other state (V_batch / Ybus_batch / J / dx / F buffers, cuDSS context,
// SpMV descriptor, linear-solve policy std::variant, residual + branch-flow
// outputs, dimensions, timings) is shared and lives on this class.
//
// The constructor performs:
//   1.  source.cpu_preprocess_ms()  → recorded into t_preprocess_ms_
//   2.  block-diagonal CSR structure upload (outer/inner only)
//   3.  chunk-sized device buffer allocation
//   4.  full-result buffer allocation (V_results + residuals)
//   5.  cuSPARSE block-diagonal SpMV descriptor
//   6.  CudssBatchSolver::initialize  (cuDSS ANALYSIS — once)
//   7.  std::visit policy.initialize_from_base
//   8.  source.initialize(ctx, cs)   — source-specific one-time work
//
// Two schedules (BatchScheduling, see row_status.hpp):
//   chunked (_solve_chunk, per chunk):
//     a.  source.load_slots(ctx, every slot of the chunk, …) + per-slot
//         Newton state (slack_absorbed, controller Q)
//     b.  NrIterBuffers built with source.d_Sbus_ptr() + source.sbus_stride(),
//         source.bind_slots() attaching the per-slot masks / weights / v_set
//     c.  std::visit policy → run_nr_loop<Policy> (nb_iter)
//     d.  _residual_pass (final SpMV + fill_F + per-element ‖F‖∞), then
//         _evict (NaN mask, checks, store V, optional flows)
//   continuous (_solve_continuous): S slots, rounds of nb_iter_per_round
//     iterations; after each, the residual pass, one D→H, the host's
//     decisions, then _evict of the leaving slots and load_slots of the
//     freed ones (next queued rows, else the base case).
//
// Member declaration order is the same as the historic
// ContingencyAnalysisSolver: cs FIRST so it is destroyed LAST.
// =============================================================================

#include "../slack_weight_rows.hpp"   // SlackWeightRows (upload_gen_p_row_weights)
#include <thrust/device_vector.h>
#include <algorithm>
#include <cstring>        // std::memcpy (download_into)
#include <type_traits>

#include "../dtypes.hpp"
#include "../cuda_utils.h"
#include "../cu_complex_utils.h"
#include "../timing_utils.hpp"
#include "../acpf_nr_state.cuh"
#include "../contingency_analysis_helper.hpp"   // ContingencySolverType
#include "bus_q_check_data.hpp"                   // BusQPlanData
#include "gen_p_check_data.hpp"                   // GenPPlanData
#include "gen_pv_release_check_data.hpp"          // GenPvReleasePlanData
#include "physical_checks_data.hpp"               // PhysicalSetupKey
#include "row_status.hpp"                         // BatchScheduling, RowStatus
#include "tail_config.hpp"                        // TailConfig, TailPlan, TailApplied
#include "slot_schedule.cuh"                      // SlotLoadView, SlotTableView, PinnedBuffer
#include "../outer/outer_hook.hpp"                // outer::OuterHook
#include "../outer/device_outer_model.hpp"        // outer::DeviceOuterHook
#include "strategies/cudss_batch_solver.cuh"
#include "strategies/policy_refactor_every.cuh"
#include "strategies/policy_base_case_factors.cuh"
#include "strategies/policy_iter0_only.cuh"
#include "strategies/policy_refactor_every_n.cuh"

#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "Eigen/Core"
#include "Eigen/SparseCore"

struct TailSolve;   // driver.cuh: the linear solve of a continuous run's tail

// -----------------------------------------------------------------------------
// RowFeed -- a dynamic row queue for the continuous schedule (streamed strategies: a
// contingency's strategies released when it finishes). Without one, the rows are the active
// rows 0..n_active-1 in order.
//   next():      an active row ready to load, -1 when none is ready now
//   more():      whether it may still produce rows (ready or pending): the tail waits for false
//   finished():  the active rows that left this round, their results stored on the device (V,
//                residuals, violation counts) -- what it releases next; may synchronize `cs`
// -----------------------------------------------------------------------------
struct RowFeed {
    virtual ~RowFeed() = default;
    virtual int  next() = 0;
    virtual bool more() const = 0;
    virtual void finished(const std::vector<int>& active_rows, cudaStream_t cs) = 0;
};

// -----------------------------------------------------------------------------
// BatchPfDriverContext — non-owning per-chunk view passed to the BatchSource
// hooks.  Plain struct (no templates) to keep BatchSource types decoupled from
// BatchPfDriver's template parameter.
// -----------------------------------------------------------------------------
struct BatchPfDriverContext {
    AcPfNrState&     base;
    cudaComplexType* d_V_batch;             // [batch_size × n_bus]
    cudaComplexType* d_Ybus_values_batch;   // [batch_size × nnz_Y]
    int              batch_size;
    int              n_bus;
    int              nnz_Y;
};

// -----------------------------------------------------------------------------
// check_continuous_scheduling — what the continuous schedule refuses, checked
// by the sessions BEFORE they build a driver (no cuDSS ANALYSIS is paid for a
// configuration that then throws) and again by the driver itself:
//   • direct_iter0_only: it factorizes J at the first iteration of a chunk and
//     reuses it for the whole solve, which assumes every slot starts together
//     (run_nr_loop's begin_chunk() runs on every round);
//   • direct_refactor_every_n: its period counts the batch's iterations, not a
//     row's, so a row's trajectory would depend on the other slots;
//   • a non-uniform cuDSS mode (GPUSIM2GRID_USE_BLOCKDIAG / _BATCH_MODE): they
//     re-analyse per chunk in CudssBatchSolver::begin_chunk();
//   • nb_iter_per_round < 1, nb_iter < 1, a non-positive / non-finite tol.
// Throws std::invalid_argument (ValueError in Python).
// -----------------------------------------------------------------------------
inline void check_continuous_scheduling(ContingencySolverType strategy,
                                        int nb_iter, int nb_iter_per_round, double tol)
{
    if (strategy == ContingencySolverType::DirectIter0Only)
        throw std::invalid_argument(
            "scheduling='continuous' does not support strategy 'direct_iter0_only' (it "
            "factorizes J once per chunk, assuming every slot starts together)");
    if (strategy == ContingencySolverType::DirectRefactorEveryN)
        throw std::invalid_argument(
            "scheduling='continuous' does not support strategy 'direct_refactor_every_n' "
            "(its period counts the batch's iterations, not a row's)");
    if (!cudss_mode_is_uniform(cudss_batch_mode_from_env()))
        throw std::invalid_argument(
            "scheduling='continuous' needs cuDSS's uniform batch mode (unset "
            "GPUSIM2GRID_USE_BLOCKDIAG / GPUSIM2GRID_USE_BATCH_MODE)");
    if (nb_iter < 1)
        throw std::invalid_argument("scheduling='continuous': nb_iter (the per-row budget) must be >= 1");
    if (nb_iter_per_round < 1)
        throw std::invalid_argument("scheduling='continuous': nb_iter_per_round must be >= 1");
    if (!(tol > 0.) || !std::isfinite(tol))
        throw std::invalid_argument("scheduling='continuous': tol must be a positive finite number");
}

// -----------------------------------------------------------------------------
// check_low_rank_strategy -- own_lu_top's low-rank first steps
// (OwnLuOptions.low_rank) read J at the solve: it must be the one that was
// factorized. 'direct_refactor_every_n' fills a new J at every iteration and
// factorizes it every N. Throws std::invalid_argument (ValueError in Python).
// -----------------------------------------------------------------------------
inline void check_low_rank_strategy(LinearSolver linear_solver, ContingencySolverType strategy,
                                    const OwnLuConfig& own_lu)
{
#ifdef GPUSIM2GRID_HAVE_TOP_LU
    if (linear_solver == LinearSolver::OwnLu && strategy == ContingencySolverType::DirectRefactorEveryN
        && sizeof(cuda_real_type) == 8 && own_lu.top != 0 && own_lu.low_rank != 0)
        throw std::invalid_argument(
            "strategy 'direct_refactor_every_n' is not supported with the own LU's low-rank first steps "
            "(linear_solver_options low_rank=True, or GPUSIM2GRID_OWN_LU_LOWRANK=1: they need the J of the "
            "last factorization, this strategy refills it at every iteration): turn them off or use another "
            "strategy");
#else
    (void)linear_solver; (void)strategy; (void)own_lu;
#endif
}

// -----------------------------------------------------------------------------
// check_outer_loops_scheduling -- what the outer loops need of the schedule, by
// design (not planned to change): scheduling='continuous', since a row the loops
// change is re-solved in its own slot while the other slots go on, which a
// chunk (every row the same nb_iter iterations) cannot do; and
// nb_iter_per_round == 1, since each inner solve must stop at the iteration
// lightsim2grid's does, so that the loops decide on the same state.
// Throws std::invalid_argument (ValueError in Python).
// -----------------------------------------------------------------------------
inline void check_outer_loops_scheduling(const char* session, bool continuous, int nb_iter_per_round)
{
    if (!continuous)
        throw std::invalid_argument(
            std::string(session) + ": the outer loops run on scheduling='continuous' only, by "
            "design (a row the loops change is re-solved in its own slot while the others go "
            "on, which a chunk cannot do); 'chunked' is not supported and is not planned to be");
    if (nb_iter_per_round != 1)
        throw std::invalid_argument(
            std::string(session) + ": the outer loops need nb_iter_per_round=1, by design (each "
            "inner solve must stop at the iteration lightsim2grid's does, so that the loops "
            "decide on the same state); other values are not supported and are not planned to be");
}

// -----------------------------------------------------------------------------
// BatchAdjoint — the batched transposed system Jᵀ λ = x̄ (one per batch slot),
// built LAZILY by BatchPfDriver::solve_JT_batch on its first call and reused
// by every later call (requirements: nothing exists until the first backward;
// later backward calls only permute values, REFACTORIZE and SOLVE).
//
// cuDSS (0.8) has no transposed-solve mode, so Jᵀ is an explicit second
// uniform-batch system over the SAME capacity: its CSR skeleton is the
// transpose of the shared J skeleton (host counting sort, once), and its
// values are J's values permuted through d_J_to_JT (JT_values[map[i]] =
// J_values[i]) by one kernel per call. Everything is sized by the driver's
// fixed capacity (batch_size_), so it survives replace_source() and dies with
// the driver.
// -----------------------------------------------------------------------------
struct BatchAdjoint {
    CudssBatchSolver solver;                       // own cuDSS context + ANALYSIS

    thrust::device_vector<int>            d_JT_outer;    // [dim_J + 1]
    thrust::device_vector<int>            d_JT_inner;    // [nnz_J]
    thrust::device_vector<int>            d_J_to_JT;     // [nnz_J] position map
    thrust::device_vector<cuda_real_type> d_JT_values;   // [capacity × nnz_J]
    thrust::device_vector<cuda_real_type> d_rhs;         // [capacity × dim_J], slot order
    thrust::device_vector<cuda_real_type> d_sol;         // [capacity × dim_J], slot order
    thrust::device_vector<cuda_real_type> d_sol_full;    // [n_contingencies × dim_J], original order

    // gen_v adjoint (dS/dVm column contraction at Vm-fixed buses), built on
    // the first call that asks for it.
    bool                                   gen_v_ready = false;
    thrust::device_vector<int>             d_Ybus_T_pos;      // [nnz_Y] position of (j,i) for entry (i,j)
    thrust::device_vector<char>            d_is_vm_fixed_bus; // [n_bus]
    thrust::device_vector<cudaComplexType> d_V_ext_slots;     // [capacity × n_bus] snapshot-mode scratch
    thrust::device_vector<cuda_real_type>  d_gvm;             // [capacity × n_bus], slot order
    thrust::device_vector<cuda_real_type>  d_gvm_full;        // [n_contingencies × n_bus], original order

    bool factorized           = false;
    int  factorized_for_solve = -1;   // driver n_solves_ whose own J was last permuted+refactored

    // Counters / timings (cumulative over the driver's life; surfaced through
    // BatchTimings by the sessions). t_rebuild_J: continuous schedule only,
    // the reload of each adjoint chunk's rows + J at their converged V.
    int    n_analysis = 0, n_factorize = 0, n_refactorize = 0, n_solve = 0;
    double t_build_ms = 0.;
    TimingEntry t_first_factorize, t_refactorize, t_solve, t_rebuild_J;
};

// =============================================================================
// BatchPfDriver<BatchSource>
// =============================================================================
template <typename BatchSource>
struct BatchPfDriver {

    // -------------------------------------------------------------------------
    // CUDA stream  (declared FIRST — destroyed LAST)
    // -------------------------------------------------------------------------
    CudaStream cs;

    // -------------------------------------------------------------------------
    // Reference to base-case state (not owned; must outlive this object)
    // -------------------------------------------------------------------------
    AcPfNrState& base;

    // -------------------------------------------------------------------------
    // Per-element batch source (owned by value — moved in at construction)
    // -------------------------------------------------------------------------
    BatchSource source_;

    // -------------------------------------------------------------------------
    // Dimensions
    //
    // n_contingencies is the count of batch elements; kept under this name
    // for backwards compatibility with the existing public surface
    // (ContingencyAnalysisSession reads it; BatchTimings exposes it).
    // For the injection sweep it is n_scenarios.
    // -------------------------------------------------------------------------
    int n_contingencies = 0;   // size of the result buffers (full set)
    int n_active_       = 0;    // systems actually solved (disconnected dropped)
    int batch_size_     = 0;
    int nb_iter_        = 0;
    int n_chunks_       = 0;    // ceil(n_active_ / batch_size_)

    // -------------------------------------------------------------------------
    // One-time construction timings (wall-clock ms)
    //
    //   t_analysis_ms_    — cuDSS ANALYSIS + policy init ONLY.
    //   t_context_init_ms_ — cuDSS handle/config/data creation, split out of
    //                       t_analysis_ms_: on the first cuDSS use in a process
    //                       this is dlopen + JIT of the backend, size-
    //                       independent one-time cost, not analysis work.
    //   t_source_init_ms_ — source-specific one-time GPU setup (split out of
    //                       what used to be bundled into t_analysis_ms_): see
    //                       BatchSource::initialize().
    // -------------------------------------------------------------------------
    double t_preprocess_ms_       = 0.;
    double t_alloc_ms_            = 0.;
    double t_analysis_ms_         = 0.;
    double t_context_init_ms_     = 0.;
    double t_source_init_ms_      = 0.;
    double t_branch_data_upload_ms_ = 0.;   // set by set_branch_data()
    double t_violation_setup_ms_    = 0.;   // set by set_violation_limits()

    // -------------------------------------------------------------------------
    // Block-diagonal Ybus structure (outer/inner only — values tiled per chunk)
    // -------------------------------------------------------------------------
    thrust::device_vector<int> d_Ybus_batch_outer;
    thrust::device_vector<int> d_Ybus_batch_inner;

    // -------------------------------------------------------------------------
    // Chunk-sized working buffers
    // -------------------------------------------------------------------------
    thrust::device_vector<cudaComplexType> d_V_batch;
    thrust::device_vector<cudaComplexType> d_Ybus_values_batch;
    thrust::device_vector<cudaComplexType> d_Ibus_batch;
    thrust::device_vector<cuda_real_type>  d_F_batch;
    thrust::device_vector<cuda_real_type>  d_dx_batch;
    thrust::device_vector<cuda_real_type>  d_J_values_batch;

    // Per-batch-slot augmented-feature running state (empty when the feature is
    // inactive). The shared single-system feature data (slack weights, HVDC/VC
    // arrays, feature positions) lives on `base` and is pointed to directly.
    thrust::device_vector<cuda_real_type>  d_slack_absorbed_batch;  // [batch_size]
    thrust::device_vector<cuda_real_type>  d_vc_q_batch;            // [batch_size * n_vc_ctrl]

    // NR step-scaling (MaxVoltageChange) config + per-batch-slot scratch
    // (empty unless scaling_max_voltage_change_ is on). Each slot gets its own
    // alpha from its own max|dtheta|/max|dvm| -- see run_nr_loop's own doc.
    bool                                    scaling_max_voltage_change_ = false;
    cuda_real_type                          max_dVa_ = static_cast<cuda_real_type>(0.5);
    cuda_real_type                          max_dVm_ = static_cast<cuda_real_type>(0.1);
    thrust::device_vector<cuda_real_type>   d_scale_max_dtheta_batch;  // [batch_size]
    thrust::device_vector<cuda_real_type>   d_scale_max_dvm_batch;     // [batch_size]

    // -------------------------------------------------------------------------
    // Full result buffers
    // -------------------------------------------------------------------------
    thrust::device_vector<cudaComplexType> d_V_results;
    thrust::device_vector<cuda_real_type>  d_residuals;

    // -------------------------------------------------------------------------
    // download_into — D→H copy of the first n entries of a device vector into
    // the caller's host array (the sessions' get_*() results), converting to
    // the Eigen-side type. Pipelined through a pinned staging buffer (reused
    // across calls and runs): ~2 MB chunks alternate between its two halves,
    // so the DMA of chunk k+1 runs while the host moves chunk k into dst. A
    // pageable copy would go through the driver's own bounce buffer at a
    // fraction of the bus bandwidth, and fault every page of dst on the way.
    // Stream-ordered after everything already queued on cs.
    // -------------------------------------------------------------------------
    mutable PinnedHostBuffer h_staging_;
    mutable CudaEvent        download_ev_[2];
    template <typename D, typename T>
    void download_into(D* dst, std::size_t n, const thrust::device_vector<T>& d_src) const
    {
        if (n > d_src.size())
            throw std::runtime_error("[batch_pf] download_into: more entries asked than stored");
        if (n == 0) return;
        const std::size_t chunk   = std::max<std::size_t>(1, (std::size_t(2) << 20) / sizeof(T));
        const std::size_t n_chunk = (n + chunk - 1) / chunk;
        T* stage = static_cast<T*>(h_staging_.reserve(2 * chunk * sizeof(T)));
        const T* src = thrust::raw_pointer_cast(d_src.data());
        auto issue = [&](std::size_t k) {
            const std::size_t off = k * chunk, cnt = std::min(chunk, n - off);
            cudaError_t err = cudaMemcpyAsync(
                stage + (k % 2) * chunk, src + off, cnt * sizeof(T),
                cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(cs));
            if (err != cudaSuccess)
                throw std::runtime_error(
                    std::string("[batch_pf] download_into: ") + cudaGetErrorString(err));
            download_ev_[k % 2].record(static_cast<cudaStream_t>(cs));
        };
        issue(0);
        if (n_chunk > 1) issue(1);
        for (std::size_t k = 0; k < n_chunk; ++k) {
            download_ev_[k % 2].synchronize();
            const std::size_t off = k * chunk, cnt = std::min(chunk, n - off);
            const T* h = stage + (k % 2) * chunk;
            // Same layout (FP64: double / std::complex<double> vs double /
            // double2): a plain copy. FP32: widened element by element.
            if (sizeof(D) == sizeof(T) && std::is_same<eigen_real_type, cuda_real_type>::value) {
                std::memcpy(static_cast<void*>(dst + off), h, cnt * sizeof(T));
            } else {
                for (std::size_t i = 0; i < cnt; ++i) dst[off + i] = to_host_value<D>(h[i]);
            }
            if (k + 2 < n_chunk) issue(k + 2);   // that half is free again
        }
    }
    template <typename D>
    static D to_host_value(cuda_real_type v) { return static_cast<D>(v); }
    template <typename D>
    static D to_host_value(const cudaComplexType& v) {
        return D(static_cast<eigen_real_type>(v.x), static_cast<eigen_real_type>(v.y));
    }

    // -------------------------------------------------------------------------
    // Optional branch-flow outputs (only meaningful for contingency-style
    // features that mutate topology).  Both InjectionBatch and ContingencyBatch
    // can co-exist with this: InjectionBatch simply never calls set_branch_data.
    //
    // _has_branch_admittances : the O(n_branches) admittance arrays below
    //                           (+ d_bus_vn_kv) are uploaded and ready. Set by
    //                           upload_branch_admittances(); enough for the
    //                           fused compute_limit_violations kernel.
    // _has_branch_data        : ALSO the dense O(n_contingencies*n_branches)
    //                           d_or_amps_results/d_ex_amps_results are
    //                           allocated (set_branch_data() only). Gates step
    //                           ⑥'s full-batch flow kernel in _solve_chunk —
    //                           unchanged meaning from before this split.
    // -------------------------------------------------------------------------
    bool _has_branch_admittances = false;
    bool _has_branch_data        = false;
    int  n_branches_      = 0;
    // a multi-grid batch (upload_snapshot_branch_admittances): the branch and bus arrays hold
    // n_snap_ grids' values one after the other, a slot reading its own grid's (d_slot_snap)
    int  n_snap_          = 1;
    long long snap_bus_stride_    = 0;
    long long snap_branch_stride_ = 0;

    thrust::device_vector<int>             d_branch_from;
    thrust::device_vector<int>             d_branch_to;
    thrust::device_vector<cudaComplexType> d_yff_eff;
    thrust::device_vector<cudaComplexType> d_yft_eff;
    thrust::device_vector<cudaComplexType> d_ytf_eff;
    thrust::device_vector<cudaComplexType> d_ytt_eff;
    thrust::device_vector<cuda_real_type>  d_base_current_A;      // [n_branches], origin-bus nominal kV base
    thrust::device_vector<cuda_real_type>  d_base_current_ex_A;   // [n_branches], extremity-bus nominal kV base
    thrust::device_vector<cuda_real_type>  d_bus_vn_kv;   // [n_bus], per-bus nominal kV

    thrust::device_vector<cuda_real_type>  d_or_amps_results;
    thrust::device_vector<cuda_real_type>  d_ex_amps_results;

    // -------------------------------------------------------------------------
    // compute_limit_violations (opt-in; fused per-chunk voltage/current check).
    // All sized O(n_contingencies) or O(n_contingencies * K) — bounded, never
    // O(n_contingencies * n_branches) or O(n_contingencies * n_bus). Allocated
    // only by set_violation_limits(); untouched (empty) otherwise.
    // -------------------------------------------------------------------------
    bool           _fused_violations_enabled = false;
    int            violation_capacity_       = 0;   // K
    cuda_real_type violation_tol_            = 0;
    cuda_real_type violation_rel_tol_        = 0;   // violation_rel_tol (relative margin past a limit)
    int            n_lines_                  = 0;   // branch ordering split (lines-then-trafos)

    thrust::device_vector<cuda_real_type> d_bus_vmin_kv;         // [n_bus]
    thrust::device_vector<cuda_real_type> d_bus_vmax_kv;         // [n_bus]
    thrust::device_vector<cuda_real_type> d_branch_limit_a1_ka;  // [n_branches]
    thrust::device_vector<cuda_real_type> d_branch_limit_a2_ka;  // [n_branches]

    // Compact per-contingency output, size n_contingencies * K (SoA, matching
    // this file's convention of separate typed device vectors over a packed
    // struct array).
    thrust::device_vector<int>            d_viol_element_type;
    thrust::device_vector<int>            d_viol_element_id;
    thrust::device_vector<int>            d_viol_side;
    thrust::device_vector<int>            d_viol_type;
    thrust::device_vector<cuda_real_type> d_viol_value;
    thrust::device_vector<cuda_real_type> d_viol_limit;
    thrust::device_vector<int>            d_violation_count;      // [n_contingencies]; -1 = not simulated, else 0..K
    thrust::device_vector<int>            d_violation_truncated;  // [n_contingencies]; 0/1
    // check_limit_violations_kernel's per-slot scratch (the records it collects
    // before ranking them): [3 * n_slots * 3K] real, [n_slots * 3K] int, grown
    // in _evict to the launch's slot count
    thrust::device_vector<cuda_real_type> d_viol_scratch_real_;
    thrust::device_vector<int>            d_viol_scratch_key_;

    // TRUE, uncapped per-type violation totals -- [n_contingencies]; -1 = not
    // simulated, else the exact count (independent of violation_capacity/K,
    // unlike d_violation_count above which is capped at K).
    thrust::device_vector<int>            d_violation_count_low_voltage;
    thrust::device_vector<int>            d_violation_count_high_voltage;
    thrust::device_vector<int>            d_violation_count_current;

    // -------------------------------------------------------------------------
    // compute_physical_violations (opt-in; per-bus reactive-capability check,
    // lightsim2grid PR #206 parity -- see bus_q_check_data.hpp and
    // check_bus_q_violations_kernel). Plan arrays are O(n_check), outputs
    // O(n_contingencies * K_q). Allocated only by set_bus_q_check().
    // -------------------------------------------------------------------------
    bool           _bus_q_enabled     = false;
    int            bus_q_n_check_     = 0;
    int            bus_q_capacity_    = 0;   // K_q
    int            bus_q_n_gen_       = 0;   // columns of d_bq_gen_off_ (0 = none)
    cuda_real_type bus_q_tol_mvar_    = 0;
    cuda_real_type bus_q_sn_mva_      = 0;
    cuda_real_type bus_q_residual_tol_ = 0;  // row gate (a non-converged row reports nothing)
    // Non-owning: the session owns the (n_contingencies x n_gen) uint8 mask,
    // ORIGINAL row order (ScenarioSweep generator contingencies); nullptr = none.
    const unsigned char* d_bq_gen_off_ = nullptr;
    double         t_bus_q_setup_ms_  = 0.;
    // entries a row does not check (upload_bus_q_row_skip), ORIGINAL row
    // order, [n_contingencies * n_check]; empty = every entry on every row
    thrust::device_vector<unsigned char>  d_bq_row_skip;
    int            bus_q_skip_stride_ = 0;

    thrust::device_vector<int>            d_bq_bus_solver, d_bq_n_fixed, d_bq_gen_start, d_bq_gen_id;
    thrust::device_vector<cuda_real_type> d_bq_qmin_fixed, d_bq_qmax_fixed, d_bq_bmin_sum, d_bq_bmax_sum,
                                          d_bq_gen_qmin, d_bq_gen_qmax;
    thrust::device_vector<int>            d_bq_out_bus_id, d_bq_out_type;     // [n_contingencies * K_q]
    thrust::device_vector<cuda_real_type> d_bq_out_value, d_bq_out_limit;
    thrust::device_vector<int>            d_bq_count;        // [n_contingencies]; -1 = never simulated, else 0..K_q
    thrust::device_vector<int>            d_bq_truncated;    // [n_contingencies]; 0/1
    // the base ("n") case's own report (run_bus_q_check_n): one slot
    thrust::device_vector<int>            d_bq_n_bus_id, d_bq_n_type;         // [K_q]
    thrust::device_vector<cuda_real_type> d_bq_n_value, d_bq_n_limit;
    thrust::device_vector<int>            d_bq_n_count, d_bq_n_truncated;     // [1]

    // -------------------------------------------------------------------------
    // compute_physical_violations (opt-in; droop P-saturation check, see
    // check_hvdc_p_violations_kernel). The per-line data is the base state's
    // own HVDC arrays; only the outputs live here, O(n_contingencies * K_p).
    // -------------------------------------------------------------------------
    bool           _hvdc_p_enabled      = false;
    int            hvdc_p_capacity_     = 0;   // K_p
    cuda_real_type hvdc_p_tol_pu_       = 0;   // tol_mw / sn_mva
    cuda_real_type hvdc_p_sn_mva_       = 0;
    cuda_real_type hvdc_p_residual_tol_ = 0;
    double         t_hvdc_p_setup_ms_   = 0.;

    thrust::device_vector<int>            d_hp_out_hvdc_id, d_hp_out_side, d_hp_out_type;  // [n_contingencies * 2 * K_p]
    thrust::device_vector<cuda_real_type> d_hp_out_value, d_hp_out_limit;
    thrust::device_vector<int>            d_hp_count;        // [n_contingencies]; -1 = never simulated, else 0..K_p
    thrust::device_vector<int>            d_hp_truncated;    // [n_contingencies]; 0/1
    thrust::device_vector<int>            d_hp_n_hvdc_id, d_hp_n_side, d_hp_n_type;        // [2 * K_p]
    thrust::device_vector<cuda_real_type> d_hp_n_value, d_hp_n_limit;
    thrust::device_vector<int>            d_hp_n_count, d_hp_n_truncated;     // [1]

    // -------------------------------------------------------------------------
    // compute_physical_violations (opt-in; per-machine active power of the
    // distributed slack, lightsim2grid's GenPCheck.hpp parity -- see
    // gen_p_check_data.hpp and check_gen_p_violations_kernel). The plan's
    // participants are regrouped per bus at upload (CSR over the distinct
    // participating buses, d_gp_part_*; d_gp_bus_slot maps an entry to its
    // bus' group, -1 when no participant stands there). Outputs
    // O(n_contingencies * K_g). Allocated only by set_gen_p_check().
    // -------------------------------------------------------------------------
    bool           _gen_p_enabled       = false;
    int            gen_p_n_entries_     = 0;
    int            gen_p_n_part_bus_    = 0;
    int            gen_p_capacity_      = 0;   // K_g
    int            gen_p_n_gen_         = 0;   // columns of d_gp_gen_off_ (0 = none)
    int            gen_p_target_stride_ = 0;   // columns of d_gp_targets (0 = base targets)
    cuda_real_type gen_p_tol_mw_        = 0;
    cuda_real_type gen_p_sn_mva_        = 0;
    cuda_real_type gen_p_residual_tol_  = 0;
    const unsigned char* d_gp_gen_off_  = nullptr;   // non-owning, like d_bq_gen_off_
    double         t_gen_p_setup_ms_    = 0.;

    thrust::device_vector<int>            d_gp_el_type, d_gp_el_id, d_gp_bus_solver, d_gp_bus_slot;
    thrust::device_vector<cuda_real_type> d_gp_weight, d_gp_min_p, d_gp_max_p, d_gp_target_base;
    thrust::device_vector<int>            d_gp_part_bus, d_gp_part_start, d_gp_part_el_type, d_gp_part_el_id;
    thrust::device_vector<cuda_real_type> d_gp_part_weight;
    // per-row set-points of the plan's entries (upload_gen_p_targets), ORIGINAL
    // row order, [n_contingencies * n_entries]; empty = base targets everywhere
    thrust::device_vector<cuda_real_type> d_gp_targets;
    // redistribute_slack: the units a row's pre-pass saturated take no share
    // (upload_gen_p_no_share), per container id, ORIGINAL row order,
    // [n_contingencies * n_gen] / [n_contingencies * n_sto]; empty = none
    thrust::device_vector<unsigned char>  d_gp_no_share_gen, d_gp_no_share_sto;
    int            gen_p_ns_gen_ = 0, gen_p_ns_sto_ = 0;
    // ScenarioSweep set_gen_slack_weights: per row, the raw weights of some units
    // (upload_gen_p_row_weights): per container id its column (-1: none), and
    // [n_contingencies * n_cols] ORIGINAL row order (NaN: the plan's); empty = none
    thrust::device_vector<int>            d_gp_rw_gen_col, d_gp_rw_sto_col;
    thrust::device_vector<cuda_real_type> d_gp_rw_gen, d_gp_rw_sto;
    int            gen_p_rw_gen_n_ = 0, gen_p_rw_sto_n_ = 0, gen_p_rw_gen_stride_ = 0, gen_p_rw_sto_stride_ = 0;
    thrust::device_vector<int>            d_gp_out_element_type, d_gp_out_element_id, d_gp_out_type;  // [n_contingencies * K_g]
    thrust::device_vector<cuda_real_type> d_gp_out_value, d_gp_out_limit;
    thrust::device_vector<int>            d_gp_count;        // [n_contingencies]; -1 = never simulated, else 0..K_g
    thrust::device_vector<int>            d_gp_truncated;    // [n_contingencies]; 0/1
    thrust::device_vector<int>            d_gp_n_element_type, d_gp_n_element_id, d_gp_n_type;  // [K_g]
    thrust::device_vector<cuda_real_type> d_gp_n_value, d_gp_n_limit;
    thrust::device_vector<int>            d_gp_n_count, d_gp_n_truncated;     // [1]

    // -------------------------------------------------------------------------
    // compute_physical_violations (opt-in; PQ -> PV release of the generators
    // flagged as pinned at a reactive limit, lightsim2grid's GenPvReleaseCheck
    // parity -- see gen_pv_release_check_data.hpp and
    // check_gen_pv_release_violations_kernel). Plan arrays O(n_entries),
    // outputs O(n_contingencies * K_r). Allocated only by
    // set_gen_pv_release_check().
    // -------------------------------------------------------------------------
    bool           _gen_pv_release_enabled      = false;
    int            gen_pv_release_n_entries_    = 0;
    int            gen_pv_release_capacity_     = 0;   // K_r
    int            gen_pv_release_n_gen_        = 0;   // columns of d_gr_gen_off_ (0 = none)
    int            gen_pv_release_target_stride_ = 0;  // columns of d_gr_targets (0 = base targets)
    cuda_real_type gen_pv_release_tol_vm_pu_    = 0;
    cuda_real_type gen_pv_release_residual_tol_ = 0;
    const unsigned char* d_gr_gen_off_          = nullptr;   // non-owning, like d_bq_gen_off_
    double         t_gen_pv_release_setup_ms_   = 0.;

    thrust::device_vector<int>            d_gr_gen_id, d_gr_reg_bus, d_gr_gen_bus, d_gr_at_min;
    thrust::device_vector<cuda_real_type> d_gr_target_base, d_gr_vn_kv;
    // the element of each entry (GENERATOR / SVC), empty = every entry a generator; and
    // whether an SVC entry is of the standby check, empty = none
    thrust::device_vector<int>            d_gr_el_type, d_gr_standby, d_gr_side;
    // per-row targets of the plan's entries (upload_gen_pv_release_targets),
    // ORIGINAL row order, [n_contingencies * n_entries]; empty = base targets
    thrust::device_vector<cuda_real_type> d_gr_targets;
    // entries a row does not check (upload_gen_pv_release_row_skip), same
    // layout; empty = every entry on every row
    thrust::device_vector<unsigned char>  d_gr_row_skip;
    int            gen_pv_release_skip_stride_ = 0;
    thrust::device_vector<int>            d_gr_out_gen_id, d_gr_out_type;     // [n_contingencies * K_r]
    thrust::device_vector<int>            d_gr_out_el_type, d_gr_out_side;    // [n_contingencies * K_r]
    thrust::device_vector<cuda_real_type> d_gr_out_value, d_gr_out_limit;
    thrust::device_vector<int>            d_gr_count;        // [n_contingencies]; -1 = never simulated, else 0..K_r
    thrust::device_vector<int>            d_gr_truncated;    // [n_contingencies]; 0/1
    thrust::device_vector<int>            d_gr_n_gen_id, d_gr_n_type;         // [K_r]
    thrust::device_vector<int>            d_gr_n_el_type, d_gr_n_side;        // [K_r]
    thrust::device_vector<cuda_real_type> d_gr_n_value, d_gr_n_limit;
    thrust::device_vector<int>            d_gr_n_count, d_gr_n_truncated;     // [1]

    // -------------------------------------------------------------------------
    // cuSPARSE batched SpMV
    // -------------------------------------------------------------------------
    CuSpMV spmv_batch;

    // -------------------------------------------------------------------------
    // Linear solver + NR policy variant
    // -------------------------------------------------------------------------
    CudssBatchSolver linear_solver_;

    std::variant<PolicyRefactorEvery,
                 PolicyBaseCaseFactors,
                 PolicyIter0Only,
                 PolicyRefactorEveryN> policy_;

    // -------------------------------------------------------------------------
    // The tail of a continuous run (contingency/tail_config.hpp; docs/dev_notes/
    // outer_loops_performance.md, step 3). Once the queue is empty, the live
    // rows are moved into the first slots (_compact_tail) and the rounds run
    // on those slots only: the Newton kernels, a prefix SpMV and the linear
    // solve -- with cuDSS on one more handle analysed for group_size matrices,
    // cycled over the groups (TailSolve); with the own LU on its forward
    // solver's active prefix, one call (no second solver). Each solver has its
    // own settings (TailConfig::cudss / ::own_lu), make_tail_plan resolves the
    // one of the run's solver and tail_slots the slot counts. Only with
    // PolicyRefactorEvery. Public and set per run like nb_iter_per_round_
    // (the sessions patch it); the handle and the prefix SpMV are built on the
    // first tail round that needs them and kept for the driver's life.
    // tail_applied_: what the last run did (the run options report).
    // -------------------------------------------------------------------------
    TailConfig  tail_;
    TailApplied tail_applied_;
    std::unique_ptr<CudssBatchSolver> tail_solver_;   // analysed for tail_solver_G_ matrices (cuDSS only)
    int                               tail_solver_G_ = 0;
    std::unique_ptr<CuSpMV>           spmv_tail_;     // over the first spmv_tail_n_ slots
    int                               spmv_tail_n_ = 0;
    CuSpMV*                           spmv_live_ = nullptr;   // the rounds' SpMV, null = spmv_batch
    CuSpMV& _spmv() { return spmv_live_ != nullptr ? *spmv_live_ : spmv_batch; }

    // cuDSS analysis config, retained so the lazily built adjoint context
    // (BatchAdjoint) analyses Jᵀ with the same choices as the forward.
    ReorderingAlg   reordering_alg_    = ReorderingAlg::Default;
    MatchingAlg     matching_alg_      = MatchingAlg::None;
    PivotEpsilonAlg pivot_epsilon_alg_ = PivotEpsilonAlg::Default;
    int             ir_n_steps_        = 0;   // CUDSS_CONFIG_IR_N_STEPS, forward and adjoint
    LinearSolver    linear_solver_kind_ = LinearSolver::Cudss;   // forward, tail and adjoint
    OwnLuConfig     own_lu_cfg_;                                 // linear_solver_options (forward, adjoint)
    DiagnosticsConfig diag_cfg_;                                 // diagnostics= (every batch solver)
    // The order every batch solver gets: the own LU's (AcPfNrState::own_lu_perm,
    // chosen on the host from reordering_alg), else cuDSS's user permutation.
    const std::vector<int>* _solver_perm() const
    {
        return linear_solver_kind_ == LinearSolver::OwnLu ? &base.own_lu_perm(reordering_alg_)
                                                           : base.user_perm(reordering_alg_);
    }

    // -------------------------------------------------------------------------
    // Persistence / adjoint state
    //
    //   keep_final_jacobian_ : chunked schedule: after the NR loop of a chunk,
    //                          refill d_J_values_batch at the CONVERGED V (the
    //                          loop leaves J(V_{nb_iter-1}) behind). Only one
    //                          chunk may be solved then (only the last chunk's
    //                          J survives in the chunk buffer) -- solve()
    //                          throws otherwise. Set by the differentiable
    //                          wrapper. No effect on a continuous solve: its
    //                          adjoint rebuilds each row's J (see
    //                          solve_JT_batch).
    //   n_solves_            : solve() calls on this driver; the adjoint keys
    //                          its "J already permuted + refactored" cache on it.
    //   last_continuous_     : the schedule of the last solve() (the adjoint
    //                          path follows it, whatever scheduling_ says now).
    //   adjoint_             : null until the first solve_JT_batch().
    // -------------------------------------------------------------------------
    bool keep_final_jacobian_ = false;
    int  n_solves_            = 0;
    bool last_continuous_     = false;
    std::unique_ptr<BatchAdjoint> adjoint_;

    // -------------------------------------------------------------------------
    // Scheduling (see row_status.hpp and docs/dev_notes/continuous_batching.md)
    //
    //   scheduling_         : Chunked (default) or Continuous.
    //   nb_iter_per_round_  : k, the Newton iterations every slot runs between
    //                         two convergence checks (Continuous only).
    //   tol_                : a row has converged when ||F||inf < tol_. In
    //                         Continuous mode it decides when a row leaves; in
    //                         both it decides the reported RowStatus.
    //   nb_iter_            : Chunked: the iterations every row runs.
    //                         Continuous: the per-row budget -- a row leaves at
    //                         the first check with iterations >= nb_iter_, so
    //                         it runs up to ceil(nb_iter_/k)*k of them.
    // Public and set per run like nb_iter_ (the sessions patch them).
    // -------------------------------------------------------------------------
    BatchScheduling scheduling_        = BatchScheduling::Chunked;
    int             nb_iter_per_round_ = 1;
    double          tol_               = 1e-8;

    // Per-row outcome of the last solve(), ORIGINAL row order, sized
    // n_contingencies: iterations run (Chunked: nb_iter_) and RowStatus.
    std::vector<int> row_iters_;
    std::vector<int> row_status_;

    // -------------------------------------------------------------------------
    // Outer loops (outer/outer_hook.hpp, docs/dev_notes/continuous_batching.md
    // Part B): null, or the model deciding on every converged row. Continuous
    // scheduling only. Not owned: the session keeps it alive across solve().
    // A row stays in its slot until the model is done with it: when its loops
    // act, the slot's control state is rewritten and the row re-solved in
    // place, from its converged V. row_iters_ then holds the iterations of the
    // row's LAST inner solve.
    // -------------------------------------------------------------------------
    outer::OuterHook* outer_hook_ = nullptr;
    // A dynamic row queue (RowFeed): continuous scheduling only. Not owned.
    RowFeed* row_feed_ = nullptr;
    // The batched adjoint through the outer loops (lightsim2grid's: the last inner solve of
    // each row, every decision of its loops held): when set, a continuous solve() with a model
    // keeps, per active row, the per-slot state that row's last Jacobian was built with -- the
    // pins, held controllers, v_set, hvdc regimes, the distributed slack's weights, the
    // BranchControl / ShuntControl state and the blocks they stamped (_oa_save, at eviction) --
    // and _solve_JT_rebuilt puts it back into the slots (_oa_load) before refilling J.
    bool keep_outer_adjoint_ = false;

    // -------------------------------------------------------------------------
    // Constructor
    // -------------------------------------------------------------------------
    //   base_state       — must outlive this object; cuDSS ANALYSIS already done.
    //   source           — moved into source_; its initialize(ctx, cs) is invoked
    //                      once construction reaches the GPU-setup phase.
    //   n_elements       — total contingencies / scenarios in this run.
    //   batch_size       — systems per chunk.
    //   nb_iter          — fixed NR iterations per chunk.
    //   strategy_type    — selects which Policy alternative emplaces into policy_.
    //   refactor_period  — for DirectRefactorEveryN.
    //   reordering_alg   — CUDSS_CONFIG_REORDERING_ALG for the batch ANALYSIS.
    //   matching_alg     — CUDSS_CONFIG_MATCHING_ALG for the batch ANALYSIS.
    //   pivot_epsilon_alg — CUDSS_CONFIG_PIVOT_EPSILON_ALG for the batch ANALYSIS.
    //   ir_n_steps       — CUDSS_CONFIG_IR_N_STEPS, iterative refinement per SOLVE.
    // -------------------------------------------------------------------------
    BatchPfDriver(
        AcPfNrState&              base_state,
        BatchSource               source,
        int                       n_contingencies_in,    // count of batch elements
        int                       batch_size,
        int                       nb_iter,
        ContingencySolverType     strategy_type   = ContingencySolverType::DirectRefactorEvery,
        int                       refactor_period = 1,
        ReorderingAlg             reordering_alg  = ReorderingAlg::Default,
        MatchingAlg               matching_alg    = MatchingAlg::None,
        PivotEpsilonAlg           pivot_epsilon_alg = PivotEpsilonAlg::Default,
        int                       ir_n_steps = 0,
        // NR step-scaling (MaxVoltageChange) -- see the members' own doc. Off
        // by default; see AcPfNrState's own doc for what this fixes.
        bool                      scaling_max_voltage_change = false,
        double                    max_dVa = 0.5,
        double                    max_dVm = 0.1,
        // Scheduling -- see the members' own doc. Chunked by default.
        BatchScheduling           scheduling = BatchScheduling::Chunked,
        int                       nb_iter_per_round = 1,
        double                    tol = 1e-8,
        // Who factorizes and solves the batch Jacobians (linear_solver.hpp).
        LinearSolver              linear_solver = LinearSolver::Cudss,
        // linear_solver='own_lu': its options (own_lu_config.hpp; not given = its variable)
        const OwnLuConfig&        own_lu = OwnLuConfig{},
        // the diagnostics that cost something (diagnostics.hpp), handed to every batch solver
        const DiagnosticsConfig&  diagnostics = DiagnosticsConfig{});

    ~BatchPfDriver() = default;

    // -------------------------------------------------------------------------
    // solve()  — iterate chunks; fills d_V_results + d_residuals.
    // -------------------------------------------------------------------------
    BatchTimings solve();

    // -------------------------------------------------------------------------
    // replace_source — swap in a NEW BatchSource on a LIVE driver (the "warm"
    // path of ScenarioSweepSession::run(): new topology, same shape). Keeps
    // the cuDSS context + ANALYSIS, the chunk buffers, the SpMV descriptor and
    // the policy state (a policy that already factorized refactorizes next),
    // re-running only the source's own H→D setup. The new source must have
    // been built for this driver's capacity (used_batch_size() == batch_size_)
    // so its chunk ranges line up with the chunk loop; its active count may
    // shrink or grow within n_contingencies (phantom padding handles a short
    // last chunk). A member template so the explicit class instantiations of
    // sources that are not move-assignable do not instantiate it.
    // -------------------------------------------------------------------------
    template <typename S = BatchSource>
    void replace_source(S&& src)
    {
        cs.synchronize();
        if (src.used_batch_size() != batch_size_)
            throw std::runtime_error(
                "[batch_pf] replace_source: the new source was built for a chunk "
                "size of " + std::to_string(src.used_batch_size()) + " but this "
                "driver's capacity is " + std::to_string(batch_size_));
        if (src.n_active() > n_contingencies)
            throw std::runtime_error(
                "[batch_pf] replace_source: more active elements than result slots");
        source_   = std::move(src);
        n_active_ = source_.n_active();
        n_chunks_ = (n_active_ + batch_size_ - 1) / batch_size_;
        t_preprocess_ms_ = source_.cpu_preprocess_ms();

        auto t_source_start = std::chrono::steady_clock::now();
        {
            BatchPfDriverContext ctx = make_context();
            source_.initialize(ctx, cs);
        }
        cs.synchronize();
        t_source_init_ms_ = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_source_start).count();
        if (adjoint_) adjoint_->factorized_for_solve = -1;
    }

    // What the forward batch solver does (the run options report's "applied" column)
    LinearSolverApplied linear_solver_applied() const { return linear_solver_.applied(); }
    // What the last run did with its continuous tail (valid = false before the first run)
    const TailApplied& tail_applied() const { return tail_applied_; }
    // The run's diagnostics of the batch solvers (diagnostics.hpp): the forward's, the
    // continuous tail's handle, the adjoint's; their counters reset once taken
    void take_diagnostics(std::vector<DiagnosticEntry>& out)
    {
        linear_solver_.take_diagnostics(out, "forward");
        if (tail_solver_) tail_solver_->take_diagnostics(out, "tail");
        if (adjoint_) adjoint_->solver.take_diagnostics(out, "adjoint");
    }

    // -------------------------------------------------------------------------
    // mark_reused — a session reusing this driver for another run() calls
    // this first so the one-time construction costs (allocation, cuDSS
    // ANALYSIS, context creation) are reported once, not on every run; on the
    // "hot" path (no new source at all) the source's own preprocess/upload
    // costs are zeroed too. The absolute numbers are what let a caller (or a
    // test) tell "reused" from "rebuilt".
    // -------------------------------------------------------------------------
    void mark_reused(bool hot)
    {
        t_alloc_ms_        = 0.;
        t_analysis_ms_     = 0.;
        t_context_init_ms_ = 0.;
        if (hot) {
            t_preprocess_ms_  = 0.;
            t_source_init_ms_ = 0.;
        }
    }

    // -------------------------------------------------------------------------
    // solve_JT_batch — batched adjoint solve Jᵀ λ = x̄ per active row, in
    // ORIGINAL row order both ways (see BatchAdjoint above; first call builds
    // everything).
    //
    // After a chunked solve(): requires keep_final_jacobian_ so
    // d_J_values_batch holds the converged J (alias mode), or a caller-owned
    // [capacity × nnz_J] snapshot of those values (d_J_ext, snapshot mode).
    //
    // After a continuous solve(): no row's J survives in the chunk buffers
    // (rows leave at different rounds), and none is stored: J is a function of
    // the row's converged V, its patched Ybus, its slack weights and its mask
    // streams -- the run keeps the first (d_V_results, or the caller's
    // d_V_ext_orig snapshot), the batch source the others. So the rows are
    // taken S at a time (adjoint chunk c: active rows c*S ..), reloaded into
    // the slots by the source's own load path, given their converged V, and J
    // is refilled by the forward's fill sequence (_solve_JT_rebuilt). The
    // source must be the forward's (the sessions' source_build_counter guard).
    // d_J_ext / d_Ybus_ext are refused there.
    //
    //   d_rhs_orig      : [n_contingencies × dim_J]; non-finite entries → 0.
    //   d_J_ext         : nullptr → use d_J_values_batch (chunked only).
    //   want_gen_v_grad : also compute the gen_v (Vm-fixed bus) gradient
    //                     contraction into d_gvm_full (see gen_v_adjoint_kernel).
    //   d_Ybus_ext      : snapshot of [capacity × nnz_Y] patched Ybus values
    //                     (nullptr → d_Ybus_values_batch). gen_v, chunked only.
    //   d_V_ext_orig    : [n_contingencies × n_bus] converged V in original
    //                     order. nullptr → the chunk's own d_V_batch (chunked),
    //                     d_V_results (continuous). Chunked: gen_v only.
    //   is_vm_fixed_bus : [n_bus] (pv ∪ slack) mask, gen_v only.
    // Results: d_JT_sol_full_ptr() [n_contingencies × dim_J] and, when asked,
    // d_gvm_full_ptr() [n_contingencies × n_bus]; rows of compacted-out
    // (islanded) elements are 0. Synchronizes cs before returning.
    // -------------------------------------------------------------------------
    void solve_JT_batch(const cuda_real_type*    d_rhs_orig,
                        const cuda_real_type*    d_J_ext,
                        bool                     want_gen_v_grad,
                        const cudaComplexType*   d_Ybus_ext,
                        const cudaComplexType*   d_V_ext_orig,
                        const std::vector<char>& is_vm_fixed_bus);

    bool adjoint_ready() const { return static_cast<bool>(adjoint_); }
    const cuda_real_type* d_JT_sol_full_ptr() const {
        return adjoint_ ? thrust::raw_pointer_cast(adjoint_->d_sol_full.data()) : nullptr;
    }
    const cuda_real_type* d_gvm_full_ptr() const {
        return (adjoint_ && !adjoint_->d_gvm_full.empty())
            ? thrust::raw_pointer_cast(adjoint_->d_gvm_full.data()) : nullptr;
    }
    const cuda_real_type* j_values_ptr() const {
        return thrust::raw_pointer_cast(d_J_values_batch.data());
    }
    const cudaComplexType* ybus_values_ptr() const {
        return thrust::raw_pointer_cast(d_Ybus_values_batch.data());
    }

    // Per-row outcome of the last solve() (see row_iters_ / row_status_).
    const std::vector<int>& row_iterations() const { return row_iters_; }
    const std::vector<int>& row_status()     const { return row_status_; }

    // -------------------------------------------------------------------------
    // copy_results_to_host  — syncs cs and copies V_results + residuals.
    // -------------------------------------------------------------------------
    void copy_results_to_host(CplxVect& V_out, RealVect& res_out) const;

    // -------------------------------------------------------------------------
    // Branch-flow data  (no-op for features that do not call it)
    //
    // upload_branch_admittances : uploads ONLY the O(n_branches) admittance
    //   arrays (+ d_bus_vn_kv). Sets _has_branch_admittances. Used by
    //   ContingencyAnalysisSession::run() to make branch data available to the
    //   fused compute_limit_violations kernel BEFORE solve() runs its chunk
    //   loop, without allocating the dense flow-result buffers.
    // set_branch_data : calls upload_branch_admittances(), then also allocates
    //   d_or_amps_results/d_ex_amps_results and sets _has_branch_data. Public
    //   signature/behavior unchanged from before this split.
    // -------------------------------------------------------------------------
    void upload_branch_admittances(
        Eigen::Ref<const Eigen::VectorXi> branch_from,
        Eigen::Ref<const Eigen::VectorXi> branch_to,
        Eigen::Ref<const CplxVect>        yff_eff,
        Eigen::Ref<const CplxVect>        yft_eff,
        Eigen::Ref<const CplxVect>        ytf_eff,
        Eigen::Ref<const CplxVect>        ytt_eff,
        Eigen::Ref<const RealVect>        bus_vn_kv,
        double                            sn_mva);

    void set_branch_data(
        Eigen::Ref<const Eigen::VectorXi> branch_from,
        Eigen::Ref<const Eigen::VectorXi> branch_to,
        Eigen::Ref<const CplxVect>        yff_eff,
        Eigen::Ref<const CplxVect>        yft_eff,
        Eigen::Ref<const CplxVect>        ytf_eff,
        Eigen::Ref<const CplxVect>        ytt_eff,
        Eigen::Ref<const RealVect>        bus_vn_kv,
        double                            sn_mva);

    // A multi-grid batch's branch data: n_snap grids' arrays one after the other ([n_snap x
    // n_branch] ends in the driver's bus numbering, effective blocks; bus_vn_kv [n_snap x n_bus]),
    // each slot reading its own grid's (the source's d_slot_snap). For the limit check only: no
    // flow buffers. set_violation_limits then takes [n_snap x n_bus] / [n_snap x n_branch] limits.
    void upload_snapshot_branch_admittances(
        int n_snap,
        Eigen::Ref<const Eigen::VectorXi> branch_from,
        Eigen::Ref<const Eigen::VectorXi> branch_to,
        Eigen::Ref<const CplxVect>        yff_eff,
        Eigen::Ref<const CplxVect>        yft_eff,
        Eigen::Ref<const CplxVect>        ytf_eff,
        Eigen::Ref<const CplxVect>        ytt_eff,
        Eigen::Ref<const RealVect>        bus_vn_kv,
        double                            sn_mva);

    void copy_flow_results_to_host(RealVect& or_amps_out,
                                    RealVect& ex_amps_out) const;

    // -------------------------------------------------------------------------
    // compute_limit_violations: configure per-bus voltage (kV) / per-branch
    // current (kA) limits and the fused kernel's DIVERGENCE tolerance + output
    // capacity K. Requires upload_branch_admittances() (directly, or via
    // set_branch_data()) to have already run. NaN = "not configured" for that
    // element (matches lightsim2grid's convention).
    // -------------------------------------------------------------------------
    void set_violation_limits(
        Eigen::Ref<const RealVect> bus_vmin_kv,
        Eigen::Ref<const RealVect> bus_vmax_kv,
        Eigen::Ref<const RealVect> branch_limit_a1_ka,
        Eigen::Ref<const RealVect> branch_limit_a2_ka,
        double tol,
        double rel_tol,
        int    K,
        int    n_lines);

    // -------------------------------------------------------------------------
    // compute_physical_violations: upload the plan, set the tolerance (MVAr), the
    // per-row output capacity K_q and the row gate (residual_tol: a row whose
    // residual is NaN or above it reports nothing), and (re)seed the outputs
    // -- the -1 "never simulated" sentinel included. Re-callable on a live
    // driver: ScenarioSweep calls it on EVERY run() so a reused driver never
    // shows a previous run's records. d_gen_off is a non-owning pointer to the
    // session's (n_contingencies x n_gen) uint8 mask in ORIGINAL row order
    // (nullptr / 0 = no generator contingencies); it must outlive solve().
    // -------------------------------------------------------------------------
    void set_bus_q_check(const BusQPlanData& plan,
                         double tol_mvar, int K_q, double residual_tol,
                         const unsigned char* d_gen_off, int n_gen);

    // The base ("n") case's own report: the same kernel over the base state's
    // converged V / Ybus / Sbus as a 1-slot batch (no gate, no generator
    // contingency, no result map). Requires set_bus_q_check(). The caller gates
    // it on the base solve's own convergence flag.
    void run_bus_q_check_n();
    // Per-row skip mask of the plan's entries (uint8, 1 = do not check that
    // entry on that row), (n_contingencies x n_check) in ORIGINAL row order; an
    // empty vector drops it. Requires set_bus_q_check(); kept across the
    // re-seeding it does on every run (dropped when the entry count changes).
    // The reactive-limit outer loop's second pass: a bus it switched to PQ at
    // its limit is not held by its machines on that row.
    void upload_bus_q_row_skip(const std::vector<unsigned char>& mask, int n_cols);
    bool has_bus_q_row_skip() const { return bus_q_skip_stride_ > 0; }

    // compute_physical_violations: same contract as set_bus_q_check for the droop
    // P-saturation check. tol_mw is converted to pu with sn_mva. The per-line
    // data is the base state's own (n_hvdc may be 0: rows then report count 0).
    void set_hvdc_p_check(double tol_mw, double sn_mva, int K_p, double residual_tol);
    void run_hvdc_p_check_n();

    // compute_physical_violations: same contract as set_bus_q_check for the
    // per-machine active-power check of the distributed slack (an EMPTY plan is
    // fine: rows then report count 0). tol_mw in MW. A plan whose entry count
    // changed drops any per-row set-points uploaded before.
    void set_gen_p_check(const GenPPlanData& plan, double tol_mw, int K_g, double residual_tol,
                         const unsigned char* d_gen_off, int n_gen);
    // Per-row active set-points of the plan's entries (MW, generator convention,
    // NaN = keep the base one), (n_contingencies x n_entries) in ORIGINAL row
    // order; an empty matrix drops them (base targets for every row). Requires
    // set_gen_p_check(). Kept across the re-seeding set_gen_p_check() does on
    // every run (ScenarioSweep), so the caller uploads only when they changed.
    void upload_gen_p_targets(const RealMatRM& targets);
    bool has_gen_p_targets() const { return gen_p_target_stride_ > 0; }
    // redistribute_slack: per row, the generators / storage units its pre-pass
    // saturated -- they produce their (clamped) set-point and take no share.
    // uint8 (n_contingencies x n_gen) / (n_contingencies x n_sto), ORIGINAL row
    // order; an empty vector clears that family. Kept across set_gen_p_check.
    void upload_gen_p_no_share(const std::vector<unsigned char>& gen_mask, int n_gen,
                               const std::vector<unsigned char>& sto_mask, int n_sto);
    // ScenarioSweep set_gen_slack_weights / set_storage_slack_weights: the weights each row
    // shares the slack with (an empty table clears them). Kept across set_gen_p_check.
    void upload_gen_p_row_weights(const SlackWeightRows& w);
    void run_gen_p_check_n();

    // compute_physical_violations: same contract as set_bus_q_check for the
    // PQ -> PV release check (an EMPTY plan is fine: rows then report count 0).
    // tol_vm_pu in pu. A plan whose entry count changed drops any per-row
    // targets uploaded before.
    void set_gen_pv_release_check(const GenPvReleasePlanData& plan, double tol_vm_pu, int K_r,
                                  double residual_tol, const unsigned char* d_gen_off, int n_gen);
    // Per-row voltage targets of the plan's entries (pu, NaN = keep the base
    // one), (n_contingencies x n_entries) in ORIGINAL row order; an empty
    // matrix drops them. Same lifetime rules as upload_gen_p_targets.
    void upload_gen_pv_release_targets(const RealMatRM& targets);
    bool has_gen_pv_release_targets() const { return gen_pv_release_target_stride_ > 0; }
    // The same skip mask for the release plan's entries (a machine the outer
    // loop released on that row is PV there, no longer pinned at its limit).
    void upload_gen_pv_release_row_skip(const std::vector<unsigned char>& mask, int n_cols);
    bool has_gen_pv_release_row_skip() const { return gen_pv_release_skip_stride_ > 0; }
    void run_gen_pv_release_check_n();

    // physical_checks::before_solve's bookkeeping: the key of the last full
    // setup (valid while phys_setup_valid_). reset_physical_outputs() re-seeds
    // the per-row counts / truncation flags of the enabled checks (the -1
    // "never simulated" sentinel), asynchronously on cs, for a run whose key
    // is unchanged; disable_physical_checks() stops the per-chunk checks of a
    // live driver whose session turned them off.
    PhysicalSetupKey phys_setup_key_;
    bool             phys_setup_valid_ = false;
    void reset_physical_outputs();
    void disable_physical_checks();

    double bus_q_setup_ms()  const { return t_bus_q_setup_ms_; }
    double hvdc_p_setup_ms() const { return t_hvdc_p_setup_ms_; }
    double gen_p_setup_ms()  const { return t_gen_p_setup_ms_; }
    double gen_pv_release_setup_ms() const { return t_gen_pv_release_setup_ms_; }

    // -------------------------------------------------------------------------
    // DLPack / zero-copy accessors
    // -------------------------------------------------------------------------
    const cudaComplexType* d_V_results_ptr() const {
        return thrust::raw_pointer_cast(d_V_results.data());
    }
    int  n_bus()            const { return base.n_bus; }
    int  device_id()        const { return base.device_id_; }
    int  n_contingencies_() const { return n_contingencies; }
    void synchronize()            { cs.synchronize(); }

    // H→D branch-admittance upload time from the most recent set_branch_data()
    // call (read back by the sessions into BatchTimings::t_branch_data_upload_ms).
    double branch_data_upload_ms() const { return t_branch_data_upload_ms_; }

    // H→D limits-upload + buffer-allocation time from the most recent
    // set_violation_limits() call (read back into BatchTimings::t_violation_setup_ms).
    double violation_setup_ms() const { return t_violation_setup_ms_; }

    // Non-copyable, non-movable
    BatchPfDriver(const BatchPfDriver&)            = delete;
    BatchPfDriver& operator=(const BatchPfDriver&) = delete;
    BatchPfDriver(BatchPfDriver&&)                 = delete;
    BatchPfDriver& operator=(BatchPfDriver&&)      = delete;

    // -------------------------------------------------------------------------
    // Context view  — built once in the ctor and reused per chunk by sources.
    // -------------------------------------------------------------------------
    BatchPfDriverContext make_context();

private:
    // -------------------------------------------------------------------------
    // Slot schedule staging (both schedulers): one page-locked host block and
    // its device twin, [4 * S] ints laid out as
    //   [0, S)   load_slot  -- slots being loaded
    //   [S, 2S)  load_row   -- active row each receives (-1 = base case)
    //   [2S, 3S) evict      -- active row of each slot leaving this round, -1 else
    //   [3S, 4S) slot_row   -- active row every slot holds after the load
    // shipped with ONE H->D per chunk / round, and the per-slot residuals of a
    // continuous round brought back with one D->H. sched_done_ is recorded
    // after each H->D so the host never rewrites a block still being copied.
    // -------------------------------------------------------------------------
    PinnedBuffer<int>                     h_sched_;
    thrust::device_vector<int>            d_sched_;
    PinnedBuffer<cuda_real_type>          h_slot_res_;
    thrust::device_vector<cuda_real_type> d_slot_res_;
    CudaEvent                             sched_done_;
    // The check before an inner solve's first step (outer loops, see
    // _check_before_first_step): the slots it runs on (h_/d_check0_), their
    // residual at the start, and the ones that take no step (d_/h_skip0_,
    // NrIterBuffers::d_skip_step), brought back with the round's residuals.
    PinnedBuffer<int>                     h_check0_, h_skip0_;
    // F computed once per round (continuous, fused path; NrIterBuffers::d_F_raw):
    // the residual pass's P/Q rows of F, and the slots nothing changed since
    // (1 = the next round's first Newton iteration copies them back).
    thrust::device_vector<cuda_real_type> d_F_raw_;
    PinnedBuffer<int>                     h_fclean_;
    thrust::device_vector<int>            d_fclean_;
    thrust::device_vector<int>            d_check0_, d_skip0_;
    thrust::device_vector<cuda_real_type> d_res0_;

    int*       h_load_slot() { return h_sched_.ptr; }
    int*       h_load_row()  { return h_sched_.ptr + batch_size_; }
    int*       h_evict()     { return h_sched_.ptr + 2 * batch_size_; }
    int*       h_slot_row()  { return h_sched_.ptr + 3 * batch_size_; }
    const int* d_load_slot() const { return thrust::raw_pointer_cast(d_sched_.data()); }
    const int* d_load_row()  const { return d_load_slot() + batch_size_; }
    const int* d_evict()     const { return d_load_slot() + 2 * batch_size_; }
    const int* d_slot_row()  const { return d_load_slot() + 3 * batch_size_; }

    // the tail compaction's moves: [from | to], S each, and their device twin
    PinnedBuffer<int>                     h_move_;
    thrust::device_vector<int>            d_move_;

    void _wait_sched_upload() { sched_done_.synchronize(); }
    void _upload_sched();
    SlotLoadView  _load_view(int n_load, int chunk, int n_real);
    SlotTableView _table_view(int chunk);
    // Fill the listed slots (source_.load_slots) and their Newton state.
    void _load(const SlotLoadView& L, CudaTimer& timer, BatchTimings& t);
    // The NR buffers of the current slot table (masks re-bound by the source).
    NrIterBuffers _bound_nr_buffers(const SlotTableView& T);
    void _solve_continuous(BatchTimings& t);
    // The tail (tail_): the block-diagonal SpMV over the first n_slots slots
    // into `sp` (its handle kept, its descriptors replaced); the live rows of
    // slots >= n_live moved into the phantom slots below n_live (every
    // per-slot buffer, the source's, the outer model's, the host `iters`); the
    // linear solve over the first n_slots slots (cuDSS: the group_size-matrix
    // handle, built on first use; own LU: the forward's active prefix).
    void _build_spmv(CuSpMV& sp, int n_slots);
    void _compact_tail(int n_live, int n_cur, std::vector<int>& iters, BatchTimings& t);
    TailSolve _tail_solve(const TailPlan& plan, int n_slots);
    // Host copy of the source's active -> original row map (empty = identity).
    std::vector<int> h_a2o_;
    int _orig_row(int a) const { return h_a2o_.empty() ? a : h_a2o_[static_cast<size_t>(a)]; }

    void _solve_chunk(int c_start, int actual_batch, BatchTimings& t);

    // ---- outer loops: the per-slot control state on the device -------------
    // Dense per slot, mirrored on the host ([S * n] each, outer::SlotControls'
    // layout); the gather buffer of the converged slots ([S * oc_stride_]:
    // V, V.conj(Ibus), Sbus at the watched buses, controller Q, BranchControl's
    // and ShuntControl's unknowns, slack_absorbed, unrealistic flag).
    // d_oc_slack_w_: the distributed slack's weights [S * n_slack] (NROuterDist_*).
    thrust::device_vector<unsigned char>  d_oc_pin_, d_oc_plan_held_;
    thrust::device_vector<cuda_real_type> d_oc_held_q_, d_oc_vset_, d_oc_slack_w_;
    thrust::device_vector<int>            d_oc_hvdc_;
    std::vector<unsigned char>            h_oc_pin_, h_oc_plan_held_;
    std::vector<cuda_real_type>           h_oc_held_q_, h_oc_vset_, h_oc_slack_w_;
    std::vector<int>                      h_oc_hvdc_;
    // Whether the six device arrays above hold what their host mirrors hold, for every
    // slot: _oc_write_controls then uploads the slots it is given only. False until a
    // whole upload, after _oc_setup (the mirrors restart from defaults) and after the
    // adjoint's _oa_load (the device arrays take the rows' saved state).
    bool                                  oc_mirrors_on_device_ = false;
    thrust::device_vector<int>            d_oc_watch_, d_oc_cand_bus_, d_oc_cand_pin_, d_oc_list_;
    thrust::device_vector<cuda_real_type> d_oc_gather_;
    // outer_loops_backend='device': the decide lists / outcomes and the control slot lists, kept
    // across rounds (an allocation per round would synchronise the device)
    thrust::device_vector<int>            d_oc_dec_in_, d_oc_dec_out_, d_oc_wsl_, d_oc_wlr_;
    PinnedBuffer<cuda_real_type>          h_oc_gather_;
    thrust::device_vector<int>            d_oc_ds_slot_, d_oc_ds_bus_, d_oc_vr_slot_, d_oc_vr_bus_;
    thrust::device_vector<cuda_real_type> d_oc_ds_p_, d_oc_ds_q_, d_oc_vr_vm_;
    int oc_stride_ = 0;
    // BranchControl per slot (outer/branch_control_kernels.cuh's BcSlots: [S * n_bc],
    // blocks [S * n_bc * 4]) and what _oc_write_controls stages for the listed slots
    thrust::device_vector<cuda_real_type>  d_bc_a_, d_bc_rho_, d_bc_a_target_, d_bc_a_tap_, d_bc_rho_tap_,
                                           d_bc_rho_target_;
    thrust::device_vector<cudaComplexType> d_bc_tap_, d_bc_applied_;
    thrust::device_vector<unsigned char>   d_bc_on_, d_bc_out_, d_bc_ron_;
    thrust::device_vector<int>             d_bc_list_;
    thrust::device_vector<unsigned char>   d_bc_in_out_, d_bc_in_retap_;
    thrust::device_vector<cudaComplexType> d_bc_in_tap_;
    thrust::device_vector<cuda_real_type>  d_bc_in_a_tap_, d_bc_in_rho_tap_;
    thrust::device_vector<signed char>     d_bc_in_ctl_, d_bc_in_rctl_;
    BcSlots _bc_slots();
    // ShuntControl per slot ([S * n_sc]) and its staging
    thrust::device_vector<cuda_real_type>  d_sc_b_, d_sc_b_applied_, d_sc_b_target_, d_sc_in_b_;
    thrust::device_vector<unsigned char>   d_sc_on_, d_sc_in_set_;
    thrust::device_vector<signed char>     d_sc_in_ctl_;
    ScSlots _sc_slots();
    thrust::device_vector<int>             d_branch_bc_;   // [n_branches_] the transformer entry, -1
    // keep_outer_adjoint_: each active row's last per-slot state, [n_active * width] (see there)
    struct OuterAdjointStore {
        bool ready = false;   // the last solve() filled it
        thrust::device_vector<unsigned char>   pin, plan_held, bc_on, bc_ron, bc_out, sc_on;
        thrust::device_vector<cuda_real_type>  held_q, vset, slack_w, bc_a, bc_rho, sc_b, sc_b_applied;
        thrust::device_vector<int>             hvdc;
        thrust::device_vector<cudaComplexType> bc_applied;
    } oa_;
    void _oa_alloc();
    void _oa_save(const int* d_evict, int n_slots);
    void _oa_load(const SlotLoadView& L);
public:
    // The outer loops moved some transformers' taps: their flows of each row recomputed
    // with the block at the row's final taps (outer::OuterHook::row_trafo_blocks), over
    // d_or_amps_results / d_ex_amps_results (call after compute_branch_flows_kernel).
    // No-op without an outer model.
    void override_outer_trafo_flows();
private:
    // sizes the buffers for this solve (outer_hook_ set)
    void _oc_setup();
    // the hook's control state of `slots` to the device; with `reload_sbus`
    // their Sbus rows are first re-read from the source (a re-entering row:
    // its previous correction is replaced, not added to). Applies the slots'
    // pending |V| resets.
    void _oc_write_controls(const std::vector<int>& slots, bool reload_sbus);
    // the converged slots `slots` gathered to the host; returns the row stride
    void _oc_gather(const std::vector<int>& slots, const NrIterBuffers& buf, bool download = true);
    // The rows leaving as Unrealistic: the buses their slot's state was rejected on, handed
    // to the outer hook (OuterHook::set_unrealistic_voltages). Before the slots are reloaded.
    void _oc_record_unrealistic(const std::vector<RowStatus>& leave_st, int S, const NrIterBuffers& buf);
    void _oc_write_controls_device(outer::DeviceOuterHook* dev, const std::vector<int>& slots, bool reload_sbus);

    // Building blocks shared by the chunked and the continuous schedules (see
    // their definitions in batch_pf_driver.cu). d_slot_active: [n_slots] the
    // active row each slot holds (-1 = skip the slot), or nullptr for the
    // chunk's own c_start + s.
    NrIterBuffers _make_nr_buffers();
    void _init_slot_state(const NrIterBuffers& buf, const SlotLoadView& L);
    bool _check_before_first_step(NrIterBuffers& buf, int n_cur, const std::vector<int>& iters,
                                  CudaTimer& timer, BatchTimings& t);
    // n_spmv: the slots whose d_Ibus = Ybus·V (and P/Q rows of F) are computed,
    // -1 = n_slots; more than n_slots when a J refill follows over the padded
    // chunk (keep_final_jacobian). The residuals are always n_slots'.
    // use_clean: the slots d_fclean_ flags copy their P/Q rows back from the F
    // cache instead (continuous schedule, buf bound to it; see spmv_fill_F_kernel).
    void _residual_pass(const NrIterBuffers& buf, int n_slots, cuda_real_type* d_out,
                        int c_start, const int* d_result_map, const int* d_slot_active,
                        CudaTimer& timer, BatchTimings& t, int n_spmv = -1,
                        bool use_clean = false);
    void _evict(const NrIterBuffers& buf, int n_slots, int c_start, const int* d_slot_active,
                CudaTimer& timer, BatchTimings& t);
    // First-call setup of the adjoint: skeleton transpose + position map,
    // buffers, cuDSS ANALYSIS of Jᵀ (with the forward's config).
    void _prepare_adjoint();
    // Permute the J values of every slot into Jᵀ and (re)factorize it.
    void _factor_JT(const cuda_real_type* d_J_slots, CudaTimer& timer);
    // solve_JT_batch after a continuous solve(): J rebuilt per adjoint chunk.
    void _solve_JT_rebuilt(const cuda_real_type* d_rhs_orig, bool want_gen_v_grad,
                           const cudaComplexType* d_V_ext_orig,
                           const std::vector<char>& is_vm_fixed_bus);
    // First-call setup of the gen_v contraction data (Ybus transpose-position
    // map, bus→row maps, Vm-fixed mask).
    void _prepare_gen_v_adjoint(const std::vector<char>& is_vm_fixed_bus);
};

#endif // BATCH_PF_DRIVER_CUH