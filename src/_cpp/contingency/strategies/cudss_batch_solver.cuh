// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// =============================================================================
// contingency/strategies/cudss_batch_solver.cuh
// =============================================================================
//
// CudssBatchSolver — owns the cuDSS batch context and the three matrix/vector
// descriptors (A, x, b).  Exposes four operations:
//
//   initialize()   — create handle/config/data, build descriptors, run ANALYSIS
//   set_values()   — update the J values pointer in dss_A_ (CPU call, no GPU work)
//   factor()       — CUDSS_PHASE_FACTORIZATION  (first numeric factorization)
//   refactor()     — CUDSS_PHASE_REFACTORIZATION (subsequent refactorizations)
//   solve()        — CUDSS_PHASE_SOLVE
//   refresh_factor_stats() — read CUDSS_DATA_LU_NNZ / CUDSS_DATA_MEMORY_ESTIMATES
//                    of the last ANALYSIS into factor_stats()
//
// This struct owns only the linear-algebra machinery.  It holds no state about
// *when* to factorize — that is left entirely to the policy that uses it.
//
// Batch mode (experimental, selected by environment variable)
// -----------------------------------------------------------
// The caller always hands over the same contiguous buffers: J values
// [ubatch × nnz_J], F and dx [ubatch × dim_J], slot after slot, and one
// single-system CSR skeleton. How cuDSS is told about them is picked at
// initialize() time:
//
//   Uniform    (default)                  CUDSS_CONFIG_UBATCH_SIZE: one
//              ANALYSIS of the shared pattern, reused by every slot.
//   BlockDiag  GPUSIM2GRID_USE_BLOCKDIAG=1  one plain CSR matrix of size
//              ubatch·dim_J whose blocks are the slots (the buffers already
//              have that layout); one ANALYSIS over the whole matrix.
//   NonUniform GPUSIM2GRID_USE_BATCH_MODE=1 cudssMatrixCreateBatchCsr /
//              BatchDn: a "non-uniform" batch of ubatch independent matrices
//              that happen to share one skeleton (every row-pointer and
//              column-index entry aliases the single-system arrays).
//   OwnLu      initialize(..., LinearSolver::OwnLu), not an environment
//              variable (linear_solver='own_lu' on the batch facades): the
//              batched LU of our own (own_lu/, docs/dev_notes/
//              batched_lu_and_constrained_ordering.md), no cuDSS object at all.
//              Its elimination order is the permutation handed in
//              (AcPfNrState::own_lu_perm: lightsim2grid's constrained order,
//              AMD, ...), AMD of the skeleton without one; the factorization
//              (static diagonal pivots, tiny ones clamped and counted), the
//              solve and the iterative refinement (ir_n_steps) are
//              own_lu::BatchedLu's. matching_alg / pivot_epsilon_alg do not
//              apply; GPUSIM2GRID_OWN_LU_EPS: the relative pivot clamp (default
//              own_lu::default_pivot_eps(): 1e-12, 1e-5 in FP32). Behaves as Uniform otherwise (bind_slice, continuous
//              scheduling); the continuous tail runs on its active prefix
//              (set_active_count), not on a second handle. Refused with the
//              two variables above.
//
// The two variables are read on every initialize(), so they take effect on
// the next driver build (every run() for contingency analysis / injection
// sweep; a cold rebuild for ScenarioSweepSession). Setting both is an error.
// A one-line notice goes to stderr the first time a non-default mode is used.
//
// Re-analysis per chunk (BlockDiag / NonUniform only): the systems of one chunk
// have nothing to do with those of the next, so ANALYSIS is redone for every
// chunk, on that chunk's own J values. begin_chunk() (called by run_nr_loop)
// only marks it pending; it runs in prepare_factorization() -- called by the
// policies right before they start their factorization timer, and again
// (no-op by then) from factor()/refactor() -- so the analysis wall time lands
// in analysis_ms(), not in the factorization timings. The first factorization
// after an analysis is a FACTORIZATION even when refactor() is asked for. The
// ANALYSIS of initialize() is deferred the same way (J values are not filled
// yet at that point). A policy that never refactorizes
// (direct_base_case_factors) keeps its base-case factors for every chunk.
//
// Destruction order
// -----------------
// Declared members top-to-bottom; destroyed bottom-to-top by C++ rules.
// dss_ must be declared first so it is destroyed last: CudssContext::~CudssContext
// calls cudssDataDestroy(handle, data) which requires a live handle. The
// storage the descriptors reference (block-diagonal skeleton, batch pointer
// and size arrays) is declared before the descriptors so it outlives them.
//
// Thread safety: NOT thread-safe.  One instance per solver / CUDA stream.
// =============================================================================

#ifndef CUDSS_BATCH_SOLVER_CUH
#define CUDSS_BATCH_SOLVER_CUH

#include <chrono>
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <cudss.h>

#include <thrust/device_vector.h>

#include "../../cuda_utils.h"  // CudssContext, CudssDescriptor
#include "../../dtypes.hpp"     // cuda_real_type, CUDSS_R_TYPE
#include "../../own_lu/batched_lu.cuh"
#include "../../own_lu/lu_plan.hpp"
#include "../../own_lu/lu_order.hpp"
#include "../../linear_solver.hpp"
#include "../../run_options.hpp"
#include "../../own_lu_config.hpp"
#include "../../diagnostics.hpp"
#if defined(GPUSIM2GRID_HAVE_TOP_LU) && __has_include("../../fused_lu/own_lu_switch.cuh")
#include "../../fused_lu/own_lu_switch.cuh"  // prototype: GPUSIM2GRID_OWN_LU_TOP=1 (untracked)
#endif

enum class CudssBatchMode { Uniform, BlockDiag, NonUniform, OwnLu };

// One ANALYSIS of the shared pattern for the whole batch (cuDSS's uniform
// batch, or the own LU that borrows its order): what continuous scheduling,
// bind_slice and a user permutation need.
inline bool cudss_mode_is_uniform(CudssBatchMode m)
{
    return m == CudssBatchMode::Uniform || m == CudssBatchMode::OwnLu;
}

// What cuDSS reports about the factors after an ANALYSIS (cudssDataGet).
// -1 = not queried yet, or not reported by this cuDSS build/mode. In Uniform
// mode lu_nnz is the fill-in of ONE system (the shared pattern), while the
// memory estimates cover the whole batch as cuDSS allocates it.
struct CudssFactorStats {
    long long lu_nnz                 = -1;  // CUDSS_DATA_LU_NNZ
    long long mem_device_permanent   = -1;  // CUDSS_DATA_MEMORY_ESTIMATES[0], bytes
    long long mem_device_peak        = -1;  //                            [1]
    long long mem_host_permanent     = -1;  //                            [2]
    long long mem_host_peak          = -1;  //                            [3]
    // prototype (docs/dev_notes/batched_lu_and_constrained_ordering.md)
    int       user_perm_honoured     = -1;  // PERM_REORDER_ROW/COL == the user perm (1/0), -1 none
    long long npivots_total          = -1;  // CUDSS_DATA_NPIVOTS summed (GPUSIM2GRID_COUNT_PIVOTS)
    long long npivots_max            = -1;
    long long npivots_reads          = 0;
};

inline const char* cudss_batch_mode_name(CudssBatchMode m)
{
    switch (m) {
        case CudssBatchMode::BlockDiag:  return "block_diag";
        case CudssBatchMode::NonUniform: return "non_uniform";
        case CudssBatchMode::OwnLu:      return "own_lu";
        default:                         return "uniform";
    }
}

// True when the variable is set to anything but "", "0", "false", "False".
inline bool cudss_env_flag(const char* name)
{
    const char* v = std::getenv(name);
    if (!v) return false;
    const std::string s(v);
    return !(s.empty() || s == "0" || s == "false" || s == "False" || s == "FALSE");
}

inline CudssBatchMode cudss_batch_mode_from_env()
{
    const bool blockdiag = cudss_env_flag("GPUSIM2GRID_USE_BLOCKDIAG");
    const bool batch     = cudss_env_flag("GPUSIM2GRID_USE_BATCH_MODE");
    if (blockdiag && batch)
        throw std::runtime_error(
            "[CudssBatchSolver] GPUSIM2GRID_USE_BLOCKDIAG and "
            "GPUSIM2GRID_USE_BATCH_MODE are mutually exclusive");
    if (blockdiag) return CudssBatchMode::BlockDiag;
    if (batch)     return CudssBatchMode::NonUniform;
    return CudssBatchMode::Uniform;
}

// Block-diagonal CSR skeleton of `batch` copies of (outer, inner), written on
// the device (defined in batch_pf_driver.cu, next to blockdiag_csr_kernel which
// it launches). Async on cs.
void cudss_blockdiag_csr(int n, int nnz, int batch,
                         const int* outer, const int* inner,
                         int* batch_outer, int* batch_inner,
                         cudaStream_t cs);

struct CudssBatchSolver {

    // =========================================================================
    // cuDSS batch context (owned)
    //
    // Declaration order (destruction is reverse):
    //   dss_b_ (last declared) → destroyed first
    //   dss_x_
    //   dss_A_
    //   batch storage referenced by the descriptors
    //   dss_  (first declared) → destroyed last
    // =========================================================================
    CudssContext    dss_;

    CudssBatchMode mode_ = CudssBatchMode::Uniform;
    int ubatch_ = 0, dim_J_ = 0, nnz_J_ = 0;
    cudaStream_t cs_ = nullptr;

    // Deferred / per-chunk ANALYSIS bookkeeping (see the file header).
    bool   analysis_pending_          = false;
    std::vector<int> user_perm_;               // prototype: CUDSS_DATA_USER_PERM handed over
    bool   count_pivots_              = false; // DiagnosticsConfig::count_pivots
    int    npivots_entries_           = -1;    // entries NPIVOTS returned (diagnostic)
    bool   factorized_since_analysis_ = false;
    int    n_analysis_                = 0;
    double t_analysis_total_ms_       = 0.;

    // BlockDiag: the ubatch·dim_J skeleton.
    thrust::device_vector<int> d_bd_outer_;
    thrust::device_vector<int> d_bd_inner_;

    // NonUniform: host size arrays (cuDSS keeps the pointers) and device
    // arrays of device pointers, one entry per batch member.
    std::vector<int>             h_nrows_;
    std::vector<int>             h_nnz_;
    std::vector<int>             h_ncols_dn_;   // all 1 (one right-hand side)
    thrust::device_vector<void*> d_ptr_outer_;
    thrust::device_vector<void*> d_ptr_inner_;
    thrust::device_vector<void*> d_ptr_values_;
    thrust::device_vector<void*> d_ptr_x_;
    thrust::device_vector<void*> d_ptr_b_;
    cuda_real_type*              values_base_ = nullptr;

    CudssDescriptor dss_A_;
    CudssDescriptor dss_x_;
    CudssDescriptor dss_b_;

    // Wall-clock ms of the handle/config/data creation inside initialize();
    // see context_init_ms() below.
    double t_context_init_ms_ = 0.;

    CudssFactorStats factor_stats_;

    // OwnLu: the batched LU, the buffers it works on (rebound by bind_slice)
    // and the refinement steps (CudssContext keeps its own copy for cuDSS).
#if defined(GPUSIM2GRID_HAVE_TOP_LU) && __has_include("../../fused_lu/own_lu_switch.cuh")
    top_lu::OwnLuSwitch own_;
#else
    own_lu::BatchedLu own_;
#endif
    cuda_real_type* d_F_cur_  = nullptr;
    cuda_real_type* d_dx_cur_ = nullptr;
    int ir_n_steps_ = 0;
    OwnLuConfig own_cfg_;   // initialize()'s: the own LU's options
    DiagnosticsConfig diag_;   // initialize()'s: the diagnostics asked for (diagnostics.hpp)

    // DiagnosticsConfig::dump_j = <dir> (GPUSIM2GRID_DUMP_J; the batched-LU go/no-go of
    // docs/dev_notes/batched_lu_and_constrained_ordering.md): every handle writes
    // its skeleton, its permutations (user, and cuDSS's own after ANALYSIS) and the
    // J values of its first dump_j_max (default 8) factorizations, as
    // raw little-endian files <dir>/h<k>_*.{i32,f64} (.f32 for the values of an
    // FP32 build) + h<k>_meta.txt.
    std::string dump_dir_;
    int dump_id_ = -1, dump_count_ = 0, dump_max_ = 8;
    int* d_J_outer_ = nullptr; int* d_J_inner_ = nullptr;
    cuda_real_type* d_values_cur_ = nullptr;

    // =========================================================================
    // initialize()
    //
    // Creates the cuDSS context, builds the three descriptors (in the batch
    // mode picked from the environment, see the file header), and runs the
    // one-time ANALYSIS phase (reordering + symbolic factorization).
    //
    // Parameters (all device pointers unless noted):
    //   ubatch_size       — number of systems in the batch
    //   dim_J             — Jacobian dimension (n_pvpq + n_pq)
    //   nnz_J             — number of non-zeros in J (per system)
    //   d_J_outer         — J row-pointer array  (single-system, size dim_J+1)
    //   d_J_inner         — J column-index array (single-system, size nnz_J)
    //   d_J_values_batch  — J values batch buffer (ubatch_size * nnz_J)
    //   d_F_batch         — F (RHS) batch buffer  (ubatch_size * dim_J)
    //   d_dx_batch        — dx (solution) batch buffer (ubatch_size * dim_J)
    //   cs                — CUDA stream on which cuDSS will be bound
    //   reordering_alg    — CUDSS_CONFIG_REORDERING_ALG choice (default: cuDSS's own default)
    //   matching_alg      — CUDSS_CONFIG_MATCHING_ALG choice (default: cuDSS's own default, matching off)
    //   pivot_epsilon_alg — CUDSS_CONFIG_PIVOT_EPSILON_ALG choice (default: cuDSS's own default)
    //   ir_n_steps        — CUDSS_CONFIG_IR_N_STEPS, iterative refinement steps per SOLVE
    //   user_perm         — symmetric elimination order (new -> old): cuDSS's
    //                       CUDSS_DATA_USER_PERM, or the own LU's order
    //   linear_solver     — OwnLu: the batched LU of our own (file header)
    //
    // Async: ANALYSIS is launched on cs; the caller must synchronize cs after
    // this call (or before consuming any results).
    // =========================================================================
    void initialize(int ubatch_size, int dim_J, int nnz_J,
                    int*            d_J_outer,
                    int*            d_J_inner,
                    cuda_real_type* d_J_values_batch,
                    cuda_real_type* d_F_batch,
                    cuda_real_type* d_dx_batch,
                    cudaStream_t    cs,
                    ReorderingAlg   reordering_alg = ReorderingAlg::Default,
                    MatchingAlg     matching_alg = MatchingAlg::None,
                    PivotEpsilonAlg pivot_epsilon_alg = PivotEpsilonAlg::Default,
                    int             ir_n_steps = 0,
                    const std::vector<int>* user_perm = nullptr,
                    LinearSolver    linear_solver = LinearSolver::Cudss,
                    const OwnLuConfig* own_cfg = nullptr,   // own LU's options; nullptr: the built-in defaults
                    const DiagnosticsConfig* diag = nullptr) // diagnostics; nullptr: none
    {
        own_cfg_ = own_cfg ? *own_cfg : OwnLuConfig{};
        diag_ = diag ? *diag : DiagnosticsConfig{};
        auto chk = [](cudssStatus_t s, const char* msg) {
            if (s != CUDSS_STATUS_SUCCESS)
                throw std::runtime_error(
                    std::string("[CudssBatchSolver::initialize] ") + msg
                    + ": cuDSS status=" + std::to_string(static_cast<int>(s)));
        };

        mode_   = cudss_batch_mode_from_env();
        if (linear_solver == LinearSolver::OwnLu) {
            if (mode_ != CudssBatchMode::Uniform)
                throw std::invalid_argument(
                    "linear_solver='own_lu' cannot be combined with GPUSIM2GRID_USE_BLOCKDIAG / "
                    "GPUSIM2GRID_USE_BATCH_MODE");
            own_lu::check_config(reordering_alg, matching_alg);
            mode_ = CudssBatchMode::OwnLu;
        }
        cs_     = cs;
        d_J_outer_ = d_J_outer; d_J_inner_ = d_J_inner; d_values_cur_ = d_J_values_batch;
        d_F_cur_ = d_F_batch; d_dx_cur_ = d_dx_batch;
        ubatch_ = ubatch_size;
        dim_J_  = dim_J;
        nnz_J_  = nnz_J;
        announce_mode();
        ir_n_steps_ = ir_n_steps;
        count_pivots_ = diag_.count_pivots != 0;
        if (mode_ == CudssBatchMode::OwnLu) {   // no cuDSS object at all
            if (user_perm && static_cast<int>(user_perm->size()) != dim_J)
                throw std::invalid_argument("[CudssBatchSolver::initialize] the own LU's order needs dim_J entries");
            _own_init(user_perm);
            n_analysis_ = 1;
            _dump_init();
            return;
        }

        // Both alternatives address the whole batch with 32-bit indices
        // (block-diagonal offsets; cuDSS caps a non-uniform batch's aggregate
        // rows/non-zeros at INT_MAX).
        if (!cudss_mode_is_uniform(mode_)
            && (static_cast<long long>(ubatch_size) * nnz_J > INT_MAX
                || static_cast<long long>(ubatch_size) * dim_J >= INT_MAX))
            throw std::runtime_error(
                std::string("[CudssBatchSolver::initialize] batch mode '")
                + cudss_batch_mode_name(mode_) + "': batch_size * nnz_J = "
                + std::to_string(static_cast<long long>(ubatch_size) * nnz_J)
                + " exceeds the 32-bit index limit; lower batch_size");

        // Context creation is timed separately from ANALYSIS below: on a
        // process' first cuDSS call it dlopens + JITs the backend (tens of ms,
        // independent of problem size), which would otherwise inflate what
        // callers read as symbolic-analysis cost. See context_init_ms().
        auto t_ctx_start = std::chrono::steady_clock::now();

        chk(cudssCreate(&dss_.handle),                "cudssCreate");
        chk(cudssSetStream(dss_.handle, cs),          "cudssSetStream");
        chk(cudssConfigCreate(&dss_.config),          "cudssConfigCreate");
        chk(cudssDataCreate(dss_.handle, &dss_.data), "cudssDataCreate");

        t_context_init_ms_ = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_ctx_start).count();

        // every mode named, no default: a new CudssBatchMode must be handled here
        // (-Wswitch), not silently set up as Uniform
        switch (mode_) {
        case CudssBatchMode::OwnLu:   // returned above: no cuDSS object
            throw std::logic_error("[CudssBatchSolver::initialize] own LU reached the cuDSS setup");
        case CudssBatchMode::Uniform:
            dss_A_.create_csr(dim_J, nnz_J, d_J_outer, d_J_inner, d_J_values_batch);
            dss_x_.create_dn(dim_J, d_dx_batch);
            dss_b_.create_dn(dim_J, d_F_batch);
            chk(cudssConfigSet(dss_.config, CUDSS_CONFIG_UBATCH_SIZE,
                               &ubatch_size, sizeof(ubatch_size)), "cudssConfigSet");
            break;

        case CudssBatchMode::BlockDiag: {
            const long long n_big   = static_cast<long long>(ubatch_size) * dim_J;
            const long long nnz_big = static_cast<long long>(ubatch_size) * nnz_J;
            d_bd_outer_.resize(static_cast<size_t>(n_big + 1));
            d_bd_inner_.resize(static_cast<size_t>(nnz_big));
            cudss_blockdiag_csr(dim_J, nnz_J, ubatch_size, d_J_outer, d_J_inner,
                                thrust::raw_pointer_cast(d_bd_outer_.data()),
                                thrust::raw_pointer_cast(d_bd_inner_.data()), cs);
            dss_A_.create_csr(n_big, nnz_big,
                              thrust::raw_pointer_cast(d_bd_outer_.data()),
                              thrust::raw_pointer_cast(d_bd_inner_.data()),
                              d_J_values_batch);
            dss_x_.create_dn(n_big, d_dx_batch);
            dss_b_.create_dn(n_big, d_F_batch);
            break;
        }

        case CudssBatchMode::NonUniform: {
            const size_t B = static_cast<size_t>(ubatch_size);
            h_nrows_.assign(B, dim_J);
            h_nnz_.assign(B, nnz_J);
            h_ncols_dn_.assign(B, 1);

            std::vector<void*> h_outer(B, d_J_outer), h_inner(B, d_J_inner);
            std::vector<void*> h_x(B), h_b(B);
            for (size_t i = 0; i < B; ++i) {
                h_x[i] = d_dx_batch + i * static_cast<size_t>(dim_J);
                h_b[i] = d_F_batch  + i * static_cast<size_t>(dim_J);
            }
            d_ptr_outer_.assign(h_outer.begin(), h_outer.end());
            d_ptr_inner_.assign(h_inner.begin(), h_inner.end());
            d_ptr_x_.assign(h_x.begin(), h_x.end());
            d_ptr_b_.assign(h_b.begin(), h_b.end());
            upload_value_pointers(d_J_values_batch);

            chk(cudssMatrixCreateBatchCsr(
                    &dss_A_.desc, ubatch_size,
                    h_nrows_.data(), h_nrows_.data(), h_nnz_.data(),
                    raw_ptrs(d_ptr_outer_), nullptr,
                    raw_ptrs(d_ptr_inner_), raw_ptrs(d_ptr_values_),
                    CUDSS_R_32I, CUDSS_R_32I, CUDSS_R_TYPE,
                    CUDSS_MTYPE_GENERAL, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO),
                "cudssMatrixCreateBatchCsr");
            chk(cudssMatrixCreateBatchDn(
                    &dss_x_.desc, ubatch_size,
                    h_nrows_.data(), h_ncols_dn_.data(), h_nrows_.data(),
                    raw_ptrs(d_ptr_x_), CUDSS_R_32I, CUDSS_R_TYPE,
                    CUDSS_LAYOUT_COL_MAJOR),
                "cudssMatrixCreateBatchDn(x)");
            chk(cudssMatrixCreateBatchDn(
                    &dss_b_.desc, ubatch_size,
                    h_nrows_.data(), h_ncols_dn_.data(), h_nrows_.data(),
                    raw_ptrs(d_ptr_b_), CUDSS_R_32I, CUDSS_R_TYPE,
                    CUDSS_LAYOUT_COL_MAJOR),
                "cudssMatrixCreateBatchDn(b)");
            break;
        }
        }

        dss_.set_reordering_alg(reordering_alg);
        dss_.set_matching_alg(matching_alg);
        dss_.set_pivot_epsilon_alg(pivot_epsilon_alg);
        dss_.set_ir_n_steps(ir_n_steps);
        user_perm_.clear();
        if (user_perm && !user_perm->empty()) {
            if (static_cast<int>(user_perm->size()) != dim_J || !cudss_mode_is_uniform(mode_))
                throw std::runtime_error(
                    "[CudssBatchSolver::initialize] a user permutation needs the uniform batch "
                    "and dim_J entries");
            user_perm_ = *user_perm;
            dss_.set_user_perm(user_perm_);
        }

        if (cudss_mode_is_uniform(mode_)) {
            dss_.analyze(dss_A_, dss_x_, dss_b_);
            n_analysis_ = 1;
            _dump_init();
        } else {
            analysis_pending_ = true;
        }
    }

    // =========================================================================
    // begin_chunk()          — BlockDiag / NonUniform: mark ANALYSIS pending.
    // prepare_factorization() — run a pending ANALYSIS (host-synchronized,
    //                          wall-clock timed into analysis_ms()).
    // =========================================================================
    void begin_chunk()
    {
        if (!cudss_mode_is_uniform(mode_)) analysis_pending_ = true;
    }

    void prepare_factorization()
    {
        if (!analysis_pending_) return;
        cudaStreamSynchronize(cs_);
        auto t0 = std::chrono::steady_clock::now();
        dss_.analyze(dss_A_, dss_x_, dss_b_);
        cudaStreamSynchronize(cs_);
        t_analysis_total_ms_ += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        ++n_analysis_;
        analysis_pending_          = false;
        factorized_since_analysis_ = false;
        refresh_factor_stats();
    }

    // =========================================================================
    // refresh_factor_stats() — query the fill-in (LU non-zeros) and memory
    // estimates of the last ANALYSIS. Host-synchronizes the stream (the values
    // are only final once ANALYSIS has run); call it outside timed regions.
    // Uniform mode: the driver calls it after initialize()'s ANALYSIS; the
    // other modes refresh it after every per-chunk ANALYSIS (last one wins).
    // A query cuDSS rejects leaves its field at -1.
    // =========================================================================
    void refresh_factor_stats()
    {
        if (mode_ == CudssBatchMode::OwnLu) {
            if (own_.initialized()) factor_stats_.lu_nnz = own_.n_ent();
            return;
        }
        if (!dss_.handle || !dss_.data) return;
        cudaStreamSynchronize(cs_);
        size_t written = 0;
        int64_t lu_nnz = -1;
        if (cudssDataGet(dss_.handle, dss_.data, CUDSS_DATA_LU_NNZ,
                         &lu_nnz, sizeof(lu_nnz), &written) == CUDSS_STATUS_SUCCESS)
            factor_stats_.lu_nnz = static_cast<long long>(lu_nnz);
        int64_t mem[16];
        for (auto& v : mem) v = -1;
        if (cudssDataGet(dss_.handle, dss_.data, CUDSS_DATA_MEMORY_ESTIMATES,
                         mem, sizeof(mem), &written) == CUDSS_STATUS_SUCCESS) {
            factor_stats_.mem_device_permanent = static_cast<long long>(mem[0]);
            factor_stats_.mem_device_peak      = static_cast<long long>(mem[1]);
            factor_stats_.mem_host_permanent   = static_cast<long long>(mem[2]);
            factor_stats_.mem_host_peak        = static_cast<long long>(mem[3]);
        }
        if (!user_perm_.empty()) {
            std::vector<int> row(user_perm_.size(), -1), col(user_perm_.size(), -1);
            const size_t bytes = row.size() * sizeof(int);
            const bool ok =
                cudssDataGet(dss_.handle, dss_.data, CUDSS_DATA_PERM_REORDER_ROW,
                             row.data(), bytes, &written) == CUDSS_STATUS_SUCCESS
                && cudssDataGet(dss_.handle, dss_.data, CUDSS_DATA_PERM_REORDER_COL,
                                col.data(), bytes, &written) == CUDSS_STATUS_SUCCESS;
            factor_stats_.user_perm_honoured = (ok && row == user_perm_ && col == user_perm_) ? 1 : 0;
        }
    }

    // GPUSIM2GRID_COUNT_PIVOTS: CUDSS_DATA_NPIVOTS after a factorization (host
    // sync). Its size in a uniform batch is read off `written` (one count per
    // matrix, or a single one): every entry returned is summed.
    void _count_pivots()
    {
        if (!count_pivots_) return;
        if (mode_ == CudssBatchMode::OwnLu) {   // the pivots the own LU clamped
            const std::vector<int> c = own_.clamped_counts();
            long long sum = 0;
            for (int v : c) sum += v;
            if (factor_stats_.npivots_total < 0) { factor_stats_.npivots_total = 0; factor_stats_.npivots_max = 0; }
            factor_stats_.npivots_total += sum;
            factor_stats_.npivots_max = std::max(factor_stats_.npivots_max, sum);
            ++factor_stats_.npivots_reads;
            npivots_entries_ = static_cast<int>(c.size());
            return;
        }
        cudaStreamSynchronize(cs_);
        std::vector<int> np(static_cast<size_t>(std::max(1, ubatch_)), 0);
        size_t written = 0;
        // one count per matrix, else a single one (what cuDSS accepts is read off its status)
        cudssStatus_t st = cudssDataGet(dss_.handle, dss_.data, CUDSS_DATA_NPIVOTS, np.data(),
                                        np.size() * sizeof(int), &written);
        if (st != CUDSS_STATUS_SUCCESS)
            st = cudssDataGet(dss_.handle, dss_.data, CUDSS_DATA_NPIVOTS, np.data(),
                              sizeof(int), &written);
        if (st != CUDSS_STATUS_SUCCESS) {
            static bool warned = false;
            if (!warned) {
                std::fprintf(stderr, "[CudssBatchSolver] CUDSS_DATA_NPIVOTS query failed: status=%d\n",
                             static_cast<int>(st));
                warned = true;
            }
            return;
        }
        const size_t n = std::min(np.size(), written / sizeof(int));
        long long sum = 0;
        for (size_t i = 0; i < n; ++i) sum += np[i];
        if (factor_stats_.npivots_total < 0) { factor_stats_.npivots_total = 0; factor_stats_.npivots_max = 0; }
        factor_stats_.npivots_total += sum;
        factor_stats_.npivots_max = std::max(factor_stats_.npivots_max, sum);
        ++factor_stats_.npivots_reads;
        npivots_entries_ = static_cast<int>(n);
    }
    int npivots_entries() const { return npivots_entries_; }
    // Restart the pivot counters (BatchPfDriver::solve: they are a run's, not the handle's life)
    void reset_pivot_counts()
    {
        factor_stats_.npivots_total = -1;
        factor_stats_.npivots_max   = -1;
        factor_stats_.npivots_reads = 0;
    }

    const CudssFactorStats& factor_stats() const { return factor_stats_; }

    // Cumulative wall ms of the ANALYSIS runs done by prepare_factorization()
    // (0 in Uniform mode, whose single ANALYSIS the driver times itself).
    double analysis_ms() const { return t_analysis_total_ms_; }
    int    n_analysis()  const { return n_analysis_; }

    // =========================================================================
    // set_values()
    //
    // Notifies cuDSS of the current J values pointer.  CPU call — no GPU work
    // is launched (NonUniform re-uploads its pointer array only when the base
    // pointer actually changed, which no current caller does).  Must be called
    // before the first factor() or refactor() when new J values have been
    // written into d_J_values_batch.
    // =========================================================================
    void set_values(cuda_real_type* d_J_values_batch)
    {
        d_values_cur_ = d_J_values_batch;
        if (mode_ == CudssBatchMode::OwnLu) return;
        if (mode_ != CudssBatchMode::NonUniform) {
            dss_A_.set_values(d_J_values_batch);
            return;
        }
        if (d_J_values_batch == values_base_) return;
        upload_value_pointers(d_J_values_batch);
        cudssStatus_t s = cudssMatrixSetBatchValues(dss_A_.desc, raw_ptrs(d_ptr_values_));
        if (s != CUDSS_STATUS_SUCCESS)
            throw std::runtime_error(
                "[CudssBatchSolver::set_values] cudssMatrixSetBatchValues: cuDSS status="
                + std::to_string(static_cast<int>(s)));
    }

    // =========================================================================
    // bind_slice() — Uniform mode only: point A, x and b at another ubatch-
    // matrix slice of larger buffers (same layout: ubatch × nnz_J values,
    // ubatch × dim_J vectors). CPU calls only. Lets one handle analysed for a
    // few matrices be cycled over consecutive groups of a batch; the factors
    // in the data object are the last factorized slice's, so each slice is
    // (re)factorized right before it is solved.
    // =========================================================================
    void bind_slice(cuda_real_type* d_J_values, cuda_real_type* d_F, cuda_real_type* d_dx)
    {
        if (!cudss_mode_is_uniform(mode_))
            throw std::runtime_error("[CudssBatchSolver::bind_slice] uniform batch mode only");
        d_values_cur_ = d_J_values;
        d_F_cur_ = d_F;
        d_dx_cur_ = d_dx;
        if (mode_ == CudssBatchMode::OwnLu) return;
        dss_A_.set_values(d_J_values);
        dss_x_.set_values(d_dx);
        dss_b_.set_values(d_F);
    }

    // =========================================================================
    // set_active_count() — OwnLu mode only: the next factor / refactor / solve
    // work on the first n matrices of the bound buffers (1 <= n <= ubatch),
    // the others' factors and solutions untouched (own_lu::BatchedLu::
    // set_active). The continuous tail runs on it instead of a second handle
    // (TailSolve). cuDSS has no equivalent that holds in 0.8.0
    // (CUDSS_DATA_UBATCH_MASK, docs/dev_notes/cudss_ubatch_mask.md).
    // =========================================================================
    bool has_active_prefix() const { return mode_ == CudssBatchMode::OwnLu; }
    void set_active_count(int n)
    {
        if (mode_ != CudssBatchMode::OwnLu)
            throw std::runtime_error("[CudssBatchSolver::set_active_count] own LU only");
        own_.set_active(n);
    }
    // What this solver does, for the run options report (run_options.hpp)
    LinearSolverApplied applied() const
    {
        LinearSolverApplied a;
        a.valid = true;
        switch (mode_) {
            case CudssBatchMode::BlockDiag:  a.solver = "cudss_block_diag"; break;
            case CudssBatchMode::NonUniform: a.solver = "cudss_non_uniform"; break;
            case CudssBatchMode::OwnLu:      a.solver = "own_lu"; break;
            default:                         a.solver = "cudss"; break;
        }
        if (mode_ == CudssBatchMode::OwnLu && own_.initialized()) own_.fill_applied(a);
        return a;
    }

    int active_count() const { return mode_ == CudssBatchMode::OwnLu ? own_.active() : ubatch_; }

    // The run's diagnostics (diagnostics.hpp), appended under `role` ("forward", "tail",
    // "adjoint"): the own LU's, the J dump's. Counters reset once taken.
    void take_diagnostics(std::vector<DiagnosticEntry>& out, const std::string& role)
    {
        if (mode_ == CudssBatchMode::OwnLu && own_.initialized()) own_.take_diagnostics(out, role);
        if (dump_id_ >= 0)
            add_diag(out, role + "/dump_j", "h" + std::to_string(dump_id_) + ": J values dumped", dump_count_);
    }

    // =========================================================================
    // factor()   — CUDSS_PHASE_FACTORIZATION  (first numeric factorization)
    // refactor() — CUDSS_PHASE_REFACTORIZATION (subsequent refactorizations)
    // solve()    — CUDSS_PHASE_SOLVE
    //
    // All three are async on the stream bound at initialize() time.
    // =========================================================================
    // Wall-clock ms spent creating the cuDSS handle/config/data in
    // initialize() — pure library/context setup, no ANALYSIS. Dominated by
    // first-touch dlopen + JIT on the first cuDSS use in the process, ~0
    // afterwards.
    double context_init_ms() const { return t_context_init_ms_; }

    CudssBatchMode mode() const { return mode_; }

    void factor()
    {
        prepare_factorization();
        _dump_values();
        if (mode_ == CudssBatchMode::OwnLu) own_.factorize(d_values_cur_);
        else dss_.factorize(dss_A_, dss_x_, dss_b_);
        factorized_since_analysis_ = true;
        _count_pivots();
    }
    void refactor()
    {
        prepare_factorization();
        _dump_values();
        if (mode_ == CudssBatchMode::OwnLu)
            own_.factorize(d_values_cur_);   // no pivot sequence to keep: one numeric phase
        else if (factorized_since_analysis_)
            dss_.refactorize(dss_A_, dss_x_, dss_b_);
        else
            dss_.factorize(dss_A_, dss_x_, dss_b_);
        factorized_since_analysis_ = true;
        _count_pivots();
    }
    void solve()
    {
        if (mode_ != CudssBatchMode::OwnLu) { dss_.solve(dss_A_, dss_x_, dss_b_); return; }
        own_.solve(d_F_cur_, d_dx_cur_);
        own_.refine(d_values_cur_, d_J_outer_, d_J_inner_, d_F_cur_, d_dx_cur_, ir_n_steps_);
    }
    // CUDSS_CONFIG_IR_N_STEPS for the next solves (read at SOLVE, no new ANALYSIS)
    void set_ir_n_steps(int n)
    {
        ir_n_steps_ = n;
        if (mode_ != CudssBatchMode::OwnLu) dss_.set_ir_n_steps(n);
    }

    // Non-copyable, non-movable (cuDSS descriptors hold raw device pointers).
    CudssBatchSolver() = default;
    CudssBatchSolver(const CudssBatchSolver&)            = delete;
    CudssBatchSolver& operator=(const CudssBatchSolver&) = delete;
    CudssBatchSolver(CudssBatchSolver&&)                 = delete;
    CudssBatchSolver& operator=(CudssBatchSolver&&)      = delete;

private:
    // OwnLu: the plan on the order handed in (AMD of the skeleton without
    // one: the raw benchmark), then the device buffers. Host-synchronizes.
    void _own_init(const std::vector<int>* perm)
    {
        cudaStreamSynchronize(cs_);
        std::vector<int> ip(dim_J_ + 1), ix(nnz_J_);
        cudaMemcpy(ip.data(), d_J_outer_, ip.size() * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(ix.data(), d_J_inner_, ix.size() * sizeof(int), cudaMemcpyDeviceToHost);
        user_perm_ = perm ? *perm : own_lu::amd_order(dim_J_, ip, ix);
        const double eps = std::isnan(own_cfg_.pivot_eps) ? own_lu::default_pivot_eps() : own_cfg_.pivot_eps;
        const bool cache = own_cfg_.plan_cache != 0;
        own_.set_config(own_cfg_);
        own_.set_diagnostics(diag_);
        own_.init(*own_lu::build_lu_plan_cached(dim_J_, ip, ix, user_perm_, cache), ubatch_, cs_, eps);
    }

    template <class T>
    void _dump_raw(const std::string& name, const T* h, size_t n) const
    {
        FILE* f = std::fopen((dump_dir_ + "/h" + std::to_string(dump_id_) + "_" + name).c_str(), "wb");
        if (!f) return;
        std::fwrite(h, sizeof(T), n, f);
        std::fclose(f);
    }

    void _dump_init()
    {
        if (diag_.dump_j.empty()) return;
        static int next_id = 0;
        dump_dir_ = diag_.dump_j;
        dump_id_  = next_id++;
        dump_max_ = diag_.dump_j_max;
        cudaStreamSynchronize(cs_);
        std::vector<int> ip(dim_J_ + 1), ix(nnz_J_);
        cudaMemcpy(ip.data(), d_J_outer_, ip.size() * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(ix.data(), d_J_inner_, ix.size() * sizeof(int), cudaMemcpyDeviceToHost);
        _dump_raw("indptr.i32", ip.data(), ip.size());
        _dump_raw("indices.i32", ix.data(), ix.size());
        if (!user_perm_.empty()) _dump_raw("perm_user.i32", user_perm_.data(), user_perm_.size());
        std::vector<int> row(dim_J_, -1);
        size_t written = 0;
        int64_t lu_nnz = mode_ == CudssBatchMode::OwnLu ? own_.n_ent() : -1;
        if (mode_ != CudssBatchMode::OwnLu
            && cudssDataGet(dss_.handle, dss_.data, CUDSS_DATA_PERM_REORDER_ROW, row.data(),
                         row.size() * sizeof(int), &written) == CUDSS_STATUS_SUCCESS)
            _dump_raw("perm_cudss.i32", row.data(), row.size());
        if (mode_ != CudssBatchMode::OwnLu)
            cudssDataGet(dss_.handle, dss_.data, CUDSS_DATA_LU_NNZ, &lu_nnz, sizeof(lu_nnz), &written);
        FILE* f = std::fopen((dump_dir_ + "/h" + std::to_string(dump_id_) + "_meta.txt").c_str(), "w");
        if (f) {
            std::fprintf(f, "dim %d\nnnz %d\nubatch %d\nlu_nnz %lld\nreal_bytes %d\n", dim_J_, nnz_J_,
                         ubatch_, static_cast<long long>(lu_nnz), static_cast<int>(sizeof(cuda_real_type)));
            std::fclose(f);
        }
    }

    void _dump_values()
    {
        if (dump_id_ < 0 || dump_count_ >= dump_max_ || !d_values_cur_) return;
        cudaStreamSynchronize(cs_);
        std::vector<cuda_real_type> h(static_cast<size_t>(ubatch_) * nnz_J_);
        cudaMemcpy(h.data(), d_values_cur_, h.size() * sizeof(cuda_real_type), cudaMemcpyDeviceToHost);
        // named by what is written: the build's real type (FP32 writes 4-byte floats)
        _dump_raw("vals_" + std::to_string(dump_count_++) + (sizeof(cuda_real_type) == 4 ? ".f32" : ".f64"),
                  h.data(), h.size());
    }

    static const void* const* raw_ptrs(thrust::device_vector<void*>& v)
    {
        return static_cast<const void* const*>(
            static_cast<void*>(thrust::raw_pointer_cast(v.data())));
    }

    void upload_value_pointers(cuda_real_type* base)
    {
        std::vector<void*> h(static_cast<size_t>(ubatch_));
        for (size_t i = 0; i < h.size(); ++i)
            h[i] = base + i * static_cast<size_t>(nnz_J_);
        d_ptr_values_.assign(h.begin(), h.end());
        values_base_ = base;
    }

    void announce_mode() const
    {
        if (mode_ == CudssBatchMode::Uniform || mode_ == CudssBatchMode::OwnLu) return;
        static bool announced[4] = {false, false, false, false};
        bool& done = announced[static_cast<int>(mode_)];
        if (done) return;
        done = true;
        std::fprintf(stderr,
                     "[gpusim2grid] cuDSS batch mode: %s (set by environment; "
                     "experimental)\n", cudss_batch_mode_name(mode_));
    }
};

#endif // CUDSS_BATCH_SOLVER_CUH
