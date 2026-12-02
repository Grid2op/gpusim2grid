// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#ifndef TIMING_UTILS_H
#define TIMING_UTILS_H

#include <chrono>
#include <vector>

#include "run_options.hpp"   // OptionRecord
#include "diagnostics.hpp"   // DiagnosticEntry

// ---------------------------------------------------------------------------
// Helper: duration between two steady_clock time points, in milliseconds.
// Wall-clock helper — used only for t_init_ms / t_analyze_ms.
// ---------------------------------------------------------------------------
static double ms_since(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0).count();
}

// ---------------------------------------------------------------------------
// TimingEntry
//
// Holds both the GPU-measured time (via cudaEventElapsedTime) and the
// wall-clock time (via std::chrono) for a single timed phase.
//
//   gpu_ms  — time on the GPU timeline between the two cudaEvent stamps.
//             Excludes kernel-launch overhead and any CPU work in the segment.
//   wall_ms — CPU wall-clock elapsed from start() to stop_ms().
//             Because stop_ms() calls cudaEventSynchronize(), the CPU timer
//             stops *after* the GPU work finishes, so wall_ms >= gpu_ms always.
//             The difference (wall_ms - gpu_ms) is pure driver / launch overhead.
//
// Arithmetic helpers += and + are provided so that per-iteration entries can
// be accumulated into per-phase totals directly:
//   timings.t_spmv += timer.stop_ms();
// ---------------------------------------------------------------------------
struct TimingEntry {
    double gpu_ms  = 0.;
    double wall_ms = 0.;

    TimingEntry& operator+=(const TimingEntry& rhs) {
        gpu_ms  += rhs.gpu_ms;
        wall_ms += rhs.wall_ms;
        return *this;
    }
    TimingEntry operator+(const TimingEntry& rhs) const {
        return {gpu_ms + rhs.gpu_ms, wall_ms + rhs.wall_ms};
    }
    TimingEntry operator/(double d) const {
        return {gpu_ms / d, wall_ms / d};
    }
};

// ---------------------------------------------------------------------------
// AcPfTimings
//
// All durations in milliseconds.
//
// One-time setup fields (plain double — no GPU event available for these):
//   t_init_ms     — wall-clock total: member construction (CUDA-context creation)
//                   + pvpq sort + J sparsity build + H→D uploads
//                   + cuSPARSE descriptor creation.  Mixed CPU/GPU work; an event
//                   pair would only capture the GPU tail, so chrono is used.
//                   Sub-components (sum to ≈ t_init_ms, remainder = cuSPARSE setup):
//     t_build_J_ms  — sub-phase: pvpq sort + build_J_structure() (CPU only):
//                     derives J CSR sparsity pattern and the four scatter maps
//                     (d_map_j11/12/21/22) that link Ybus nonzeros to J entries.
//     t_upload_ms   — sub-phase: all H→D data transfers: Ybus values + CSR
//                     indices, scatter maps, Sbus, V_init, J skeleton arrays.
//     t_context_init_ms — sub-phase: CUDA-context creation (charged from the
//                     first-declared ctor_clock_ member, since the CudaStream
//                     member's cudaStreamCreate() triggers it before the
//                     constructor body even starts) + cuSPARSE/cuDSS handle
//                     and descriptor creation. On the FIRST solve in a process
//                     this pays lazy context creation and the cuSPARSE/cuDSS
//                     dlopen + PTX-JIT, which can dominate everything else
//                     (tens of ms) and has nothing to do with grid size or
//                     the solve itself. Split out of the "everything else in
//                     the constructor" remainder precisely so that one-time
//                     library warm-up is never mistaken for solve time --
//                     call gpusim2grid.warmup() before timing anything to
//                     move it out of the measured region entirely.
//   t_analyze_ms  — wall-clock: cuDSS symbolic analysis / reordering (done once).
//   t_prepare_jt_ms — wall-clock: ensure_JT() -- builds Jᵀ (host transpose of
//                     the J skeleton) and factorizes it with a dedicated cuDSS
//                     context, for the adjoint (backward-pass) solve. Paid by
//                     the FIRST solve_JT(), not at construction (0 for a
//                     forward-only session); comparable in cost to
//                     t_analyze_ms + t_first_factorize since it repeats
//                     equivalent symbolic-analysis + factorization work on the
//                     transposed system. Accumulates (a refactorization after
//                     resolve() adds to it).
//
// Per-iteration accumulated totals (TimingEntry: gpu + wall):
//   t_spmv        — cuSPARSE SpMV: Ibus = Ybus·V
//   t_fill_F      — fill_FP_kernel + fill_FQ_kernel
//   t_fill_J      — fill_J_kernel: compute J non-zeros from V and Ibus
//   t_first_factorize — cuDSS FACTORIZATION (iter 0 only)
//   t_refactorize     — cuDSS REFACTORIZATION (iter > 0), accumulated total
//   t_solve       — cuDSS SOLVE: dx = J⁻¹·(−F)
//   t_update_V    — update_Va_kernel + update_Vm_kernel
//
// nb_iter   : number of NR iterations executed
// converged : whether ‖F‖∞ < tol at exit
//
// D→H (wall-clock only):
//   t_copy_v_to_host_ms — copy_V_to_host(): the D→H copy behind get_v().
//
// Note on presolved_v (init_from_n_powerflow): when the caller trusts Vinit as
// already converged, the NR loop is skipped entirely (nb_iter == 0) after one
// validation fill_F/fill_J/FACTORIZE — t_solve/t_update_V/t_refactorize stay 0
// unless an augmented-ledger extension (distributed slack / HVDC / VC) is
// active, in which case one solve + feature-state update still runs to seed
// that extension's running state. The aggregation methods below are plain
// sums of these fields, so they remain correct in either mode; only their
// *composition* differs (dominated by t_first_factorize/t_analyze_ms in the
// presolved_v fast path vs. spread across every NR iteration otherwise).
//
// Aggregation (read-only, computed — no new state):
//   t_cpu_preprocess_ms() — t_build_J_ms + t_ground_truth_check_ms (both pure
//                           CPU; see t_ground_truth_check_ms's own doc above).
//   t_host_to_device_ms() — alias for t_upload_ms (already pure H→D).
//   t_context_init_ms     — one-time CUDA/cuSPARSE/cuDSS library + context
//                           init (its own bucket, not part of any other).
//   t_device_to_host_ms() — alias for t_copy_v_to_host_ms.
//   t_gpu_compute_ms()    — t_analyze_ms + all per-iteration GPU-phase wall time.
//   t_grand_total_ms()    — everything above; should match an external
//                           stopwatch wrapped around construction → get_v().
// ---------------------------------------------------------------------------
struct AcPfTimings {
    // --- one-time setup (wall-clock only, mixed CPU/GPU) ---
    double t_init_ms    = 0.;   // total: see sub-fields below
    double t_build_J_ms = 0.;   // sub-phase: J sparsity + scatter maps (CPU)
    double t_upload_ms  = 0.;   // sub-phase: H→D data transfers
    double t_context_init_ms = 0.;  // sub-phase: cuSPARSE/cuDSS ctx (+ first-touch CUDA init)
    double t_analyze_ms = 0.;   // cuDSS symbolic analysis
    double t_prepare_jt_ms = 0.;   // Jᵀ transpose + cuDSS analyze/factorize (adjoint setup)
    // Wall time of LSGrid::check_solution(), copied in from LedgerData. This
    // work happens BEFORE the C++ constructor's own t_wall_start (inside
    // extract_ledger_data(), ls2g_bridge.cpp) but is still CPU preprocessing
    // within the same caller-facing construction call (e.g. a single
    // `ContingencyAnalysisGPU(grid, ...)`), so it's folded into
    // t_cpu_preprocess_ms()/t_grand_total_ms() below rather than excluded.
    // Zero when built without a ledger, or without presolved_v.
    double t_ground_truth_check_ms = 0.;

    // --- per-iteration totals (GPU + wall) ---
    TimingEntry t_spmv;
    TimingEntry t_fill_F;
    TimingEntry t_fill_J;
    TimingEntry t_first_factorize;   // FACTORIZATION (iter 0 only)
    TimingEntry t_refactorize;       // REFACTORIZATION (iter > 0)
    TimingEntry t_mismatch;
    TimingEntry t_solve;
    TimingEntry t_update_V;

    // --- D→H (wall-clock only) ---
    double t_copy_v_to_host_ms = 0.;   // copy_V_to_host(): D→H copy behind get_v()

    int  nb_iter      = 0;
    int  n_refactorize = 0;   // number of refactorize calls (nb_iter - 1)
    bool converged    = false;

    // Mean time per NR iteration.
    TimingEntry t_per_iter() const {
        if (nb_iter <= 0) return {};
        TimingEntry sum = t_spmv + t_fill_F + t_fill_J
                        + t_first_factorize + t_refactorize + t_solve + t_update_V;
        return sum / static_cast<double>(nb_iter);
    }

    TimingEntry t_total() const {
        TimingEntry res;
        res.wall_ms = t_analyze_ms;
        res += t_spmv + t_fill_F + t_fill_J
             + t_first_factorize + t_refactorize + t_solve + t_update_V;
        return res;
    }

    // Note: t_total() intentionally excludes t_prepare_jt_ms (adjoint setup is
    // not part of the forward-solve "total"); t_gpu_compute_ms()/
    // t_grand_total_ms() below include it since it's real GPU work, paid by
    // the first adjoint solve.

    // --- coarse aggregation (read-only; see note above) ---
    // t_build_J_ms + t_ground_truth_check_ms: the latter is CPU work that
    // happened before t_init_ms's own span started (see its doc above), so
    // t_cpu_preprocess_ms() + t_host_to_device_ms() == t_init_ms +
    // t_ground_truth_check_ms (not == t_init_ms alone) -- t_grand_total_ms()
    // below adds it in exactly once via this bucket.
    double t_cpu_preprocess_ms() const { return t_build_J_ms + t_ground_truth_check_ms; }
    // t_init_ms is one continuous wall-clock span covering build_J + upload
    // + cuSPARSE/cuDSS handle & descriptor creation; the first and last of
    // those have their own fields, so this subtracts both and reports the
    // exact non-overlapping H→D remainder (≈ t_upload_ms plus whatever small
    // untimed slack sits between the sub-phases).
    double t_host_to_device_ms() const {
        return t_init_ms - t_build_J_ms - t_context_init_ms;
    }
    double t_device_to_host_ms() const { return t_copy_v_to_host_ms; }

    double t_gpu_compute_ms() const {
        return t_analyze_ms + t_prepare_jt_ms
             + (t_spmv + t_fill_F + t_fill_J + t_first_factorize
                + t_refactorize + t_solve + t_update_V + t_mismatch).wall_ms;
    }

    double t_grand_total_ms() const {
        return t_init_ms + t_gpu_compute_ms() + t_copy_v_to_host_ms;
    }
};

// =============================================================================
// Add this struct to timing_utils.hpp after AcPfTimings
// =============================================================================

// One round of the continuous schedule, its times in wall ms: the Newton phases (and their
// GPU time), the residual pass, its D->H, the gather of the rows that converged, the outer
// model's decisions, its loads and the controls written, the compaction. t_round_ms is the
// whole round; what it has beyond those parts is the eviction and the launches.
struct RoundRecord {
    int n_cur = 0, n_live = 0, n_leave = 0, n_resolve = 0, n_load_real = 0, n_load_base = 0, n_moves = 0;
    double t_round_ms = 0., t_newton_wall_ms = 0., t_newton_gpu_ms = 0., t_residual_ms = 0.;
    double t_res_sync_ms = 0., t_gather_ms = 0., t_decide_ms = 0., t_load_ms = 0.;
    double t_controls_ms = 0., t_compact_ms = 0.;
};

// ---------------------------------------------------------------------------
// ContingencyTimings
//
// All durations in milliseconds.
//
// One-time setup (wall-clock only — mixed CPU/GPU):
//   t_base_case_ms   — AcPfNrState construction: full base-case NR to convergence,
//                      including J sparsity build, H→D uploads, cuDSS analysis,
//                      and all NR iterations (or, under presolved_v, one
//                      validation fill_F/fill_J/FACTORIZE instead of a loop —
//                      see AcPfTimings' note on presolved_v).  The build_J /
//                      upload sub-components are folded into t_preprocess_ms
//                      and t_alloc_ms below for a complete cross-cutting
//                      picture; t_base_case_solve_only_ms exposes the
//                      non-overlapping remainder (analyze + NR/validation)
//                      so a grand total can be computed without double-
//                      counting the folded share. Kept for convenience/
//                      backwards-compat; grand-total composition uses the
//                      decomposed pieces instead.
//   t_preprocess_ms  — all CPU preprocessing (pure CPU, no GPU work mixed in):
//                        • base-case: pvpq sort + build_J_structure() (scatter maps)
//                        • contingency: resolve_indices + connectivity check
//                          + build_flat_patches
//                        • injection: per-scenario Sbus build (P,Q → per-unit complex)
//   t_alloc_ms       — H→D data transfers + device buffer allocation:
//                        • base-case: Ybus values/indices, scatter maps, Sbus,
//                          V_init, J skeleton (from AcPfNrState ctor)
//                        • block-diagonal CSR structure + chunk-sized working
//                          buffers (BatchPfDriver ctor)
//   t_analysis_ms    — cuDSS ANALYSIS (symbolic factorization) + policy
//                      init only — the batch cuDSS context creation it used to
//                      include is now in t_context_init_ms (NOT source-specific
//                      setup either — see
//                      t_source_init_ms; base-case analysis is inside
//                      t_base_case_ms / t_base_case_solve_only_ms)
//   t_source_init_ms — source-specific one-time GPU setup, split out of what
//                      used to be bundled into t_analysis_ms: flat-patch/mask
//                      H→D upload (contingency) or full Sbus_all H→D upload +
//                      one-time Ybus D→D tiling (injection)
//   t_branch_data_upload_ms — H→D upload of branch admittances
//                      (set_branch_data(), called from compute_flows())
//   t_context_init_ms — one-time CUDA/cuSPARSE/cuDSS library + context init:
//                      the base case's own handle/descriptor creation plus the
//                      batch solver's cuDSS context creation, both split out of
//                      what used to sit inside t_base_case_solve_only_ms /
//                      t_analysis_ms. On the FIRST such call in a process this
//                      is where CUDA-context creation and the cuSPARSE/cuDSS
//                      dlopen + PTX-JIT land — tens of ms that scale with
//                      nothing and vanish on every subsequent session in the
//                      same process. Call gpusim2grid.warmup() before timing
//                      to move it out of the measured region entirely.
//                      Deliberately NOT part of t_gpu_compute_ms(): it is
//                      process warm-up, not work done for this batch.
//   t_base_case_solve_only_ms — non-overlapping remainder of t_base_case_ms:
//                      cuDSS analyze + NR iterations (or presolved_v
//                      validation) only, excluding the build_J/upload share
//                      already folded into t_preprocess_ms/t_alloc_ms and the
//                      context-init share split into t_context_init_ms.
//                      Under init_from_n_powerflow=True (presolved_v) with
//                      lightsim2grid ground truth available there is no solve
//                      and no cuDSS context at all, so this is ~0.2 ms — if
//                      you see tens of ms here on a warm process, the base
//                      case really is iterating.
//   t_copy_flows_to_host_ms  — D→H download of or_amps/ex_amps (compute_flows())
//   t_copy_V_to_host_ms      — D→H download behind get_V_results()/.to_numpy()
//   t_copy_residuals_to_host_ms — D→H download behind get_residuals()/.to_numpy()
//
// Per-chunk accumulated totals (TimingEntry: gpu_ms + wall_ms):
//   t_tile_V         — cudaMemcpyAsync: d_V_base tiled into d_V_batch
//   t_tile_Ybus      — cudaMemcpyAsync: base Ybus values tiled into d_Ybus_values_batch
//   t_patch_Ybus     — apply_contingencies_kernel: subtract Ybus deltas
//   t_tile_Sbus      — injection only: D→D Sbus row-slice copy + phantom-pad
//                      (stays zero for contingency, same convention as
//                      t_tile_Ybus/t_patch_Ybus staying zero for injection)
//   t_spmv           — cuSPARSE block-diagonal SpMV: Ibus = Ybus_batch · V_batch
//   t_fill_F         — fill_FP_kernel + fill_FQ_kernel
//   t_fill_J         — fill_J_kernel
//   t_first_factorize — cuDSS FACTORIZATION, single call at chunk 0 / iter 0
//   t_refactorize     — cuDSS REFACTORIZATION, all subsequent calls (accumulated)
//   t_solve          — cuDSS SOLVE
//   t_update_V       — step scaling (MaxVoltageChange) + update_Va_kernel + update_Vm_kernel
//   t_residual       — final SpMV + fill_F + compute_residuals_kernel (post-loop)
//   t_store_V        — cudaMemcpyAsync: chunk d_V_batch → d_V_results
//   t_flow_computation — compute_branch_flows_kernel (+ a small incidental H→D
//                      upload of the tripped-branch zero-index list, for
//                      contingency only — kept bundled since it's tiny and
//                      tightly coupled to the flow kernel)
//
// Metadata:
//   n_contingencies  — total number of contingencies
//   n_chunks         — ceil(n_contingencies / chunk_size)
//   chunk_size       — batch_size (maximum, last chunk may be smaller)
//   nb_iter          — fixed NR iterations per chunk
//
// Coarse aggregation (read-only, computed — no new state):
//   t_cpu_preprocess_ms() — t_preprocess_ms + t_ground_truth_check_ms (both pure
//                           CPU; the latter precedes t_preprocess_ms itself but
//                           is still part of the same caller-facing construction
//                           call -- see AcPfTimings::t_ground_truth_check_ms).
//   t_host_to_device_ms() — t_alloc_ms + t_source_init_ms + t_branch_data_upload_ms.
//                           Approximate: t_source_init_ms includes a D→D Ybus
//                           tile for the injection sweep (not host-touching),
//                           bundled here rather than with GPU compute since
//                           it's one-time setup, not a per-chunk kernel.
//   t_device_to_host_ms() — t_copy_flows_to_host_ms + t_copy_V_to_host_ms
//                           + t_copy_residuals_to_host_ms (exact — pure D→H).
//   t_gpu_compute_ms()    — t_base_case_solve_only_ms + t_analysis_ms
//                           + t_chunks_total_wall_ms(). Excludes
//                           t_context_init_ms (see its doc above).
//   t_grand_total_ms()    — sum of the five buckets above; should match an
//                           external stopwatch wrapped around construction →
//                           first run() → compute_flows() → .to_numpy() calls.
//                           Caveat: t_base_case_solve_only_ms (like
//                           t_base_case_ms) is captured once at construction;
//                           a second run() on the same solver (reusing the
//                           base case) will still report it, overstating that
//                           call's true incremental wall time by roughly that
//                           amount.
// ---------------------------------------------------------------------------
struct BatchTimings {
    // --- one-time setup ---
    double t_base_case_ms         = 0.;
    double t_preprocess_ms        = 0.;
    double t_alloc_ms             = 0.;
    double t_analysis_ms          = 0.;
    double t_source_init_ms       = 0.;
    double t_branch_data_upload_ms = 0.;
    double t_context_init_ms      = 0.;
    double t_base_case_solve_only_ms = 0.;
    // See AcPfTimings::t_ground_truth_check_ms -- folded in here from
    // base_state_->timings, and folded into t_cpu_preprocess_ms()/
    // t_grand_total_ms() below (CPU work within the same caller-facing
    // construction call, even though it precedes any session object).
    double t_ground_truth_check_ms = 0.;
    double t_copy_flows_to_host_ms = 0.;
    double t_copy_V_to_host_ms     = 0.;
    double t_copy_residuals_to_host_ms = 0.;
    // compute_limit_violations only; zero unless enabled.
    double t_violation_setup_ms         = 0.;   // H->D limits upload + buffer alloc (set_violation_limits())
    double t_copy_violations_to_host_ms = 0.;   // D->H across the 10 get_violation_*() accessors
    // compute_physical_violations only; zero unless enabled: H->D plan upload +
    // buffer alloc + the base ("n") checks (set_bus_q_check / run_bus_q_check_n,
    // set_hvdc_p_check / run_hvdc_p_check_n, set_gen_p_check / run_gen_p_check_n,
    // set_gen_pv_release_check / run_gen_pv_release_check_n)
    double t_physical_setup_ms = 0.;

    // --- per-chunk accumulated (TimingEntry: gpu + wall) ---
    TimingEntry t_tile_V;
    TimingEntry t_tile_Ybus;
    TimingEntry t_patch_Ybus;
    TimingEntry t_tile_Sbus;         // injection only; zero for contingency
    TimingEntry t_spmv;
    TimingEntry t_fill_F;
    TimingEntry t_fill_J;
    TimingEntry t_first_factorize;   // single FACTORIZATION call (chunk 0, iter 0)
    TimingEntry t_refactorize;       // all subsequent REFACTORIZATION calls
    TimingEntry t_solve;
    TimingEntry t_update_V;
    TimingEntry t_residual;
    TimingEntry t_store_V;
    // check_limit_violations_kernel only; zero unless compute_limit_violations
    // is enabled -- see t_store_V for the rest of that phase (nr_mask_v_nan +
    // the V-results store, both unconditional).
    TimingEntry t_violation_check;
    // check_bus_q_violations_kernel / check_hvdc_p_violations_kernel only; zero
    // unless compute_physical_violations is on.
    TimingEntry t_bus_q_check;
    TimingEntry t_hvdc_p_check;
    TimingEntry t_gen_p_check;       // check_gen_p_violations_kernel, same gate
    TimingEntry t_gen_pv_release_check;   // check_gen_pv_release_violations_kernel, same gate
    TimingEntry t_flow_computation;
    // continuous batching only: the per-round host work of the scheduler --
    // the D->H of the slots' residuals, the decisions, the H->D of the
    // eviction map and the load list (wall time; gpu_ms stays 0).
    TimingEntry t_schedule;
    // its breakdown (wall; NOT added again to any total): the D->H of the S
    // residuals and the sync it waits on; with outer loops, the gather of the
    // converged leaving slots (kernels, D->H, sync) and the host model's
    // decisions (OuterHook::on_solved); the rest (decision loop, eviction map,
    // load list, H->D) is t_schedule minus these three.
    TimingEntry t_sched_res_sync;
    TimingEntry t_oc_gather;
    TimingEntry t_oc_decide;
    // outer loops: the controls of the re-entering / loaded slots
    // (_oc_write_controls: host packing, H->D, Sbus re-read, sync), wall.
    TimingEntry t_oc_controls;
    // outer loops: the host model's own setup of the run and of every slot
    // (OuterHook::begin, _oc_setup, OuterHook::load on each (re)load), wall.
    TimingEntry t_oc_load;
    // continuous batching, the tail (TailConfig): the moves of the live
    // rows into the first slots (host bookkeeping, H->D of the move list, the
    // row copies, OuterHook::move) and the prefix SpMV / G-matrix cuDSS
    // handle set up on the way, wall.
    TimingEntry t_tail_compact;

    // Whole-call wall clocks (ms), to find what no phase above covers:
    // BatchPfDriver::solve() from entry to return, and the session's run()
    // around it (source build, driver build + cuDSS ANALYSIS of a cold run,
    // the outer loops' row inputs, the post-solve folding). Not added to any
    // total.
    double t_driver_solve_wall_ms = 0.;
    double t_session_run_wall_ms  = 0.;
    // Continuous scheduling, how the rounds split (ms, not added to any total): every slot
    // in use, from the initial load to the tail's first compaction (to the end of the rounds
    // without a tail), and the tail, from that compaction to the end of the rounds.
    double t_main_phase_wall_ms = 0.;
    double t_tail_phase_wall_ms = 0.;

    // --- metadata ---
    //
    // n_contingencies is the count of batch elements; kept under this name
    // for backwards compatibility with existing Python callers.  For the
    // injection sweep it is n_scenarios.
    int n_contingencies  = 0;
    int n_chunks         = 0;
    int chunk_size       = 0;
    int nb_iter          = 0;
    int n_refactorize    = 0;   // number of refactorize calls (n_chunks * nb_iter - 1)
    int n_disconnected   = 0;   // contingencies skipped (would disconnect the grid)
    // scheduling (BatchScheduling: 0 = chunked, 1 = continuous). For the
    // continuous schedule n_chunks is 0, chunk_size the slot count S, nb_iter
    // the per-row budget, and these three describe the run:
    int    scheduling        = 0;
    int    nb_iter_per_round = 0;   // k
    int    n_rounds          = 0;   // rounds of k iterations
    double occupancy         = 0.;  // useful row-iterations / slot-iterations run (S per round, n_cur in the tail)
    // the tail (TailConfig): rounds run on the compacted live rows (cuDSS: the
    // group_size-matrix handle; own LU: the active prefix), and the slot moves
    // that compaction made
    int    n_tail_rounds     = 0;
    int    n_slot_moves      = 0;
    // the live rows summed over the rounds, before the tail and in it (phantom slots not
    // counted): what t_main_phase_wall_ms / t_tail_phase_wall_ms solved
    long long n_main_row_rounds = 0;
    long long n_tail_row_rounds = 0;
    // base-case loads of freed slots once the queue is empty, and those the tail made
    // unnecessary (the slot overwritten by a moved row, or out of the rounds)
    long long n_base_loads = 0;
    long long n_base_loads_skipped = 0;
    // outer loops: the rows whose loops' state was set up by the host model (every load with
    // outer_loops_backend HOST; with DEVICE, the rows not copied from a template on the device)
    long long n_oc_host_loads = 0;
    // continuous: one record per round (the first one includes the initial load)
    std::vector<RoundRecord> round_records;
    // what ContingencyAnalysisSession::run does around the driver's solve (wall, ms): the
    // reference choice and checks, the source (connectivity, masks, patches), the
    // redistribute_slack pre-pass, the driver's construction (allocations, ANALYSIS), the
    // outer model's row overrides, and what follows the solve
    double t_sess_ref_ms = 0.;
    double t_sess_source_ms = 0.;
    double t_sess_prepass_ms = 0.;
    double t_sess_driver_ctor_ms = 0.;
    double t_sess_overrides_ms = 0.;
    double t_sess_after_ms = 0.;

    // --- batched adjoint (ScenarioSweepSession::solve_JT_batch, differentiable
    //     wrapper) -- CUMULATIVE over the life of the batch driver, all zero
    //     until the first backward pass; NOT part of any aggregate above (the
    //     adjoint is a separate call from run()). ---
    double      t_adjoint_build_ms = 0.;   // Jᵀ skeleton/map + buffers + cuDSS ANALYSIS (first backward only)
    TimingEntry t_adjoint_first_factorize; // single FACTORIZATION of Jᵀ (first backward only)
    TimingEntry t_adjoint_refactorize;     // REFACTORIZATION of Jᵀ (every later backward after a new forward)
    TimingEntry t_adjoint_solve;           // SOLVE with Jᵀ (every backward)
    TimingEntry t_adjoint_rebuild_J;       // continuous runs: reload of the rows + J at their converged V (every backward)
    int adjoint_n_analysis    = 0;         // 0 or 1 per driver life
    int adjoint_n_factorize   = 0;         // 0 or 1 per driver life
    int adjoint_n_refactorize = 0;
    int adjoint_n_solve       = 0;

    // --- cuDSS factor statistics of the forward solver's last ANALYSIS
    //     (CudssBatchSolver::factor_stats(); -1 = not reported). Not timings.
    //     lu_nnz is per system (uniform batch: the shared pattern); the memory
    //     estimates cover the whole chunk as cuDSS allocates it. ---
    long long cudss_lu_nnz                     = -1;  // CUDSS_DATA_LU_NNZ, one system
    long long cudss_mem_device_permanent_bytes = -1;  // CUDSS_DATA_MEMORY_ESTIMATES[0]
    long long cudss_mem_device_peak_bytes      = -1;  // [1]
    long long cudss_mem_host_permanent_bytes   = -1;  // [2]
    long long cudss_mem_host_peak_bytes        = -1;  // [3]

    // --- prototype (docs/dev_notes/batched_lu_and_constrained_ordering.md) ---
    // Whether cuDSS's CUDSS_DATA_PERM_REORDER_ROW/COL after ANALYSIS equal the
    // user permutation handed over (reordering_alg Ls2gConstrained): 1 yes,
    // 0 no, -1 no user permutation.
    int       cudss_user_perm_honoured         = -1;
    // CUDSS_DATA_NPIVOTS (pivots cuDSS perturbed), read after every
    // factorization of the forward batch (the continuous tail's handle
    // included) when GPUSIM2GRID_COUNT_PIVOTS is set (host sync per
    // factorization); -1 otherwise. Summed over this run (not the driver's
    // life), the largest single read, and the number of reads.
    long long cudss_npivots_total              = -1;
    long long cudss_npivots_max                = -1;
    long long cudss_npivots_reads              = 0;

    // Total wall-clock time for all chunks (excludes one-time setup).
    double t_chunks_total_wall_ms() const {
        return (t_tile_V         + t_tile_Ybus      + t_patch_Ybus
              + t_tile_Sbus      + t_spmv           + t_fill_F
              + t_fill_J         + t_first_factorize + t_refactorize
              + t_solve          + t_update_V       + t_residual
              + t_store_V        + t_violation_check + t_bus_q_check
              + t_hvdc_p_check   + t_gen_p_check     + t_gen_pv_release_check
              + t_flow_computation + t_schedule + t_oc_controls
              + t_oc_load + t_tail_compact).wall_ms;
    }

    // The run's options report (docs/dev_notes/run_options.md): set by the Python side
    // right after the run (session.set_run_options), so that it travels with these timings.
    std::vector<OptionRecord> options;
    std::vector<std::string> options_warnings;   // unknown or ineffective variables, ...
    // What the run measured about itself (diagnostics.hpp): collected by the session right
    // after the run (collect_diagnostics), the solvers' and the outer-loop models' entries.
    std::vector<DiagnosticEntry> diagnostics;

    // Mean wall time per contingency (across all chunks).
    double t_per_contingency_ms() const {
        return n_contingencies > 0
            ? t_chunks_total_wall_ms() / n_contingencies
            : 0.;
    }

    // --- coarse aggregation (read-only; see note above) ---
    double t_cpu_preprocess_ms() const { return t_preprocess_ms + t_ground_truth_check_ms; }

    double t_host_to_device_ms() const {
        return t_alloc_ms + t_source_init_ms + t_branch_data_upload_ms
             + t_violation_setup_ms + t_physical_setup_ms;
    }

    double t_device_to_host_ms() const {
        return t_copy_flows_to_host_ms + t_copy_V_to_host_ms
             + t_copy_residuals_to_host_ms + t_copy_violations_to_host_ms;
    }

    double t_gpu_compute_ms() const {
        return t_base_case_solve_only_ms + t_analysis_ms + t_chunks_total_wall_ms();
    }

    double t_grand_total_ms() const {
        return t_cpu_preprocess_ms() + t_host_to_device_ms()
             + t_context_init_ms
             + t_gpu_compute_ms()    + t_device_to_host_ms();
    }
};

// Backwards-compatibility alias: existing C++ code that referenced
// ContingencyTimings continues to compile unchanged.
using ContingencyTimings = BatchTimings;

#endif // TIMING_UTILS_H