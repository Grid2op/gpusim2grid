// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// =============================================================================
// contingency/driver.cuh
// =============================================================================
//
// run_nr_loop<Policy>  —  templated Newton-Raphson iteration driver
//
// Executes nb_iter fixed NR iterations.  The Policy type controls two
// compile-time decisions:
//
//   Policy::needs_fresh_jacobian  — fill_J_kernel called every iteration
//   Policy::needs_iter0_jacobian  — fill_J_kernel called at iter==0 only
//
// and one runtime decision delegated to the policy:
//
//   Policy::solve_iter(CudssBatchSolver&, ...)
//     — decides when to call set_values / factor / refactor / solve on the
//       solver (which owns the cuDSS context and descriptors).
//
// All physics kernels (fill_FP, fill_FQ, fill_J, update_Va, update_Vm) live in
// acpf_nr_kernels.{cuh,cu} and are called by the driver — never by policies.
// Adding a new policy never requires touching kernel code.
//
// include-from: CUDA .cu files only (kernel launch syntax requires NVCC).
// =============================================================================

#ifndef CONTINGENCY_DRIVER_CUH
#define CONTINGENCY_DRIVER_CUH

#include "../nr_iter_step.cuh"    // NrIterBuffers, NrIterTimings, BS
#include "../acpf_nr_kernels.cuh" // fill_FP_kernel, fill_FQ_kernel, fill_J_kernel,
                                  // update_Va_kernel, update_Vm_kernel
#include "../cuda_utils.h"        // CuSpMV, CudaTimer
#include "../timing_utils.hpp"    // BatchTimings
#include "strategies/cudss_batch_solver.cuh"

// =============================================================================
// TailSolve — the linear solve of a continuous run's tail (BatchPfDriver::
// _compact_tail): the live rows sit in the first n_groups * G slots.
//
//   cuDSS    one more handle analysed for G matrices is pointed at each group
//            of G slots in turn (CudssBatchSolver::bind_slice), refactorized
//            and solved. Nothing has to survive between groups since every
//            iteration refactorizes (the policy is PolicyRefactorEvery).
//            cuDSS 0.8.0's uniform batch costs over an order of magnitude more
//            from 16 matrices on (docs/dev_notes/outer_loops_performance.md),
//            whence groups of at most 15.
//   own LU   (prefix) the forward's own solver on its first n_groups * G
//            matrices (CudssBatchSolver::set_active_count), one call: no
//            second plan, no groups to cycle; G is only the compaction's
//            granularity. The full batch is restored before returning.
//
// Same timing buckets as the policy's.
// =============================================================================
struct TailSolve {
    CudssBatchSolver* solver   = nullptr;
    int               G        = 0;
    int               n_groups = 0;
    int               dim_J    = 0;
    int               nnz_J    = 0;
    bool              prefix   = false;

    // Returns the REFACTORIZATIONs done (a fresh handle FACTORIZES first).
    int solve(cuda_real_type* d_J, cuda_real_type* d_F, cuda_real_type* d_dx,
              CudaTimer& timer, NrIterTimings& t)
    {
        if (prefix) {
            // the full batch back on every way out: a throw from refactor() /
            // solve() must not leave a reused driver's forward solver on the prefix
            struct RestoreActive {
                CudssBatchSolver* s; int full;
                ~RestoreActive() { s->set_active_count(full); }
            } restore{solver, solver->active_count()};
            solver->bind_slice(d_J, d_F, d_dx);   // the forward's own buffers (pointers only)
            solver->set_active_count(n_groups * G);
            const bool refac = solver->factorized_since_analysis_;
            timer.start();
            solver->refactor();
            if (refac) t.t_refactorize += timer.stop_ms();
            else       t.t_first_factorize += timer.stop_ms();
            timer.start();
            solver->solve();
            t.t_solve += timer.stop_ms();
            return refac ? 1 : 0;
        }
        int n_refac = 0;
        for (int g = 0; g < n_groups; ++g) {
            const size_t s0 = static_cast<size_t>(g) * static_cast<size_t>(G);
            solver->bind_slice(d_J + s0 * nnz_J, d_F + s0 * dim_J, d_dx + s0 * dim_J);
            const bool refac = solver->factorized_since_analysis_;
            timer.start();
            solver->refactor();
            if (refac) { t.t_refactorize += timer.stop_ms(); ++n_refac; }
            else       { t.t_first_factorize += timer.stop_ms(); }
            timer.start();
            solver->solve();
            t.t_solve += timer.stop_ms();
        }
        return n_refac;
    }
};

// zero_skipped_steps_kernel -- dx = 0 on the slots NrIterBuffers::d_skip_step
// flags (one block per slot): their V and every other unknown stay where they are.
template <typename R>
__global__ void zero_skipped_steps_kernel(R* __restrict__ d_dx, const int* __restrict__ d_skip,
                                          int dim_J, int batch)
{
    const int b = blockIdx.x;
    if (b >= batch || d_skip[b] == 0) return;
    R* dx = d_dx + static_cast<size_t>(b) * dim_J;
    for (int k = threadIdx.x; k < dim_J; k += blockDim.x) dx[k] = R(0);
}

// =============================================================================
// run_nr_loop<Policy>
//
// Executes nb_iter fixed Newton-Raphson iterations on the current chunk buffers.
// Accumulates per-phase timings into t (caller-owned BatchTimings).
//
// Parameters
// ----------
//   policy        — NR policy instance; begin_chunk() and solve_iter() called here
//   linear_solver — cuDSS batch solver (owns A/x/b); passed into policy.solve_iter()
//   spmv          — cuSPARSE block-diagonal SpMV handle for this chunk
//   buf           — non-owning raw pointer bundle (d_V, d_F, d_dx, d_J, …)
//   n_bus         — number of buses (per system)
//   n_pvpq        — |PV| + |PQ| buses
//   n_pq          — |PQ| buses
//   dim_J         — Jacobian dimension = n_pvpq + n_pq
//   nnz_Y         — non-zeros in Ybus (per system)
//   nnz_J         — non-zeros in J   (per system)
//   batch_size    — number of systems per chunk (ALWAYS the full batch, including
//                   phantom slots padded to batch_size in the last chunk; a
//                   continuous run's compacted tail: the first n_groups * G slots)
//   nb_iter       — number of NR iterations (fixed; no convergence check)
//   cs            — CUDA stream (all kernels launched on this stream)
//   timer         — stream-bound CudaTimer (reused across phases)
//   t             — BatchTimings accumulator (updated in-place)
//   tail          — null, or the continuous tail's solve (a small cuDSS handle
//                   cycled over groups, or the own LU's active prefix): it then
//                   does the linear solve instead of the policy (and spmv is
//                   the prefix one, over batch_size slots)
// =============================================================================
template <typename Policy>
inline void run_nr_loop(
    Policy&              policy,
    CudssBatchSolver&    linear_solver,
    CuSpMV&              spmv,
    const NrIterBuffers& buf,
    int                  n_bus,
    int                  n_pvpq,
    int                  n_pq,
    int                  dim_J,
    int                  nnz_Y,
    int                  nnz_J,
    int                  batch_size,
    int                  nb_iter,
    cudaStream_t         cs,
    CudaTimer&           timer,
    BatchTimings&  t,
    TailSolve*           tail = nullptr)
{
    policy.begin_chunk();
    linear_solver.begin_chunk();

    for (int iter = 0; iter < nb_iter; ++iter) {
        NrIterTimings step;

        // ①+②  d_Ibus_batch = Ybus_batch · d_V_batch and −[ΔP, ΔQ] into the
        //       ledger P/Q rows (one fused kernel when possible, nr_spmv_fill_F;
        //       timed as t_spmv, t_fill_F then holds the feature mismatch + masks)
        timer.start();
        nr_spmv_fill_F(spmv, buf, n_bus, nnz_Y, dim_J, batch_size, cs,
                       /*store_raw=*/false, /*use_clean=*/iter == 0);
        step.t_spmv = timer.stop_ms();

        // ②  F: feature contributions and masks
        timer.start();
        nr_feature_mismatch(buf, n_bus, dim_J, batch_size, cs);
        // handle_disconnected_grid / PV pins / stranded controllers: rewrite
        // the stranded voltage rows, then zero the masked rows of F (the J
        // rows are masked below). No-op when nothing is masked.
        nr_apply_F_masks(buf, nnz_J, dim_J, batch_size, cs);
        step.t_fill_F = timer.stop_ms();

        // ③  Fill J (policy-conditional via if constexpr)
        //
        //   needs_fresh_jacobian = true  → fill every iteration
        //   needs_iter0_jacobian = true  → fill only at iter == 0
        //   both false                   → never fill (policy reuses base factors)
        //   The fill sequence itself (zero / dS fill / feature stamps / per-slot
        //   overrides + mask) lives in nr_fill_J_at_current_V (nr_iter_step.cuh),
        //   shared with the post-loop converged-J refill of the batched adjoint.
        if constexpr (Policy::needs_fresh_jacobian) {
            timer.start();
            nr_fill_J_at_current_V(buf, n_bus, dim_J, nnz_Y, nnz_J, batch_size, cs);
            step.t_fill_J = timer.stop_ms();
        } else if constexpr (Policy::needs_iter0_jacobian) {
            if (iter == 0) {
                timer.start();
                nr_fill_J_at_current_V(buf, n_bus, dim_J, nnz_Y, nnz_J, batch_size, cs);
                step.t_fill_J = timer.stop_ms();
            }
        }

        // ④  Linear solve (delegated to policy, which operates on linear_solver)
        //
        //   The policy is responsible for:
        //     • deciding whether to set_values / factor / refactor / solve
        //     • SOLVE: d_dx_batch = J^{-1} * d_F_batch
        //
        //   Returns true if REFACTORIZATION was done (false = first FACTORIZATION).
        //   With `tail` (a continuous run's compacted tail), the solve goes
        //   through it instead (TailSolve: small handle per group, or the own
        //   LU's active prefix).
        bool did_refactor = false;
        int  n_tail_refactor = 0;
        if (tail != nullptr)
            n_tail_refactor = tail->solve(buf.d_J_values, buf.d_F, buf.d_dx, timer, step);
        else
            did_refactor = policy.solve_iter(linear_solver, buf.d_J_values, cs, timer, step);

        // ④a A slot found converged before its first step takes none
        //     (NrIterBuffers::d_skip_step; nullptr = every slot steps).
        if (buf.d_skip_step != nullptr)
            zero_skipped_steps_kernel<<<batch_size, BS, 0, cs>>>(buf.d_dx, buf.d_skip_step, dim_J, batch_size);

        //     ... and neither does an unknown an identity row holds (a masked bus, a pinned |V|)
        nr_zero_held_steps(buf, dim_J, batch_size, cs);

        // ④b Step-scaling (MaxVoltageChange), if enabled -- rescale each
        //     batch slot's dx BEFORE applying it anywhere, so Va/Vm and any
        //     extension state move together, exactly like lightsim2grid's own
        //     apply_step(coeff*F). Computed PER SLOT (own max|dtheta|/max|dvm|,
        //     own alpha) -- a "hard" contingency in the batch gets damped on
        //     its own terms, not by whatever the worst slot in the batch needs.
        //     Timed with the update of V (no new timing field).
        timer.start();
        if (buf.scaling_max_voltage_change) {
            cudaMemsetAsync(buf.d_scale_max_dtheta, 0, batch_size * sizeof(cuda_real_type), cs);
            cudaMemsetAsync(buf.d_scale_max_dvm,    0, batch_size * sizeof(cuda_real_type), cs);
            reduce_step_norms_kernel<<<nr_grid_size((long long)batch_size * BS, BS), BS, 0, cs>>>(
                buf.d_dx, buf.d_theta_cols, buf.d_vm_cols, buf.n_theta, buf.n_vm,
                dim_J, batch_size, buf.d_scale_max_dtheta, buf.d_scale_max_dvm);
            apply_step_scale_kernel<<<nr_grid_size((long long)batch_size * BS, BS), BS, 0, cs>>>(
                buf.d_dx, buf.d_scale_max_dtheta, buf.d_scale_max_dvm,
                buf.max_dVa, buf.max_dVm, dim_J, batch_size);
        }

        // ⑤  Update V: Va (pvpq) then Vm (pq) — both on cs, CUDA stream ordering
        //     serialises them without an explicit CPU event.
        if (buf.d_theta_col_of_bus != nullptr && buf.d_vm_col_of_bus != nullptr) {
            update_V_fused_kernel<<<nr_grid_size((long long)batch_size * n_bus, BS), BS, 0, cs>>>(
                buf.d_V, buf.d_dx, buf.d_theta_col_of_bus, buf.d_vm_col_of_bus, n_bus, dim_J, batch_size);
        } else {
            update_Va_kernel<<<nr_grid_size((long long)batch_size * buf.n_theta, BS), BS, 0, cs>>>(
                buf.d_V, buf.d_dx, buf.d_theta_buses, buf.d_theta_cols,
                buf.n_theta, n_bus, dim_J, batch_size);
            update_Vm_kernel<<<nr_grid_size((long long)batch_size * buf.n_vm, BS), BS, 0, cs>>>(
                buf.d_V, buf.d_dx, buf.d_vm_buses, buf.d_vm_cols,
                buf.n_vm, n_bus, dim_J, batch_size);
        }
        nr_feature_update(buf, dim_J, batch_size, cs);
        step.t_update_V = timer.stop_ms();

        // Accumulate per-iteration timings into per-chunk totals.
        t.t_spmv            += step.t_spmv;
        t.t_fill_F          += step.t_fill_F;
        t.t_fill_J          += step.t_fill_J;
        t.t_first_factorize += step.t_first_factorize;
        t.t_refactorize     += step.t_refactorize;
        if (did_refactor) t.n_refactorize++;
        t.n_refactorize += n_tail_refactor;
        t.t_solve           += step.t_solve;
        t.t_update_V        += step.t_update_V;
    }
}

#endif // CONTINGENCY_DRIVER_CUH