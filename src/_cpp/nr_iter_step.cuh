// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// =============================================================================
// nr_iter_step.cuh — One Newton-Raphson iteration step
// =============================================================================
//
// Shared by acpf_nr.cu (actual_batch=1) and contingency_solver.cu
// (actual_batch=N).  Eliminates the duplicated kernel-launch boilerplate.
//
// Usage
// -----
//   1. Fill an NrIterBuffers with raw pointers cast from thrust::device_vectors.
//   2. Call nr_iter_step() inside the NR loop.
//   3. Accumulate the returned NrIterTimings into the caller's timing struct:
//        timings.t_spmv += step.t_spmv;  // ... × 6
//
// Block-size constant
// -------------------
//   BS = 256 is defined here and shared with callers.  Do NOT redefine it in
//   files that include this header.
// =============================================================================

#ifndef NR_ITER_STEP_CUH
#define NR_ITER_STEP_CUH

#include "acpf_nr_kernels.cuh"
#include "cuda_utils.h"
#include "timing_utils.hpp"
#include "dtypes.hpp"
#include "cu_complex_utils.h"
#include "outer/outer_kernels.cuh"
#include "outer/branch_control_kernels.cuh"

#include <limits>

static constexpr int BS = 256;   // block size for all NR kernels

// -----------------------------------------------------------------------------
// nr_grid_size
//
// ceil(total_threads / block), computed in 64-bit before narrowing to the
// unsigned int a CUDA <<<grid, block>>> launch expects. Every launch below
// computes total_threads as (batch or actual_batch) * <per-system stride>
// (n_p, n_q, nnz_Y, dim_J, n_slack, n_hvdc, n_ctrl, n_grp, n_share, …); doing
// that multiplication in plain `int` -- as every one of these call sites did
// before -- silently wraps once the product exceeds INT32_MAX, launching too
// few blocks and leaving the tail of the batch never computed (wrong results,
// no crash, no error). The corresponding kernel bodies (acpf_nr_kernels.cu)
// already widened their own tid/offset arithmetic to ptrdiff_t for the same
// reason; this is the launch-site half of that fix. Narrowing to unsigned int
// here is safe for any workload that actually fits in GPU memory -- CUDA's
// own gridDim.x hardware limit (2^31-1) is far above what real batch sizes
// reach before exhausting device memory first.
// -----------------------------------------------------------------------------
inline unsigned int nr_grid_size(long long total_threads, int block) {
    return static_cast<unsigned int>((total_threads + block - 1) / block);
}

// -----------------------------------------------------------------------------
// NrIterBuffers — non-owning raw pointer bundle
//
// Per-batch fields use stride actual_batch × per-system size:
//   d_V[b * n_bus + i],  d_F[b * dim_J + k],  etc.
//
// Shared single-system fields have no b-stride (same arrays for all systems):
//   d_Ybus_outer, d_Ybus_inner, d_map_j*, ledger pair lists, d_Sbus.
// -----------------------------------------------------------------------------
struct NrIterBuffers {
    // per-batch — written by kernels
    cuda_real_type*  d_J_values;         // [actual_batch × nnz_J]
    cudaComplexType* d_V;                // [actual_batch × n_bus]  (in-place update)
    cudaComplexType* d_Ibus;             // [actual_batch × n_bus]  (SpMV output)
    cuda_real_type*  d_F;                // [actual_batch × dim_J]
    cuda_real_type*  d_dx;               // [actual_batch × dim_J]  (solve output)

    // per-batch — read-only (base or patched Ybus values)
    const cudaComplexType* d_Ybus_values;  // [actual_batch × nnz_Y]

    // shared single-system — read-only
    const int*             d_Ybus_outer;
    const int*             d_Ybus_inner;
    const int*             d_map_j11;
    const int*             d_map_j12;
    const int*             d_map_j21;
    const int*             d_map_j22;

    // NRLedger pair lists (shared single-system) — drive the augmented J fill_F
    // and update_V kernels. (bus, row/col) pairs in registration order; counts
    // may exceed n_pvpq/n_pq once extensions add equations/unknowns. Feature-free:
    //   p/theta == sorted(pvpq) @ rows/cols [0, n_pvpq);
    //   q/vm    == pq           @ rows/cols [n_pvpq, n_pvpq + n_pq).
    const int*             d_p_buses;
    const int*             d_p_rows;
    int                    n_p;
    const int*             d_q_buses;
    const int*             d_q_rows;
    int                    n_q;
    const int*             d_theta_buses;
    const int*             d_theta_cols;
    int                    n_theta;
    const int*             d_vm_buses;
    const int*             d_vm_cols;
    int                    n_vm;

    // Sbus pointer + stride control (see acpf_nr_kernels.cuh):
    //   sbus_stride = 0     → d_Sbus is a single-system (n_bus,) buffer
    //                         shared across all systems in the batch
    //   sbus_stride = n_bus → d_Sbus is a per-batch (actual_batch × n_bus)
    //                         layout indexed as d_Sbus[b * n_bus + bus]
    const cudaComplexType* d_Sbus;
    int                    sbus_stride;

    // ---- MultiSlack (distributed slack) — inactive when slack_col < 0 --------
    // d_slack_absorbed is the only MUTABLE per-batch-slot state ([actual_batch]);
    // the rest are shared single-system arrays of length n_slack. All nullptr /
    // slack_col=-1 when the extension is absent (kernels then skipped entirely).
    int                    slack_col   = -1;
    int                    n_slack     = 0;
    const int*             d_slack_prow     = nullptr;   // [n_slack] P row of each slack
    const cuda_real_type*  d_slack_w        = nullptr;   // [n_slack] slack weight
    const int*             d_slack_feat_pos = nullptr;   // [n_slack] J pos of (p_row, slack_col)
    cuda_real_type*        d_slack_absorbed = nullptr;   // [actual_batch] running state

    // ---- HVDC angle-droop — inactive when n_hvdc == 0 -----------------------
    // When active the J value array is zeroed before each fill_J (the droop
    // slopes accumulate onto / beside the dS entries), hence zero_J_before_fill.
    int                    n_hvdc      = 0;
    bool                   zero_J_before_fill = false;
    const int*             d_hvdc_bus1  = nullptr;
    const int*             d_hvdc_bus2  = nullptr;
    const int*             d_hvdc_status= nullptr;
    const cuda_real_type*  d_hvdc_p0    = nullptr;
    const cuda_real_type*  d_hvdc_k     = nullptr;
    const cuda_real_type*  d_hvdc_lf1   = nullptr;
    const cuda_real_type*  d_hvdc_lf2   = nullptr;
    const cuda_real_type*  d_hvdc_r     = nullptr;
    const cuda_real_type*  d_hvdc_pmax12= nullptr;
    const cuda_real_type*  d_hvdc_pmax21= nullptr;
    const int*             d_hvdc_prow1 = nullptr;
    const int*             d_hvdc_prow2 = nullptr;
    const int*             d_hvdc_h11   = nullptr;
    const int*             d_hvdc_h12   = nullptr;
    const int*             d_hvdc_h21   = nullptr;
    const int*             d_hvdc_h22   = nullptr;

    // ---- VoltageControl (remote gen + SVC) — inactive when n_vc_ctrl == 0 ----
    int                    n_vc_ctrl   = 0;
    int                    n_vc_grp    = 0;
    int                    n_vc_share  = 0;
    int                    n_vc_feat   = 0;
    const int*             d_vc_qrow      = nullptr;
    const int*             d_vc_qcol      = nullptr;
    const cuda_real_type*  d_vc_slope     = nullptr;
    const int*             d_vc_reg_bus   = nullptr;
    const int*             d_vc_vrow      = nullptr;
    const int*             d_vc_grp_start = nullptr;
    const int*             d_vc_grp_count = nullptr;
    const cuda_real_type*  d_vc_vset      = nullptr;   // [n_vc_grp], or per slot (vc_vset_stride)
    const int*             d_vc_sh_row    = nullptr;
    const int*             d_vc_sh_first  = nullptr;
    const int*             d_vc_sh_other  = nullptr;
    const cuda_real_type*  d_vc_sh_wfirst = nullptr;
    const cuda_real_type*  d_vc_sh_wother = nullptr;
    const int*             d_vc_feat_pos  = nullptr;
    const cuda_real_type*  d_vc_feat_val  = nullptr;
    cuda_real_type*        d_vc_q         = nullptr;   // [actual_batch * n_vc_ctrl] running state

    // ---- handle_disconnected_grid masking (per-chunk slice) -----------------
    // Identity-row entries (slot, J row, diag nnz pos) freeze the masked buses'
    // NR equations; masked-voltage entries (slot, bus) flag NaN reporting. All
    // null / counts 0 when the mode is off → the masking launches are skipped
    // and the feature-free / legacy path stays bit-identical.
    const int*             d_J_outer_mask = nullptr;   // [dim_J+1] shared J skeleton outer
    const int*             d_J_inner_mask = nullptr;   // [nnz_J] its columns: the unknown an identity row
                                                       // holds (nr_zero_held_steps); null: not zeroed
    const int*             d_mask_slot    = nullptr;   // [n_mask_rows]
    const int*             d_mask_row     = nullptr;   // [n_mask_rows]
    const int*             d_mask_diag    = nullptr;   // [n_mask_rows]
    int                    n_mask_rows    = 0;
    const int*             d_maskv_slot   = nullptr;   // [n_mask_v]
    const int*             d_maskv_bus    = nullptr;   // [n_mask_v]
    int                    n_mask_v       = 0;

    // ---- stranded VoltageControl groups (per-chunk slice) ------------------
    // Per-slot J value overrides (slot, nnz pos, value) written AFTER every
    // feature stamp and BEFORE the bus mask, and stranded rows (slot, group)
    // whose F[v_row] is rewritten to -Q_first after the VC mismatch kernels.
    // Both repurpose a group's bordered voltage row into "Q_first == 0" when
    // handle_disconnected_grid masks the own bus of EVERY controller of that
    // group (lightsim2grid PR #192 / #216 parity; the sharing rows then pin the
    // other controllers to 0). All null / 0 when unused → launches skipped.
    const int*             d_jov_slot     = nullptr;   // [n_jov]
    const int*             d_jov_pos      = nullptr;   // [n_jov]
    const cuda_real_type*  d_jov_val      = nullptr;   // [n_jov]
    int                    n_jov          = 0;
    const int*             d_str_slot     = nullptr;   // [n_str]
    const int*             d_str_grp      = nullptr;   // [n_str]
    int                    n_str          = 0;
    // controller rows held at a fixed reactive injection (the reactive-limit
    // outer loop; MaskEntries::vcp): F[row] = -(Q_ctrl - target) per slot
    const int*             d_vcp_slot     = nullptr;   // [n_vcp]
    const int*             d_vcp_row      = nullptr;   // [n_vcp]
    const int*             d_vcp_ctrl     = nullptr;   // [n_vcp]
    const cuda_real_type*  d_vcp_target   = nullptr;   // [n_vcp]
    int                    n_vcp          = 0;
    // per controller, the frozen output a held one (LedgerData::vc_held) holds and
    // its Sbus entry already carries: offset out of the mismatch; nullptr = none held
    const cuda_real_type*  d_vc_qoff      = nullptr;   // [n_vc_ctrl]

    // ---- per-slot distributed-slack weights ---------------------------------
    // 0 (default): d_slack_w is the shared single-system [n_slack] array.
    // n_slack: d_slack_w is per slot, [actual_batch * n_slack], row b at
    // d_slack_w[b * n_slack + k] -- a ScenarioSweep row that disconnected a
    // slack participant re-weights the survivors (lightsim2grid PR #193).
    int                    slack_w_stride = 0;

    // ---- slots that take no step this iteration ------------------------------
    // [actual_batch], nullptr (default) = every slot steps. A slot at 1 has its
    // dx zeroed right after the solve: the continuous schedule's check before an
    // inner solve's first step found it converged already (lightsim2grid's
    // NRAlgo::newton checks before it steps).
    const int*             d_skip_step = nullptr;

    // ---- per-slot VoltageControl set-points ---------------------------------
    // 0 (default): d_vc_vset is the shared [n_vc_grp] base array. n_vc_grp:
    // d_vc_vset is per slot, [actual_batch * n_vc_grp] -- a batch row whose
    // gen_v moves a controller's set-point (see GenVOverride).
    int                    vc_vset_stride = 0;

    // ---- per-slot droop hvdc regimes -----------------------------------------
    // 0 (default): d_hvdc_status is the shared [n_hvdc] array. n_hvdc: per slot,
    // [actual_batch * n_hvdc] -- the AcHvdcAcEmulationLimits outer loop.
    int                    hvdc_status_stride = 0;

    // ---- outer loops: per-slot control state (outer/outer_hook.hpp) ---------
    // All null / 0 unless an outer-loop model drives the batch; then:
    //   * the switchable buses still PV in their slot have their Q row pinned
    //     (identity on the Vm column, zero residual), after every feature stamp;
    //   * VoltageControl runs lightsim2grid's may_hold_ formulation: a controller
    //     held by value (d_oc_held_q finite) or by the plan (d_oc_plan_held) is
    //     pinned at its output, the sharing taken against the first active one.
    int                    n_oc_pin       = 0;
    const int*             d_oc_pin_row   = nullptr;   // [n_oc_pin] Q row of each switchable bus
    const int*             d_oc_pin_diag  = nullptr;   // [n_oc_pin] nnz pos of (q_row, vm_col)
    const unsigned char*   d_oc_pin       = nullptr;   // [actual_batch * n_oc_pin] 1: PV
    // A multi-grid batch (multi_grid/snapshot_slots.cuh): the rows / columns of the union
    // system a slot's snapshot does not have, identity-pinned (row zeroed, 1 on its diagonal
    // partner, F = 0) -- the union of every snapshot's pairs, flagged per slot. 0: one grid.
    // ... and each slot's snapshot ([actual_batch]): the VoltageControl / HVDC droop tables
    // are then [n_snapshots x n] (padded with inert entries), a slot reading its snapshot's
    // row (AcPfNrState::adopt_snapshot_features). nullptr: one grid.
    const int*             d_slot_snap    = nullptr;
    int                    n_sn_pin       = 0;
    const int*             d_sn_pin_row   = nullptr;   // [n_sn_pin] J row
    const int*             d_sn_pin_diag  = nullptr;   // [n_sn_pin] nnz pos of its diagonal partner
    const unsigned char*   d_sn_pin       = nullptr;   // [actual_batch * n_sn_pin] 1: absent in the slot's snapshot
    bool                   vc_may_hold    = false;
    const cuda_real_type*  d_oc_held_q    = nullptr;   // [actual_batch * n_vc_ctrl] NaN: not held
    const unsigned char*   d_oc_plan_held = nullptr;   // [actual_batch * n_vc_ctrl]
    const cuda_real_type*  d_vc_weight    = nullptr;   // [n_vc_ctrl]
    const int*             d_vch_slope_pos  = nullptr; // [n_vc_ctrl] (v_row, q_col) or -1
    const int*             d_vch_vm_pos     = nullptr; // [n_vc_grp] (v_row, vm_col(reg)) or -1
    const int*             d_vch_sh_row     = nullptr; // [n_vc_ctrl] its sharing row, -1 for a first one
    const int*             d_vch_rowpos_off = nullptr; // [n_vc_ctrl] into d_vch_rowpos, -1 for a first one
    const int*             d_vch_rowpos     = nullptr; // flat: per sharing row, its entry on each controller
    // BranchControl (outer/branch_control_kernels.cuh): the transformers whose pi block
    // follows their shift / ratio, patched into the slot's Ybus at every Newton step
    // (d_Ybus_values_mut; null: the state moves, nothing is patched). n_bc == 0: off.
    BcStatic               bc;
    BcSlots                bcs;
    ScStatic               sc;      // ShuntControl, the same way (n_sc == 0: off)
    ScSlots                scs;
    cudaComplexType*       d_Ybus_values_mut = nullptr;
    int                    nnz_Y_bc = 0;            // per-slot Ybus stride for the patch

    // ---- NR step-scaling (MaxVoltageChange) -- inactive (alpha=1, no kernels
    // launched) unless enabled. Mirrors lightsim2grid's own
    // MaxVoltageChangeScalingPolicy: after solving J*dx=F, scale dx by
    // alpha<=1 so max|dtheta|<=max_dVa and max|dvm|<=max_dVm BEFORE applying
    // it anywhere (Va/Vm AND any extension state columns), matching
    // NRAlgo.tpp's apply_step(coeff * F). See LedgerData::
    // scaling_max_voltage_change's own doc for why this exists: an undamped
    // full Newton step can converge onto a different (sometimes spurious)
    // root than lightsim2grid's own damped trajectory when seeded far from
    // the solution.
    bool                   scaling_max_voltage_change = false;
    cuda_real_type         max_dVa = static_cast<cuda_real_type>(0.5);
    cuda_real_type         max_dVm = static_cast<cuda_real_type>(0.1);
    cuda_real_type*        d_scale_max_dtheta = nullptr;  // [actual_batch] scratch, zeroed each call
    cuda_real_type*        d_scale_max_dvm    = nullptr;  // [actual_batch] scratch, zeroed each call

    // Per-bus P / Q row (-1: none), [n_bus] each (AcPfNrState::d_p/q_row_of_bus).
    // Both set: the batch loop and the residual pass run spmv_fill_F_kernel
    // instead of cuSPARSE's SpMV + fill_FP / fill_FQ (nr_spmv_fill_F).
    const int*             d_p_row_of_bus = nullptr;
    const int*             d_q_row_of_bus = nullptr;
    // Buses by Ybus row length (AcPfNrState::d_bus_order), the thread order of
    // spmv_fill_F_kernel; nullptr: natural order. Set by the batch driver whenever
    // the fused kernel runs (the per-slot Ybus too: each bus's sum is unchanged).
    const int*             d_bus_order    = nullptr;

    // Every slot holds the same Ybus (an injection sweep without outer-loop
    // patches, BatchPfDriver::_make_nr_buffers): spmv_fill_F_kernel reads slot
    // 0's copy of d_Ybus_values for every slot (Ybus stride 0). fill_J keeps
    // the per-slot read: its cost is the J writes (60.4 -> 58.9 ms shared).
    bool                   ybus_shared    = false;

    // The continuous schedule's F computed once per round (fused path only,
    // BatchPfDriver::_solve_continuous): the residual pass stores the P/Q rows
    // of F into d_F_raw [actual_batch × n_bus × 2] (spmv_fill_F_kernel's layout), and the next round's first
    // Newton iteration copies them back for the slots d_F_clean flags (nothing
    // changed their V, Ybus or Sbus since) instead of recomputing. The feature
    // mismatch and the masks still run on every slot. nullptr: always compute.
    cuda_real_type*        d_F_raw        = nullptr;
    const int*             d_F_clean      = nullptr;

    // With zero_J_before_fill: zero only these J positions (the ones fill_J_kernel does not
    // overwrite, AcPfNrState::d_J_unmapped_pos) instead of the whole J -- the same J after
    // fill_J, without a memset of batch x nnz_J values. n_J_zero_pos < 0: the whole J.
    const int*             d_J_zero_pos   = nullptr;
    int                    n_J_zero_pos   = -1;

    // Both set (the batch driver, AcPfNrState::fused_V_ok): V updated in one pass, one thread per (slot,
    // bus) -- the angle step then the magnitude step, as update_Va_kernel then update_Vm_kernel do: the
    // same bits, V read and written once instead of twice.
    const int*             d_theta_col_of_bus = nullptr;
    const int*             d_vm_col_of_bus    = nullptr;
};

// -----------------------------------------------------------------------------
// NrIterTimings — per-step timing accumulators (gpu_ms + wall_ms each)
//
// Field names deliberately match those in AcPfTimings and BatchTimings
// so callers can aggregate with:  outer_t.t_spmv += step.t_spmv;
// -----------------------------------------------------------------------------
struct NrIterTimings {
    TimingEntry t_spmv;
    TimingEntry t_fill_F;
    TimingEntry t_fill_J;
    TimingEntry t_first_factorize;   // populated only when first_factorize==true
    TimingEntry t_refactorize;       // populated only when first_factorize==false
    TimingEntry t_solve;
    TimingEntry t_update_V;
};

// -----------------------------------------------------------------------------
// Augmented-feature launch helpers — shared by the single-system nr_iter_step
// and the batched run_nr_loop / post-loop residual, so the extension wiring
// lives in ONE place. Each is a no-op when its extension is inactive.
//   nr_feature_mismatch : run AFTER fill_FP/FQ (MultiSlack/HVDC/VC mismatch +
//                         VC bordered custom rows).
//   nr_feature_zero_J   : zero J before the dS fill_J when an additive feature
//                         (HVDC) is active.
//   nr_feature_fill_J   : run AFTER fill_J (MultiSlack/HVDC/VC feature entries).
//   nr_feature_update   : run AFTER update_Va/Vm (slack_absorbed + VC q states).
// -----------------------------------------------------------------------------
inline void nr_feature_mismatch(const NrIterBuffers& buf,
                                int n_bus, int dim_J, int batch, cudaStream_t cs)
{
    if (buf.slack_col >= 0)
        adjust_slack_mismatch_kernel<<<nr_grid_size((long long)batch * buf.n_slack, BS), BS, 0, cs>>>(
            buf.d_F, buf.d_slack_absorbed, buf.d_slack_prow, buf.d_slack_w,
            buf.slack_w_stride, buf.n_slack, dim_J, batch);
    if (buf.n_hvdc > 0)
        hvdc_adjust_mismatch_kernel<<<nr_grid_size((long long)batch * buf.n_hvdc, BS), BS, 0, cs>>>(
            buf.d_F, buf.d_V, buf.d_hvdc_bus1, buf.d_hvdc_bus2, buf.d_hvdc_status,
            buf.hvdc_status_stride, buf.d_hvdc_p0, buf.d_hvdc_k, buf.d_hvdc_lf1, buf.d_hvdc_lf2, buf.d_hvdc_r,
            buf.d_hvdc_pmax12, buf.d_hvdc_pmax21, buf.d_hvdc_prow1, buf.d_hvdc_prow2,
            buf.n_hvdc, n_bus, dim_J, batch, buf.d_slot_snap);
    if (buf.n_vc_ctrl > 0) {
        vc_adjust_mismatch_kernel<<<nr_grid_size((long long)batch * buf.n_vc_ctrl, BS), BS, 0, cs>>>(
            buf.d_F, buf.d_vc_q, buf.d_vc_qrow, buf.d_vc_qoff, buf.n_vc_ctrl, dim_J, batch, buf.d_slot_snap);
        vc_vrow_kernel<<<nr_grid_size((long long)batch * buf.n_vc_grp, BS), BS, 0, cs>>>(
            buf.d_F, buf.d_V, buf.d_vc_q, buf.d_vc_slope, buf.d_vc_reg_bus, buf.d_vc_vrow,
            buf.d_vc_grp_start, buf.d_vc_grp_count, buf.d_vc_vset, buf.vc_vset_stride,
            buf.n_vc_grp, buf.n_vc_ctrl, n_bus, dim_J, batch, buf.d_slot_snap);
        if (buf.n_vc_share > 0)
            vc_share_kernel<<<nr_grid_size((long long)batch * buf.n_vc_share, BS), BS, 0, cs>>>(
                buf.d_F, buf.d_vc_q, buf.d_vc_sh_row, buf.d_vc_sh_first, buf.d_vc_sh_other,
                buf.d_vc_sh_wfirst, buf.d_vc_sh_wother, buf.n_vc_share, buf.n_vc_ctrl,
                dim_J, batch, buf.d_slot_snap);
        // controllers held by value: every group's rows rewritten (outer loops)
        if (buf.vc_may_hold)
            vc_hold_rows_kernel<<<nr_grid_size((long long)batch * buf.n_vc_grp, BS), BS, 0, cs>>>(
                buf.d_F, buf.d_V, buf.d_vc_q, buf.d_oc_held_q, buf.d_oc_plan_held, buf.d_vc_qoff,
                buf.d_vc_vset, buf.vc_vset_stride, buf.d_vc_slope, buf.d_vc_weight,
                buf.d_vc_reg_bus, buf.d_vc_vrow, buf.d_vch_sh_row,
                buf.d_vc_grp_start, buf.d_vc_grp_count,
                buf.n_vc_ctrl, buf.n_vc_grp, n_bus, dim_J, batch, buf.d_slot_snap);
    }
    // BranchControl: the shift rows, the ratio groups' rows
    if (buf.bc.n_bc > 0)
        bc_mismatch_kernel<<<nr_grid_size((long long)batch * buf.bc.n_bc, BS), BS, 0, cs>>>(
            buf.d_F, buf.d_V, buf.bc, buf.bcs, n_bus, dim_J, batch);
    if (buf.bc.grp.n_grp > 0)
        ctl_group_mismatch_kernel<<<nr_grid_size((long long)batch * buf.bc.grp.n_grp, BS), BS, 0, cs>>>(
            buf.d_F, buf.d_V, buf.bc.grp, buf.bcs.rho, buf.bcs.rho_target, buf.bcs.ron, buf.bc.n_bc,
            n_bus, dim_J, batch);
    // ShuntControl: its groups' rows
    if (buf.sc.grp.n_grp > 0)
        ctl_group_mismatch_kernel<<<nr_grid_size((long long)batch * buf.sc.grp.n_grp, BS), BS, 0, cs>>>(
            buf.d_F, buf.d_V, buf.sc.grp, buf.scs.b, buf.scs.b_target, buf.scs.on, buf.sc.n_sc,
            n_bus, dim_J, batch);
}

inline void nr_feature_zero_J(const NrIterBuffers& buf, int nnz_J, int batch, cudaStream_t cs)
{
    if (!buf.zero_J_before_fill || batch <= 0) return;
    if (buf.n_J_zero_pos < 0) {
        cudaMemsetAsync(buf.d_J_values, 0,
                        static_cast<size_t>(batch) * nnz_J * sizeof(cuda_real_type), cs);
    } else if (buf.n_J_zero_pos > 0) {
        const dim3 grid((buf.n_J_zero_pos + BS - 1) / BS, static_cast<unsigned>(batch < 65535 ? batch : 65535));
        zero_J_positions_kernel<<<grid, BS, 0, cs>>>(buf.d_J_values, buf.d_J_zero_pos, buf.n_J_zero_pos, nnz_J, batch);
    }
}

inline void nr_feature_fill_J(const NrIterBuffers& buf,
                              int n_bus, int nnz_J, int batch, cudaStream_t cs)
{
    if (buf.slack_col >= 0)
        fill_slack_feature_kernel<<<nr_grid_size((long long)batch * buf.n_slack, BS), BS, 0, cs>>>(
            buf.d_J_values, buf.d_slack_feat_pos, buf.d_slack_w, buf.slack_w_stride,
            buf.n_slack, nnz_J, batch);
    if (buf.n_hvdc > 0)
        hvdc_fill_feature_kernel<<<nr_grid_size((long long)batch * buf.n_hvdc, BS), BS, 0, cs>>>(
            buf.d_J_values, buf.d_V, buf.d_hvdc_bus1, buf.d_hvdc_bus2, buf.d_hvdc_status,
            buf.hvdc_status_stride, buf.d_hvdc_p0, buf.d_hvdc_k, buf.d_hvdc_lf1, buf.d_hvdc_lf2, buf.d_hvdc_r,
            buf.d_hvdc_h11, buf.d_hvdc_h12, buf.d_hvdc_h21, buf.d_hvdc_h22,
            buf.n_hvdc, n_bus, nnz_J, batch, buf.d_slot_snap);
    if (buf.n_vc_feat > 0)
        fill_slack_feature_kernel<<<nr_grid_size((long long)batch * buf.n_vc_feat, BS), BS, 0, cs>>>(
            buf.d_J_values, buf.d_vc_feat_pos, buf.d_vc_feat_val, /*w_stride=*/0,
            buf.n_vc_feat, nnz_J, batch, buf.d_slot_snap);
    if (buf.vc_may_hold && buf.n_vc_grp > 0)
        vc_hold_fill_J_kernel<<<nr_grid_size((long long)batch * buf.n_vc_grp, BS), BS, 0, cs>>>(
            buf.d_J_values, buf.d_oc_held_q, buf.d_oc_plan_held, buf.d_vc_slope, buf.d_vc_weight,
            buf.d_vch_slope_pos, buf.d_vch_vm_pos, buf.d_vch_rowpos_off, buf.d_vch_rowpos,
            buf.d_vc_grp_start, buf.d_vc_grp_count,
            buf.n_vc_ctrl, buf.n_vc_grp, nnz_J, batch, buf.d_slot_snap);
    // BranchControl: dS/da, dS/drho on the two buses, the shift rows, the ratio groups' rows
    if (buf.bc.n_bc > 0)
        bc_fill_J_kernel<<<nr_grid_size((long long)batch * buf.bc.n_bc, BS), BS, 0, cs>>>(
            buf.d_J_values, buf.d_V, buf.bc, buf.bcs, n_bus, nnz_J, batch);
    if (buf.bc.grp.n_grp > 0)
        ctl_group_fill_J_kernel<<<nr_grid_size((long long)batch * buf.bc.grp.n_grp, BS), BS, 0, cs>>>(
            buf.d_J_values, buf.bc.grp, buf.bcs.ron, buf.bc.n_bc, nnz_J, batch);
    // ShuntControl: dQ/dB, its groups' rows
    if (buf.sc.n_sc > 0)
        sc_fill_J_kernel<<<nr_grid_size((long long)batch * buf.sc.n_sc, BS), BS, 0, cs>>>(
            buf.d_J_values, buf.d_V, buf.sc, buf.scs, n_bus, nnz_J, batch);
    if (buf.sc.grp.n_grp > 0)
        ctl_group_fill_J_kernel<<<nr_grid_size((long long)batch * buf.sc.grp.n_grp, BS), BS, 0, cs>>>(
            buf.d_J_values, buf.sc.grp, buf.scs.on, buf.sc.n_sc, nnz_J, batch);
}

inline void nr_feature_update(const NrIterBuffers& buf, int dim_J, int batch, cudaStream_t cs)
{
    if (buf.slack_col >= 0)
        update_slack_absorbed_kernel<<<(batch + BS - 1) / BS, BS, 0, cs>>>(
            buf.d_slack_absorbed, buf.d_dx, buf.slack_col, dim_J, batch);
    if (buf.n_vc_ctrl > 0)
        vc_apply_step_kernel<<<nr_grid_size((long long)batch * buf.n_vc_ctrl, BS), BS, 0, cs>>>(
            buf.d_vc_q, buf.d_dx, buf.d_vc_qcol, buf.n_vc_ctrl, dim_J, batch, buf.d_slot_snap);
    // BranchControl: the shift steps, its block patched into the slot's Ybus (the next
    // SpMV reads it)
    if (buf.bc.n_bc > 0)
        bc_step_kernel<<<nr_grid_size((long long)batch, BS), BS, 0, cs>>>(
            buf.d_dx, buf.d_Ybus_values_mut, buf.bc, buf.bcs, dim_J, buf.nnz_Y_bc, batch);
    if (buf.sc.n_sc > 0)
        sc_step_kernel<<<nr_grid_size((long long)batch * buf.sc.n_sc, BS), BS, 0, cs>>>(
            buf.d_dx, buf.d_Ybus_values_mut, buf.sc, buf.scs, dim_J, buf.nnz_Y_bc, batch);
}

// -----------------------------------------------------------------------------
// handle_disconnected_grid launch helpers (no-ops when the mode is off).
//   nr_apply_bus_mask : freeze masked buses' J rows to identity + zero their F.
//                       Must run AFTER fill_F / fill_J + all feature stamps.
//   nr_mask_v_nan     : overwrite masked buses' voltages with NaN before store.
// -----------------------------------------------------------------------------
inline void nr_apply_bus_mask(const NrIterBuffers& buf,
                              int nnz_J, int dim_J, int batch, cudaStream_t cs)
{
    (void)batch;
    if (buf.n_mask_rows > 0)
        apply_bus_mask_kernel<<<(buf.n_mask_rows + BS - 1) / BS, BS, 0, cs>>>(
            buf.d_J_values, buf.d_F, buf.d_mask_slot, buf.d_mask_row, buf.d_mask_diag,
            buf.d_J_outer_mask, nnz_J, dim_J, buf.n_mask_rows);
}

// d_slot_active (optional): only the slots whose entry is >= 0 (the slots
// leaving a continuous-batching round); nullptr = every slot.
inline void nr_mask_v_nan(const NrIterBuffers& buf, int n_bus, cudaStream_t cs,
                          const int* d_slot_active = nullptr)
{
    if (buf.n_mask_v > 0) {
        const cuda_real_type nan_val = std::numeric_limits<cuda_real_type>::quiet_NaN();
        mask_V_nan_kernel<<<(buf.n_mask_v + BS - 1) / BS, BS, 0, cs>>>(
            buf.d_V, buf.d_maskv_slot, buf.d_maskv_bus, nan_val, n_bus, buf.n_mask_v,
            d_slot_active);
    }
}

// -----------------------------------------------------------------------------
// Stranded-group helpers (no-ops when n_jov / n_str == 0).
//   nr_apply_J_overrides   : per-slot J value overrides. Must run AFTER every
//                            feature stamp (they assign the normal values) and
//                            BEFORE nr_apply_bus_mask (the masked rows win).
//   nr_apply_stranded_vrow : F[v_row] = -Q_c for the stranded groups (and
//                            F[row] = -(Q_c - t) for the controllers held at a
//                            fixed Q, MaskEntries::vcp). Must run
//                            AFTER nr_feature_mismatch (vc_vrow_kernel assigns
//                            the voltage-constraint residual it replaces).
// The two composites below bundle each with the bus mask in the right order;
// every consumer (batched driver, post-loop residual, single-system base
// solve) goes through them so the ordering lives in exactly one place.
// -----------------------------------------------------------------------------
inline void nr_apply_J_overrides(const NrIterBuffers& buf, int nnz_J, cudaStream_t cs)
{
    if (buf.n_jov > 0)
        apply_J_overrides_kernel<<<(buf.n_jov + BS - 1) / BS, BS, 0, cs>>>(
            buf.d_J_values, buf.d_jov_slot, buf.d_jov_pos, buf.d_jov_val, nnz_J, buf.n_jov);
}

inline void nr_apply_stranded_vrow(const NrIterBuffers& buf, int dim_J, cudaStream_t cs)
{
    if (buf.n_str > 0)
        vc_stranded_vrow_kernel<<<(buf.n_str + BS - 1) / BS, BS, 0, cs>>>(
            buf.d_F, buf.d_vc_q, buf.d_vc_vrow, buf.d_vc_grp_start,
            buf.d_str_slot, buf.d_str_grp, buf.n_vc_ctrl, dim_J, buf.n_str, buf.n_vc_grp, buf.d_slot_snap);
    if (buf.n_vcp > 0)
        vc_pinned_ctrl_rows_kernel<<<(buf.n_vcp + BS - 1) / BS, BS, 0, cs>>>(
            buf.d_F, buf.d_vc_q, buf.d_vcp_slot, buf.d_vcp_row, buf.d_vcp_ctrl,
            buf.d_vcp_target, buf.n_vc_ctrl, dim_J, buf.n_vcp);
}

// After fill_F + nr_feature_mismatch: stranded rows, then the bus mask.
inline void nr_apply_F_masks(const NrIterBuffers& buf,
                             int nnz_J, int dim_J, int batch, cudaStream_t cs)
{
    nr_apply_stranded_vrow(buf, dim_J, cs);
    if (buf.n_oc_pin > 0)
        oc_pin_rows_kernel<<<nr_grid_size((long long)batch * buf.n_oc_pin, BS), BS, 0, cs>>>(
            nullptr, buf.d_F, buf.d_oc_pin, buf.d_oc_pin_row, buf.d_oc_pin_diag,
            buf.d_J_outer_mask, buf.n_oc_pin, nnz_J, dim_J, batch);
    if (buf.n_sn_pin > 0)
        oc_pin_rows_kernel<<<nr_grid_size((long long)batch * buf.n_sn_pin, BS), BS, 0, cs>>>(
            nullptr, buf.d_F, buf.d_sn_pin, buf.d_sn_pin_row, buf.d_sn_pin_diag,
            buf.d_J_outer_mask, buf.n_sn_pin, nnz_J, dim_J, batch);
    nr_apply_bus_mask(buf, nnz_J, dim_J, batch, cs);
}

// After fill_J + nr_feature_fill_J: per-slot overrides, then the bus mask.
inline void nr_apply_J_masks(const NrIterBuffers& buf,
                             int nnz_J, int dim_J, int batch, cudaStream_t cs)
{
    nr_apply_J_overrides(buf, nnz_J, cs);
    if (buf.n_oc_pin > 0)
        oc_pin_rows_kernel<<<nr_grid_size((long long)batch * buf.n_oc_pin, BS), BS, 0, cs>>>(
            buf.d_J_values, nullptr, buf.d_oc_pin, buf.d_oc_pin_row, buf.d_oc_pin_diag,
            buf.d_J_outer_mask, buf.n_oc_pin, nnz_J, dim_J, batch);
    if (buf.n_sn_pin > 0)
        oc_pin_rows_kernel<<<nr_grid_size((long long)batch * buf.n_sn_pin, BS), BS, 0, cs>>>(
            buf.d_J_values, nullptr, buf.d_sn_pin, buf.d_sn_pin_row, buf.d_sn_pin_diag,
            buf.d_J_outer_mask, buf.n_sn_pin, nnz_J, dim_J, batch);
    nr_apply_bus_mask(buf, nnz_J, dim_J, batch, cs);
}

// After the solve: the step of every unknown an identity row holds is 0, exactly. Its equation
// (dx = 0) has no residual left to correct it by: what an inexact solve (cuDSS perturbs small
// pivots) leaves there would move a held |V| for good, the row still reported converged.
inline void nr_zero_held_steps(const NrIterBuffers& buf, int dim_J, int batch, cudaStream_t cs)
{
    if (buf.d_J_inner_mask == nullptr) return;
    if (buf.n_mask_rows > 0)
        zero_masked_steps_kernel<<<(buf.n_mask_rows + BS - 1) / BS, BS, 0, cs>>>(
            buf.d_dx, buf.d_mask_slot, buf.d_mask_diag, buf.d_J_inner_mask, dim_J, buf.n_mask_rows);
    if (buf.n_oc_pin > 0)
        zero_pinned_steps_kernel<<<nr_grid_size((long long)batch * buf.n_oc_pin, BS), BS, 0, cs>>>(
            buf.d_dx, buf.d_oc_pin, buf.d_oc_pin_diag, buf.d_J_inner_mask, buf.n_oc_pin, dim_J, batch);
    if (buf.n_sn_pin > 0)
        zero_pinned_steps_kernel<<<nr_grid_size((long long)batch * buf.n_sn_pin, BS), BS, 0, cs>>>(
            buf.d_dx, buf.d_sn_pin, buf.d_sn_pin_diag, buf.d_J_inner_mask, buf.n_sn_pin, dim_J, batch);
}

// -----------------------------------------------------------------------------
// nr_fill_J_at_current_V
//
// Step ③ alone: the numeric Jacobian at whatever d_V / d_Ibus currently hold
// (d_Ibus must be Ybus · d_V, i.e. the SpMV must have run since the last V
// update). The single definition of the fill sequence -- zero (additive
// features), dS/dx fill, feature stamps, per-slot overrides + bus mask -- used
// by the single-system step, the batched NR loop (driver.cuh), and the
// post-loop refill of J at the CONVERGED V that the batched adjoint needs
// (BatchPfDriver::keep_final_jacobian_).
// -----------------------------------------------------------------------------
inline void nr_fill_J_at_current_V(
    const NrIterBuffers& buf,
    int n_bus, int dim_J, int nnz_Y, int nnz_J,
    int batch,
    cudaStream_t cs)
{
    nr_feature_zero_J(buf, nnz_J, batch, cs);
    // 2D grid: Ybus entries on x, batch slots on y (the kernel strides past 65535).
    const dim3 fill_J_grid((nnz_Y + BS - 1) / BS, static_cast<unsigned>(batch < 65535 ? batch : 65535));
    fill_J_kernel<<<fill_J_grid, BS, 0, cs>>>(
        buf.d_J_values, buf.d_V, buf.d_Ibus,
        buf.d_Ybus_outer, buf.d_Ybus_inner, buf.d_Ybus_values,
        buf.d_map_j11, buf.d_map_j12, buf.d_map_j21, buf.d_map_j22,
        n_bus, nnz_Y, nnz_J, batch);
    nr_feature_fill_J(buf, n_bus, nnz_J, batch, cs);
    // Per-slot overrides + identity-pinned / masked rows win over every stamp
    // above (no-op unless the buffers carry mask entries).
    nr_apply_J_masks(buf, nnz_J, dim_J, batch, cs);
}

// -----------------------------------------------------------------------------
// nr_spmv_fill_F
//
// Steps ① and the P/Q part of ② for n_slots slots: d_Ibus = Ybus · d_V and
// −[ΔP, ΔQ] into the ledger P/Q rows. One fused kernel when the buffers carry
// the per-bus row maps, else cuSPARSE's SpMV then fill_FP / fill_FQ. The feature
// mismatch and the F masks still follow (the caller's).
// -----------------------------------------------------------------------------
// store_raw: also store the P/Q rows into buf.d_F_raw (when set); use_clean:
// copy them back from it for the slots buf.d_F_clean flags (when set).
inline void nr_spmv_fill_F(
    CuSpMV& spmv, const NrIterBuffers& buf,
    int n_bus, int nnz_Y, int dim_J, int n_slots, cudaStream_t cs,
    bool store_raw = false, bool use_clean = false)
{
    if (buf.d_p_row_of_bus != nullptr && buf.d_q_row_of_bus != nullptr) {
        if (n_slots <= 0) return;
        const dim3 grid((n_bus + BS - 1) / BS, static_cast<unsigned>(n_slots < 65535 ? n_slots : 65535));
        spmv_fill_F_kernel<<<grid, BS, 0, cs>>>(
            buf.d_F, buf.d_Ibus, buf.d_V, buf.d_Sbus, buf.sbus_stride,
            buf.d_Ybus_outer, buf.d_Ybus_inner, buf.d_Ybus_values, buf.ybus_shared ? 0 : nnz_Y,
            buf.d_p_row_of_bus, buf.d_q_row_of_bus, buf.d_bus_order,
            buf.d_F_raw, use_clean && buf.d_F_raw != nullptr ? buf.d_F_clean : nullptr,
            store_raw && buf.d_F_raw != nullptr ? 1 : 0, n_bus, dim_J, n_slots);
        return;
    }
    spmv.spmv();
    if (n_slots <= 0) return;
    fill_FP_kernel<<<nr_grid_size((long long)n_slots * buf.n_p, BS), BS, 0, cs>>>(
        buf.d_F, buf.d_V, buf.d_Ibus, buf.d_Sbus, buf.d_p_buses, buf.d_p_rows,
        buf.n_p, n_bus, dim_J, n_slots, buf.sbus_stride);
    fill_FQ_kernel<<<nr_grid_size((long long)n_slots * buf.n_q, BS), BS, 0, cs>>>(
        buf.d_F, buf.d_V, buf.d_Ibus, buf.d_Sbus, buf.d_q_buses, buf.d_q_rows,
        buf.n_q, n_bus, dim_J, n_slots, buf.sbus_stride);
}

// -----------------------------------------------------------------------------
// nr_iter_step_fill_F
//
// Step ② alone: −[ΔP(pvpq), ΔQ(pq)] scattered into the ledger P/Q rows, at
// whatever d_V/d_Ibus/feature-state (d_slack_absorbed, d_vc_q) currently hold.
// Extracted so a caller that already has a valid d_Ibus (V unchanged since the
// last SpMV) can refresh d_F after updating feature state alone — e.g. the
// presolved-V fast path, after seeding slack_absorbed/vc_q via one linear
// solve without moving V (see nr_iter_step_prepare's fast-path note below).
// -----------------------------------------------------------------------------
inline void nr_iter_step_fill_F(
    const NrIterBuffers& buf,
    int n_bus, int dim_J, int nnz_J,
    int actual_batch,
    cudaStream_t cs,
    CudaTimer&   timer,
    NrIterTimings& t)
{
    timer.start();
    fill_FP_kernel<<<nr_grid_size((long long)actual_batch * buf.n_p, BS), BS, 0, cs>>>(
        buf.d_F, buf.d_V, buf.d_Ibus, buf.d_Sbus, buf.d_p_buses, buf.d_p_rows,
        buf.n_p, n_bus, dim_J, actual_batch, buf.sbus_stride);
    fill_FQ_kernel<<<nr_grid_size((long long)actual_batch * buf.n_q, BS), BS, 0, cs>>>(
        buf.d_F, buf.d_V, buf.d_Ibus, buf.d_Sbus, buf.d_q_buses, buf.d_q_rows,
        buf.n_q, n_bus, dim_J, actual_batch, buf.sbus_stride);
    nr_feature_mismatch(buf, n_bus, dim_J, actual_batch, cs);
    // Identity-pinned / masked rows: zero their F (no-op unless the buffers
    // carry mask entries -- the single-system base solve only does when the
    // ledger reserved switchable Vm buses, see AcPfNrState).
    nr_apply_F_masks(buf, nnz_J, dim_J, actual_batch, cs);
    t.t_fill_F += timer.stop_ms();
}

// -----------------------------------------------------------------------------
// nr_iter_step_prepare
//
// Steps ①-④ of one Newton-Raphson iteration on stream cs:
//   ①  SpMV:        d_Ibus = Ybus · d_V
//   ②  Fill F:      −[ΔP(pvpq), ΔQ(pq)]   (residual AT THE CURRENT d_V)
//   ③  Fill J:      Jacobian numeric values from V, Ibus, Ybus (AT THE CURRENT d_V)
//   ④  Factorize:   full (first_factorize=true) or numeric-only refactorize
//
// Leaves d_F holding the mismatch at the current d_V and dss_A holding the
// factorized J at that same d_V — both ready either for nr_iter_step_correct
// (the normal path) or for a caller that wants to stop here (the presolved-V
// fast path: validate ‖F‖, keep V exactly as supplied, never call solve/update).
//
// first_factorize=true  → dss.factorize()   (CUDSS_PHASE_FACTORIZATION)
// first_factorize=false → dss.refactorize() (CUDSS_PHASE_REFACTORIZATION)
//
// use_cudss=false skips BOTH dss_A.set_values() and factorize/refactorize --
// used by AcPfNrState's presolved_v fast path when this instance has no
// cuDSS context at all (base_case_only_ + ground-truth extension seeding, no
// debug override; see acpf_nr.cu). d_J_values itself is still populated
// (steps ①-③ always run), since direct_base_case_factors only ever needs the
// raw values, never a factorization of this particular context.
// -----------------------------------------------------------------------------
inline void nr_iter_step_prepare(
    CuSpMV&          spmv,
    CudssContext&    dss,
    CudssDescriptor& dss_A,
    CudssDescriptor& dss_x,
    CudssDescriptor& dss_b,
    const NrIterBuffers& buf,
    int n_bus, int n_pvpq, int n_pq, int dim_J, int nnz_Y, int nnz_J,
    int actual_batch,
    cudaStream_t cs,
    CudaTimer&   timer,
    bool         first_factorize,
    NrIterTimings& t,
    bool         use_cudss = true)
{
    (void)n_pvpq; (void)n_pq;

    // ①  SpMV: d_Ibus = Ybus · d_V
    timer.start();
    spmv.spmv();
    t.t_spmv += timer.stop_ms();

    // ②  Fill F: −[ΔP, ΔQ] scattered into the ledger P/Q rows
    nr_iter_step_fill_F(buf, n_bus, dim_J, nnz_J, actual_batch, cs, timer, t);

    // ③  Fill J values; notify cuDSS that the values pointer changed (skipped
    //     when use_cudss=false -- no cuDSS context/descriptor exists to notify).
    //     When an additive feature (HVDC droop) is active, J must be zeroed first
    //     (the dS fill assigns; the droop slopes accumulate onto / beside it).
    timer.start();
    nr_fill_J_at_current_V(buf, n_bus, dim_J, nnz_Y, nnz_J, actual_batch, cs);
    if (use_cudss) dss_A.set_values(buf.d_J_values);
    t.t_fill_J += timer.stop_ms();

    // ④  Factorize / refactorize (skipped entirely when use_cudss=false)
    if (use_cudss) {
        timer.start();
        if (first_factorize) dss.factorize(dss_A, dss_x, dss_b);
        else                 dss.refactorize(dss_A, dss_x, dss_b);
        if (first_factorize) t.t_first_factorize += timer.stop_ms();
        else                 t.t_refactorize     += timer.stop_ms();
    }
}

// -----------------------------------------------------------------------------
// nr_iter_step_correct
//
// Steps ⑤-⑥ of one Newton-Raphson iteration on stream cs:
//   ⑤  Solve:       d_dx = J⁻¹ · d_F
//   ⑥  Update V:    Va (pvpq) then Vm (pq) in-place
//
// Requires nr_iter_step_prepare to have just been called (dss_A factorized,
// d_F holding the mismatch at the pre-update d_V).
//
// Both update kernels are launched on the same stream and are therefore
// serialised by CUDA without any explicit event.
// -----------------------------------------------------------------------------
inline void nr_iter_step_correct(
    CudssContext&    dss,
    CudssDescriptor& dss_A,
    CudssDescriptor& dss_x,
    CudssDescriptor& dss_b,
    const NrIterBuffers& buf,
    int n_bus, int dim_J,
    int actual_batch,
    cudaStream_t cs,
    CudaTimer&   timer,
    NrIterTimings& t)
{
    // ⑤  Solve: d_dx = J⁻¹ · d_F
    timer.start();
    dss.solve(dss_A, dss_x, dss_b);
    nr_zero_held_steps(buf, dim_J, actual_batch, cs);
    t.t_solve += timer.stop_ms();

    // ⑤b Step-scaling (MaxVoltageChange), if enabled -- rescale the WHOLE dx
    //     vector BEFORE applying it anywhere, so Va/Vm and any extension state
    //     move together, exactly like lightsim2grid's own apply_step(coeff*F).
    //     Timed with the update of V (no new timing field).
    timer.start();
    if (buf.scaling_max_voltage_change) {
        cudaMemsetAsync(buf.d_scale_max_dtheta, 0, actual_batch * sizeof(cuda_real_type), cs);
        cudaMemsetAsync(buf.d_scale_max_dvm,    0, actual_batch * sizeof(cuda_real_type), cs);
        reduce_step_norms_kernel<<<nr_grid_size((long long)actual_batch * BS, BS), BS, 0, cs>>>(
            buf.d_dx, buf.d_theta_cols, buf.d_vm_cols, buf.n_theta, buf.n_vm,
            dim_J, actual_batch, buf.d_scale_max_dtheta, buf.d_scale_max_dvm);
        apply_step_scale_kernel<<<nr_grid_size((long long)actual_batch * BS, BS), BS, 0, cs>>>(
            buf.d_dx, buf.d_scale_max_dtheta, buf.d_scale_max_dvm,
            buf.max_dVa, buf.max_dVm, dim_J, actual_batch);
    }

    // ⑥  Update V in-place: Va first, then Vm.
    //     Both kernels run on cs — CUDA stream ordering serialises them without
    //     an explicit CPU-side event.
    if (buf.d_theta_col_of_bus != nullptr && buf.d_vm_col_of_bus != nullptr) {
        update_V_fused_kernel<<<nr_grid_size((long long)actual_batch * n_bus, BS), BS, 0, cs>>>(
            buf.d_V, buf.d_dx, buf.d_theta_col_of_bus, buf.d_vm_col_of_bus, n_bus, dim_J, actual_batch);
    } else {
        update_Va_kernel<<<nr_grid_size((long long)actual_batch * buf.n_theta, BS), BS, 0, cs>>>(
            buf.d_V, buf.d_dx, buf.d_theta_buses, buf.d_theta_cols,
            buf.n_theta, n_bus, dim_J, actual_batch);
        update_Vm_kernel<<<nr_grid_size((long long)actual_batch * buf.n_vm, BS), BS, 0, cs>>>(
            buf.d_V, buf.d_dx, buf.d_vm_buses, buf.d_vm_cols,
            buf.n_vm, n_bus, dim_J, actual_batch);
    }
    nr_feature_update(buf, dim_J, actual_batch, cs);
    t.t_update_V += timer.stop_ms();
}

// -----------------------------------------------------------------------------
// nr_iter_step
//
// Executes one full Newton-Raphson iteration: nr_iter_step_prepare() followed
// by nr_iter_step_correct(). Thin wrapper kept so existing call sites
// (acpf_nr.cu's normal loop, contingency/batch_pf_driver.cuh's per-chunk loop)
// are unchanged.
// -----------------------------------------------------------------------------
inline void nr_iter_step(
    CuSpMV&          spmv,
    CudssContext&    dss,
    CudssDescriptor& dss_A,
    CudssDescriptor& dss_x,
    CudssDescriptor& dss_b,
    const NrIterBuffers& buf,
    int n_bus, int n_pvpq, int n_pq, int dim_J, int nnz_Y, int nnz_J,
    int actual_batch,
    cudaStream_t cs,
    CudaTimer&   timer,
    bool         first_factorize,
    NrIterTimings& t)
{
    nr_iter_step_prepare(spmv, dss, dss_A, dss_x, dss_b, buf,
                         n_bus, n_pvpq, n_pq, dim_J, nnz_Y, nnz_J,
                         actual_batch, cs, timer, first_factorize, t);
    nr_iter_step_correct(dss, dss_A, dss_x, dss_b, buf,
                         n_bus, dim_J, actual_batch, cs, timer, t);
}

#endif  // NR_ITER_STEP_CUH