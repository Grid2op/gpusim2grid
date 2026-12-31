// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#ifndef ACPF_NR_KERNELS_CUH
#define ACPF_NR_KERNELS_CUH

// =============================================================================
// acpf_nr_kernels.cuh
//
// Declarations for all batch AC NR device kernels.
// Used by both acpf_nr.cu (single-system, actual_batch=1) and
// contingency_solver.cu (multi-system batch).
//
// Thread-layout convention
// ------------------------
// Every kernel maps a flat thread index to a (b, k) pair:
//
//   b = tid / <per_system_count>   — which system in the batch [0, actual_batch)
//   k = tid % <per_system_count>   — which element within that system
//
// Launch width is always actual_batch * <per_system_count>, rounded up to BS.
//
// Memory layout convention
// ------------------------
// All batch buffers interleave systems contiguously:
//   buf[b * stride + k]
// where stride is the per-system count (n_bus, dim_J, nnz_Y, nnz_J).
//
// Single-system reference arrays (pvpq, pq, scatter maps, Ybus outer/inner)
// are read-only and shared across all systems in the batch — no tiling needed.
//
// Sbus indexing is controlled by an `sbus_stride` parameter passed to the
// fill_FP/FQ kernels:
//   sbus_stride = 0      → shared single-system Sbus  (single-system NR,
//                          contingency analysis: every batch element reads
//                          the same n_bus-sized array)
//   sbus_stride = n_bus  → per-batch Sbus row         (injection sweep:
//                          d_Sbus laid out as actual_batch × n_bus)
// The kernels index as `d_Sbus[b * sbus_stride + bus]`, so stride 0 falls
// back to the existing shared-pointer access pattern with no extra work.
// =============================================================================

#include "dtypes.hpp"
#include "ledger_data.hpp"      // HVDC_STATUS_TRIPPED
#include "cu_complex_utils.h"   // cudaComplexType, cuda_real_type, CudaFunHelper

// ---------------------------------------------------------------------------
// apply_contingencies_kernel
//
// Patches d_Ybus_values_batch in-place after it has been tiled from base-case
// values.  One thread per (contingency, triplet) pair within the current chunk.
//
// No atomicAdd is needed: by construction each (ctg_id, k) pair is unique
// — a single contingency cannot modify the same Ybus entry twice.
//
// Parameters
// ----------
// value_ptr_batch : [actual_batch * nnz_Y] complex — tiled Ybus values buffer
// ctg_id          : [n_updates] — chunk-relative contingency index [0, actual_batch)
// k_idx           : [n_updates] — CSR flat index into a single-system values array
// delta_re/im     : [n_updates] — complex delta to SUBTRACT from the entry
// nnz_Y           : nnz of one Ybus (stride between contingency value blocks)
// n_updates       : total number of patch entries in this chunk
// ---------------------------------------------------------------------------
__global__ void apply_contingencies_kernel(
          cudaComplexType* __restrict__ value_ptr_batch,
    const int*             __restrict__ ctg_id,
    const int*             __restrict__ k_idx,
    const cuda_real_type*  __restrict__ delta_re,
    const cuda_real_type*  __restrict__ delta_im,
    int nnz_Y,
    int n_updates);

// ---------------------------------------------------------------------------
// apply_gen_v_kernel
//
// Re-seeds |V| at each (chunk-relative row, active generator) pair to the
// caller's target vm_pu, keeping whatever angle tile_V already wrote there --
// mirrors lightsim2grid's GeneratorContainer::set_vm / modify_gen_v: a
// PV/slack bus's magnitude is never part of the NR unknown vector, so this is
// a value-only reseed of the initial guess, not a Jacobian change. One thread
// per (row, active generator) pair; d_active_bus/d_gen_v_all only ever list
// generators whose own bus is Vm-fixed (see GenVOverride's own doc), so no
// bus-type check is needed here.
//
// Parameters
// ----------
// d_V_batch    : [actual_batch * n_bus] complex — already tiled from base V
// d_gen_v_all  : [n_rows * k_active] real, row-major, row = GLOBAL scenario
//                index (row_offset..row_offset+actual_batch); NaN = leave
//                this (row, gen) untouched
// d_active_bus : [k_active] — AC-solver bus id of each active generator
//                column, same order as d_gen_v_all's columns
// row_offset   : first global row covered by this chunk
// k_active     : number of active generator columns
// actual_batch : batch slots actually used in this chunk
// n_bus        : bus count (d_V_batch's per-row stride)
// ---------------------------------------------------------------------------
__global__ void apply_gen_v_kernel(
          cudaComplexType* __restrict__ d_V_batch,
    const cuda_real_type*  __restrict__ d_gen_v_all,
    const int*              __restrict__ d_active_bus,
    int row_offset,
    int k_active,
    int actual_batch,
    int n_bus);

// ---------------------------------------------------------------------------
// vc_pinned_ctrl_rows_kernel  (reactive-limit outer loop)
//
// F[slot * dim_J + row] = -(Q[slot, ctrl] - target) for every controller held
// at a fixed reactive injection on a row (MaskEntries::vcp): the custom row
// (group voltage row or sharing row) build_mask_entries rewrote into
// "Q_ctrl = target" by value. Assigns, so it must run after the feature
// mismatch kernels that assign those rows' normal residual.
// ---------------------------------------------------------------------------
__global__ void vc_pinned_ctrl_rows_kernel(
          cuda_real_type* __restrict__ d_F,
    const cuda_real_type* __restrict__ d_vc_q,
    const int*            __restrict__ d_slot,
    const int*            __restrict__ d_row,
    const int*            __restrict__ d_ctrl,
    const cuda_real_type* __restrict__ d_target,
    int n_ctrl,
    int dim_J,
    int n_entries);

// ---------------------------------------------------------------------------
// apply_vm_reseed_kernel
//
// Per-slot magnitude reseed, keeping the tiled angle: d_V_batch[slot * n_bus +
// bus] gets |V| = vm for each (slot, bus, vm) entry of this chunk's slice (the
// reactive-limit outer loop's released buses, whose Q row the same row pins).
// A collapsed magnitude is forced to 1 first, like apply_gen_v_kernel. One
// thread per entry.
// ---------------------------------------------------------------------------
__global__ void apply_vm_reseed_kernel(
          cudaComplexType* __restrict__ d_V_batch,
    const int*             __restrict__ d_slot,
    const int*             __restrict__ d_bus,
    const cuda_real_type*  __restrict__ d_vm,
    int n_entries,
    int n_bus);

// ---------------------------------------------------------------------------
// gather_v_rows_kernel
//
// Per-row initial voltages into active-slot order: d_dst[r * n_bus + b] =
// d_src[map[r] * n_bus + b], or d_fallback[b] where that entry is not finite
// (a bus the row's source solve masked). The reactive-limit outer loop's
// second pass starts each row from its first-pass solution this way. One
// thread per entry.
// ---------------------------------------------------------------------------
__global__ void gather_v_rows_kernel(
          cudaComplexType* __restrict__ d_dst,
    const cudaComplexType* __restrict__ d_src,
    const int*             __restrict__ d_map,
    const cudaComplexType* __restrict__ d_fallback,
    int n_bus,
    int n_rows);

// ---------------------------------------------------------------------------
// tile_vc_vset_kernel / apply_gen_vset_kernel
//
// Per-slot VoltageControl set-points: tile the base per-group v_set into
// [batch_size * n_grp] (phantom slots included), then overwrite
// d_vset_batch[r * n_grp + group[j]] with each non-NaN gen_v column j that
// drives a group (d_active_group[j] >= 0; -1 columns are plain reseeds and
// are skipped). Rows agreeing within a group is the caller's contract
// (conflicting rows are skipped before they get here), so the write order
// within a group does not matter. Consumed by vc_vrow_kernel with
// vset_stride = n_grp.
// ---------------------------------------------------------------------------
__global__ void tile_vc_vset_kernel(
          cuda_real_type* __restrict__ d_vset_batch,
    const cuda_real_type* __restrict__ d_vset_base,
    int n_grp,
    int batch_size);

__global__ void apply_gen_vset_kernel(
          cuda_real_type* __restrict__ d_vset_batch,
    const cuda_real_type* __restrict__ d_gen_v_all,
    const int*            __restrict__ d_active_group,
    int row_offset,
    int k_active,
    int actual_batch,
    int n_grp);

// ---------------------------------------------------------------------------
// fill_FP_kernel
//
// Stores −ΔP at the ledger P-equation row of each P bus.
//   ΔP = Re(V · conj(Ibus)) − Re(Sbus)
//   d_F[b * dim_J + p_rows[k]] = −ΔP,   bus = p_buses[k]
//
// Ledger-driven (augmented J): the (bus, row) pairs come from the NRLedger's
// P-equation list, so a bus' P row is no longer assumed to be its slot index.
// For a feature-free grid p_buses == sorted(pvpq) and p_rows == [0, n_pvpq),
// reproducing the legacy layout exactly.
//
// Sbus is indexed as d_Sbus[b * sbus_stride + bus]; stride 0 falls back to the
// shared single-system access pattern.
//
// Parameters
// ----------
// d_F        : [actual_batch * dim_J] — mismatch RHS
// d_V        : [actual_batch * n_bus] — current voltages
// d_Ibus     : [actual_batch * n_bus] — result of batched SpMV (Ybus · V)
// d_Sbus     : [n_bus] or [actual_batch * n_bus] — scheduled injections
// p_buses    : [n_p] — bus owning each P equation
// p_rows     : [n_p] — J row of each P equation
// n_p, n_bus, dim_J, actual_batch : dimensions
// sbus_stride: 0 (shared) or n_bus (per-batch row)
// ---------------------------------------------------------------------------
__global__ void fill_FP_kernel(
          cuda_real_type*  __restrict__ d_F,
    const cudaComplexType* __restrict__ d_V,
    const cudaComplexType* __restrict__ d_Ibus,
    const cudaComplexType* __restrict__ d_Sbus,
    const int*             __restrict__ p_buses,
    const int*             __restrict__ p_rows,
    int n_p,
    int n_bus,
    int dim_J,
    int actual_batch,
    int sbus_stride);

// ---------------------------------------------------------------------------
// fill_FQ_kernel
//
// Stores −ΔQ at the ledger Q-equation row of each Q bus.
//   ΔQ = Im(V · conj(Ibus)) − Im(Sbus)
//   d_F[b * dim_J + q_rows[k]] = −ΔQ,   bus = q_buses[k]
//
// Ledger-driven counterpart of fill_FP_kernel. For a feature-free grid
// q_buses == pq and q_rows == [n_pvpq, n_pvpq + n_pq), reproducing the legacy
// layout. Sbus indexed as d_Sbus[b * sbus_stride + bus].
// ---------------------------------------------------------------------------
__global__ void fill_FQ_kernel(
          cuda_real_type*  __restrict__ d_F,
    const cudaComplexType* __restrict__ d_V,
    const cudaComplexType* __restrict__ d_Ibus,
    const cudaComplexType* __restrict__ d_Sbus,
    const int*             __restrict__ q_buses,
    const int*             __restrict__ q_rows,
    int n_q,
    int n_bus,
    int dim_J,
    int actual_batch,
    int sbus_stride);

// ---------------------------------------------------------------------------
// zero_J_positions_kernel: J[b * nnz_J + pos[a]] = 0 for every listed position, every slot
// b < actual_batch (blockIdx.y, grid-stride past 65535); see NrIterBuffers::d_J_zero_pos.
// -----------------------------------------------------------------------------
__global__ void zero_J_positions_kernel(
          cuda_real_type* __restrict__ d_J_values,
    const int*            __restrict__ pos,
    int n_pos,
    int nnz_J,
    int actual_batch);

// -----------------------------------------------------------------------------
// fill_J_kernel
//
// Fills the Jacobian for a batch of systems (actual_batch=1 for single-system NR).
// Ybus nnz k on blockIdx.x * blockDim.x + threadIdx.x, batch slot b on blockIdx.y
// (grid-stride over b: launch with gridDim.y = min(actual_batch, 65535)).
//
// Row recovery: binary search on the SINGLE-SYSTEM d_Ybus_outer using k.
//   Reusing the single-system outer avoids repeating the n_bus-wide search
//   in the block-diagonal outer (which would require subtracting b * nnz).
// Column: d_Ybus_inner[k]  (single-system).
// Values: d_Ybus_values_batch[b * nnz_Y + k]  (per-contingency patched copy).
// Scatter maps: d_map_j{11,12,21,22}[k]  (single-system, shared).
//   Output: d_J_values[b * nnz_J + map_jXX[k]]
//
// Parameters
// ----------
// d_J_values        : [actual_batch * nnz_J] — Jacobian values to fill
// d_V               : [actual_batch * n_bus]
// d_Ibus            : [actual_batch * n_bus]
// d_Ybus_outer      : [n_bus + 1]            — single-system RowMajor outer
// d_Ybus_inner      : [nnz_Y]                — single-system RowMajor inner
// d_Ybus_values_batch: [actual_batch * nnz_Y] — per-contingency patched values
// d_map_j{11,12,21,22}: [nnz_Y]             — scatter maps (single-system)
// n_bus, nnz_Y, nnz_J, actual_batch
// ---------------------------------------------------------------------------
__global__ void fill_J_kernel(
          cuda_real_type*  __restrict__ d_J_values,
    const cudaComplexType* __restrict__ d_V,
    const cudaComplexType* __restrict__ d_Ibus,
    const int*             __restrict__ d_Ybus_outer,
    const int*             __restrict__ d_Ybus_inner,
    const cudaComplexType* __restrict__ d_Ybus_values_batch,
    const int*             __restrict__ d_map_j11,
    const int*             __restrict__ d_map_j12,
    const int*             __restrict__ d_map_j21,
    const int*             __restrict__ d_map_j22,
    int n_bus,
    int nnz_Y,
    int nnz_J,
    int actual_batch);

// ---------------------------------------------------------------------------
// NR step-scaling (MaxVoltageChange) -- see acpf_nr_kernels.cu's own doc
// above the definitions. Both no-ops unless the caller opts in (see
// NrIterBuffers::scaling_max_voltage_change).
// ---------------------------------------------------------------------------
__global__ void reduce_step_norms_kernel(
    const cuda_real_type* __restrict__ d_dx,
    const int*             __restrict__ theta_cols,
    const int*             __restrict__ vm_cols,
    int n_theta, int n_vm,
    int dim_J, int actual_batch,
    cuda_real_type* __restrict__ d_max_dtheta,
    cuda_real_type* __restrict__ d_max_dvm);

__global__ void apply_step_scale_kernel(
          cuda_real_type* __restrict__ d_dx,
    const cuda_real_type* __restrict__ d_max_dtheta,
    const cuda_real_type* __restrict__ d_max_dvm,
    cuda_real_type max_dVa, cuda_real_type max_dVm,
    int dim_J, int actual_batch);

// ---------------------------------------------------------------------------
// update_Va_kernel
//
// Applies angle corrections to each bus owning a theta unknown.
//   Va_new = Va_old + dx[b * dim_J + theta_cols[k]],   bus = theta_buses[k]
//   V_new  = |V| * exp(j * Va_new), applied as V *= exp(j * dx) (no atan2)
// Ledger-driven: the (bus, col) pairs come from the NRLedger's theta-unknown
// list. Feature-free: theta_buses == sorted(pvpq), theta_cols == [0, n_pvpq).
// Must complete before update_Vm_kernel (same stream → implicit order).
// ---------------------------------------------------------------------------
__global__ void update_Va_kernel(
          cudaComplexType* __restrict__ d_V,
    const cuda_real_type*  __restrict__ d_dx,
    const int*             __restrict__ theta_buses,
    const int*             __restrict__ theta_cols,
    int n_theta,
    int n_bus,
    int dim_J,
    int actual_batch);

// ---------------------------------------------------------------------------
// update_Vm_kernel
//
// Applies magnitude corrections to each bus owning a vm unknown.
//   Vm_new = Vm_old + dx[b * dim_J + vm_cols[k]],   bus = vm_buses[k]
//   V_new  = Vm_new * exp(j * Va), applied as V *= 1 + dx / |V| (no atan2)
// Feature-free: vm_buses == pq, vm_cols == [n_pvpq, n_pvpq + n_pq).
// Reads Va from d_V after update_Va_kernel has written it (same stream).
// ---------------------------------------------------------------------------
__global__ void update_Vm_kernel(
          cudaComplexType* __restrict__ d_V,
    const cuda_real_type*  __restrict__ d_dx,
    const int*             __restrict__ vm_buses,
    const int*             __restrict__ vm_cols,
    int n_vm,
    int n_bus,
    int dim_J,
    int actual_batch);

// ---------------------------------------------------------------------------
// update_V_fused_kernel: update_Va_kernel then update_Vm_kernel in one pass, one thread per (slot, bus),
// from the per-bus columns (-1: none); see NrIterBuffers::d_theta_col_of_bus.
__global__ void update_V_fused_kernel(
          cudaComplexType* __restrict__ d_V,
    const cuda_real_type*  __restrict__ d_dx,
    const int*             __restrict__ theta_col_of_bus,
    const int*             __restrict__ vm_col_of_bus,
    int n_bus,
    int dim_J,
    int actual_batch);

// ===========================================================================
// MultiSlack (distributed slack in the Jacobian) — Phase 2
//
// Three small per-slack kernels, launched only when the extension is active
// (slack_col >= 0). They implement, on the GPU, MultiSlack::adjust_mismatch /
// fill_feature_values / apply_step from lightsim2grid's NRSystem:
//   • adjust_slack_mismatch_kernel : mis += slack_absorbed · slack_weight  ⇒
//                                    d_F[p_row] -= slack_absorbed · weight
//   • fill_slack_feature_kernel    : J(slack_p_row, slack_col) = slack_weight
//   • update_slack_absorbed_kernel : slack_absorbed += dx[slack_col]
//
// Each slack bus owns a distinct P row / feature position, so within one batch
// slot the n_slack threads touch distinct entries — no atomics needed.
// ===========================================================================

// d_F[b*dim_J + slack_prow[k]] -= slack_absorbed[b] * slack_w[k]
// Run AFTER fill_FP/FQ (which wrote the bare −ΔP), using the pre-step
// slack_absorbed so the residual matches lightsim2grid's _residual.
__global__ void adjust_slack_mismatch_kernel(
          cuda_real_type* __restrict__ d_F,
    const cuda_real_type* __restrict__ d_slack_absorbed,  // [actual_batch]
    const int*            __restrict__ d_slack_prow,       // [n_slack]
    const cuda_real_type* __restrict__ d_slack_w,          // [n_slack]
    int w_stride,            // 0: shared [n_slack]; n_slack: per slot [actual_batch*n_slack]
    int n_slack,
    int dim_J,
    int actual_batch);

// d_J_values[b*nnz_J + slack_feat_pos[k]] = slack_w[k]
// Run AFTER each fill_J (those J positions carry no dS contribution, so a plain
// assignment restamps the constant slack-weight coefficients).
__global__ void fill_slack_feature_kernel(
          cuda_real_type* __restrict__ d_J_values,
    const int*            __restrict__ d_slack_feat_pos,   // [n_slack]
    const cuda_real_type* __restrict__ d_slack_w,          // [n_slack]
    int w_stride,            // 0: shared [n_slack]; n_slack: per slot [actual_batch*n_slack]
    int n_slack,
    int nnz_J,
    int actual_batch,
    // a multi-grid batch: each slot's snapshot, the tables [n_snapshots x n_slack] (entry
    // slot_snap[b] * n_slack + k; the values too unless w_stride); nullptr: one grid
    const int* slot_snap = nullptr);

// Per-batch-slot slack_absorbed initial value = Re(Σ Sbus_slot) (one thread per
// slot). sbus_stride=0 → shared Sbus (every slot sums the same base injection);
// sbus_stride=n_bus → per-scenario Sbus row. Mirrors MultiSlack::update_state.
__global__ void init_slack_absorbed_kernel(
          cuda_real_type*  __restrict__ d_slack_absorbed,  // [actual_batch]
    const cudaComplexType* __restrict__ d_Sbus,
    int sbus_stride,
    int n_bus,
    int actual_batch);

// slack_absorbed[b] += dx[b*dim_J + slack_col]   (one thread per batch slot)
__global__ void update_slack_absorbed_kernel(
          cuda_real_type* __restrict__ d_slack_absorbed,   // [actual_batch]
    const cuda_real_type* __restrict__ d_dx,               // [actual_batch*dim_J]
    int slack_col,
    int dim_J,
    int actual_batch);

// ===========================================================================
// HVDC angle-droop ("AC emulation") — Phase 3
//
// The extension claims no row/column. Per connected droop line it adds, on the
// GPU (mirroring lightsim2grid's Hvdc extension):
//   • hvdc_adjust_mismatch_kernel : the theta-dependent droop flows leaving each
//       end bus into the HVDC  ⇒  d_F[p_row(end)] -= p_flow
//   • hvdc_fill_feature_kernel    : the dP/dtheta slopes ADDED onto the four
//       (p_row(end), theta_col(end)) J positions -- the exact derivative of the
//       flows above: k on the controller side, k·(1-lf1)(1-lf2)·(1 - 2·r·line_in)
//       on the receiving side (the resistive loss is quadratic in the line
//       current, so its slope is not constant). lightsim2grid's own stamp
//       (NRSystem.hpp, Hvdc::fill_feature_values) drops that last factor; NR
//       converges either way, but an adjoint solved on the inexact Jacobian
//       inherits the error (~1e-4 relative on the P gradients of a real grid).
//
// Two lines may share an end bus / J position, so both kernels use atomicAdd.
// Because the feature slopes ACCUMULATE onto (and some HVDC-only positions are
// NOT covered by) the dS fill, d_J_values must be zeroed before fill_J whenever
// HVDC is active (NrIterBuffers::zero_J_before_fill).
//
// Per-line arrays (length n_hvdc, shared single-system); the regime `status` is
// frozen (0 linear, +1 sat 1→2, -1 sat 2→1). h11/h12/h21/h22 and prow1/prow2 are
// -1 when the corresponding row/column does not exist (a slack end).
// ===========================================================================
// Active power received by the non-controller side (HvdcDroopSolverData::recv_pu)
__device__ __forceinline__ cuda_real_type hvdc_recv_pu(
    cuda_real_type p_ctrl_abs, bool side1_ctrl,
    cuda_real_type lf1, cuda_real_type lf2, cuda_real_type r)
{
    const cuda_real_type lf_ctrl = side1_ctrl ? lf1 : lf2;
    const cuda_real_type lf_recv = side1_ctrl ? lf2 : lf1;
    const cuda_real_type line_in = (static_cast<cuda_real_type>(1.) - lf_ctrl) * p_ctrl_abs;
    return (static_cast<cuda_real_type>(1.) - lf_recv) * (line_in - r * line_in * line_in);
}

// The two active flows leaving the AC buses into the HVDC (HvdcDroopSolverData::flows_pu)
__device__ __forceinline__ void hvdc_flows_pu(
    int st, cuda_real_type raw,
    cuda_real_type lf1, cuda_real_type lf2, cuda_real_type r,
    cuda_real_type pmax12, cuda_real_type pmax21,
    cuda_real_type& p1_flow, cuda_real_type& p2_flow)
{
    if (st == HVDC_STATUS_TRIPPED) {
        p1_flow = static_cast<cuda_real_type>(0.);
        p2_flow = static_cast<cuda_real_type>(0.);
    } else if (st == 0) {
        if (raw >= static_cast<cuda_real_type>(0.)) {
            p1_flow =  raw;
            p2_flow = -hvdc_recv_pu(raw, true, lf1, lf2, r);
        } else {
            p1_flow = -hvdc_recv_pu(-raw, false, lf1, lf2, r);
            p2_flow = -raw;
        }
    } else if (st > 0) {
        p1_flow =  pmax12;
        p2_flow = -hvdc_recv_pu(pmax12, true, lf1, lf2, r);
    } else {
        p1_flow = -hvdc_recv_pu(pmax21, false, lf1, lf2, r);
        p2_flow =  pmax21;
    }
}

__global__ void hvdc_adjust_mismatch_kernel(
          cuda_real_type*  __restrict__ d_F,
    const cudaComplexType* __restrict__ d_V,
    const int*             __restrict__ bus1,
    const int*             __restrict__ bus2,
    const int*             __restrict__ status,
    int                                 status_stride,   // 0: shared, n_hvdc: per slot
    const cuda_real_type*  __restrict__ p0,
    const cuda_real_type*  __restrict__ k,
    const cuda_real_type*  __restrict__ lf1,
    const cuda_real_type*  __restrict__ lf2,
    const cuda_real_type*  __restrict__ r,
    const cuda_real_type*  __restrict__ pmax12,
    const cuda_real_type*  __restrict__ pmax21,
    const int*             __restrict__ prow1,
    const int*             __restrict__ prow2,
    int n_hvdc,
    int n_bus,
    int dim_J,
    int actual_batch,
    const int* slot_snap = nullptr);   // multi-grid: tables [n_snapshots x n], row slot_snap[b]

__global__ void hvdc_fill_feature_kernel(
          cuda_real_type*  __restrict__ d_J_values,
    const cudaComplexType* __restrict__ d_V,
    const int*             __restrict__ bus1,
    const int*             __restrict__ bus2,
    const int*             __restrict__ status,
    int                                 status_stride,   // 0: shared, n_hvdc: per slot
    const cuda_real_type*  __restrict__ p0,
    const cuda_real_type*  __restrict__ k,
    const cuda_real_type*  __restrict__ lf1,
    const cuda_real_type*  __restrict__ lf2,
    const cuda_real_type*  __restrict__ r,
    const int*             __restrict__ h11,
    const int*             __restrict__ h12,
    const int*             __restrict__ h21,
    const int*             __restrict__ h22,
    int n_hvdc,
    int n_bus,
    int nnz_J,
    int actual_batch,
    const int* slot_snap = nullptr);   // multi-grid: tables [n_snapshots x n], row slot_snap[b]

// ---------------------------------------------------------------------------
// spmv_fill_F_kernel
//
// The batched SpMV and fill_FP / fill_FQ in one pass: per (bus i, slot b),
//   Ibus[b, i] = Σ_k Y[b, k] · V[b, inner[k]]   over row i of the slot's Ybus
//   F[b, p_row_of_bus[i]] = −(Re(V_i·conj(Ibus_i)) − Re(Sbus_i))   if ≥ 0
//   F[b, q_row_of_bus[i]] = −(Im(V_i·conj(Ibus_i)) − Im(Sbus_i))   if ≥ 0
// i.e. what cuSPARSE's block-diagonal SpMV followed by the two fill kernels
// write, without the block-diagonal column indices and without reading V and
// Ibus back. Only valid when no bus owns two P rows or two Q rows
// (AcPfNrState::fused_F_ok). Ybus values per slot, stride nnz_Y (the patched
// copy fill_J reads) or, ybus_stride 0, one copy shared by every slot; Sbus
// as fill_FP (stride 0 = shared).
// Thread t handles bus d_bus_order[t] (nullptr: bus t). With a shared Ybus,
// the buses by row length: a warp otherwise waits for its longest row (2.7x
// the useful FP64 work on case2869: 1.97 -> 1.27 ms per 512-slot launch on an
// RTX A1000). Not with a per-slot Ybus: the sorted rows of one warp are then
// scattered over the slot's copy and the reads stop coalescing (3.1 ms).
// d_F_raw [n_slots × n_bus × 2] (nullable), by thread (P, Q of the bus thread t
// handles: coalesced in the sorted order too): write_raw = 1 also stores the
// P/Q rows there; a slot with d_F_clean[b] != 0 copies them back into F instead of
// computing (its V, Ybus and Sbus unchanged since they were stored: the
// continuous schedule's residual pass stores, the next round's first Newton
// iteration copies; Ibus is left as that pass wrote it).
// Grid: buses on x, slots on y (grid-stride: gridDim.y = min(n_slots, 65535)).
// ---------------------------------------------------------------------------
__global__ void spmv_fill_F_kernel(
          cuda_real_type*  __restrict__ d_F,
          cudaComplexType* __restrict__ d_Ibus,
    const cudaComplexType* __restrict__ d_V,
    const cudaComplexType* __restrict__ d_Sbus,
    int sbus_stride,
    const int*             __restrict__ d_Ybus_outer,
    const int*             __restrict__ d_Ybus_inner,
    const cudaComplexType* __restrict__ d_Ybus_values_batch,
    int ybus_stride,
    const int*             __restrict__ d_p_row_of_bus,
    const int*             __restrict__ d_q_row_of_bus,
    const int*             __restrict__ d_bus_order,
          cuda_real_type*  __restrict__ d_F_raw,
    const int*             __restrict__ d_F_clean,
    int write_raw,
    int n_bus, int dim_J, int n_slots);

// ===========================================================================
// VoltageControl (remote gen + SVC) — Phase 4 (bordered formulation)
//
// Per group of N controllers regulating reg_bus at v_set: N reactive-injection
// columns Q_c, 1 voltage-constraint custom row, N-1 reactive-sharing custom rows.
// Controllers / regulated bus stay PQ. The (constant) Jacobian feature entries
// are stamped via the shared fill_slack_feature_kernel (flat pos/value pairs).
// These kernels implement adjust_mismatch / fill_custom_rows / apply_step:
//   • vc_adjust_mismatch_kernel : d_F[q_row(c)] += Q_c   (reactive injection)
//   • vc_vrow_kernel            : d_F[v_row]  = -(Vm(reg) + Σ s_c·Q_c − v_set)
//   • vc_share_kernel           : d_F[sh_row] = -(w_1·Q_{k+1} − w_{k+1}·Q_1)
//   • vc_apply_step_kernel      : Q_c += dx[q_col(c)]
// All VC feature positions are feature-only (no dS overlap), and the custom rows
// are not bus rows, so the kernels assign (custom rows) / atomic-add (q rows).
// d_vc_q is the per-batch-slot running reactive injection (gen convention).
// ===========================================================================
__global__ void vc_adjust_mismatch_kernel(
          cuda_real_type* __restrict__ d_F,
    const cuda_real_type* __restrict__ d_vc_q,     // [actual_batch * n_ctrl]
    const int*            __restrict__ d_vc_qrow,  // [n_ctrl]
    const cuda_real_type* __restrict__ d_vc_qoff,  // [n_ctrl] held controllers' frozen output, or nullptr
    int n_ctrl,
    int dim_J,
    int actual_batch,
    const int* slot_snap = nullptr);   // multi-grid: tables [n_snapshots x n], row slot_snap[b]

__global__ void vc_vrow_kernel(
          cuda_real_type*  __restrict__ d_F,
    const cudaComplexType* __restrict__ d_V,
    const cuda_real_type*  __restrict__ d_vc_q,        // [actual_batch * n_ctrl]
    const cuda_real_type*  __restrict__ d_vc_slope,    // [n_ctrl]
    const int*             __restrict__ d_vc_reg_bus,  // [n_grp]
    const int*             __restrict__ d_vc_vrow,     // [n_grp]
    const int*             __restrict__ d_vc_grp_start,// [n_grp]
    const int*             __restrict__ d_vc_grp_count,// [n_grp]
    const cuda_real_type*  __restrict__ d_vc_vset,     // [n_grp] or [actual_batch * n_grp]
    int vset_stride,                                   // 0: shared, n_grp: per slot
    int n_grp,
    int n_ctrl,
    int n_bus,
    int dim_J,
    int actual_batch,
    const int* slot_snap = nullptr);   // multi-grid: tables [n_snapshots x n], row slot_snap[b]

__global__ void vc_share_kernel(
          cuda_real_type* __restrict__ d_F,
    const cuda_real_type* __restrict__ d_vc_q,        // [actual_batch * n_ctrl]
    const int*            __restrict__ d_sh_row,      // [n_share]
    const int*            __restrict__ d_sh_first,    // [n_share] controller idx (group ref)
    const int*            __restrict__ d_sh_other,    // [n_share] controller idx (k+1)
    const cuda_real_type* __restrict__ d_sh_wfirst,   // [n_share] w of ref
    const cuda_real_type* __restrict__ d_sh_wother,   // [n_share] w of (k+1)
    int n_share,
    int n_ctrl,
    int dim_J,
    int actual_batch,
    const int* slot_snap = nullptr);   // multi-grid: tables [n_snapshots x n], row slot_snap[b]

__global__ void vc_apply_step_kernel(
          cuda_real_type* __restrict__ d_vc_q,       // [actual_batch * n_ctrl]
    const cuda_real_type* __restrict__ d_dx,         // [actual_batch * dim_J]
    const int*            __restrict__ d_vc_qcol,    // [n_ctrl]
    int n_ctrl,
    int dim_J,
    int actual_batch,
    const int* slot_snap = nullptr);   // multi-grid: tables [n_snapshots x n], row slot_snap[b]

// ---------------------------------------------------------------------------
// apply_bus_mask_kernel  (handle_disconnected_grid mode)
//
// Forces the masked buses' Newton-Raphson equations to identity rows so the
// largest connected component can be solved while the rest of the (split) grid
// is "frozen". One thread per (slot, row) identity entry:
//   • zero every J value in that row's nnz range  [J_outer[row], J_outer[row+1])
//   • write 1 at diag_nnz_pos (the (row, own-col) position)  [skipped if < 0]
//   • zero the RHS  d_F[slot * dim_J + row]
// so the linear solve returns dx = 0 for the masked unknowns and the live block
// is left untouched (cross-couplings to masked columns are ≈ 0 after the cut).
//
// Must run AFTER fill_F / fill_J and all feature stamps so it overrides them.
// Reused (J writes harmless) in the post-loop to zero masked F rows before the
// residual reduction. No-op when n_entries == 0 (mode off → bit-identical).
//
// d_J_values : [actual_batch * nnz_J]
// d_F        : [actual_batch * dim_J]
// d_mask_slot/d_mask_row/d_mask_diag : [n_entries] — batch slot, J row, diag pos
// d_J_outer  : [dim_J + 1] — shared single-system J skeleton row pointers
// ---------------------------------------------------------------------------
__global__ void apply_bus_mask_kernel(
          cuda_real_type* __restrict__ d_J_values,
          cuda_real_type* __restrict__ d_F,
    const int*           __restrict__ d_mask_slot,
    const int*           __restrict__ d_mask_row,
    const int*           __restrict__ d_mask_diag,
    const int*           __restrict__ d_J_outer,
    int nnz_J,
    int dim_J,
    int n_entries);

// The step of the unknown each identity row holds set to 0: the bus mask's entries (one per
// masked equation) and the pins of a switchable-bus table ([batch x n_pin] flags). d_J_inner:
// the J skeleton's columns, a row's held unknown being the column of its diagonal partner.
__global__ void zero_masked_steps_kernel(
          cuda_real_type* __restrict__ d_dx,
    const int*            __restrict__ d_mask_slot,
    const int*            __restrict__ d_mask_diag,
    const int*            __restrict__ d_J_inner,
    int dim_J, int n_entries);
__global__ void zero_pinned_steps_kernel(
          cuda_real_type* __restrict__ d_dx,
    const unsigned char*  __restrict__ d_pin,
    const int*            __restrict__ d_pin_diag,
    const int*            __restrict__ d_J_inner,
    int n_pin, int dim_J, int batch);

// ---------------------------------------------------------------------------
// apply_J_overrides_kernel  (stranded VoltageControl group)
//
// Per-slot J value overrides: d_J_values[slot * nnz_J + pos] = val, one thread
// per entry. Used to repurpose a stranded group's bordered voltage row into
// "Q_first == 0" -- (v_row, q_col_first) = 1, (v_row, vm_col(reg)) = 0 and 0
// on the other controllers' slope slots -- on the slots whose contingency
// masks the own bus of every controller of that group. Must run
// AFTER every feature stamp (which assign the normal values on every slot)
// and BEFORE apply_bus_mask_kernel. No-op when n_entries == 0.
// ---------------------------------------------------------------------------
__global__ void apply_J_overrides_kernel(
          cuda_real_type* __restrict__ d_J_values,
    const int*           __restrict__ d_jov_slot,
    const int*           __restrict__ d_jov_pos,
    const cuda_real_type* __restrict__ d_jov_val,
    int nnz_J,
    int n_entries);

// ---------------------------------------------------------------------------
// vc_stranded_vrow_kernel  (stranded VoltageControl group)
//
// For each (slot, group) entry: d_F[slot * dim_J + v_row(g)] = -Q_c(slot,
// first controller of g), replacing the voltage-constraint residual
// vc_vrow_kernel just assigned. Must run AFTER the VC mismatch kernels and
// BEFORE apply_bus_mask_kernel. No-op when n_entries == 0.
// ---------------------------------------------------------------------------
__global__ void vc_stranded_vrow_kernel(
          cuda_real_type* __restrict__ d_F,
    const cuda_real_type* __restrict__ d_vc_q,          // [actual_batch * n_ctrl]
    const int*            __restrict__ d_vc_vrow,       // [n_grp]
    const int*            __restrict__ d_vc_grp_start,  // [n_grp]
    const int*            __restrict__ d_str_slot,      // [n_entries]
    const int*            __restrict__ d_str_grp,       // [n_entries]
    int n_ctrl,
    int dim_J,
    int n_entries,
    int n_grp = 0,
    const int* slot_snap = nullptr);   // multi-grid: group tables [n_snapshots x n_grp], row slot_snap[slot]

// ---------------------------------------------------------------------------
// mask_V_nan_kernel  (handle_disconnected_grid mode)
//
// Overwrites the voltage of every masked (frozen) bus with NaN+NaNj so the
// reported result distinguishes the unsolved component. One thread per
// (slot, bus) entry. Launched after the residual reduction, before the result
// store. No-op when n_entries == 0.
// ---------------------------------------------------------------------------
__global__ void mask_V_nan_kernel(
          cudaComplexType* __restrict__ d_V,
    const int*             __restrict__ d_maskv_slot,
    const int*             __restrict__ d_maskv_bus,
    cuda_real_type nan_val,
    int n_bus,
    int n_entries,
    const int*             __restrict__ d_slot_active = nullptr);

// ---------------------------------------------------------------------------
// compute_residuals_kernel
//
// After the final SpMV + fill_F pass, computes ‖F‖∞ for each contingency
// and writes it into d_residuals[c_start + b].
//
// One block per contingency (blockDim.x threads reduce over dim_J entries
// via shared memory).  This avoids the O(dim_J) sequential scan of a
// one-thread-per-contingency approach while staying simpler than a full
// Thrust reduction.
//
// Shared memory requirement: blockDim.x * sizeof(cuda_real_type).
// Recommended launch: <<<actual_batch, 256, 256*sizeof(cuda_real_type), cs>>>
//
// Parameters
// ----------
// d_residuals : [n_contingencies] — global residual output (c_start offset applied)
// d_F         : [actual_batch * dim_J] — mismatch vector after final fill_F
// dim_J       : length of F for one system
// actual_batch: number of contingencies in this chunk
// c_start     : active-slot offset for indexing into d_result_map
// d_result_map: [n_active] active-slot → original-index map, or nullptr for
//               identity (write residual at c_start + b directly)
// d_slot_active: [actual_batch] active row held by each slot, -1 = skip the
//               slot, or nullptr for c_start + b (continuous batching passes
//               the rows leaving this round). Same meaning in the two kernels
//               below and in mask_V_nan_kernel.
// ---------------------------------------------------------------------------
__global__ void compute_residuals_kernel(
          cuda_real_type* __restrict__ d_residuals,
    const cuda_real_type* __restrict__ d_F,
    int dim_J,
    int actual_batch,
    int c_start,
    const int* __restrict__ d_result_map,
    const int* __restrict__ d_slot_active = nullptr);

// ---------------------------------------------------------------------------
// scatter_V_results_kernel
//
// Copies a chunk's converged voltages from the compact batch buffer into the
// full-size result buffer at each system's ORIGINAL contingency index (via
// d_result_map).  Used when disconnected contingencies are compacted out of
// the batch, so the active-slot index differs from the result index.
//
// Parameters
// ----------
// d_V_results  : [n_contingencies * n_bus] complex — full-size output
// d_V_batch    : [actual_batch * n_bus]    complex — this chunk's converged V
// d_result_map : [n_active] active-slot → original-index map, or nullptr
// c_start      : active-slot offset for this chunk
// n_bus        : buses per system
// actual_batch : number of active systems in this chunk
// ---------------------------------------------------------------------------
__global__ void scatter_V_results_kernel(
          cudaComplexType* __restrict__ d_V_results,
    const cudaComplexType* __restrict__ d_V_batch,
    const int*             __restrict__ d_result_map,
    int c_start,
    int n_bus,
    int actual_batch,
    const int*             __restrict__ d_slot_active = nullptr);

// ---------------------------------------------------------------------------
// compute_branch_flows_kernel
//
// Computes the current magnitude (in amperes) at the origin and extremity
// terminals of every branch for each contingency in the current chunk.
// Uses the π-model admittance parameters:
//   I_or = yff_eff * V[from] + yft_eff * V[to]   (origin / from-bus terminal)
//   I_ex = ytf_eff * V[from] + ytt_eff * V[to]   (extremity / to-bus terminal)
//
// The per-unit magnitude is multiplied by the terminal's own current base
// to give A (each side uses the nominal voltage of ITS bus, as lightsim2grid
// does -- they differ on a transformer or any branch joining two voltage levels):
//   d_base_current_A[l]    = sn_mva * 1e6 / (sqrt(3) * bus_vn_kv[from[l]] * 1e3)
//   d_base_current_ex_A[l] = sn_mva * 1e6 / (sqrt(3) * bus_vn_kv[to[l]]   * 1e3)
// (pre-computed on the host in set_branch_data and uploaded once; a -1
// endpoint falls back to the other end's nominal voltage).
//
// Thread layout: one thread per (b, l) pair.
//   b = tid / n_branches  — contingency index in batch [0, actual_batch)
//   l = tid % n_branches  — branch index [0, n_branches)
//
// Results are written into the full-size result buffers at offset
// out_c * n_branches + l, where out_c is the original contingency index
// (via d_result_map, or c_start + b when the map is null).
//
// Parameters
// ----------
// d_V              : [actual_batch * n_bus] complex — converged voltages
// d_branch_from/to : [n_branches] int — terminal bus indices
// d_yff_eff/yft_eff/ytf_eff/ytt_eff: [n_branches] complex — π-model admittances
// d_base_current_A : [n_branches] real — pre-computed I_base in A per branch, origin side
// d_base_current_ex_A : [n_branches] real — same, extremity side
// d_or_amps        : [n_contingencies * n_branches] real — output origin amps
// d_ex_amps        : [n_contingencies * n_branches] real — output extremity amps
// n_bus, n_branches, c_start, actual_batch : dimensions / offsets
// d_result_map     : [n_active] active-slot → original-index map, or nullptr
//                    for identity (write at c_start + b directly)
// ---------------------------------------------------------------------------
// One thread per entry: the flows of branch d_branch[i] of result row d_row[i] recomputed
// with its own pi block d_blk[4 i .. 4 i + 3] (y11 y12 y21 y22) -- a transformer an outer
// loop left on other taps than the grid's (lightsim2grid's _record_row_trafo_blocks), a
// strategy's transformer values or bus moves. d_ft (null: the branch's own) its (from, to)
// buses d_ft[2 i, 2 i + 1] there, d_base (null: the branch's) the current bases of its sides
// in A. d_V is the [n_rows x n_bus] result voltages; the outputs as compute_branch_flows_kernel's.
__global__ void override_branch_flows_kernel(
    const cudaComplexType* __restrict__ d_V,
    const int*             __restrict__ d_row,
    const int*             __restrict__ d_branch,
    const cudaComplexType* __restrict__ d_blk,
    const int*             __restrict__ d_branch_from,
    const int*             __restrict__ d_branch_to,
    const cuda_real_type*  __restrict__ d_base_current_A,
    const cuda_real_type*  __restrict__ d_base_current_ex_A,
          cuda_real_type*  __restrict__ d_or_amps,
          cuda_real_type*  __restrict__ d_ex_amps,
    int n_bus, int n_branches, int n,
    const int*             __restrict__ d_ft,
    const cuda_real_type*  __restrict__ d_base);

__global__ void compute_branch_flows_kernel(
    const cudaComplexType* __restrict__ d_V,
    const int*             __restrict__ d_branch_from,
    const int*             __restrict__ d_branch_to,
    const cudaComplexType* __restrict__ d_yff_eff,
    const cudaComplexType* __restrict__ d_yft_eff,
    const cudaComplexType* __restrict__ d_ytf_eff,
    const cudaComplexType* __restrict__ d_ytt_eff,
    const cuda_real_type*  __restrict__ d_base_current_A,
    const cuda_real_type*  __restrict__ d_base_current_ex_A,
          cuda_real_type*  __restrict__ d_or_amps,
          cuda_real_type*  __restrict__ d_ex_amps,
    int n_bus,
    int n_branches,
    int c_start,
    int actual_batch,
    const int* __restrict__ d_result_map,
    const int* __restrict__ d_slot_active = nullptr);

// ---------------------------------------------------------------------------
// zero_branch_flows_kernel
//
// Zeros out selected entries in the flow result buffers.
// Used after compute_branch_flows_kernel to clear flows for disconnected
// branches (a branch that is tripped in contingency c carries zero current).
//
// Parameters
// ----------
// d_or_amps      : [n_contingencies * n_branches] real — origin amps buffer
// d_ex_amps      : [n_contingencies * n_branches] real — extremity amps buffer
// d_zero_indices : [n_entries] flat indices c * n_branches + l to zero
// n_entries      : length of d_zero_indices
// ---------------------------------------------------------------------------
__global__ void zero_branch_flows_kernel(
          cuda_real_type* __restrict__ d_or_amps,
          cuda_real_type* __restrict__ d_ex_amps,
    const long long*     __restrict__ d_zero_indices,
    long long n_entries);

// =============================================================================
// tile_kernel / launch_tile
//   Replicates one system's buffer into every slot of a batched buffer:
//   dst[b * n + i] = src[i] for b in [0, batch_size). One launch replaces the
//   loop of batch_size cudaMemcpyAsync calls the batch sources used to issue
//   per chunk -- at a 10k batch that loop was ~25 ms of host-side launch
//   overhead each for V and for the Ybus values, serialised on the stream.
//   Grid: x over i, y over slots (grid-stride, so any batch_size works).
// =============================================================================
template <typename T>
__global__ void tile_kernel(T* __restrict__ dst, const T* __restrict__ src, int n, int batch_size)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const T v = src[i];
    for (int b = blockIdx.y; b < batch_size; b += gridDim.y)
        dst[static_cast<ptrdiff_t>(b) * n + i] = v;
}

template <typename T>
inline void launch_tile(T* dst, const T* src, int n, int batch_size, cudaStream_t cs)
{
    if (n <= 0 || batch_size <= 0) return;
    constexpr int block = 256;
    const dim3 grid(static_cast<unsigned>((n + block - 1) / block),
                    static_cast<unsigned>(batch_size < 65535 ? batch_size : 65535));
    tile_kernel<T><<<grid, block, 0, cs>>>(dst, src, n, batch_size);
}

// =============================================================================
// gather_rows_kernel / launch_gather_rows
//   dst[r * n_cols + c] = src[map[r] * n_cols + c]   for r in [0, n_rows)
//   (map == nullptr → identity: dst row r = src row r). Used to move the
//   ORIGINAL-row-order per-scenario data (Sbus rows, adjoint right-hand sides)
//   into ACTIVE-slot order on the device, replacing the host permutation the
//   batch sources used to do. zero_nonfinite replaces NaN/inf source entries
//   by 0 (adjoint rhs of masked/NaN buses).
// scatter_rows_kernel / launch_scatter_rows
//   dst[map[r] * n_cols + c] = src[r * n_cols + c]   (the inverse move).
// Both have a plain complex / real overload path through the templates below;
// only the real one supports zero_nonfinite.
// =============================================================================
template <typename T>
__device__ __forceinline__ T gather_sanitize(T v, bool) { return v; }
template <>
__device__ __forceinline__ float gather_sanitize<float>(float v, bool zero_nonfinite)
{ return (zero_nonfinite && !isfinite(v)) ? 0.f : v; }
template <>
__device__ __forceinline__ double gather_sanitize<double>(double v, bool zero_nonfinite)
{ return (zero_nonfinite && !isfinite(v)) ? 0. : v; }

template <typename T>
__global__ void gather_rows_kernel(T* __restrict__ dst, const T* __restrict__ src,
                                   const int* __restrict__ map,
                                   int n_cols, int n_rows, bool zero_nonfinite)
{
    const ptrdiff_t tid = static_cast<ptrdiff_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const ptrdiff_t r   = tid / n_cols;
    const int       c   = static_cast<int>(tid % n_cols);
    if (r >= n_rows) return;
    const ptrdiff_t src_r = map ? map[r] : r;
    dst[r * n_cols + c] = gather_sanitize<T>(src[src_r * n_cols + c], zero_nonfinite);
}

template <typename T>
inline void launch_gather_rows(T* dst, const T* src, const int* map,
                               int n_cols, int n_rows, bool zero_nonfinite, cudaStream_t cs)
{
    if (n_cols <= 0 || n_rows <= 0) return;
    constexpr int block = 256;
    const long long total = static_cast<long long>(n_cols) * n_rows;
    gather_rows_kernel<T><<<static_cast<unsigned>((total + block - 1) / block), block, 0, cs>>>(
        dst, src, map, n_cols, n_rows, zero_nonfinite);
}

template <typename T>
__global__ void scatter_rows_kernel(T* __restrict__ dst, const T* __restrict__ src,
                                    const int* __restrict__ map, int n_cols, int n_rows)
{
    const ptrdiff_t tid = static_cast<ptrdiff_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const ptrdiff_t r   = tid / n_cols;
    const int       c   = static_cast<int>(tid % n_cols);
    if (r >= n_rows) return;
    const ptrdiff_t dst_r = map ? map[r] : r;
    dst[dst_r * n_cols + c] = src[r * n_cols + c];
}

template <typename T>
inline void launch_scatter_rows(T* dst, const T* src, const int* map,
                                int n_cols, int n_rows, cudaStream_t cs)
{
    if (n_cols <= 0 || n_rows <= 0) return;
    constexpr int block = 256;
    const long long total = static_cast<long long>(n_cols) * n_rows;
    scatter_rows_kernel<T><<<static_cast<unsigned>((total + block - 1) / block), block, 0, cs>>>(
        dst, src, map, n_cols, n_rows);
}

// =============================================================================
// copy_rows_kernel / launch_copy_rows
//   dst[dst_rows[i] * n_cols + c] = src[src_rows[i] * n_cols + c]   for i in
//   [0, n): moves rows between two sessions' result buffers (the reactive-limit
//   outer loop's second pass into ContingencyAnalysisSession's).
// =============================================================================
template <typename T>
__global__ void copy_rows_kernel(T* __restrict__ dst, const T* __restrict__ src,
                                 const int* __restrict__ dst_rows,
                                 const int* __restrict__ src_rows, int n_cols, int n)
{
    const ptrdiff_t tid = static_cast<ptrdiff_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const ptrdiff_t i   = tid / n_cols;
    const int       c   = static_cast<int>(tid % n_cols);
    if (i >= n) return;
    dst[static_cast<ptrdiff_t>(dst_rows[i]) * n_cols + c] =
        src[static_cast<ptrdiff_t>(src_rows[i]) * n_cols + c];
}

template <typename T>
inline void launch_copy_rows(T* dst, const T* src, const int* dst_rows, const int* src_rows,
                             int n_cols, int n, cudaStream_t cs)
{
    if (n_cols <= 0 || n <= 0) return;
    constexpr int block = 256;
    const long long total = static_cast<long long>(n_cols) * n;
    copy_rows_kernel<T><<<static_cast<unsigned>((total + block - 1) / block), block, 0, cs>>>(
        dst, src, dst_rows, src_rows, n_cols, n);
}

// =============================================================================
// gather_cols_rows_kernel / launch_gather_cols_rows
//   dst[r * k + j] = src[map[r] * n_cols_src + cols[j]]: row gather (active-
//   slot order, map nullable = identity) combined with a column selection --
//   the device path of set_gen_v(), which keeps only the generators whose own
//   bus is Vm-fixed (see GenVOverride).
// =============================================================================
template <typename T>
__global__ void gather_cols_rows_kernel(T* __restrict__ dst, const T* __restrict__ src,
                                        const int* __restrict__ map,
                                        const int* __restrict__ cols,
                                        int n_cols_src, int k, int n_rows)
{
    const ptrdiff_t tid = static_cast<ptrdiff_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const ptrdiff_t r   = tid / k;
    const int       j   = static_cast<int>(tid % k);
    if (r >= n_rows) return;
    const ptrdiff_t src_r = map ? map[r] : r;
    dst[r * k + j] = src[src_r * n_cols_src + cols[j]];
}

template <typename T>
inline void launch_gather_cols_rows(T* dst, const T* src, const int* map, const int* cols,
                                    int n_cols_src, int k, int n_rows, cudaStream_t cs)
{
    if (k <= 0 || n_rows <= 0) return;
    constexpr int block = 256;
    const long long total = static_cast<long long>(k) * n_rows;
    gather_cols_rows_kernel<T><<<static_cast<unsigned>((total + block - 1) / block), block, 0, cs>>>(
        dst, src, map, cols, n_cols_src, k, n_rows);
}

#endif // ACPF_NR_KERNELS_CUH