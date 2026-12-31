// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#ifndef VIOLATION_KERNELS_CUH
#define VIOLATION_KERNELS_CUH

// =============================================================================
// contingency/violation_kernels.cuh
//
// check_limit_violations_kernel — the fused, on-device compute_limit_violations
// check. Invoked once per chunk, right after nr_mask_v_nan() (see
// BatchPfDriver::_solve_chunk), reading the chunk-local d_V_batch directly —
// never the full dense d_V_results/d_or_amps_results/d_ex_amps_results. Writes
// a bounded, per-contingency compact output (O(n_contingencies * K)) so the
// memory footprint and D->H transfer cost stay small regardless of batch size,
// mirroring lightsim2grid's opt-in compute_limit_violations flag but computed
// entirely on-device instead of as a per-element CPU loop.
// =============================================================================

#include "../dtypes.hpp"
#include "../cu_complex_utils.h"
#include "../acpf_nr_kernels.cuh"   // hvdc_flows_pu (shared with the NR loop)
#include "tripped_branch_table.hpp"
#include "limit_violation_types.hpp"   // N_*_VIOLATION_GROUPS

// threads per block of check_limit_violations_kernel (one block per row)
constexpr int VIOL_BLOCK = 256;

// -----------------------------------------------------------------------------
// check_limit_violations_kernel
//
// One BLOCK of VIOL_BLOCK threads PER CONTINGENCY (active slot): launch it
// with n_slots blocks; a block whose slot is not checked (d_slot_active = -1,
// most of them in a continuous round) returns at once. Each block owns output
// slice [out_c*3K, out_c*3K+3K) exclusively (out_c = original contingency
// index) and its slot's scratch, so blocks never share a write. Inside the
// block the threads split the branches and the buses, in four passes over
// them, each element evaluated by the same (non-inlined) function every time:
//   1. count: the per-type totals (block reduction);
//   2. select, for a type with more than K: the bits of its K-th largest
//      severity T, by an MSD radix select (8-bit digits, the three types at
//      once; 8 passes in FP64, 4 in FP32);
//   3. collect: the kept records (all of a type with at most K, else those
//      above T and the first ties at T in scan order -- tiles in element
//      order and a block scan inside each) to the scratch;
//   4. emit: each kept record straight to its rank in its type.
// So the records are the ones a sequential scan keeping the K most severe
// would keep (ties to the element scanned first), with no sorted insertion.
// One thread per contingency (the former layout) scanned every element
// serially, tens of ms per launch on a real grid even with a single
// contingency to check.
//
// Checks, in order, matching lightsim2grid's ContingencyAnalysis.cpp
// (check_bus_voltage_violations / check_current_violations) semantics and
// units exactly (kV for bus, kA for branch current). Current is checked
// BEFORE bus voltage -- thermal/current violations are generally first-order
// operational concerns, voltage second-order:
//
//   1. DIVERGENCE: if isnan(d_residuals[out_c]) || d_residuals[out_c] > tol,
//      write ONE record {element_type=GRID, element_id=-1, side=0,
//      violation_type=DIVERGENCE, value=residual, limit=tol} to slot 0, set
//      count=1, the three per-type totals to 0, and RETURN immediately -- V
//      is unreliable for a diverged system, do not run the bus/branch loops
//      on it. This kernel only ever runs for a contingency actually solved
//      this chunk, so both the NaN and the large-finite-residual case mean
//      the same thing here (solver ran, didn't converge) -- NOT_SIMULATED
//      (the OTHER new lightsim2grid code, for a contingency the pre-check
//      dropped before it ever reached this kernel) is written by the Python
//      session layer instead (get_violations(), off BatchPfDriver's
//      d_violation_count -1 sentinel), never by this kernel. Folding
//      DIVERGENCE into the same compact array costs nothing extra here
//      since the residual check is already needed as a precondition to
//      trusting V, and it lets a caller iterating get_violations() alone
//      see *why* a contingency has no useful data without a second round
//      trip to get_residuals(). Mirrors lightsim2grid's own
//      ViolationElementType::GRID / LimitViolationType::DIVERGENCE
//      (LimitViolation.hpp) exactly, though gpusim2grid additionally
//      populates value/limit with the actual residual/tol (lightsim2grid
//      itself leaves those NaN/unused for GRID entries).
//
//   2. Branch current, for each branch l in [0, n_branches):
//        skip if l appears in this active slot's tripped-branch list
//        (trip_table, indexed by the GLOBAL active-slot id c_start+local_c --
//        typically 0-4 entries, linear scan); a branch the row lists with its
//        own block (a strategy's transformer values / bus moves) takes that
//        block, its ends and its current bases instead of the shared ones.
//        I_or = yff_eff[l]*V[from] + yft_eff[l]*V[to];  ka_or = |I_or|*base_current_A[l]*0.001
//        I_ex = ytf_eff[l]*V[from] + ytt_eff[l]*V[to];  ka_ex = |I_ex|*base_current_ex_A[l]*0.001
//        (the /1000 converts gpusim2grid's existing Amps-basis
//        d_base_current_A / d_base_current_ex_A (origin / extremity bus
//        nominal voltage, see compute_branch_flows_kernel) into kA, matching
//        branch_limit_a1_ka/a2_ka's units; the bases themselves are
//        untouched, this kernel is the only place that rescales them.)
//        if !isnan(limit1[l]) && ka_or > limit1[l] -> CURRENT, side=1 (d_out_count_current++)
//        if !isnan(limit2[l]) && ka_ex > limit2[l] -> CURRENT, side=2 (d_out_count_current++)
//
//   3. Bus voltage, for each bus b in [0, n_bus):
//        vm_kv = |V[local_c*n_bus + b]| * d_bus_vn_kv[b]
//        (V already has masked buses set to NaN by nr_mask_v_nan, which ran
//        before this kernel launches in _solve_chunk -- NaN comparisons are
//        false in IEEE754, so masked buses are excluded with NO special
//        casing here.)
//        if !isnan(vmin[b]) && vm_kv < vmin[b]  -> LOW_VOLTAGE (d_out_count_low_voltage++)
//        else if !isnan(vmax[b]) && vm_kv > vmax[b] -> HIGH_VOLTAGE (d_out_count_high_voltage++)
//
// Records kept: for EACH violation type (CURRENT, LOW_VOLTAGE, HIGH_VOLTAGE)
// the K most severe, severity = |value/limit - 1| (relative, so a large bus
// or line does not outrank a small one by its size alone), sorted most
// severe first; ties keep scan order. Each type fills its own K-slot range of
// the row's slice while the row is scanned, and the kept records are then
// packed to the front of the slice in that type order (d_out_count of them).
// A type with more than K violations sets d_out_truncated[out_c] = 1. Every
// bus/branch is scanned whatever is already kept, so the three per-type
// totals (d_out_count_low_voltage/high_voltage/current) are always the TRUE,
// uncapped violation counts, independent of violation_capacity (K).
//
// element_id de-concatenation (lines-then-trafos -> lightsim2grid's own-type
// local id, per LimitViolation.hpp's documented convention):
//   element_type = (l < n_lines) ? LINE : TRAFO
//   element_id   = (l < n_lines) ? l    : l - n_lines
// n_lines is passed in as a plain int (branch ordering is a session-level
// invariant, not derivable from n_branches alone).
//
// Parameters
// ----------
// d_V              : [actual_batch*n_bus] complex, chunk-local, post mask-NaN
// d_residuals      : [n_contingencies] real, ORIGINAL-index space (already
//                    written earlier this chunk by compute_residuals_kernel)
// tol              : DIVERGENCE threshold (independent of tol_base)
// d_bus_vn_kv      : [n_bus] real, nominal per-bus kV
// d_bus_vmin_kv/d_bus_vmax_kv : [n_bus] real, kV, NaN = unconfigured
// d_branch_from/to : [n_branches] int, terminal bus indices
// d_yff_eff/yft_eff/ytf_eff/ytt_eff: [n_branches] complex, pi-model admittances
// d_base_current_A : [n_branches] real, Amps-basis, origin side (kernel /1000 for kA)
// d_base_current_ex_A : [n_branches] real, same, extremity side
// d_branch_limit_a1_ka/a2_ka : [n_branches] real, kA, NaN = unconfigured
// trip_table       : tripped-branch lookup table (and the rows' own blocks),
//                    indexed by GLOBAL active-slot id (c_start + local_c), or
//                    all-nullptr when the batch source never trips branches
//                    (e.g. injection sweep -- this kernel is never launched
//                    from that path, but the parameters stay generic)
// n_bus, n_branches, n_lines : dimensions
// c_start, actual_batch : this chunk's active-slot offset / size
// K                : violation_capacity, records kept per contingency AND
//                    per type (3K output slots per contingency)
// d_result_map     : [n_active] active-slot -> original-index map, or nullptr
//                    for identity (c_start + local_c directly)
// d_slot_active    : [actual_batch] the active row each batch slot holds, -1 =
//                    skip that slot (continuous batching: only the slots that
//                    leave this round are checked), or nullptr for the chunk's
//                    own c_start + local_c. Same meaning in the four physical
//                    checks below.
// d_out_*          : [n_contingencies * 3K] compact SoA output (see
//                    ContingencyAnalysisSession::get_violation_*())
// d_out_count      : [n_contingencies]; -1 = not simulated, else 0..3K
//                    (number of DETAIL records kept, at most K per type)
// d_out_truncated  : [n_contingencies]; 0/1 (a type had more than K)
// d_out_count_low_voltage/high_voltage/current : [n_contingencies]; -1 = not
//                    simulated, else the TRUE, UNCAPPED count of violations
//                    of that type (independent of K / violation_capacity --
//                    always accurate even when d_out_truncated is 1).
// -----------------------------------------------------------------------------
__global__ void check_limit_violations_kernel(
    const cudaComplexType* __restrict__ d_V,
    const cuda_real_type*  __restrict__ d_residuals,
    cuda_real_type          tol,
    cuda_real_type          rel_tol,
    const cuda_real_type*  __restrict__ d_bus_vn_kv,
    const cuda_real_type*  __restrict__ d_bus_vmin_kv,
    const cuda_real_type*  __restrict__ d_bus_vmax_kv,
    const int*             __restrict__ d_branch_from,
    const int*             __restrict__ d_branch_to,
    const cudaComplexType* __restrict__ d_yff_eff,
    const cudaComplexType* __restrict__ d_yft_eff,
    const cudaComplexType* __restrict__ d_ytf_eff,
    const cudaComplexType* __restrict__ d_ytt_eff,
    const cuda_real_type*  __restrict__ d_base_current_A,
    const cuda_real_type*  __restrict__ d_base_current_ex_A,
    const cuda_real_type*  __restrict__ d_branch_limit_a1_ka,
    const cuda_real_type*  __restrict__ d_branch_limit_a2_ka,
    TrippedBranchTable     trip_table,
    int n_bus, int n_branches, int n_lines,
    int c_start, int actual_batch, int K,
    const int* __restrict__ d_result_map,
    const int* __restrict__ d_slot_active,
          int*             __restrict__ d_out_element_type,
          int*             __restrict__ d_out_element_id,
          int*             __restrict__ d_out_side,
          int*             __restrict__ d_out_type,
          cuda_real_type*  __restrict__ d_out_value,
          cuda_real_type*  __restrict__ d_out_limit,
          int*             __restrict__ d_out_count,
          int*             __restrict__ d_out_truncated,
          int*             __restrict__ d_out_count_low_voltage,
          int*             __restrict__ d_out_count_high_voltage,
          int*             __restrict__ d_out_count_current,
    // [3 * actual_batch * 3K] real and [actual_batch * 3K] int scratch: the
    // collected records (severity, value, limit; scan key) of each slot
    cuda_real_type*  __restrict__ d_scratch_real,
    int*             __restrict__ d_scratch_key,
    // BranchControl (outer loops): per branch, the transformer entry of a branch whose pi
    // block the slot holds itself (-1, or null: the shared *_eff), and the slots' blocks
    // ([batch * n_bc * 4], BcSlots::applied)
    const int*             __restrict__ d_branch_bc = nullptr,
    const cudaComplexType* __restrict__ d_bc_applied = nullptr,
    int n_bc = 0,
    // a multi-grid batch (multi_grid/): each slot's grid (null: one grid), and the strides of the
    // per-grid bus arrays (vn / vmin / vmax) and branch arrays (ends, blocks, bases, limits)
    const int*             __restrict__ d_slot_snap = nullptr,
    long long snap_bus_stride = 0,
    long long snap_branch_stride = 0);

// -----------------------------------------------------------------------------
// max_loading_rows_kernel -- per solved row, the highest |I| / limit over the branches and their
// two sides and the branch reaching it, reduced on the device from the rows' converged V
// (d_V_results, by original row) without storing their flows: one block of VIOL_BLOCK threads per
// ACTIVE row (grid n_active). The currents are check_limit_violations_kernel's (the same helper:
// tripped-branch table, the rows' own blocks; a multi-grid batch's per-snapshot tables at
// snap_branch_stride, d_snap_of_active). Limits in kA, [n_snap x n_branches], NaN / <= 0 ignored;
// d_branch_id the branch id reported (and ranking ties: the lowest), -1 a branch to skip (null:
// the index). Writes d_rho / d_branch at the row's original index (NaN / -1: no limited branch).
// -----------------------------------------------------------------------------
__global__ void max_loading_rows_kernel(
    const cudaComplexType* __restrict__ d_V_results,
    const int*             __restrict__ d_active_to_orig,
    const int*             __restrict__ d_snap_of_active,
    int n_active,
    const int*             __restrict__ d_branch_from,
    const int*             __restrict__ d_branch_to,
    const cudaComplexType* __restrict__ d_yff_eff,
    const cudaComplexType* __restrict__ d_yft_eff,
    const cudaComplexType* __restrict__ d_ytf_eff,
    const cudaComplexType* __restrict__ d_ytt_eff,
    const cuda_real_type*  __restrict__ d_base_current_A,
    const cuda_real_type*  __restrict__ d_base_current_ex_A,
    const double*          __restrict__ d_lim1_ka,
    const double*          __restrict__ d_lim2_ka,
    const int*             __restrict__ d_branch_id,
    TrippedBranchTable     trip_table,
    int n_bus, int n_branches,
    long long snap_branch_stride,
          double*          __restrict__ d_rho,
          int*             __restrict__ d_branch);

// -----------------------------------------------------------------------------
// check_bus_q_violations_kernel  (compute_physical_violations, lightsim2grid
// PR #206 parity -- see BusQCheck.hpp there and bus_q_check_data.hpp here)
//
// One thread PER active slot (not a block, unlike
// check_limit_violations_kernel above), no atomics: records land in this row's exclusive
// slice [out_c*2K, out_c*2K+2K), LOW_Q ones then HIGH_Q ones, each type
// holding its K largest |value - limit| (MVAr), most severe first; ties keep
// PLAN order (the order build_bus_q_plan lists the buses, ascending grid bus
// id), so the output is deterministic.
//
// For each checked bus k (solver id b = d_bus_solver[k]):
//
//   what the machines holding b had to produce (MVAr):
//       q_bus = ( imag( V_b . conj( sum_j Y_bj V_j ) ) - imag(Sbus_b) ) . sn_mva
//   i.e. the RAW reactive residual of the converged state. This is exactly
//   lightsim2grid's `imag(mis_bus) + sum Q_c`: its mis_bus is the raw residual
//   with each VoltageControl controller's -i.Q_c folded in, and the check adds
//   the Q_c back. Nothing else touches the imaginary part of the residual (the
//   distributed slack and the HVDC droop act on P rows only), and a regulating
//   machine's Q is never in Sbus -- so the raw residual IS its output, whether
//   it pins its own bus (classical PV) or belongs to a bordered control group.
//   A NaN neighbour voltage (a bus this row masked) counts as 0, exactly like
//   gen_v_adjoint_kernel: its coupling entries were patched out of Ybus by the
//   islanding trip, so the value is immaterial, but 0 * NaN would poison the
//   sum. A checked bus whose OWN V is NaN (masked) is skipped.
//
//   what they can produce, THIS row (MVAr):
//       q_min = sum over LIVE generators of gen_qmin + qmin_fixed
//             + bmin_sum . |V_b|^2 . sn_mva          (idem q_max)
//   a generator is live unless d_gen_off[out_c * n_gen + gen_id] (a
//   ScenarioSweep generator contingency; nullptr = none). nb_live == 0 (every
//   generator off, no station / storage unit / SVC) => the bus is an ordinary PQ bus in this
//   row and is not checked (the residual there is nobody's output).
//
//   d_row_skip[out_c * skip_stride + kk] != 0 (nullptr = none) leaves entry kk
//   unchecked on that row: a bus the reactive-limit outer loop switched to PQ
//   at its limit there (ContingencyAnalysisGPU's second pass), or an entry the
//   pass added for a machine that row did not release.
//
//   violation:  q_bus < q_min - tol_mvar  -> LOW_Q  (value q_bus, limit q_min)
//         else  q_bus > q_max + tol_mvar  -> HIGH_Q (value q_bus, limit q_max)
//   a non-finite limit disables that side; a non-finite q_bus skips the bus.
//
// Row gate: when d_residuals != nullptr and the row's residual is NaN or
// exceeds residual_tol, the row gets count = 0 and NOTHING else -- upstream
// reports an EMPTY entry for a non-converged row (never a DIVERGENCE record,
// which stays in get_violations()). d_residuals == nullptr disables the gate
// (the base-case "n" report, gated by the caller on the base solve's own
// convergence flag).
//
// Sbus indexing follows fill_FQ_kernel: d_Sbus[local_c * sbus_stride + b],
// stride 0 for a source whose Sbus is shared (ContingencyBatch), n_bus for a
// per-slot dense row (InjectionBatch / ScenarioSweepBatch). Launched even when
// n_check == 0 so every simulated row gets count 0 (distinct from the -1
// "never simulated" sentinel seeded by BatchPfDriver::set_bus_q_check).
//
// Capacity: a type with more than K violations sets d_out_truncated[out_c]
// = 1, its least severe records dropped (upstream has no cap; ours is
// physical_violation_capacity, per type).
// -----------------------------------------------------------------------------
__global__ void check_bus_q_violations_kernel(
    const cudaComplexType* __restrict__ d_V,            // [actual_batch × n_bus], slot order, post mask-NaN
    const cudaComplexType* __restrict__ d_Yvals,        // [actual_batch × nnz_Y], slot order, patched
    const int*             __restrict__ d_Y_outer,      // [n_bus + 1] shared skeleton
    const int*             __restrict__ d_Y_inner,      // [nnz_Y]
    const cudaComplexType* __restrict__ d_Sbus,         // see sbus_stride
    int                                 sbus_stride,
    const cuda_real_type*  __restrict__ d_residuals,    // [n_rows] ORIGINAL order, or nullptr
    cuda_real_type                      residual_tol,
    int                                 n_check,
    const int*             __restrict__ d_bus_solver,
    const cuda_real_type*  __restrict__ d_qmin_fixed,
    const cuda_real_type*  __restrict__ d_qmax_fixed,
    const int*             __restrict__ d_n_fixed,
    const cuda_real_type*  __restrict__ d_bmin_sum,
    const cuda_real_type*  __restrict__ d_bmax_sum,
    const int*             __restrict__ d_gen_start,
    const int*             __restrict__ d_gen_id,
    const cuda_real_type*  __restrict__ d_gen_qmin,
    const cuda_real_type*  __restrict__ d_gen_qmax,
    const unsigned char*   __restrict__ d_gen_off,      // [n_rows × n_gen] ORIGINAL order, or nullptr
    int                                 n_gen,
    const unsigned char*   __restrict__ d_row_skip,     // [n_rows × skip_stride] ORIGINAL order, or nullptr
    int                                 skip_stride,
    cuda_real_type                      sn_mva,
    cuda_real_type                      tol_mvar,
    int n_bus, int nnz_Y,
    int c_start, int actual_batch, int K,
    const int* __restrict__ d_result_map,
    const int* __restrict__ d_slot_active,
          int*             __restrict__ d_out_bus_id,
          int*             __restrict__ d_out_type,
          cuda_real_type*  __restrict__ d_out_value,
          cuda_real_type*  __restrict__ d_out_limit,
          int*             __restrict__ d_out_count,
          int*             __restrict__ d_out_truncated);

// -----------------------------------------------------------------------------
// check_hvdc_p_violations_kernel  (compute_physical_violations)
//
// OpenLoadFlow's HvdcAcEmulationLimits outer loop, first pass, as a post-solve
// detection: a droop ("AC emulation") HVDC line in LINEAR regime (status == 0)
// whose theta-driven flow leaves the AC bus above pmax in the direction it
// flows would be saturated by that loop (and the row re-solved with the flow
// pinned at pmax). Nothing is enforced here; it only reports.
//
// One thread per active slot, looping over the n_hvdc droop lines of the
// session (shared single-system arrays, see AcPfNrState). Per line e:
//     raw = p0 + k . (theta1 - theta2)                 (pu)
//     (p1, p2) = hvdc_flows_pu(status=0, raw, ...)     the flows LEAVING the AC
//                                                      buses into the hvdc
//     raw >= 0 and p1 > pmax12 + tol_pu -> side 1 (saturates 1->2), value p1, limit pmax12
//     raw <  0 and p2 > pmax21 + tol_pu -> side 2 (saturates 2->1), value p2, limit pmax21
// value / limit are reported in MW (x sn_mva); element_id is the GRID hvdc id
// (d_hvdc_id); element_type HVDC. A saturated line (status != 0) is pinned at
// pmax by construction and is not checked; a line with a NaN end voltage
// (masked) is skipped. One type, so the row's slice is [out_c*K, out_c*K+K):
// the K largest |value - limit| (MW), either side, most severe first. Same
// row gate / result map / capacity / sentinel conventions as
// check_bus_q_violations_kernel above.
//
// The n_frz lines an outer loop froze at their AC-emulation limit (droop off, see
// LedgerData::hvdc_frz_*) are checked for the other half of that loop, in a second
// group: raw = p0 + k . (theta1 - theta2) (as lightsim2grid's HvdcPCheck.hpp, no
// losses), and raw in the frozen direction below the limit by more than tol_pu ->
// HVDC_AC_EMULATION_RELEASE, side the frozen direction. d_out_type says which.
// -----------------------------------------------------------------------------
__global__ void check_hvdc_p_violations_kernel(
    const cudaComplexType* __restrict__ d_V,            // [actual_batch × n_bus], slot order
    const cuda_real_type*  __restrict__ d_residuals,    // [n_rows] ORIGINAL order, or nullptr
    cuda_real_type                      residual_tol,
    int                                 n_hvdc,
    const int*             __restrict__ d_bus1,
    const int*             __restrict__ d_bus2,
    const int*             __restrict__ d_status,
    const cuda_real_type*  __restrict__ d_p0,
    const cuda_real_type*  __restrict__ d_k,
    const cuda_real_type*  __restrict__ d_lf1,
    const cuda_real_type*  __restrict__ d_lf2,
    const cuda_real_type*  __restrict__ d_r,
    const cuda_real_type*  __restrict__ d_pmax12,
    const cuda_real_type*  __restrict__ d_pmax21,
    const int*             __restrict__ d_hvdc_id,
    int                                 n_frz,
    const int*             __restrict__ d_frz_bus1,
    const int*             __restrict__ d_frz_bus2,
    const int*             __restrict__ d_frz_dir,
    const int*             __restrict__ d_frz_id,
    const cuda_real_type*  __restrict__ d_frz_p0,
    const cuda_real_type*  __restrict__ d_frz_k,
    const cuda_real_type*  __restrict__ d_frz_limit,
    cuda_real_type                      sn_mva,
    cuda_real_type                      tol_pu,
    int n_bus,
    int c_start, int actual_batch, int K,
    const int* __restrict__ d_result_map,
    const int* __restrict__ d_slot_active,
          int*             __restrict__ d_out_hvdc_id,
          int*             __restrict__ d_out_side,
          int*             __restrict__ d_out_type,
          cuda_real_type*  __restrict__ d_out_value,
          cuda_real_type*  __restrict__ d_out_limit,
          int*             __restrict__ d_out_count,
          int*             __restrict__ d_out_truncated);

// -----------------------------------------------------------------------------
// check_gen_pv_release_violations_kernel  (compute_physical_violations,
// lightsim2grid's GenPvReleaseCheck.hpp parity, PR #216)
//
// The PQ -> PV direction of OpenLoadFlow's ReactiveLimits loop, as a post-solve
// detection: for every PQ generator of the plan (gen_pv_release_check_data.hpp,
// flagged by the caller as pinned at a reactive limit), with Vm = |V| of the
// bus it would regulate and `target` this row's own target (d_targets[out_c *
// target_stride + k] when non-NaN, the plan's base target otherwise):
//     at min_q and Vm < target - tol_vm_pu -> LOW_VOLTAGE_AT_MIN_Q  (9)
//     at max_q and Vm > target + tol_vm_pu -> HIGH_VOLTAGE_AT_MAX_Q (10)
// value Vm and limit target, both x vn_kv (kV); element_id the generator id.
// Skipped: a machine whose regulated bus OR own bus is masked (NaN V -- a
// stranded machine releases nothing, like a disconnected one) and a generator
// the row disconnects (d_gen_off, ORIGINAL row order, nullptr = none).
// An entry whose d_el_type is SVC (7; nullptr = every entry a generator) is an
// SVC, never masked by d_gen_off nor moved by d_targets: an SVC frozen at a
// reactive limit (the generators' test, reported as LOW_VOLTAGE_AT_MIN_Q /
// HIGH_VOLTAGE_AT_MAX_Q), or, when d_standby says so (nullptr = none), an idle
// standby SVC (lightsim2grid's SvcStandbyCheck.hpp): the same test against its
// low (at_min) / high threshold, reported as LOW_VOLTAGE_SVC_STANDBY (11) /
// HIGH_VOLTAGE_SVC_STANDBY (12). d_out_el_type says which element each record
// is on (5 GENERATOR / 7 SVC / 4 HVDC), d_out_gen_id its id and d_out_side its
// side (the station's end for an HVDC one, 0 otherwise). An HVDC entry (a VSC
// station frozen at a reactive limit) runs the generators' test, never masked
// by d_gen_off nor moved by d_targets. A GENERATOR entry whose d_standby is 2
// is a generator holding a remote bus (lightsim2grid's
// RemoteVoltageControlCheck.hpp): its own bus -- d_reg_bus for that entry, the
// remote one in d_gen_bus only for its mask -- against the low (at_min) / high
// realistic bound, masked by d_gen_off but never moved by d_targets, reported
// as LOW_VOLTAGE_REMOTE_CONTROL (13) / HIGH_VOLTAGE_REMOTE_CONTROL (14).
// d_row_skip[out_c * skip_stride + k] != 0 (nullptr = none) leaves entry k
// unchecked on that row (a machine the reactive-limit outer loop released
// there, or an entry the pass added for a bus it did not switch). Six groups
// (LOW_VOLTAGE_AT_MIN_Q, HIGH_VOLTAGE_AT_MAX_Q, LOW_VOLTAGE_SVC_STANDBY,
// HIGH_VOLTAGE_SVC_STANDBY, LOW_VOLTAGE_REMOTE_CONTROL,
// HIGH_VOLTAGE_REMOTE_CONTROL), each keeping the K largest |value / limit - 1|
// (a relative measure, like every voltage check), most severe first. Same row gate / result map / capacity / sentinel
// conventions as check_bus_q_violations_kernel above.
// -----------------------------------------------------------------------------
__global__ void check_gen_pv_release_violations_kernel(
    const cudaComplexType* __restrict__ d_V,            // [actual_batch × n_bus], slot order
    const cuda_real_type*  __restrict__ d_residuals,    // [n_rows] ORIGINAL order, or nullptr
    cuda_real_type                      residual_tol,
    int                                 n_entries,
    const int*             __restrict__ d_gen_id,
    const int*             __restrict__ d_reg_bus,
    const int*             __restrict__ d_gen_bus,
    const int*             __restrict__ d_at_min,
    const cuda_real_type*  __restrict__ d_target_base,
    const cuda_real_type*  __restrict__ d_vn_kv,
    const int*             __restrict__ d_el_type,      // [n_entries] 5 / 7, or nullptr = all generators
    const int*             __restrict__ d_standby,      // [n_entries] CHECK_* code (1 standby SVC, 2 remote control), or nullptr = all releases
    const int*             __restrict__ d_side,         // [n_entries] 1 / 2 for an HVDC entry, or nullptr = all 0
    const unsigned char*   __restrict__ d_gen_off,      // [n_rows × n_gen] ORIGINAL order, or nullptr
    int                                 n_gen,
    const cuda_real_type*  __restrict__ d_targets,      // [n_rows × target_stride] ORIGINAL order, or nullptr
    int                                 target_stride,
    const unsigned char*   __restrict__ d_row_skip,     // [n_rows × skip_stride] ORIGINAL order, or nullptr
    int                                 skip_stride,
    cuda_real_type                      tol_vm_pu,
    int n_bus,
    int c_start, int actual_batch, int K,
    const int* __restrict__ d_result_map,
    const int* __restrict__ d_slot_active,
          int*             __restrict__ d_out_gen_id,
          int*             __restrict__ d_out_type,
          int*             __restrict__ d_out_el_type,
          int*             __restrict__ d_out_side,
          cuda_real_type*  __restrict__ d_out_value,
          cuda_real_type*  __restrict__ d_out_limit,
          int*             __restrict__ d_out_count,
          int*             __restrict__ d_out_truncated);

// -----------------------------------------------------------------------------
// check_gen_p_violations_kernel  (compute_physical_violations, lightsim2grid's
// GenPCheck.hpp parity -- generators AND storage units)
//
// One thread per row, like the two above. For every machine of the plan
// (gen_p_check_data.hpp) that the row leaves participating -- its bus not
// masked, and not a generator the row disconnected (d_gen_off, ORIGINAL row
// order, nullptr = none) -- its converged active power is
//
//   p = target + node_mismatch(bus) * sn_mva * w / bus_raw_w
//
// with `target` this row's own set-point (d_targets[out_c * target_stride + k],
// NaN = the plan's base one; nullptr = base for every row), `w` the machine's
// raw participation factor, `bus_raw_w` the sum of the factors of the LIVE
// participants standing on its bus (upstream's `w_norm(bus) * total_raw_w`)
// and node_mismatch the raw active residual real(V . conj(Ybus . V) - Sbus)
// plus the angle-droop hvdc flows leaving the bus (see gen_p_check_data.hpp).
// A unit the row's redistribute_slack pre-pass saturated (d_no_share_gen /
// d_no_share_sto, per container id, ORIGINAL row order, nullptr = none) sits
// at its (clamped) target and takes no share: it is left out of bus_raw_w and
// gets no share itself (upstream's takes_no_share). A row whose live sharing
// participants sum to (nearly) nothing checks every unit at its target
// (upstream's anything_shared). Records: element_type 5 /
// 6, element_id the container id, type HIGH_P (7) above max_p + tol, LOW_P
// (8) below min_p - tol, value / limit in MW, generator convention. Same row
// gate, output layout (LOW_P then HIGH_P, K largest |value - limit| each,
// generators and storage units ranked together), capacity and result-map
// conventions as check_bus_q_violations_kernel.
// -----------------------------------------------------------------------------
__global__ void check_gen_p_violations_kernel(
    const cudaComplexType* __restrict__ d_V,
    const cudaComplexType* __restrict__ d_Yvals,
    const int*             __restrict__ d_Y_outer,
    const int*             __restrict__ d_Y_inner,
    const cudaComplexType* __restrict__ d_Sbus,
    int                                 sbus_stride,
    const cuda_real_type*  __restrict__ d_residuals,
    cuda_real_type                      residual_tol,
    int                                 n_hvdc,
    const int*             __restrict__ d_hvdc_bus1,
    const int*             __restrict__ d_hvdc_bus2,
    const int*             __restrict__ d_hvdc_status,
    const cuda_real_type*  __restrict__ d_hvdc_p0,
    const cuda_real_type*  __restrict__ d_hvdc_k,
    const cuda_real_type*  __restrict__ d_hvdc_lf1,
    const cuda_real_type*  __restrict__ d_hvdc_lf2,
    const cuda_real_type*  __restrict__ d_hvdc_r,
    const cuda_real_type*  __restrict__ d_hvdc_pmax12,
    const cuda_real_type*  __restrict__ d_hvdc_pmax21,
    int                                 n_entries,
    const int*             __restrict__ d_el_type,
    const int*             __restrict__ d_el_id,
    const int*             __restrict__ d_bus_solver,
    const int*             __restrict__ d_bus_slot,
    const cuda_real_type*  __restrict__ d_weight,
    const cuda_real_type*  __restrict__ d_min_p,
    const cuda_real_type*  __restrict__ d_max_p,
    const cuda_real_type*  __restrict__ d_target_base,
    int                                 n_part_bus,
    const int*             __restrict__ d_part_bus,
    const int*             __restrict__ d_part_start,
    const int*             __restrict__ d_part_el_type,
    const int*             __restrict__ d_part_el_id,
    const cuda_real_type*  __restrict__ d_part_weight,
    const unsigned char*   __restrict__ d_gen_off,
    int                                 n_gen,
    const cuda_real_type*  __restrict__ d_targets,
    int                                 target_stride,
    const unsigned char*   __restrict__ d_no_share_gen,   // [n_rows × n_ns_gen] ORIGINAL order, or nullptr
    int                                 n_ns_gen,
    const unsigned char*   __restrict__ d_no_share_sto,   // [n_rows × n_ns_sto] ORIGINAL order, or nullptr
    int                                 n_ns_sto,
    const int*             __restrict__ d_rw_gen_col,      // [n_rw_gen] column of each generator in d_rw_gen, -1 none; or nullptr
    int                                 n_rw_gen,
    const cuda_real_type*  __restrict__ d_rw_gen,          // [n_rows x rw_gen_stride] ORIGINAL order: a row's own raw weights (NaN: the plan's)
    int                                 rw_gen_stride,
    const int*             __restrict__ d_rw_sto_col,
    int                                 n_rw_sto,
    const cuda_real_type*  __restrict__ d_rw_sto,
    int                                 rw_sto_stride,
    cuda_real_type                      sn_mva,
    cuda_real_type                      tol_mw,
    int n_bus, int nnz_Y,
    int c_start, int actual_batch, int K,
    const int* __restrict__ d_result_map,
    const int* __restrict__ d_slot_active,
          int*             __restrict__ d_out_element_type,
          int*             __restrict__ d_out_element_id,
          int*             __restrict__ d_out_type,
          cuda_real_type*  __restrict__ d_out_value,
          cuda_real_type*  __restrict__ d_out_limit,
          int*             __restrict__ d_out_count,
          int*             __restrict__ d_out_truncated);

#endif  // VIOLATION_KERNELS_CUH
