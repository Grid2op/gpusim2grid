// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// =============================================================================
// acpf_nr_state.cuh  —  Stateful GPU Newton-Raphson AC power flow
// =============================================================================
//
// Motivation
// ----------
// The original acpf_nr_gpu() function bundled setup, NR convergence, and
// teardown in one monolithic call.  Contingency analysis needs to:
//
//   (a) reuse the cuDSS symbolic factorisation (ANALYSIS paid once)
//   (b) reset d_V to the base-case solution for each contingency
//   (c) access the J sparsity skeleton and scatter maps directly
//
// AcPfNrState separates these concerns:
//
//   • Construction   = Phase 0: CPU setup + device upload + ANALYSIS + NR
//   • After ctor     = all GPU buffers valid, cuDSS context alive
//   • d_V_base       = converged base-case voltages (FP32 complex)
//   • d_J_values_base= converged base-case J values  (FP32 real)
//   • dss*           = live cuDSS context (ANALYSIS already done)
//
// The public acpf_nr_gpu() free function becomes a thin wrapper that
// constructs an AcPfNrState, copies V_out back to host, and returns timings.
//
// Thread safety: NOT thread-safe.  One instance per CUDA stream / call site.
//
// Member declaration order
// ------------------------
// Members are destroyed in reverse declaration order.  CuSpMV and CudssContext
// hold handles bound to the stream, so CudaStream cs must be declared FIRST
// so that it is destroyed LAST and outlives every handle bound to it.
//
// =============================================================================

#ifndef ACPF_NR_STATE_CUH
#define ACPF_NR_STATE_CUH

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include <chrono>
#include <map>
#include <memory>

#include "dtypes.hpp"
#include "cuda_utils.h"       // CudaStream, CudssContext, CudssDescriptor,
                               // CuSpMV, CudaTimer
#include "cu_complex_utils.h" // cudaComplexType, CudaFunHelper, CUDA_C_TYPE …
#include "timing_utils.hpp"   // AcPfTimings, TimingEntry
#include "outer/branch_control_kernels.cuh"  // BcStatic, BcSlots
#include "reordering_alg.hpp"

struct LedgerData;            // ledger_data.hpp (host); optional augmented-J input

// =============================================================================
// AcPfNrState
// =============================================================================
// CtlGroups' device storage (outer/branch_control_kernels.cuh), built from a ledger's groups
// (their regulated bus, its Vm column, target, members and rows) against the J skeleton
struct CtlGroupsDevice {
    int n_grp = 0;
    thrust::device_vector<int> start, member, row, jvm, jstart, jcol, bus;
    thrust::device_vector<cuda_real_type> target;
    CtlGroups view() const {
        CtlGroups g;
        g.n_grp = n_grp;
        g.start = thrust::raw_pointer_cast(start.data());
        g.member = thrust::raw_pointer_cast(member.data());
        g.row = thrust::raw_pointer_cast(row.data());
        g.jvm = thrust::raw_pointer_cast(jvm.data());
        g.jstart = thrust::raw_pointer_cast(jstart.data());
        g.jcol = thrust::raw_pointer_cast(jcol.data());
        g.bus = thrust::raw_pointer_cast(bus.data());
        g.target = thrust::raw_pointer_cast(target.data());
        return g;
    }
};

struct AcPfNrState {

    // -------------------------------------------------------------------------
    // Constructor clock — MUST stay the first declared member.
    //
    // Members are constructed in declaration order, so this stamps the wall
    // clock before `cs` below issues cudaStreamCreate(). In a fresh process
    // that is typically the first CUDA driver call, and it lazily creates the
    // CUDA context: tens of milliseconds, entirely outside the constructor
    // body and therefore invisible to any timer started there. Charging it to
    // t_context_init_ms (see the ctor) is what keeps it from silently
    // inflating the base-case solve time a caller reads afterwards.
    // -------------------------------------------------------------------------
    struct CtorClock {
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    };
    CtorClock ctor_clock_;

    // -------------------------------------------------------------------------
    // CUDA stream
    //   All cuSPARSE SpMV, cuDSS phases, Thrust reductions, and custom CUDA
    //   kernels are enqueued on cs.
    //
    //   IMPORTANT — declared FIRST: C++ destroys members in reverse declaration
    //   order, so cs is destroyed LAST, after spmv and dss whose handles are
    //   bound to it.  A stream must not be destroyed before the handles using it.
    // -------------------------------------------------------------------------
    CudaStream cs;

    // -------------------------------------------------------------------------
    // Device ordinal recorded unconditionally after cudaSetDevice in ctor.
    // -------------------------------------------------------------------------
    int device_id_ = 0;

    // -------------------------------------------------------------------------
    // cuDSS CUDSS_CONFIG_REORDERING_ALG choice, set once at construction and
    // applied to BOTH dss (forward J, in the ctor) and dss_T (transpose Jᵀ,
    // in ensure_JT()) -- they are independent CudssContexts, each running
    // its own CUDSS_PHASE_ANALYSIS, so neither inherits the other's setting.
    // -------------------------------------------------------------------------
    ReorderingAlg reordering_alg_ = ReorderingAlg::Default;

    // -------------------------------------------------------------------------
    // cuDSS CUDSS_CONFIG_MATCHING_ALG choice; same treatment as reordering_alg_
    // above (applied to both dss and dss_T, set once at construction).
    // -------------------------------------------------------------------------
    MatchingAlg matching_alg_ = MatchingAlg::None;

    // -------------------------------------------------------------------------
    // cuDSS CUDSS_CONFIG_PIVOT_EPSILON_ALG choice; same treatment as
    // reordering_alg_/matching_alg_ above (applied to both dss and dss_T, set
    // once at construction).
    // -------------------------------------------------------------------------
    PivotEpsilonAlg pivot_epsilon_alg_ = PivotEpsilonAlg::Default;
    // CUDSS_CONFIG_IR_N_STEPS, same treatment (read at SOLVE)
    int ir_n_steps_ = 0;

    // -------------------------------------------------------------------------
    // debug_base_case_: opt-in diagnostic (presolved_v path only). When true,
    // always derive MultiSlack slack_absorbed / VoltageControl vc_q via the
    // one-shot cuDSS solve, even when lightsim2grid's own converged ground
    // truth (LedgerData::has_ext_state_ground_truth) is available -- e.g. to
    // cross-validate the GPU's own Newton-derived state against ground truth,
    // or to keep testing cuDSS config choices in isolation. Default false
    // (prefer ground truth whenever available).
    //
    // base_case_only_: true only for ContingencyAnalysisSession's/
    // InjectionSweepSession's internal base_state_ (set via their own
    // constructors) -- never for AcPfNrSession, which IS the production
    // solver and must always keep a valid cuDSS context alive for its own
    // resolve()/solve_JT(). When true AND the presolved_v ground-truth path
    // applies (no debug override, extension state available from the
    // ledger), this instance skips its cuDSS context (handle/config/data/
    // ANALYSIS/FACTORIZATION) entirely -- see need_cudss in acpf_nr.cu.
    // -------------------------------------------------------------------------
    bool debug_base_case_ = false;
    bool base_case_only_  = false;

    // -------------------------------------------------------------------------
    // Scalar dimensions  (CPU-side, set in constructor, never modified)
    // -------------------------------------------------------------------------
    int n_bus  = 0;
    int n_pv   = 0;
    int n_pq   = 0;
    int n_pvpq = 0;
    int dim_J  = 0;   // n_pvpq + n_pq
    int nnz_Y  = 0;
    int nnz_J  = 0;

    // -------------------------------------------------------------------------
    // Bus-index vectors (device)
    // -------------------------------------------------------------------------
    thrust::device_vector<int> d_pvpq;   // sorted pvpq bus indices
    thrust::device_vector<int> d_pq;     // pq bus indices

    // -------------------------------------------------------------------------
    // NRLedger pair lists (device) — define the augmented Jacobian layout.
    //   Each (bus, row/col) pair: which solver bus owns the equation/unknown and
    //   its J row/column. Built once (trivial ledger from pv/pq for a feature-free
    //   grid; the augmented ledger from lightsim2grid once extensions are active)
    //   and shared, single-system, across every batch slot — exactly like the
    //   scatter maps. Counts n_p/n_q/n_theta/n_vm may exceed n_pvpq/n_pq when an
    //   extension adds rows/columns.
    // -------------------------------------------------------------------------
    int n_p = 0, n_q = 0, n_theta = 0, n_vm = 0;
    thrust::device_vector<int> d_p_buses,     d_p_rows;      // P equations
    thrust::device_vector<int> d_q_buses,     d_q_rows;      // Q equations
    thrust::device_vector<int> d_theta_buses, d_theta_cols;  // theta unknowns
    thrust::device_vector<int> d_vm_buses,    d_vm_cols;     // vm unknowns
    // Per-bus P / Q row (-1: none; the last pair when a bus owns two), [n_bus]:
    // h_p_row_of_bus / h_q_row_of_bus on the device. The batched
    // spmv_fill_F_kernel reads them only when no bus owns two P rows or two Q
    // rows (fused_F_ok); the batched adjoint's gen_v term always.
    thrust::device_vector<int> d_p_row_of_bus, d_q_row_of_bus;
    // [n_bus] the buses by Ybus row length: the fused kernel's thread order.
    thrust::device_vector<int> d_bus_order;
    // h_theta_col_of_bus / h_vm_col_of_bus on the device, for the batch's fused V update (one pass over V,
    // update_V_fused_kernel): only when no bus appears twice in the theta or Vm list (fused_V_ok), which
    // the two list kernels already need (they would race on the bus' V)
    bool fused_V_ok = false;
    thrust::device_vector<int> d_theta_col_of_bus, d_vm_col_of_bus;
    bool fused_F_ok = false;

    // -------------------------------------------------------------------------
    // Host-side masking tables (handle_disconnected_grid). Built once in the
    // ctor from the ledger pair lists + the J skeleton. All size n_bus, -1 when
    // the bus owns no such row/col.
    //   h_theta_col_of_bus : angle column of each bus (-1 ⇒ angle reference)
    //   h_vm_col_of_bus : the bus' Vm (voltage magnitude) unknown column
    //   h_p_row_of_bus / h_q_row_of_bus : the bus' P / Q equation rows
    //   h_p_diag_pos / h_q_diag_pos : nnz index of the (p_row, theta_col) /
    //                                 (q_row, vm_col) diagonal in the J skeleton,
    //                                 used to write the identity entry when the
    //                                 bus is masked out (largest-component solve).
    //
    // Also exposed to Python (AcPfNrSession accessors) so the differentiable
    // adjoint path can project/scatter gradients bus-by-bus instead of
    // assuming the trivial bare-system pvpq/pq positional layout.
    // -------------------------------------------------------------------------
    std::vector<int> h_theta_col_of_bus, h_vm_col_of_bus;
    std::vector<int> h_p_row_of_bus, h_q_row_of_bus;
    std::vector<int> h_p_diag_pos,   h_q_diag_pos;

    // Host copies for the batch sessions' MaskConfig / per-row slack weights:
    //   h_slack_bus / h_slack_w       : per slack index k (same order as
    //                                   d_slack_prow / d_slack_w), the bus and
    //                                   its base weight
    //   h_vc_vrow                     : per VC group, the bordered voltage row
    //   h_vc_vrow_qcol_pos            : per group, nnz pos of (v_row, q_col of
    //                                   its first controller), -1 if the
    //                                   ledger reserved no such slot
    //   h_vc_vrow_vmcol_pos           : per group, nnz pos of (v_row,
    //                                   vm_col(reg_bus)), -1 if absent
    //   h_vc_ctrl_vrow_qcol_pos       : per CONTROLLER, nnz pos of (v_row of
    //                                   its group, its own q_col), -1 if
    //                                   absent (only an SVC's slope slot and a
    //                                   group's reserved first slot exist)
    std::vector<int>            h_slack_bus;
    std::vector<cuda_real_type> h_slack_w;
    std::vector<int>            h_vc_vrow, h_vc_vrow_qcol_pos, h_vc_vrow_vmcol_pos;
    std::vector<int>            h_vc_ctrl_vrow_qcol_pos;
    //   h_vc_ctrl_sh_row / _sh_self_pos / _sh_first_pos : per CONTROLLER, the
    //                                   sharing row tying it to its group's
    //                                   first controller and the nnz pos of
    //                                   its (own q_col) / (first's q_col)
    //                                   entries; -1 for a first controller
    std::vector<int>            h_vc_ctrl_sh_row, h_vc_ctrl_sh_self_pos, h_vc_ctrl_sh_first_pos;
    //   h_vc_held / h_vc_q_held       : per CONTROLLER, lightsim2grid's held ones
    //                                   (LedgerData::vc_held) and the output they
    //                                   hold (pu); all 0 when none is held. Every
    //                                   batch row pins them unless it releases one.
    std::vector<int>            h_vc_held;
    std::vector<double>         h_vc_q_held;
    bool                        has_vc_held = false;
    //   outer loops (LedgerData::outer_loops): what the may_hold_ formulation of
    //   VoltageControl writes per slot (outer/outer_kernels.cuh) -- per controller
    //   its (v_row, q_col) slot and, for a non-first one, its sharing row and that
    //   row's entry on each controller of its group (flat, h_vch_rowpos_off); per
    //   group its (v_row, vm_col(reg)). Empty otherwise.
    bool                        vc_may_hold = false;
    std::vector<int>            h_vch_rowpos_off, h_vch_rowpos;
    thrust::device_vector<cuda_real_type> d_vc_weight;
    thrust::device_vector<int>  d_vch_slope_pos, d_vch_vm_pos, d_vch_sh_row,
                                d_vch_rowpos_off, d_vch_rowpos;

    // Switchable Vm buses (LedgerData::switchable_vm_buses, sorted): their Q
    // rows are identity-PINNED in this single-system base solve (the base
    // case is lightsim2grid's own PV labelling; only a batch row may release
    // one). d_pin_* are (slot 0, q_row, q_diag_pos) identity entries wired
    // into the base NrIterBuffers' mask fields; empty on every un-extended
    // ledger (n_pin == 0 → the mask launches are skipped, bit-identical).
    std::vector<int>            h_switchable_buses;
    int                         n_pin = 0;
    thrust::device_vector<int>  d_pin_slot, d_pin_row, d_pin_diag;
    // ... and per switchable bus (h_switchable_buses' order, -1 where it owns no
    // Q row): its Q row and (q_row, vm_col) position, what the outer loops pin
    // per slot (NrIterBuffers::d_oc_pin_*)
    std::vector<int>            h_sw_qrow, h_sw_qdiag;
    thrust::device_vector<int>  d_sw_qrow, d_sw_qdiag;

    // -------------------------------------------------------------------------
    // MultiSlack (distributed slack in the Jacobian) — slack_col < 0 when absent.
    //   d_slack_absorbed is the per-batch-slot running state (size 1 for the
    //   single-system base solve; tiled to batch_size by the batch driver).
    //   The other arrays are shared single-system (length n_slack).
    // -------------------------------------------------------------------------
    int slack_col = -1;
    int n_slack   = 0;
    thrust::device_vector<int>            d_slack_prow;       // [n_slack] P row of each slack
    thrust::device_vector<cuda_real_type> d_slack_w;          // [n_slack] slack weight
    thrust::device_vector<int>            d_slack_feat_pos;   // [n_slack] J pos (p_row, slack_col)
    thrust::device_vector<cuda_real_type> d_slack_absorbed;   // [1] base-solve running state

    // -------------------------------------------------------------------------
    // HVDC angle-droop — n_hvdc == 0 when no connected droop line. Per-line
    // arrays (solver numbering, pu) + the derived end P rows / theta-col feature
    // J positions (-1 when an end is a slack). The slopes accumulate onto J, so
    // the J value array must be zeroed before each fill_J when HVDC is active.
    // -------------------------------------------------------------------------
    int n_hvdc = 0;
    thrust::device_vector<int>            d_hvdc_bus1, d_hvdc_bus2, d_hvdc_status;
    std::vector<int>                      h_hvdc_id, h_hvdc_status;   // host copies, per entry
    thrust::device_vector<int>            d_hvdc_id;   // grid hvdc id per entry (reporting only)
    thrust::device_vector<cuda_real_type> d_hvdc_p0, d_hvdc_k, d_hvdc_lf1, d_hvdc_lf2,
                                          d_hvdc_r, d_hvdc_pmax12, d_hvdc_pmax21;
    thrust::device_vector<int>            d_hvdc_prow1, d_hvdc_prow2;          // end P rows
    thrust::device_vector<int>            d_hvdc_h11, d_hvdc_h12, d_hvdc_h21, d_hvdc_h22;  // feature J pos
    // the lines frozen at their AC-emulation limit (LedgerData::hvdc_frz_*): checked for
    // their release only, never solved
    int n_hvdc_frz = 0;
    thrust::device_vector<int>            d_hvdc_frz_bus1, d_hvdc_frz_bus2, d_hvdc_frz_dir, d_hvdc_frz_id;
    thrust::device_vector<cuda_real_type> d_hvdc_frz_p0, d_hvdc_frz_k, d_hvdc_frz_limit;

    // -------------------------------------------------------------------------
    // BranchControl (outer loops: PhaseControl, TransformerVoltageControl) — n_bc == 0
    // when absent. Static per transformer (outer/branch_control_kernels.cuh's BcStatic);
    // d_bcs_* the base solve's own one-slot state (BcSlots), the batch driver keeps
    // its own per slot.
    // -------------------------------------------------------------------------
    int n_bc = 0;
    std::vector<int>                       h_bc_trafo;   // grid trafo id per transformer
    int                                    bc_n_lines = 0;   // its branch index is bc_n_lines + trafo id
    thrust::device_vector<int>             d_bc_b1, d_bc_b2, d_bc_side, d_bc_row, d_bc_col;
    thrust::device_vector<int>             d_bc_ypos, d_bc_jpos;
    thrust::device_vector<cuda_real_type>  d_bc_sign, d_bc_rexp, d_bc_p_target, d_bc_a_tap0, d_bc_rho_tap0;
    thrust::device_vector<cudaComplexType> d_bc_tap0, d_bc_yeff0;
    thrust::device_vector<int>             d_bc_rcol, d_bc_jpos_r;
    CtlGroupsDevice                        bc_groups;
    thrust::device_vector<cuda_real_type>  d_bcs_a, d_bcs_rho, d_bcs_a_target, d_bcs_a_tap, d_bcs_rho_tap,
                                           d_bcs_rho_target;
    thrust::device_vector<cudaComplexType> d_bcs_tap, d_bcs_applied;
    thrust::device_vector<unsigned char>   d_bcs_on, d_bcs_out, d_bcs_ron;
    BcStatic bc_static() const {
        BcStatic b;
        b.n_bc = n_bc;
        b.b1 = thrust::raw_pointer_cast(d_bc_b1.data());
        b.b2 = thrust::raw_pointer_cast(d_bc_b2.data());
        b.side = thrust::raw_pointer_cast(d_bc_side.data());
        b.row = thrust::raw_pointer_cast(d_bc_row.data());
        b.col = thrust::raw_pointer_cast(d_bc_col.data());
        b.ypos = thrust::raw_pointer_cast(d_bc_ypos.data());
        b.jpos = thrust::raw_pointer_cast(d_bc_jpos.data());
        b.sign = thrust::raw_pointer_cast(d_bc_sign.data());
        b.rexp = thrust::raw_pointer_cast(d_bc_rexp.data());
        b.p_target = thrust::raw_pointer_cast(d_bc_p_target.data());
        b.tap0 = thrust::raw_pointer_cast(d_bc_tap0.data());
        b.yeff0 = thrust::raw_pointer_cast(d_bc_yeff0.data());
        b.a_tap0 = thrust::raw_pointer_cast(d_bc_a_tap0.data());
        b.rho_tap0 = thrust::raw_pointer_cast(d_bc_rho_tap0.data());
        b.rcol = thrust::raw_pointer_cast(d_bc_rcol.data());
        b.jpos_r = thrust::raw_pointer_cast(d_bc_jpos_r.data());
        b.grp = bc_groups.view();
        return b;
    }
    // ShuntControl (outer loops: ShuntVoltageControl) — n_sc == 0 when absent; d_scs_* the
    // base solve's own one-slot state
    int n_sc = 0;
    thrust::device_vector<int>             d_sc_bus, d_sc_col, d_sc_jq, d_sc_ypos;
    thrust::device_vector<cuda_real_type>  d_sc_b0;
    CtlGroupsDevice                        sc_groups;
    thrust::device_vector<cuda_real_type>  d_scs_b, d_scs_b_applied, d_scs_b_target;
    thrust::device_vector<unsigned char>   d_scs_on;
    ScStatic sc_static() const {
        ScStatic b;
        b.n_sc = n_sc;
        b.bus = thrust::raw_pointer_cast(d_sc_bus.data());
        b.col = thrust::raw_pointer_cast(d_sc_col.data());
        b.jq = thrust::raw_pointer_cast(d_sc_jq.data());
        b.ypos = thrust::raw_pointer_cast(d_sc_ypos.data());
        b.b0 = thrust::raw_pointer_cast(d_sc_b0.data());
        b.grp = sc_groups.view();
        return b;
    }
    ScSlots sc_base_slots() {
        ScSlots b;
        b.b = thrust::raw_pointer_cast(d_scs_b.data());
        b.b_applied = thrust::raw_pointer_cast(d_scs_b_applied.data());
        b.b_target = thrust::raw_pointer_cast(d_scs_b_target.data());
        b.on = thrust::raw_pointer_cast(d_scs_on.data());
        return b;
    }
    BcSlots bc_base_slots() {
        BcSlots b;
        b.a = thrust::raw_pointer_cast(d_bcs_a.data());
        b.rho = thrust::raw_pointer_cast(d_bcs_rho.data());
        b.a_target = thrust::raw_pointer_cast(d_bcs_a_target.data());
        b.a_tap = thrust::raw_pointer_cast(d_bcs_a_tap.data());
        b.rho_tap = thrust::raw_pointer_cast(d_bcs_rho_tap.data());
        b.tap = thrust::raw_pointer_cast(d_bcs_tap.data());
        b.applied = thrust::raw_pointer_cast(d_bcs_applied.data());
        b.on = thrust::raw_pointer_cast(d_bcs_on.data());
        b.out = thrust::raw_pointer_cast(d_bcs_out.data());
        b.rho_target = thrust::raw_pointer_cast(d_bcs_rho_target.data());
        b.ron = thrust::raw_pointer_cast(d_bcs_ron.data());
        return b;
    }

    // -------------------------------------------------------------------------
    // VoltageControl (remote gen + SVC) — n_vc_ctrl == 0 when inactive.
    //   d_vc_q is the per-batch-slot running reactive injection (size n_vc_ctrl
    //   for the base solve). The feature entries are flattened (pos, value) pairs
    //   assigned via fill_slack_feature_kernel.
    // -------------------------------------------------------------------------
    int n_vc_ctrl = 0, n_vc_grp = 0, n_vc_share = 0, n_vc_feat = 0;
    thrust::device_vector<int>            d_vc_qrow, d_vc_qcol;                 // per controller
    thrust::device_vector<cuda_real_type> d_vc_slope;                          // per controller
    thrust::device_vector<int>            d_vc_reg_bus, d_vc_vrow,
                                          d_vc_grp_start, d_vc_grp_count;       // per group
    thrust::device_vector<cuda_real_type> d_vc_vset;                           // per group
    thrust::device_vector<int>            d_vc_sh_row, d_vc_sh_first, d_vc_sh_other;  // per sharing row
    thrust::device_vector<cuda_real_type> d_vc_sh_wfirst, d_vc_sh_wother;      // per sharing row
    thrust::device_vector<int>            d_vc_feat_pos;                        // flat feature J pos
    thrust::device_vector<cuda_real_type> d_vc_feat_val;                       // flat feature value
    thrust::device_vector<cuda_real_type> d_vc_q;                              // [n_vc_ctrl] running state
    // held controllers: the frozen output offset out of the mismatch (empty = none
    // held) and their pins in this base solve (the vcp / jov streams of the batch
    // rows, slot 0)
    thrust::device_vector<cuda_real_type> d_vc_qoff;                           // [n_vc_ctrl]
    thrust::device_vector<int>            d_hold_vcp_slot, d_hold_vcp_row, d_hold_vcp_ctrl;
    thrust::device_vector<cuda_real_type> d_hold_vcp_target;
    thrust::device_vector<int>            d_hold_jov_slot, d_hold_jov_pos;
    thrust::device_vector<cuda_real_type> d_hold_jov_val;
    int                                   n_hold_vcp = 0, n_hold_jov = 0;

    // -------------------------------------------------------------------------
    // A multi-grid batch's driver base (multi_grid/multi_grid_session.cu): the
    // VoltageControl / HVDC droop tables of every snapshot's base state, each
    // [n_snapshots x n_max] padded with inert entries (rows / positions -1, values
    // 0), n_* the max over the snapshots; the batch kernels read the row of their
    // slot's snapshot (NrIterBuffers::d_slot_snap), and the driver zeroes the
    // positions fill_J does not overwrite before every fill (a slot keeps no other
    // snapshot's stamps). This state's own single-system solve is unusable after.
    // -------------------------------------------------------------------------
    bool multi_snapshot_features = false;
    void adopt_snapshot_features(const std::vector<const AcPfNrState*>& snaps);

    // -------------------------------------------------------------------------
    // Ybus CSR (device, complex cuda_real_type)
    // -------------------------------------------------------------------------
    thrust::device_vector<int>             d_Ybus_outer;   // size n_bus+1
    thrust::device_vector<int>             d_Ybus_inner;   // size nnz_Y
    thrust::device_vector<cudaComplexType> d_Ybus_values;  // size nnz_Y

    // -------------------------------------------------------------------------
    // Working vectors (device)
    // -------------------------------------------------------------------------
    thrust::device_vector<cudaComplexType> d_V;     // current voltages
    thrust::device_vector<cudaComplexType> d_Ibus;  // cuSPARSE SpMV output
    thrust::device_vector<cudaComplexType> d_Sbus;  // scheduled injections

    thrust::device_vector<cuda_real_type>  d_F;     // mismatch RHS,  size dim_J
    thrust::device_vector<cuda_real_type>  d_dx;    // NR correction, size dim_J

    // NR step-scaling (MaxVoltageChange) scratch, size 1 (single-system) --
    // unused (empty) unless scaling_max_voltage_change is enabled.
    thrust::device_vector<cuda_real_type>  d_scale_max_dtheta;
    thrust::device_vector<cuda_real_type>  d_scale_max_dvm;

    // -------------------------------------------------------------------------
    // Jacobian CSR skeleton (device, real cuda_real_type)
    //   Sparsity pattern is FIXED across all NR iterations and contingencies.
    // -------------------------------------------------------------------------
    // Prototype (docs/dev_notes/batched_lu_and_constrained_ordering.md): with
    // ReorderingAlg::Ls2gConstrained[Nd|MinFill], lightsim2grid's constrained
    // order of this state's J skeleton (ls2g_constrained_perm, user_ordering.hpp),
    // which the batch solvers hand cuDSS as CUDSS_DATA_USER_PERM; nullptr for
    // any other alg. Keyed by the alg the caller (a driver) asks for, not the
    // construction value: reordering_alg is mutable. Computed on first use.
    const std::vector<int>* user_perm(ReorderingAlg alg) const;
    mutable std::map<int, std::vector<int>> user_perms_;      // user_perm()'s cache
    // The batched LU of our own (linear_solver OwnLu) never pivots: its order
    // is chosen on the host by own_lu::choose_order (own_lu/lu_order.hpp) from
    // this state's J skeleton and, with a lightsim2grid grid, its ordering
    // constraints (both kept here: dim_J, J_outer, J_inner, ord_*; set by the
    // ctor). Computed on first use, once per reordering_alg.
    std::shared_ptr<LedgerData> h_ord_ledger;
    const std::vector<int>& own_lu_perm(ReorderingAlg alg) const;
    mutable std::map<int, std::vector<int>> own_lu_perms_;   // own_lu_perm()'s cache
    thrust::device_vector<int>            d_J_outer;   // size dim_J+1
    thrust::device_vector<int>            d_J_inner;   // size nnz_J
    thrust::device_vector<cuda_real_type> d_J_values;  // current numeric values

    // -------------------------------------------------------------------------
    // Scatter maps  (device, size nnz_Y each)
    //   d_map_j{11,12,21,22}[k]  = position in d_J_values[] where Ybus nnz k
    //   contributes to sub-block J11/J12/J21/J22 respectively (-1 = absent).
    //   Precomputed once from Ybus_rm (RowMajor) by build_J_structure().
    // -------------------------------------------------------------------------
    thrust::device_vector<int> d_map_j11;
    thrust::device_vector<int> d_map_j12;
    thrust::device_vector<int> d_map_j21;
    thrust::device_vector<int> d_map_j22;
    // The J positions no Ybus entry maps (custom rows, feature-only and reserved slots):
    // fill_J_kernel overwrites every other one, so zeroing these alone before it leaves J
    // exactly as a memset of the whole J would (NrIterBuffers::d_J_zero_pos).
    thrust::device_vector<int> d_J_unmapped_pos;

    // -------------------------------------------------------------------------
    // Base-case snapshots  (saved after NR convergence; device-to-device copy)
    //   ContingencyAnalysisSolver tiles d_V_base into its batch voltage array
    //   and optionally seeds d_J_values from d_J_values_base.
    // -------------------------------------------------------------------------
    thrust::device_vector<cudaComplexType> d_V_base;          // converged V
    thrust::device_vector<cuda_real_type>  d_J_values_base;   // converged J values

    // -------------------------------------------------------------------------
    // cuSPARSE SpMV descriptor  (Ybus · d_V → d_Ibus)
    //   Uses CUSPARSE_POINTER_MODE_HOST so alpha/beta live on the CPU stack
    //   (h_cplx_one / h_cplx_zero from cu_complex_utils.h).
    //   No CudaDeviceScalar needed.
    // -------------------------------------------------------------------------
    CuSpMV spmv;

    // -------------------------------------------------------------------------
    // cuDSS context — KEPT ALIVE after construction
    //   ANALYSIS has been executed; dss_A/dss_b/dss_x point into d_J_* and
    //   d_F / d_dx.  ContingencyAnalysisSolver calls FACTORIZATION /
    //   REFACTORIZATION / SOLVE directly on these objects, amortising the
    //   symbolic factorisation across the entire contingency batch.
    // -------------------------------------------------------------------------
    CudssContext    dss;    // handle + config + data
    CudssDescriptor dss_A;  // sparse J descriptor
    CudssDescriptor dss_b;  // dense F descriptor (RHS)
    CudssDescriptor dss_x;  // dense dx descriptor (solution)

    // -------------------------------------------------------------------------
    // Jᵀ CSR and cuDSS context for the adjoint solve  (built LAZILY, by the
    // first solve_JT() -- see ensure_JT())
    //
    // cuDSS 0.7 exposes CUDSS_CONFIG_SOLVE_MODE for a future transpose mode,
    // but only value 0 (forward solve) is currently supported.  We build Jᵀ
    // explicitly (host counting sort of the J skeleton, once; its values are
    // J's permuted through d_J_to_JT, like BatchAdjoint) and factor it with a
    // separate CudssContext reused across all backward calls.
    // -------------------------------------------------------------------------
    thrust::device_vector<int>            d_JT_outer;   // size dim_J+1
    thrust::device_vector<int>            d_JT_inner;   // size nnz_J
    thrust::device_vector<int>            d_J_to_JT;    // size nnz_J: JT_values[map[p]] = J_values[p]
    thrust::device_vector<cuda_real_type> d_JT_values;  // size nnz_J
    thrust::device_vector<cuda_real_type> d_JT_rhs;     // work RHS, size dim_J
    thrust::device_vector<cuda_real_type> d_JT_sol;     // solution, size dim_J

    CudssContext    dss_T;   // separate cuDSS context for Jᵀ
    CudssDescriptor dss_AT;  // sparse Jᵀ descriptor
    CudssDescriptor dss_bT;  // dense RHS descriptor
    CudssDescriptor dss_xT;  // dense solution descriptor

    // jt_analyzed_ : Jᵀ structure uploaded, dss_T created and ANALYZED (once).
    // jt_factored_ : dss_T holds the factors of the CURRENT d_J_values_base;
    //                cleared by resolve(), which moves the converged J.
    bool jt_analyzed_ = false;
    bool jt_factored_ = false;

    // -------------------------------------------------------------------------
    // Solve settings kept for resolve(): the ctor's own max_iter/tol (its
    // defaults) and NR step-scaling choice, and the MultiSlack start value of
    // slack_absorbed (Re(Σ Sbus), recomputed when resolve() gets a new Sbus).
    // -------------------------------------------------------------------------
    int             max_iter_ = 0;
    eigen_real_type tol_      = 0.;
    bool            scaling_max_voltage_change_ = false;
    double          max_dVa_ = 0.5, max_dVm_ = 0.1;
    cuda_real_type  slack_absorbed0_ = 0.;

    // -------------------------------------------------------------------------
    // Timings captured during construction.  Mutable so the const
    // copy_V_to_host() accessor can record its own D→H transfer time
    // (t_copy_v_to_host_ms) without relaxing its constness.
    // -------------------------------------------------------------------------
    mutable AcPfTimings timings;

    // =========================================================================
    // Constructor
    //   Performs the complete Phase 0:
    //     1. CPU preprocessing  (pvpq, Ybus_rm, J skeleton, scatter maps)
    //     2. Device uploads
    //     3. cuSPARSE + cuDSS descriptors + stream binding
    //     4. ANALYSIS  (reordering + symbolic factorisation, paid once)
    //     5. Newton-Raphson loop to convergence
    //     6. Device-to-device snapshot of d_V_base and d_J_values_base
    //
    //   Throws std::runtime_error on any CUDA / cuDSS / cuSPARSE error.
    // =========================================================================
    AcPfNrState(
        const Eigen::SparseMatrix<eigen_cplx_type>& Ybus,
        Eigen::Ref<const CplxVect>                  Vinit,
        Eigen::Ref<const CplxVect>                  Sbus,
        Eigen::Ref<const Eigen::VectorXi>           pv,
        Eigen::Ref<const Eigen::VectorXi>           pq,
        int                                         max_iter,
        eigen_real_type                             tol,
        int                                         device = -1,
        // Optional augmented-J description read off a solved lightsim2grid grid.
        // nullptr → build the trivial feature-free ledger from pv/pq (Phase 1).
        const LedgerData*                           ledger = nullptr,
        // When true, Vinit is trusted to already be converged (e.g. lightsim2grid's
        // CPU KLU solve): run one fill_F/fill_J/FACTORIZE at Vinit to validate
        // ||F(Vinit)||_inf and prepare J's factors, but never call solve/update_V —
        // d_V stays bit-identical to Vinit. Throws if the residual check fails.
        // See acpf_nr.cu §4.6.
        bool                                         presolved_v = false,
        // DEBUG ONLY (presolved_v=true path): return immediately after
        // fill_F/fill_J/FACTORIZE, BEFORE the has_ext_state one-shot cuDSS
        // correction and BEFORE the ||F||_inf throwing check. Leaves d_F
        // holding the raw F(Vinit, state=0) and d_J_values holding J(Vinit),
        // both queryable via get_F()/get_J(), so a Python caller can solve
        // J*dx=F itself (e.g. with scipy) to check the cuDSS call against a
        // reference solver on the EXACT SAME data gpusim2grid built -- see
        // the VC+MultiSlack singular-solve investigation. No-op when
        // presolved_v=false.
        bool                                         diag_stop_before_state_correction = false,
        // CUDSS_CONFIG_REORDERING_ALG choice for BOTH dss and dss_T's
        // CUDSS_PHASE_ANALYSIS. Default matches cuDSS's own implicit default.
        ReorderingAlg                                reordering_alg = ReorderingAlg::Default,
        // CUDSS_CONFIG_MATCHING_ALG choice for BOTH dss and dss_T's
        // CUDSS_PHASE_ANALYSIS. Default (None) matches cuDSS's own default
        // (matching disabled).
        MatchingAlg                                   matching_alg = MatchingAlg::None,
        // CUDSS_CONFIG_PIVOT_EPSILON_ALG choice for BOTH dss and dss_T's
        // CUDSS_PHASE_ANALYSIS. Default matches cuDSS's own implicit default.
        PivotEpsilonAlg                               pivot_epsilon_alg = PivotEpsilonAlg::Default,
        // CUDSS_CONFIG_IR_N_STEPS (iterative refinement per SOLVE) for BOTH dss and dss_T.
        int                                           ir_n_steps = 0,
        // Opt-in diagnostic (presolved_v path only): force the cuDSS-solve
        // derivation of slack_absorbed/vc_q even when ledger ground truth is
        // available. See debug_base_case_ above. Default false.
        bool                                          debug_base_case = false,
        // Internal wiring flag: true only for ContingencyAnalysisSession's/
        // InjectionSweepSession's base_state_. See base_case_only_ above.
        // Default false (AcPfNrSession / the standalone acpf_nr_gpu()).
        bool                                          base_case_only = false,
        // NR step-scaling (mirrors lightsim2grid's own MaxVoltageChangeScalingPolicy,
        // ScalingPolicies.hpp): after solving J*dx=F, scale the WHOLE dx by
        // alpha<=1 so max|dtheta|<=max_dVa and max|dvm|<=max_dVm BEFORE applying
        // it anywhere (Va/Vm and any extension state columns), exactly matching
        // lightsim2grid's own apply_step(coeff * F). Off by default -- an
        // opt-in knob, not activated unless requested (the ls2g bridge path
        // resolves this from the grid's OWN get_ac_algo_config() by default,
        // letting the caller override it; the explicit-array/tuple path has no
        // grid to inherit from, so it starts off unless explicitly enabled
        // here). Without it, an undamped GPU Newton step can converge onto a
        // different (sometimes spurious) root than lightsim2grid's own damped
        // trajectory when seeded far from the solution (e.g. a flat/DC start)
        // -- observed on real RTE grids. max_dVa/max_dVm default to
        // lightsim2grid's own MaxVoltageChangeScalingPolicy defaults.
        bool                                          scaling_max_voltage_change = false,
        double                                        max_dVa = 0.5,
        double                                        max_dVm = 0.1
    );

    // =========================================================================
    // Destructor
    //   All members are RAII (CudaStream, CudaEvent, CuSpMV, CudssContext,
    //   CudssDescriptor, thrust::device_vectors) — default destructor is
    //   correct.  Destruction order is reverse declaration order, so cs
    //   (declared last) is destroyed after all handles bound to it.
    // =========================================================================
    ~AcPfNrState() = default;

    // =========================================================================
    // copy_V_to_host
    //   Copies d_V back to a host Eigen vector (one D→H transfer).
    //   Called by the thin acpf_nr_gpu() wrapper and by the contingency solver
    //   to retrieve the base-case voltages for correctness validation.
    // =========================================================================
    void copy_V_to_host(Eigen::Ref<CplxVect> V_out) const;

    // =========================================================================
    // d_V_ptr — raw device pointer into d_V for zero-copy DLPack export.
    // =========================================================================
    const cudaComplexType* d_V_ptr() const {
        return thrust::raw_pointer_cast(d_V.data());
    }

    // =========================================================================
    // resolve — run the NR loop again on this state: same Ybus, same ledger /
    //   J structure, same cuSPARSE descriptor and cuDSS handle + ANALYSIS,
    //   from a new Vinit (and, when Sbus != nullptr, a new Sbus; otherwise the
    //   current one). The extension running state (slack_absorbed, vc_q)
    //   restarts exactly as the ctor starts it, so the result is the one a
    //   fresh presolved_v=false state built on the same inputs gives.
    //   max_iter < 0 / tol < 0 → the ctor's own. Replaces `timings` with this
    //   solve's (one-time fields 0: nothing one-time is paid) and returns it.
    //   Throws on a state without a cuDSS context (base_case_only_).
    // =========================================================================
    AcPfTimings resolve(Eigen::Ref<const CplxVect> Vinit,
                        const CplxVect*            Sbus,
                        int                        max_iter = -1,
                        eigen_real_type            tol      = -1.);

    // =========================================================================
    // Jᵀ adjoint helpers
    //   ensure_JT() — makes dss_T hold the factors of Jᵀ at the converged J
    //                 (d_J_values_base): structure + ANALYSIS on its first
    //                 call, FACTORIZATION again after a resolve(), nothing
    //                 otherwise. Never called by the ctor: a forward-only
    //                 caller never pays for the adjoint.
    //   solve_JT()  — called each backward pass (calls ensure_JT() itself).
    //   Both pointers are device pointers of size dim_J; d_sol may be
    //   d_JT_sol itself, once ensure_JT() has allocated it.
    // =========================================================================
    void ensure_JT();
    void solve_JT(const cuda_real_type* d_rhs, cuda_real_type* d_sol);

    // =========================================================================
    // Non-copyable, non-movable
    //   cuSPARSE / cuDSS descriptors hold raw pointers into the thrust vectors.
    //   Moving those vectors would silently dangle those pointers.
    // =========================================================================
    AcPfNrState(const AcPfNrState&)            = delete;
    AcPfNrState& operator=(const AcPfNrState&) = delete;
    AcPfNrState(AcPfNrState&&)                 = delete;
    AcPfNrState& operator=(AcPfNrState&&)      = delete;
};

#endif  // ACPF_NR_STATE_H