// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// =============================================================================
// ledger_data.hpp — host-side description of the augmented NR Jacobian
// =============================================================================
//
// Read off a solved lightsim2grid LSGrid (via the bridge) or built trivially
// from pv/pq for a feature-free grid. Consumed by AcPfNrState to set up the GPU
// augmented system: the J sparsity skeleton (structure only — values are
// recomputed on the GPU), the NRLedger row/column maps that locate each bus'
// P/Q equation and theta/Vm unknown, and the optional per-extension feature
// data (Phase 2: MultiSlack distributed slack).
//
// Pure host types (std::vector / int) — included by both the host bridge .cpp
// and the nvcc translation units. No CUDA / Eigen dependency.
// =============================================================================

#ifndef LEDGER_DATA_HPP
#define LEDGER_DATA_HPP

#include <vector>

// A line in AC emulation a batch row trips: no flow, no slope. Next to its regimes
// (0 linear, 1 / -1 saturated either way) in the per-slot status arrays.
constexpr int HVDC_STATUS_TRIPPED = 2;

struct LedgerData {
    int n_bus = 0;
    int dim_J = 0;   // augmented Jacobian dimension (== NRLedger size)

    // Augmented J sparsity skeleton in RowMajor CSR (structure only). The GPU
    // uploads these as d_J_outer / d_J_inner and resolves the dS scatter maps +
    // feature positions against this exact ordering; the lightsim2grid J values
    // are irrelevant (fill_J recomputes them).
    std::vector<int> J_outer;   // size dim_J + 1
    std::vector<int> J_inner;   // size nnz_J

    // NRLedger bus-keyed maps (size n_bus, -1 when the bus owns no such row/col).
    std::vector<int> p_row_of_bus;
    std::vector<int> q_row_of_bus;
    std::vector<int> theta_col_of_bus;
    std::vector<int> vm_col_of_bus;
    std::vector<int> q_col_of_bus;     // controller reactive-unknown columns (VoltageControl)

    // NRLedger compact (bus, row/col) registration pair lists -- the row/col
    // counterpart of the bus-keyed maps above, but preserving EVERY
    // registration in order (a bus may appear more than once, or be absent
    // from a bus-keyed map's CURRENT value if a later registration shadowed
    // it there -- e.g. a MultiSlack "free_vm_slack" participant bus that a
    // VoltageControl controller/regulated bus subsequently reuses). NRSystem's
    // own residual assembly iterates these, not the bus-keyed maps, so any
    // scatter-map / residual reconstruction MUST use these to reproduce every
    // contribution. Same length within each (buses[k], rows_or_cols[k]) pair.
    std::vector<int> p_buses,     p_rows;
    std::vector<int> q_buses,     q_rows;
    std::vector<int> theta_buses, theta_cols;
    std::vector<int> vm_buses,    vm_cols;

    // ---- MultiSlack (distributed slack in the Jacobian) — optional -----------
    // slack_col >= 0 enables the extension. slack_weights has size n_bus, sums to
    // 1, and is nonzero only at slack participant buses (each of which owns a P
    // equation in the augmented ledger). The slack_absorbed initial value is
    // Re(sum Sbus), computed by AcPfNrState from the per-system Sbus.
    int                 slack_col = -1;
    std::vector<double> slack_weights;   // size n_bus (empty when inactive)
    // The buses with an entry in the slack_absorbed column whatever their weight, sorted:
    // set for the ledger of an NROuterDist_* solve (outer loops around a distributed-slack
    // Newton), where the reference and every bus a unit may share the slack from are
    // reserved and a unit at a bound has weight 0 (MultiSlack::set_slack_participant_buses).
    // Empty: the participants are the buses with an entry in slack_col.
    std::vector<int>    slack_participant_buses;

    bool has_multislack() const { return slack_col >= 0; }
    int  nnz_J()          const { return static_cast<int>(J_inner.size()); }

    // ---- HVDC angle-droop ("AC emulation") — optional ------------------------
    // Per CONNECTED droop-enabled HVDC line, in solver bus numbering and per-unit
    // (HvdcDroopSolverData read off the grid via fill_hvdc_droop_data_from_grid).
    // status is the frozen saturation regime (0 linear, +1 sat 1→2, -1 sat 2→1).
    // The extension claims no row/column; AcPfNrState derives the end P rows /
    // theta columns / feature J positions from the ledger maps + skeleton.
    std::vector<int>    hvdc_bus1, hvdc_bus2, hvdc_status;
    std::vector<double> hvdc_p0, hvdc_k, hvdc_lf1, hvdc_lf2, hvdc_r,
                        hvdc_pmax12, hvdc_pmax21;
    // Per-side connectivity (1/0). A droop line kept in this list should
    // normally have BOTH true -- lightsim2grid's own disconnect_if_not_in_
    // main_component disables droop_enabled_ (dropping the line from this
    // list entirely) as soon as either side goes half-open, since the
    // theta-dependent flow formula is meaningless across an open converter
    // (the remote angle is unknown/unsolved). Kept here as a defensive
    // cross-check, not something normally expected to be false -- see
    // HvdcDroopSolverData::connected1/connected2 in lightsim2grid.
    std::vector<int>    hvdc_connected1, hvdc_connected2;
    // Grid-model hvdc id of each entry (what a violation record reports; see
    // compute_physical_violations). Optional: empty means "the entry index"
    // (array/tuple mode, where there is no other numbering).
    std::vector<int>    hvdc_id;

    // HVDC lines an outer loop froze at their AC-emulation limit (droop off, set-point at
    // the limit; lightsim2grid's LSGrid::set_hvdc_ac_emulation_frozen). Not part of the
    // solve: only checked for their release (HVDC_AC_EMULATION_RELEASE). Solver bus
    // numbering, per-unit; dir +1 frozen 1->2, -1 frozen 2->1, limit the pmax of that
    // direction; id the grid hvdc id. Empty when none.
    std::vector<int>    hvdc_frz_bus1, hvdc_frz_bus2, hvdc_frz_dir, hvdc_frz_id;
    std::vector<double> hvdc_frz_p0, hvdc_frz_k, hvdc_frz_limit;

    int  n_hvdc()       const { return static_cast<int>(hvdc_bus1.size()); }
    bool has_hvdc()     const { return !hvdc_bus1.empty(); }

    // ---- VoltageControl (remote gen + SVC) — optional ------------------------
    // Bordered formulation (VoltageControlSolverData, solver numbering, pu). Per
    // group of N controllers regulating reg_bus at v_set: N q-unknown columns,
    // 1 voltage-constraint custom row, N-1 reactive-sharing custom rows. Only the
    // physics is carried here; AcPfNrState reconstructs the claimed columns
    // (q_col/vm_col from the ledger maps) and the custom rows (the last
    // n_controllers rows, allocated v_row then share_rows per group) + feature
    // J positions. kind: 0 = GEN, 1 = SVC (sloped).
    std::vector<int>    vc_bus, vc_kind, vc_group;       // per controller
    std::vector<double> vc_slope, vc_weight;             // per controller
    // id of each controller in its own container (generator / svc id, the hvdc
    // LINE id for a station); empty in array mode
    std::vector<int>    vc_elem_id;                      // per controller
    // lightsim2grid's held controllers (LSGrid::set_hold_frozen_regulators): 1 for a
    // generator frozen at a reactive limit kept in its group, its reactive injection
    // pinned at vc_q_held (pu, generator convention) -- which its Sbus entry already
    // carries, so the mismatch only sees what it moves away from it. Empty = none.
    std::vector<int>    vc_held;                         // per controller
    std::vector<double> vc_q_held;                       // per controller, 0 unless held
    // J column of each controller's own Q unknown (controller-registration
    // order, from LSGrid::get_controller_q_col_solver() -- NOT the bus-keyed
    // q_col_of_bus map: that map collides whenever two controllers regulate
    // reactive power from the same bus, since it only keeps the LAST
    // controller registered there. Two co-located controllers legitimately
    // get two distinct q-unknown columns; qrow (q_row_of_bus, below) is
    // correctly shared between them -- there is only one physical nodal
    // Q-balance equation per bus.
    std::vector<int>    vc_q_col;                        // per controller
    std::vector<int>    vc_reg_bus, vc_grp_start, vc_grp_count;  // per group
    // a batch row may trip controllers: the sharing rows carry an entry on every controller of
    // their group, filled by value (reserve_tripped_controller_slots)
    bool                vc_may_trip = false;
    // the slack buses nothing pins locally: a group regulating one cannot lose all its controllers
    std::vector<int>    vc_free_vm_slack_buses;
    std::vector<double> vc_v_set;                        // per group
    // Explicit custom-row indices (per group: the voltage row, then its
    // count-1 sharing rows). EMPTY means "reconstruct as the last
    // vc_n_controllers() rows of J" (lightsim2grid's own layout, the only
    // possibility as long as the ledger is exactly lightsim2grid's). Populated
    // by ledger_extend.hpp's materialize_vc_custom_rows BEFORE any structural
    // extension appends rows at the end (add_switchable_vm_buses), which would
    // otherwise break that "last rows" rule.
    std::vector<int>              vc_v_rows;             // per group
    std::vector<std::vector<int>> vc_share_rows;         // per group, size count-1

    // ---- Switchable Vm buses (ScenarioSweep generator contingencies) ------
    // Sorted AC-solver bus ids that were PV in lightsim2grid's own labelling
    // but own an APPENDED Vm column + Q equation here (ledger_extend.hpp's
    // add_switchable_vm_buses), so a batch row may release their voltage
    // pinning by value (identity-pinned Q row when still PV, plain PQ when
    // their last local controller is off). Empty on every un-extended ledger.
    std::vector<int>    switchable_vm_buses;
    // Spare buses appended by extend_ledger_union (topology actions, bus moves): the last
    // n_spare_buses of the n_bus, each a PQ bus no element of the base case uses.
    int                 n_spare_buses = 0;
    // The spare buses by id when they are not the last n_spare_buses: a grid's own spare buses on
    // a multi-grid union (merge_ledgers translates them; n_spare_buses is then 0). Empty: the last
    // n_spare_buses.
    std::vector<int>    spare_buses;
    // A grid on a multi-grid union pattern (multi_grid/union_ledger.hpp): the union rows and
    // columns this grid does not have, in pairs (absent_rows[k], absent_cols[k]), each row an
    // identity on its column and a zero residual -- its slots solve J_p (+) I. Empty otherwise.
    std::vector<int>    absent_rows, absent_cols;

    // ---- lightsim2grid's outer loops (the ledger of an NROuter_* solve) -------
    // The Jacobian is the union pattern every loop reserved: the switchable buses
    // above (PV ones pinned per slot), every droop hvdc regime and, when a loop may
    // hold a controller (VoltageControl::set_may_hold_controllers), each group's
    // (v_row, q_col_first) slot and every sharing row's entry on every controller.
    // The batch then fills VoltageControl in its may_hold_ formulation (outer/
    // outer_kernels.cuh). Single slack (NROuter_*): slack_col is -1. Around a
    // distributed-slack Newton (NROuterDist_*): slack_col >= 0, the reference's P row and
    // slack_participant_buses' entries in its column, the weights per slot (the model's).
    bool                outer_loops = false;

    // ---- lightsim2grid's BranchControl (outer loops: PhaseControl, TransformerVoltageControl)
    // Per transformer it handles, in its order (OuterControlLayout::branches, read off the
    // grid's NROuter_* solve): the grid trafo id, its two solver buses, the shift column +
    // row it owns when a phase controller solving for its shift (-1 otherwise), the ratio
    // column when in a solved ratio group (-1 otherwise), and TrafoContainer's shift_sign /
    // ratio_exponent. Its pi block is patched per slot at every Newton iteration
    // (contingency/branch_control_kernels.cuh). Empty when no such loop runs.
    std::vector<int>    bc_trafo, bc_bus1, bc_bus2;
    int                 bc_n_lines = 0;               // the branches before the trafos (lines-then-trafos)
    std::vector<int>    bc_phase, bc_ratio;           // 1: handled for its phase / its ratio
    std::vector<int>    bc_shift_col, bc_shift_row, bc_ratio_col;
    std::vector<double> bc_sign, bc_rexp;
    // as the grid has it (BranchControl::_reset): the phase controller's regulated side
    // (1, 2) and active power target (pu), the block at the grid's taps and the taps' shift
    // and ratio, and the block the container stamps in Ybus (yac_eff), each block 8 doubles
    // (re, im of y11 y12 y21 y22)
    std::vector<int>    bc_side;
    std::vector<double> bc_p_target, bc_a_tap0, bc_rho_tap0, bc_tap0, bc_yeff0;
    // its solved ratio groups: the regulated bus, its Vm column and target (pu), the members
    // (indices into the bc_* entries) and one row per member
    std::vector<int>    bc_grp_bus, bc_grp_vm_col;
    std::vector<double> bc_grp_target;
    std::vector<std::vector<int>> bc_grp_members, bc_grp_rows;

    // ---- lightsim2grid's ShuntControl (outer loops: ShuntVoltageControl) -------------------
    // Per shunt controller (the regulating shunts of one bus, OuterControlLayout::shunts): its
    // solver bus, its shunts (grid ids), the susceptance column of a solved group (-1
    // otherwise) and its bus' Q row; then its solved groups, as the ratio groups above.
    std::vector<int>              sc_bus, sc_col, sc_q_row;
    std::vector<std::vector<int>> sc_shunts;
    std::vector<double>           sc_b0;          // its susceptance as the grid has it (ShuntControl::_reset), pu
    std::vector<int>              sc_grp_bus, sc_grp_vm_col;
    std::vector<double>           sc_grp_target;
    std::vector<std::vector<int>> sc_grp_members, sc_grp_rows;

    int  n_bc() const { return static_cast<int>(bc_trafo.size()); }
    int  n_sc() const { return static_cast<int>(sc_bus.size()); }

    int  vc_n_controllers() const { return static_cast<int>(vc_bus.size()); }
    int  vc_n_groups()      const { return static_cast<int>(vc_reg_bus.size()); }
    bool has_voltage_control() const { return !vc_bus.empty(); }

    // ---- Ground-truth extension state (optional) -----------------------------
    // Populated ONLY by extract_ledger_data() (ls2g_bridge.cpp) when the caller
    // requested presolved_v/init_from_n_powerflow, after verifying the grid is
    // actually solved (LSGrid::check_solution) -- never by the array/tuple,
    // no-lsgrid path. Lets AcPfNrState's presolved_v fast path seed
    // slack_absorbed/vc_q directly from lightsim2grid's own converged NR state
    // (LSGrid::get_slack_absorbed_solver()/get_controller_q_solver()) instead of
    // deriving them via an extra GPU linear solve. vc_q_gt is in the same
    // controller-registration order as vc_bus/vc_kind/vc_group above.
    bool                 has_ext_state_ground_truth = false;
    double               slack_absorbed_gt = 0.0;   // valid iff has_ext_state_ground_truth && slack_col>=0
    std::vector<double>  vc_q_gt;                    // size vc_n_controllers(); valid iff has_ext_state_ground_truth
    double               t_ground_truth_check_ms = 0.0;  // check_solution() wall time

    // ---- lightsim2grid's ordering constraints (prototype) --------------------
    // NRSystem::ordering_constraints() of the grid's solver, read by
    // extract_ledger_data (BaseAlgo::get_ordering_constraints), flattened:
    // constraint c's follow indices are ord_follow[ord_follow_ptr[c] ..
    // ord_follow_ptr[c+1]), its leads likewise, ord_in_order[c] its flag. J
    // indices of THIS ledger: valid as long as no index they name moved --
    // extensions that only append (add_switchable_vm_buses) keep them, and so does
    // move_reference, which only changes a theta column, two P rows and nothing
    // the constraints name (Vm columns, controller unknowns, custom rows; it
    // checks, and clears them otherwise); drop_multislack_augmentation clears them
    // (ord_constraints_read = false). Used by ReorderingAlg::Ls2gConstrained, see
    // docs/dev_notes/batched_lu_and_constrained_ordering.md.
    bool                 ord_constraints_read = false;
    std::vector<int>     ord_follow_ptr, ord_follow, ord_lead_ptr, ord_lead;
    std::vector<char>    ord_in_order;
    // The fill-reducing ordering the grid's Newton is set to (lightsim2grid's
    // FillReducingOrdering, bit 1 of its config's ordering flags): 0 AMD, 1 MinFill.
    // What ReorderingAlg::Default / Ls2gConstrained post-move with the constraints.
    int                  ord_fill_reducing = 0;
    int  ord_n_constraints() const { return static_cast<int>(ord_in_order.size()); }
};

#endif  // LEDGER_DATA_HPP
