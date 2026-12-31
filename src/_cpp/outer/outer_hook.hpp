// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// =============================================================================
// outer/outer_hook.hpp -- what the continuous scheduler and an outer-loop model
// exchange (docs/dev_notes/continuous_batching.md, Part B).
//
// The model (outer/ls2g_outer_model.cpp, built by the lightsim2grid bridge)
// runs lightsim2grid's NROuter_* driver and loops, row by row, on the host; the
// device runs the inner Newton solves. A row stays in its slot from its first
// load to its end: when its loops act, the model rewrites the slot's CONTROL
// STATE (SlotControls) and the driver re-solves the row in place, from the V
// it converged to.
//
// Pure host types, no CUDA, no lightsim2grid: included by the driver, the
// session and the bridge alike.
// =============================================================================

#ifndef GPUSIM2GRID_OUTER_HOOK_HPP
#define GPUSIM2GRID_OUTER_HOOK_HPP

#include <cmath>
#include <stdexcept>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "../diagnostics.hpp"

struct LedgerData;

namespace outer {

// The device layout of the controls, fixed for the life of a model (solver
// bus numbering, the ledger's order).
struct Layout {
    // The switchable buses: a Vm column and a Q row the outer loops reserved, the
    // Q row identity-pinned while the bus is PV. Sorted.
    std::vector<int> pin_bus;
    int n_ctrl = 0;   // VoltageControl controllers (ledger order)
    int n_grp  = 0;   // VoltageControl groups
    int n_hvdc = 0;   // droop hvdc entries (ledger order)
    int n_bc   = 0;   // BranchControl's transformers (LedgerData::bc_*, its order)
    int n_sc   = 0;   // ShuntControl's controllers (LedgerData::sc_*, its order)
    // The buses whose V, computed power V.conj(Ybus.V) and scheduled power (the
    // slot's Sbus) are copied back for each converged slot: everything the loops read.
    std::vector<int> watch_bus;
    // The unrealistic-voltage check (OuterLoopDriverParams): the buses whose
    // magnitude is a Newton unknown and whose nominal voltage is at least the
    // check's threshold. A switchable bus is a candidate only while PQ in its slot.
    std::vector<int> realistic_bus;
    std::vector<double> realistic_vn_kv;   // [realistic_bus] its nominal voltage, kV
    double min_realistic_v = 0.5;
    double max_realistic_v = 2.;
    // Around a distributed-slack Newton (NROuterDist_*): the buses with an entry in the
    // slack_absorbed column (LedgerData::slack_participant_buses, the base state's order),
    // whose weights each slot sets. Empty: a single-slack Newton (NROuter_*).
    std::vector<int> slack_bus;
};

// The control state of one slot: what its loops changed in its equations,
// apart from its inputs. Written to the device whenever it changes.
struct SlotControls {
    std::vector<unsigned char> pin;        // [pin_bus] 1: PV (Q row pinned)
    std::vector<double>        held_q;     // [n_ctrl] pu, NaN: not held by value
    std::vector<unsigned char> plan_held;  // [n_ctrl] the plan's held controllers still held
    std::vector<double>        v_set;      // [n_grp] pu
    std::vector<int>           hvdc_status;// [n_hvdc] droop regime: 0 linear, +-1 saturated
    // Sparse correction of the row's own Sbus (pu): moved targets, frozen Q.
    std::vector<int>           sbus_bus;
    std::vector<double>        sbus_dp, sbus_dq;
    // One-shot |V| resets (pu), applied at the next (re)load of the slot.
    std::vector<int>           vm_reset_bus;
    std::vector<double>        vm_reset_vm;
    // BranchControl, per transformer [n_bc] (lightsim2grid's NROuterInner::apply_controls,
    // replayed on the slot before each solve, in its order):
    //  - bc_out: 1 = the row does not have it (its contingency opened it): nothing of it is
    //    stamped in the slot's Ybus, it is never patched (BranchControl::drop_out_of_row);
    //  - a re-tap (one-shot, bc_retap lists the transformers): its tap block bc_tap
    //    [4 complex as re, im: y11 y12 y21 y22], shift bc_a_tap and ratio bc_rho_tap; the
    //    shift and ratio unknowns (and their targets) go back to the tap's;
    //  - then the requested controls, bc_ctl (phase: P = target) and bc_rctl (ratio: the
    //    group's voltage), -1 untouched, 0 off (its target: where the unknown is now), 1 on.
    std::vector<unsigned char> bc_out;
    std::vector<int>           bc_retap;
    std::vector<double>        bc_tap;          // [8 * n_bc]
    std::vector<double>        bc_a_tap, bc_rho_tap;
    std::vector<signed char>   bc_ctl, bc_rctl;
    // ShuntControl, per controller [n_sc]: the sections the loop switched (one-shot, sc_set
    // lists the controllers; their susceptance sc_b_new, pu), then the requested control
    // (sc_ctl, -1 untouched, 0 off -- its target where B is --, 1 on)
    std::vector<int>           sc_set;
    std::vector<double>        sc_b_new;
    std::vector<signed char>   sc_ctl;
    // The distributed slack's weights of this solve, per Layout::slack_bus, normalised (the
    // reference alone at 1 when no unit takes a share); empty with a single-slack Newton
    std::vector<double>        slack_w;
};

// What the device gathered for one converged slot, as host doubles, indexed
// like Layout::watch_bus (vc_q like the controllers).
struct SlotData {
    const double* v_re  = nullptr;
    const double* v_im  = nullptr;
    const double* s_re  = nullptr;   // computed power, V.conj(Ybus.V)
    const double* s_im  = nullptr;
    const double* sb_re = nullptr;   // the slot's scheduled power (its Sbus)
    const double* sb_im = nullptr;
    const double* vc_q  = nullptr;   // controllers' reactive injection, pu
    const double* bc_a  = nullptr;   // BranchControl's shift and ratio unknowns [n_bc]
    const double* bc_rho = nullptr;
    const double* sc_b  = nullptr;   // ShuntControl's susceptances [n_sc]
    double slack_absorbed = 0.;      // the distributed slack's unknown, pu (0 with a single slack)
    bool unrealistic = false;        // some Layout::realistic_bus outside the band
};

enum class Next : int { Resolve = 0, Done = 1 };

// What the rows change beyond their injections, as the loops see it (lightsim2grid's
// OuterRowView); every member optional, empty = no row changes it.
// The ends of a branch on a row (a topological action): its solver buses, -1 an open one.
struct BranchEnds {
    int branch = -1;   // the lines, then the transformers (n_lines + trafo id)
    int from   = -1;
    int to     = -1;
    bool operator==(const BranchEnds& o) const { return branch == o.branch && from == o.from && to == o.to; }
};

struct RowOverrides {
    // per row, the solver buses handle_disconnected_grid masks
    std::vector<std::vector<int>> masked;
    // n_rows x n_gen, row-major: 1 = the row disconnects the generator (set_contingency_gens)
    std::vector<char> gen_off;
    // n_rows x n_gen, row-major: the generators' voltage set-points, pu (NaN: the grid's)
    std::vector<double> gen_vm;
    // per row, the switchable buses it starts PQ (a generator contingency took their last
    // regulator)
    std::vector<std::vector<int>> pq_buses;
    // n_rows x n_grp, row-major: the VoltageControl groups' v_set the row's gen_v gives
    // (NaN: the grid's)
    std::vector<double> vc_v_set;
    // per row, the branches its contingency opens (the lines, then the transformers:
    // n_lines + trafo id)
    std::vector<std::vector<int>> branch_off;
    // n_rows x n_load, row-major: 1 = the row disconnects the load (its contingency trips
    // it): out of what TransformerVoltageControl reads off the bus
    std::vector<char> load_off;
    // per row, the controllers of the voltage-control groups it trips (ledger positions)
    std::vector<std::vector<int>> vc_tripped;
    // per row, the hvdc lines it trips (grid ids)
    std::vector<std::vector<int>> hvdc_off;
    // n_rows x n_storage, row-major: 1 = the row disconnects the storage unit
    std::vector<char> storage_off;
    // per row, the (generator id, solver bus) it places on another bus of its substation (a
    // topological action, OuterRowView::Units::bus_solver)
    std::vector<std::vector<std::pair<int, int>>> gen_bus;
    // per row, the (load id, solver bus) it places on another bus (TransformerVoltageControl reads
    // the load standing on a bus it freezes)
    std::vector<std::vector<std::pair<int, int>>> load_bus;
    // per row, the branches it closes or moves to other buses, with their ends there (a branch of
    // branch_off is open whatever they say): what the loops read the row's topology from
    std::vector<std::vector<BranchEnds>> branch_ends;
    // per row, the active power its contingency loses (MW, generator convention, at the
    // grid's targets) that DistributedSlack shares before its first solve (redistribute_slack,
    // lightsim2grid's OuterRowView::lost_p_mw); NaN: nothing to share
    std::vector<double> lost_p_mw;
    // n_rows x n_gen / n_rows x n_storage, row-major (empty: none): the raw weight each unit
    // shares the slack with in that row (ScenarioSweep set_gen_slack_weights, lightsim2grid's
    // OuterRowView::Units::slack_weight), NaN where the row keeps the grid's "can participate"
    // weight. A row giving one starts from the grid's targets, not from a resume point.
    std::vector<double> gen_slack_w;
    std::vector<double> storage_slack_w;
};

// Mirrors lightsim2grid's OuterRowResult (BaseBatchSweep.hpp).
// One bus the unrealistic-voltage check rejected a row on (lightsim2grid's
// UnrealisticVoltage, OuterLoopDriver.hpp): its SOLVER bus id (gpusim2grid's BUS
// records' numbering; lightsim2grid's is the grid's), its magnitude and the bound of
// the realistic band it crossed, both in pu (and the bus' nominal voltage, kV).
struct UnrealisticVoltage {
    int    bus_id   = -1;
    double vm_pu    = 0.;
    double limit_pu = 0.;
    double vn_kv    = 0.;   // its nominal voltage (kV): what the BUS violation reports in
};

struct RowResult {
    int  status = -1;            // OuterLoopStatus: 0 STABLE, 1 UNSTABLE, 2 FAILED; -1 never ran
    bool unrealistic = false;
    // the buses that state was rejected on, in solver bus order (empty unless unrealistic):
    // filled by the driver from the rejected slot, see OuterHook::full_row_result
    std::vector<UnrealisticVoltage> unrealistic_voltages;
    std::string failed_loop;     // the loop's name when status == FAILED
    int  nb_outer_iterations = 0;
    int  nb_nr_iterations = 0;   // Newton steps summed over every inner solve (lightsim2grid's batch)
    // what the loops moved: the generators' targets by generator id, dense (MW, NaN: not
    // moved; empty: none moved). gens_target_p_mw is every generator, gen_target_p_mw(gen_id)
    // one of them, gen_targets() the moved ones as (id, MW) pairs.
    // Dense because a row resumed from the "n" solve carries a target for most generators:
    // the slot's vector is handed over as it is, instead of being re-packed per row.
    std::vector<double> gens_target_p_mw;
    double gen_target_p_mw(int gen_id) const {
        return static_cast<size_t>(gen_id) < gens_target_p_mw.size()
            ? gens_target_p_mw[static_cast<size_t>(gen_id)]
            : std::numeric_limits<double>::quiet_NaN();
    }
    std::vector<std::pair<int, double>> gen_targets() const {
        std::vector<std::pair<int, double>> out;
        for (size_t g = 0; g < gens_target_p_mw.size(); ++g)
            if (!std::isnan(gens_target_p_mw[g])) out.emplace_back(static_cast<int>(g), gens_target_p_mw[g]);
        return out;
    }
    std::vector<int>    storage_ids;
    std::vector<double> storage_target_p_mw;   // load convention, as the container
    std::vector<int>    hvdc_ids;
    std::vector<int>    hvdc_regime;
    // the tap positions and section counts they settled on, where they differ from the grid's
    std::vector<int>    phase_tap_ids, phase_tap;
    std::vector<int>    ratio_tap_ids, ratio_tap;
    std::vector<int>    shunt_ids, shunt_sections;
    // the decision trace (OuterLoopStats::decisions), when the model keeps it
    std::vector<std::string> decisions;
    // The adjoint of the row's last inner solve, every decision of its loops held (lightsim2grid's
    // AdjointSolveInfo and BaseOuterLoop::adjoint_terms): the switchable buses PQ in that solve
    // (no gen_v reaches them), the VoltageControl groups whose voltage row lost its set-point
    // (every controller held), and what the gen_p gradient owes beyond lambda at the unit's P
    // row / sn -- minus that for a generator DistributedSlack holds at a bound (gen_p_fixed),
    // lambda at gen_p_slope_row times gen_p_slope_coeff (pu per MW) for a generator frozen at a
    // limit of its capability curve, which its reactive output follows.
    // Filled only when the adjoint is wanted (OuterHook::set_keep_adjoint), empty otherwise.
    std::vector<int>    pq_buses;
    std::vector<int>    vset_lost_groups;
    std::vector<int>    gen_p_fixed;
    std::vector<int>    gen_p_slope_gen, gen_p_slope_row;
    std::vector<double> gen_p_slope_coeff;
};

class OuterHook {
public:
    virtual ~OuterHook() = default;

    virtual const Layout& layout() const = 0;
    // Whether the next runs need each row's adjoint terms (RowResult::pq_buses ...
    // gen_p_slope_*): without, the model neither records nor computes them. Set before begin().
    virtual void set_keep_adjoint(bool keep) = 0;
    // A new run of `n_slots` slots over rows [0, n_rows) (original numbering).
    virtual void begin(int n_slots, int n_rows) = 0;
    // A row (original index, -1 for a phantom slot) enters slot `slot`: its loops
    // start from the default control state.
    virtual void load(int slot, int row) = 0;
    virtual const SlotControls& controls(int slot) const = 0;
    // The row in slot `from` now lives in slot `to` (the tail compaction of a
    // continuous run moves the live rows into the first slots): everything the
    // model keeps for it follows; `from` is left as an empty phantom slot.
    virtual void move(int from, int to) = 0;
    // The driver applied the slot's one-shot edits (|V| resets, re-taps).
    virtual void clear_vm_reset(int slot) = 0;
    // The pi block of every transformer the row's loops moved off the grid's taps, at its
    // final taps (lightsim2grid's _record_row_trafo_blocks): what its flows are computed
    // with. `trafo` grid ids; `block` 8 doubles per transformer (re, im of y11 y12 y21 y22).
    virtual void row_trafo_blocks(int row, std::vector<int>& trafo, std::vector<double>& block) const = 0;
    // The inner solve of the row in `slot` ended after `nr_iter` iterations, converged
    // (`data` holds what the device gathered) or not (`inner_status`, a RowStatus).
    // Resolve: the row stays, controls(slot) is its new state. Done: `row_status`
    // receives its final RowStatus.
    virtual Next on_solved(int slot, bool converged, int nr_iter, int inner_status,
                           const SlotData* data, int& row_status) = 0;
    virtual const RowResult& row_result(int row) const = 0;
    virtual int n_rows() const = 0;
    // row_result plus what the driver recorded of the row (unrealistic_voltages): what
    // get_outer_results() hands over.
    RowResult full_row_result(int row) const {
        RowResult r = row_result(row);
        if (row >= 0 && static_cast<size_t>(row) < unrealistic_voltages_.size())
            r.unrealistic_voltages = unrealistic_voltages_[static_cast<size_t>(row)];
        return r;
    }
    // Written by the driver: cleared for a new run of n_rows rows, then, for each row
    // rejected as unrealistic, the buses it was rejected on (read off its slot as it leaves).
    void clear_unrealistic_voltages(int n_rows) {
        unrealistic_voltages_.assign(static_cast<size_t>(n_rows > 0 ? n_rows : 0), {});
    }
    void set_unrealistic_voltages(int row, std::vector<UnrealisticVoltage> v) {
        if (row >= 0 && static_cast<size_t>(row) < unrealistic_voltages_.size())
            unrealistic_voltages_[static_cast<size_t>(row)] = std::move(v);
    }
    // The rows' own active targets, MW, row-major (NaN or empty: the grid's): the
    // generators', and the storage units' in the load convention -- what the
    // loops start from (DistributedSlack's units, ReactiveLimits' capability
    // curves). Their effect on Sbus is the caller's (the row's injections).
    virtual void set_row_targets(int n_rows, std::vector<double> gen_p, std::vector<double> storage_p) = 0;
    // The rows' other changes (see RowOverrides); replaces the previous ones.
    virtual void set_row_overrides(RowOverrides overrides) = 0;
    // Keep, for every row of the next run whose loops end stable, where they left them (its
    // resume point: moved targets, frozen buses, regimes, taps...), for the rows of the same run
    // that resume from it (set_row_resume). Set before begin().
    virtual void keep_row_points(bool keep) {
        if (keep) throw std::runtime_error("this outer model cannot keep the rows' resume points");
    }
    // Per row of the next run, the row of that run whose point it resumes from (kept as that row
    // ends: a row resuming from one loads after it), as a solve resuming from that row's: -1, or
    // a row that did not end stable, resumes from the grid's own solve (resume_from_n) or from
    // scratch. Empty: none.
    virtual void set_row_resume(std::vector<int> point_of_row) {
        if (!point_of_row.empty()) throw std::runtime_error("this outer model cannot resume rows from kept points");
    }
    // The session's buses grew by spare buses (topology actions, the last ones), or went back
    // to the base (none): `ledger` the session's (spares included, switchable: PQ unless a row
    // holds one PV), `spare_grid_bus` each spare's grid bus (an empty busbar of the grid).
    virtual void set_spare_buses(const LedgerData& ledger, const std::vector<int>& spare_grid_bus) {
        (void)ledger;
        if (!spare_grid_bus.empty()) throw std::runtime_error("this outer model cannot take spare buses");
    }
    // The diagnostics asked for (diagnostics.hpp: profile times the model's parts). Set by the
    // session before every run.
    virtual void set_diagnostics(const DiagnosticsConfig& diag) { (void)diag; }
    // The run's diagnostics (counters and times since the last take, then reset).
    virtual void take_diagnostics(std::vector<DiagnosticEntry>& out) { (void)out; }

private:
    std::vector<std::vector<UnrealisticVoltage>> unrealistic_voltages_;   // [row]
};

}  // namespace outer

#endif  // GPUSIM2GRID_OUTER_HOOK_HPP
