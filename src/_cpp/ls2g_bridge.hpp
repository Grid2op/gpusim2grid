// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// =============================================================================
// ls2g_bridge.hpp  —  zero-copy construction from a solved lightsim2grid LSGrid
// =============================================================================
//
// These factories build a gpusim2grid batch session directly from a *solved*
// lightsim2grid LSGrid, pulling Ybus / Sbus / V / pv / pq / slack and the
// π-model branch admittances straight off the C++ object — no scipy CSR
// marshalling, no recomputation of physics.
//
// lightsim2grid owns the base-case (N) power flow on the CPU. With
// init_from_n_powerflow=true the converged voltage (get_V_solver()) seeds the
// GPU base case and is trusted as already solved: AcPfNrState's presolved_v
// fast path validates ||F(V0)||_inf, factorizes J at V0 once, and skips the NR
// loop entirely — V stays bit-identical to V0 (see acpf_nr.cu §4.6). With
// false, the GPU re-solves the base case in max_iter_base iterations from that
// same seed.
//
// This header is CUDA-free and only depends on the (CUDA-free) session headers
// plus lightsim2grid's LSGrid.hpp, so it compiles with the host C++ compiler.
// =============================================================================

#ifndef LS2G_BRIDGE_HPP
#define LS2G_BRIDGE_HPP

#include <memory>
#include <tuple>

#include <LSGrid.hpp>  // ls2g::LSGrid (from lightsim2grid_core)

#include "contingency_analysis_session.hpp"
#include "injection_sweep_session.hpp"
#include "scenario_sweep_session.hpp"
#include "acpf_nr.hpp"      // AcPfNrSession
#include "ledger_data.hpp"  // LedgerData
#include "gen_contingency_data.hpp"  // GenContingencyData
#include "element_trip_data.hpp"     // ElementTripData
#include "contingency/bus_q_check_data.hpp"  // BusQPlanData
#include "contingency/gen_p_check_data.hpp"  // GenPPlanData

// Build a LedgerData (augmented-J description) from a solved LSGrid: the J
// sparsity skeleton (get_J_solver), the NRLedger row/col maps, and the
// MultiSlack slack_col + slack weights. All in solver bus numbering. Empty /
// slack_col=-1 reproduces the feature-free system.
//
// When presolved_v is true (the caller is about to trust the grid's own V as
// already converged -- init_from_n_powerflow), this ALSO:
//   1. Verifies the grid is actually solved via LSGrid::check_solution() on
//      its own get_V_solver() -- throws std::runtime_error if the Kirchhoff
//      mismatch's inf-norm exceeds tol. Runs unconditionally whenever
//      presolved_v is requested, regardless of whether any extension is
//      active; timed into the returned LedgerData::t_ground_truth_check_ms.
//   2. If MultiSlack and/or VoltageControl is active, populates
//      slack_absorbed_gt/vc_q_gt from LSGrid::get_slack_absorbed_solver()/
//      get_controller_q_solver() -- lightsim2grid's own converged extension
//      state, letting AcPfNrState's presolved_v fast path seed it directly
//      instead of deriving it via a cuDSS solve.
// The eight set_branch_data() arguments of a grid (lines then trafos, solver numbering).
struct BranchData {
    Eigen::VectorXi branch_from, branch_to;
    CplxVect        yff_eff, yft_eff, ytf_eff, ytt_eff;
    RealVect        bus_vn_kv;
    double          sn_mva;
};
BranchData extract_branch_data(const ls2g::LSGrid& grid, int n_bus_solver);

// compute_limit_violations limits pulled off the grid (lines-then-trafos for
// branch limits; solver bus numbering for bus limits; NaN: none), for
// ContingencyAnalysisSession::set_limits().
struct LimitData {
    RealVect bus_vmin_kv, bus_vmax_kv;    // solver numbering, size n_bus_solver
    RealVect limit_a1_ka, limit_a2_ka;    // lines-then-trafos, size n_branches
};
LimitData extract_limits(const ls2g::LSGrid& grid, int n_bus_solver);

// The NR step scaling a session from `grid` uses: the grid's own (its ac algo config),
// unless overridden (scaling: -1 = the grid's, 0 off, 1 on; max_dVa / max_dVm < 0 = the grid's).
std::tuple<bool, double, double> resolve_scaling_policy(
    const ls2g::LSGrid& grid, int scaling_max_voltage_change_override,
    double max_dVa_override, double max_dVm_override);

LedgerData extract_ledger_data(const ls2g::LSGrid& grid,
                               bool presolved_v = false, double tol = 0.0);

// Return `in` with the MultiSlack augmentation removed — the single-slack
// counterpart of the same ledger, with every OTHER in-Jacobian control (HVDC
// angle-droop, SVC / remote generator voltage control) preserved untouched.
//
// What MultiSlack owns, and therefore what is deleted here, is exactly the
// rows/columns the bare [pvpq | pq] layout would not have:
//   • rows: the P equation of every slack participant (lightsim2grid keeps ALL
//     participants out of pv/pq, so none of these rows exists without it);
//   • cols: the slack_absorbed unknown, plus the theta unknown of every
//     NON-reference participant (the angle reference has none).
// That is n_slack of each, so the result stays square: dim_J -= n_slack.
// (For a single, non-distributed slack this is one row + one column, and the
// removal is EXACT — that pair is block-triangular, the slack column's only
// entry sitting on the reference bus' own extra P row, so every other row's
// solution is unchanged and only slack_absorbed stops being an explicit
// unknown. With several participants it is a genuine model change: the
// mismatch is no longer shared per slack_weights.)
//
// Deleting is valid rather than rebuilding because the augmented sparsity
// pattern is a strict SUPERSET of the bare one — every physical coupling the
// single-slack J needs is already present, so no entry ever has to be added.
//
// The bare system fixes the phasor of every bus sharing the slack (lightsim2grid's NRSing_*
// with LSGrid::set_fixed_phasor_slack), so that the converged V of the distributed-slack
// solve is still a solution. A reference sharing nothing hands its role to the bus with the
// largest share first.
LedgerData drop_multislack_augmentation(LedgerData in,
                                        const Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor>& Ybus_rm);

// Per-generator metadata for ScenarioSweepSession::set_contingency_gens
// (bus in AC-solver numbering, local/remote voltage control, control-group
// membership, slack participation + raw weight, reactive setpoint). See
// gen_contingency_data.hpp.
GenContingencyData extract_gen_contingency_data(const ls2g::LSGrid& grid, int n_bus_solver);

// The distributed-slack participants of the redistribute_slack pre-pass
// (generators then storage units, by id: connected, flagged slack, nonzero
// weight, with their [min_p, max_p] and set-point in GENERATOR convention),
// every generator's solver bus and set-point, and the shunts' active power per
// solver bus. See slack_redistribution.hpp.
// `extra_gens` / `extra_stos`: units a ScenarioSweep row gives a weight of its own
// (set_gen_slack_weights), listed too where they are not participants -- weight 0, out of the
// slack, inert unless a row's weight brings them in.
SlackRedistributionData extract_slack_redistribution_data(const ls2g::LSGrid& grid, int n_bus_solver,
                                                          const std::vector<int>& extra_gens = {},
                                                          const std::vector<int>& extra_stos = {});

// What tripping each shunt (its diagonal Ybus coefficient), load (its power)
// and generator (its active set-point) changes, for the contingencies that trip
// them (ContingencyAnalysisSession::build_contingencies_full,
// ScenarioSweepSession::set_contingency_shunts). See element_trip_data.hpp.
ElementTripData extract_element_trip_data(const ls2g::LSGrid& grid, int n_bus_solver);

// The angle reference the caller forced on the grid
// (LSGrid::set_angle_ref_bus), in solver numbering; -1 when none.
int forced_reference_bus_solver(const ls2g::LSGrid& grid, int n_bus_solver);

// Per solver bus, its place in the grid's own rule for an angle reference
// (LSGrid::angle_ref_rule_among: the lowest among the candidates is its choice).
std::vector<int> reference_rank_solver(const ls2g::LSGrid& grid, int n_bus_solver);

// Throws when a load or a static generator can join the slack: what works per unit (`who`) only knows
// the generators and storage units.
void refuse_load_sgen_slack(const ls2g::LSGrid& grid, const char* who);

// Build a single-system AcPfNrSession from a solved LSGrid, solving the same
// augmented system lightsim2grid does (distributed slack / future extensions).
//
// When init_from_n_powerflow=true (default) the CPU-converged get_V_solver()
// is trusted as already solved: one fill_F/fill_J/FACTORIZE validates
// ||F(V0)||_inf and prepares J's factors, but the GPU NR loop never runs and
// V stays bit-identical to V0 (see AcPfNrState's presolved_v path). When
// false, the GPU runs up to max_iter iterations from that same V0 seed.
std::shared_ptr<AcPfNrSession>
make_acpf_session_from_lsgrid(
    const ls2g::LSGrid& grid,
    int    max_iter,
    double tol,
    int    device,
    bool   init_from_n_powerflow = true,
    // DEBUG ONLY -- see AcPfNrState's own doc (acpf_nr_state.cuh). No-op
    // unless init_from_n_powerflow=true. Returns a session whose get_J()/
    // get_F() expose J(V0) and the RAW F(V0, state=0) (no cuDSS-based state
    // correction, no throwing residual check), for an external solver to
    // redo that correction step independently of cuDSS on the exact same
    // data.
    bool   diag_stop_before_state_correction = false,
    // CUDSS_CONFIG_REORDERING_ALG / CUDSS_CONFIG_MATCHING_ALG /
    // CUDSS_CONFIG_PIVOT_EPSILON_ALG choices; see AcPfNrState's own doc.
    // Ctor-time only -- ANALYSIS runs once and is never rerun for this
    // session.
    ReorderingAlg reordering_alg = ReorderingAlg::Default,
    MatchingAlg matching_alg = MatchingAlg::None,
    PivotEpsilonAlg pivot_epsilon_alg = PivotEpsilonAlg::Default,
    int ir_n_steps = 0,   // CUDSS_CONFIG_IR_N_STEPS
    // Opt-in diagnostic (see AcPfNrState's own doc): force the pre-ground-truth
    // cuDSS-solve derivation of slack_absorbed/vc_q even when lightsim2grid's
    // own converged values are available. No-op unless init_from_n_powerflow.
    bool   debug_base_case = false,
    // NR step-scaling (MaxVoltageChange): by default (-1 / negative sentinels)
    // this mirrors whatever the grid's OWN get_ac_algo_config() has set --
    // opt-in, inheriting lightsim2grid's own configured policy rather than a
    // separate gpusim2grid-level default. Pass 0/1 to force it off/on
    // regardless of the grid's own config, and/or a non-negative max_dVa/
    // max_dVm to override those specifically. See AcPfNrState's own doc.
    int    scaling_max_voltage_change_override = -1,
    double max_dVa_override = -1.0,
    double max_dVm_override = -1.0,
    // See the use_distributed_slack note above make_ca_session_from_lsgrid.
    bool   use_distributed_slack = true);

// Same as make_acpf_session_from_lsgrid, but with a caller-supplied Sbus
// (solver numbering) instead of the grid's own Sbus. The ledger structure is
// still read off the grid; only the numeric injections differ. Used by the
// differentiable power-flow path, where Sbus is a torch leaf tensor.
std::shared_ptr<AcPfNrSession>
make_acpf_session_from_lsgrid_with_sbus(
    const ls2g::LSGrid& grid,
    Eigen::Ref<const CplxVect> Sbus,
    int    max_iter,
    double tol,
    int    device,
    ReorderingAlg reordering_alg = ReorderingAlg::Default,
    MatchingAlg matching_alg = MatchingAlg::None,
    PivotEpsilonAlg pivot_epsilon_alg = PivotEpsilonAlg::Default,
    int ir_n_steps = 0);

// Build a ContingencyAnalysisSession from a solved LSGrid (branch data set).
// When compute_limit_violations=true, also pulls bus/branch limits off the
// grid (extract_limits_from_lsgrid below) and enables the session's fused
// on-device violation check.
std::shared_ptr<ContingencyAnalysisSession>
make_ca_session_from_lsgrid(
    const ls2g::LSGrid& grid,
    bool   init_from_n_powerflow,
    int    batch_size,
    int    nb_iter,
    int    max_iter_base,
    double tol_base,
    int    device,
    bool   compute_limit_violations = false,
    // Single source of truth for base_state_'s AND the batch solver's cuDSS
    // config (see ContingencyAnalysisSession's own doc).
    ReorderingAlg reordering_alg = ReorderingAlg::Default,
    MatchingAlg matching_alg = MatchingAlg::None,
    PivotEpsilonAlg pivot_epsilon_alg = PivotEpsilonAlg::Default,
    int ir_n_steps = 0,   // CUDSS_CONFIG_IR_N_STEPS
    // Opt-in diagnostic forwarded to base_state_ -- see AcPfNrState's own doc.
    bool   debug_base_case = false,
    // NR step-scaling (MaxVoltageChange): by default (-1 / negative sentinels)
    // mirrors the grid's OWN get_ac_algo_config() -- see
    // make_acpf_session_from_lsgrid's own doc for the sentinel convention.
    // Applied to BOTH base_state_'s AcPfNrState and the batch driver used by
    // run() (computed PER BATCH SLOT there -- see ContingencyAnalysisSession's
    // own doc), same single-source-of-truth pattern as reordering_alg.
    int    scaling_max_voltage_change_override = -1,
    double max_dVa_override = -1.0,
    double max_dVm_override = -1.0,
    // When false, drop the augmented MultiSlack row/column and solve the
    // classic bare [pvpq | pq] system instead (dim_J shrinks by 1, and the
    // adjust_slack_mismatch / fill_slack_feature / update_slack_absorbed
    // kernels are skipped entirely). The mismatch is then carried by the slack
    // buses implicitly, exactly as in a non-distributed-slack Newton-Raphson.
    //
    // With a SINGLE slack participant (weight 1) this is an exact
    // reformulation: the augmented row/column pair is block-triangular there
    // (the slack column's only entry sits on the slack bus' own extra P row),
    // so removing it leaves the solution for every other row untouched --
    // only slack_absorbed stops being reported as an explicit unknown.
    //
    // With SEVERAL participants it is a genuine MODEL CHANGE: the mismatch is
    // no longer shared per slack_weights. Combined with
    // init_from_n_powerflow=true, the grid's own converged V then legitimately
    // fails the residual check (it solves a different system) -- that throw is
    // correct, not a bug.
    //
    // Throws when the grid carries HVDC-droop or VoltageControl features:
    // those live in the same augmented ledger and cannot be preserved while
    // the MultiSlack augmentation is dropped, and silently discarding them
    // would change the physics behind the caller's back.
    bool   use_distributed_slack = true);

// Extract compute_limit_violations limits off a solved LSGrid: bus voltage
// limits (kV, relabeled from grid-model to AC-solver bus numbering via
// id_me_to_ac_solver_numpy(), same map used for branch endpoints) and branch
// current limits (kA, lines-then-trafos, straight concat -- a bulk C++
// accessor exists on the line/trafo containers, unlike the Python bindings).
// NaN = not configured (matches lightsim2grid's convention). n_bus_solver
// must be the session's n_bus (Ybus_solver dimension) -- passed in rather
// than re-derived since every caller already has it on hand.
// Returns (bus_vmin_kv, bus_vmax_kv, limit_a1_ka, limit_a2_ka).
std::tuple<RealVect, RealVect, RealVect, RealVect>
extract_limits_from_lsgrid(const ls2g::LSGrid& grid, int n_bus_solver);

// The plan of the per-bus reactive-capability check (compute_physical_violations,
// lightsim2grid PR #206) off a solved LSGrid, built by lightsim2grid's OWN
// bus_q_check::build_bus_q_plan -- the same routing its batch classes use:
// which buses a voltage-regulating machine holds (a local PV generator or a
// VoltageControl controller, a voltage-regulating storage unit, an hvdc
// converter station, a voltage-mode SVC), and what each can produce -- and
// flattened into BusQPlanData (solver bus numbering, MVAr for generators /
// storage units / stations, pu susceptance for SVCs, plus
// sn_mva). n_bus_solver is the session's n_bus. Empty when no machine
// regulates any voltage.
BusQPlanData extract_bus_q_plan_from_lsgrid(const ls2g::LSGrid& grid, int n_bus_solver);

// The plan of the per-machine active-power check of the distributed slack
// (compute_physical_violations, lightsim2grid's GenPCheck.hpp) off a solved
// LSGrid, built by lightsim2grid's OWN gen_p_check::build_gen_p_plan -- the
// generators and storage units that take a share of the slack (connected,
// flagged slack, nonzero weight), those of them given at least one finite
// active limit being the reportable entries -- and flattened into
// GenPPlanData (solver bus numbering, MW in the GENERATOR convention: a storage
// unit's load-convention target is negated, like upstream). n_bus_solver is the
// session's n_bus. Empty when no participating machine has a limit.
// `row_weighted_gens` / `_stos`: the units a ScenarioSweep row gives a slack weight of its own
// (set_gen_slack_weights): in the plan too, whatever their own weight (lightsim2grid PR #303).
GenPPlanData extract_gen_p_plan_from_lsgrid(const ls2g::LSGrid& grid, int n_bus_solver,
                                            const std::vector<int>& row_weighted_gens = {},
                                            const std::vector<int>& row_weighted_stos = {});

// The plan of the PQ -> PV release check (compute_physical_violations,
// lightsim2grid's GenPvReleaseCheck.hpp, PR #216) off a solved LSGrid, built by
// lightsim2grid's OWN build_gen_pv_release_plan -- the PQ generators the caller
// flagged with LSGrid::set_gen_can_be_pv, pinned at the nearer of their reactive
// limits (`tol_mva` is ignored, kept for the callers) -- and flattened into GenPvReleasePlanData
// (solver bus numbering), followed by the idle standby SVCs the caller flagged
// with LSGrid::set_svc_standby (lightsim2grid's own build_svc_standby_plan, two
// entries each, el_type SVC; only when the lightsim2grid built against has
// SvcStandbyCheck.hpp), then the generators holding a remote bus when the
// caller set a realistic range (LSGrid::set_remote_voltage_control_vm_range,
// lightsim2grid's own build_remote_voltage_control_plan, one entry per bound,
// standby = 2; only when the lightsim2grid built against has
// RemoteVoltageControlCheck.hpp). Empty when nothing is flagged. Throws when the
// lightsim2grid built against predates PR #216.
GenPvReleasePlanData extract_gen_pv_release_plan_from_lsgrid(const ls2g::LSGrid& grid,
                                                             int n_bus_solver, double tol_mva);
// Whether the lightsim2grid built against has the release check (PR #216):
// extract_gen_pv_release_plan_from_lsgrid throws otherwise.
bool bridge_has_gen_pv_release();
// lightsim2grid's held controllers (LSGrid::set_hold_frozen_regulators, PR #220)
bool bridge_has_hold_frozen();

// ScenarioSweep set_line_parameters / set_trafo_parameters (lightsim2grid PR #303): per row,
// the block each named branch STAMPS with the row's parameters -- lightsim2grid's own
// LineContainer / TrafoContainer::pi_model_with (a transformer's r, x, h the NEUTRAL values,
// its tap changers' corrections applied on top; ratio and shift what change_ratio_trafo /
// change_shift_trafo take), Kron-reduced by BranchContainer::kron_block for the grid's end
// statuses (y11 y12 y21 y22, pu, the effective block yac_eff_* would hold). Ids are container
// ids, each matrix (n_rows, n_ids) row-major, a NaN cell keeps the grid's value (a complex one
// when either part is NaN). A cell whose every matrix is NaN, and a branch off in the grid
// (in no matrix), give nothing. Lines' branch ids are their own, transformers' n_lines + id.
struct BranchParamBlocks {
    std::vector<int>                  rows;
    std::vector<int>                  branches;
    std::vector<std::complex<double>> y;   // 4 per entry
};
using ParamRealMatRM = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using ParamCplxMatRM = Eigen::Matrix<std::complex<double>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
// Throws std::invalid_argument for an id out of range or named twice, a matrix of another
// shape, an infinite value, r and x both 0, a ratio that is not positive, or a cell whose
// admittance is not finite (lightsim2grid's own checks); std::runtime_error when the
// lightsim2grid built against predates PR #303 (bridge_has_branch_params).
BranchParamBlocks branch_param_blocks(const ls2g::LSGrid& grid,
                                      const Eigen::Ref<const Eigen::VectorXi>& line_ids,
                                      const Eigen::Ref<const ParamRealMatRM>& line_r,
                                      const Eigen::Ref<const ParamRealMatRM>& line_x,
                                      const Eigen::Ref<const ParamCplxMatRM>& line_h1,
                                      const Eigen::Ref<const ParamCplxMatRM>& line_h2,
                                      const Eigen::Ref<const Eigen::VectorXi>& trafo_ids,
                                      const Eigen::Ref<const ParamRealMatRM>& trafo_r,
                                      const Eigen::Ref<const ParamRealMatRM>& trafo_x,
                                      const Eigen::Ref<const ParamCplxMatRM>& trafo_h1,
                                      const Eigen::Ref<const ParamCplxMatRM>& trafo_h2,
                                      const Eigen::Ref<const ParamRealMatRM>& trafo_ratio,
                                      const Eigen::Ref<const ParamRealMatRM>& trafo_shift);
// Whether the lightsim2grid built against has PR #303's per-row batch inputs
// (pi_model_with, kron_block, the row-weighted GenPCheck plan, OuterRowView's unit slack
// weights): branch_param_blocks throws otherwise.
bool bridge_has_branch_params();
// lightsim2grid's outer loops (NROuter_*, branch dev_outer_batch_perf)
bool bridge_has_outer_loops();

// Build an InjectionSweepSession from a solved LSGrid (branch data set when
// with_branch_data=true so compute_flows() works without extra setup).
std::shared_ptr<InjectionSweepSession>
make_is_session_from_lsgrid(
    const ls2g::LSGrid& grid,
    bool   init_from_n_powerflow,
    int    batch_size,
    int    nb_iter,
    int    max_iter_base,
    double tol_base,
    int    device,
    bool   with_branch_data,
    // Single source of truth for base_state_'s AND the batch solver's cuDSS
    // config (see InjectionSweepSession's own doc).
    ReorderingAlg reordering_alg = ReorderingAlg::Default,
    MatchingAlg matching_alg = MatchingAlg::None,
    PivotEpsilonAlg pivot_epsilon_alg = PivotEpsilonAlg::Default,
    int ir_n_steps = 0,   // CUDSS_CONFIG_IR_N_STEPS
    // Opt-in diagnostic forwarded to base_state_ -- see AcPfNrState's own doc.
    bool   debug_base_case = false,
    // NR step-scaling (MaxVoltageChange) -- see make_ca_session_from_lsgrid's
    // own doc.
    int    scaling_max_voltage_change_override = -1,
    double max_dVa_override = -1.0,
    double max_dVm_override = -1.0,
    // See the use_distributed_slack note above make_ca_session_from_lsgrid.
    bool   use_distributed_slack = true);

// Build a ScenarioSweepSession from a solved LSGrid — the row-aligned
// combined topology + injection sweep (ScenarioSweepGPU). Branch data is
// always set (unlike make_is_session_from_lsgrid's with_branch_data flag):
// ScenarioSweepSession::set_topology() needs it to build the Ybus triplets
// for each scenario's tripped branches, not just for compute_flows(). When
// compute_limit_violations=true, also pulls bus/branch limits off the grid
// and enables the session's fused on-device violation check (mirrors
// make_ca_session_from_lsgrid).
std::shared_ptr<ScenarioSweepSession>
make_ss_session_from_lsgrid(
    const ls2g::LSGrid& grid,
    bool   init_from_n_powerflow,
    int    batch_size,
    int    nb_iter,
    int    max_iter_base,
    double tol_base,
    int    device,
    bool   compute_limit_violations = false,
    // Single source of truth for base_state_'s AND the batch solver's cuDSS
    // config (see ScenarioSweepSession's own doc).
    ReorderingAlg reordering_alg = ReorderingAlg::Default,
    MatchingAlg matching_alg = MatchingAlg::None,
    PivotEpsilonAlg pivot_epsilon_alg = PivotEpsilonAlg::Default,
    int ir_n_steps = 0,   // CUDSS_CONFIG_IR_N_STEPS
    // Opt-in diagnostic forwarded to base_state_ -- see AcPfNrState's own doc.
    bool   debug_base_case = false,
    // NR step-scaling (MaxVoltageChange) -- see make_ca_session_from_lsgrid's
    // own doc.
    int    scaling_max_voltage_change_override = -1,
    double max_dVa_override = -1.0,
    double max_dVm_override = -1.0,
    // See the use_distributed_slack note above make_ca_session_from_lsgrid.
    bool   use_distributed_slack = true);

// What a batch running lightsim2grid's outer loops solves, read off a solved
// NROuter_* grid: its single-slack inner Newton (the reference alone P-free, the
// other slack buses PV), its ledger as it is (the union pattern every loop
// reserved, LedgerData::outer_loops) with the switchable buses, and the rows'
// starting V (the grid's, its generator buses at their set-points).
struct OuterInputs {
    Eigen::SparseMatrix<eigen_cplx_type> Ybus;
    CplxVect        V0, Sbus;
    Eigen::VectorXi slack, pv, pq;
    RealVect        slack_weights;
    LedgerData      ledger;
};
OuterInputs extract_outer_inputs(const ls2g::LSGrid& grid, bool resume_from_n = false);

// A ScenarioSweepSession running lightsim2grid's outer loops (the grid's own,
// an NROuter_* grid, solved): continuous scheduling, the rows starting from the
// grid's voltages (generator buses at their set-points) and default controls.
// keep_trace: each row's decision trace in its OuterRowResult.
std::shared_ptr<ScenarioSweepSession>
make_ss_outer_session_from_lsgrid(
    const ls2g::LSGrid& grid,
    int    batch_size,
    int    nb_iter,
    int    device,
    bool   compute_limit_violations = false,
    ReorderingAlg reordering_alg = ReorderingAlg::Default,
    MatchingAlg matching_alg = MatchingAlg::None,
    PivotEpsilonAlg pivot_epsilon_alg = PivotEpsilonAlg::Default,
    int ir_n_steps = 0,   // CUDSS_CONFIG_IR_N_STEPS
    bool   keep_trace = false,
    // every row resumes from where the grid's own solve left its loops (lightsim2grid's
    // init_from_n_powerflow), starting from its voltages as they are
    bool   resume_from_n = false,
    // the step scaling of the inner Newton: -1 / negative = the grid's own
    int scaling_max_voltage_change_override = -1, double max_dVa_override = -1.0, double max_dVm_override = -1.0,
    // outer_loops_backend='device': the device model (outer/device_outer_model.hpp) decides
    bool device_backend = false);

// The same for a contingency analysis (each contingency keeps the grid's targets)
// and an injection sweep (set_outer_gen_p_rows: the rows' own).
std::shared_ptr<ContingencyAnalysisSession>
make_ca_outer_session_from_lsgrid(
    const ls2g::LSGrid& grid, int batch_size, int nb_iter, int device,
    bool compute_limit_violations = false,
    ReorderingAlg reordering_alg = ReorderingAlg::Default,
    MatchingAlg matching_alg = MatchingAlg::None,
    PivotEpsilonAlg pivot_epsilon_alg = PivotEpsilonAlg::Default,
    int ir_n_steps = 0,   // CUDSS_CONFIG_IR_N_STEPS
    bool keep_trace = false, bool resume_from_n = false,
    int scaling_max_voltage_change_override = -1, double max_dVa_override = -1.0, double max_dVm_override = -1.0,
    // outer_loops_backend='device': the device model (outer/device_outer_model.hpp) decides
    bool device_backend = false);
std::shared_ptr<InjectionSweepSession>
make_is_outer_session_from_lsgrid(
    const ls2g::LSGrid& grid, int batch_size, int nb_iter, int device,
    bool with_branch_data = true,
    ReorderingAlg reordering_alg = ReorderingAlg::Default,
    MatchingAlg matching_alg = MatchingAlg::None,
    PivotEpsilonAlg pivot_epsilon_alg = PivotEpsilonAlg::Default,
    int ir_n_steps = 0,   // CUDSS_CONFIG_IR_N_STEPS
    bool keep_trace = false, bool resume_from_n = false,
    int scaling_max_voltage_change_override = -1, double max_dVa_override = -1.0, double max_dVm_override = -1.0,
    // outer_loops_backend='device': the device model (outer/device_outer_model.hpp) decides
    bool device_backend = false);

#endif  // LS2G_BRIDGE_HPP
