// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#ifndef SCENARIO_SWEEP_SESSION_HPP
#define SCENARIO_SWEEP_SESSION_HPP

// =============================================================================
// scenario_sweep_session.hpp
//
// ScenarioSweepSession — stateful Python-facing solver for the row-aligned
// combined topology + injection sweep. Mirrors InjectionSweepSession and
// ContingencyAnalysisSession, composing both: row `i` of the injection
// matrices is solved together with row `i` of the topology (tripped-branch)
// list, independently of every other row.
//
// Lifecycle
// ---------
//   1. Construct → base-case NR runs immediately (AcPfNrState).
//   2. set_branch_data(...) → store host copies of π-model admittances
//      (needed for BOTH topology triplet construction and compute_flows()).
//   3. set_injections(p_mw, q_mvar, sn_mva) → store per-scenario injections;
//      fixes n_scenarios().
//   4. set_topology(branch_ids_per_scenario) → OPTIONAL; one branch-id list
//      per scenario (lines-then-trafos, same convention as
//      ContingencyAnalysisSession::build_contingencies). Row count must match
//      set_injections()'s n_scenarios. If never called, run() defaults every
//      scenario to "no branches tripped" (a plain injection sweep).
//   5. run() → BatchPfDriver<ScenarioSweepBatch> constructed + solve() called;
//      d_V_results / d_residuals filled on device. A scenario whose topology
//      change disconnects the grid is skipped (NaN) — see
//      ScenarioSweepBatch's doc; handle_disconnected_grid masking and
//      compute_limit_violations are NOT supported by this session (deferred
//      scope, see CLAUDE.md).
//   6. compute_flows() → flows for ALL scenarios at once from d_V_results;
//      each scenario's own tripped branches are zeroed device-side.
//
// Device data stays resident between steps; callers pull results via
// get_V_results() / get_residuals() / get_or_amps() / get_ex_amps(), each
// performing a synchronous D→H copy on demand.
// =============================================================================

#include "dtypes.hpp"
#include "timing_utils.hpp"
#include "contingency_analysis_helper.hpp"   // ContingencySolverType, Contingency
#include "gen_contingency_data.hpp"          // GenContingencyData
#include "element_trip_data.hpp"             // ElementTripData
#include "slack_redistribution.hpp"          // SlackRedistributionData, slack_redistribution::RowResult
#include "slack_weight_rows.hpp"            // SlackWeightRows
#include "contingency/physical_checks_data.hpp"  // PhysicalChecksConfig, BusQPlanData, *ViolationsResult
#include "contingency/row_status.hpp"           // BatchScheduling, RowStatus
#include "reordering_alg.hpp"
#include "linear_solver.hpp"
#include "own_lu_config.hpp"
#include "matching_alg.hpp"
#include "pivot_epsilon_alg.hpp"
#include "contingency/batch_driver_config.hpp"   // BatchDriverConfig
#include "contingency/tail_config.hpp"
#include "outer/outer_hook.hpp"                  // outer::OuterHook

#include "Eigen/Core"
#include "Eigen/SparseCore"

#include <array>
#include <complex>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

// Forward-declare CUDA-dependent types to keep CUDA headers out of this file.
struct AcPfNrState;
struct LedgerData;
struct ScenarioSweepBatch;
struct ScenarioSweepDeviceData;   // session-owned device buffers (defined in the .cu)
template <typename BatchSource> struct BatchPfDriver;
using ScenarioSweepSolver = BatchPfDriver<ScenarioSweepBatch>;

// ScenarioSweepDriverConfig — the live driver's construction-time shape; see
// BatchDriverConfig (shared with the contingency / injection sessions).
using ScenarioSweepDriverConfig = BatchDriverConfig;

struct ScenarioSweepSession {

    // Destructor defined in the .cu where AcPfNrState/ScenarioSweepSolver are
    // complete types.
    ~ScenarioSweepSession();

    // =========================================================================
    // Owned GPU state
    // =========================================================================
    std::shared_ptr<AcPfNrState>          base_state_;   // shared: a v_base_dlpack() capsule co-owns it
    std::unique_ptr<ScenarioSweepSolver>  solver_;   // null until the first run(); then PERSISTENT
    std::unique_ptr<ScenarioSweepDeviceData> dev_;   // canonical original-order Sbus / gen_v device buffers

    // =========================================================================
    // Driver persistence (see ScenarioSweepDriverConfig and run()).
    //
    //   *_dirty_            : which inputs changed since the last run().
    //   injections_on_device_ / gen_v_on_device_ : the canonical buffer was
    //                         last filled straight from a device tensor
    //                         (set_injections_dlpack / set_gen_v_dlpack), so
    //                         run() must not overwrite it from the host copies.
    //   fixed_batch_capacity_ : when true, batch_size_ is used verbatim as the
    //                         driver's chunk capacity (no rebalancing over the
    //                         active count), so with batch_size_ >= n_scenarios
    //                         the whole batch is always ONE chunk whatever
    //                         rows get islanded -- what the differentiable
    //                         wrapper needs (the adjoint reads the last chunk's
    //                         Jacobian). Default false keeps the historic
    //                         rebalancing for the plain sweep API.
    //   keep_final_jacobian_ : refill J at the converged V after the NR loop
    //                         (forwarded to the driver; see BatchPfDriver).
    //                         Chunked runs only: a continuous one needs nothing
    //                         kept (solve_JT_batch rebuilds J per row).
    //   run_counter_ etc.   : observability for callers/tests (a torch
    //                         autograd backward checks run_counter_ against
    //                         the forward it belongs to).
    // =========================================================================
    bool injections_dirty_     = false;
    bool topology_dirty_       = false;
    // bumped by every rebuild of the rows' branches (set_topology -- the setters rebuilding it
    // with branch parameters, trips, new branch data -- and run()'s implicit topology); the one the
    // last completed run() solved is what compute_flows reads the flows of (it refuses another:
    // the last run's V through other trips / blocks is no row's flows)
    std::uint64_t topology_generation_     = 0;
    std::uint64_t run_topology_generation_ = ~std::uint64_t(0);
    bool gen_v_dirty_          = false;
    bool gen_off_dirty_        = false;
    bool injections_on_device_ = false;
    bool gen_v_on_device_      = false;
    bool fixed_batch_capacity_ = false;
    bool keep_final_jacobian_  = false;
    bool last_run_kept_jacobian_ = false;
    int  run_counter_          = 0;
    int  driver_build_counter_ = 0;
    int  source_build_counter_ = 0;
    int  base_state_generation_ = 0;
    ScenarioSweepDriverConfig driver_cfg_;

    // RowMajor Ybus copy — needed to build the block-diag CSR + resolve_indices.
    Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor> Ybus_rm_;

    // =========================================================================
    // Configuration (stored for run())
    // =========================================================================
    int        batch_size_      = 0;
    int        used_batch_size_ = 0;
    int        nb_iter_         = 0;
    int        refactor_period_ = 1;
    ContingencySolverType strategy_type_ = ContingencySolverType::DirectRefactorEvery;
    // Scheduling of the batch (see contingency/row_status.hpp): chunked (every
    // row runs nb_iter_ iterations) or continuous (nb_iter_ is each row's
    // budget, checked every nb_iter_per_round_ iterations against tol_; every
    // run() then takes the cold path, and fixed_batch_capacity_ and
    // keep_final_jacobian_ are ignored: the adjoint rebuilds each row's J from
    // its converged V). Mutable, taken by the next run().
    BatchScheduling scheduling_        = BatchScheduling::Chunked;
    int             nb_iter_per_round_ = 1;
    double          tol_               = default_row_tol(sizeof(cuda_real_type) == 4);
    // Continuous scheduling, the tail (contingency/tail_config.hpp): once the
    // queue is empty the batch shrinks to the live rows, by whole groups of
    // tail_config_.cudss.group_size slots with cuDSS, by
    // tail_config_.own_lu.decrease_step_size slots with the own LU. Mutable,
    // taken by the next run() (no new driver).
    TailConfig      tail_config_;
    ReorderingAlg reordering_alg_ = ReorderingAlg::Default;
    MatchingAlg matching_alg_ = MatchingAlg::None;
    PivotEpsilonAlg pivot_epsilon_alg_ = PivotEpsilonAlg::Default;
    int ir_n_steps_ = 0;   // CUDSS_CONFIG_IR_N_STEPS (base case and batch, forward and adjoint)
    // Who factorizes / solves the batch Jacobians (linear_solver.hpp); the base
    // case always stays on cuDSS. Next run(); a change builds a new driver.
    LinearSolver linear_solver_ = LinearSolver::Cudss;
    OwnLuConfig  own_lu_config_;   // linear_solver_options: next run (a new driver when it changes)
    DiagnosticsConfig diagnostics_config_;   // diagnostics=: next run (a new driver when it changes)

    // NR step-scaling (MaxVoltageChange), forwarded to BOTH base_state_'s
    // AcPfNrState AND the batch driver used by run() -- see the other
    // sessions' own doc for the rationale (per-batch-slot alpha).
    bool   scaling_max_voltage_change_ = false;
    double max_dVa_ = 0.5;
    double max_dVm_ = 0.1;

    // =========================================================================
    // Host branch data (set_branch_data()) — needed for set_topology()'s
    // triplet construction AND compute_flows().
    // =========================================================================
    Eigen::VectorXi h_branch_from_;
    Eigen::VectorXi h_branch_to_;
    CplxVect        h_yff_eff_, h_yft_eff_, h_ytf_eff_, h_ytt_eff_;
    RealVect        h_bus_vn_kv_;
    double          sn_mva_          = 100.0;
    bool            has_branch_data_ = false;

    // handle_disconnected_grid: when true, a scenario whose topology change
    // splits the grid is solved on its largest connected component (the rest
    // is frozen and reported as NaN) instead of being skipped — unless it
    // strands the angle reference or a controller bus, which is still
    // skipped. Mutable; takes effect on the next run(). mask_cfg_ is built
    // once in the ctor from the base case + ledger.
    bool       handle_disconnected_grid_ = false;
    MaskConfig mask_cfg_;

    // =========================================================================
    // compute_limit_violations (opt-in; fused on-device per-chunk check --
    // see set_compute_limit_violations()/set_limits()/run()).
    // =========================================================================
    bool     compute_limit_violations_ = false;
    double   violation_tol_            = 1e-6;   // dedicated; independent of tol_base
    double   violation_rel_tol_        = 1e-9;   // relative margin past a limit (lightsim2grid's violation_rel_tol)
    int      violation_capacity_       = 16;     // K per type; bounds memory at n_scenarios*3*K
    bool     has_limits_               = false;
    bool     has_violations_result_    = false;
    int      n_lines_                  = 0;      // branch ordering split (lines-then-trafos)

    RealVect h_bus_vmin_kv_, h_bus_vmax_kv_;               // [n_bus], solver numbering
    RealVect h_branch_limit_a1_ka_, h_branch_limit_a2_ka_; // [n_branches], lines-then-trafos
    // set_violation_cutoffs (set_violation_increase_thresholds); all empty = none
    RealVect h_viol_cut_bus_low_kv_, h_viol_cut_bus_high_kv_;  // [n_bus]
    RealVect h_viol_cut_side1_ka_, h_viol_cut_side2_ka_;       // [n_branches]

    // post-solve physical checks (see physical_checks() above)
    PhysicalChecksConfig phys_;
    // per-row set-points of the active-power check (set_gen_p_targets); empty
    // = the plan's base ones for every row
    RealMatRM gen_p_targets_;
    bool      gen_p_targets_dirty_ = false;
    // per-row targets of the release check (set_gen_pv_release_targets); empty
    // = the grid's own for every row
    RealMatRM gen_pv_release_targets_;
    bool      gen_pv_release_targets_dirty_ = false;

    // =========================================================================
    // Host injection data (set_injections()) — (n_scenarios × n_bus)
    // row-major physical-unit arrays, AC-solver bus numbering.
    // =========================================================================
    Eigen::Matrix<eigen_real_type, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> p_mw_;
    Eigen::Matrix<eigen_real_type, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> q_mvar_;
    int    n_scenarios_    = 0;
    bool   has_injections_ = false;

    // =========================================================================
    // Vm-fixed bus mask (pv ∪ slack_ids without a ledger Vm unknown, built
    // once at construction, see build_gen_v_bus_maps) --
    // consulted by set_gen_v() below. See that method's own doc.
    // =========================================================================
    std::vector<char> h_is_vm_fixed_bus_;
    // VoltageControl group regulating each bus (-1: none) -- a gen_v column
    // whose generator regulates such a bus drives that group's per-row v_set.
    std::vector<int>  h_vc_group_of_bus_;

    // =========================================================================
    // Host generator target-voltage override (set_gen_v()) -- optional; see
    // that method's own doc. Empty (has_gen_v_ == false) means every row
    // keeps using the grid's own base-case voltage, exactly as before this
    // setter existed.
    // =========================================================================
    Eigen::Matrix<eigen_real_type, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> gen_v_;
    Eigen::VectorXi gen_bus_;
    bool   has_gen_v_      = false;

    // =========================================================================
    // Host topology data (set_topology()) — one Contingency (and tripped-
    // branch list, for compute_flows' zero-flow step) per scenario, row-
    // aligned with p_mw_/q_mvar_. has_topology_ == false means "run()
    // defaults every scenario to no trips" (pure injection sweep).
    // =========================================================================
    std::vector<Contingency>      contingencies_;
    std::vector<std::vector<int>> tripped_branches_per_scenario_;
    bool has_topology_ = false;
    // the trip lists are the "none" set_contingency_shunts() filled in, not the caller's:
    // a later mask on another row count resizes them instead of refusing them as stale
    bool topology_implicit_ = false;

    // Caller-declared not-simulable rows (set_skipped_rows(); ORIGINAL row
    // order, n_scenarios entries). Copied into Contingency::skip by run(); a
    // change is a warm source rebuild (the compaction changes).
    std::vector<char> skip_rows_;
    bool has_skip_   = false;
    bool skip_dirty_ = false;

    // =========================================================================
    // Generator contingencies (set_contingency_gens(), lightsim2grid PR #193
    // parity). gen_data_ is the per-generator snapshot the bridge read off the
    // grid (array/tuple mode has none → set_contingency_gens raises).
    // gen_off_ is the (n_scenarios × n_gen) mask, ORIGINAL row order.
    //
    // The buses that lose their LAST local voltage controller in SOME row need
    // a reserved Vm column + Q equation in the shared Jacobian (ledger_extend
    // .hpp's add_switchable_vm_buses); reserved_buses_ is the sorted set the
    // CURRENT base_state_ was built with. run() derives the set the mask needs
    // and rebuilds base_state_ (one base-case setup + cuDSS analysis) whenever
    // the two differ -- growing or shrinking, so an all-False mask is
    // bit-identical to no mask at all. The stored ctor inputs below exist for
    // exactly that rebuild; base_ledger_ is the UNEXTENDED ledger copy.
    // =========================================================================
    using BoolMat = Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    GenContingencyData gen_data_;
    bool               has_gen_data_ = false;
    BoolMat            gen_off_;
    bool               has_gen_off_  = false;
    std::vector<int>   reserved_buses_;
    // Per-row buses turned PV->PQ by the last run() (ORIGINAL row order,
    // n_scenarios entries; all empty without a generator mask). Exposed for the
    // differentiable wrapper: a released bus' voltage set-point is only an NR
    // start value there, so its gen_v gradient is 0 on that row.
    std::vector<std::vector<int>> row_pv_to_pq_;

    // Shunt and load contingencies (lightsim2grid's set_contingency_shunts /
    // set_contingency_loads): the shunts each row trips (one more diagonal triplet
    // of its Ybus patch, appended by set_topology) and the loads each row trips --
    // their injection side is the caller's, like a generator's (the Python facade
    // zeroes them in set_injections_from_elements); kept here for the outer loops'
    // view of the row only.
    ElementTripData               trip_data_;
    bool                          has_trip_data_ = false;
    std::vector<std::vector<int>> shunt_off_;
    bool                          has_shunt_off_ = false;
    // lightsim2grid PR #292: what each row trips beyond those, and why a row is left out
    std::vector<MoreTrips>        more_off_;
    bool                          has_more_off_ = false;
    std::vector<std::string>      row_unsupported_;
    // ScenarioSweep set_line_parameters / set_trafo_parameters (lightsim2grid PR #303): per
    // row, the branches it gives parameters of its own with the block they stamp (sorted by
    // branch, set_branch_param_blocks). set_topology turns them into the row's Ybus patch
    // (grid block - row block, on the entries the branch already has) and its own blocks
    // (Contingency::own_branches: flows, current check); a branch the row trips ignores them.
    using BranchParamBlock = std::pair<int, std::array<std::complex<double>, 4>>;
    std::vector<std::vector<BranchParamBlock>> branch_params_;
    bool                                       has_branch_params_ = false;
    // the row's own blocks and Ybus deltas of its branch parameters, into `ctg` (set_topology)
    void _append_branch_params(int r, Contingency& ctg) const;
    // the controllers of the voltage-control groups each row trips, and whether the base
    // ledger carries the entries that takes (reserve_tripped_controller_slots)
    std::vector<std::vector<int>> row_vc_tripped_;
    bool                          reserved_vc_trip_ = false;
    void _set_more_off(Eigen::Ref<const BoolMat> mask, int n_el, std::vector<int> MoreTrips::*member, const char* who);
    std::vector<std::string> _row_unsupported_reasons() const;
    bool _row_trips(int r, std::vector<int> MoreTrips::*member, int el) const {
        if (!has_more_off_ || static_cast<size_t>(r) >= more_off_.size()) return false;
        const std::vector<int>& ids = more_off_[static_cast<size_t>(r)].*member;
        return std::binary_search(ids.begin(), ids.end(), el);
    }
    BoolMat                       load_off_;
    bool                          has_load_off_ = false;

    // =========================================================================
    // Reactive-limit outer loop (the second pass ContingencyAnalysisGPU runs
    // with reactive_limits_outer_loop): per row, ORIGINAL order, the Vm-fixed
    // buses it solves as PQ (sw_to_pq_: they join the reserved switchable set
    // exactly like a generator contingency's) and the PQ buses it holds PV at
    // a given |V| (sw_to_pv_: Q row pinned, |V| re-seeded). The injection side
    // (the limit a switched bus' machines produce, the frozen Q a released
    // machine no longer injects) is the caller's, through set_injections.
    // =========================================================================
    std::vector<std::vector<int>>                    sw_to_pq_;
    std::vector<std::vector<std::pair<int, double>>> sw_to_pv_;
    // per row, (controller, Q pu) of the VoltageControl controllers held at a
    // fixed reactive injection (set_vc_controller_pins); empty = none
    std::vector<std::vector<std::pair<int, double>>> sw_vc_pins_;
    // the final pins of row r: the held controllers it does not release, then the
    // caller's (set_vc_controller_pins); validated (see there)
    std::vector<std::pair<int, double>> _row_vc_pins(int r) const;
    // per row, the held controllers (lightsim2grid's set_hold_frozen_regulators)
    // released there: every other row pins them at their frozen output
    std::vector<std::vector<int>>                    sw_vc_release_;
    bool has_switches_   = false;
    bool has_vc_pins_    = false;
    bool has_vc_release_ = false;
    // set_v_init_from_ptr: rows held in ScenarioSweepDeviceData::d_V_init_orig
    bool has_v_init_ = false;
    int  v_init_rows_ = 0;
    bool switches_dirty_ = false;
    // per-row skip masks of the reactive / release plans' entries (uint8,
    // (n_rows x n_entries) row-major; empty = none), see set_bus_q_row_skip
    std::vector<unsigned char> bus_q_row_skip_, gen_pv_release_row_skip_;
    int  bus_q_row_skip_cols_ = 0, gen_pv_release_row_skip_cols_ = 0;
    bool bus_q_row_skip_dirty_ = false, gen_pv_release_row_skip_dirty_ = false;
    // the release skip mask the driver got last (the caller's plus the SVCs the rows trip)
    std::vector<unsigned char> gr_skip_last_;

    // =========================================================================
    // redistribute_slack (lightsim2grid PR #216, see slack_redistribution.hpp):
    // the OLF-style pre-pass of what each row loses, recomputed every run().
    // slack_rd_ is the participants snapshot (bridge, or array mode);
    // gen_p_rows_ the per-row generator set-points (set_gen_p_rows, MW, (n_rows
    // x n_gen); empty = the grid's own); slack_rows_ the last run's per-row
    // result (the report and the physical checks read it). rd_applied_ says
    // the live source carries pre-pass data (so that turning the flag off on a
    // hot run puts the plain weights back).
    // =========================================================================
    bool                    redistribute_slack_ = false;
    std::shared_ptr<outer::OuterHook> outer_;   // see set_outer_model
    SlackRedistributionData slack_rd_;
    bool                    has_slack_rd_ = false;
    RealMatRM               gen_p_rows_;
    std::vector<slack_redistribution::RowResult> slack_rows_;
    // with the outer loops: per row, what it loses (MW, NaN: nothing), which its
    // DistributedSlack loop shares (outer::RowOverrides::lost_p_mw)
    std::vector<double> row_lost_p_mw_;
    bool                    rd_applied_ = false;
    // The saturated units of every row, handed in by a caller that ran the
    // pre-pass itself (BatchPowerFlow, whose Sbus already carries the
    // correction): only the row weights are rebuilt from them.
    std::vector<std::vector<int>> ext_sat_units_;
    bool                    has_ext_sat_ = false;
    // ... and, with the outer loops, what each row loses (MW, NaN: nothing), which
    // takes the place of row_lost_p_mw_ (BatchPowerFlow, whose injections are on the
    // device where the pre-pass cannot read them)
    std::vector<double>     ext_lost_p_mw_;
    bool                    has_ext_lost_ = false;
    bool                    rd_gp_last_ = false;   // the gen-P check got pre-pass targets last run
    // ScenarioSweep set_gen_slack_weights / set_storage_slack_weights (lightsim2grid PR #303):
    // per row, the raw slack weights of some units (set_slack_weight_rows); slack_w_applied_
    // whether the live source holds weights built from them
    SlackWeightRows         slack_w_rows_;
    bool                    slack_w_applied_ = false;
    // the active-power check's copy on the driver is behind slack_w_rows_ (uploaded by the next
    // run with the check on; a new driver always uploads them)
    bool                    slack_w_rows_dirty_ = false;
    // lightsim2grid's _check_slack_weight_rows: a positive weight only to a connected unit on a
    // bus sharing the grid's slack (the slack column has entries there only), or that the row
    // disconnects; and one the redistribute_slack pre-pass data and the active-power check's
    // plan list, when they are in use (data set explicitly may lack it). Throws
    // std::invalid_argument
    void _check_slack_weight_rows() const;

    Eigen::SparseMatrix<eigen_cplx_type> Ybus_cm_;
    CplxVect        Vinit_, Sbus_;
    Eigen::VectorXi slack_ids_, pv_, pq_;
    int    max_iter_base_   = 10;
    double tol_base_        = 1e-6;
    int    device_          = -1;
    bool   presolved_v_     = false;
    bool   debug_base_case_ = false;
    std::unique_ptr<LedgerData> base_ledger_;   // null in array/tuple mode

    // Automatic reference slack (lightsim2grid's _select_ref_slack_and_masks,
    // see choose_reference_bus): with handle_disconnected_grid, the angle
    // reference is the participant stranded by the fewest rows, moved into the
    // ledger (move_reference) and the base state rebuilt when it changes.
    // grid_ref_bus_ is the grid's own, ref_bus_ the one base_state_ was built
    // with; the choice is cached until the topology changes.
    bool auto_reference_slack_ = false;
    int  forced_ref_bus_       = -1;   // solver bus a caller pinned (-1: none)
    int  grid_ref_bus_         = -1;
    int  ref_bus_              = -1;
    int  auto_ref_choice_      = -1;
    bool auto_ref_valid_       = false;

    // Host-side flow result storage (filled by compute_flows()).
    RealVect h_or_amps_;
    RealVect h_ex_amps_;

    // Base-case NR time captured at construction (before run() is called).
    double t_base_case_ms_ = 0.;

    // Host-side preprocessing time for the per-unit Sbus build (run()).
    double t_sbus_build_ms_ = 0.;

    // Timings from the most recent run()/compute_flows(). Mutable so the const
    // accessors can record their own D→H transfer time.
    mutable BatchTimings timings_;

    // =========================================================================
    // Constructor — runs base-case NR to convergence.
    // =========================================================================
    ScenarioSweepSession(
        const Eigen::SparseMatrix<eigen_cplx_type>& Ybus,
        Eigen::Ref<const CplxVect>                  Vinit,
        Eigen::Ref<const CplxVect>                  Sbus,
        Eigen::Ref<const Eigen::VectorXi>           slack_ids,
        Eigen::Ref<const RealVect>                  slack_weights,
        Eigen::Ref<const Eigen::VectorXi>           pv,
        Eigen::Ref<const Eigen::VectorXi>           pq,
        int    batch_size,
        int    nb_iter,
        int    max_iter_base = 10,
        double tol_base      = 1e-6,
        int    device        = -1,
        const LedgerData* ledger = nullptr,
        bool   presolved_v   = false,
        ReorderingAlg reordering_alg = ReorderingAlg::Default,
        MatchingAlg matching_alg = MatchingAlg::None,
        PivotEpsilonAlg pivot_epsilon_alg = PivotEpsilonAlg::Default,
        int ir_n_steps = 0,
        bool   debug_base_case = false,
        bool   scaling_max_voltage_change = false,
        double max_dVa = 0.5,
        double max_dVm = 0.1
    );

    // =========================================================================
    // set_branch_data — store host copies of π-model admittances. Must be
    // called before set_topology() and before compute_flows().
    // =========================================================================
    void set_branch_data(
        Eigen::Ref<const Eigen::VectorXi> branch_from,
        Eigen::Ref<const Eigen::VectorXi> branch_to,
        Eigen::Ref<const CplxVect>        yff_eff,
        Eigen::Ref<const CplxVect>        yft_eff,
        Eigen::Ref<const CplxVect>        ytf_eff,
        Eigen::Ref<const CplxVect>        ytt_eff,
        Eigen::Ref<const RealVect>        bus_vn_kv,
        double sn_mva
    );

    // =========================================================================
    // set_injections — store the (n_scenarios × n_bus) physical-unit
    // injection arrays. Must be called before run(). Fixes n_scenarios().
    // =========================================================================
    void set_injections(
        Eigen::Ref<const Eigen::Matrix<eigen_real_type, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> p_mw,
        Eigen::Ref<const Eigen::Matrix<eigen_real_type, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> q_mvar,
        double sn_mva
    );

    // =========================================================================
    // set_injections_device — the device path of set_injections(): d_ptr is a
    // (n_scen × n_bus) row-major PER-UNIT complex buffer (the build's
    // cudaComplexType) on this session's device, e.g. a torch tensor handed
    // over through DLPack (see dlpack_export.cu). One D2D copy into the
    // canonical original-order buffer; producer_stream (a cudaStream_t
    // handle, 0 = none) is waited on through an event first, and the copy is
    // host-synchronized before returning so the caller may free/reuse the
    // source immediately. Fixes n_scenarios().
    // =========================================================================
    void set_injections_device(const void* d_ptr, int n_scen, int n_bus,
                               std::uintptr_t producer_stream);

    // =========================================================================
    // set_topology — one branch-id list per scenario (lines-then-trafos),
    // row-aligned with set_injections(). Requires set_branch_data() first.
    // Optional: if never called, run() defaults every scenario to "no
    // branches tripped".
    // =========================================================================
    void set_topology(const std::vector<std::vector<int>>& branch_ids_per_scenario);

    // =========================================================================
    // set_skipped_rows — (n_scenarios,) bool, row-aligned with
    // set_injections(): True drops that row from the batch as NOT SIMULATED
    // (NaN voltage / residual, disconnected flag = 1, GRID/NOT_SIMULATED
    // violation) without touching the graph. Used by the Python facades for a
    // row whose connected generators on one bus carry different voltage
    // set-points (no V satisfies both). clear_skipped_rows() drops the mask.
    // =========================================================================
    void set_skipped_rows(const std::vector<char>& mask);
    void clear_skipped_rows();
    bool has_skipped_rows() const { return has_skip_; }

    // =========================================================================
    // set_gen_v -- see InjectionSweepSession::set_gen_v's doc (identical
    // semantics: NOT fed into Sbus, only re-seeds |V| at each generator's own
    // Vm-fixed bus right before that scenario's solve; a disconnected,
    // reactive-only, or remotely voltage-regulating generator's column is
    // silently ignored). May be called repeatedly, and in either order
    // relative to set_injections().
    // =========================================================================
    void set_gen_v(
        Eigen::Ref<const Eigen::Matrix<eigen_real_type, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> gen_v,
        Eigen::Ref<const Eigen::VectorXi> gen_bus);

    // Device path of set_gen_v(): d_ptr is a (n_scen × n_gen) row-major real
    // buffer (the build's cuda_real_type) on this device; the Vm-fixed column
    // filter is derived from gen_bus on the host (cheap, O(n_gen)) and the
    // selected columns are gathered on the device at run(). Same stream /
    // sync contract as set_injections_device.
    void set_gen_v_device(const void* d_ptr, int n_scen, int n_gen,
                          Eigen::Ref<const Eigen::VectorXi> gen_bus,
                          std::uintptr_t producer_stream);

    // Drop any gen_v override: every row keeps the grid's base-case voltage
    // again (the state before set_gen_v was ever called).
    void clear_gen_v();

    // =========================================================================
    // set_gen_contingency_data — per-generator snapshot (bridge factory only;
    // see gen_contingency_data.hpp). Enables set_contingency_gens().
    // =========================================================================
    void set_gen_contingency_data(const GenContingencyData& data);

    // =========================================================================
    // redistribute_slack (lightsim2grid PR #216, see slack_redistribution.hpp):
    // share what each row loses -- the generators it disconnects, the island
    // it cuts off in handle_disconnected_grid mode -- on the remaining slack
    // units BEFORE the solve, OLF-style (bounded by [min_p, max_p], never
    // crossing 0 MW), the saturated units leaving that row's distributed
    // slack. Off by default; a flag change takes effect on the next run()
    // without any rebuild. Needs set_slack_redistribution_data (the bridge
    // factory sets it), the distributed slack, host injections
    // (set_injections), and a strategy other than direct_base_case_factors.
    // set_gen_p_rows: the per-row generator set-points the pre-pass reads
    // (MW, (n_scenarios x n_gen); an empty matrix = the grid's own).
    // =========================================================================
    void set_redistribute_slack(bool v) { redistribute_slack_ = v; }
    bool get_redistribute_slack() const { return redistribute_slack_; }

    // =========================================================================
    // Automatic reference slack (lightsim2grid PR #216's batch rule): with
    // handle_disconnected_grid and the distributed slack, the angle reference
    // becomes the slack participant stranded by the fewest rows (ties: higher
    // weight, then lower bus) -- fewer rows skipped for stranding it. A change
    // moves the reference in the ledger and rebuilds the base state (the next
    // run is cold); the solution is the same, the angles shift by a constant.
    // forced_reference_bus (solver id, -1 none) is kept whatever the counts
    // (lightsim2grid's LSGrid::set_reference_slack_bus; the bridge sets it).
    // reference_bus: the one the current base state uses.
    // =========================================================================
    void set_auto_reference_slack(bool v) { auto_reference_slack_ = v; auto_ref_valid_ = false; }
    bool get_auto_reference_slack() const { return auto_reference_slack_; }
    void set_forced_reference_bus(int b) { forced_ref_bus_ = b; auto_ref_valid_ = false; }
    int  get_forced_reference_bus() const { return forced_ref_bus_; }
    int  reference_bus() const { return ref_bus_; }
    void set_slack_redistribution_data(const SlackRedistributionData& data);
    bool has_slack_redistribution_data() const { return has_slack_rd_; }
    void set_gen_p_rows(Eigen::Ref<const RealMatRM> gen_p);
    SlackRedistributionReport get_slack_redistribution_report() const;
    // ScenarioSweep set_gen_slack_weights / set_storage_slack_weights (lightsim2grid PR #303):
    // per row, the raw distributed-slack weight of some units (container ids, one column each
    // in a (n_rows x n_ids) matrix; NaN keeps the unit's own, 0 takes it out of the row's
    // slack, a positive value makes a connected unit a participant). The values of the
    // Jacobian's slack column change, not its pattern: the buses sharing the slack stay the
    // grid's, and run() refuses a positive weight to a unit on another bus. The
    // redistribute_slack pre-pass, the generator active-power check and the outer loops'
    // DistributedSlack loop share with them too. Replaces the previous set; both families
    // empty clears it.
    void set_slack_weight_rows(Eigen::Ref<const Eigen::VectorXi> gen_ids,
                               Eigen::Ref<const SlackWeightRows::Mat> gen_w,
                               Eigen::Ref<const Eigen::VectorXi> sto_ids,
                               Eigen::Ref<const SlackWeightRows::Mat> sto_w);
    bool has_slack_weight_rows() const { return !slack_w_rows_.empty(); }
    const SlackWeightRows& slack_weight_rows() const { return slack_w_rows_; }

    // The same pre-pass run by the CALLER (BatchPowerFlow: it needs the
    // correction inside its autograd graph, so it adds it to the Sbus it hands
    // in through set_injections_dlpack): per row (ORIGINAL order), the units
    // (indices into the slack participants of set_slack_redistribution_data)
    // its pre-pass saturated -- they leave that row's distributed slack. Takes
    // the place of redistribute_slack's own pre-pass (which must be off);
    // clear_external_slack_saturation drops it.
    void set_external_slack_saturation(const std::vector<std::vector<int>>& sat_units_per_row);
    void clear_external_slack_saturation() { ext_sat_units_.clear(); has_ext_sat_ = false; }
    // With the outer loops, the caller's measure of what each row loses (MW, generator
    // convention, ORIGINAL order, NaN: nothing), for the rows' DistributedSlack loop to
    // share (outer::RowOverrides::lost_p_mw). Takes the place of redistribute_slack's
    // own measure (which must be off); clear_external_lost_p drops it.
    void set_external_lost_p(const std::vector<double>& lost_p_mw);
    void clear_external_lost_p() { ext_lost_p_mw_.clear(); has_ext_lost_ = false; }

    // The masked (stranded) solver buses and the "not simulated" flag each row
    // of `branch_ids_per_row` would get, computed on a copy (host only, the
    // session untouched) with the session's handle_disconnected_grid mode --
    // what a caller running the pre-pass itself needs BEFORE handing in its
    // injections. Returns (disconnected [n_rows], masked buses per row).
    std::pair<std::vector<int>, std::vector<std::vector<int>>>
    preview_row_masks(const std::vector<std::vector<int>>& branch_ids_per_row) const;

    // =========================================================================
    // set_contingency_gens — (n_scenarios × n_gen) bool mask, row-aligned with
    // set_injections()/set_topology(): True disconnects that generator for
    // that row. Mirrors lightsim2grid's ScenarioSweep::set_contingency_gens:
    //   • the injection side (its P, and its target Q when it does not
    //     regulate voltage, leaving Sbus) is the CALLER's job (the Python
    //     facade does it in set_injections_from_elements);
    //   • the labelling side is done here: when the LAST generator locally
    //     regulating a bus is off, that bus turns PQ for the row (its
    //     reserved Q row is released; still-PV rows identity-pin it);
    //   • the distributed slack is re-weighted per row without the
    //     disconnected participants (the slack BUS SET never changes).
    // Refuses a generator regulating a remote bus or standing on a bus a
    // control group holds (VoltageControl owns those rows/columns). Only
    // stores the mask; the structure is derived (and the base state rebuilt
    // if needed) by the next run().
    // =========================================================================
    void set_contingency_gens(Eigen::Ref<const BoolMat> mask);

    // =========================================================================
    // set_contingency_shunts / set_contingency_loads — row i, column j True:
    // row i disconnects shunt / load j (n_scenarios x n_shunt / n_load). A shunt
    // is an admittance: its diagonal Ybus coefficient joins the row's patch (needs
    // set_element_trip_data, the bridge factory sets it); refused with the outer
    // loops for a shunt that regulates a voltage. A load is an injection: the
    // CALLER takes it out of the row's Sbus (set_injections*); the mask given here
    // is what the outer loops' view of the row reads (TransformerVoltageControl).
    // =========================================================================
    void set_element_trip_data(const ElementTripData& data) { trip_data_ = data; has_trip_data_ = true; }
    bool has_element_trip_data() const { return has_trip_data_; }
    void set_contingency_shunts(Eigen::Ref<const BoolMat> mask);
    void set_contingency_loads(Eigen::Ref<const BoolMat> mask);
    // lightsim2grid PR #292: (n_scenarios x n_element) bool, True = the row disconnects it
    void set_contingency_sgens(Eigen::Ref<const BoolMat> mask);
    void set_contingency_storages(Eigen::Ref<const BoolMat> mask);
    void set_contingency_svcs(Eigen::Ref<const BoolMat> mask);
    void set_contingency_hvdcs(Eigen::Ref<const BoolMat> mask);
    bool has_more_trips() const { return has_more_off_; }
    // (n_scenarios x n_bus) MW and MVAr each row's tripped static generators, storage units,
    // SVCs and hvdc stations add to its injection (the facade adds it to set_injections')
    std::pair<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>,
              Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
    more_trips_injection_delta() const;
    // per row, why the batch left it out ("": it did not), set by run()
    const std::vector<std::string>& get_batch_unsupported_reasons() const { return row_unsupported_; }
    // ScenarioSweep set_line_parameters / set_trafo_parameters (lightsim2grid PR #303): the
    // branches whose parameters rows change, with the block those parameters stamp (y11 y12
    // y21 y22 pu, 4 per entry, Kron-reduced for the branch's end statuses: the bridge's
    // branch_param_blocks). Each row's Ybus is patched by value on the entries the branch
    // already has (one cuDSS analysis for the batch), and its flows and current check read
    // the row's block. A row tripping the branch ignores them. With the outer loops, a row
    // changing a transformer a TransformerVoltageControl / PhaseControl loop regulates is left
    // out (row_unsupported_). Replaces the previous set; empty clears it. Needs
    // set_branch_data().
    void set_branch_param_blocks(const std::vector<int>& rows, const std::vector<int>& branches,
                                 const std::vector<std::complex<double>>& y, int n_rows);
    bool has_branch_params() const { return has_branch_params_; }

    // =========================================================================
    // set_pv_pq_switches — the labelling side of one reactive-limit outer-loop
    // pass, row-aligned with set_injections() (n_scenarios entries each, in
    // ORIGINAL row order):
    //   to_pq[r] : Vm-fixed buses (a local PV / slack bus, not one a
    //              VoltageControl group holds) that row r solves as PQ -- they
    //              get a reserved Vm column + Q equation like a generator
    //              contingency's (one base-state rebuild when the union
    //              changes), every other row keeping them PV;
    //   to_pv[r] : (bus, |V| pu) of PQ buses (a Vm unknown and a Q equation in
    //              the base ledger, no VoltageControl group) that row r holds
    //              PV: its Q row is identity-pinned and |V| re-seeded to the
    //              value before the solve.
    // The injections are the caller's (the Q the switched machines produce at
    // their limit, the frozen Q a released one no longer injects). A change is
    // a warm source rebuild. clear_pv_pq_switches drops them.
    // =========================================================================
    void set_pv_pq_switches(const std::vector<std::vector<int>>& to_pq,
                            const std::vector<std::vector<std::pair<int, double>>>& to_pv);
    void clear_pv_pq_switches();
    bool has_pv_pq_switches() const { return has_switches_; }

    // The VoltageControl side of the same pass, row-aligned with set_injections():
    // pins[r] lists (controller index, reactive injection pu, generator
    // convention) of the generator controllers row r holds at a fixed Q -- a
    // group whose controllers reached a reactive limit (each other controller's
    // sharing row, and the group's voltage row for its first one, are rewritten
    // by value; the structure is unchanged). With lightsim2grid's held
    // controllers pinned too (below), a row whose pins reach a group's first
    // controller must pin every controller of that group (checked at run()).
    // A change is a warm source rebuild. clear_vc_controller_pins drops them.
    void set_vc_controller_pins(const std::vector<std::vector<std::pair<int, double>>>& pins);
    void clear_vc_controller_pins();
    // lightsim2grid's held controllers (LedgerData::vc_held) are pinned at their
    // frozen output on every row; releases[r] lists the ones row r releases (they
    // then take part in their group like any controller). Only held controllers
    // can be listed. A change is a warm source rebuild.
    void set_vc_controller_releases(const std::vector<std::vector<int>>& releases);
    void clear_vc_controller_releases();
    std::vector<int>    vc_ctrl_held() const;
    std::vector<double> vc_ctrl_q_held() const;

    // The VoltageControl groups of the base ledger, per controller (bus, kind:
    // 0 GEN / 1 SVC / 2-3 HVDC station, group, element id) and per group
    // (first controller, count, regulated bus, v_set pu); all empty without a
    // ledger.
    std::vector<int>    vc_ctrl_bus() const;
    std::vector<int>    vc_ctrl_kind() const;
    std::vector<int>    vc_ctrl_group() const;
    std::vector<int>    vc_ctrl_elem_id() const;
    std::vector<int>    vc_grp_start() const;
    std::vector<int>    vc_grp_count() const;
    std::vector<int>    vc_reg_bus() const;

    // Per-row skip masks of the reactive-capability / release plans' entries
    // ((n_scenarios x n_entries) bool, True = that entry is not checked on
    // that row; an empty matrix drops the mask): the outer loop's second pass
    // does not check a bus it switched to PQ at its limit for LOW_Q / HIGH_Q,
    // nor a machine it released for its release. Validated against the plan
    // at run().
    void set_bus_q_row_skip(Eigen::Ref<const BoolMat> mask);
    void set_gen_pv_release_row_skip(Eigen::Ref<const BoolMat> mask);

    // Device pointers of the last run's results (row-major (n_scenarios x
    // n_bus) complex voltages / (n_scenarios,) residuals, ORIGINAL row order),
    // for a caller copying rows into another session (0 before run()).
    std::uintptr_t v_results_ptr() const;
    std::uintptr_t residuals_ptr() const;
    // Rows of the result buffers those point to (0 before run()).
    int result_rows() const;

    // Per-row starting voltages, row-aligned with set_injections(): row i
    // starts from row src_rows[i] of a row-major (* x n_bus) complex device
    // buffer (e.g. ContingencyAnalysisSession::v_results_ptr), copied at once;
    // a non-finite entry (a bus that solve masked) starts from the base case.
    // The reactive-limit outer loop's second pass continues each contingency
    // from its first-pass solution this way. A hot change (no source rebuild).
    // clear_v_init: back to the base-case V.
    // The source holds n_src_rows rows of n_bus_src buses: every source row is
    // checked against it.
    void set_v_init_from_ptr(std::uintptr_t d_V_src, const std::vector<int>& src_rows,
                             int n_src_rows, int n_bus_src);
    void clear_v_init();
    bool has_v_init() const { return has_v_init_; }

    // Current augmented Jacobian dimension of the base state (grows by one per
    // reserved switchable bus) and the reserved buses themselves -- lets a
    // caller observe when run() rebuilt the base state.
    int              dim_J() const;
    std::vector<int> get_reserved_buses() const { return reserved_buses_; }
    std::vector<std::vector<int>> get_row_pv_to_pq() const { return row_pv_to_pq_; }

    // VoltageControl structure a gen_v gradient needs: the group regulating
    // each bus (-1: none), each group's bordered voltage row in J, its base
    // set-point, whether it holds a member no gen_v column can move (SVC /
    // hvdc station: its v_set is pinned), and per row of the last run() the
    // groups handle_disconnected_grid stranded (their voltage row no longer
    // depends on v_set).
    std::vector<int>    vc_group_of_bus() const;
    std::vector<int>    vc_v_row_of_group() const;
    std::vector<double> vc_v_set() const;
    std::vector<int>    vc_group_has_fixed_member() const;
    std::vector<std::vector<int>> get_row_stranded_vc_groups() const;
    bool             has_gen_contingency() const { return has_gen_off_; }

    // =========================================================================
    // run — solves every scenario. A scenario whose topology change
    // disconnects the grid is skipped (NaN residual/voltage) — unless
    // handle_disconnected_grid_ is set, in which case only scenarios stranding
    // the angle reference or a controller bus are left as NaN (the rest solve
    // on their largest connected component, masked buses reported as NaN).
    //
    // Three paths, decided against the live driver (see
    // ScenarioSweepDriverConfig):
    //   cold : no driver yet, or its shape/config changed (n_scenarios,
    //          batch_size, strategy, cuDSS config, base state, ...) → build a
    //          new BatchPfDriver<ScenarioSweepBatch> (allocation + cuDSS
    //          ANALYSIS + first FACTORIZATION on the first iteration).
    //   warm : only the topology / generator mask changed → new
    //          ScenarioSweepBatch (CPU connectivity + patches) swapped into
    //          the live driver; no analysis, REFACTORIZATION only.
    //   hot  : only injections / gen_v changed → one device gather of the new
    //          rows; nothing else touched.
    // The result buffers (v_results_dlpack) are then overwritten IN PLACE
    // across runs (they only move on a cold rebuild).
    // =========================================================================
    void run();

    // =========================================================================
    // solve_JT_batch — batched adjoint (see BatchPfDriver::solve_JT_batch;
    // pointer arguments are device buffers of the documented shapes, nullptr
    // where optional). After a chunked run(): requires it to have been made
    // with keep_final_jacobian_ = true (alias mode) or an external J snapshot.
    // After a continuous one: J is rebuilt from the converged V (d_V_ext_orig,
    // else the run's own results) and this run's batch source; J / Ybus
    // snapshots are refused. Builds the transposed system lazily on the first
    // call.
    // =========================================================================
    void solve_JT_batch(const void* d_rhs_orig, const void* d_J_ext,
                        bool want_gen_v_grad,
                        const void* d_Ybus_ext, const void* d_V_ext_orig,
                        std::uintptr_t producer_stream);

    // Adjoint / structure accessors (see the bindings for the shapes).
    bool adjoint_ready() const;
    int  capacity()      const;   // live driver's chunk capacity (0 before run())
    int  n_active()      const;   // rows actually solved by the last run()
    int  nnz_J()         const;
    int  nnz_Y()         const;
    std::vector<int> p_row_of_bus()     const;
    std::vector<int> q_row_of_bus()     const;
    std::vector<int> theta_col_of_bus() const;
    std::vector<int> vm_col_of_bus()    const;
    std::vector<int> is_vm_fixed_bus()  const;
    Eigen::VectorXi  get_active_to_orig() const;
    std::pair<std::vector<int>, std::vector<int>> j_skeleton() const;   // (outer, inner)

    // =========================================================================
    // compute_flows — branch flows for ALL scenarios at once from
    // d_V_results; each scenario's own tripped branches are zeroed
    // device-side. Requires run() and set_branch_data().
    // =========================================================================
    void compute_flows();

    // =========================================================================
    // compute_limit_violations
    // Opt-in fused per-chunk voltage/current/divergence check (mirrors
    // ContingencyAnalysisSession's flag of the same name). When enabled,
    // requires set_branch_data() and set_limits() to have been called before
    // run(); the check then runs on-device, per chunk, writing only a
    // bounded O(n_scenarios * violation_capacity) compact buffer.
    // Changing the flag is a no-op if unchanged; otherwise it clears any
    // previously computed violation results.
    // =========================================================================
    bool get_compute_limit_violations() const { return compute_limit_violations_; }
    void set_compute_limit_violations(bool val) {
        if (val == compute_limit_violations_) return;
        compute_limit_violations_ = val;
        has_violations_result_ = false;
    }

    // =========================================================================
    // set_limits
    // Configure per-bus voltage (kV, solver numbering) and per-branch current
    // (kA, lines-then-trafos) limits for compute_limit_violations. NaN = not
    // configured for that element. n_lines splits the lines-then-trafos
    // branch ordering for LimitViolation.element_type/element_id
    // de-concatenation. Required before run() when compute_limit_violations
    // is True.
    // =========================================================================
    void set_limits(
        Eigen::Ref<const RealVect> bus_vmin_kv,
        Eigen::Ref<const RealVect> bus_vmax_kv,
        Eigen::Ref<const RealVect> branch_limit_a1_ka,
        Eigen::Ref<const RealVect> branch_limit_a2_ka,
        int n_lines);

    // =========================================================================
    // set_violation_cutoffs  (lightsim2grid's set_violation_increase_thresholds)
    // What a violation the base case ("n") already has must pass to be reported
    // again by compute_limit_violations: per bus, LOW_VOLTAGE when |V| (kV) <
    // bus_low_kv and HIGH_VOLTAGE when > bus_high_kv; per branch side (lines-
    // then-trafos), CURRENT when its kA > branch_side*_ka. +inf / -inf where
    // "n" has no such violation. The facades compute them from the "n" records
    // and the thresholds (contingency_analysis/_violation_increase.py). Four
    // empty arrays clear them. Takes effect on the next run().
    // =========================================================================
    void set_violation_cutoffs(
        Eigen::Ref<const RealVect> bus_low_kv,
        Eigen::Ref<const RealVect> bus_high_kv,
        Eigen::Ref<const RealVect> branch_side1_ka,
        Eigen::Ref<const RealVect> branch_side2_ka);

    // =========================================================================
    // Metadata accessors
    // =========================================================================
    int n_scenarios() const;
    int n_bus() const;
    int n_branches() const;

    // =========================================================================
    // Result accessors — synchronous D→H copy on demand.
    // =========================================================================
    CplxVect get_V_results()  const;   // (n_scenarios * n_bus,)      complex
    RealVect get_residuals()  const;   // (n_scenarios,)               real
    // Per-row outcome of the last run(): Newton iterations run and RowStatus
    // (contingency/row_status.hpp), (n_scenarios,); empty before any run().
    Eigen::VectorXi get_row_iterations() const;
    Eigen::VectorXi get_row_status()     const;
    RealVect get_or_amps()    const;   // (n_scenarios * n_branches,) real
    RealVect get_ex_amps()    const;   // (n_scenarios * n_branches,) real
    BatchTimings get_timings() const;  // run() timings + cumulative adjoint counters
    // The run options report (docs/dev_notes/run_options.md): the Python side stores the last
    // run's records in its timings, and reads back what the live driver's solver applied
    // (valid = false before the first run).
    void set_run_options(std::vector<OptionRecord> records, std::vector<std::string> warnings)
    {
        timings_.options = std::move(records);
        timings_.options_warnings = std::move(warnings);
    }
    LinearSolverApplied get_linear_solver_applied() const;
    // What the live driver's last run did with its continuous tail (valid = false: no run)
    TailApplied get_tail_applied() const;
    // The last run's diagnostics (diagnostics.hpp), taken from the driver's batch solvers and the
    // outer-loop model (their counters reset) into its timings; called right after the run.
    std::vector<DiagnosticEntry> collect_diagnostics();

    // Per-scenario disconnected flag (1 == topology change islanded the grid,
    // scenario skipped/NaN; 0 == solved). Size n_scenarios(); empty before
    // run() has been called.
    Eigen::VectorXi get_disconnected() const;

    // =========================================================================
    // compute_limit_violations result accessors — synchronous D→H copy on
    // demand, all cheap (O(n_scenarios * violation_capacity) or
    // O(n_scenarios)). Throw if run() hasn't been called with
    // compute_limit_violations=True.
    // =========================================================================
    Eigen::VectorXi get_violation_element_type() const;
    Eigen::VectorXi get_violation_element_id()   const;
    Eigen::VectorXi get_violation_side()         const;
    Eigen::VectorXi get_violation_type()         const;
    RealVect        get_violation_value()        const;
    RealVect        get_violation_limit()        const;
    Eigen::VectorXi get_violation_count()        const;
    Eigen::VectorXi get_violation_truncated()    const;

    // TRUE, uncapped per-type violation totals (independent of
    // violation_capacity/K, unlike get_violation_count() above which is
    // capped at K): -1 = not simulated, else the exact count.
    Eigen::VectorXi get_violation_count_low_voltage()  const;
    Eigen::VectorXi get_violation_count_high_voltage() const;
    Eigen::VectorXi get_violation_count_current()      const;

    // =========================================================================
    // Post-solve PHYSICAL checks (opt-in, see contingency/physical_checks_data
    // .hpp): the per-bus reactive capability (compute_physical_violations,
    // lightsim2grid PR #206 parity) and the droop hvdc P-saturation
    // (compute_physical_violations). Flags / tolerances / capacities live on
    // physical_checks(); mutable, taken into account at the next run().
    // set_bus_q_capability() hands in the plan the reactive check needs (built
    // by lightsim2grid's own build_bus_q_plan through the bridge, or by the
    // caller in array mode). The get_* accessors are synchronous D->H copies
    // and throw unless the last run() had the corresponding flag on.
    // =========================================================================
    // =========================================================================
    // Outer loops (outer/outer_hook.hpp; docs/dev_notes/continuous_batching.md
    // Part B): the model deciding on every row, built by the bridge off an
    // NROuter_* grid (its session is built on that grid's own ledger). With it,
    // run() needs the continuous schedule and refuses what the first version
    // leaves out (generator contingencies, handle_disconnected_grid, gen_v,
    // redistribute_slack, the reactive-limit switches, the physical checks, a
    // strategy other than direct_refactor_every). The rows start from the
    // grid's voltages, their loops from the grid's state.
    // =========================================================================
    void set_outer_model(std::shared_ptr<outer::OuterHook> model) { outer_ = std::move(model); }
    bool has_outer_model() const { return static_cast<bool>(outer_); }
    const outer::OuterHook* outer_model() const { return outer_.get(); }

    PhysicalChecksConfig&       physical_checks()       { return phys_; }
    const PhysicalChecksConfig& physical_checks() const { return phys_; }
    void set_bus_q_capability(const BusQPlanData& plan);
    BusQViolationsResult  get_bus_q_violations()    const;
    BusQViolationsResult  get_bus_q_violations_n()  const;
    HvdcPViolationsResult get_hvdc_p_violations()   const;
    HvdcPViolationsResult get_hvdc_p_violations_n() const;
    // The per-machine active-power check of the distributed slack (lightsim2grid's
    // GenPCheck.hpp: generators AND storage units, LOW_P / HIGH_P). The plan is
    // OPTIONAL (unset = nothing was given active limits = nothing to report).
    void set_gen_p_capability(const GenPPlanData& plan);
    GenPViolationsResult  get_gen_p_violations()    const;
    GenPViolationsResult  get_gen_p_violations_n()  const;
    // The PQ -> PV release check of the generators a caller flagged as pinned at
    // a reactive limit (lightsim2grid's GenPvReleaseCheck.hpp, PR #216:
    // LOW_VOLTAGE_AT_MIN_Q / HIGH_VOLTAGE_AT_MAX_Q on a GENERATOR). The plan is
    // OPTIONAL (unset = nothing flagged = nothing to report).
    void set_gen_pv_release_capability(const GenPvReleasePlanData& plan);
    GenPvReleaseViolationsResult get_gen_pv_release_violations()   const;
    GenPvReleaseViolationsResult get_gen_pv_release_violations_n() const;
    // Per-row active set-points of the machines of that plan (MW, GENERATOR
    // convention, NaN = keep the grid's own), (n_rows x n_entries) with one
    // column per entry of the plan in its order, row-aligned with
    // set_injections: what a row's generator produces is ITS target plus its
    // share of the slack, and only the caller knows that target (the facades
    // fill it from set_injections_from_elements' gen_p). Left unset, every row
    // is checked against the base set-points. An empty matrix drops them.
    void set_gen_p_targets(Eigen::Ref<const RealMatRM> targets);
    // Per-row voltage targets of the machines of that plan (pu, NaN = keep the
    // grid's own), (n_rows x n_entries), one column per entry of the plan in
    // its order, row-aligned with set_injections: the target a flagged machine
    // would hold if released (the facades fill it from set_gen_v). An empty
    // matrix drops them.
    void set_gen_pv_release_targets(Eigen::Ref<const RealMatRM> targets);

    // Non-copyable, non-movable (owns CUDA resources via unique_ptr)
    ScenarioSweepSession(const ScenarioSweepSession&)            = delete;
    ScenarioSweepSession& operator=(const ScenarioSweepSession&) = delete;
    ScenarioSweepSession(ScenarioSweepSession&&)                 = delete;
    ScenarioSweepSession& operator=(ScenarioSweepSession&&)      = delete;

private:
    // (Re)build base_state_ + mask_cfg_ on the base ledger extended with the
    // given switchable buses (empty: the un-extended ledger). Drops solver_
    // first (it references *base_state_).
    void _build_base_state(const std::vector<int>& switchable_buses);

    // Snapshot of the settings the live driver depends on (see
    // ScenarioSweepDriverConfig).
    ScenarioSweepDriverConfig _current_config() const;

    // Make an external stream's pending work visible to `cs` (event record +
    // wait); 0 = nothing to wait for.
    static void _wait_producer(std::uintptr_t producer_stream, void* cs);

    // Derive, from gen_off_, the buses that lose every local controller per
    // row (row_pv_to_pq), the union of those (required, sorted, restricted to
    // buses that need a reserved Vm/Q pair), and the slack participants each
    // row disconnects (row_slack_off). All empty when no mask is set.
    void _prepare_gen_contingency(std::vector<int>&              required,
                                  std::vector<std::vector<int>>& row_pv_to_pq,
                                  std::vector<std::vector<int>>& row_slack_off) const;

    // Per-row distributed-slack weights, [n_scenarios * n_slack] in the base
    // state's participant order; empty when no row re-weights the slack.
    std::vector<cuda_real_type> _row_slack_weights(
        const std::vector<std::vector<int>>& row_slack_off) const;

    // redistribute_slack: the angle reference (the whole share when a row has
    // no participant left), the preconditions run() refuses without, and the
    // pre-pass of every row on the live source's masks.
    int  _reference_bus() const;
    int  _wanted_reference_bus();
    void _check_redistribute_slack() const;
    // the pre-pass of every row; with the outer loops, only what each row loses, into
    // row_lost_p_mw_ (an empty result: the DistributedSlack loop shares it)
    std::vector<slack_redistribution::RowResult> _slack_prepass();
};

#endif // SCENARIO_SWEEP_SESSION_HPP
