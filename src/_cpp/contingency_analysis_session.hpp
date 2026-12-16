// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#ifndef CONTINGENCY_ANALYSIS_SESSION_HPP
#define CONTINGENCY_ANALYSIS_SESSION_HPP

// =============================================================================
// contingency_analysis_session.hpp
//
// ContingencyAnalysisSession — stateful Python-facing solver that owns the
// full pipeline from base-case NR through contingency chunk loop.
//
// Lifecycle
// ---------
//   1. Construct → base-case NR runs immediately (AcPfNrState).
//   2. set_branch_data() → store host copies of π-model admittances.
//   3. build_contingencies(list[list[int]]) → convert branch IDs to Ybus
//      triplets; record which branches are tripped per contingency.
//   4. run() → solve() on the ContingencyAnalysisSolver; d_V_results /
//      d_residuals filled on device. The solver is built by the first run()
//      and KEPT while nothing that shapes it changes (see driver_cfg_).
//   5. compute_flows() → flows computed for ALL contingencies at once from
//      d_V_results; disconnected entries zeroed device-side.
//
// Device data stays resident between steps; callers pull results via
// get_V_results() / get_residuals() / get_or_amps() / get_ex_amps(),
// which each perform a synchronous D→H copy on demand.
//
// AcPfNrState and ContingencyAnalysisSolver are forward-declared to keep
// CUDA headers out of this file (they live in .cuh files).  The destructor
// is declared but not defaulted here; it is defined in the .cu file where
// the complete types are visible, enabling unique_ptr to call delete safely.
// =============================================================================

#include "dtypes.hpp"
#include "timing_utils.hpp"
#include "contingency_analysis_helper.hpp"
#include "contingency/physical_checks_data.hpp"  // PhysicalChecksConfig, BusQPlanData, *ViolationsResult
#include "contingency/row_status.hpp"           // BatchScheduling, RowStatus
#include "outer/outer_hook.hpp"                  // outer::OuterHook
#include "ledger_data.hpp"                      // LedgerData (the stored base ledger)
#include "slack_redistribution.hpp"              // SlackRedistributionData, slack_redistribution::RowResult
#include "element_trip_data.hpp"                 // ElementTripData
#include "gen_contingency_data.hpp"              // GenContingencyData
#include "reordering_alg.hpp"
#include "linear_solver.hpp"
#include "own_lu_config.hpp"
#include "matching_alg.hpp"
#include "pivot_epsilon_alg.hpp"
#include "contingency/batch_driver_config.hpp"   // BatchDriverConfig
#include "contingency/tail_config.hpp"

#include "Eigen/Core"
#include "Eigen/SparseCore"

#include <complex>
#include <cstdint>
#include <memory>

struct RowFeed;   // contingency/batch_pf_driver.cuh: the continuous schedule's row queue
#include <utility>
#include <tuple>
#include <vector>

// Forward-declare CUDA-dependent types to avoid pulling CUDA headers
// into any pure-C++ translation unit that includes this header.
//
// ContingencyAnalysisSolver is now a type alias for BatchPfDriver<ContingencyBatch>;
// the forward template declaration + alias is fully sufficient for
// std::unique_ptr<ContingencyAnalysisSolver> since the destructor is defined
// in the .cu where the complete type is visible.
struct AcPfNrState;
struct LedgerData;
struct ContingencyBatch;
struct ContingencyAnalysisDeviceData;   // session-owned device buffers (defined in the .cu)
template <typename BatchSource> struct BatchPfDriver;
using ContingencyAnalysisSolver = BatchPfDriver<ContingencyBatch>;

struct ContingencyAnalysisSession {

    // Destructor defined in .cu where AcPfNrState/ContingencyAnalysisSolver
    // are complete.
    ~ContingencyAnalysisSession();

    // =========================================================================
    // Owned GPU state
    // =========================================================================
    std::shared_ptr<AcPfNrState>               base_state_;   // shared: a v_base_dlpack() capsule co-owns it
    std::unique_ptr<ContingencyAnalysisSolver>  solver_;   // null until run(); then kept
    std::unique_ptr<ContingencyAnalysisDeviceData> dev_;
    // starting voltages by group: a streamed strategy's from its contingency's (set_streaming;
    // the buffer itself is in dev_)
    bool             has_v_groups_ = false;
    int              n_v_groups_   = 0;
    std::vector<int> v_group_of_row_;

    // =========================================================================
    // Driver persistence (see BatchDriverConfig): run() keeps solver_ -- its
    // allocations, block-diagonal structure, cuDSS ANALYSIS and factorization
    // state -- while the settings snapshot it was built with and the
    // contingency list are unchanged ("hot" run: only solve()). Any change
    // (a setting, build_contingencies()) builds a new one, as before.
    //   contingencies_generation_ : bumped by build_contingencies() and by
    //                               anything else the source is built from
    //                               (redistribute_slack and its data).
    //   base_state_generation_    : bumped by _build_base_state() (the
    //                               automatic reference slack moved).
    //   driver_build_counter_     : drivers built so far (observability).
    // =========================================================================
    BatchDriverConfig driver_cfg_;
    int contingencies_generation_ = 0;
    int base_state_generation_    = 0;
    int driver_build_counter_     = 0;
    BatchDriverConfig _current_config() const;

    // RowMajor Ybus copy — needed by resolve_indices in run()
    Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor> Ybus_rm_;

    // =========================================================================
    // Configuration (stored for run())
    // =========================================================================
    int        batch_size_      = 0;
    int        used_batch_size_ = 0;
    int        nb_iter_         = 0;
    int        refactor_period_ = 1;
    ContingencySolverType strategy_type_   = ContingencySolverType::DirectRefactorEvery;
    // Scheduling of the batch (see contingency/row_status.hpp): chunked (every
    // contingency runs nb_iter_ iterations) or continuous (nb_iter_ is each
    // contingency's budget, checked every nb_iter_per_round_ iterations
    // against tol_). Mutable, taken by the next run().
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
    // AcPfNrState AND the batch driver used by run() -- see AcPfNrState's own
    // doc. Computed PER BATCH SLOT (each contingency/scenario gets its own
    // alpha from its own max|dtheta|/max|dvm|, not a single alpha shared
    // across the whole chunk) -- a "hard" scenario is damped on its own
    // terms without over-damping the easy ones sharing its chunk.
    bool   scaling_max_voltage_change_ = false;
    double max_dVa_ = 0.5;
    double max_dVm_ = 0.1;

    // handle_disconnected_grid: when true, a contingency that splits the grid is
    // solved on its largest connected component (the rest is frozen and reported
    // as NaN) instead of being skipped — unless it strands the angle reference or
    // a controller bus, which is still skipped. Mutable; takes effect on the next
    // run(). mask_cfg_ is built once in the ctor from the base case + ledger.
    bool       handle_disconnected_grid_ = false;
    MaskConfig mask_cfg_;

    // Automatic reference slack (see set_auto_reference_slack): the stored ctor
    // inputs the base state is rebuilt from when the reference moves, the
    // unextended ledger copy, the grid's own reference and the current one,
    // and the cached choice for the current contingency list.
    Eigen::SparseMatrix<eigen_cplx_type> Ybus_cm_;
    CplxVect        Vinit_;
    Eigen::VectorXi pv_, pq_;
    int    max_iter_base_   = 10;
    double tol_base_        = 1e-6;
    int    device_          = -1;
    bool   presolved_v_     = false;
    bool   debug_base_case_ = false;
    std::unique_ptr<LedgerData> base_ledger_;   // null in array/tuple mode
    // set_spare_buses: the spare buses' parents and the union entries; the base inputs
    // before any spare (restored by an empty call); n_orig_bus_ = their bus count.
    std::vector<int>                 spare_parents_;
    std::vector<int>                 spare_grid_bus_;
    std::vector<std::pair<int, int>> spare_entries_;
    bool                             union_active_ = false;   // spare buses or union entries (a merge)
    int                              n_orig_bus_ = 0;
    Eigen::SparseMatrix<eigen_cplx_type>                  Ybus_cm_orig_;
    Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor> Ybus_rm_orig_;
    CplxVect        Vinit_orig_, Sbus_base_orig_;
    Eigen::VectorXi pq_orig_;
    // a per-bus array of the n original buses, for the n+m of the batch: a spare bus takes
    // its parent's value (nominal voltage) or `fill` (limits: NaN, not checked)
    RealVect _bus_array_with_spares(const RealVect& a, bool from_parent, double fill) const;
    bool auto_reference_slack_ = false;
    int  forced_ref_bus_       = -1;
    int  grid_ref_bus_         = -1;
    int  ref_bus_              = -1;
    int  auto_ref_choice_      = -1;
    bool auto_ref_valid_       = false;

    // =========================================================================
    // Host branch data (stored for compute_flows() and build_contingencies())
    // =========================================================================
    Eigen::VectorXi h_branch_from_;
    Eigen::VectorXi h_branch_to_;
    CplxVect        h_yff_eff_, h_yft_eff_, h_ytf_eff_, h_ytt_eff_;
    RealVect        h_bus_vn_kv_;
    double          sn_mva_          = 100.0;
    bool            has_branch_data_ = false;

    // Host-side flow result storage (filled by compute_flows()).
    RealVect h_or_amps_;
    // the flows of every row on the device (d_or_amps_results / d_ex_amps_results)
    void _compute_flows_device();
    // the flows of the branches rows hold their own block of (Contingency::own_branches)
    void _override_own_branch_flows();
    RealVect h_ex_amps_;

    // =========================================================================
    // compute_limit_violations (opt-in; fused on-device per-chunk check --
    // see set_compute_limit_violations()/set_limits()/run()).
    // =========================================================================
    bool     compute_limit_violations_ = false;
    double   violation_tol_            = 1e-6;   // dedicated; independent of tol_base
    double   violation_rel_tol_        = 1e-9;   // relative margin past a limit (lightsim2grid's violation_rel_tol)
    int      violation_capacity_       = 16;     // K per type; bounds memory at n_ctg*3*K regardless
                                                  // of n_bus/n_branches -- see set_limits()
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
    std::shared_ptr<outer::OuterHook> outer_;   // see set_outer_model

    // redistribute_slack (lightsim2grid PR #216, see slack_redistribution.hpp):
    // the participants snapshot, the base injections the pre-pass reads a
    // row's island off (every row has them), and the last run's per-row result.
    bool                    redistribute_slack_ = false;
    SlackRedistributionData slack_rd_;
    bool                    has_slack_rd_ = false;
    CplxVect                h_Sbus_base_;
    std::vector<slack_redistribution::RowResult> slack_rows_;
    // with the outer loops: per contingency, what it loses (MW, NaN: nothing), which its
    // DistributedSlack loop shares (outer::RowOverrides::lost_p_mw)
    std::vector<double> row_lost_p_mw_;

    // =========================================================================
    // Contingency data (populated by build_contingencies())
    // =========================================================================
    std::vector<Contingency>      contingencies_;
    std::vector<std::vector<int>> disconnected_per_ctg_;  // tripped branch IDs per ctg
    bool has_contingencies_ = false;

    // What each contingency trips beyond branches, shunts, loads and generators
    std::vector<MoreTrips> ctg_more_;
    std::vector<std::string> row_unsupported_;
    // The shunts, loads and generators each contingency trips (build_contingencies_full;
    // empty lists otherwise): a shunt is one more diagonal triplet of the row's Ybus
    // patch (in contingencies_), a load / generator a per-row Sbus correction
    // (ctg_sbus_ds_, see element_trip_data.hpp), a generator also the PV -> PQ
    // release of a bus it held alone and its distributed-slack share (the same
    // machinery as ScenarioSweepSession::set_contingency_gens, gen_contingency_rows.hpp).
    ElementTripData    trip_data_;
    bool               has_trip_data_ = false;
    GenContingencyData gen_data_;
    bool               has_gen_data_ = false;
    std::vector<std::vector<int>> ctg_shunts_, ctg_loads_, ctg_gens_;
    std::vector<std::vector<std::pair<int, std::complex<double>>>> ctg_sbus_ds_;
    // set_row_pv_moves, per row (empty: no row has one)
    std::vector<std::vector<int>> row_pv_release_;
    std::vector<std::vector<std::pair<int, double>>> row_pv_set_;
    std::vector<std::vector<std::pair<int, int>>> row_gen_bus_;
    // set_streaming: per row its contingency's row (empty: no streaming), the condition, the
    // warm start, each contingency row's V group; the last run's released rows
    std::vector<int>  stream_parent_;
    int               stream_condition_ = 0;
    bool              stream_warm_ = false;
    std::vector<int>  stream_group_of_ctg_;
    std::vector<char> stream_released_;
    bool has_gen_trips_ = false;
    // the buses the base ledger was extended with (a generator trip releases them
    // on some row), and the ones each row releases
    bool                          reserved_vc_trip_ = false;   // the base ledger carries reserve_tripped_controller_slots
    std::vector<int>              reserved_buses_;
    std::vector<std::vector<int>> row_pv_to_pq_;

    // Base-case NR time captured at construction (before run() is called).
    double t_base_case_ms_ = 0.;

    // Timings accumulated across run() + compute_flows(). Mutable so the const
    // get_V_results()/get_residuals() accessors can record their own D→H
    // transfer time (t_copy_V_to_host_ms / t_copy_residuals_to_host_ms)
    // without relaxing their constness.
    mutable BatchTimings timings_;

    // =========================================================================
    // Constructor
    // Runs base-case NR to convergence (AcPfNrState construction).
    // =========================================================================
    ContingencyAnalysisSession(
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
        const LedgerData* ledger = nullptr,  // augmented-J description (bridge path)
        bool   presolved_v   = false,  // trust Vinit as already converged; see AcPfNrState
        // cuDSS alg choices, forwarded to BOTH base_state_'s AcPfNrState AND
        // this session's own reordering_alg_/matching_alg_/pivot_epsilon_alg_
        // members (used by the batch solver in run()) -- single source of
        // truth set once at construction; see AcPfNrState's own doc.
        ReorderingAlg reordering_alg = ReorderingAlg::Default,
        MatchingAlg matching_alg = MatchingAlg::None,
        PivotEpsilonAlg pivot_epsilon_alg = PivotEpsilonAlg::Default,
        int ir_n_steps = 0,
        // Opt-in diagnostic forwarded to base_state_ (see AcPfNrState's own
        // doc): force the pre-ground-truth cuDSS-solve derivation of
        // slack_absorbed/vc_q even when lightsim2grid's own converged values
        // are available. Default false (prefer ground truth).
        bool   debug_base_case = false,
        // NR step-scaling (MaxVoltageChange), forwarded to BOTH base_state_'s
        // AcPfNrState AND scaling_max_voltage_change_/max_dVa_/max_dVm_ (used
        // by the batch solver in run(), computed per batch slot -- see the
        // members' own doc). Off by default; see AcPfNrState's own doc.
        bool   scaling_max_voltage_change = false,
        double max_dVa = 0.5,
        double max_dVm = 0.1
    );

    // =========================================================================
    // set_branch_data
    // Store host copies of π-model admittances.  Must be called before
    // build_contingencies() and before compute_flows().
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
    // build_contingencies
    // Converts branch-ID lists to Ybus triplet vectors for each contingency.
    // Requires set_branch_data() to have been called.
    // =========================================================================
    void build_contingencies(const std::vector<std::vector<int>>& branch_ids_per_ctg);

    // =========================================================================
    // build_contingencies_full
    // The same, each contingency tripping branches, shunts, loads and
    // generators together (lightsim2grid's ContingencyAnalysis::add_contingency):
    // the lists are aligned, one entry per contingency. Shunts, loads and
    // generators need set_element_trip_data() (generators also
    // set_gen_contingency_data()); the bridge factories set both.
    // `branch_ids_side1_per_ctg` / `_side2_`: the branches each contingency opens
    // at that end only (see append_one_side_trips); empty (no entry at all), or one
    // entry per contingency.
    // =========================================================================
    void build_contingencies_full(const std::vector<std::vector<int>>& branch_ids_per_ctg,
                                  const std::vector<std::vector<int>>& shunt_ids_per_ctg,
                                  const std::vector<std::vector<int>>& load_ids_per_ctg,
                                  const std::vector<std::vector<int>>& gen_ids_per_ctg,
                                  const std::vector<std::vector<int>>& branch_ids_side1_per_ctg = {},
                                  const std::vector<std::vector<int>>& branch_ids_side2_per_ctg = {},
                                  const std::vector<std::vector<int>>& sgen_ids_per_ctg = {},
                                  const std::vector<std::vector<int>>& storage_ids_per_ctg = {},
                                  const std::vector<std::vector<int>>& svc_ids_per_ctg = {},
                                  const std::vector<std::vector<int>>& hvdc_ids_per_ctg = {});
    // per contingency, why the batch left it out ("": it did not), set by run()
    const std::vector<std::string>& get_batch_unsupported_reasons() const { return row_unsupported_; }
    void set_element_trip_data(const ElementTripData& data) { trip_data_ = data; has_trip_data_ = true; }
    bool has_element_trip_data() const { return has_trip_data_; }
    void set_gen_contingency_data(const GenContingencyData& data) { gen_data_ = data; has_gen_data_ = data.n_gen > 0; }
    // what contingency c trips beyond its branches
    const std::vector<std::vector<int>>& ctg_shunts() const { return ctg_shunts_; }
    const std::vector<std::vector<int>>& ctg_loads()  const { return ctg_loads_; }
    const std::vector<std::vector<int>>& ctg_gens()   const { return ctg_gens_; }

    // =========================================================================
    // run
    // Constructs ContingencyAnalysisSolver + runs the chunk loop.
    // Fills d_V_results and d_residuals on device.
    // Disconnected contingencies receive NaN residuals / voltages on device.
    // Timings are accumulated into timings_; retrieve via get_timings() after
    // compute_flows() for a complete picture.
    // =========================================================================
    void run();

    // =========================================================================
    // compute_flows
    // Computes branch flows for ALL contingencies at once from d_V_results.
    // Tripped-branch entries are zeroed device-side.
    // Requires run() and set_branch_data() to have been called.
    // =========================================================================
    void compute_flows();
    // Per row of the last run(): the highest |I| / limit over the branches and their two sides
    // (lim*_ka per branch, kA; NaN / <= 0 ignored) and the branch reaching it (-1: none), reduced
    // on the device from the flows (computed there, never copied to the host; a row's own
    // branch blocks included, set_row_branch_blocks).
    std::pair<RealVect, std::vector<int>> compute_max_loading(Eigen::Ref<const RealVect> lim1_ka,
                                                              Eigen::Ref<const RealVect> lim2_ka);

    // =========================================================================
    // compute_limit_violations
    // Opt-in fused per-chunk voltage/current/divergence check (mirrors
    // lightsim2grid's ContingencyAnalysis.compute_limit_violations flag/name).
    // When enabled, requires set_branch_data() and set_limits() to have been
    // called before run(); the check then runs on-device, per chunk, writing
    // only a bounded O(n_contingencies * violation_capacity) compact buffer --
    // the full dense d_V_results/d_or_amps_results/d_ex_amps_results are never
    // required for this path (though set_branch_data()/compute_flows() remain
    // available, unchanged, for callers who also want full flows).
    // Changing the flag is a no-op if unchanged; otherwise it clears any
    // previously computed violation results (mirrors lightsim2grid exactly).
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
    // configured for that element (matches lightsim2grid's convention).
    // n_lines splits the lines-then-trafos branch ordering for
    // LimitViolation.element_type/element_id de-concatenation. Required
    // before run() when compute_limit_violations is True.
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
    int n_contingencies() const;
    int n_bus() const;
    int n_branches() const;

    // =========================================================================
    // Result accessors — synchronous D→H copy on demand.
    // =========================================================================
    CplxVect get_V_results()  const;   // (n_contingencies * n_bus,)  complex
    CplxVect get_V_rows(const std::vector<int>& rows) const;   // (len(rows) * n_bus,) those rows only
    RealVect get_residuals()  const;   // (n_contingencies,)           real

    // Overwrite the voltages and residuals of rows dst_rows[i] with row
    // src_rows[i] of another session's result buffers (device pointers: a
    // row-major (* x n_bus) complex voltage buffer and a (*,) residual one,
    // e.g. ScenarioSweepSession::v_results_ptr / residuals_ptr, holding
    // n_src_rows rows of n_bus_src buses -- every source row is checked against
    // it): the reactive-limit outer loop's second pass. Requires run().
    void overwrite_rows(const std::vector<int>& dst_rows, const std::vector<int>& src_rows,
                        std::uintptr_t d_V_src, std::uintptr_t d_res_src,
                        int n_src_rows, int n_bus_src);
    // ... and their per-row outcome (iterations, RowStatus), given for those
    // dst rows. Requires run().
    void overwrite_row_outcomes(const std::vector<int>& rows, const std::vector<int>& iterations,
                                const std::vector<int>& status);
    // Per-row outcome of the last run(): Newton iterations run and RowStatus
    // (contingency/row_status.hpp), (n_contingencies,); empty before any run().
    Eigen::VectorXi get_row_iterations() const;
    Eigen::VectorXi get_row_status()     const;
    // Device pointer of the last run's row-major (n_contingencies x n_bus)
    // complex voltages (0 before run()): the reactive-limit outer loop's second
    // pass starts each row from it (ScenarioSweepSession::set_v_init_from_ptr).
    std::uintptr_t v_results_ptr() const;
    // Rows of the result buffers v_results_ptr() points to (0 before run()).
    int result_rows() const;

    // Per-row Ybus value changes on top of the rows build_contingencies*() made (a
    // transformer's ratio / phase shift: its four entries, step B.1 of the topology actions):
    // one list of (row, col, re, im) per row, in solver bus numbering, SUBTRACTED from the
    // row's Ybus like the trips' own triplets (so a change to y_new is y_base - y_new). Every
    // (row, col) must be in the base pattern. Call after build_contingencies*(); the next
    // run() builds a new source.
    void add_row_triplets(const std::vector<std::vector<std::tuple<int, int, double, double>>>& rows);

    // ---- topology actions, bus moves on a union pattern (step B.2) ----------
    // set_spare_buses: m = parents.size() spare buses appended after the n solver buses
    // (ids n .. n+m-1), spare k starting from the voltage of solver bus parents[k]; entries:
    // the Ybus entries (i, j) over the n+m buses the batch's rows need (explicit zeros in the
    // base case; base entries are fine). The base state is rebuilt at once on that union
    // (Ybus, V, Sbus, PQ spares, the ledger through extend_ledger_union, the spare buses'
    // P / Q rows pinned in the base solve): n_bus() is n+m afterwards, and the contingency
    // rows' triplets resolve on the union at the next run(). Empty lists restore the
    // original base (today's path). Grid (ledger) mode only.
    // spare_grid_bus: each spare's grid bus (an empty busbar of the grid), needed with the
    // outer loops (their labelling has the spares under it); may be empty otherwise.
    void set_spare_buses(const std::vector<int>& parents, const std::vector<std::pair<int, int>>& entries,
                         const std::vector<int>& spare_grid_bus = {});
    int  n_spare_buses() const { return static_cast<int>(spare_parents_.size()); }
    // Masking per row: a spare bus is masked in a row by DEFAULT, unless the row uses it --
    // one of its add_row_triplets entries (row or col) or one of its add_row_sbus_deltas
    // buses is that spare (derived on the host when the source is built, nothing to send).
    // set_row_empty_buses: after build_contingencies*(), one list per row of the BASE buses
    // its moves leave without any element (rare: [] for most rows; the call may be omitted
    // when no row empties a base bus), masked too (Contingency::empty_buses).
    void set_row_empty_buses(const std::vector<std::vector<int>>& rows);
    // set_row_branch_blocks: after build_contingencies*(), the branches whose block or ends
    // differ from the shared ones on a row (a strategy's transformer values, its bus moves),
    // one entry each: row rows[i], branch branches[i], (from, to) solver buses ends[2i, 2i+1]
    // (-1: Kron-reduced end), pi block y[4i .. 4i+3] (y11 y12 y21 y22), current bases of its
    // sides base_A[2i, 2i+1] (A). The fused current check and the flows (compute_flows,
    // compute_max_loading) use them (Contingency::own_branches). Replaces the previous set.
    void set_row_branch_blocks(Eigen::Ref<const IntVect> rows, Eigen::Ref<const IntVect> branches,
                               Eigen::Ref<const IntVect> ends, Eigen::Ref<const CplxVect> y,
                               Eigen::Ref<const RealVect> base_A);
    // add_row_sbus_deltas: after build_contingencies*(), per row (bus, dS pu) ADDED to the
    // row's Sbus (an injection moved between buses), merged per bus with the row's trips.
    void add_row_sbus_deltas(const std::vector<std::vector<std::pair<int, std::complex<double>>>>& rows);
    // set_row_pv_moves: after build_contingencies*(), per row, the generator moves' voltage
    // control: `release` the PV buses it leaves without a regulator (PQ for that row: reserved
    // like a generator trip's), `pv` the (bus, |V| pu) it holds PV (Q row pinned, |V| seeded at
    // the set-point). Not with the outer loops (such a row is reported unsupported).
    // gen_bus: per row, the (generator, solver bus) placements of its moved generators, for
    // the outer loops (they see each generator on its row's bus); may be empty without them.
    void set_row_pv_moves(const std::vector<std::vector<int>>& release,
                          const std::vector<std::vector<std::pair<int, double>>>& pv,
                          const std::vector<std::vector<std::pair<int, int>>>& gen_bus = {});
    // Streamed strategies (continuous scheduling): per row, the row of its contingency (-1: a
    // contingency row); the contingency rows run first and each releases its strategies when it
    // finishes, if `condition` holds (0 TRUE, 1 ANY_VIOLATION: at least one violation, the limit
    // checks on), each strategy then starting from its contingency's converged state when `warm`
    // (voltages, and the outer loops' state). One list per row of build_contingencies*();
    // clear_streaming() goes back to the plain queue.
    void set_streaming(const std::vector<int>& parent_of_row, int condition, bool warm);
    void clear_streaming();
    std::unique_ptr<RowFeed> _make_stream_feed();
    // last streamed run: per row, whether it was released (a contingency row: always)
    const std::vector<char>& streamed_rows() const { return stream_released_; }
    RealVect get_or_amps()    const;   // (n_contingencies * n_branches,) real
    RealVect get_ex_amps()    const;   // (n_contingencies * n_branches,) real
    BatchTimings get_timings() const { return timings_; }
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

    // =========================================================================
    // compute_limit_violations result accessors — synchronous D→H copy on
    // demand, all cheap (O(n_contingencies * violation_capacity) or
    // O(n_contingencies)). Throw if run() hasn't been called with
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
    // Outer loops (outer/outer_hook.hpp; see ScenarioSweepSession's): the model
    // deciding on every row, built by the bridge off an NROuter_* grid.
    // =========================================================================
    void set_outer_model(std::shared_ptr<outer::OuterHook> model) { outer_ = std::move(model); }
    bool has_outer_model() const { return static_cast<bool>(outer_); }
    const outer::OuterHook* outer_model() const { return outer_.get(); }
    outer::OuterHook* outer_model() { return outer_.get(); }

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

    // redistribute_slack (lightsim2grid PR #216, see slack_redistribution.hpp):
    // the power the island a contingency cuts off (handle_disconnected_grid)
    // took out is shared on the remaining slack units BEFORE the solve,
    // OLF-style (bounded by [min_p, max_p], never crossing 0 MW), the saturated
    // units leaving that contingency's distributed slack. Off by default; needs
    // set_slack_redistribution_data (the bridge factory sets it) and the
    // distributed slack.
    void set_redistribute_slack(bool v) {
        if (v != redistribute_slack_) ++contingencies_generation_;   // the pre-pass lives in the source
        redistribute_slack_ = v;
    }
    bool get_redistribute_slack() const { return redistribute_slack_; }

    // Automatic reference slack (lightsim2grid PR #216's batch rule, see
    // ScenarioSweepSession's identical API): with handle_disconnected_grid and
    // the distributed slack, the reference becomes the participant stranded by
    // the fewest contingencies; a change moves it in the ledger and rebuilds
    // the base state. forced_reference_bus (solver id, -1 none) is kept.
    void set_auto_reference_slack(bool v) { auto_reference_slack_ = v; auto_ref_valid_ = false; }
    bool get_auto_reference_slack() const { return auto_reference_slack_; }
    void set_forced_reference_bus(int b) { forced_ref_bus_ = b; auto_ref_valid_ = false; }
    int  get_forced_reference_bus() const { return forced_ref_bus_; }
    int  reference_bus() const { return ref_bus_; }
    void set_slack_redistribution_data(const SlackRedistributionData& data);
    bool has_slack_redistribution_data() const { return has_slack_rd_; }
    SlackRedistributionReport get_slack_redistribution_report() const;
    // The PQ -> PV release check of the generators a caller flagged as pinned at
    // a reactive limit (lightsim2grid's GenPvReleaseCheck.hpp, PR #216:
    // LOW_VOLTAGE_AT_MIN_Q / HIGH_VOLTAGE_AT_MAX_Q on a GENERATOR). The plan is
    // OPTIONAL (unset = nothing flagged = nothing to report).
    void set_gen_pv_release_capability(const GenPvReleasePlanData& plan);
    GenPvReleaseViolationsResult get_gen_pv_release_violations()   const;
    GenPvReleaseViolationsResult get_gen_pv_release_violations_n() const;

    // Non-copyable, non-movable (owns CUDA resources via unique_ptr)
    ContingencyAnalysisSession(const ContingencyAnalysisSession&)            = delete;
    ContingencyAnalysisSession& operator=(const ContingencyAnalysisSession&) = delete;
    ContingencyAnalysisSession(ContingencyAnalysisSession&&)                 = delete;
    ContingencyAnalysisSession& operator=(ContingencyAnalysisSession&&)      = delete;

private:
    // redistribute_slack's preconditions (run() refuses without them)
    void _check_redistribute_slack() const;
    // (Re)build base_state_ / mask_cfg_ on the stored inputs, the ledger's
    // reference moved to ref_bus_ and extended with `switchable_buses` (a Vm
    // column + Q row each, see ledger_extend.hpp); and the reference run() wants.
    void _build_base_state(const std::vector<int>& switchable_buses = std::vector<int>());
    int  _wanted_reference_bus();
};

#endif // CONTINGENCY_ANALYSIS_SESSION_HPP