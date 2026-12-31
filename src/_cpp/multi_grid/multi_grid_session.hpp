// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#ifndef GPUSIM2GRID_MULTI_GRID_SESSION_HPP
#define GPUSIM2GRID_MULTI_GRID_SESSION_HPP

// =============================================================================
// multi_grid/multi_grid_session.hpp -- the contingency analyses of P grids in ONE batch
// (docs/dev_notes/multi_network_plan.md, step 3).
//
// Every grid's system is posed on the union system of step 1 (one Ybus pattern, one
// Jacobian pattern: one analysis, one batch solver), each keeping its own values: its base
// state (step 2), and for each of its contingencies a row whose slot holds that grid's
// Ybus (patched by its own pi blocks), Sbus, slack weights and N-state voltages, the
// union rows / columns it lacks pinned. A row is therefore exactly its grid's own
// contingency, solved in a slot that any other grid's rows may use before or after.
//
// v1 of step 3: grids without VoltageControl or HVDC droop (their per-snapshot tables are
// step 3b), no outer loops (step 4). Results on the union numbering, rows snapshot by
// snapshot in the order given.
// =============================================================================

#include <complex>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "Eigen/Core"

#include "../dtypes.hpp"
#include "../ledger_data.hpp"
#include "../contingency_analysis_helper.hpp"   // Contingency
#include "../timing_utils.hpp"            // BatchTimings
#include "../contingency/row_status.hpp"  // BatchScheduling
#include "../linear_solver.hpp"
#include "../own_lu_config.hpp"
#include "../diagnostics.hpp"
#include "../contingency/batch_driver_config.hpp"
#include "../contingency/tail_config.hpp"
#include "../outer/outer_hook.hpp"         // BranchEnds
#include "multi_grid_inputs.hpp"          // MultiGridInputs
#include "multi_grid_rows.hpp"            // SnapshotGraph

struct AcPfNrState;
namespace outer { class OuterHook; struct RowResult; }
struct ContingencyBatch;
template <typename BatchSource> struct BatchPfDriver;

namespace multi_grid {

// Construction time: max_iter_base, tol_base, init_from_n_powerflow, handle_disconnected_grid,
// device, outer_loops. The rest is read at every run() (MultiGridContingencySession::opt).
struct MultiGridOptions {
    int             max_iter_base = 30;
    double          tol_base = 1e-8;           // the base states' residual check, pu
    // the grids' own V is their N state (trusted, as ContingencyAnalysisGPU's flag), else each
    // grid's N state is solved on the GPU from it; with the outer loops, every row resumes from
    // where its grid's own solve left its loops, else starts from the grid's default controls
    bool            init_from_n_powerflow = true;
    int             batch_size = 2048;
    int             nb_iter = 30;              // Newton budget of a row
    double          tol = 1e-8;                // a row's convergence, pu
    BatchScheduling scheduling = BatchScheduling::Continuous;
    int             nb_iter_per_round = 1;
    bool            handle_disconnected_grid = true;
    LinearSolver    linear_solver = LinearSolver::Cudss;
    OwnLuConfig     own_lu = OwnLuConfig{};
    DiagnosticsConfig diagnostics = DiagnosticsConfig{};
    TailConfig      tail = TailConfig{};
    int             ir_n_steps = 0;
    // compute_limit_violations: every grid's own limits (lightsim2grid's), the most severe
    // violation_capacity records per row and type (as ContingencyAnalysisSession)
    bool            compute_limit_violations = false;
    double          violation_tol = 1e-6;      // a row whose residual is above: DIVERGENCE
    double          violation_rel_tol = 1e-9;
    int             violation_capacity = 16;
    // lightsim2grid's violation_threshold, ]0, 1]: every limit checked moves towards a healthy
    // anchor, t * limit + (1 - t) * anchor (0 for currents, the bus nominal voltage clamped into
    // [vmin, vmax] for voltages); the records keep the configured limit
    double          violation_threshold = 1.0;
    int             device = -1;
    bool            outer_loops = false;       // every grid's outer loops, on the device (step 4)
};

struct MultiGridDeviceData;
class MultiGridOuterHook;

class MultiGridContingencySession {
public:
    // outer_models[p]: grid p's device outer model (options.outer_loops), built from its own grid
    MultiGridContingencySession(MultiGridInputs inputs, std::vector<SnapshotGraph> graphs,
                                const MultiGridOptions& options,
                                std::vector<std::shared_ptr<outer::OuterHook>> outer_models = {});
    ~MultiGridContingencySession();
    MultiGridContingencySession(const MultiGridContingencySession&) = delete;
    MultiGridContingencySession& operator=(const MultiGridContingencySession&) = delete;

    // The rows of every grid: rows[p] what each row of grid p takes out, in its own ids (see
    // SnapshotRowLists: contingencies, strategies). Rows: grid 0's, then grid 1's ... A row that
    // cannot run yet is not simulated, its reason in row_reasons().
    void set_rows(const std::vector<SnapshotRowLists>& rows);
    const std::vector<std::string>& row_reasons() const { return row_reason_; }

    // Streamed strategies (as ContingencyAnalysisSession::set_streaming): per row, the row of its
    // contingency (-1: a contingency row; the same grid's); the contingency rows run first and each
    // releases its strategies when it finishes, if `condition` holds (0 TRUE, 1 ANY_VIOLATION: the
    // limit checks on), each strategy then starting from its contingency's converged state when
    // `warm` (its voltages and, with the outer loops, where its loops ended; else from its grid's N
    // state). set_rows() clears it; clear_streaming() too.
    void set_streaming(const std::vector<int>& parent_of_row, int condition, bool warm);
    void clear_streaming();
    // last streamed run: per row, whether it was released (a contingency row: always)
    const std::vector<char>& streamed_rows() const { return stream_released_; }

    BatchTimings run();

    // The options a run reads (see MultiGridOptions): mutable between runs, the next run() takes them.
    MultiGridOptions opt;

    // The run options report (docs/dev_notes/run_options.md), as the other batch sessions
    BatchTimings get_timings() const { return timings_; }
    void set_run_options(std::vector<OptionRecord> records, std::vector<std::string> warnings)
    {
        timings_.options = std::move(records);
        timings_.options_warnings = std::move(warnings);
    }
    LinearSolverApplied get_linear_solver_applied() const;
    TailApplied get_tail_applied() const;
    std::vector<DiagnosticEntry> collect_diagnostics();

    // The last run's limit violations (compute_limit_violations), the driver's compact arrays:
    // row r's records are [r * stride, r * stride + count[r]) (count -1: not simulated); a BUS
    // record's element_id is a union bus, a branch record's (element type LINE) a union branch.
    struct Violations {
        Eigen::VectorXi count, truncated, count_low_voltage, count_high_voltage, count_current;
        Eigen::VectorXi element_type, element_id, side, type;
        RealVect        value, limit;
    };
    Violations get_violations() const;
    // Per row of the last run, the highest |I| / limit over the branches and their two sides (the
    // grids' own current limits, not the threshold's; none: ignored) and the branch reaching it (its
    // grid's own id, lines then trafos), reduced on the device: NaN / -1 for a row not solved or
    // without a limited branch.
    std::pair<RealVect, std::vector<int>> compute_max_loading();

    int n_snapshots() const { return static_cast<int>(graphs_.size()); }
    int n_bus() const { return n_union_bus_; }
    int dim_J() const;
    int n_rows() const { return static_cast<int>(rows_.size()); }
    const std::vector<int>& row_snapshot() const { return snap_of_row_; }
    std::vector<int> disconnected() const;                     // per row, 0 / 1
    std::vector<std::vector<int>> masked_buses() const;        // per row, union buses

    CplxVect get_V_results() const;                            // n_rows x n_bus (union), row-major
    CplxVect get_V_rows(const std::vector<int>& rows) const;   // those rows only, len(rows) x n_bus
    RealVect get_residuals() const;
    std::vector<int> get_row_iterations() const;
    std::vector<int> get_row_status() const;
    // with the outer loops, each row's (lightsim2grid's OuterRowResult, grid p's own ids)
    std::vector<outer::RowResult> get_outer_results() const;
    // The base state of grid p on the union system: its N state (union numbering).
    CplxVect get_V_base(int p) const;

    // the construction's wall time by phase (ms), the factory's first: where a build goes
    std::vector<std::pair<std::string, double>> build_ms;

    // drivers built so far (a run reusing the last one, same settings and rows, builds none)
    int driver_build_counter() const { return driver_build_counter_; }

private:
    void _branch_tables();
    void _upload_branch_tables();
    void _setup_violations();
    BatchTimings _solve();
    BatchDriverConfig _current_config() const;
    BatchDriverConfig                            driver_cfg_;
    int                                          driver_build_counter_ = 0;
    bool                                         has_violations_ = false;
    BatchTimings                                 timings_;
    int                                          n_union_bus_ = 0;
    std::vector<SnapshotGraph>                   graphs_;
    std::vector<std::shared_ptr<AcPfNrState>>    bases_;
    // The driver's base state: grid 0's values on the UNION ledger (every grid's equations
    // listed, so a slot of any grid gets all of its rows filled), grid 0's absent pairs pinned.
    LedgerData                                   driver_ledger_;
    std::shared_ptr<AcPfNrState>                 driver_base_;
    MultiGridInputs                              in_;
    std::vector<LedgerData>                      ledgers_;               // the grids' ledgers on the union system
    std::vector<int>                             Y_outer_, Y_inner_;     // the union Ybus pattern, RowMajor
    std::vector<std::complex<double>>            h_Ybus_vals_;           // [P x nnz_Y], RowMajor order
    int                                          nnz_Y_ = 0;
    std::vector<int>                             pin_row_, pin_diag_;    // the union of the absent pairs
    // every grid's distributed-slack weights over the driver's participant table [P x n_slack]
    // (0 where a grid has none: a participant of another grid, or a bus it lacks)
    std::vector<double>                          snap_slack_w_;
    std::vector<unsigned char>                   pin_;                   // [P x n_pin] 1: absent in that grid
    std::vector<int>                             snap_of_row_;
    std::vector<Contingency>                     rows_;
    std::vector<std::vector<int>>                own_branches_;          // per row, the own branches it opens
    std::vector<std::vector<int>>                row_loads_, row_gens_;  // per row, own ids
    std::vector<std::vector<int>>                row_pv_to_pq_;          // per row, own buses it releases
    std::vector<std::vector<std::pair<int, int>>> row_gen_bus_;          // per row, (generator, own bus) it moves
    std::vector<std::vector<std::pair<int, int>>> row_load_bus_;         // per row, (load, own bus) it moves
    std::vector<std::vector<outer::BranchEnds>>  row_branch_ends_;       // per row, own ids and buses
    std::vector<std::vector<int>>                row_vc_tripped_;        // per row, own ledger controllers
    std::vector<std::vector<std::pair<int, std::complex<double>>>> row_sbus_;   // per row, union buses
    std::vector<std::string>                     row_reason_;
    // every grid's branches and limits on the union [P x n_ub] / [P x n_union_bus] (built once,
    // _branch_tables): ends, admittances, nominal voltages, configured limits, own branch ids
    int                                          n_ub_ = 0;
    Eigen::VectorXi                              br_from_, br_to_, br_id_;
    CplxVect                                     br_y_[4];
    RealVect                                     bus_vn_, bus_vmin_, bus_vmax_, br_lim1_, br_lim2_;
    double                                       viol_threshold_ = 1.0;   // the last run's
    // set_streaming: per row its contingency's row (empty: no streaming), the condition, the warm
    // start, per contingency row its strategies' V group (after the P N states); the last run's
    // released rows
    std::vector<int>                             stream_parent_;
    int                                          stream_condition_ = 0;
    bool                                         stream_warm_ = false;
    std::vector<int>                             stream_group_of_ctg_;
    int                                          n_stream_groups_ = 0;
    std::vector<char>                            stream_released_;
    std::shared_ptr<MultiGridOuterHook>          outer_;
    std::unique_ptr<MultiGridDeviceData>         dev_;
    std::unique_ptr<BatchPfDriver<ContingencyBatch>> solver_;
};

}  // namespace multi_grid

#endif  // GPUSIM2GRID_MULTI_GRID_SESSION_HPP
