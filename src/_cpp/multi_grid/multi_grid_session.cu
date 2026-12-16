// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// =============================================================================
// multi_grid/multi_grid_session.cu -- see multi_grid_session.hpp
// =============================================================================

// the driver first: the source's inline members need BatchPfDriverContext complete
#include "../contingency/batch_pf_driver.cuh"
#include "../contingency/batch_sources/contingency_batch.cuh"
#include "multi_grid_session.hpp"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "../acpf_nr.hpp"             // AcPfNrSession
#include "../acpf_nr_state.cuh"
#include "../mask_config_builder.cuh"  // build_mask_config

namespace multi_grid {

struct MultiGridDeviceData {
    thrust::device_vector<cudaComplexType> d_V_groups;   // [P x n_bus] the grids' N states
    std::vector<MaskConfig>                cfg;          // per grid, on the union system
};

namespace {

[[noreturn]] void refuse(std::size_t p, const std::string& why)
{
    throw std::invalid_argument("MultiGridContingencySession: grid " + std::to_string(p) + ": " + why);
}

// nnz position of (row, col) in a RowMajor skeleton, -1 when absent
int find_pos(const std::vector<int>& outer, const std::vector<int>& inner, int row, int col)
{
    const auto b = inner.begin() + outer[static_cast<size_t>(row)];
    const auto e = inner.begin() + outer[static_cast<size_t>(row) + 1];
    const auto it = std::lower_bound(b, e, col);
    return (it == e || *it != col) ? -1 : static_cast<int>(it - inner.begin());
}

}  // namespace

MultiGridContingencySession::MultiGridContingencySession(MultiGridInputs inputs, std::vector<SnapshotGraph> graphs,
                                                         const MultiGridOptions& options)
    : opt_(options), in_(std::move(inputs)), graphs_(std::move(graphs)), dev_(std::make_unique<MultiGridDeviceData>())
{
    const std::size_t P = in_.snaps.size();
    if (P == 0) throw std::invalid_argument("MultiGridContingencySession: no grid");
    if (graphs_.size() != P || in_.U.grids.size() != P)
        throw std::invalid_argument("MultiGridContingencySession: one graph and one ledger per grid");
    n_union_bus_ = in_.n_union_bus;

    // ---- the grids' ledgers on the union system: every one lists the union's slack
    //      participants (a weight 0 where it has none), so every base state has the same
    //      participant table and the slots take their grid's weights over it
    ledgers_.reserve(P);
    for (std::size_t p = 0; p < P; ++p) {
        LedgerData L = snapshot_ledger(in_.U, p);
        if (L.outer_loops) refuse(p, "outer loops are step 4 of the multi-grid plan, not supported yet");
        if (!in_.U.ledger.slack_participant_buses.empty())
            L.slack_participant_buses = in_.U.ledger.slack_participant_buses;
        ledgers_.push_back(std::move(L));
    }
    for (std::size_t p = 1; p < P; ++p) {
        const SnapshotInputs& s = in_.snaps[p];
        const SnapshotInputs& s0 = in_.snaps[0];
        if (s.scaling != s0.scaling || s.max_dVa != s0.max_dVa || s.max_dVm != s0.max_dVm)
            refuse(p, "its Newton step scaling differs from grid 0's");
    }

    // ---- step 2: each grid's base state on the union system
    for (std::size_t p = 0; p < P; ++p) {
        const SnapshotInputs& s = in_.snaps[p];
        bases_.push_back(std::make_shared<AcPfNrSession>(
            s.Ybus, s.V0, s.Sbus, s.slack, RealVect::Ones(s.slack.size()), s.pv, s.pq,
            opt_.max_iter_base, static_cast<eigen_real_type>(opt_.tol_base), opt_.device, &ledgers_[p],
            opt_.presolved_v, /*diag_stop_before_state_correction=*/false,
            ReorderingAlg::Default, MatchingAlg::None, PivotEpsilonAlg::Default, opt_.ir_n_steps,
            /*debug_base_case=*/false, s.scaling, s.max_dVa, s.max_dVm));
    }
    {
        driver_ledger_ = in_.U.ledger;
        driver_ledger_.absent_rows = ledgers_[0].absent_rows;
        driver_ledger_.absent_cols = ledgers_[0].absent_cols;
        if (!in_.U.ledger.slack_participant_buses.empty())
            driver_ledger_.slack_participant_buses = in_.U.ledger.slack_participant_buses;
        const SnapshotInputs& s = in_.snaps[0];
        driver_base_ = P == 1 ? bases_[0] : std::make_shared<AcPfNrSession>(
            s.Ybus, s.V0, s.Sbus, s.slack, RealVect::Ones(s.slack.size()), s.pv, s.pq,
            opt_.max_iter_base, static_cast<eigen_real_type>(opt_.tol_base), opt_.device, &driver_ledger_,
            opt_.presolved_v, /*diag_stop_before_state_correction=*/false,
            ReorderingAlg::Default, MatchingAlg::None, PivotEpsilonAlg::Default, opt_.ir_n_steps,
            /*debug_base_case=*/false, s.scaling, s.max_dVa, s.max_dVm);
    }
    // every grid's VoltageControl / HVDC droop tables, by snapshot (the driver's own are grid 0's)
    if (P > 1) {
        std::vector<const AcPfNrState*> states;
        for (const auto& b : bases_) states.push_back(b->state_.get());
        driver_base_->state_->adopt_snapshot_features(states);
    }
    const AcPfNrState& b0 = *driver_base_->state_;
    for (std::size_t p = 0; p < P; ++p) {
        const AcPfNrState& b = *bases_[p]->state_;
        if (b.n_slack != b0.n_slack || b.h_slack_bus != b0.h_slack_bus || b.slack_col != b0.slack_col)
            refuse(p, "its distributed slack's participant table differs from grid 0's on the union system");
        if (b.dim_J != b0.dim_J) refuse(p, "its system is not the union system");
    }

    // ---- the union Ybus pattern (RowMajor, the base states' order) and every grid's values
    nnz_Y_ = in_.nnz_Y;
    for (std::size_t p = 0; p < P; ++p) {
        const Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor> R = in_.snaps[p].Ybus;
        if (R.nonZeros() != nnz_Y_) refuse(p, "its Ybus is not on the union pattern");
        const std::vector<int> outer(R.outerIndexPtr(), R.outerIndexPtr() + R.rows() + 1);
        const std::vector<int> inner(R.innerIndexPtr(), R.innerIndexPtr() + R.nonZeros());
        if (p == 0) { Y_outer_ = outer; Y_inner_ = inner; }
        else if (outer != Y_outer_ || inner != Y_inner_) refuse(p, "its Ybus is not on the union pattern");
        h_Ybus_vals_.insert(h_Ybus_vals_.end(), R.valuePtr(), R.valuePtr() + R.nonZeros());
    }
    {   // the base states hold the same order: checked on grid 0
        std::vector<cudaComplexType> y0(static_cast<size_t>(nnz_Y_));
        cudaMemcpy(y0.data(), thrust::raw_pointer_cast(b0.d_Ybus_values.data()),
                   sizeof(cudaComplexType) * y0.size(), cudaMemcpyDeviceToHost);
        for (int k = 0; k < nnz_Y_; ++k)
            if (static_cast<double>(y0[static_cast<size_t>(k)].x) != static_cast<double>(static_cast<cuda_real_type>(h_Ybus_vals_[static_cast<size_t>(k)].real())) ||
                static_cast<double>(y0[static_cast<size_t>(k)].y) != static_cast<double>(static_cast<cuda_real_type>(h_Ybus_vals_[static_cast<size_t>(k)].imag())))
                throw std::logic_error("MultiGridContingencySession: the base state's Ybus order is not the union pattern's");
    }

    // ---- the rows / columns each grid lacks, pinned: the union of every grid's pairs
    std::map<std::pair<int, int>, int> pin_of;
    for (std::size_t p = 0; p < P; ++p) {
        const LedgerData& L = ledgers_[p];
        for (std::size_t k = 0; k < L.absent_rows.size(); ++k) {
            const std::pair<int, int> rc{L.absent_rows[k], L.absent_cols[k]};
            if (pin_of.count(rc)) continue;
            const int pos = find_pos(in_.U.ledger.J_outer, in_.U.ledger.J_inner, rc.first, rc.second);
            if (pos < 0) refuse(p, "an absent pair has no entry in the union Jacobian");
            pin_of.emplace(rc, static_cast<int>(pin_row_.size()));
            pin_row_.push_back(rc.first);
            pin_diag_.push_back(pos);
        }
    }
    pin_.assign(P * pin_row_.size(), 0);
    for (std::size_t p = 0; p < P; ++p) {
        const LedgerData& L = ledgers_[p];
        for (std::size_t k = 0; k < L.absent_rows.size(); ++k)
            pin_[p * pin_row_.size() + static_cast<size_t>(pin_of.at({L.absent_rows[k], L.absent_cols[k]}))] = 1;
    }

    // ---- the N states (every row of grid p starts from its own) and the grids' configs
    dev_->d_V_groups.resize(P * static_cast<size_t>(n_union_bus_));
    for (std::size_t p = 0; p < P; ++p) {
        const AcPfNrState& b = *bases_[p]->state_;
        b.cs.synchronize();
        cudaMemcpy(thrust::raw_pointer_cast(dev_->d_V_groups.data()) + p * static_cast<size_t>(n_union_bus_),
                   thrust::raw_pointer_cast(b.d_V_base.data()), sizeof(cudaComplexType) * static_cast<size_t>(n_union_bus_),
                   cudaMemcpyDeviceToDevice);
        MaskConfig cfg = build_mask_config(b, &ledgers_[p]);
        // its angle reference: a bus whose theta column it lacks (the union gives one to a bus
        // another grid solves; a hard slack, or a bus the grid does not have -- not its own,
        // own_mask_config drops those)
        {
            const std::vector<int>& absent = ledgers_[p].absent_cols;
            std::vector<char> is_absent(static_cast<size_t>(b.dim_J), 0);
            for (int c : absent) is_absent[static_cast<size_t>(c)] = 1;
            for (int u = 0; u < n_union_bus_; ++u) {
                const int c = b.h_theta_col_of_bus[static_cast<size_t>(u)];
                if (c >= 0 && is_absent[static_cast<size_t>(c)]) cfg.is_reference_bus[static_cast<size_t>(u)] = 1;
            }
        }
        dev_->cfg.push_back(std::move(cfg));
    }
}

MultiGridContingencySession::~MultiGridContingencySession() = default;

int MultiGridContingencySession::dim_J() const { return driver_base_->state_->dim_J; }

void MultiGridContingencySession::set_contingencies(const std::vector<std::vector<std::vector<int>>>& branch_ids)
{
    if (branch_ids.size() != graphs_.size())
        throw std::invalid_argument("MultiGridContingencySession::set_contingencies: one list per grid");
    std::vector<Contingency> rows;
    std::vector<int> snap;
    for (std::size_t p = 0; p < graphs_.size(); ++p) {
        std::vector<Contingency> r = build_snapshot_rows(graphs_[p], dev_->cfg[p], branch_ids[p],
                                                         opt_.handle_disconnected_grid);
        snap.insert(snap.end(), r.size(), static_cast<int>(p));
        for (Contingency& c : r) rows.push_back(std::move(c));
    }
    solver_.reset();
    rows_ = std::move(rows);
    snap_of_row_ = std::move(snap);
}

std::vector<int> MultiGridContingencySession::disconnected() const
{
    std::vector<int> out(rows_.size());
    for (std::size_t r = 0; r < rows_.size(); ++r) out[r] = rows_[r].disconnected ? 1 : 0;
    return out;
}

std::vector<std::vector<int>> MultiGridContingencySession::masked_buses() const
{
    std::vector<std::vector<int>> out;
    out.reserve(rows_.size());
    for (const Contingency& c : rows_) out.push_back(c.masked_buses);
    return out;
}

BatchTimings MultiGridContingencySession::run()
{
    if (rows_.empty()) throw std::runtime_error("MultiGridContingencySession::run: no contingency (set_contingencies)");
    const std::size_t P = graphs_.size();
    const bool continuous = opt_.scheduling == BatchScheduling::Continuous;
    if (continuous)
        check_continuous_scheduling(ContingencySolverType::DirectRefactorEvery, opt_.nb_iter,
                                    opt_.nb_iter_per_round, opt_.tol);

    std::vector<Contingency> rows = rows_;   // the source resolves its own copy
    std::vector<const MaskConfig*> cfgs;
    for (const MaskConfig& c : dev_->cfg) cfgs.push_back(&c);
    ContingencyBatch::MultiGridRows mg;
    mg.snap_of_row = &snap_of_row_;
    mg.cfg_of_snap = &cfgs;
    mg.mask_mode = opt_.handle_disconnected_grid;
    ContingencyBatch source(rows, Y_outer_.data(), Y_inner_.data(), opt_.batch_size, mg);
    source.slot_sbus_ = true;

    multi_grid::SnapshotSlots& sn = source.snaps_;
    const AcPfNrState& b0 = *driver_base_->state_;
    sn.n_snap = static_cast<int>(P);
    sn.n_bus = n_union_bus_;
    sn.nnz_Y = nnz_Y_;
    sn.h_Ybus.resize(h_Ybus_vals_.size());
    for (std::size_t k = 0; k < h_Ybus_vals_.size(); ++k)
        sn.h_Ybus[k] = CudaFunHelper::my_make_cuComplex(static_cast<cuda_real_type>(h_Ybus_vals_[k].real()),
                                                        static_cast<cuda_real_type>(h_Ybus_vals_[k].imag()));
    sn.h_Sbus.resize(P * static_cast<size_t>(n_union_bus_));
    for (std::size_t p = 0; p < P; ++p)
        for (int b = 0; b < n_union_bus_; ++b) {
            const auto v = in_.snaps[p].Sbus(b);
            sn.h_Sbus[p * static_cast<size_t>(n_union_bus_) + static_cast<size_t>(b)] =
                CudaFunHelper::my_make_cuComplex(static_cast<cuda_real_type>(v.real()), static_cast<cuda_real_type>(v.imag()));
        }
    if (b0.slack_col >= 0 && b0.n_slack > 0) {
        sn.n_slack = b0.n_slack;
        for (std::size_t p = 0; p < P; ++p) {
            const auto& w = bases_[p]->state_->h_slack_w;
            sn.h_w.insert(sn.h_w.end(), w.begin(), w.end());
        }
    }
    sn.n_pin = static_cast<int>(pin_row_.size());
    sn.h_pin_row = pin_row_;
    sn.h_pin_diag = pin_diag_;
    sn.h_pin = pin_;

    const int used = continuous ? std::max(1, std::min(opt_.batch_size, source.n_active()))
                                : source.used_batch_size();
    solver_.reset();
    const SnapshotInputs& s0 = in_.snaps[0];
    solver_ = std::make_unique<BatchPfDriver<ContingencyBatch>>(
        *driver_base_->state_, std::move(source), static_cast<int>(rows_.size()), used, opt_.nb_iter,
        ContingencySolverType::DirectRefactorEvery, /*refactor_period=*/1,
        ReorderingAlg::Default, MatchingAlg::None, PivotEpsilonAlg::Default, opt_.ir_n_steps,
        s0.scaling, s0.max_dVa, s0.max_dVm, opt_.scheduling, opt_.nb_iter_per_round, opt_.tol,
        opt_.linear_solver, opt_.own_lu, DiagnosticsConfig{});
    // every row starts from its own grid's N state
    solver_->source_.set_v_groups(thrust::raw_pointer_cast(dev_->d_V_groups.data()), static_cast<int>(P),
                                  snap_of_row_, thrust::raw_pointer_cast(b0.d_V_base.data()),
                                  static_cast<cudaStream_t>(b0.cs));
    return solver_->solve();
}

CplxVect MultiGridContingencySession::get_V_results() const
{
    if (!solver_) throw std::runtime_error("MultiGridContingencySession: call run() first");
    solver_->cs.synchronize();
    const Eigen::Index n = static_cast<Eigen::Index>(solver_->n_contingencies) * n_union_bus_;
    CplxVect out(n);
    solver_->download_into(out.data(), static_cast<size_t>(n), solver_->d_V_results);
    return out;
}

CplxVect MultiGridContingencySession::get_V_rows(const std::vector<int>& rows) const
{
    if (!solver_) throw std::runtime_error("MultiGridContingencySession: call run() first");
    solver_->cs.synchronize();
    const int n_rows = static_cast<int>(solver_->n_contingencies);
    CplxVect out(static_cast<Eigen::Index>(rows.size()) * n_union_bus_);
    static_assert(sizeof(cudaComplexType) == sizeof(eigen_cplx_type), "complex layouts differ");
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] < 0 || rows[i] >= n_rows) throw std::out_of_range("get_V_rows: a row out of range");
        cudaMemcpy(out.data() + i * static_cast<size_t>(n_union_bus_),
                   thrust::raw_pointer_cast(solver_->d_V_results.data()) + static_cast<size_t>(rows[i]) * n_union_bus_,
                   sizeof(cudaComplexType) * static_cast<size_t>(n_union_bus_), cudaMemcpyDeviceToHost);
    }
    return out;
}

RealVect MultiGridContingencySession::get_residuals() const
{
    if (!solver_) throw std::runtime_error("MultiGridContingencySession: call run() first");
    solver_->cs.synchronize();
    RealVect out(solver_->n_contingencies);
    solver_->download_into(out.data(), static_cast<size_t>(solver_->n_contingencies), solver_->d_residuals);
    return out;
}

std::vector<int> MultiGridContingencySession::get_row_iterations() const
{
    if (!solver_) throw std::runtime_error("MultiGridContingencySession: call run() first");
    return solver_->row_iters_;
}

std::vector<int> MultiGridContingencySession::get_row_status() const
{
    if (!solver_) throw std::runtime_error("MultiGridContingencySession: call run() first");
    return solver_->row_status_;
}

CplxVect MultiGridContingencySession::get_V_base(int p) const
{
    if (p < 0 || p >= n_snapshots()) throw std::out_of_range("MultiGridContingencySession::get_V_base: no such grid");
    return bases_[static_cast<size_t>(p)]->get_v();
}

}  // namespace multi_grid
