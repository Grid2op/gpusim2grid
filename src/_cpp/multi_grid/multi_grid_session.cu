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

#include <cmath>
#include <limits>

#include <algorithm>
#include <map>
#include <chrono>
#include <stdexcept>
#include <string>
#include <utility>

#include "../acpf_nr_state.cuh"       // AcPfNrState
#include "../acpf_nr_state.cuh"
#include "../gen_contingency_rows.hpp"   // island_takes_every_share
#include "../ledger_extend.hpp"          // ledger_reference_bus
#include "../mask_config_builder.cuh"  // build_mask_config
#include "multi_grid_outer_hook.hpp"
#include "../contingency/stream_feed.cuh"   // StreamFeed, stream_groups
#include "../contingency/violation_kernels.cuh"   // max_loading_rows_kernel, VIOL_BLOCK
#include "../contingency/limit_violation_types.hpp"
#include "../cuda_utils.h"   // upload_h2d

namespace multi_grid {

struct MultiGridDeviceData {
    // [(P + G) x n_bus]: the grids' N states, then the streamed strategies' groups (set_streaming)
    thrust::device_vector<cudaComplexType> d_V_groups;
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
                                                         const MultiGridOptions& options,
                                                         std::vector<std::shared_ptr<outer::OuterHook>> outer_models)
    : opt(options), in_(std::move(inputs)), graphs_(std::move(graphs)), dev_(std::make_unique<MultiGridDeviceData>())
{
    const std::size_t P = in_.snaps.size();
    if (P == 0) throw std::invalid_argument("MultiGridContingencySession: no grid");
    if (graphs_.size() != P || in_.U.grids.size() != P)
        throw std::invalid_argument("MultiGridContingencySession: one graph and one ledger per grid");
    n_union_bus_ = in_.n_union_bus;

    auto t_phase = std::chrono::steady_clock::now();
    auto mark = [&](const char* what) {
        const auto now = std::chrono::steady_clock::now();
        build_ms.emplace_back(what, std::chrono::duration<double, std::milli>(now - t_phase).count());
        t_phase = now;
    };
    // ---- the grids' ledgers on the union system: every one lists the union's slack
    //      participants (a weight 0 where it has none), so every base state has the same
    //      participant table and the slots take their grid's weights over it
    ledgers_.reserve(P);
    for (std::size_t p = 0; p < P; ++p) {
        LedgerData L = snapshot_ledger(in_.U, p);
        if (L.outer_loops != opt.outer_loops)
            refuse(p, opt.outer_loops ? "outer_loops needs grids solved with their outer loops (NROuter_*)"
                                       : "a grid solved with its outer loops needs outer_loops=True");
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

    mark("ledgers on the union");
    // ---- step 2: each grid's base state on the union system (with the outer loops, the grid's state
    //      as its loops left it, as the contingency analysis' outer factory: not checked)
    const int base_iter = opt.outer_loops ? 1 : opt.max_iter_base;
    const bool presolved = opt.outer_loops || opt.init_from_n_powerflow;
    const eigen_real_type base_tol = opt.outer_loops ? std::numeric_limits<eigen_real_type>::infinity()
                                                      : static_cast<eigen_real_type>(opt.tol_base);
    for (std::size_t p = 0; p < P; ++p) {
        const SnapshotInputs& s = in_.snaps[p];
        // base_case_only, as the contingency analysis' base state: presolved with lightsim2grid's
        // state, no cuDSS context (an ANALYSIS each, ~35 ms on a 7k-bus grid, for nothing)
        bases_.push_back(std::make_shared<AcPfNrState>(
            s.Ybus, s.V0, s.Sbus, s.pv, s.pq,
            base_iter, base_tol, opt.device, &ledgers_[p],
            presolved, /*diag_stop_before_state_correction=*/false,
            ReorderingAlg::Default, MatchingAlg::None, PivotEpsilonAlg::Default, opt.ir_n_steps,
            /*debug_base_case=*/false, /*base_case_only=*/true, s.scaling, s.max_dVa, s.max_dVm));
    }
    {
        driver_ledger_ = in_.U.ledger;
        driver_ledger_.absent_rows = ledgers_[0].absent_rows;
        driver_ledger_.absent_cols = ledgers_[0].absent_cols;
        if (!in_.U.ledger.slack_participant_buses.empty())
            driver_ledger_.slack_participant_buses = in_.U.ledger.slack_participant_buses;
        // the switchable buses of every grid (a grid lacking one: PQ there, or an absent pair)
        std::vector<int> sw;
        for (const LedgerData& L : ledgers_) sw.insert(sw.end(), L.switchable_vm_buses.begin(), L.switchable_vm_buses.end());
        std::sort(sw.begin(), sw.end());
        sw.erase(std::unique(sw.begin(), sw.end()), sw.end());
        driver_ledger_.switchable_vm_buses = std::move(sw);
        const SnapshotInputs& s = in_.snaps[0];
        const bool own_base = P == 1 && driver_ledger_.switchable_vm_buses == ledgers_[0].switchable_vm_buses;
        driver_base_ = own_base ? bases_[0] : std::make_shared<AcPfNrState>(
            s.Ybus, s.V0, s.Sbus, s.pv, s.pq,
            base_iter, base_tol, opt.device, &driver_ledger_,
            presolved, /*diag_stop_before_state_correction=*/false,
            ReorderingAlg::Default, MatchingAlg::None, PivotEpsilonAlg::Default, opt.ir_n_steps,
            /*debug_base_case=*/false, /*base_case_only=*/true, s.scaling, s.max_dVa, s.max_dVm);
    }
    // every grid's VoltageControl / HVDC droop tables, by snapshot (the driver's own are grid 0's)
    if (P > 1) {
        std::vector<const AcPfNrState*> states;
        for (const auto& b : bases_) states.push_back(b.get());
        driver_base_->adopt_snapshot_features(states);
    }
    const AcPfNrState& b0 = *driver_base_;
    // each grid's slack participants: some of the driver's (a participant bus the grid lacks has no
    // P row in its ledger, so its base state leaves it out), its weights taken over the driver's
    // table below (0 on the others)
    std::vector<std::vector<int>> slack_pos(P);
    for (std::size_t p = 0; p < P; ++p) {
        const AcPfNrState& b = *bases_[p];
        if (b.slack_col != b0.slack_col)
            refuse(p, "its distributed slack's column differs from grid 0's on the union system");
        for (int bus : b.h_slack_bus) {
            const auto it = std::find(b0.h_slack_bus.begin(), b0.h_slack_bus.end(), bus);
            if (it == b0.h_slack_bus.end())
                refuse(p, "slack participant bus " + std::to_string(bus) + " is not one of the union system's");
            slack_pos[p].push_back(static_cast<int>(it - b0.h_slack_bus.begin()));
        }
        if (b.dim_J != b0.dim_J) refuse(p, "its system is not the union system");
    }
    if (b0.slack_col >= 0 && b0.n_slack > 0) {
        snap_slack_w_.assign(P * static_cast<size_t>(b0.n_slack), 0.);
        for (std::size_t p = 0; p < P; ++p) {
            const auto& w = bases_[p]->h_slack_w;
            for (size_t k = 0; k < w.size(); ++k)
                snap_slack_w_[p * static_cast<size_t>(b0.n_slack) + static_cast<size_t>(slack_pos[p][k])] =
                    static_cast<double>(w[k]);
        }
    }

    mark("base states");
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

    mark("union Ybus");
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

    mark("pinned pairs");
    // ---- the N states (every row of grid p starts from its own) and the grids' configs
    dev_->d_V_groups.resize(P * static_cast<size_t>(n_union_bus_));
    for (std::size_t p = 0; p < P; ++p) {
        const AcPfNrState& b = *bases_[p];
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

    mark("N states and masks");
    // ---- step 4: the outer loops, one device model per grid behind the composite hook
    if (opt.outer_loops) {
        if (outer_models.size() != P) throw std::invalid_argument("MultiGridContingencySession: one outer model per grid");
        std::vector<std::vector<int>> maps;
        for (const SnapshotGraph& g : graphs_) maps.push_back(g.solver_to_union);
        // NROuterDist_*: the slots' slack weights on the driver base's participants, in its order
        std::vector<int> slack_bus;
        if (driver_base_->slack_col >= 0) slack_bus = driver_base_->h_slack_bus;
        outer_ = std::make_shared<MultiGridOuterHook>(std::move(outer_models), std::move(maps), n_union_bus_,
                                                      driver_ledger_.switchable_vm_buses, std::move(slack_bus));
    } else if (!outer_models.empty()) {
        throw std::invalid_argument("MultiGridContingencySession: outer models without outer_loops");
    }
    if (opt.outer_loops) mark("outer hook");
}

MultiGridContingencySession::~MultiGridContingencySession() = default;

int MultiGridContingencySession::dim_J() const { return driver_base_->dim_J; }

void MultiGridContingencySession::set_rows(const std::vector<SnapshotRowLists>& lists)
{
    if (lists.size() != graphs_.size())
        throw std::invalid_argument("MultiGridContingencySession::set_rows: one list per grid");
    const bool outer = static_cast<bool>(outer_);
    std::vector<Contingency> rows;
    std::vector<int> snap;
    std::vector<std::vector<int>> opened, loads, gens, pv_to_pq, vc_tripped;
    std::vector<std::vector<std::pair<int, int>>> gen_bus, load_bus;
    std::vector<std::vector<outer::BranchEnds>> branch_ends;
    std::vector<std::vector<std::pair<int, std::complex<double>>>> sbus;
    std::vector<std::string> reason;
    for (std::size_t p = 0; p < graphs_.size(); ++p) {
        const SnapshotRowLists& L = lists[p];
        SnapshotRows b = build_snapshot_rows(graphs_[p], dev_->cfg[p], L, opt.handle_disconnected_grid,
                                             outer ? &in_.own_ledgers[p] : nullptr);
        const std::size_t n = L.size();
        snap.insert(snap.end(), n, static_cast<int>(p));
        for (std::size_t r = 0; r < n; ++r) {
            // what its loops see it open: every branch, at both ends or one
            std::vector<int> o = L.branches[r];
            if (!L.side1.empty()) o.insert(o.end(), L.side1[r].begin(), L.side1[r].end());
            if (!L.side2.empty()) o.insert(o.end(), L.side2[r].begin(), L.side2[r].end());
            std::sort(o.begin(), o.end());
            o.erase(std::unique(o.begin(), o.end()), o.end());
            const bool runs = b.reason[r].empty();
            opened.push_back(std::move(o));
            loads.push_back(runs && !L.loads.empty() ? L.loads[r] : std::vector<int>());
            gens.push_back(runs && !L.gens.empty() ? L.gens[r] : std::vector<int>());
            load_bus.push_back(runs && !L.load_bus.empty() ? L.load_bus[r] : std::vector<std::pair<int, int>>());
            std::vector<outer::BranchEnds> ends;   // the branches it closes or moves
            if (runs && !L.blocks.empty())
                for (const auto& block : L.blocks[r]) {
                    const int l = std::get<0>(block), f = std::get<5>(block), t = std::get<6>(block);
                    const int f0 = graphs_[p].branch_from(l), t0 = graphs_[p].branch_to(l);
                    const outer::BranchEnds e{l, f == -2 ? f0 : f, t == -2 ? t0 : t};
                    if (e.from != f0 || e.to != t0) ends.push_back(e);
                }
            branch_ends.push_back(std::move(ends));
            vc_tripped.push_back(b.rows[r].vc_tripped);
            rows.push_back(std::move(b.rows[r]));
        }
        for (auto& v : b.pv_to_pq) pv_to_pq.push_back(std::move(v));
        for (auto& v : b.gen_bus) gen_bus.push_back(std::move(v));
        for (auto& v : b.sbus) sbus.push_back(std::move(v));
        for (auto& v : b.reason) reason.push_back(std::move(v));
    }
    solver_.reset();
    clear_streaming();
    rows_ = std::move(rows);
    snap_of_row_ = std::move(snap);
    own_branches_ = std::move(opened);
    row_loads_ = std::move(loads);
    row_gens_ = std::move(gens);
    row_pv_to_pq_ = std::move(pv_to_pq);
    row_gen_bus_ = std::move(gen_bus);
    row_load_bus_ = std::move(load_bus);
    row_branch_ends_ = std::move(branch_ends);
    row_vc_tripped_ = std::move(vc_tripped);
    row_sbus_ = std::move(sbus);
    row_reason_ = std::move(reason);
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
    if (rows_.empty()) throw std::runtime_error("MultiGridContingencySession::run: no row (set_rows)");
    const std::size_t P = graphs_.size();
    const bool continuous = opt.scheduling == BatchScheduling::Continuous;
    if (continuous)
        check_continuous_scheduling(ContingencySolverType::DirectRefactorEvery, opt.nb_iter,
                                    opt.nb_iter_per_round, opt.tol);

    // the last driver again when nothing it was built with changed (set_contingencies drops it):
    // each continuous solve() reloads every slot from the source's rows, as
    // ContingencyAnalysisSession's hot runs; not with the outer loops (cold there too)
    const BatchDriverConfig cfg = _current_config();
    if (solver_ && !outer_ && cfg == driver_cfg_) {
        solver_->mark_reused(/*hot=*/true);
        solver_->nb_iter_ = opt.nb_iter;
        solver_->nb_iter_per_round_ = opt.nb_iter_per_round;
        solver_->tol_ = opt.tol;
        solver_->tail_ = opt.tail;
        return _solve();
    }

    std::vector<Contingency> rows = rows_;   // the source resolves its own copy
    std::vector<const MaskConfig*> cfgs;
    for (const MaskConfig& c : dev_->cfg) cfgs.push_back(&c);
    ContingencyBatch::MultiGridRows mg;
    mg.snap_of_row = &snap_of_row_;
    mg.cfg_of_snap = &cfgs;
    mg.mask_mode = opt.handle_disconnected_grid;
    ContingencyBatch source(rows, Y_outer_.data(), Y_inner_.data(), opt.batch_size, mg);
    source.slot_sbus_ = true;
    // the loads and generators a row takes out, added to its grid's Sbus row
    bool any_ds = false;
    for (const auto& ds : row_sbus_) any_ds = any_ds || !ds.empty();
    if (any_ds) source.set_row_sbus_host({}, 0, row_sbus_);

    multi_grid::SnapshotSlots& sn = source.snaps_;
    const AcPfNrState& b0 = *driver_base_;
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
        sn.h_w.resize(snap_slack_w_.size());
        for (size_t k = 0; k < snap_slack_w_.size(); ++k) sn.h_w[k] = static_cast<cuda_real_type>(snap_slack_w_[k]);
        // each row its grid's weights; one whose island holds every bus sharing them, the grids' common
        // reference alone (one more row of the table; the outer loops' models write their own weights)
        const size_t n_slack = static_cast<size_t>(b0.n_slack);
        const auto ref = std::find(b0.h_slack_bus.begin(), b0.h_slack_bus.end(), ledger_reference_bus(in_.U.ledger));
        const int alone = static_cast<int>(P);
        if (ref != b0.h_slack_bus.end()) {
            sn.h_w.resize((P + 1) * n_slack, static_cast<cuda_real_type>(0.));
            sn.h_w[P * n_slack + static_cast<size_t>(ref - b0.h_slack_bus.begin())] = static_cast<cuda_real_type>(1.);
        }
        sn.h_w_of_active = sn.h_snap_of_active;
        if (ref != b0.h_slack_bus.end() && !outer_)
            for (size_t a = 0; a < sn.h_w_of_active.size(); ++a) {
                int& w = sn.h_w_of_active[a];
                if (gen_contingency::island_takes_every_share(
                        rows_[static_cast<size_t>(source.active_to_orig_[a])].masked_buses, b0.h_slack_bus,
                        sn.h_w.data() + static_cast<size_t>(w) * n_slack))
                    w = alone;
            }
    }
    sn.n_pin = static_cast<int>(pin_row_.size());
    sn.h_pin_row = pin_row_;
    sn.h_pin_diag = pin_diag_;
    sn.h_pin = pin_;

    const int used = continuous ? std::max(1, std::min(opt.batch_size, source.n_active()))
                                : source.used_batch_size();
    solver_.reset();
    const SnapshotInputs& s0 = in_.snaps[0];
    solver_ = std::make_unique<BatchPfDriver<ContingencyBatch>>(
        *driver_base_, std::move(source), static_cast<int>(rows_.size()), used, opt.nb_iter,
        ContingencySolverType::DirectRefactorEvery, /*refactor_period=*/1,
        ReorderingAlg::Default, MatchingAlg::None, PivotEpsilonAlg::Default, opt.ir_n_steps,
        s0.scaling, s0.max_dVa, s0.max_dVm, opt.scheduling, opt.nb_iter_per_round, opt.tol,
        opt.linear_solver, opt.own_lu, opt.diagnostics);
    solver_->tail_ = opt.tail;
    // every row starts from its own grid's N state; a streamed strategy, with the warm start,
    // from its contingency's converged state (its group, written as the contingency finishes)
    std::vector<int> group_of_row = snap_of_row_;
    if (stream_warm_)
        for (std::size_t r = 0; r < rows_.size(); ++r)
            if (stream_parent_[r] >= 0)
                group_of_row[r] = static_cast<int>(P) + stream_group_of_ctg_[static_cast<size_t>(stream_parent_[r])];
    solver_->source_.set_v_groups(thrust::raw_pointer_cast(dev_->d_V_groups.data()),
                                  static_cast<int>(P) + (stream_warm_ ? n_stream_groups_ : 0),
                                  group_of_row, thrust::raw_pointer_cast(b0.d_V_base.data()),
                                  static_cast<cudaStream_t>(b0.cs));
    if (outer_) {
        check_outer_loops_scheduling("MultiGridContingencySession", continuous, opt.nb_iter_per_round);
        std::vector<int> n_of(P, 0);
        for (int p : snap_of_row_) ++n_of[static_cast<size_t>(p)];
        outer_->set_rows(n_of);
        // a warm strategy resumes its contingency's loops where they ended (kept as it finishes)
        const bool resume = stream_warm_ && !stream_parent_.empty();
        outer_->keep_row_points(resume);
        outer_->set_row_resume(resume ? stream_parent_ : std::vector<int>());
        outer_->set_row_targets(static_cast<int>(rows_.size()), {}, {});
        // each grid's rows as its loops see them: the buses they mask, the branches they open (its ids)
        size_t r0 = 0;
        for (size_t p = 0; p < P; ++p) {
            const std::vector<int>& u = graphs_[p].solver_to_union;
            std::vector<int> own(static_cast<size_t>(n_union_bus_), -1);
            for (size_t b = 0; b < u.size(); ++b) own[static_cast<size_t>(u[b])] = static_cast<int>(b);
            outer::RowOverrides ov;
            const size_t n = static_cast<size_t>(n_of[p]);
            if (opt.handle_disconnected_grid) {
                ov.masked.resize(n);
                for (size_t r = 0; r < n; ++r)
                    for (int ub : rows_[r0 + r].masked_buses) ov.masked[r].push_back(own[static_cast<size_t>(ub)]);
            }
            ov.branch_off.resize(n);
            ov.load_bus.resize(n);
            ov.branch_ends.resize(n);
            ov.vc_tripped.resize(n);
            ov.hvdc_off.resize(n);
            for (size_t r = 0; r < n; ++r) {
                ov.branch_off[r] = own_branches_[r0 + r];
                ov.load_bus[r] = row_load_bus_[r0 + r];
                ov.branch_ends[r] = row_branch_ends_[r0 + r];
                ov.vc_tripped[r] = row_vc_tripped_[r0 + r];
            }
            // ... the generators and loads it takes out, the buses that leaves PQ
            const size_t n_gen = static_cast<size_t>(graphs_[p].gen.n_gen);
            const size_t n_load = static_cast<size_t>(graphs_[p].trip.n_load);
            bool any_gen = false, any_load = false, any_pq = false, any_move = false;
            for (size_t r = 0; r < n; ++r) {
                any_gen = any_gen || !row_gens_[r0 + r].empty();
                any_load = any_load || !row_loads_[r0 + r].empty();
                any_pq = any_pq || !row_pv_to_pq_[r0 + r].empty();
                any_move = any_move || !row_gen_bus_[r0 + r].empty();
            }
            if (any_gen) {
                ov.gen_off.assign(n * n_gen, 0);
                for (size_t r = 0; r < n; ++r)
                    for (int gid : row_gens_[r0 + r]) ov.gen_off[r * n_gen + static_cast<size_t>(gid)] = 1;
            }
            if (any_gen || any_pq) {
                ov.pq_buses.resize(n);
                for (size_t r = 0; r < n; ++r) ov.pq_buses[r] = row_pv_to_pq_[r0 + r];
            }
            // ... and the generators its bus moves place on another bus
            if (any_move) {
                ov.gen_bus.resize(n);
                for (size_t r = 0; r < n; ++r) ov.gen_bus[r] = row_gen_bus_[r0 + r];
            }
            if (any_load) {
                ov.load_off.assign(n * n_load, 0);
                for (size_t r = 0; r < n; ++r)
                    for (int l : row_loads_[r0 + r]) ov.load_off[r * n_load + static_cast<size_t>(l)] = 1;
            }
            outer_->set_snapshot_overrides(p, std::move(ov));
            r0 += n;
        }
    }
    driver_cfg_ = cfg;
    ++driver_build_counter_;
    return _solve();
}

BatchTimings MultiGridContingencySession::_solve()
{
    if (opt.compute_limit_violations) _setup_violations();
    else solver_->_fused_violations_enabled = false;   // a reused driver checked last time
    has_violations_ = opt.compute_limit_violations;
    if (outer_) outer_->set_diagnostics(opt.diagnostics);
    solver_->outer_hook_ = outer_.get();
    // streamed strategies: the feed the continuous schedule takes its rows from
    std::unique_ptr<StreamFeed> feed;
    solver_->row_feed_ = nullptr;
    if (!stream_parent_.empty()) {
        const size_t n_rows = rows_.size();
        feed = std::make_unique<StreamFeed>();
        feed->a2o = solver_->source_.active_to_orig();
        if (feed->a2o.empty() && solver_->n_active_ == static_cast<int>(n_rows)) {
            feed->a2o.resize(n_rows);
            for (size_t i = 0; i < n_rows; ++i) feed->a2o[i] = static_cast<int>(i);
        }
        feed->parent = stream_parent_;
        feed->group = stream_group_of_ctg_;
        feed->condition = stream_condition_;
        feed->warm = stream_warm_;
        feed->n_bus = n_union_bus_;
        if (stream_condition_ != 0) {
            if (!opt.compute_limit_violations || solver_->d_violation_count.size() != n_rows)
                throw std::runtime_error("MultiGridContingencySession: the ANY_VIOLATION condition needs the "
                                         "limit checks (compute_limit_violations)");
            feed->d_count = thrust::raw_pointer_cast(solver_->d_violation_count.data());
        }
        feed->status = &solver_->row_status_;
        feed->d_V_results = thrust::raw_pointer_cast(solver_->d_V_results.data());
        cudaComplexType* groups = thrust::raw_pointer_cast(dev_->d_V_groups.data());
        const size_t P = graphs_.size();
        feed->fallback.resize(n_rows);
        for (size_t r = 0; r < n_rows; ++r)
            feed->fallback[r] = groups + static_cast<size_t>(snap_of_row_[r]) * static_cast<size_t>(n_union_bus_);
        if (stream_warm_) {
            const size_t n_union = static_cast<size_t>(n_union_bus_);
            std::vector<int> parent(P * n_union, -1);
            for (size_t p = 0; p < P; ++p) {
                const SnapshotGraph& g = graphs_[p];
                for (size_t k = 0; k < g.spare_parents.size(); ++k)
                    parent[p * n_union + static_cast<size_t>(g.solver_to_union[static_cast<size_t>(g.n_graph) + k])] =
                        g.solver_to_union[static_cast<size_t>(g.spare_parents[k])];
            }
            feed->d_spare_parent = parent;
            feed->spare_parent.resize(n_rows);
            for (size_t r = 0; r < n_rows; ++r)
                feed->spare_parent[r] = thrust::raw_pointer_cast(feed->d_spare_parent.data())
                                        + static_cast<size_t>(snap_of_row_[r]) * n_union;
        }
        feed->d_V_groups = stream_warm_ ? groups + P * static_cast<size_t>(n_union_bus_) : nullptr;
        feed->start(n_rows, stream_released_, static_cast<cudaStream_t>(solver_->cs));
        solver_->row_feed_ = feed.get();
    }
    timings_ = solver_->solve();
    solver_->row_feed_ = nullptr;
    return timings_;
}

void MultiGridContingencySession::set_streaming(const std::vector<int>& parent_of_row, int condition, bool warm)
{
    static const char* who = "MultiGridContingencySession::set_streaming";
    const size_t n = rows_.size();
    if (parent_of_row.size() != n)
        throw std::invalid_argument(std::string(who) + ": one entry per row (" + std::to_string(n) + ")");
    std::vector<int> group;
    const int n_groups = stream_groups(parent_of_row, condition, group, who);
    for (size_t r = 0; r < n; ++r) {
        const int c = parent_of_row[r];
        if (c >= 0 && snap_of_row_[static_cast<size_t>(c)] != snap_of_row_[r])
            throw std::invalid_argument(std::string(who) + ": row " + std::to_string(r) + " and its contingency row "
                                        + std::to_string(c) + " are not of the same grid");
    }
    stream_parent_ = parent_of_row;
    stream_condition_ = condition;
    stream_warm_ = warm;
    stream_group_of_ctg_ = std::move(group);
    n_stream_groups_ = n_groups;
    const size_t P = graphs_.size();
    dev_->d_V_groups.resize((P + static_cast<size_t>(warm ? n_groups : 0)) * static_cast<size_t>(n_union_bus_));
    solver_.reset();
}

void MultiGridContingencySession::clear_streaming()
{
    const bool had = !stream_parent_.empty();
    stream_parent_.clear();
    stream_group_of_ctg_.clear();
    stream_released_.clear();
    n_stream_groups_ = 0;
    stream_warm_ = false;
    stream_condition_ = 0;
    if (had) {
        dev_->d_V_groups.resize(graphs_.size() * static_cast<size_t>(n_union_bus_));
        solver_.reset();
    }
}

BatchDriverConfig MultiGridContingencySession::_current_config() const
{
    BatchDriverConfig c;
    c.n_scenarios = static_cast<int>(rows_.size());
    c.batch_size = opt.batch_size;
    c.ir_n_steps = opt.ir_n_steps;
    c.linear_solver = opt.linear_solver;
    c.own_lu = opt.own_lu;
    c.diagnostics = opt.diagnostics;
    c.mask_mode = opt.handle_disconnected_grid;
    c.scheduling = opt.scheduling;
    return c;
}

// Every grid's branch data and limits on the union numbering, one grid after the other: a
// branch a grid lacks has no ends (-1) and no limit; a bus it lacks, no limit (1 pu there).
void MultiGridContingencySession::_branch_tables()
{
    if (n_ub_ > 0) return;
    const std::size_t P = graphs_.size();
    int n_ub = 0;
    for (const SnapshotGraph& g : graphs_)
        for (int u : g.branch_to_union) n_ub = std::max(n_ub, u + 1);
    n_ub = std::max(n_ub, 1);
    const Eigen::Index nb = n_ub, nbus = n_union_bus_;
    const Eigen::Index Pi = static_cast<Eigen::Index>(P);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    br_from_ = Eigen::VectorXi::Constant(Pi * nb, -1);
    br_to_ = br_from_;
    br_id_ = br_from_;
    for (auto& v : br_y_) v = CplxVect::Zero(Pi * nb);
    bus_vn_ = RealVect::Ones(Pi * nbus);
    bus_vmin_ = RealVect::Constant(Pi * nbus, nan);
    bus_vmax_ = bus_vmin_;
    br_lim1_ = RealVect::Constant(Pi * nb, nan);
    br_lim2_ = br_lim1_;
    for (std::size_t p = 0; p < P; ++p) {
        const SnapshotGraph& g = graphs_[p];
        const Eigen::Index ob = static_cast<Eigen::Index>(p) * nbus, ol = static_cast<Eigen::Index>(p) * nb;
        for (std::size_t b = 0; b < g.solver_to_union.size(); ++b) {
            const Eigen::Index u = ob + g.solver_to_union[b];
            const Eigen::Index i = static_cast<Eigen::Index>(b);
            bus_vn_(u) = g.bus_vn_kv(i);
            if (g.bus_vmin_kv.size() > i) { bus_vmin_(u) = g.bus_vmin_kv(i); bus_vmax_(u) = g.bus_vmax_kv(i); }
        }
        const CplxVect* src[4] = {&g.yff_eff, &g.yft_eff, &g.ytf_eff, &g.ytt_eff};
        for (std::size_t k = 0; k < g.branch_to_union.size(); ++k) {
            const Eigen::Index i = static_cast<Eigen::Index>(k);
            const Eigen::Index l = ol + g.branch_to_union[k];
            const int f = g.branch_from(i), t = g.branch_to(i);
            br_from_(l) = f >= 0 ? g.solver_to_union[static_cast<std::size_t>(f)] : -1;
            br_to_(l) = t >= 0 ? g.solver_to_union[static_cast<std::size_t>(t)] : -1;
            br_id_(l) = static_cast<int>(k);
            for (int j = 0; j < 4; ++j) br_y_[j](l) = (*src[j])(i);
            if (g.limit_a1_ka.size() > i) { br_lim1_(l) = g.limit_a1_ka(i); br_lim2_(l) = g.limit_a2_ka(i); }
        }
    }
    n_ub_ = n_ub;
}

void MultiGridContingencySession::_upload_branch_tables()
{
    _branch_tables();
    solver_->upload_snapshot_branch_admittances(static_cast<int>(graphs_.size()), br_from_, br_to_, br_y_[0],
                                                br_y_[1], br_y_[2], br_y_[3], bus_vn_, graphs_[0].sn_mva);
}

void MultiGridContingencySession::_setup_violations()
{
    _upload_branch_tables();
    // the limits the checks use at violation_threshold (lightsim2grid's effective limits)
    const double t = opt.violation_threshold;
    viol_threshold_ = t;
    RealVect vmin = bus_vmin_, vmax = bus_vmax_, lim1 = br_lim1_, lim2 = br_lim2_;
    if (t != 1.0) {
        for (Eigen::Index b = 0; b < vmin.size(); ++b) {
            const double lo = bus_vmin_(b), hi = bus_vmax_(b);
            if (std::isfinite(lo) && std::isfinite(hi) && lo > hi)
                throw std::runtime_error("MultiGridContingencySession: inconsistent voltage limits (vmin > vmax)");
            double anchor = bus_vn_(b);
            if (std::isfinite(lo)) anchor = std::max(anchor, lo);
            if (std::isfinite(hi)) anchor = std::min(anchor, hi);
            vmin(b) = t * lo + (1.0 - t) * anchor;
            vmax(b) = t * hi + (1.0 - t) * anchor;
        }
        lim1 *= t;
        lim2 *= t;
    }
    // n_lines = every union branch: the records name a union branch (the facade maps it back)
    solver_->set_violation_limits(vmin, vmax, lim1, lim2, opt.violation_tol, opt.violation_rel_tol,
                                  opt.violation_capacity, n_ub_);
}

std::pair<RealVect, std::vector<int>> MultiGridContingencySession::compute_max_loading()
{
    if (!solver_) throw std::runtime_error("MultiGridContingencySession::compute_max_loading: run() first");
    _upload_branch_tables();
    const int n_rows = static_cast<int>(rows_.size());
    const auto& src = solver_->source_;
    const std::vector<int>& a2o = src.active_to_orig();
    const int n_active = static_cast<int>(a2o.size());
    const cudaStream_t cs = static_cast<cudaStream_t>(solver_->cs);
    thrust::device_vector<double> d_l1, d_l2;
    thrust::device_vector<int> d_id, d_a2o;
    upload_h2d(d_l1, br_lim1_.data(), static_cast<size_t>(br_lim1_.size()), cs);
    upload_h2d(d_l2, br_lim2_.data(), static_cast<size_t>(br_lim2_.size()), cs);
    upload_h2d(d_id, br_id_.data(), static_cast<size_t>(br_id_.size()), cs);
    upload_h2d(d_a2o, a2o.data(), a2o.size(), cs);
    thrust::device_vector<double> d_rho(static_cast<size_t>(std::max(n_rows, 1)),
                                        std::numeric_limits<double>::quiet_NaN());
    thrust::device_vector<int> d_br(static_cast<size_t>(std::max(n_rows, 1)), -1);
    if (n_active > 0)
        max_loading_rows_kernel<<<static_cast<unsigned>(n_active), VIOL_BLOCK, 0, cs>>>(
            thrust::raw_pointer_cast(solver_->d_V_results.data()), thrust::raw_pointer_cast(d_a2o.data()),
            src.snaps_.snap_of_active(), n_active,
            thrust::raw_pointer_cast(solver_->d_branch_from.data()),
            thrust::raw_pointer_cast(solver_->d_branch_to.data()),
            thrust::raw_pointer_cast(solver_->d_yff_eff.data()),
            thrust::raw_pointer_cast(solver_->d_yft_eff.data()),
            thrust::raw_pointer_cast(solver_->d_ytf_eff.data()),
            thrust::raw_pointer_cast(solver_->d_ytt_eff.data()),
            thrust::raw_pointer_cast(solver_->d_base_current_A.data()),
            thrust::raw_pointer_cast(solver_->d_base_current_ex_A.data()),
            thrust::raw_pointer_cast(d_l1.data()), thrust::raw_pointer_cast(d_l2.data()),
            thrust::raw_pointer_cast(d_id.data()), src.tripped_branch_table(),
            n_union_bus_, n_ub_, static_cast<long long>(n_ub_),
            thrust::raw_pointer_cast(d_rho.data()), thrust::raw_pointer_cast(d_br.data()));
    RealVect rho(n_rows);
    std::vector<int> branch(static_cast<size_t>(n_rows));
    if (n_rows > 0) {
        cudaMemcpyAsync(rho.data(), thrust::raw_pointer_cast(d_rho.data()), sizeof(double) * static_cast<size_t>(n_rows),
                        cudaMemcpyDeviceToHost, cs);
        cudaMemcpyAsync(branch.data(), thrust::raw_pointer_cast(d_br.data()), sizeof(int) * static_cast<size_t>(n_rows),
                        cudaMemcpyDeviceToHost, cs);
    }
    cudaStreamSynchronize(cs);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("MultiGridContingencySession::compute_max_loading: ") + cudaGetErrorString(e));
    return {rho, branch};
}

MultiGridContingencySession::Violations MultiGridContingencySession::get_violations() const
{
    if (!solver_ || !has_violations_)
        throw std::runtime_error("MultiGridContingencySession: run() with compute_limit_violations first");
    solver_->cs.synchronize();
    auto ints = [](const thrust::device_vector<int>& d) {
        thrust::host_vector<int> h = d;
        Eigen::VectorXi out(static_cast<Eigen::Index>(h.size()));
        for (size_t i = 0; i < h.size(); ++i) out(static_cast<Eigen::Index>(i)) = h[i];
        return out;
    };
    auto reals = [](const thrust::device_vector<cuda_real_type>& d) {
        thrust::host_vector<cuda_real_type> h = d;
        RealVect out(static_cast<Eigen::Index>(h.size()));
        for (size_t i = 0; i < h.size(); ++i) out(static_cast<Eigen::Index>(i)) = static_cast<eigen_real_type>(h[i]);
        return out;
    };
    const auto& s = *solver_;
    Violations v;
    v.count = ints(s.d_violation_count);
    v.truncated = ints(s.d_violation_truncated);
    v.count_low_voltage = ints(s.d_violation_count_low_voltage);
    v.count_high_voltage = ints(s.d_violation_count_high_voltage);
    v.count_current = ints(s.d_violation_count_current);
    v.element_type = ints(s.d_viol_element_type);
    v.element_id = ints(s.d_viol_element_id);
    v.side = ints(s.d_viol_side);
    v.type = ints(s.d_viol_type);
    v.value = reals(s.d_viol_value);
    v.limit = reals(s.d_viol_limit);
    // the configured limit in every voltage / current record (the kernel wrote the threshold's)
    if (viol_threshold_ != 1.0 && v.count.size() > 0) {
        const Eigen::Index stride = v.type.size() / v.count.size();
        const Eigen::Index nbus = n_union_bus_, nb = n_ub_;
        for (Eigen::Index r = 0; r < v.count.size(); ++r) {
            const Eigen::Index p = snap_of_row_[static_cast<size_t>(r)];
            for (Eigen::Index k = r * stride; k < r * stride + std::max(0, v.count(r)); ++k) {
                const int id = v.element_id(k);
                switch (static_cast<LimitViolationType>(v.type(k))) {
                case LimitViolationType::LOW_VOLTAGE:  v.limit(k) = bus_vmin_(p * nbus + id); break;
                case LimitViolationType::HIGH_VOLTAGE: v.limit(k) = bus_vmax_(p * nbus + id); break;
                case LimitViolationType::CURRENT:
                    v.limit(k) = (v.side(k) == 1 ? br_lim1_ : br_lim2_)(p * nb + id);
                    break;
                default: break;
                }
            }
        }
    }
    return v;
}

std::vector<DiagnosticEntry> MultiGridContingencySession::collect_diagnostics()
{
    std::vector<DiagnosticEntry> out;
    if (solver_) solver_->take_diagnostics(out);
    if (outer_) outer_->take_diagnostics(out);
    timings_.diagnostics = out;
    return out;
}

LinearSolverApplied MultiGridContingencySession::get_linear_solver_applied() const
{
    return solver_ ? solver_->linear_solver_applied() : LinearSolverApplied{};
}

TailApplied MultiGridContingencySession::get_tail_applied() const
{
    return solver_ ? solver_->tail_applied() : TailApplied{};
}

std::vector<outer::RowResult> MultiGridContingencySession::get_outer_results() const
{
    if (!outer_) throw std::runtime_error("MultiGridContingencySession: no outer loops");
    if (!solver_) throw std::runtime_error("MultiGridContingencySession: call run() first");
    std::vector<outer::RowResult> out;
    out.reserve(rows_.size());
    for (int r = 0; r < static_cast<int>(rows_.size()); ++r) out.push_back(outer_->full_row_result(r));
    return out;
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
    // the device's precision (float in an FP32 build) to the host's
    const size_t nb = static_cast<size_t>(n_union_bus_);
    std::vector<cudaComplexType> h(nb);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] < 0 || rows[i] >= n_rows) throw std::out_of_range("get_V_rows: a row out of range");
        const cudaError_t err = cudaMemcpy(
            h.data(), thrust::raw_pointer_cast(solver_->d_V_results.data()) + static_cast<size_t>(rows[i]) * nb,
            sizeof(cudaComplexType) * nb, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) throw std::runtime_error(std::string("get_V_rows: ") + cudaGetErrorString(err));
        for (size_t j = 0; j < nb; ++j)
            out[static_cast<Eigen::Index>(i * nb + j)] = eigen_cplx_type(h[j].x, h[j].y);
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
    const AcPfNrState& b = *bases_[static_cast<size_t>(p)];
    CplxVect out(b.n_bus);
    b.copy_V_to_host(out);
    return out;
}

}  // namespace multi_grid
