// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "multi_grid_bridge.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <tuple>

#include "../ledger_extend.hpp"   // reserve_stranded_controller_slots
#include "../ls2g_bridge.hpp"   // extract_outer_inputs, extract_ledger_data, resolve_scaling_policy

namespace multi_grid {
namespace {

using YbusRm = Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor>;

Eigen::VectorXi map_ids(const Eigen::VectorXi& ids, const std::vector<int>& to_union) {
    Eigen::VectorXi out(ids.size());
    for (Eigen::Index k = 0; k < ids.size(); ++k) out[k] = to_union[static_cast<std::size_t>(ids[k])];
    return out;
}

CplxVect map_bus_values(const CplxVect& v, const std::vector<int>& to_union, int n_union_bus, eigen_cplx_type fill) {
    CplxVect out = CplxVect::Constant(n_union_bus, fill);
    for (Eigen::Index b = 0; b < v.size(); ++b) out[to_union[static_cast<std::size_t>(b)]] = v[b];
    return out;
}

}  // namespace

MultiGridInputs extract_multi_grid_inputs(const std::vector<const ls2g::LSGrid*>& grids,
                                          const std::vector<std::vector<int>>& solver_to_union,
                                          int n_union_bus, bool outer, bool resume_from_n,
                                          bool presolved_v, double tol) {
    const std::size_t P = grids.size();
    if (P == 0) throw std::invalid_argument("extract_multi_grid_inputs: no grid");
    if (solver_to_union.size() != P)
        throw std::invalid_argument("extract_multi_grid_inputs: one solver_to_union map per grid");
    MultiGridInputs out;
    out.n_union_bus = n_union_bus;
    std::vector<LedgerData> ledgers;
    std::vector<YbusRm> ybus;   // own numbering
    for (std::size_t p = 0; p < P; ++p) {
        const ls2g::LSGrid& grid = *grids[p];
        const std::vector<int>& to_union = solver_to_union[p];
        SnapshotInputs s;
        CplxVect V0, Sbus;
        Eigen::VectorXi slack, pv, pq;
        if (outer) {
            OuterInputs in = extract_outer_inputs(grid, resume_from_n);
            ybus.emplace_back(in.Ybus);
            V0 = in.V0; Sbus = in.Sbus; slack = in.slack; pv = in.pv; pq = in.pq;
            ledgers.push_back(std::move(in.ledger));
        } else {
            auto& g = const_cast<ls2g::LSGrid&>(grid);
            ybus.emplace_back(g.get_Ybus_solver());
            V0 = grid.get_V_solver(); Sbus = grid.get_Sbus_solver();
            slack = grid.get_slack_ids_solver_numpy(); pv = grid.get_pv_solver_numpy(); pq = grid.get_pq_solver_numpy();
            ledgers.push_back(extract_ledger_data(grid, presolved_v, tol));
            // as the contingency analysis' factory: a slot per lone remote regulator, so a row
            // stranding its group repurposes its voltage row by value (handle_disconnected_grid)
            reserve_stranded_controller_slots(ledgers.back());
        }
        const int n = static_cast<int>(ybus.back().rows());
        if (n == 0) throw std::invalid_argument("extract_multi_grid_inputs: grid " + std::to_string(p) + " is not solved");
        if (static_cast<int>(to_union.size()) != n)
            throw std::invalid_argument("extract_multi_grid_inputs: grid " + std::to_string(p) + ": solver_to_union has " +
                                        std::to_string(to_union.size()) + " buses, its Ybus " + std::to_string(n));
        s.V0 = map_bus_values(V0, to_union, n_union_bus, eigen_cplx_type(1., 0.));
        s.Sbus = map_bus_values(Sbus, to_union, n_union_bus, eigen_cplx_type(0., 0.));
        s.slack = map_ids(slack, to_union);
        s.pv = map_ids(pv, to_union);
        s.pq = map_ids(pq, to_union);
        std::tie(s.scaling, s.max_dVa, s.max_dVm) = resolve_scaling_policy(grid, -1, -1., -1.);
        out.snaps.push_back(std::move(s));
    }
    out.U = merge_ledgers(ledgers, solver_to_union, n_union_bus);

    // the union Ybus pattern (RowMajor: per union bus, its sorted columns)
    std::vector<std::vector<int>> cols(static_cast<std::size_t>(n_union_bus));
    for (std::size_t p = 0; p < P; ++p) {
        const auto& Y = ybus[p];
        const std::vector<int>& u = solver_to_union[p];
        for (int r = 0; r < Y.outerSize(); ++r)
            for (YbusRm::InnerIterator it(Y, r); it; ++it)
                cols[static_cast<std::size_t>(u[r])].push_back(u[static_cast<std::size_t>(it.col())]);
    }
    std::vector<int> outer_ptr(static_cast<std::size_t>(n_union_bus) + 1, 0);
    for (int r = 0; r < n_union_bus; ++r) {
        auto& c = cols[static_cast<std::size_t>(r)];
        std::sort(c.begin(), c.end());
        c.erase(std::unique(c.begin(), c.end()), c.end());
        outer_ptr[static_cast<std::size_t>(r) + 1] = outer_ptr[static_cast<std::size_t>(r)] + static_cast<int>(c.size());
    }
    out.nnz_Y = outer_ptr.back();
    for (std::size_t p = 0; p < P; ++p) {
        std::vector<eigen_cplx_type> val(static_cast<std::size_t>(out.nnz_Y), eigen_cplx_type(0., 0.));
        const auto& Y = ybus[p];
        const std::vector<int>& u = solver_to_union[p];
        for (int r = 0; r < Y.outerSize(); ++r) {
            const auto& c = cols[static_cast<std::size_t>(u[r])];
            for (YbusRm::InnerIterator it(Y, r); it; ++it) {
                const int uc = u[static_cast<std::size_t>(it.col())];
                const auto pos = std::lower_bound(c.begin(), c.end(), uc) - c.begin();
                val[static_cast<std::size_t>(outer_ptr[static_cast<std::size_t>(u[r])] + pos)] += it.value();
            }
        }
        // explicit zeros kept: every grid's Ybus has the union pattern
        Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor> Yu(n_union_bus, n_union_bus);
        Eigen::VectorXi nz(n_union_bus);
        for (int r = 0; r < n_union_bus; ++r) nz[r] = static_cast<int>(cols[static_cast<std::size_t>(r)].size());
        Yu.reserve(nz);
        for (int r = 0; r < n_union_bus; ++r) {
            const auto& c = cols[static_cast<std::size_t>(r)];
            for (std::size_t k = 0; k < c.size(); ++k)
                Yu.insert(r, c[k]) = val[static_cast<std::size_t>(outer_ptr[static_cast<std::size_t>(r)]) + k];
        }
        Yu.makeCompressed();
        out.snaps[p].Ybus = Yu;   // ColMajor copy, every stored entry kept
    }
    return out;
}

std::shared_ptr<MultiGridContingencySession> make_multi_grid_session(
    const std::vector<const ls2g::LSGrid*>& grids, const std::vector<std::vector<int>>& solver_to_union,
    const std::vector<std::vector<int>>& branch_to_union, int n_union_bus, const MultiGridOptions& options)
{
    if (branch_to_union.size() != grids.size())
        throw std::invalid_argument("make_multi_grid_session: one branch map per grid");
    MultiGridInputs in = extract_multi_grid_inputs(grids, solver_to_union, n_union_bus, /*outer=*/false,
                                                   /*resume_from_n=*/false, options.presolved_v, options.tol_base);
    std::vector<SnapshotGraph> graphs;
    for (std::size_t p = 0; p < grids.size(); ++p) {
        const ls2g::LSGrid& grid = *grids[p];
        SnapshotGraph g;
        g.Ybus = grid.get_Ybus_solver();
        const BranchData bd = extract_branch_data(grid, static_cast<int>(g.Ybus.rows()));
        g.branch_from = bd.branch_from;
        g.branch_to = bd.branch_to;
        g.yff_eff = bd.yff_eff; g.yft_eff = bd.yft_eff; g.ytf_eff = bd.ytf_eff; g.ytt_eff = bd.ytt_eff;
        g.solver_to_union = solver_to_union[p];
        g.branch_to_union = branch_to_union[p];
        graphs.push_back(std::move(g));
    }
    return std::make_shared<MultiGridContingencySession>(std::move(in), std::move(graphs), options);
}

}  // namespace multi_grid
