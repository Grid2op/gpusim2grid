// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "multi_grid_bridge.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <tuple>

#include "../outer/ls2g_outer_model.hpp"   // make_device_outer_model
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

// A grid's Ybus with its spare buses (as ContingencyAnalysisSession::set_spare_buses): every base
// entry, every requested entry and every spare diagonal as an explicit zero.
YbusRm spare_ybus(const YbusRm& Y, const SpareBuses& sp, std::size_t p) {
    const int n = static_cast<int>(Y.rows());
    const int m = static_cast<int>(sp.parents.size());
    const std::string who = "extract_multi_grid_inputs: grid " + std::to_string(p) + ": ";
    for (int b : sp.parents)
        if (b < 0 || b >= n) throw std::invalid_argument(who + "a spare bus' parent out of range");
    std::vector<Eigen::Triplet<eigen_cplx_type>> t;
    t.reserve(static_cast<std::size_t>(Y.nonZeros()) + sp.entries.size() + static_cast<std::size_t>(m));
    for (int r = 0; r < Y.outerSize(); ++r)
        for (YbusRm::InnerIterator it(Y, r); it; ++it) t.emplace_back(r, static_cast<int>(it.col()), it.value());
    for (const auto& [i, j] : sp.entries) {
        if (i < 0 || j < 0 || i >= n + m || j >= n + m) throw std::invalid_argument(who + "a spare entry out of range");
        t.emplace_back(i, j, eigen_cplx_type(0., 0.));
    }
    for (int k = 0; k < m; ++k) t.emplace_back(n + k, n + k, eigen_cplx_type(0., 0.));
    YbusRm out(n + m, n + m);
    out.setFromTriplets(t.begin(), t.end());   // sums, never prunes
    out.makeCompressed();
    return out;
}

// One angle reference for every distributed-slack grid (the union ledger has one): grid 0's when
// it is a participant of every grid, else the lowest union bus that is; every other grid's moves
// there (move_reference: the solution is unchanged, only which angle is pinned). A no-op when the
// grids have no single MultiSlack reference (merge_ledgers then checks them).
void common_reference(std::vector<LedgerData>& ledgers, const std::vector<YbusRm>& ybus,
                      const std::vector<Eigen::VectorXi>& pvs, const std::vector<Eigen::VectorXi>& pqs,
                      const std::vector<std::vector<int>>& solver_to_union, int n_union_bus)
{
    const std::size_t P = ledgers.size();
    std::vector<int> n_part(static_cast<std::size_t>(n_union_bus), 0);
    int ref0 = -1;
    bool single = true;   // one participant in every grid
    for (std::size_t p = 0; p < P; ++p) {
        const LedgerData& L = ledgers[p];
        const int r = ledger_reference_bus(L);
        if (r < 0 || L.slack_col < 0) return;
        if (p == 0) ref0 = solver_to_union[0][static_cast<std::size_t>(r)];
        // a participant: a nonzero weight (MultiSlack), a theta unknown but for the reference
        int n_own = 0;
        for (int b = 0; b < L.n_bus; ++b)
            if (static_cast<std::size_t>(b) < L.slack_weights.size() && L.slack_weights[static_cast<std::size_t>(b)] != 0.) {
                ++n_part[static_cast<std::size_t>(solver_to_union[p][static_cast<std::size_t>(b)])];
                ++n_own;
            }
        single = single && n_own == 1;
    }
    int ref = -1;
    if (n_part[static_cast<std::size_t>(ref0)] == static_cast<int>(P)) ref = ref0;
    else
        for (int u = 0; u < n_union_bus && ref < 0; ++u)
            if (n_part[static_cast<std::size_t>(u)] == static_cast<int>(P)) ref = u;
    if (ref < 0 && single) {
        // one slack bus per grid, not the same one (lightsim2grid picks it per snapshot): the
        // distributed slack is then an exact reformulation of a hard slack, whose bus has neither
        // P row nor theta column -- on the union, an absent pair of that grid, pinned like any
        // other. No reference to share.
        for (std::size_t p = 0; p < P; ++p) ledgers[p] = drop_multislack_augmentation(ledgers[p], pvs[p], pqs[p]);
        return;
    }
    if (ref < 0)
        throw std::invalid_argument("extract_multi_grid_inputs: no slack bus takes part in every grid's distributed "
                                    "slack: the grids need a common angle reference");
    for (std::size_t p = 0; p < P; ++p) {
        const std::vector<int>& u = solver_to_union[p];
        const int own = static_cast<int>(std::find(u.begin(), u.end(), ref) - u.begin());
        move_reference(ledgers[p], own, ybus[p]);
    }
}

// The same for the outer-loop grids of a distributed-slack Newton (NROuterDist_*): lightsim2grid
// picks the slack generator per snapshot, so a day's grids may hold their angle on different
// buses. The reference most grids use, when every grid has it among its slack participants (the
// buses of the slack_absorbed column, LedgerData::slack_participant_buses), else the lowest union
// bus every grid has there; the others' ledgers move there (move_reference: the solution rotates
// by a constant, the loops decide on angle differences and magnitudes). Each grid's outer model
// keeps its own ledger. A no-op for single-slack Newtons and grids already sharing one.
void common_outer_reference(std::vector<LedgerData>& ledgers, const std::vector<YbusRm>& ybus,
                            const std::vector<std::vector<int>>& solver_to_union, int n_union_bus)
{
    const std::size_t P = ledgers.size();
    std::vector<int> refs(P), n_part(static_cast<std::size_t>(n_union_bus), 0), n_ref(static_cast<std::size_t>(n_union_bus), 0);
    for (std::size_t p = 0; p < P; ++p) {
        const LedgerData& L = ledgers[p];
        const int r = ledger_reference_bus(L);
        if (r < 0 || L.slack_col < 0) return;   // merge_ledgers checks them
        const std::vector<int>& u = solver_to_union[p];
        refs[p] = u[static_cast<std::size_t>(r)];
        ++n_ref[static_cast<std::size_t>(refs[p])];
        std::vector<int> part = L.slack_participant_buses;
        part.push_back(r);
        std::sort(part.begin(), part.end());
        part.erase(std::unique(part.begin(), part.end()), part.end());
        for (int b : part) ++n_part[static_cast<std::size_t>(u[static_cast<std::size_t>(b)])];
    }
    if (std::all_of(refs.begin(), refs.end(), [&](int r) { return r == refs[0]; })) return;
    int ref = -1;
    for (std::size_t p = 0; p < P; ++p) {   // the most used reference (ties: the first grid's)
        const int r = refs[p];
        if (n_part[static_cast<std::size_t>(r)] != static_cast<int>(P)) continue;
        if (ref < 0 || n_ref[static_cast<std::size_t>(r)] > n_ref[static_cast<std::size_t>(ref)]) ref = r;
    }
    for (int u = 0; u < n_union_bus && ref < 0; ++u)
        if (n_part[static_cast<std::size_t>(u)] == static_cast<int>(P)) ref = u;
    if (ref < 0)
        throw std::invalid_argument("extract_multi_grid_inputs: the grids' angle references differ and no bus takes "
                                    "part in every grid's distributed slack: the grids need a common reference");
    for (std::size_t p = 0; p < P; ++p) {
        if (refs[p] == ref) continue;
        const std::vector<int>& u = solver_to_union[p];
        const int own = static_cast<int>(std::find(u.begin(), u.end(), ref) - u.begin());
        move_reference(ledgers[p], own, ybus[p]);
    }
}
}  // namespace

MultiGridInputs extract_multi_grid_inputs(const std::vector<const ls2g::LSGrid*>& grids,
                                          const std::vector<std::vector<int>>& solver_to_union,
                                          int n_union_bus, bool outer, bool resume_from_n,
                                          bool presolved_v, double tol, const std::vector<SpareBuses>& spares) {
    const std::size_t P = grids.size();
    if (P == 0) throw std::invalid_argument("extract_multi_grid_inputs: no grid");
    if (solver_to_union.size() != P)
        throw std::invalid_argument("extract_multi_grid_inputs: one solver_to_union map per grid");
    if (!spares.empty() && spares.size() != P)
        throw std::invalid_argument("extract_multi_grid_inputs: one spare-bus set per grid, or none");
    const auto spare_of = [&spares](std::size_t p) -> const SpareBuses* {
        return p < spares.size() && spares[p].active() ? &spares[p] : nullptr;
    };
    MultiGridInputs out;
    out.n_union_bus = n_union_bus;
    out.own_ybus.resize(P);
    std::vector<LedgerData> ledgers;
    std::vector<YbusRm> ybus, ybus_base;   // own numbering: with the spare buses, without
    std::vector<Eigen::VectorXi> pvs, pqs;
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
            out.own_base_ledgers.push_back(in.ledger);
            ledgers.push_back(std::move(in.ledger));
        } else {
            auto& g = const_cast<ls2g::LSGrid&>(grid);
            ybus.emplace_back(g.get_Ybus_solver());
            V0 = grid.get_V_solver(); Sbus = grid.get_Sbus_solver();
            slack = grid.get_slack_ids_solver_numpy(); pv = grid.get_pv_solver_numpy(); pq = grid.get_pq_solver_numpy();
            ledgers.push_back(extract_ledger_data(grid, presolved_v, tol));
        }
        int n = static_cast<int>(ybus.back().rows());
        if (n == 0) throw std::invalid_argument("extract_multi_grid_inputs: grid " + std::to_string(p) + " is not solved");
        ybus_base.push_back(ybus.back());
        pvs.push_back(pv);
        pqs.push_back(pq);   // lightsim2grid's (common_reference may drop the distributed slack)
        if (const SpareBuses* sp = spare_of(p)) {
            // its spare buses: each starts from its parent's voltage, injects nothing, is PQ
            const int m = static_cast<int>(sp->parents.size());
            if (outer && sp->grid_bus.size() != sp->parents.size())
                throw std::invalid_argument("extract_multi_grid_inputs: grid " + std::to_string(p) +
                                            ": with the outer loops, each spare bus needs its grid bus");
            ybus.back() = spare_ybus(ybus_base.back(), *sp, p);
            out.own_ybus[p] = ybus.back();
            V0.conservativeResize(n + m);
            Sbus.conservativeResize(n + m);
            pq.conservativeResize(pq.size() + m);
            for (int k = 0; k < m; ++k) {
                V0(n + k) = V0(sp->parents[static_cast<std::size_t>(k)]);
                Sbus(n + k) = eigen_cplx_type(0., 0.);
                pq(pq.size() - m + k) = n + k;
            }
            n += m;
        }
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
    if (outer) common_outer_reference(ledgers, ybus_base, solver_to_union, n_union_bus);
    if (!outer) {
        common_reference(ledgers, ybus_base, pvs, pqs, solver_to_union, n_union_bus);
        // as the contingency analysis' factory: a slot per lone remote regulator, so a row
        // stranding its group repurposes its voltage row by value (handle_disconnected_grid)
        for (LedgerData& L : ledgers) reserve_stranded_controller_slots(L);
    }
    // the spare buses and the moves' entries, appended (as ContingencyAnalysisSession's base state
    // on its union pattern); with the outer loops every spare is switchable (PQ unless a row's moved
    // generator holds it PV) -- the rows are checked against the grid's own such ledger
    const auto extend = [&](LedgerData& L, std::size_t p) {
        const SpareBuses* sp = spare_of(p);
        if (sp == nullptr) return;
        const int n0 = static_cast<int>(ybus_base[p].rows());
        extend_ledger_union(L, static_cast<int>(sp->parents.size()), ybus[p], ybus_base[p]);
        if (outer)
            for (std::size_t k = 0; k < sp->parents.size(); ++k) L.switchable_vm_buses.push_back(n0 + static_cast<int>(k));
    };
    for (std::size_t p = 0; p < P; ++p) {
        extend(ledgers[p], p);
        if (outer) {
            out.own_ledgers.push_back(out.own_base_ledgers[p]);
            extend(out.own_ledgers.back(), p);
        }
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
    const std::vector<std::vector<int>>& branch_to_union, int n_union_bus, const MultiGridOptions& options,
    const std::vector<SpareBuses>& spares)
{
    if (branch_to_union.size() != grids.size())
        throw std::invalid_argument("make_multi_grid_session: one branch map per grid");
    const bool init = options.init_from_n_powerflow;
    std::vector<std::pair<std::string, double>> build_ms;
    auto t_phase = std::chrono::steady_clock::now();
    auto mark = [&](const char* what) {
        const auto now = std::chrono::steady_clock::now();
        build_ms.emplace_back(what, std::chrono::duration<double, std::milli>(now - t_phase).count());
        t_phase = now;
    };
    MultiGridInputs in = extract_multi_grid_inputs(grids, solver_to_union, n_union_bus, options.outer_loops,
                                                   /*resume_from_n=*/options.outer_loops && init,
                                                   /*presolved_v=*/init, options.tol_base, spares);
    mark("grid inputs and ledger merge");
    // the outer loops: each grid's device model, as a single-grid contingency analysis builds it
    // (init_from_n_powerflow: resumed from where its own solve left its loops)
    std::vector<std::shared_ptr<outer::OuterHook>> models;
    if (options.outer_loops) {
        outer::Ls2gModelOptions opt;
        opt.resume_from_n = init;
        for (std::size_t p = 0; p < grids.size(); ++p) {
            models.push_back(outer::make_device_outer_model(*grids[p], in.own_base_ledgers[p], opt));
            // its spare buses (bus moves), as a single-grid contingency analysis' set_spare_buses
            if (p < spares.size() && spares[p].active()) models.back()->set_spare_buses(in.own_ledgers[p], spares[p].grid_bus);
        }
        mark("outer models");
    }
    std::vector<SnapshotGraph> graphs;
    for (std::size_t p = 0; p < grids.size(); ++p) {
        const ls2g::LSGrid& grid = *grids[p];
        SnapshotGraph g;
        g.Ybus = grid.get_Ybus_solver();
        const int n = static_cast<int>(g.Ybus.rows());
        const BranchData bd = extract_branch_data(grid, n);
        g.branch_from = bd.branch_from;
        g.branch_to = bd.branch_to;
        g.yff_eff = bd.yff_eff; g.yft_eff = bd.yft_eff; g.ytf_eff = bd.ytf_eff; g.ytt_eff = bd.ytt_eff;
        g.bus_vn_kv = bd.bus_vn_kv;
        g.sn_mva = bd.sn_mva;
        const LimitData ld = extract_limits(grid, n);
        g.bus_vmin_kv = ld.bus_vmin_kv; g.bus_vmax_kv = ld.bus_vmax_kv;
        g.limit_a1_ka = ld.limit_a1_ka; g.limit_a2_ka = ld.limit_a2_ka;
        g.n_graph = n;
        if (p < spares.size() && spares[p].active()) {
            // its spare buses: its union pattern, each at its parent's voltage level (nominal
            // voltage, limits)
            g.Ybus = in.own_ybus[p];
            g.union_pattern = true;
            const std::vector<int>& par = spares[p].parents;
            const int m = static_cast<int>(par.size());
            for (RealVect* v : {&g.bus_vn_kv, &g.bus_vmin_kv, &g.bus_vmax_kv}) {
                v->conservativeResize(n + m);
                for (int k = 0; k < m; ++k) (*v)(n + k) = (*v)(par[static_cast<std::size_t>(k)]);
            }
        }
        g.solver_to_union = solver_to_union[p];
        g.branch_to_union = branch_to_union[p];
        // what a row may take out besides branches (shunts, loads, generators)
        g.trip = extract_element_trip_data(grid, n);
        g.gen = extract_gen_contingency_data(grid, n);
        graphs.push_back(std::move(g));
    }
    mark("graphs, branch data, limits");
    auto session = std::make_shared<MultiGridContingencySession>(std::move(in), std::move(graphs), options,
                                                                 std::move(models));
    build_ms.insert(build_ms.end(), session->build_ms.begin(), session->build_ms.end());
    session->build_ms = std::move(build_ms);
    return session;
}

}  // namespace multi_grid
