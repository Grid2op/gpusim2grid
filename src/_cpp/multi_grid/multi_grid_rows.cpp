// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "multi_grid_rows.hpp"

#include "../gen_contingency_rows.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>

namespace multi_grid {
namespace {

int to_union(const std::vector<int>& map, int b, const char* what)
{
    if (b < 0) return b;
    if (b >= static_cast<int>(map.size()))
        throw std::out_of_range(std::string("[multi_grid] ") + what + ": bus out of range");
    return map[static_cast<size_t>(b)];
}

}  // namespace

MaskConfig own_mask_config(const MaskConfig& union_cfg, const std::vector<int>& solver_to_union)
{
    const int n_own = static_cast<int>(solver_to_union.size());
    // union bus -> own bus (-1: the snapshot does not have it)
    int n_union = 0;
    for (int u : solver_to_union) n_union = std::max(n_union, u + 1);
    std::vector<int> own_of(static_cast<size_t>(n_union), -1);
    for (int b = 0; b < n_own; ++b) own_of[static_cast<size_t>(solver_to_union[static_cast<size_t>(b)])] = b;
    const auto own = [&](int u) {
        return (u >= 0 && u < n_union) ? own_of[static_cast<size_t>(u)] : -1;
    };
    const auto restrict_flags = [&](const std::vector<char>& f) {
        std::vector<char> out;
        if (f.empty()) return out;
        out.assign(static_cast<size_t>(n_own), 0);
        for (int b = 0; b < n_own; ++b) out[static_cast<size_t>(b)] = f[static_cast<size_t>(solver_to_union[static_cast<size_t>(b)])];
        return out;
    };

    MaskConfig cfg;
    cfg.is_reference_bus       = restrict_flags(union_cfg.is_reference_bus);
    cfg.is_hard_controller_bus = restrict_flags(union_cfg.is_hard_controller_bus);
    cfg.vc_bus.reserve(union_cfg.vc_bus.size());
    for (int u : union_cfg.vc_bus) {
        const int b = own(u);
        if (b < 0) throw std::runtime_error("[multi_grid] a controller of the snapshot stands on a bus it lacks");
        cfg.vc_bus.push_back(b);
    }
    cfg.vc_reg_bus.reserve(union_cfg.vc_reg_bus.size());
    for (int u : union_cfg.vc_reg_bus) {
        const int b = own(u);
        if (b < 0) throw std::runtime_error("[multi_grid] a group of the snapshot regulates a bus it lacks");
        cfg.vc_reg_bus.push_back(b);
    }
    cfg.vc_group         = union_cfg.vc_group;
    cfg.vc_grp_start     = union_cfg.vc_grp_start;
    cfg.vc_grp_count     = union_cfg.vc_grp_count;
    cfg.vc_vrow_qcol_pos = union_cfg.vc_vrow_qcol_pos;
    cfg.vc_held          = union_cfg.vc_held;
    cfg.vc_hold_by_value = union_cfg.vc_hold_by_value;
    return cfg;
}

SnapshotRows build_snapshot_rows(const SnapshotGraph& g, const MaskConfig& union_cfg,
                                 const SnapshotRowLists& L, bool mask_mode, const LedgerData* outer_ledger)
{
    static const char* who = "[multi_grid] rows";
    const int n_own = static_cast<int>(g.Ybus.rows());
    if (static_cast<int>(g.solver_to_union.size()) != n_own)
        throw std::invalid_argument("[multi_grid] solver_to_union must have one entry per bus of the grid");
    if (g.branch_to_union.size() != static_cast<size_t>(g.branch_from.size()))
        throw std::invalid_argument("[multi_grid] branch_to_union must have one entry per branch of the grid");
    const size_t n = L.size();
    const auto sized = [n](const auto& v, const char* what) {
        if (!v.empty() && v.size() != n)
            throw std::invalid_argument(std::string("[multi_grid] rows: ") + what + " must have one list per row, or none");
    };
    sized(L.side1, "side1"); sized(L.side2, "side2"); sized(L.shunts, "shunts"); sized(L.loads, "loads");
    sized(L.gens, "gens"); sized(L.triplets, "triplets"); sized(L.blocks, "blocks"); sized(L.reasons, "reasons");
    sized(L.empty_buses, "empty_buses"); sized(L.sbus, "sbus"); sized(L.pv_release, "pv_release");
    sized(L.pv_set, "pv_set"); sized(L.gen_bus, "gen_bus");
    sized(L.load_bus, "load_bus");
    const int n_graph = g.n_graph >= 0 ? g.n_graph : n_own;
    static const std::vector<int> none;
    const auto at = [&none](const std::vector<std::vector<int>>& v, size_t r) -> const std::vector<int>& {
        return v.empty() ? none : v[r];
    };
    const int n_bra = static_cast<int>(g.branch_from.size());

    SnapshotRows out;
    out.rows.reserve(n);
    out.sbus.assign(n, {});
    out.pv_to_pq.assign(n, {});
    out.gen_bus.assign(n, {});
    out.reason.assign(n, std::string());
    if (!L.reasons.empty()) out.reason = L.reasons;
    for (size_t r = 0; r < n; ++r) {
        for (const auto* ids : {&L.branches[r], &at(L.side1, r), &at(L.side2, r)})
            element_trips::check_ids(*ids, n_bra, "branch", who);
        element_trips::check_ids(at(L.shunts, r), g.trip.n_shunt, "shunt", who);
        element_trips::check_ids(at(L.loads, r), g.trip.n_load, "load", who);
        element_trips::check_ids(at(L.gens, r), g.gen.n_gen, "generator", who);
        Contingency c = build_contingency_from_branch_ids(L.branches[r], g.branch_from, g.branch_to,
                                                          g.yff_eff, g.yft_eff, g.ytf_eff, g.ytt_eff);
        // the branches opened at one end only: their kept end stays, Kron-reduced
        if (!at(L.side1, r).empty())
            append_one_side_trips(c, L.side1[r], 1, g.branch_from, g.branch_to, g.yff_eff, g.yft_eff, g.ytf_eff, g.ytt_eff);
        if (!at(L.side2, r).empty())
            append_one_side_trips(c, L.side2[r], 2, g.branch_from, g.branch_to, g.yff_eff, g.yft_eff, g.ytf_eff, g.ytt_eff);
        for (const auto& t : element_trips::shunt_triplets(g.trip, at(L.shunts, r)))
            c.triplets.push_back({t.bus, t.bus, t.re, t.im});
        if (!L.triplets.empty())
            for (const auto& [i, j, re, im] : L.triplets[r]) {
                if (i < 0 || j < 0 || i >= n_own || j >= n_own)
                    throw std::out_of_range("[multi_grid] rows: a triplet outside the grid's buses");
                c.triplets.push_back({i, j, re, im});
            }
        // the loads and generators it takes out leave its Sbus (own buses here)
        if (!at(L.loads, r).empty() || !at(L.gens, r).empty())
            out.sbus[r] = element_trips::sbus_delta(g.trip, at(L.loads, r), at(L.gens, r), g.gen.bus,
                                                    g.gen.vreg_on, g.gen.target_q_mvar);
        // bus moves: the buses it empties, the injections it moves (a spare bus they reach is used)
        if (!L.empty_buses.empty())
            for (int b : L.empty_buses[r]) {
                if (b < 0 || b >= n_graph) throw std::out_of_range("[multi_grid] rows: an empty bus outside the grid's buses");
                c.empty_buses.push_back(b);
            }
        if (!L.sbus.empty())
            for (const auto& [b, ds] : L.sbus[r]) {
                if (b < 0 || b >= n_own) throw std::out_of_range("[multi_grid] rows: a moved injection outside the buses");
                out.sbus[r].emplace_back(b, ds);
                c.injection_buses.push_back(b);
            }
        out.rows.push_back(std::move(c));
    }

    // generator trips: the buses a row leaves without a local regulator turn PQ on it, which the
    // outer loops' ledger reserved (ReactiveLimits holds every bus a machine regulates); a
    // controller of a voltage-control group leaves its group by value
    bool any_gen = false;
    for (size_t r = 0; r < n && !L.gens.empty(); ++r) any_gen = any_gen || !L.gens[r].empty();
    if (any_gen) {
        for (size_t r = 0; r < n; ++r) {
            const std::vector<int>& gens = L.gens[r];
            if (gens.empty() || !out.reason[r].empty()) continue;   // (a reason given: kept)
            if (outer_ledger == nullptr) {
                out.reason[r] = "a generator trip in a multi-grid batch needs the outer loops (not supported "
                                "without them yet)";
                continue;
            }
            for (int gid : gens) {
                out.reason[r] = gen_contingency::gen_unsupported(g.gen, gid, false, false);
                if (!out.reason[r].empty()) break;
            }
            if (out.reason[r].empty()) {
                std::vector<int> sorted = gens;
                std::sort(sorted.begin(), sorted.end());
                sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
                std::vector<int> tripped = gen_contingency::tripped_controllers(*outer_ledger, sorted, {}, {});
                out.reason[r] = gen_contingency::tripped_controllers_unsupported(*outer_ledger, tripped);
                if (out.reason[r].empty()) out.rows[r].vc_tripped = std::move(tripped);
            }
        }
        std::vector<int> required;
        std::vector<std::vector<int>> slack_off;
        gen_contingency::prepare_rows(g.gen, static_cast<int>(n),
                                      [&](int r, gen_contingency::RowOff& off) {
                                          if (out.reason[static_cast<size_t>(r)].empty()) off.gens = L.gens[static_cast<size_t>(r)];
                                      },
                                      outer_ledger, required, out.pv_to_pq, slack_off);
        if (outer_ledger != nullptr) {
            const std::vector<int>& sw = outer_ledger->switchable_vm_buses;
            for (size_t r = 0; r < n; ++r)
                for (int b : out.pv_to_pq[r])
                    if (std::find(sw.begin(), sw.end(), b) == sw.end()) {
                        out.reason[r] = "releases bus " + std::to_string(b) + ", which the outer loops' ledger has not reserved";
                        out.pv_to_pq[r].clear();
                        break;
                    }
        }
    }
    // generator moves: the PV buses they release turn PQ on the row, the buses they hold PV and the
    // released ones must be switchable in the outer loops' ledger (every spare, every bus a machine
    // holds), the loops then hold the moved generators where they are
    for (size_t r = 0; r < n; ++r) {
        const bool moves = (!L.pv_release.empty() && !L.pv_release[r].empty()) ||
                           (!L.pv_set.empty() && !L.pv_set[r].empty()) || (!L.gen_bus.empty() && !L.gen_bus[r].empty());
        if (!moves || !out.reason[r].empty()) continue;
        if (outer_ledger == nullptr) {
            out.reason[r] = "a generator move in a multi-grid batch needs the outer loops (not supported without "
                            "them yet)";
            continue;
        }
        const std::vector<int>& sw = outer_ledger->switchable_vm_buses;
        const auto reserved = [&sw](int b) { return std::find(sw.begin(), sw.end(), b) != sw.end(); };
        for (int b : at(L.pv_release, r))
            if (!reserved(b)) { out.reason[r] = "releases bus " + std::to_string(b) + ", which the outer loops' ledger has not reserved"; break; }
        if (!L.pv_set.empty())
            for (const auto& bv : L.pv_set[r])
                if (out.reason[r].empty() && !reserved(bv.first))
                    out.reason[r] = "holds bus " + std::to_string(bv.first) + " PV, which the outer loops' ledger has not reserved";
        if (!out.reason[r].empty()) continue;
        std::vector<int>& to_pq = out.pv_to_pq[r];
        for (int b : at(L.pv_release, r)) to_pq.push_back(b);
        std::sort(to_pq.begin(), to_pq.end());
        to_pq.erase(std::unique(to_pq.begin(), to_pq.end()), to_pq.end());
        if (!L.gen_bus.empty()) {
            for (const auto& [gid, b] : L.gen_bus[r])
                if (gid < 0 || gid >= g.gen.n_gen || b < 0 || b >= n_own)
                    throw std::out_of_range("[multi_grid] rows: a moved generator or its bus out of range");
            out.gen_bus[r] = L.gen_bus[r];
        }
    }
    for (size_t r = 0; r < n; ++r)
        if (!out.reason[r].empty()) {
            out.rows[r].skip = true;   // not simulated (compute_component_masks / check_connectivity)
            out.gen_bus[r].clear();
            out.rows[r].vc_tripped.clear();
            out.sbus[r].clear();
        }

    // the check reads the patches' positions in the grid's own Ybus
    resolve_indices(out.rows, g.Ybus.outerIndexPtr(), g.Ybus.innerIndexPtr());
    if (mask_mode)
        compute_component_masks(out.rows, g.Ybus, own_mask_config(union_cfg, g.solver_to_union), n_graph,
                                g.union_pattern);
    else
        check_connectivity(out.rows, g.Ybus, n_graph, g.union_pattern);

    for (size_t r = 0; r < n; ++r) {
        Contingency& c = out.rows[r];
        for (Triplet& t : c.triplets) {
            t.row = to_union(g.solver_to_union, t.row, "triplet");
            t.col = to_union(g.solver_to_union, t.col, "triplet");
            t.k = -1;
        }
        for (int& b : c.masked_buses) b = to_union(g.solver_to_union, b, "masked bus");
        std::sort(c.masked_buses.begin(), c.masked_buses.end());
        for (int& br : c.tripped_branches) {
            if (br < 0 || br >= static_cast<int>(g.branch_to_union.size()))
                throw std::out_of_range("[multi_grid] tripped branch out of range");
            br = g.branch_to_union[static_cast<size_t>(br)];
        }
        // its empty buses (bus moves: the ones it empties, the spare ones it does not use) are masked
        // whatever handle_disconnected_grid, with its islands (as ContingencyBatch)
        if (!c.disconnected && !c.empty_effective.empty()) {
            std::vector<int> merged;
            for (int& b : c.empty_effective) b = to_union(g.solver_to_union, b, "empty bus");
            std::sort(c.empty_effective.begin(), c.empty_effective.end());
            std::sort(c.masked_buses.begin(), c.masked_buses.end());
            std::set_union(c.masked_buses.begin(), c.masked_buses.end(), c.empty_effective.begin(),
                           c.empty_effective.end(), std::back_inserter(merged));
            c.masked_buses.swap(merged);
        }
        c.empty_effective.clear();
        c.empty_buses.clear();
        c.injection_buses.clear();
        // its own blocks: union branch and ends, the current bases of the two sides (the nominal
        // voltage of its bus, the other end's when it is Kron-reduced), as the single-grid facade
        if (!L.blocks.empty() && c.own_branches.empty() && !c.skip) {
            for (const auto& [b, y11, y12, y21, y22, f2, t2] : L.blocks[r]) {
                if (b < 0 || b >= n_bra) throw std::out_of_range("[multi_grid] rows: a block's branch out of range");
                // its ends: the grid's, or where the row's moves put them
                const int f = f2 == -2 ? g.branch_from(b) : f2, t = t2 == -2 ? g.branch_to(b) : t2;
                if (f >= n_own || t >= n_own || f < -1 || t < -1)
                    throw std::out_of_range("[multi_grid] rows: a block's end out of range");
                RowBranchBlock ob;
                ob.branch = g.branch_to_union[static_cast<size_t>(b)];
                ob.from = f >= 0 ? to_union(g.solver_to_union, f, "block") : -1;
                ob.to = t >= 0 ? to_union(g.solver_to_union, t, "block") : -1;
                ob.y[0] = y11; ob.y[1] = y12; ob.y[2] = y21; ob.y[3] = y22;
                const auto base = [&](int own, int other) {
                    const int bus = own >= 0 ? own : other;
                    return bus >= 0 ? g.sn_mva * 1e6 / (std::sqrt(3.0) * g.bus_vn_kv(bus) * 1e3) : 0.;
                };
                ob.base_or_A = base(f, t);
                ob.base_ex_A = base(t, f);
                c.own_branches.push_back(ob);
            }
            std::sort(c.own_branches.begin(), c.own_branches.end(),
                      [](const RowBranchBlock& a, const RowBranchBlock& b) { return a.branch < b.branch; });
            for (size_t k = 1; k < c.own_branches.size(); ++k)
                if (c.own_branches[k].branch == c.own_branches[k - 1].branch)
                    throw std::invalid_argument("[multi_grid] rows: a branch twice in a row's blocks");
        }
        // one entry per union bus, sorted (the device adds them without atomics)
        std::map<int, std::complex<double>> merged;
        for (const auto& [b, ds] : out.sbus[r])
            if (b >= 0) merged[to_union(g.solver_to_union, b, "Sbus change")] += ds;
        out.sbus[r].assign(merged.begin(), merged.end());
    }
    return out;
}

namespace {

template <typename T>
void cat(std::vector<T>& a, const std::vector<T>& b) { a.insert(a.end(), b.begin(), b.end()); }

void cat_ranges(std::vector<ChunkPatchRange>& a, const std::vector<ChunkPatchRange>& b, int shift)
{
    for (const ChunkPatchRange& r : b) a.push_back(ChunkPatchRange{r.start + shift, r.count});
}

}  // namespace

void append_mask_entries(MaskEntries& dst, const MaskEntries& src)
{
    cat_ranges(dst.row_ranges, src.row_ranges, static_cast<int>(dst.slot.size()));
    cat(dst.slot, src.slot); cat(dst.row, src.row); cat(dst.diag, src.diag);
    cat_ranges(dst.v_ranges, src.v_ranges, static_cast<int>(dst.v_slot.size()));
    cat(dst.v_slot, src.v_slot); cat(dst.v_bus, src.v_bus);
    cat_ranges(dst.jov_ranges, src.jov_ranges, static_cast<int>(dst.jov_slot.size()));
    cat(dst.jov_slot, src.jov_slot); cat(dst.jov_pos, src.jov_pos); cat(dst.jov_val, src.jov_val);
    cat_ranges(dst.str_ranges, src.str_ranges, static_cast<int>(dst.str_slot.size()));
    cat(dst.str_slot, src.str_slot); cat(dst.str_grp, src.str_grp);
    cat_ranges(dst.vcp_ranges, src.vcp_ranges, static_cast<int>(dst.vcp_slot.size()));
    cat(dst.vcp_slot, src.vcp_slot); cat(dst.vcp_row, src.vcp_row); cat(dst.vcp_ctrl, src.vcp_ctrl);
    cat(dst.vcp_target, src.vcp_target);
}

}  // namespace multi_grid
