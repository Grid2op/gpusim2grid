// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "union_ledger.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>

#include "../ledger_extend.hpp"   // ledger_reference_bus, materialize_vc_custom_rows

namespace multi_grid {
namespace {

[[noreturn]] void refuse(std::size_t p, const std::string& what) {
    throw std::invalid_argument("merge_ledgers: grid " + std::to_string(p) + ": " + what);
}

// What the merge does not take yet.
void check_supported(const LedgerData& L, std::size_t p) {
    if (L.n_bc() > 0 || L.n_sc() > 0) refuse(p, "BranchControl / ShuntControl are not merged yet");
    if (!L.switchable_vm_buses.empty() && !L.outer_loops)
        refuse(p, "an extended ledger (switchable buses): merge lightsim2grid's own ledgers");
}

// Whether column key c is row key r's canonical partner.
bool canonical_pair(const EqKey& r, const EqKey& c) {
    return c.bus == r.bus && c.occ == r.occ &&
           ((r.kind == EqKind::P && c.kind == EqKind::Theta) || (r.kind == EqKind::Q && c.kind == EqKind::Vm) ||
            (r.kind == EqKind::CtrlRow && c.kind == EqKind::CtrlQ));
}

// Each row / column of grid p keyed in union buses, from the ledger's registrations.
void key_grid(const LedgerData& L, const std::vector<int>& to_union, std::size_t p,
              std::vector<EqKey>& rows, std::vector<EqKey>& cols) {
    const int n = L.dim_J;
    const EqKey unset{EqKind::P, -2, -1};
    rows.assign(n, unset);
    cols.assign(n, unset);
    std::map<std::pair<int, int>, int> occ;   // (kind, union bus) -> registrations so far
    auto put = [&](std::vector<EqKey>& slots, EqKind kind, int bus, int idx, const char* what) {
        if (idx < 0 || idx >= n) refuse(p, std::string(what) + " index out of range");
        if (bus < 0 || bus >= static_cast<int>(to_union.size())) refuse(p, std::string(what) + " bus out of range");
        const int ub = to_union[bus];
        const int k = occ[{static_cast<int>(kind), ub}]++;
        if (slots[idx].bus != -2) refuse(p, std::string(what) + " index registered twice");
        slots[idx] = EqKey{kind, ub, k};
    };
    for (std::size_t i = 0; i < L.p_rows.size(); ++i) put(rows, EqKind::P, L.p_buses[i], L.p_rows[i], "P row");
    for (std::size_t i = 0; i < L.q_rows.size(); ++i) put(rows, EqKind::Q, L.q_buses[i], L.q_rows[i], "Q row");
    for (std::size_t i = 0; i < L.theta_cols.size(); ++i)
        put(cols, EqKind::Theta, L.theta_buses[i], L.theta_cols[i], "theta column");
    for (std::size_t i = 0; i < L.vm_cols.size(); ++i) put(cols, EqKind::Vm, L.vm_buses[i], L.vm_cols[i], "Vm column");
    if (L.slack_col >= 0) {
        if (L.slack_col >= n || cols[L.slack_col].bus != -2) refuse(p, "slack column clashes");
        cols[L.slack_col] = EqKey{EqKind::SlackAbsorbed, -1, 0};
    }
    for (int c = 0; c < L.vc_n_controllers(); ++c) put(cols, EqKind::CtrlQ, L.vc_bus[c], L.vc_q_col[c], "controller Q column");
    for (int g = 0; g < L.vc_n_groups(); ++g) {
        put(rows, EqKind::VcVoltage, L.vc_reg_bus[g], L.vc_v_rows[g], "voltage row");
        for (int r : L.vc_share_rows[g]) put(rows, EqKind::VcShare, L.vc_reg_bus[g], r, "sharing row");
    }
    for (int i = 0; i < n; ++i) {
        if (rows[i].bus == -2) refuse(p, "J row " + std::to_string(i) + " is none the merge knows");
        if (cols[i].bus == -2) refuse(p, "J column " + std::to_string(i) + " is none the merge knows");
    }
    // a custom row whose diagonal is a controller's Q column takes that controller's key
    for (int i = 0; i < n; ++i)
        if ((rows[i].kind == EqKind::VcVoltage || rows[i].kind == EqKind::VcShare) && cols[i].kind == EqKind::CtrlQ)
            rows[i] = EqKey{EqKind::CtrlRow, cols[i].bus, cols[i].occ};
}

std::vector<int> map_buses(const std::vector<int>& buses, const std::vector<int>& to_union) {
    std::vector<int> out;
    out.reserve(buses.size());
    for (int b : buses) out.push_back(b >= 0 ? to_union[b] : -1);
    return out;
}

std::vector<int> map_idx(const std::vector<int>& idx, const std::vector<int>& of) {
    std::vector<int> out;
    out.reserve(idx.size());
    for (int i : idx) out.push_back(i >= 0 ? of[i] : -1);
    return out;
}

std::vector<int> map_bus_keyed(const std::vector<int>& m, const std::vector<int>& to_union,
                               const std::vector<int>& idx_of, int n_union_bus) {
    std::vector<int> out(n_union_bus, -1);
    for (std::size_t b = 0; b < m.size(); ++b)
        if (m[b] >= 0) out[to_union[b]] = idx_of[m[b]];
    return out;
}

std::vector<int> sorted_buses(const std::vector<int>& buses, const std::vector<int>& to_union) {
    std::vector<int> out = map_buses(buses, to_union);
    std::sort(out.begin(), out.end());
    return out;
}

// Grid p's ledger in the union numbering, its own values, no skeleton.
LedgerData translate(const LedgerData& G, const std::vector<int>& to_union, const std::vector<int>& row_of,
                     const std::vector<int>& col_of, int n_union_bus, int dim) {
    LedgerData L = G;
    L.n_bus = n_union_bus;
    L.dim_J = dim;
    L.J_outer.clear();
    L.J_inner.clear();
    L.p_row_of_bus = map_bus_keyed(G.p_row_of_bus, to_union, row_of, n_union_bus);
    L.q_row_of_bus = map_bus_keyed(G.q_row_of_bus, to_union, row_of, n_union_bus);
    L.theta_col_of_bus = map_bus_keyed(G.theta_col_of_bus, to_union, col_of, n_union_bus);
    L.vm_col_of_bus = map_bus_keyed(G.vm_col_of_bus, to_union, col_of, n_union_bus);
    L.q_col_of_bus = map_bus_keyed(G.q_col_of_bus, to_union, col_of, n_union_bus);
    L.p_buses = map_buses(G.p_buses, to_union);         L.p_rows = map_idx(G.p_rows, row_of);
    L.q_buses = map_buses(G.q_buses, to_union);         L.q_rows = map_idx(G.q_rows, row_of);
    L.theta_buses = map_buses(G.theta_buses, to_union); L.theta_cols = map_idx(G.theta_cols, col_of);
    L.vm_buses = map_buses(G.vm_buses, to_union);       L.vm_cols = map_idx(G.vm_cols, col_of);
    if (G.slack_col >= 0) {
        L.slack_col = col_of[G.slack_col];
        L.slack_weights.assign(n_union_bus, 0.0);
        for (std::size_t b = 0; b < G.slack_weights.size(); ++b) L.slack_weights[to_union[b]] = G.slack_weights[b];
    }
    L.slack_participant_buses = sorted_buses(G.slack_participant_buses, to_union);
    L.hvdc_bus1 = map_buses(G.hvdc_bus1, to_union);
    L.hvdc_bus2 = map_buses(G.hvdc_bus2, to_union);
    L.hvdc_frz_bus1 = map_buses(G.hvdc_frz_bus1, to_union);
    L.hvdc_frz_bus2 = map_buses(G.hvdc_frz_bus2, to_union);
    L.vc_bus = map_buses(G.vc_bus, to_union);
    L.vc_reg_bus = map_buses(G.vc_reg_bus, to_union);
    L.vc_q_col = map_idx(G.vc_q_col, col_of);
    L.vc_free_vm_slack_buses = sorted_buses(G.vc_free_vm_slack_buses, to_union);
    L.vc_v_rows = map_idx(G.vc_v_rows, row_of);
    for (std::size_t g = 0; g < G.vc_share_rows.size(); ++g) L.vc_share_rows[g] = map_idx(G.vc_share_rows[g], row_of);
    L.switchable_vm_buses = sorted_buses(G.switchable_vm_buses, to_union);
    // its spare buses (bus moves, extend_ledger_union): by id on the union, pinned in its base solve
    std::vector<int> spares = G.spare_buses;
    if (spares.empty())
        for (int b = G.n_bus - G.n_spare_buses; b < G.n_bus; ++b) spares.push_back(b);
    L.spare_buses = sorted_buses(spares, to_union);
    L.n_spare_buses = 0;
    // the ordering constraints name pivots: kept when every one of them stayed on the diagonal
    bool on_diag = true;
    for (const std::vector<int>* v : {&G.ord_follow, &G.ord_lead})
        for (int i : *v) on_diag = on_diag && (i < 0 || row_of[i] == col_of[i]);
    L.ord_follow = map_idx(G.ord_follow, row_of);
    L.ord_lead = map_idx(G.ord_lead, row_of);
    if (!on_diag) {
        L.ord_constraints_read = false;
        L.ord_follow_ptr.clear(); L.ord_follow.clear();
        L.ord_lead_ptr.clear();   L.ord_lead.clear(); L.ord_in_order.clear();
    }
    return L;
}

}  // namespace

UnionLedger merge_ledgers(const std::vector<LedgerData>& grids_in,
                          const std::vector<std::vector<int>>& solver_to_union,
                          int n_union_bus) {
    if (grids_in.empty()) throw std::invalid_argument("merge_ledgers: no grid");
    if (solver_to_union.size() != grids_in.size())
        throw std::invalid_argument("merge_ledgers: one solver_to_union map per grid");
    const std::size_t P = grids_in.size();
    std::vector<LedgerData> grids = grids_in;   // custom rows frozen explicitly on a copy
    for (std::size_t p = 0; p < P; ++p) {
        LedgerData& L = grids[p];
        check_supported(L, p);
        if (static_cast<int>(solver_to_union[p].size()) != L.n_bus)
            refuse(p, "solver_to_union has " + std::to_string(solver_to_union[p].size()) + " buses, the ledger " +
                      std::to_string(L.n_bus));
        for (int u : solver_to_union[p])
            if (u < 0 || u >= n_union_bus) refuse(p, "a union bus out of range");
        if (L.has_multislack() != grids[0].has_multislack())
            refuse(p, "every grid must use the distributed slack, or none");
        if (L.outer_loops != grids[0].outer_loops) refuse(p, "every grid must be an outer-loop grid, or none");
        materialize_vc_custom_rows(L);
    }

    // ---- one angle reference for every distributed-slack grid
    if (grids[0].has_multislack()) {
        int ref0 = -1;
        for (std::size_t p = 0; p < P; ++p) {
            const int r = ledger_reference_bus(grids[p]);
            if (r < 0) refuse(p, "its distributed slack has no single angle reference");
            const int ur = solver_to_union[p][r];
            if (p == 0) ref0 = ur;
            else if (ur != ref0) refuse(p, "its angle reference is not grid 0's: move it there first (move_reference)");
        }
    }

    // ---- keys, then the union indices by pairs: the grids' diagonals first
    std::vector<std::vector<EqKey>> rkeys(P), ckeys(P);
    for (std::size_t p = 0; p < P; ++p) key_grid(grids[p], solver_to_union[p], p, rkeys[p], ckeys[p]);
    std::map<EqKey, int> row_index, col_index;
    UnionLedger U;
    auto add_pair = [&](const EqKey& r, const EqKey& c) {
        const int k = static_cast<int>(U.row_keys.size());
        row_index.emplace(r, k);
        col_index.emplace(c, k);
        U.row_keys.push_back(r);
        U.col_keys.push_back(c);
    };
    for (std::size_t p = 0; p < P; ++p)
        for (std::size_t i = 0; i < rkeys[p].size(); ++i)
            if (!row_index.count(rkeys[p][i]) && !col_index.count(ckeys[p][i])) add_pair(rkeys[p][i], ckeys[p][i]);
    std::vector<EqKey> left_rows, left_cols;   // first seen over the grids
    {
        std::set<EqKey> seen_r, seen_c;
        for (std::size_t p = 0; p < P; ++p)
            for (std::size_t i = 0; i < rkeys[p].size(); ++i) {
                if (!row_index.count(rkeys[p][i]) && seen_r.insert(rkeys[p][i]).second) left_rows.push_back(rkeys[p][i]);
                if (!col_index.count(ckeys[p][i]) && seen_c.insert(ckeys[p][i]).second) left_cols.push_back(ckeys[p][i]);
            }
    }
    if (left_rows.size() != left_cols.size())
        throw std::invalid_argument("merge_ledgers: the union has " + std::to_string(row_index.size() + left_rows.size()) +
                                    " equations for " + std::to_string(col_index.size() + left_cols.size()) + " unknowns");
    {
        std::vector<char> used(left_cols.size(), 0);
        std::vector<EqKey> unpaired;
        for (const EqKey& r : left_rows) {
            std::size_t j = 0;
            while (j < left_cols.size() && (used[j] || !canonical_pair(r, left_cols[j]))) ++j;
            if (j == left_cols.size()) { unpaired.push_back(r); continue; }
            used[j] = 1;
            add_pair(r, left_cols[j]);
        }
        std::size_t j = 0;
        for (const EqKey& r : unpaired) {
            while (used[j]) ++j;
            used[j] = 1;
            add_pair(r, left_cols[j]);
        }
    }
    const int dim = static_cast<int>(U.row_keys.size());
    U.row_of.resize(P);
    U.col_of.resize(P);
    U.absent.resize(P);
    U.off_diagonal.assign(P, 0);
    for (std::size_t p = 0; p < P; ++p) {
        for (const EqKey& k : rkeys[p]) U.row_of[p].push_back(row_index.at(k));
        for (const EqKey& k : ckeys[p]) U.col_of[p].push_back(col_index.at(k));
        for (std::size_t i = 0; i < rkeys[p].size(); ++i) U.off_diagonal[p] += U.row_of[p][i] != U.col_of[p][i];
    }

    // ---- the union pattern, then each grid's absent rows / columns paired by value
    std::set<std::pair<int, int>> entries;
    for (std::size_t p = 0; p < P; ++p) {
        const LedgerData& L = grids[p];
        for (int r = 0; r < L.dim_J; ++r)
            for (int k = L.J_outer[r]; k < L.J_outer[r + 1]; ++k)
                entries.emplace(U.row_of[p][r], U.col_of[p][L.J_inner[k]]);
    }
    for (std::size_t p = 0; p < P; ++p) {
        std::vector<char> has_row(dim, 0), has_col(dim, 0);
        for (int r : U.row_of[p]) has_row[r] = 1;
        for (int c : U.col_of[p]) has_col[c] = 1;
        std::vector<int> rows, cols;
        for (int k = 0; k < dim; ++k) {
            if (!has_row[k] && !has_col[k]) U.absent[p].emplace_back(k, k);   // on the diagonal
            else if (!has_row[k]) rows.push_back(k);
            else if (!has_col[k]) cols.push_back(k);
        }
        std::vector<char> used(cols.size(), 0);
        std::vector<int> unpaired;
        for (int r : rows) {
            std::size_t j = 0;
            while (j < cols.size() && (used[j] || !canonical_pair(U.row_keys[r], U.col_keys[cols[j]]))) ++j;
            if (j == cols.size()) { unpaired.push_back(r); continue; }
            used[j] = 1;
            U.absent[p].emplace_back(r, cols[j]);
        }
        std::size_t j = 0;
        for (int r : unpaired) {
            while (used[j]) ++j;
            used[j] = 1;
            U.absent[p].emplace_back(r, cols[j]);
        }
        std::sort(U.absent[p].begin(), U.absent[p].end());
        for (const auto& rc : U.absent[p]) entries.insert(rc);
    }

    // ---- every grid in the union numbering; the union ledger is grid 0's with the skeleton
    for (std::size_t p = 0; p < P; ++p) {
        U.grids.push_back(translate(grids[p], solver_to_union[p], U.row_of[p], U.col_of[p], n_union_bus, dim));
        for (const auto& rc : U.absent[p]) {
            U.grids[p].absent_rows.push_back(rc.first);
            U.grids[p].absent_cols.push_back(rc.second);
        }
    }
    LedgerData& L = U.ledger;
    L = U.grids[0];
    L.J_outer.assign(dim + 1, 0);
    L.J_inner.reserve(entries.size());
    for (const auto& rc : entries) {   // std::set order: by row, then column
        ++L.J_outer[rc.first + 1];
        L.J_inner.push_back(rc.second);
    }
    for (int r = 0; r < dim; ++r) L.J_outer[r + 1] += L.J_outer[r];

    // bus-keyed maps and registration lists: grid 0's, then what each later grid adds; a
    // bus a later grid registers in another row / column than the union's is refused
    std::vector<char> row_listed(dim, 0), col_listed(dim, 0);
    for (int r : L.p_rows) row_listed[r] = 1;
    for (int r : L.q_rows) row_listed[r] = 1;
    for (int c : L.theta_cols) col_listed[c] = 1;
    for (int c : L.vm_cols) col_listed[c] = 1;
    for (std::size_t p = 1; p < P; ++p) {
        const LedgerData& G = U.grids[p];
        auto merge_map = [&](const std::vector<int>& from, std::vector<int>& into, const char* what) {
            for (int b = 0; b < n_union_bus; ++b) {
                if (from[b] < 0) continue;
                if (into[b] < 0) into[b] = from[b];
                else if (into[b] != from[b])
                    refuse(p, std::string(what) + " of union bus " + std::to_string(b) + " is another registration");
            }
        };
        merge_map(G.p_row_of_bus, L.p_row_of_bus, "the P row");
        merge_map(G.q_row_of_bus, L.q_row_of_bus, "the Q row");
        merge_map(G.theta_col_of_bus, L.theta_col_of_bus, "the theta column");
        merge_map(G.vm_col_of_bus, L.vm_col_of_bus, "the Vm column");
        auto merge_list = [&](const std::vector<int>& buses, const std::vector<int>& idx, std::vector<int>& out_b,
                              std::vector<int>& out_i, std::vector<char>& listed) {
            for (std::size_t i = 0; i < idx.size(); ++i)
                if (!listed[idx[i]]) {
                    listed[idx[i]] = 1;
                    out_b.push_back(buses[i]);
                    out_i.push_back(idx[i]);
                }
        };
        merge_list(G.p_buses, G.p_rows, L.p_buses, L.p_rows, row_listed);
        merge_list(G.q_buses, G.q_rows, L.q_buses, L.q_rows, row_listed);
        merge_list(G.theta_buses, G.theta_cols, L.theta_buses, L.theta_cols, col_listed);
        merge_list(G.vm_buses, G.vm_cols, L.vm_buses, L.vm_cols, col_listed);
    }
    if (P == 1) return U;   // grid 0's own ledger, as it is

    // the buses some grid may share the slack from: listed when the grids' differ
    if (L.has_multislack()) {
        // a bus with an entry in the slack_absorbed column, whatever its weight (0: its units held
        // at a bound, a reference sharing nothing), as AcPfNrState reads a grid's own ledger
        auto participants = [&](std::size_t p) {
            if (!U.grids[p].slack_participant_buses.empty()) return U.grids[p].slack_participant_buses;
            const LedgerData& G = grids[p];
            std::vector<int> out;
            for (int b = 0; b < G.n_bus; ++b) {
                const int r = G.p_row_of_bus[b];
                if (r >= 0 && std::find(G.J_inner.begin() + G.J_outer[r], G.J_inner.begin() + G.J_outer[r + 1],
                                        G.slack_col) != G.J_inner.begin() + G.J_outer[r + 1])
                    out.push_back(solver_to_union[p][b]);
            }
            std::sort(out.begin(), out.end());
            return out;
        };
        std::set<int> all;
        bool same = true;
        const std::vector<int> first = participants(0);
        for (std::size_t p = 0; p < P; ++p) {
            const std::vector<int> pg = participants(p);
            same = same && pg == first;
            all.insert(pg.begin(), pg.end());
        }
        if (!same) L.slack_participant_buses.assign(all.begin(), all.end());
    }

    // every grid's ordering constraints (those that stayed on the diagonal), deduplicated
    bool read = true;
    for (const LedgerData& G : U.grids) read = read && G.ord_constraints_read;
    L.ord_follow_ptr.clear(); L.ord_lead_ptr.clear();
    L.ord_follow.clear(); L.ord_lead.clear(); L.ord_in_order.clear();
    L.ord_constraints_read = read;
    if (read) {
        L.ord_follow_ptr = {0};
        L.ord_lead_ptr = {0};
        std::set<std::tuple<std::vector<int>, std::vector<int>, char>> seen;
        for (const LedgerData& G : U.grids)
            for (int c = 0; c < G.ord_n_constraints(); ++c) {
                std::vector<int> f(G.ord_follow.begin() + G.ord_follow_ptr[c],
                                   G.ord_follow.begin() + G.ord_follow_ptr[c + 1]);
                std::vector<int> l(G.ord_lead.begin() + G.ord_lead_ptr[c], G.ord_lead.begin() + G.ord_lead_ptr[c + 1]);
                if (!seen.emplace(f, l, G.ord_in_order[c]).second) continue;
                L.ord_follow.insert(L.ord_follow.end(), f.begin(), f.end());
                L.ord_lead.insert(L.ord_lead.end(), l.begin(), l.end());
                L.ord_follow_ptr.push_back(static_cast<int>(L.ord_follow.size()));
                L.ord_lead_ptr.push_back(static_cast<int>(L.ord_lead.size()));
                L.ord_in_order.push_back(G.ord_in_order[c]);
            }
    }
    return U;
}

LedgerData snapshot_ledger(const UnionLedger& U, std::size_t p) {
    if (p >= U.grids.size()) throw std::out_of_range("snapshot_ledger: no such grid");
    LedgerData L = U.grids[p];
    L.J_outer = U.ledger.J_outer;
    L.J_inner = U.ledger.J_inner;
    return L;
}

}  // namespace multi_grid
