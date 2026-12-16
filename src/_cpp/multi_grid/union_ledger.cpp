// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "union_ledger.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

#include "../ledger_extend.hpp"   // ledger_reference_bus

namespace multi_grid {
namespace {

[[noreturn]] void refuse(std::size_t p, const std::string& what) {
    throw std::invalid_argument("merge_ledgers: grid " + std::to_string(p) + ": " + what);
}

// What step 1a does not merge yet.
void check_supported(const LedgerData& L, std::size_t p) {
    if (L.has_voltage_control()) refuse(p, "voltage control groups are not merged yet");
    if (L.has_hvdc() || !L.hvdc_frz_bus1.empty()) refuse(p, "HVDC lines are not merged yet");
    if (L.n_bc() > 0 || L.n_sc() > 0) refuse(p, "BranchControl / ShuntControl are not merged yet");
    if (L.outer_loops) refuse(p, "outer-loop ledgers are not merged yet");
    if (!L.switchable_vm_buses.empty() || L.n_spare_buses > 0)
        refuse(p, "an extended ledger (switchable / spare buses): merge lightsim2grid's own ledgers");
}

// Each row / column of grid p keyed in union buses, from the ledger's registration lists.
void key_grid(const LedgerData& L, const std::vector<int>& to_union, std::size_t p,
              std::vector<EqKey>& rows, std::vector<EqKey>& cols) {
    const int n = L.dim_J;
    rows.assign(n, EqKey{EqKind::P, -2, -1});
    cols.assign(n, EqKey{EqKind::P, -2, -1});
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
    for (int i = 0; i < n; ++i) {
        if (rows[i].bus == -2) refuse(p, "J row " + std::to_string(i) + " is not a P / Q equation");
        if (cols[i].bus == -2) refuse(p, "J column " + std::to_string(i) + " is not a theta / Vm / slack unknown");
    }
}

// Participants of a grid's distributed slack, in union buses, sorted.
std::vector<int> participants(const LedgerData& L, const std::vector<int>& to_union) {
    std::vector<int> out;
    if (!L.slack_participant_buses.empty()) {
        for (int b : L.slack_participant_buses) out.push_back(to_union[b]);
    } else {
        for (std::size_t b = 0; b < L.slack_weights.size(); ++b)
            if (L.slack_weights[b] != 0.0) out.push_back(to_union[b]);
    }
    std::sort(out.begin(), out.end());
    return out;
}

// Map a bus-keyed vector (size n_bus, -1 = none) of grid 0 onto union buses and rows/cols.
std::vector<int> map_bus_keyed(const std::vector<int>& m, const std::vector<int>& to_union,
                               const std::vector<int>& idx_of, int n_union_bus) {
    std::vector<int> out(n_union_bus, -1);
    for (std::size_t b = 0; b < m.size(); ++b)
        if (m[b] >= 0) out[to_union[b]] = idx_of[m[b]];
    return out;
}

}  // namespace

UnionLedger merge_ledgers(const std::vector<LedgerData>& grids,
                          const std::vector<std::vector<int>>& solver_to_union,
                          int n_union_bus) {
    if (grids.empty()) throw std::invalid_argument("merge_ledgers: no grid");
    if (solver_to_union.size() != grids.size())
        throw std::invalid_argument("merge_ledgers: one solver_to_union map per grid");
    const std::size_t P = grids.size();
    for (std::size_t p = 0; p < P; ++p) {
        const LedgerData& L = grids[p];
        check_supported(L, p);
        if (static_cast<int>(solver_to_union[p].size()) != L.n_bus)
            refuse(p, "solver_to_union has " + std::to_string(solver_to_union[p].size()) + " buses, the ledger " +
                      std::to_string(L.n_bus));
        for (int u : solver_to_union[p])
            if (u < 0 || u >= n_union_bus) refuse(p, "a union bus out of range");
    }

    // ---- one angle reference for every distributed-slack grid
    const bool multislack = grids[0].has_multislack();
    int ref0 = -1;
    for (std::size_t p = 0; p < P; ++p) {
        if (grids[p].has_multislack() != multislack)
            refuse(p, "every grid must use the distributed slack, or none");
        if (!multislack) continue;
        const int r = ledger_reference_bus(grids[p]);
        if (r < 0) refuse(p, "its distributed slack has no single angle reference");
        const int ur = solver_to_union[p][r];
        if (p == 0) ref0 = ur;
        else if (ur != ref0)
            refuse(p, "its angle reference is not grid 0's: move it there first (move_reference)");
    }

    // ---- keys and the union rows / columns, first seen over the grids
    UnionLedger U;
    U.row_of.resize(P);
    U.col_of.resize(P);
    U.absent.resize(P);
    std::map<EqKey, int> row_index, col_index;
    std::vector<std::vector<EqKey>> rkeys(P), ckeys(P);
    for (std::size_t p = 0; p < P; ++p) {
        key_grid(grids[p], solver_to_union[p], p, rkeys[p], ckeys[p]);
        for (const EqKey& k : rkeys[p]) {
            auto it = row_index.emplace(k, static_cast<int>(U.row_keys.size()));
            if (it.second) U.row_keys.push_back(k);
            U.row_of[p].push_back(it.first->second);
        }
        for (const EqKey& k : ckeys[p]) {
            auto it = col_index.emplace(k, static_cast<int>(U.col_keys.size()));
            if (it.second) U.col_keys.push_back(k);
            U.col_of[p].push_back(it.first->second);
        }
    }
    const int dim = static_cast<int>(U.row_keys.size());
    if (static_cast<int>(U.col_keys.size()) != dim)
        throw std::invalid_argument("merge_ledgers: the union has " + std::to_string(dim) + " equations for " +
                                    std::to_string(U.col_keys.size()) + " unknowns");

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
        std::vector<int> free_cols;
        for (int c = 0; c < dim; ++c)
            if (!has_col[c]) free_cols.push_back(c);
        std::vector<char> taken(free_cols.size(), 0);
        std::vector<int> unpaired;
        for (int r = 0; r < dim; ++r) {
            if (has_row[r]) continue;
            // canonical partner: P(b) <-> theta(b), Q(b) <-> Vm(b)
            const EqKey& rk = U.row_keys[r];
            const EqKind want = rk.kind == EqKind::P ? EqKind::Theta : EqKind::Vm;
            int found = -1;
            for (std::size_t i = 0; i < free_cols.size() && found < 0; ++i) {
                const EqKey& ck = U.col_keys[free_cols[i]];
                if (!taken[i] && ck.kind == want && ck.bus == rk.bus && ck.occ == rk.occ) found = static_cast<int>(i);
            }
            if (found < 0) { unpaired.push_back(r); continue; }
            taken[found] = 1;
            U.absent[p].emplace_back(r, free_cols[found]);
        }
        std::size_t i = 0;
        for (int r : unpaired) {
            while (taken[i]) ++i;
            taken[i] = 1;
            U.absent[p].emplace_back(r, free_cols[i]);
        }
        for (const auto& rc : U.absent[p]) entries.insert(rc);
    }

    // ---- the union LedgerData: union structure, grid 0's values
    const LedgerData& L0 = grids[0];
    const std::vector<int>& u0 = solver_to_union[0];
    LedgerData& L = U.ledger;
    L.n_bus = n_union_bus;
    L.dim_J = dim;
    L.J_outer.assign(dim + 1, 0);
    L.J_inner.reserve(entries.size());
    for (const auto& rc : entries) {   // std::set order: by row, then column
        ++L.J_outer[rc.first + 1];
        L.J_inner.push_back(rc.second);
    }
    for (int r = 0; r < dim; ++r) L.J_outer[r + 1] += L.J_outer[r];

    L.p_row_of_bus = map_bus_keyed(L0.p_row_of_bus, u0, U.row_of[0], n_union_bus);
    L.q_row_of_bus = map_bus_keyed(L0.q_row_of_bus, u0, U.row_of[0], n_union_bus);
    L.theta_col_of_bus = map_bus_keyed(L0.theta_col_of_bus, u0, U.col_of[0], n_union_bus);
    L.vm_col_of_bus = map_bus_keyed(L0.vm_col_of_bus, u0, U.col_of[0], n_union_bus);
    L.q_col_of_bus.assign(n_union_bus, -1);
    // registration lists: grid 0's in its order, then each later grid's new ones in its order
    std::vector<char> row_listed(dim, 0), col_listed(dim, 0);
    for (std::size_t p = 0; p < P; ++p) {
        const LedgerData& G = grids[p];
        const std::vector<int>& up = solver_to_union[p];
        auto add_rows = [&](const std::vector<int>& buses, const std::vector<int>& rows, std::vector<int>& out_b,
                            std::vector<int>& out_r, std::vector<int>& by_bus) {
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const int ur = U.row_of[p][rows[i]];
                if (row_listed[ur]) continue;
                row_listed[ur] = 1;
                out_b.push_back(up[buses[i]]);
                out_r.push_back(ur);
                if (by_bus[up[buses[i]]] < 0) by_bus[up[buses[i]]] = ur;
            }
        };
        auto add_cols = [&](const std::vector<int>& buses, const std::vector<int>& cols, std::vector<int>& out_b,
                            std::vector<int>& out_c, std::vector<int>& by_bus) {
            for (std::size_t i = 0; i < cols.size(); ++i) {
                const int uc = U.col_of[p][cols[i]];
                if (col_listed[uc]) continue;
                col_listed[uc] = 1;
                out_b.push_back(up[buses[i]]);
                out_c.push_back(uc);
                if (by_bus[up[buses[i]]] < 0) by_bus[up[buses[i]]] = uc;
            }
        };
        add_rows(G.p_buses, G.p_rows, L.p_buses, L.p_rows, L.p_row_of_bus);
        add_rows(G.q_buses, G.q_rows, L.q_buses, L.q_rows, L.q_row_of_bus);
        add_cols(G.theta_buses, G.theta_cols, L.theta_buses, L.theta_cols, L.theta_col_of_bus);
        add_cols(G.vm_buses, G.vm_cols, L.vm_buses, L.vm_cols, L.vm_col_of_bus);
    }

    if (multislack) {
        L.slack_col = U.col_of[0][L0.slack_col];
        L.slack_weights.assign(n_union_bus, 0.0);
        for (std::size_t b = 0; b < L0.slack_weights.size(); ++b) L.slack_weights[u0[b]] = L0.slack_weights[b];
        const std::vector<int> part0 = participants(L0, u0);
        bool same = true;
        std::set<int> all(part0.begin(), part0.end());
        for (std::size_t p = 1; p < P; ++p) {
            const std::vector<int> pp = participants(grids[p], solver_to_union[p]);
            same = same && pp == part0;
            all.insert(pp.begin(), pp.end());
        }
        if (same) {
            for (int b : L0.slack_participant_buses) L.slack_participant_buses.push_back(u0[b]);
            std::sort(L.slack_participant_buses.begin(), L.slack_participant_buses.end());
        } else {
            L.slack_participant_buses.assign(all.begin(), all.end());
        }
    }

    L.has_ext_state_ground_truth = L0.has_ext_state_ground_truth;
    L.slack_absorbed_gt = L0.slack_absorbed_gt;
    L.vc_q_gt = L0.vc_q_gt;
    L.t_ground_truth_check_ms = L0.t_ground_truth_check_ms;
    L.ord_fill_reducing = L0.ord_fill_reducing;
    if (P == 1) {   // grid 0's own indices: its ordering constraints hold as they are
        L.ord_constraints_read = L0.ord_constraints_read;
        L.ord_follow_ptr = L0.ord_follow_ptr;
        L.ord_follow = L0.ord_follow;
        L.ord_lead_ptr = L0.ord_lead_ptr;
        L.ord_lead = L0.ord_lead;
        L.ord_in_order = L0.ord_in_order;
    }
    return U;
}

}  // namespace multi_grid
