// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// =============================================================================
// ledger_extend.cpp — see ledger_extend.hpp
// =============================================================================

#include "ledger_extend.hpp"
#include "user_ordering.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>

namespace {

// Insert `col` into row `row` of the CSR skeleton, keeping the row's column
// list sorted. Returns true when the entry was added (false: already there).
bool csr_insert_sorted(std::vector<int>& outer, std::vector<int>& inner,
                       int row, int col)
{
    const int s = outer[static_cast<size_t>(row)];
    const int e = outer[static_cast<size_t>(row) + 1];
    auto it = std::lower_bound(inner.begin() + s, inner.begin() + e, col);
    if (it != inner.begin() + e && *it == col) return false;
    inner.insert(it, col);
    for (size_t r = static_cast<size_t>(row) + 1; r < outer.size(); ++r) ++outer[r];
    return true;
}

}  // namespace

int ledger_find_J_pos(const LedgerData& ld, int row, int col)
{
    if (row < 0 || col < 0 || row >= ld.dim_J) return -1;
    const int s = ld.J_outer[static_cast<size_t>(row)];
    const int e = ld.J_outer[static_cast<size_t>(row) + 1];
    const int* inner = ld.J_inner.data();
    const int* it = std::lower_bound(inner + s, inner + e, col);
    if (it == inner + e || *it != col) return -1;
    return static_cast<int>(it - inner);
}

int ledger_reference_bus(const LedgerData& ld)
{
    int ref = -1;
    for (int b = 0; b < ld.n_bus; ++b) {
        if (ld.p_row_of_bus[static_cast<size_t>(b)] < 0) continue;
        if (ld.theta_col_of_bus[static_cast<size_t>(b)] >= 0) continue;
        if (ref >= 0) return -1;   // more than one: not a single MultiSlack reference
        ref = b;
    }
    return ref;
}

void move_reference(
    LedgerData&                                                     ld,
    int                                                             new_ref,
    const Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor>&    Ybus_rm)
{
    const int old_ref = ledger_reference_bus(ld);
    if (old_ref < 0)
        throw std::runtime_error("move_reference: the ledger has no single MultiSlack reference");
    if (new_ref == old_ref) return;
    if (new_ref < 0 || new_ref >= ld.n_bus ||
        ld.p_row_of_bus[static_cast<size_t>(new_ref)] < 0 ||
        ld.theta_col_of_bus[static_cast<size_t>(new_ref)] < 0)
        throw std::runtime_error(
            "move_reference: bus " + std::to_string(new_ref) + " owns no P equation "
            "or no theta unknown");
    if (static_cast<int>(Ybus_rm.rows()) != ld.n_bus)
        throw std::runtime_error("move_reference: Ybus row count does not match the ledger's n_bus");

    const int col = ld.theta_col_of_bus[static_cast<size_t>(new_ref)];
    std::vector<std::vector<int>> rows(static_cast<size_t>(ld.dim_J));
    for (int r = 0; r < ld.dim_J; ++r)
        for (int p = ld.J_outer[static_cast<size_t>(r)]; p < ld.J_outer[static_cast<size_t>(r) + 1]; ++p)
            if (ld.J_inner[static_cast<size_t>(p)] != col)
                rows[static_cast<size_t>(r)].push_back(ld.J_inner[static_cast<size_t>(p)]);

    // theta of the old reference: every equation of its neighbours (the
    // registration lists, which may hold a bus more than once)
    std::vector<char> adj(static_cast<size_t>(ld.n_bus), 0);
    const int* Y_outer = Ybus_rm.outerIndexPtr();
    const int* Y_inner = Ybus_rm.innerIndexPtr();
    adj[static_cast<size_t>(old_ref)] = 1;
    for (int idx = Y_outer[old_ref]; idx < Y_outer[old_ref + 1]; ++idx)
        adj[static_cast<size_t>(Y_inner[idx])] = 1;
    for (size_t i = 0; i < ld.p_buses.size(); ++i)
        if (adj[static_cast<size_t>(ld.p_buses[i])]) rows[static_cast<size_t>(ld.p_rows[i])].push_back(col);
    for (size_t i = 0; i < ld.q_buses.size(); ++i)
        if (adj[static_cast<size_t>(ld.q_buses[i])]) rows[static_cast<size_t>(ld.q_rows[i])].push_back(col);
    // ... and the droop flow of an hvdc line it is an end of
    for (int e = 0; e < ld.n_hvdc(); ++e) {
        const int b1 = ld.hvdc_bus1[static_cast<size_t>(e)], b2 = ld.hvdc_bus2[static_cast<size_t>(e)];
        if (b1 != old_ref && b2 != old_ref) continue;
        for (int b : {b1, b2}) {
            const int pr = (b >= 0) ? ld.p_row_of_bus[static_cast<size_t>(b)] : -1;
            if (pr >= 0) rows[static_cast<size_t>(pr)].push_back(col);
        }
    }

    ld.theta_col_of_bus[static_cast<size_t>(old_ref)] = col;
    ld.theta_col_of_bus[static_cast<size_t>(new_ref)] = -1;
    for (size_t i = 0; i < ld.theta_cols.size(); ++i)
        if (ld.theta_cols[i] == col) ld.theta_buses[i] = old_ref;

    // ... and the two P equations trade rows, as lightsim2grid lays them out (up to the
    // numbering: its theta columns and P rows follow the bus ids, those between the two
    // buses would all shift by one):
    // a bus' P row on the index of its theta column (the diagonal), the
    // reference's P row on the one its slack_absorbed coupling sat on. Same
    // system either way (a row permutation), but without it the diagonal is an
    // off-diagonal coupling and the factorisation's pivoting is no longer
    // bit-reproducible run to run.
    const int r_old = ld.p_row_of_bus[static_cast<size_t>(old_ref)];
    const int r_new = ld.p_row_of_bus[static_cast<size_t>(new_ref)];
    std::swap(rows[static_cast<size_t>(r_old)], rows[static_cast<size_t>(r_new)]);
    // every slack bus has its entry in the slack_absorbed column, the reference one of them
    // whatever its weight: a row no unit of which shares gives it the whole balance
    if (ld.slack_col >= 0) rows[static_cast<size_t>(r_old)].push_back(ld.slack_col);
    // lightsim2grid's ordering constraints name Vm columns (their leads), controller
    // unknowns and custom rows (their follows): never a theta column, a P row or the
    // slack_absorbed column, the only indices whose unknown / equation changes here, so
    // they stay those of lightsim2grid's own ledger for this reference. Should one ever
    // name such an index, it would constrain another unknown than the one it was
    // declared for: no constraint then, as when indices are deleted
    // (drop_multislack_augmentation), rather than a wrong order.
    {
        const auto moved = [&](int i) { return i == col || i == r_old || i == r_new; };
        if (std::any_of(ld.ord_follow.begin(), ld.ord_follow.end(), moved) ||
            std::any_of(ld.ord_lead.begin(), ld.ord_lead.end(), moved)) {
            ld.ord_constraints_read = false;
            ld.ord_follow_ptr.clear(); ld.ord_follow.clear();
            ld.ord_lead_ptr.clear();   ld.ord_lead.clear(); ld.ord_in_order.clear();
        }
    }
    ld.p_row_of_bus[static_cast<size_t>(old_ref)] = r_new;
    ld.p_row_of_bus[static_cast<size_t>(new_ref)] = r_old;
    // the registrations keep their order (and rows): the two buses trade
    // places in them, as in lightsim2grid's own list for that reference
    for (size_t i = 0; i < ld.p_buses.size(); ++i) {
        if (ld.p_buses[i] == old_ref)      ld.p_buses[i] = new_ref;
        else if (ld.p_buses[i] == new_ref) ld.p_buses[i] = old_ref;
    }

    ld.J_outer.assign(1, 0);
    ld.J_inner.clear();
    for (auto& cols : rows) {
        std::sort(cols.begin(), cols.end());
        cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        ld.J_inner.insert(ld.J_inner.end(), cols.begin(), cols.end());
        ld.J_outer.push_back(static_cast<int>(ld.J_inner.size()));
    }
}

void materialize_vc_custom_rows(LedgerData& ld)
{
    if (!ld.has_voltage_control()) return;
    if (!ld.vc_v_rows.empty()) return;   // already frozen
    const int ng = ld.vc_n_groups();
    ld.vc_v_rows.assign(static_cast<size_t>(ng), -1);
    ld.vc_share_rows.assign(static_cast<size_t>(ng), std::vector<int>());
    int cursor = ld.dim_J - ld.vc_n_controllers();
    for (int g = 0; g < ng; ++g) {
        ld.vc_v_rows[static_cast<size_t>(g)] = cursor++;
        const int cnt = ld.vc_grp_count[static_cast<size_t>(g)];
        for (int k = 0; k < cnt - 1; ++k)
            ld.vc_share_rows[static_cast<size_t>(g)].push_back(cursor++);
    }
}

void reserve_stranded_controller_slots(LedgerData& ld)
{
    if (!ld.has_voltage_control()) return;
    materialize_vc_custom_rows(ld);
    const int ng = ld.vc_n_groups();
    for (int g = 0; g < ng; ++g) {
        if (ld.vc_grp_count[static_cast<size_t>(g)] <= 0) continue;
        const int first = ld.vc_grp_start[static_cast<size_t>(g)];
        if (ld.vc_kind[static_cast<size_t>(first)] == 1) continue;  // SVC: already has it
        const int v_row = ld.vc_v_rows[static_cast<size_t>(g)];
        const int q_col = ld.vc_q_col[static_cast<size_t>(first)];
        if (v_row < 0 || q_col < 0) continue;
        csr_insert_sorted(ld.J_outer, ld.J_inner, v_row, q_col);
    }
}

void reserve_tripped_controller_slots(LedgerData& ld)
{
    if (!ld.has_voltage_control()) return;
    reserve_stranded_controller_slots(ld);
    const int ng = ld.vc_n_groups();
    for (int g = 0; g < ng; ++g) {
        const int first = ld.vc_grp_start[static_cast<size_t>(g)];
        const int cnt   = ld.vc_grp_count[static_cast<size_t>(g)];
        const std::vector<int>& share = ld.vc_share_rows[static_cast<size_t>(g)];
        for (int row : share) {
            if (row < 0) continue;
            for (int o = 0; o < cnt; ++o) {
                const int q_col = ld.vc_q_col[static_cast<size_t>(first + o)];
                if (q_col >= 0) csr_insert_sorted(ld.J_outer, ld.J_inner, row, q_col);
            }
        }
    }
    ld.vc_may_trip = true;
}

void add_switchable_vm_buses(
    LedgerData&                                                     ld,
    const std::vector<int>&                                         buses,
    const Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor>&    Ybus_rm)
{
    if (buses.empty()) return;
    materialize_vc_custom_rows(ld);

    const int n_bus = ld.n_bus;
    if (static_cast<int>(Ybus_rm.rows()) != n_bus)
        throw std::runtime_error(
            "add_switchable_vm_buses: Ybus row count does not match the ledger's n_bus");

    // Rebuild the skeleton as a per-row column list (only the touched rows are
    // ever modified; new rows appended); re-serialised once at the end.
    std::vector<std::vector<int>> rows(static_cast<size_t>(ld.dim_J));
    for (int r = 0; r < ld.dim_J; ++r)
        rows[static_cast<size_t>(r)].assign(
            ld.J_inner.begin() + ld.J_outer[static_cast<size_t>(r)],
            ld.J_inner.begin() + ld.J_outer[static_cast<size_t>(r) + 1]);

    const int* Y_outer = Ybus_rm.outerIndexPtr();
    const int* Y_inner = Ybus_rm.innerIndexPtr();

    std::set<int> uniq(buses.begin(), buses.end());
    for (int b : uniq) {
        if (b < 0 || b >= n_bus)
            throw std::runtime_error(
                "add_switchable_vm_buses: bus " + std::to_string(b) + " out of range");
        // A bus that already owns a Vm unknown / Q equation (PQ, or a free-Vm
        // slack) needs nothing -- registering it twice would hand it a second
        // column the dS pass never fills (mirrors Base::register_in's guard).
        if (ld.vm_col_of_bus[static_cast<size_t>(b)] >= 0 ||
            ld.q_row_of_bus[static_cast<size_t>(b)] >= 0)
            continue;
        if (std::find(ld.switchable_vm_buses.begin(), ld.switchable_vm_buses.end(), b)
                != ld.switchable_vm_buses.end())
            continue;

        const int new_col = ld.dim_J;
        const int new_row = ld.dim_J;
        ld.dim_J += 1;
        rows.emplace_back();
        std::vector<int>& qrow = rows.back();

        for (int idx = Y_outer[b]; idx < Y_outer[b + 1]; ++idx) {
            const int k = Y_inner[idx];
            // Column vm_col(b): every neighbour's P / Q equation depends on Vm(b).
            const int pr = ld.p_row_of_bus[static_cast<size_t>(k)];
            const int qr = (k == b) ? new_row : ld.q_row_of_bus[static_cast<size_t>(k)];
            if (pr >= 0) rows[static_cast<size_t>(pr)].push_back(new_col);
            if (qr >= 0 && k != b) rows[static_cast<size_t>(qr)].push_back(new_col);
            // Row q_row(b): Q(b) depends on every neighbour's theta and Vm.
            const int tc = ld.theta_col_of_bus[static_cast<size_t>(k)];
            const int vc = (k == b) ? new_col : ld.vm_col_of_bus[static_cast<size_t>(k)];
            if (tc >= 0) qrow.push_back(tc);
            if (vc >= 0) qrow.push_back(vc);
        }
        // (new_row, new_col): the dQ/dVm diagonal -- also the identity pin slot.
        if (std::find(qrow.begin(), qrow.end(), new_col) == qrow.end())
            qrow.push_back(new_col);

        ld.vm_col_of_bus[static_cast<size_t>(b)] = new_col;
        ld.q_row_of_bus[static_cast<size_t>(b)]  = new_row;
        ld.q_buses.push_back(b);  ld.q_rows.push_back(new_row);
        ld.vm_buses.push_back(b); ld.vm_cols.push_back(new_col);
        ld.switchable_vm_buses.push_back(b);
    }
    std::sort(ld.switchable_vm_buses.begin(), ld.switchable_vm_buses.end());

    // Re-serialise: sorted, de-duplicated columns per row.
    ld.J_outer.assign(1, 0);
    ld.J_inner.clear();
    for (auto& cols : rows) {
        std::sort(cols.begin(), cols.end());
        cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        ld.J_inner.insert(ld.J_inner.end(), cols.begin(), cols.end());
        ld.J_outer.push_back(static_cast<int>(ld.J_inner.size()));
    }
}

void extend_ledger_union(
    LedgerData&                                                     ld,
    int                                                             n_spare,
    const Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor>&    Ybus_union_rm,
    const Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor>&    Ybus_base_rm)
{
    static const char* who = "extend_ledger_union";
    const int n_old = ld.n_bus;
    if (n_spare < 0) throw std::runtime_error(std::string(who) + ": negative spare bus count");
    if (static_cast<int>(Ybus_base_rm.rows()) != n_old || static_cast<int>(Ybus_base_rm.cols()) != n_old)
        throw std::runtime_error(std::string(who) + ": the base Ybus is not n_bus x n_bus");
    const int n_new = n_old + n_spare;
    if (static_cast<int>(Ybus_union_rm.rows()) != n_new || static_cast<int>(Ybus_union_rm.cols()) != n_new)
        throw std::runtime_error(std::string(who) + ": the union Ybus is not (n_bus + n_spare) square");

    if (!Ybus_base_rm.isCompressed() || !Ybus_union_rm.isCompressed())
        throw std::runtime_error(std::string(who) + ": the Ybus matrices must be compressed (sorted columns)");
    // the entries the base PATTERN does not have (structural: an explicit zero counts as present)
    const int* B_outer = Ybus_base_rm.outerIndexPtr();
    const int* B_inner = Ybus_base_rm.innerIndexPtr();
    const auto in_base = [&](int i, int j) {
        if (i >= n_old || j >= n_old) return false;
        return std::binary_search(B_inner + B_outer[i], B_inner + B_outer[i + 1], j);
    };
    std::vector<std::pair<int, int>> added;
    const int* U_outer = Ybus_union_rm.outerIndexPtr();
    const int* U_inner = Ybus_union_rm.innerIndexPtr();
    for (int i = 0; i < n_new; ++i)
        for (int idx = U_outer[i]; idx < U_outer[i + 1]; ++idx)
            if (!in_base(i, U_inner[idx])) added.emplace_back(i, U_inner[idx]);
    if (n_spare == 0 && added.empty()) return;   // the base pattern: nothing to do
    materialize_vc_custom_rows(ld);

    std::vector<std::vector<int>> rows(static_cast<size_t>(ld.dim_J));
    for (int r = 0; r < ld.dim_J; ++r)
        rows[static_cast<size_t>(r)].assign(
            ld.J_inner.begin() + ld.J_outer[static_cast<size_t>(r)],
            ld.J_inner.begin() + ld.J_outer[static_cast<size_t>(r) + 1]);

    // every per-bus map grows to n_new (the spare buses own nothing yet)
    for (auto* m : {&ld.p_row_of_bus, &ld.q_row_of_bus, &ld.theta_col_of_bus, &ld.vm_col_of_bus})
        m->resize(static_cast<size_t>(n_new), -1);
    if (!ld.q_col_of_bus.empty()) ld.q_col_of_bus.resize(static_cast<size_t>(n_new), -1);
    if (!ld.slack_weights.empty()) ld.slack_weights.resize(static_cast<size_t>(n_new), 0.);

    // each spare bus: a PQ bus, appended (P row / theta col, then Q row / Vm col)
    for (int s = n_old; s < n_new; ++s) {
        const int pt = ld.dim_J;
        const int qv = ld.dim_J + 1;
        ld.dim_J += 2;
        rows.emplace_back();
        rows.emplace_back();
        ld.p_row_of_bus[static_cast<size_t>(s)]     = pt;
        ld.theta_col_of_bus[static_cast<size_t>(s)] = pt;
        ld.q_row_of_bus[static_cast<size_t>(s)]     = qv;
        ld.vm_col_of_bus[static_cast<size_t>(s)]    = qv;
        ld.p_buses.push_back(s);     ld.p_rows.push_back(pt);
        ld.theta_buses.push_back(s); ld.theta_cols.push_back(pt);
        ld.q_buses.push_back(s);     ld.q_rows.push_back(qv);
        ld.vm_buses.push_back(s);    ld.vm_cols.push_back(qv);
    }
    ld.n_bus = n_new;
    ld.n_spare_buses += n_spare;

    // the dS pattern of every added Ybus entry (i, j): dP_i, dQ_i over theta_j, Vm_j
    for (const auto& [i, j] : added) {
        const int pr = ld.p_row_of_bus[static_cast<size_t>(i)];
        const int qr = ld.q_row_of_bus[static_cast<size_t>(i)];
        const int tc = ld.theta_col_of_bus[static_cast<size_t>(j)];
        const int vc = ld.vm_col_of_bus[static_cast<size_t>(j)];
        for (int r : {pr, qr}) {
            if (r < 0) continue;
            if (tc >= 0) rows[static_cast<size_t>(r)].push_back(tc);
            if (vc >= 0) rows[static_cast<size_t>(r)].push_back(vc);
        }
    }

    // re-serialise: sorted, de-duplicated columns per row
    ld.J_outer.assign(1, 0);
    ld.J_inner.clear();
    for (auto& cols : rows) {
        std::sort(cols.begin(), cols.end());
        cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        ld.J_inner.insert(ld.J_inner.end(), cols.begin(), cols.end());
        ld.J_outer.push_back(static_cast<int>(ld.J_inner.size()));
    }
}

// ---- prototype: lightsim2grid's constrained order (user_ordering.hpp) --------
ConstrainedOrderFn& constrained_order_hook()
{
    static ConstrainedOrderFn fn = nullptr;
    return fn;
}

std::vector<int> ls2g_constrained_perm(const LedgerData& ledger)
{
    return ls2g_constrained_perm(ledger, ledger.ord_fill_reducing == 1 ? Ls2gFillReducing::MinFill
                                                                       : Ls2gFillReducing::Amd);
}

std::vector<int> ls2g_constrained_perm(const LedgerData& ledger, Ls2gFillReducing fill)
{
    if (!constrained_order_hook())
        throw std::runtime_error("reordering_alg 'ls2g_constrained' needs gpusim2grid built "
                                 "with the lightsim2grid bridge");
    if (!ledger.ord_constraints_read)
        throw std::runtime_error("reordering_alg 'ls2g_constrained': no lightsim2grid ordering "
                                 "constraints for this Jacobian (array mode, "
                                 "use_distributed_slack=False, which renumbers J, or a moved "
                                 "angle reference they name)");
    std::vector<int> perm;
    if (!constrained_order_hook()(ledger.dim_J, ledger.J_outer.data(), ledger.J_inner.data(),
                                  ledger, fill, perm)
        || static_cast<int>(perm.size()) != ledger.dim_J)
        throw std::runtime_error("reordering_alg 'ls2g_constrained': lightsim2grid's "
                                 "constrained_order failed");
    return perm;
}

std::vector<int> apply_ordering_constraints(std::vector<int> perm, const LedgerData& ledger)
{
    if (!ledger.ord_constraints_read)
        throw std::runtime_error("reordering_alg 'ls2g_constrained_nd': no lightsim2grid ordering "
                                 "constraints for this Jacobian (array mode, "
                                 "use_distributed_slack=False, which renumbers J, or a moved "
                                 "angle reference they name)");
    const int n = static_cast<int>(perm.size());
    if (n == 0 || ledger.ord_n_constraints() == 0) return perm;
    std::vector<int> pos(n);
    for (int k = 0; k < n; ++k) pos[perm[k]] = k;
    // verbatim port of the key rule: twice the base position; a follow index before
    // its last lead gets the odd key right after it; an in_order constraint gives all
    // its follows the odd key after the last of its leads and follows, ranked in order
    std::vector<long> key(n);
    std::vector<int>  rank(n, 0);
    for (int i = 0; i < n; ++i) key[i] = 2L * pos[i];
    for (int c = 0; c < ledger.ord_n_constraints(); ++c) {
        const int f0 = ledger.ord_follow_ptr[c], f1 = ledger.ord_follow_ptr[c + 1];
        const int l0 = ledger.ord_lead_ptr[c],   l1 = ledger.ord_lead_ptr[c + 1];
        int last_lead = -1;
        for (int p = l0; p < l1; ++p) {
            const int i = ledger.ord_lead[p];
            if (i >= 0 && i < n && pos[i] > last_lead) last_lead = pos[i];
        }
        if (last_lead < 0) continue;
        if (ledger.ord_in_order[c]) {
            int last = last_lead;
            for (int p = f0; p < f1; ++p) {
                const int i = ledger.ord_follow[p];
                if (i >= 0 && i < n) last = std::max(last, pos[i]);
            }
            int r = 0;
            for (int p = f0; p < f1; ++p) {
                const int i = ledger.ord_follow[p];
                if (i < 0 || i >= n) continue;
                key[i] = 2L * last + 1;
                rank[i] = r++;
            }
            continue;
        }
        for (int p = f0; p < f1; ++p) {
            const int i = ledger.ord_follow[p];
            if (i >= 0 && i < n && pos[i] < last_lead) key[i] = std::max(key[i], 2L * last_lead + 1);
        }
    }
    std::stable_sort(perm.begin(), perm.end(), [&key, &rank](int a, int b) {
        return key[a] < key[b] || (key[a] == key[b] && rank[a] < rank[b]);
    });
    return perm;
}
