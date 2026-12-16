// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "multi_grid_rows.hpp"

#include <algorithm>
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

std::vector<Contingency> build_snapshot_rows(const SnapshotGraph& g, const MaskConfig& union_cfg,
                                             const std::vector<std::vector<int>>& branch_ids,
                                             bool mask_mode)
{
    const int n_own = static_cast<int>(g.Ybus.rows());
    if (static_cast<int>(g.solver_to_union.size()) != n_own)
        throw std::invalid_argument("[multi_grid] solver_to_union must have one entry per bus of the grid");
    if (g.branch_to_union.size() != static_cast<size_t>(g.branch_from.size()))
        throw std::invalid_argument("[multi_grid] branch_to_union must have one entry per branch of the grid");

    std::vector<Contingency> rows;
    rows.reserve(branch_ids.size());
    for (const auto& ids : branch_ids)
        rows.push_back(build_contingency_from_branch_ids(ids, g.branch_from, g.branch_to,
                                                         g.yff_eff, g.yft_eff, g.ytf_eff, g.ytt_eff));
    // the check reads the patches' positions in the grid's own Ybus
    resolve_indices(rows, g.Ybus.outerIndexPtr(), g.Ybus.innerIndexPtr());
    if (mask_mode)
        compute_component_masks(rows, g.Ybus, own_mask_config(union_cfg, g.solver_to_union), n_own,
                                /*union_pattern=*/false);
    else
        check_connectivity(rows, g.Ybus, n_own, /*union_pattern=*/false);

    for (Contingency& r : rows) {
        for (Triplet& t : r.triplets) {
            t.row = to_union(g.solver_to_union, t.row, "triplet");
            t.col = to_union(g.solver_to_union, t.col, "triplet");
            t.k = -1;
        }
        for (int& b : r.masked_buses) b = to_union(g.solver_to_union, b, "masked bus");
        std::sort(r.masked_buses.begin(), r.masked_buses.end());
        for (int& br : r.tripped_branches) {
            if (br < 0 || br >= static_cast<int>(g.branch_to_union.size()))
                throw std::out_of_range("[multi_grid] tripped branch out of range");
            br = g.branch_to_union[static_cast<size_t>(br)];
        }
        if (!r.own_branches.empty() || !r.empty_effective.empty())
            throw std::logic_error("[multi_grid] a branch-trip row has no own branch blocks nor empty buses");
    }
    return rows;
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
