// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#ifndef GPUSIM2GRID_MULTI_GRID_ROWS_HPP
#define GPUSIM2GRID_MULTI_GRID_ROWS_HPP

// =============================================================================
// multi_grid/multi_grid_rows.hpp -- the contingency rows of one snapshot of a
// multi-grid batch (docs/dev_notes/multi_network_plan.md, step 3).
//
// A row trips branches of ITS snapshot: its Ybus patch is that grid's own pi blocks, and
// whether it splits the grid is decided on that grid's own graph. The connectivity check
// therefore runs in the grid's own numbering, where its graph is exactly the one a
// single-grid session checks (on the union numbering the buses the snapshot lacks would be
// isolated nodes of its graph, and the DFS-tree fast paths would give up on every row);
// the rows are then put on the union numbering: triplet ends, masked buses. Group indices
// (stranded groups) are the snapshot's own ledger order on both sides. The triplets are left
// unresolved: the batch resolves them on the union Ybus pattern.
// =============================================================================

#include <vector>

#include "Eigen/Core"
#include "Eigen/SparseCore"

#include "../contingency_analysis_helper.hpp"   // Contingency, MaskConfig
#include "../dtypes.hpp"

namespace multi_grid {

// One snapshot's graph and branches, in its own solver numbering.
struct SnapshotGraph {
    Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor> Ybus;   // the grid's own Ybus
    Eigen::VectorXi branch_from, branch_to;                       // lines then trafos; -1: open end
    CplxVect        yff_eff, yft_eff, ytf_eff, ytt_eff;
    RealVect        bus_vn_kv;                                    // own solver buses
    double          sn_mva = 1.;
    RealVect        bus_vmin_kv, bus_vmax_kv;                     // limits (NaN: none), own solver buses
    RealVect        limit_a1_ka, limit_a2_ka;                     // per branch (NaN: none)
    std::vector<int> solver_to_union;                             // own bus -> union bus
    std::vector<int> branch_to_union;                             // own branch -> union branch
};

// The bus-level part of a snapshot's MaskConfig (built on the union system from its base
// state) restricted to its own buses, in its own numbering: what the connectivity check
// reads (reference, hvdc ends, VoltageControl groups' buses, held controllers). Positions
// are kept as they are: the check only tests their sign.
MaskConfig own_mask_config(const MaskConfig& union_cfg, const std::vector<int>& solver_to_union);

// The rows of one snapshot tripping `branch_ids` (own branch ids, one list per row), on the
// union numbering: triplets (unresolved), masked buses (handle_disconnected_grid: largest
// component kept, `mask_mode`; else a split row is disconnected), stranded groups,
// tripped_branches as UNION branch ids.
std::vector<Contingency> build_snapshot_rows(const SnapshotGraph& g, const MaskConfig& union_cfg,
                                             const std::vector<std::vector<int>>& branch_ids,
                                             bool mask_mode);

// Append src's streams to dst's, its segments after dst's (the ranges shifted): the mask
// entries of the snapshots' rows, each built with its own snapshot's config, in row order.
void append_mask_entries(MaskEntries& dst, const MaskEntries& src);

}  // namespace multi_grid

#endif  // GPUSIM2GRID_MULTI_GRID_ROWS_HPP
