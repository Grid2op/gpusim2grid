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

#include <complex>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "Eigen/Core"
#include "Eigen/SparseCore"

#include "../contingency_analysis_helper.hpp"   // Contingency, MaskConfig
#include "../dtypes.hpp"
#include "../element_trip_data.hpp"
#include "../gen_contingency_data.hpp"
#include "../ledger_data.hpp"

namespace multi_grid {

// One snapshot's graph and branches, in its own solver numbering.
struct SnapshotGraph {
    // the grid's own Ybus; with spare buses (its strategies' bus moves) its union pattern: the
    // spare buses after the n_graph solver buses, the moves' entries as explicit zeros
    Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor> Ybus;
    int             n_graph = -1;                                 // the grid's solver buses (-1: all)
    bool            union_pattern = false;                        // Ybus has explicit zeros (moves)
    std::vector<int> spare_parents;                               // spare bus n_graph + k starts from own bus [k]
    Eigen::VectorXi branch_from, branch_to;                       // lines then trafos; -1: open end
    CplxVect        yff_eff, yft_eff, ytf_eff, ytt_eff;
    RealVect        bus_vn_kv;                                    // own buses (spares too)
    double          sn_mva = 1.;
    RealVect        bus_vmin_kv, bus_vmax_kv;                     // limits (NaN: none), own solver buses
    RealVect        limit_a1_ka, limit_a2_ka;                     // per branch (NaN: none)
    std::vector<int> solver_to_union;                             // own bus -> union bus
    std::vector<int> branch_to_union;                             // own branch -> union branch
    ElementTripData  trip;                                        // shunts, loads, ... (own numbering)
    GenContingencyData gen;                                       // generators (own numbering)
};

// One grid's rows, in its own ids: per row the elements it takes out, the lists of
// ContingencyAnalysisSession::build_contingencies_full (branches opened at both ends, at side 1
// / side 2 only, shunts, loads, generators), and Ybus value changes of its own (own solver
// buses, subtracted from the row's Ybus as a trip's: a transformer's new tap). A list left
// empty is none on every row; otherwise it has one entry per row.
struct SnapshotRowLists {
    std::vector<std::vector<int>> branches, side1, side2, shunts, loads, gens;
    std::vector<std::vector<std::tuple<int, int, double, double>>> triplets;
    // the branches whose admittance or ends the row changes (own id, y11 y12 y21 y22 in pu, from,
    // to: own buses, -1 an open end, -2 the grid's own ends): their block for the current check, as
    // ContingencyAnalysisSession::set_row_branch_blocks
    using Block = std::tuple<int, std::complex<double>, std::complex<double>, std::complex<double>,
                             std::complex<double>, int, int>;
    std::vector<std::vector<Block>> blocks;
    // bus moves (the grid's spare buses, SnapshotGraph::n_graph + k): per row the solver buses its
    // moves leave with no element (always masked; a spare bus it does not use is masked by itself),
    // the injections it moves ((bus, dS pu), added to its Sbus), the PV buses its moved generators
    // release (PQ on that row), the buses they hold PV ((bus, |V| pu)) and where each moved
    // generator now is ((generator, bus): the outer loops). The generator moves need the outer
    // loops (their ledger reserves the buses they switch).
    std::vector<std::vector<int>> empty_buses;
    std::vector<std::vector<std::pair<int, std::complex<double>>>> sbus;
    std::vector<std::vector<int>> pv_release;
    std::vector<std::vector<std::pair<int, double>>> pv_set;
    std::vector<std::vector<std::pair<int, int>>> gen_bus;
    std::vector<std::vector<std::pair<int, int>>> load_bus;   // its moved loads ((load, bus): the outer loops)
    // a reason per row the caller already knows it cannot run ("" when it can; empty: none)
    std::vector<std::string> reasons;
    std::size_t size() const { return branches.size(); }
};

// The rows build_snapshot_rows makes of one grid's lists.
struct SnapshotRows {
    std::vector<Contingency> rows;                                            // union numbering
    std::vector<std::vector<std::pair<int, std::complex<double>>>> sbus;      // union buses, sorted, one per bus
    std::vector<std::vector<int>> pv_to_pq;                                   // own buses a row releases (PQ)
    std::vector<std::vector<std::pair<int, int>>> gen_bus;                    // its moved generators (own)
    std::vector<std::string> reason;                                          // why a row cannot run ("" when it can)
};

// The bus-level part of a snapshot's MaskConfig (built on the union system from its base
// state) restricted to its own buses, in its own numbering: what the connectivity check
// reads (reference, hvdc ends, VoltageControl groups' buses, held controllers). Positions
// are kept as they are: the check only tests their sign.
MaskConfig own_mask_config(const MaskConfig& union_cfg, const std::vector<int>& solver_to_union);

// The rows of one snapshot taking out `lists`' elements, on the union numbering: triplets
// (unresolved), masked buses (handle_disconnected_grid: largest component kept, `mask_mode`;
// else a split row is disconnected), stranded groups, tripped_branches as UNION branch ids,
// the Sbus change of its loads and generators. `outer_ledger`: the grid's own ledger with the
// outer loops (nullptr: none). A generator trip needs it (the loops' ledger reserves the buses
// it may release; without them the batch has no reserved pair per row yet): a row that cannot
// run has its reason and is not simulated (Contingency::skip).
SnapshotRows build_snapshot_rows(const SnapshotGraph& g, const MaskConfig& union_cfg,
                                 const SnapshotRowLists& lists, bool mask_mode,
                                 const LedgerData* outer_ledger);

// Append src's streams to dst's, its segments after dst's (the ranges shifted): the mask
// entries of the snapshots' rows, each built with its own snapshot's config, in row order.
void append_mask_entries(MaskEntries& dst, const MaskEntries& src);

}  // namespace multi_grid

#endif  // GPUSIM2GRID_MULTI_GRID_ROWS_HPP
