// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// =============================================================================
// multi_grid_bridge.hpp — P solved lightsim2grid grids on one union system
// =============================================================================
//
// docs/dev_notes/multi_network_plan.md, step 2. Each grid's inputs (Ybus, V, Sbus,
// slack / pv / pq buses, its ledger) read off the solved LSGrid as the single-grid
// sessions read them (extract_outer_inputs for an outer-loop grid), then placed on the
// union numbering of GridUnion: every grid's Ybus on ONE union Ybus pattern (explicit
// zeros where the grid has no entry, so the batch's dS scatter maps serve every grid),
// a bus the grid lacks at V = 1, Sbus = 0. With the ledgers merged (merge_ledgers), a
// base state of grid p built from these inputs and snapshot_ledger(U, p) solves grid
// p's own system on the union pattern. Compiled with the bridge (needs lightsim2grid).
// =============================================================================

#ifndef MULTI_GRID_BRIDGE_HPP
#define MULTI_GRID_BRIDGE_HPP

#include <memory>
#include <vector>

#include <LSGrid.hpp>

#include "Eigen/Core"
#include "Eigen/SparseCore"
#include "../dtypes.hpp"
#include "multi_grid_inputs.hpp"   // SnapshotInputs, MultiGridInputs
#include "multi_grid_session.hpp"  // MultiGridContingencySession

namespace multi_grid {


// outer: the grids are outer-loop grids (NROuter_*, extract_outer_inputs, resume_from_n);
// otherwise their ledger is extract_ledger_data(grid, presolved_v, tol). spares[p] (empty: none):
// grid p's spare buses, appended after its solver buses (solver_to_union[p] then maps them too).
MultiGridInputs extract_multi_grid_inputs(const std::vector<const ls2g::LSGrid*>& grids,
                                          const std::vector<std::vector<int>>& solver_to_union,
                                          int n_union_bus, bool outer, bool resume_from_n,
                                          bool presolved_v, double tol,
                                          const std::vector<SpareBuses>& spares = {});

// The contingency analyses of the solved `grids` in one batch: solver_to_union / branch_to_union per
// grid (GridUnion's), the union bus count, each grid's spare buses (its strategies' bus moves; empty:
// none).
std::shared_ptr<MultiGridContingencySession> make_multi_grid_session(
    const std::vector<const ls2g::LSGrid*>& grids, const std::vector<std::vector<int>>& solver_to_union,
    const std::vector<std::vector<int>>& branch_to_union, int n_union_bus, const MultiGridOptions& options,
    const std::vector<SpareBuses>& spares = {});

}  // namespace multi_grid

#endif  // MULTI_GRID_BRIDGE_HPP
