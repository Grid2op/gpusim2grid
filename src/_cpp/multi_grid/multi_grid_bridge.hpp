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

#include <vector>

#include <LSGrid.hpp>

#include "Eigen/Core"
#include "Eigen/SparseCore"
#include "../dtypes.hpp"
#include "union_ledger.hpp"

namespace multi_grid {

struct SnapshotInputs {
    Eigen::SparseMatrix<eigen_cplx_type> Ybus;   // union Ybus pattern, this grid's values
    CplxVect        V0, Sbus;                    // union buses
    Eigen::VectorXi slack, pv, pq;               // union buses
    bool            scaling = false;             // the grid's own step scaling
    double          max_dVa = 0.5, max_dVm = 0.1;
};

struct MultiGridInputs {
    int n_union_bus = 0;
    int nnz_Y = 0;                               // the union Ybus pattern's entries
    UnionLedger U;
    std::vector<SnapshotInputs> snaps;
};

// outer: the grids are outer-loop grids (NROuter_*, extract_outer_inputs, resume_from_n);
// otherwise their ledger is extract_ledger_data(grid, presolved_v, tol).
MultiGridInputs extract_multi_grid_inputs(const std::vector<const ls2g::LSGrid*>& grids,
                                          const std::vector<std::vector<int>>& solver_to_union,
                                          int n_union_bus, bool outer, bool resume_from_n,
                                          bool presolved_v, double tol);

}  // namespace multi_grid

#endif  // MULTI_GRID_BRIDGE_HPP
