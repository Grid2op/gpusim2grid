// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#ifndef GPUSIM2GRID_MULTI_GRID_INPUTS_HPP
#define GPUSIM2GRID_MULTI_GRID_INPUTS_HPP

// The P grids' inputs on the union numbering (filled by multi_grid_bridge.cpp off solved
// lightsim2grid grids); no lightsim2grid, no CUDA.

#include <utility>
#include <vector>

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

// A grid's spare buses (its strategies' bus moves, the topology actions' union pattern,
// ContingencyAnalysisSession::set_spare_buses): m buses appended after its n solver buses (own
// numbering n + k), parents[k] the base bus it starts from (V, nominal voltage, limits: the same
// voltage level), entries the Ybus entries the moves need (own numbering over n + m buses, both
// ends), grid_bus[k] its grid bus id (the outer loops' layout).
struct SpareBuses {
    std::vector<int> parents;
    std::vector<std::pair<int, int>> entries;
    std::vector<int> grid_bus;
    bool active() const { return !parents.empty() || !entries.empty(); }
};

struct MultiGridInputs {
    int n_union_bus = 0;
    int nnz_Y = 0;                               // the union Ybus pattern's entries
    UnionLedger U;
    std::vector<SnapshotInputs> snaps;
    // outer-loop grids: each grid's own ledger (its numbering, its spare buses appended and
    // switchable), the one its rows are checked against; own_base_ledgers the one its outer
    // model is built from (lightsim2grid's, set_spare_buses then extends the model)
    std::vector<LedgerData> own_ledgers, own_base_ledgers;
    // each grid's own Ybus with its spare buses' entries (explicit zeros), RowMajor; empty: none
    std::vector<Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor>> own_ybus;
};

}  // namespace multi_grid

#endif  // GPUSIM2GRID_MULTI_GRID_INPUTS_HPP
