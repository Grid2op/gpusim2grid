// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#ifndef GPUSIM2GRID_MULTI_GRID_INPUTS_HPP
#define GPUSIM2GRID_MULTI_GRID_INPUTS_HPP

// The P grids' inputs on the union numbering (filled by multi_grid_bridge.cpp off solved
// lightsim2grid grids); no lightsim2grid, no CUDA.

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

struct MultiGridInputs {
    int n_union_bus = 0;
    int nnz_Y = 0;                               // the union Ybus pattern's entries
    UnionLedger U;
    std::vector<SnapshotInputs> snaps;
    // outer-loop grids: each grid's own ledger (its numbering), its outer model's
    std::vector<LedgerData> own_ledgers;
};

}  // namespace multi_grid

#endif  // GPUSIM2GRID_MULTI_GRID_INPUTS_HPP
