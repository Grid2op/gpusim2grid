// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// =============================================================================
// union_ledger.hpp — P grids' ledgers merged into one Jacobian pattern
// =============================================================================
//
// docs/dev_notes/multi_network_plan.md, § 3.2 / step 1. Each grid's ledger is
// lightsim2grid's own (extract_ledger_data), in its own solver bus numbering. Its
// rows and columns are keyed -- P(bus), Q(bus), theta(bus), Vm(bus), the slack
// column -- with the bus taken to the union numbering (GridUnion.solver_to_union),
// and the union ledger has one row / column per key, numbered in first-seen order
// over the grids (grid 0's rows and columns first and in order: P = 1 is the
// grid's own ledger). Its pattern is the union of the grids' patterns.
//
// For grid p, a union row / column it does not have is ABSENT: the rows of p's
// slots pin it by value (identity row, zero F), paired with an absent column
// whose union entry exists -- one is added when needed. Pairs are canonical where
// they can be: P(b) with theta(b), Q(b) with Vm(b) (the same bus), the rest in
// order. The union stays square because every grid is: a grid lacks as many rows
// as columns.
//
// The union LedgerData carries the union structure and grid 0's values (slack
// weights, ground truth); the other grids' values are placed on it separately.
//
// Step 1a: buses and the distributed slack. VoltageControl, HVDC droop,
// BranchControl / ShuntControl and the outer loops' ledgers are refused for now
// (std::invalid_argument). Host only, no CUDA.
// =============================================================================

#ifndef MULTI_GRID_UNION_LEDGER_HPP
#define MULTI_GRID_UNION_LEDGER_HPP

#include <utility>
#include <vector>

#include "../ledger_data.hpp"

namespace multi_grid {

// What a row / column of a ledger stands for.
enum class EqKind : int { P = 0, Q = 1, Theta = 2, Vm = 3, SlackAbsorbed = 4 };

struct EqKey {
    EqKind kind;
    int bus;   // union bus (-1 for the slack column)
    int occ;   // its k-th registration of that kind at that bus (lightsim2grid may register a bus twice)
    bool operator<(const EqKey& o) const {
        if (kind != o.kind) return static_cast<int>(kind) < static_cast<int>(o.kind);
        if (bus != o.bus) return bus < o.bus;
        return occ < o.occ;
    }
    bool operator==(const EqKey& o) const { return kind == o.kind && bus == o.bus && occ == o.occ; }
};

struct UnionLedger {
    LedgerData ledger;                                  // union structure, grid 0's values
    std::vector<EqKey> row_keys, col_keys;              // per union row / column
    std::vector<std::vector<int>> row_of, col_of;       // per grid: its row / column -> union one
    std::vector<std::vector<std::pair<int, int>>> absent;  // per grid: (union row, union col) pinned
};

// Merge the grids' ledgers. solver_to_union[p][s]: grid p's solver bus s in the union
// numbering (n_union_bus buses). Throws std::invalid_argument on what step 1a refuses
// and on grids that cannot share one square pattern (two distributed-slack grids with
// different angle references: move one first, move_reference).
UnionLedger merge_ledgers(const std::vector<LedgerData>& grids,
                          const std::vector<std::vector<int>>& solver_to_union,
                          int n_union_bus);

}  // namespace multi_grid

#endif  // MULTI_GRID_UNION_LEDGER_HPP
