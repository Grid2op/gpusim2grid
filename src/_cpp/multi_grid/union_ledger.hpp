// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// =============================================================================
// union_ledger.hpp — P grids' ledgers merged into one Jacobian pattern
// =============================================================================
//
// docs/dev_notes/multi_network_plan.md, § 3.2 / step 1. Each grid's ledger is
// lightsim2grid's own (extract_ledger_data, or extract_outer_inputs for an outer-loop
// grid), in its own solver bus numbering. Its rows and columns are keyed -- P / Q
// (bus), theta / Vm (bus), the slack column, and for VoltageControl the controllers'
// Q columns (controller bus) and the custom rows -- each keyed by the controller whose
// Q column is its diagonal partner (lightsim2grid pairs the group's voltage and sharing
// rows with its controllers, in an order that differs between grids), else by its
// group's regulated bus -- with the bus taken to the union numbering
// (GridUnion.solver_to_union) and, when a bus carries several of one kind, their
// registration order.
//
// The union is numbered by PAIRS (row key, column key), so that a grid's own
// diagonal -- the static pivots the own LU relies on, the indices lightsim2grid's
// ordering constraints name -- stays the union's diagonal: each grid's diagonal
// pairs first seen over the grids (grid 0's first and in order: P = 1 is its own
// ledger), then the keys left over, paired canonically (P(b) with theta(b), Q(b) with
// Vm(b)) and then in order. A grid whose own pair could not stay on the diagonal
// (its row key is already paired with another column) is counted in off_diagonal.
// The pattern is the union of the grids' patterns.
//
// For grid p, a union row / column it does not have is ABSENT: its slots pin it by
// value (identity row, zero F) with an absent column -- on the diagonal when both are
// absent, else canonically, else in order; those pairs are reserved in the pattern.
// The union stays square because every grid is: a grid lacks as many rows as columns.
// A slot of grid p therefore solves J_p (+) I, its own system: an absent column's
// entries in p's own rows multiply a zero step.
//
// grids[p] is grid p's ledger translated to the union numbering (its own features,
// slack weights, groups, hvdc data, switchable buses, its absent pairs in absent_rows /
// absent_cols; bus-keyed maps -1 where it has no such row / column) WITHOUT the
// skeleton (snapshot_ledger adds it); `ledger` is grids[0] with the union skeleton, the
// union registration lists and every grid's ordering constraints.
//
// A grid's spare buses (extend_ledger_union: its strategies' bus moves) are buses like
// any other, keyed by the union bus GridUnion gave them; grids[p].spare_buses lists them
// (pinned in its base solve, masked by the rows that leave them empty).
//
// Refused (std::invalid_argument): BranchControl / ShuntControl, a
// switchable bus outside an outer-loop ledger, mixed slack formulations or outer /
// plain ledgers, distributed-slack grids whose angle references differ (move one,
// move_reference), and a bus whose row / column the grids register in different
// occurrences. Host only, no CUDA.
// =============================================================================

#ifndef MULTI_GRID_UNION_LEDGER_HPP
#define MULTI_GRID_UNION_LEDGER_HPP

#include <utility>
#include <vector>

#include "../ledger_data.hpp"

namespace multi_grid {

// What a row / column of a ledger stands for.
enum class EqKind : int {
    P = 0, Q = 1,                       // rows: bus balance
    Theta = 2, Vm = 3,                  // columns: bus state
    SlackAbsorbed = 4,                  // column: MultiSlack
    CtrlQ = 5,                          // column: a VoltageControl controller's Q (its bus)
    VcVoltage = 6, VcShare = 7,         // rows: a VoltageControl group's (its regulated bus)
    CtrlRow = 8,                        // row: a VoltageControl custom row whose diagonal is CtrlQ
};

struct EqKey {
    EqKind kind;
    int bus;   // union bus (-1 for the slack column)
    int occ;   // its k-th registration of that kind at that bus
    bool operator<(const EqKey& o) const {
        if (kind != o.kind) return static_cast<int>(kind) < static_cast<int>(o.kind);
        if (bus != o.bus) return bus < o.bus;
        return occ < o.occ;
    }
    bool operator==(const EqKey& o) const { return kind == o.kind && bus == o.bus && occ == o.occ; }
};

struct UnionLedger {
    LedgerData ledger;                                     // union skeleton, grid 0's values
    std::vector<LedgerData> grids;                         // per grid, union numbering, no skeleton
    std::vector<EqKey> row_keys, col_keys;                 // per union row / column
    std::vector<std::vector<int>> row_of, col_of;          // per grid: its row / column -> union one
    std::vector<std::vector<std::pair<int, int>>> absent;  // per grid: (union row, union col) pinned
    std::vector<int> off_diagonal;                         // per grid: own diagonal pairs off the union's
};

// Merge the grids' ledgers. solver_to_union[p][s]: grid p's solver bus s in the union
// numbering (n_union_bus buses).
// Grid p's ledger on the union pattern: grids[p] with the union skeleton -- what a base
// state of grid p on the union system is built from (its absent pairs pinned).
LedgerData snapshot_ledger(const UnionLedger& U, std::size_t p);

UnionLedger merge_ledgers(const std::vector<LedgerData>& grids,
                          const std::vector<std::vector<int>>& solver_to_union,
                          int n_union_bus);

}  // namespace multi_grid

#endif  // MULTI_GRID_UNION_LEDGER_HPP
