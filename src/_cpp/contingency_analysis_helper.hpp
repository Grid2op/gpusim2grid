// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#ifndef CONTINGENCY_ANALYSIS_HELPER_HPP
#define CONTINGENCY_ANALYSIS_HELPER_HPP

// =============================================================================
// contingency_analysis_helper.hpp
//
// Pure C++ (no CUDA) preprocessing for the contingency analysis solver.
//
// Responsibilities
// ----------------
//   • Define the Triplet / Contingency / ChunkPatchRange structs used across
//     the CPU preprocessing and GPU kernel launch sides.
//   • csr_find_k()      — binary search for a CSR flat index given (row, col).
//   • resolve_indices() — fill t.k for every triplet via csr_find_k().
//   • build_flat_patches() — convert per-contingency triplet lists into three
//     parallel host arrays (SoA) ready for device upload, and precompute the
//     slice [start, count) within those arrays that belongs to each chunk.
//   • check_connectivity() / compute_component_masks() — decide, per
//     contingency, whether the patched Ybus graph stays connected (and which
//     buses to mask otherwise) from one DFS tree of the base graph.
//
// Precision note
// --------------
// delta_re / delta_im in the flat patch arrays are cuda_real_type (FP32 when
// GPUSIM2GRID_REAL_FLOAT is defined, FP64 otherwise) so they match the
// device-side Ybus values exactly with no implicit widening/narrowing.
// The raw Python / Eigen input (always double) is cast during build_flat_patches.
// =============================================================================

#include "dtypes.hpp"   // cuda_real_type, eigen_real_type, eigen_cplx_type, CplxVect

#include "Eigen/Core"
#include "Eigen/SparseCore"

#include <complex>
#include <utility>
#include <vector>
#include <tuple>

// ---------------------------------------------------------------------------
// SolverType
//   Selects the linear-solve strategy used by ContingencyAnalysisSolver.
//
//   DirectRefactorEvery   — fill J every iteration; FACTORIZE once globally,
//                           REFACTORIZE for all subsequent calls.  Highest
//                           accuracy; most factorize/refactorize calls.
//   DirectBaseCaseFactors — reuse base-case LU factors for all contingencies
//                           (no per-contingency factorize).  Cheapest per
//                           iteration; approximate (uses base-case J).
//   DirectIter0Only       — fill J at iter==0 per chunk; FACTORIZE/REFACTORIZE
//                           once per chunk; SOLVE-only for iter 1..nb_iter-1.
//                           Compromise between accuracy and cost.
// ---------------------------------------------------------------------------
enum class ContingencySolverType {
    DirectRefactorEvery,    // phase 1 (default)
    DirectBaseCaseFactors,  // phase 2
    DirectIter0Only,        // phase 3
    DirectRefactorEveryN    // refactor every N iterations (N set via refactor_period)
};

// ---------------------------------------------------------------------------
// Triplet
//   One (row, col, complex delta) entry of a Ybus modification.
//   k is the flat CSR index into the RowMajor Ybus values array;
//   it is filled in by resolve_indices() after construction and must not be
//   used before that call.
// ---------------------------------------------------------------------------
struct Triplet {
    int    row;
    int    col;
    double delta_re;   // real-part delta  (always double on the host side)
    double delta_im;   // imag-part delta
    int    k = -1;     // CSR flat index; -1 until resolve_indices() fills it
};

// A branch of a row with its own pi block and ends (Contingency::own_branches): its
// admittances y11 y12 y21 y22 there, its (from, to) solver buses (-1: Kron-reduced end)
// and the current base of each side in A (the nominal voltage of the bus the side sits on).
struct RowBranchBlock {
    int branch = -1;
    int from = -1;
    int to = -1;
    std::complex<double> y[4];
    double base_or_A = 0.;
    double base_ex_A = 0.;
};

// ---------------------------------------------------------------------------
// Contingency
//   A list of Ybus modifications for one N-k contingency.
//   For a standard N-1 line trip this is typically 4 entries
//   (Y_ii, Y_ij, Y_ji, Y_jj changes), or up to 8 for a transformer.
//
//   disconnected is set to true by check_connectivity() when applying this
//   contingency would leave the Ybus graph disconnected.  Such contingencies
//   are not physically solvable; their result slots receive NaN residuals.
// ---------------------------------------------------------------------------
struct Contingency {
    std::vector<Triplet> triplets;
    bool disconnected = false;

    // Caller-declared "not simulable" (ScenarioSweepSession::set_skipped_rows:
    // e.g. two connected generators on one bus with different voltage
    // set-points -- no V satisfies both). check_connectivity /
    // compute_component_masks turn it into `disconnected` without looking at
    // the graph, so the row is compacted out exactly like an islanded one
    // (NaN voltage / residual, NOT_SIMULATED violation, disconnected flag).
    bool skip = false;

    // handle_disconnected_grid mode (see compute_component_masks):
    //   masked_buses — solver bus ids OUTSIDE the largest connected component
    //                  of the patched graph (empty when the grid stays connected).
    //                  Those buses are frozen; the largest component is solved.
    //   In this mode `disconnected` is reused to mean "still skipped": it is set
    //   only when the contingency strands the angle reference, an HVDC end, or
    //   the regulated bus of a VoltageControl group some of whose controllers
    //   stay live (an island we cannot solve), so it is compacted out → NaN,
    //   exactly like a fully-disconnecting contingency in the legacy path.
    std::vector<int> masked_buses;

    // handle_disconnected_grid mode: VoltageControl groups EVERY controller of
    // which sits on a bus in masked_buses (whatever the group's size, its
    // regulated bus masked or not). Their bordered voltage row is repurposed by
    // value into "Q_first == 0" (J[v_row, q_col_first] = 1, J[v_row,
    // vm_col(reg)] = 0, the other controllers' slope entries on that row 0,
    // F[v_row] = -Q_first); their sharing rows are kept and pin the other
    // controllers to 0 too, letting the regulated bus float as an ordinary PQ
    // bus -- the GPU counterpart of lightsim2grid's
    // VoltageControl::set_masked_buses.
    std::vector<int> stranded_groups;

    // ScenarioSweep generator contingencies: buses whose Q equation is
    // identity-pinned for this row (dVm = 0 -- the bus stays PV) even though
    // the shared ledger reserved a Vm column + Q row for them. The complement
    // (reserved buses NOT listed here) solve as PQ for this row. Empty when no
    // generator contingency is configured. Independent of masked_buses (a bus
    // in both gets the same identity Q row twice -- harmless).
    std::vector<int> pinned_buses;

    // ScenarioSweep reactive-limit outer loop (second pass): (solver bus, |V|
    // pu) pairs whose magnitude is re-seeded right after the V tile, keeping
    // the tiled angle -- a PQ bus this row holds PV again (its Q row is in
    // pinned_buses, so |V| stays at the value set here). Empty otherwise.
    std::vector<std::pair<int, double>> vm_reseed;

    // ScenarioSweep reactive-limit outer loop (second pass): (controller index,
    // reactive injection pu, generator convention) of VoltageControl
    // controllers this row holds at a fixed Q -- every controller of a group
    // that saturated (build_mask_entries rewrites the group's voltage row into
    // "Q_first = t" and each other controller's sharing row into "Q_c = t", by
    // value: the regulated bus floats). Empty otherwise.
    std::vector<std::pair<int, double>> vc_pinned_ctrl;
    // The held controllers (MaskConfig::vc_held) this row releases. A held one
    // not listed here is pinned whatever vc_pinned_ctrl says, so a row built
    // without pins (a preview of its masks) still sees it pinned.
    std::vector<int> vc_released;
    // The controllers of the voltage-control groups this row trips: gone (lightsim2grid PR #292)
    std::vector<int> vc_tripped;

    // Branch ids (lines-then-trafos) tripped by this contingency, populated
    // verbatim from build_contingencies()'s branch_ids_per_ctg[c] argument.
    // Used ONLY by compute_limit_violations' fused per-contingency current
    // check (see build_tripped_branch_table below) to skip branches whose
    // Ybus coefficients were patched but whose own yff_eff/yft_eff/ytf_eff/ytt_eff are
    // unchanged (they would otherwise report a phantom nonzero current). This
    // is a second, independent index space from Triplet::k (CSR flat index
    // into Ybus) — no interaction with resolve_indices()/build_flat_patches().
    std::vector<int> tripped_branches;
    // Branches whose admittance or ends differ from the shared *_eff blocks on this row (a
    // strategy's transformer values, its bus moves): the current check and the flows use
    // the row's own block (ContingencyAnalysisSession::set_row_branch_blocks). Sorted by
    // branch, one entry per branch.
    std::vector<RowBranchBlock> own_branches;

    // Topology actions, bus moves on the union pattern (ContingencyAnalysisSession::
    // set_spare_buses): buses with no element in this row -- an unused spare bus, a bus a
    // move or merge emptied. They are ALWAYS masked (identity P / Q rows, V NaN), whatever
    // handle_disconnected_grid, and left out of the connectivity check: a row whose only
    // "islands" are its empty buses is connected. Given by the caller (set_row_empty_buses).
    std::vector<int> empty_buses;
    // Buses this row's Sbus deltas touch (add_row_sbus_deltas): an injection moved onto a
    // spare bus makes it used, not empty.
    std::vector<int> injection_buses;
    // Output of check_connectivity / compute_component_masks: empty_buses plus every spare
    // bus (index >= the connectivity graph's n_graph) no triplet and no injection of the row
    // touches; sorted. The batch source masks them.
    std::vector<int> empty_effective;
};

// ---------------------------------------------------------------------------
// ChunkPatchRange
//   Slice of the flat device arrays that belongs to one processing chunk.
//   The flat arrays are laid out contiguously: chunk 0 patches, chunk 1
//   patches, …  chunk_ranges[c] = {start, count} indexes into them.
// ---------------------------------------------------------------------------
struct ChunkPatchRange {
    int start;   // first index in the flat arrays for this chunk
    int count;   // number of patch entries in this chunk (sum over actual_batch)
};

// ---------------------------------------------------------------------------
// build_contingency_from_branch_ids
//   Builds ONE Contingency's triplets from a list of tripped branch ids, given
//   the grid's π-model admittances (branch_from/to, yff_eff/yft_eff/ytf_eff/ytt_eff — the same
//   host arrays set_branch_data() stores). Shared by
//   ContingencyAnalysisSession::build_contingencies() (one call per contingency
//   in a set of distinct scenarios) and ScenarioSweepSession::set_topology()
//   (one call per row of the row-aligned sweep) so the π-model subtraction
//   math (see the triplet layout below) lives in exactly one place.
//
//   ctg.tripped_branches is set verbatim to branch_ids (compute_limit_violations'
//   skip list / compute_flows' zero-flow list). ctg.triplets' `k` field is left
//   unresolved (-1); callers must still run resolve_indices() over the full
//   contingency/scenario list before build_flat_patches().
//
//   Throws std::runtime_error if a branch id is out of [0, n_branches).
// ---------------------------------------------------------------------------
Contingency build_contingency_from_branch_ids(
    const std::vector<int>&   branch_ids,
    Eigen::Ref<const Eigen::VectorXi> branch_from,
    Eigen::Ref<const Eigen::VectorXi> branch_to,
    Eigen::Ref<const CplxVect> yff_eff,
    Eigen::Ref<const CplxVect> yft_eff,
    Eigen::Ref<const CplxVect> ytf_eff,
    Eigen::Ref<const CplxVect> ytt_eff);

// ---------------------------------------------------------------------------
// append_one_side_trips
//   Opens `branch_ids` at side `open_side` (1: from, 2: to) only, appending to
//   `ctg`: the branch's block leaves the row's Ybus and the end it keeps gets its
//   Kron-reduced part back (lightsim2grid's BranchContainer stamp for a branch
//   open at one end, and YbusPolicy::Contingency::_append_one_side_trips), so it
//   still carries its charging from there. A branch already open at that end in
//   the base grid (negative endpoint) changes nothing, one open at its other end
//   goes entirely, one off (zero block) is left alone. Each branch is appended to
//   ctg.tripped_branches: its flows read 0, its current is not checked and the
//   outer loops see it as open, as for a branch opened at both ends.
// ---------------------------------------------------------------------------
void append_one_side_trips(
    Contingency&              ctg,
    const std::vector<int>&   branch_ids,
    int                       open_side,
    Eigen::Ref<const Eigen::VectorXi> branch_from,
    Eigen::Ref<const Eigen::VectorXi> branch_to,
    Eigen::Ref<const CplxVect> yff_eff,
    Eigen::Ref<const CplxVect> yft_eff,
    Eigen::Ref<const CplxVect> ytf_eff,
    Eigen::Ref<const CplxVect> ytt_eff);

// ---------------------------------------------------------------------------
// csr_find_k
//   Binary search for the flat CSR index of (row, col) in a RowMajor matrix.
//   Precondition: the entry (row, col) must exist (non-zero by construction
//   for every valid contingency triplet).  An assertion fires in debug builds
//   if the entry is not found.
//
//   Parameters
//   ----------
//   row_ptr  : CSR outer index array, size n_rows + 1
//   col_ind  : CSR inner index array, size nnz
//   row, col : target entry coordinates
//
//   Returns
//   -------
//   Flat index into col_ind (and into the values array) of entry (row, col).
// ---------------------------------------------------------------------------
int csr_find_k(const int* row_ptr, const int* col_ind, int row, int col);

// ---------------------------------------------------------------------------
// resolve_indices
//   Fills t.k for every triplet in every contingency.  Must be called after
//   the RowMajor Ybus has been built (in run_contingency_analysis_gpu, before
//   constructing ContingencyAnalysisSolver) and before build_flat_patches().
//
//   Parameters
//   ----------
//   contingencies : list of contingencies whose triplets need k filled in
//   row_ptr       : RowMajor Ybus outerIndexPtr(), size n_bus + 1
//   col_ind       : RowMajor Ybus innerIndexPtr(), size nnz
// ---------------------------------------------------------------------------
void resolve_indices(
    std::vector<Contingency>& contingencies,
    const int*                row_ptr,
    const int*                col_ind);

// ---------------------------------------------------------------------------
// build_flat_patches
//   Merges triplets sharing the same CSR index k within each contingency
//   (sort-then-reduce-by-key), then converts the per-contingency triplet lists
//   into three parallel host arrays (SoA layout for coalesced GPU reads) and
//   precomputes per-chunk slices.
//
//   The merge step handles N-2 contingencies and parallel lines whose Ybus
//   modifications map to the same flat CSR entry.  contingencies is modified
//   in-place (triplet lists are sorted and deduplicated); callers must not
//   rely on the original triplet order after this call.
//
//   Compaction
//   ----------
//   Disconnected contingencies (Contingency::disconnected == true) are
//   physically unsolvable and are EXCLUDED from the batch entirely: they occupy
//   no batch slot and consume no factorize/solve work.  Only the connected
//   ("active") contingencies are packed into chunks.  The output active_to_orig
//   maps each active slot back to its original contingency index, so the caller
//   can scatter results to the correct positions (and leave disconnected slots
//   as NaN).  active_to_orig.size() == number of connected contingencies.
//
//   Layout
//   ------
//   The flat arrays concatenate patches for all chunks in order.  Within each
//   chunk the patches for active-slot 0 come first, then active-slot 1, etc.
//   The ctg_id field is chunk-relative (0 .. actual_batch - 1), so the GPU
//   kernel needs no extra offset arithmetic at runtime.
//
//   Chunks are formed over the ACTIVE set: n_chunks = ceil(n_active/batch_size).
//   The last chunk may cover fewer than batch_size active contingencies.
//
//   Parameters
//   ----------
//   contingencies : contingencies with resolved k fields (resolve_indices done)
//                   and disconnected flags (check_connectivity done);
//                   modified in-place (triplets sorted and merged by k)
//   batch_size    : number of (active) contingencies per chunk
//   h_flat_ctg_id : output — chunk-relative active-slot index per patch
//   h_flat_k      : output — CSR flat index into a single Ybus values array
//   h_flat_delta_re/im : output — FP cast deltas ready for device upload
//   chunk_ranges  : output — one ChunkPatchRange per chunk (over active set)
//   active_to_orig: output — active-slot index → original contingency index
// ---------------------------------------------------------------------------
void build_flat_patches(
    std::vector<Contingency>&    contingencies,
    int                          batch_size,
    std::vector<int>&            h_flat_ctg_id,
    std::vector<int>&            h_flat_k,
    std::vector<cuda_real_type>& h_flat_delta_re,
    std::vector<cuda_real_type>& h_flat_delta_im,
    std::vector<ChunkPatchRange>& chunk_ranges,
    std::vector<int>&            active_to_orig);

// ---------------------------------------------------------------------------
// check_connectivity
//   Marks contingencies whose Ybus modifications disconnect the bus graph.
//
//   For each contingency, the function determines which off-diagonal Ybus
//   entries become numerically zero after the contingency is applied (i.e.
//   base_value - delta ≈ 0).  It then runs a BFS on the off-diagonal
//   sparsity graph of Ybus_rm with those edges removed.  If fewer than
//   n_bus nodes are reachable, the contingency is physically unsolvable and
//   Contingency::disconnected is set to true.
//
//   Precondition: resolve_indices() must have been called so that every
//   Triplet::k field is valid (used to index into Ybus_rm.valuePtr()).
//
//   Parameters
//   ----------
//   contingencies : contingencies to inspect; disconnected field written in-place
//   Ybus_rm       : RowMajor sparse admittance matrix (base case, with values)
// ---------------------------------------------------------------------------
//   n_graph: the buses of the connectivity graph, the first n_graph of Ybus_rm's (-1: all).
//   The others are spare buses of the topology actions' union pattern (bus moves): no
//   element in the base case, left out of the graph; a row whose triplets / injections
//   touch one, or whose triplets add a stamp where the base value is 0 (a merge), is
//   labelled on its own edge set instead. With spare buses the graph's edges are the
//   NONZERO off-diagonal entries (the union's are explicit zeros in the base case); without,
//   every off-diagonal entry of the pattern, as before.
//   union_pattern: Ybus_rm carries explicit zeros of a union pattern (bus moves) even without
//   spare buses (a merge): its zero off-diagonal entries are no edges either.
//   stats: optional, how many rows the cycle-space certificate answered without a search
//   (accumulated, not reset): lets a test see that the certificate path is taken.
struct ConnectivityStats {
    int certified_removal = 0;   // rows without moves: removed edges certified harmless
    int certified_moves   = 0;   // rows with bus moves: their own graph certified one piece
};

void check_connectivity(
    std::vector<Contingency>&                                          contingencies,
    const Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor>&      Ybus_rm,
    int                                                                n_graph = -1,
    bool                                                               union_pattern = false,
    ConnectivityStats*                                                 stats = nullptr);

// ---------------------------------------------------------------------------
// MaskRowInfo
//   Per-bus identity-masking metadata, indexed by solver bus id. Built once
//   from the base AcPfNrState (p/q rows + the diagonal nnz positions in the J
//   skeleton). Used by build_mask_entries to emit identity-row entries.
//   *_row < 0 ⇒ the bus owns no such equation (e.g. PV bus has no Q row).
// ---------------------------------------------------------------------------
struct MaskRowInfo {
    std::vector<int> p_row;      // P equation row of each bus (-1 if none)
    std::vector<int> q_row;      // Q equation row of each bus (-1 if none)
    std::vector<int> p_diag_pos; // nnz pos of (p_row, theta_col) (-1 if none)
    std::vector<int> q_diag_pos; // nnz pos of (q_row, vm_col)   (-1 if none)
};

// ---------------------------------------------------------------------------
// MaskConfig
//   Everything ContingencyBatch needs to run the handle_disconnected_grid
//   preprocessing: which buses anchor the angle reference / host controllers
//   (skip-if-stranded), and the per-bus identity-row metadata. Built once by
//   the session from the base AcPfNrState + ledger. A null MaskConfig selects
//   the legacy check_connectivity (skip-if-split) path.
// ---------------------------------------------------------------------------
struct MaskConfig {
    std::vector<char> is_reference_bus;        // size n_bus: angle reference
    // HVDC converter ends: stranding one has no value-only fallback on the
    // fixed structure → skip. (A VoltageControl REGULATED bus is classified
    // per group below, not here.)
    std::vector<char> is_hard_controller_bus;  // size n_bus

    // VoltageControl group topology (all empty when the ledger has no VC):
    // which bus each controller sits on and which group it belongs to, so a
    // masked set can be classified per group (lightsim2grid PR #216 parity):
    //   every controller of the group masked → stranded, whatever the group's
    //       size and whether its regulated bus is masked too: the voltage row
    //       is repurposed into "Q_first == 0", the sharing rows pin the others;
    //   regulated bus masked, some controller live → skip (the masked, frozen
    //       magnitude cannot reach v_set);
    //   some of several controllers masked → left alone (the live ones hold
    //       the bus, the sharing rows keep the masked columns coupled).
    std::vector<int> vc_bus;             // per controller
    std::vector<int> vc_group;           // per controller
    std::vector<int> vc_ctrl_vrow_qcol_pos;  // per controller: nnz pos of (v_row, own q_col), -1 if none
    std::vector<int> vc_reg_bus;         // per group: the regulated bus
    std::vector<int> vc_grp_start;       // per group: its first controller
    std::vector<int> vc_grp_count;       // per group
    std::vector<int> vc_vrow;            // per group: the bordered voltage row
    std::vector<int> vc_vrow_qcol_pos;   // per group: nnz pos of (v_row, q_col_first), -1 if none
    std::vector<int> vc_vrow_vmcol_pos;  // per group: nnz pos of (v_row, vm_col(reg_bus)), -1 if none
    // per controller: its sharing row and the nnz pos of that row's (own q_col)
    // and (first controller's q_col) entries, -1 for a group's first controller
    // -- what holding a controller at a fixed reactive injection rewrites
    std::vector<int> vc_ctrl_sh_row, vc_ctrl_sh_self_pos, vc_ctrl_sh_first_pos;
    // per controller, 1 for a held one (LedgerData::vc_held): pinned on every row
    // that does not release it (Contingency::vc_released); empty = none
    std::vector<int> vc_held;
    // The rows' lost controllers (tripped, or on a masked bus) are held by value through
    // the holding formulation (SlotVcHold, LedgerData::vc_may_trip): in a group where a row
    // loses one, its pinned controllers (Contingency::vc_pinned_ctrl) are held there too,
    // at their targets, and get no jov / vcp entries -- those rewrite only two entries of a
    // sharing row the holding formulation may have taken against another reference.
    bool vc_hold_by_value = false;

    MaskRowInfo       row_info;
};

// ---------------------------------------------------------------------------
// MaskEntries
//   All the flat, chunk-sliced host streams build_mask_entries produces (one
//   ChunkPatchRange per chunk each, chunk-relative slot ids, same chunking as
//   build_flat_patches). Uploaded/sliced by MaskStreams (mask_streams.cuh).
//     • rows   : identity-row entries (slot, J row, diag nnz pos) — one per
//                masked P/Q row AND one per pinned Q row (PV pin);
//     • v      : masked-voltage entries (slot, bus) — NaN out;
//     • jov    : per-slot J value overrides (slot, nnz pos, value) — the
//                repurposed stranded-controller row;
//     • str    : stranded rows (slot, group) — F[v_row] = -Q_c per slot.
//     • vcp    : controller rows held at a fixed Q (slot, J row, controller,
//                target) — F[row] = -(Q_c - target) per slot (the reactive-
//                limit outer loop, Contingency::vc_pinned_ctrl).
// ---------------------------------------------------------------------------
struct MaskEntries {
    std::vector<int>            slot, row, diag;
    std::vector<ChunkPatchRange> row_ranges;
    std::vector<int>            v_slot, v_bus;
    std::vector<ChunkPatchRange> v_ranges;
    std::vector<int>            jov_slot, jov_pos;
    std::vector<cuda_real_type> jov_val;
    std::vector<ChunkPatchRange> jov_ranges;
    std::vector<int>            str_slot, str_grp;
    std::vector<ChunkPatchRange> str_ranges;
    std::vector<int>            vcp_slot, vcp_row, vcp_ctrl;
    std::vector<cuda_real_type> vcp_target;
    std::vector<ChunkPatchRange> vcp_ranges;

    bool any() const {
        return !slot.empty() || !v_slot.empty() || !jov_slot.empty() || !str_slot.empty()
            || !vcp_slot.empty();
    }
};

// ---------------------------------------------------------------------------
// compute_component_masks  (handle_disconnected_grid mode)
//
// For each contingency, labels the connected components of the patched Ybus
// graph (same removed-edge logic as check_connectivity), keeps the largest by
// bus count, and records every other bus in Contingency::masked_buses. A
// contingency is marked `disconnected` (→ skipped/NaN) when its masked set
// contains the angle reference, an HVDC end, or the regulated bus of a
// VoltageControl group one of whose controllers stays live — those islands
// cannot be solved on the GPU's fixed structure. A group EVERY controller of
// which is masked is recorded in Contingency::stranded_groups instead (its
// voltage row is repurposed by value into Q_first == 0, lightsim2grid PR
// #192 / #216 parity); a masked member of a group with a live controller is
// left as is. Connected contingencies get masked_buses == empty.
// ---------------------------------------------------------------------------
void compute_component_masks(
    std::vector<Contingency>&                                     contingencies,
    const Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor>& Ybus_rm,
    const MaskConfig&                                             cfg,
    int                                                           n_graph = -1,    // see check_connectivity
    bool                                                          union_pattern = false,
    ConnectivityStats*                                            stats = nullptr);   // see check_connectivity

// ---------------------------------------------------------------------------
// choose_reference_bus  (handle_disconnected_grid, automatic reference slack)
//
// lightsim2grid's BaseBatchSweep::_select_ref_slack_and_masks: among the
// candidate buses, the one stranded by the FEWEST contingencies -- counted on
// the plain largest-component split of each row, before any skip decision --,
// ties to `current` (the grid's own reference), then to the lowest `rank` (the
// grid's own rule, LSGrid::angle_ref_rule_among, per bus; empty: the bus id).
// `forced` (>= 0, a bus a caller pinned as reference) wins when it is a
// candidate. `contingencies` is copied (its own flags / triplets untouched).
// ---------------------------------------------------------------------------
int choose_reference_bus(
    const std::vector<Contingency>&                               contingencies,
    const int*                                                    Ybus_rm_outer,
    const int*                                                    Ybus_rm_inner,
    const Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor>& Ybus_rm,
    const std::vector<int>&                                       cand_bus,
    const std::vector<int>&                                       rank,
    int                                                           forced,
    int                                                           current);

// ---------------------------------------------------------------------------
// choose_reference_bus_from_ledger
//
// The automatic reference of the CA / SS sessions: choose_reference_bus over
// every bus of the ledger (a P row), whether or not a unit there shares the
// slack -- lightsim2grid 1.4.0's rule --, `fallback` being the grid's own
// reference. The single definition of the candidates, so both sessions agree.
// ---------------------------------------------------------------------------
struct LedgerData;
int choose_reference_bus_from_ledger(
    const std::vector<Contingency>&                               contingencies,
    const Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor>& Ybus_rm,
    const LedgerData&                                             ledger,
    int                                                           forced,
    int                                                           fallback,
    const std::vector<int>&                                       rank);

// ---------------------------------------------------------------------------
// build_mask_entries  (handle_disconnected_grid mode + PV pins)
//
// Converts the per-contingency masked_buses / stranded_groups / pinned_buses
// into the flat, chunk-sliced device upload streams of MaskEntries, mirroring
// build_flat_patches' layout (chunk-relative slot ids, one ChunkPatchRange per
// chunk). active_to_orig / batch_size must match the values used by
// build_flat_patches so the per-chunk ranges line up with the batch chunks.
// ---------------------------------------------------------------------------
void build_mask_entries(
    const std::vector<Contingency>& contingencies,
    const std::vector<int>&         active_to_orig,
    int                             batch_size,
    const MaskConfig&               cfg,
    MaskEntries&                    out);

// ---------------------------------------------------------------------------
// build_tripped_branch_table  (compute_limit_violations)
//
// Per-ACTIVE-SLOT (global, not per-chunk) flat lookup: for active slot s, the
// branches tripped by contingency active_to_orig[s] live at
// h_trip_branch_flat[h_trip_start[s] .. h_trip_start[s]+h_trip_count[s]).
// Independent of chunk_size/chunking — chunking is just a contiguous slice of
// the active-slot index space, so a chunk-relative kernel thread just uses
// c_start + local_c to index these arrays directly, no chunk-relative rebuild
// needed (unlike build_flat_patches/build_mask_entries's chunk-sliced layout).
//
// Parameters
// ----------
// contingencies      : contingencies with tripped_branches populated
//                       (build_contingencies() does this verbatim)
// active_to_orig     : [n_active] active-slot index -> original contingency
//                       index (same array build_flat_patches() produces)
// h_trip_branch_flat : output, concatenated tripped branch ids
// h_trip_start       : output, [n_active] start offset into h_trip_branch_flat
// h_trip_count       : output, [n_active] number of entries
// h_trip_own         : output (optional), per entry -1 (tripped) or the index in h_own of
//                       the row's own block of that branch (Contingency::own_branches,
//                       listed before the trips: a branch in both takes its block); without
//                       it, those branches are not listed
// h_own              : output (optional, with h_trip_own), the rows' own blocks
// ---------------------------------------------------------------------------
void build_tripped_branch_table(
    const std::vector<Contingency>& contingencies,
    const std::vector<int>&         active_to_orig,
    std::vector<int>&               h_trip_branch_flat,
    std::vector<int>&               h_trip_start,
    std::vector<int>&               h_trip_count,
    std::vector<int>*               h_trip_own = nullptr,
    std::vector<RowBranchBlock>*    h_own = nullptr);

#endif // CONTINGENCY_ANALYSIS_HELPER_HPP