// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#ifndef CONTINGENCY_BATCH_CUH
#define CONTINGENCY_BATCH_CUH

// =============================================================================
// contingency/batch_sources/contingency_batch.cuh
//
// ContingencyBatch — BatchSource policy for N-k contingency analysis.
//
// Load path (load_slots, for the slots being (re)filled)
// -------------------------------------------------------
//     ① base d_V into each loaded slot
//     ② base d_Ybus_values into each loaded slot
//     ③ apply_contingencies_kernel: subtract the loaded rows' Ybus deltas
//        (their segments gathered into one slot-tagged stream, no atomicAdd
//        by construction)
//     ④ Sbus: nothing (the shared base — sbus_stride = 0), unless some row
//        corrects it -- the redistribute_slack pre-pass, a load or generator
//        the contingency trips (then base Sbus per slot + the row's
//        correction) -- and the row's slack weights when re-weighted.
//
// Per-row data (host preprocessing in ctor, GPU upload in initialize):
//   d_flat_k, d_flat_delta_re, d_flat_delta_im — SoA flat patches, one
//   segment per ACTIVE row (patch_seg_)
// =============================================================================

#include <algorithm>
#include <chrono>
#include <iterator>
#include <stdexcept>
#include <complex>
#include <thrust/device_vector.h>
#include <vector>

#include "../../dtypes.hpp"
#include "../../cuda_utils.h"
#include "../../cu_complex_utils.h"
#include "../../timing_utils.hpp"
#include "../../acpf_nr_kernels.cuh"      // apply_contingencies_kernel
#include "../../acpf_nr_state.cuh"
#include "../../contingency_analysis_helper.hpp"
#include "../../nr_iter_step.cuh"         // BS
#include "../tripped_branch_table.hpp"    // TrippedBranchTable
#include "../mask_streams.cuh"            // MaskStreams
#include "../slot_schedule.cuh"           // SlotLoadView, SlotTableView
#include "../segment_gather.cuh"          // RowSegments, SegmentGather
#include "slot_hvdc_status.cuh"           // SlotHvdcStatus
#include "slot_vc_hold.cuh"               // SlotVcHold
#include "slot_slack_redistribution.cuh"  // SlotSlackRedistribution
#include "../../multi_grid/snapshot_slots.cuh"   // multi_grid::SnapshotSlots
#include "../../multi_grid/multi_grid_rows.hpp"   // multi_grid::append_mask_entries

// Forward declaration to avoid circular include.
struct BatchPfDriverContext;

// Helper: ms_since for chrono start points (mirrors usage elsewhere).
inline double cb_ms_since(const std::chrono::steady_clock::time_point& start)
{
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
}

struct ContingencyBatch {

    // A multi-grid batch: dst[slot] = table[the slot's snapshot] ([P x width] table) for
    // the loaded slots; false (nothing done) otherwise.
    template <typename T>
    bool gather_by_snapshot(T* dst, const T* table, int width, const SlotLoadView& L, cudaStream_t cs) const
    {
        if (!snaps_.active()) return false;
        snaps_.gather_by_snapshot(dst, table, width, L, cs);
        return true;
    }

    // -------------------------------------------------------------------------
    // sbus_stride = 0  → fill_FP/FQ kernels treat d_Sbus as a single-system
    // shared (n_bus,) buffer, the historic contingency behaviour. Only when the
    // redistribute_slack pre-pass corrected some row's injection does every
    // slot get its own Sbus row (d_Sbus_batch, stride n_bus) -- a batch that
    // needs none keeps the shared buffer, bit-identical.
    // -------------------------------------------------------------------------
    int sbus_stride(int n_bus) const { return (slack_.has_dp() || slot_sbus_) ? n_bus : 0; }
    // Each slot's Ybus is patched by its own row (tripped branches).
    static constexpr bool ybus_same_in_every_slot() { return false; }
    // The outer loops correct each row's Sbus (moved targets, frozen Q): every slot
    // then gets its own Sbus row too. Set BEFORE the source is handed to its driver.
    bool slot_sbus_ = false;

    // -------------------------------------------------------------------------
    // Host-side preprocessing results (filled in the ctor; uploaded in initialize)
    // -------------------------------------------------------------------------
    std::vector<int>            h_flat_ctg_id_;
    std::vector<int>            h_flat_k_;
    std::vector<cuda_real_type> h_flat_delta_re_;
    std::vector<cuda_real_type> h_flat_delta_im_;
    std::vector<ChunkPatchRange> row_ranges_;   // one per ACTIVE row
    RowSegments                  patch_seg_;

    // -------------------------------------------------------------------------
    // Compaction: disconnected contingencies are excluded from the batch.
    //   n_total_       — number of contingencies in the original list
    //   active_to_orig_— [n_active] active-slot index → original index
    //   d_active_to_orig — device copy, used by the driver to scatter results
    // -------------------------------------------------------------------------
    int                         n_total_ = 0;
    std::vector<int>            active_to_orig_;
    thrust::device_vector<int>  d_active_to_orig;

    // Effective per-chunk size of the chunked schedule, rebalanced over the
    // ACTIVE (simulated) count. Read back by the entry point and handed to
    // the driver as its capacity (the streams themselves are per row).
    int                         used_batch_size_ = 0;

    // -------------------------------------------------------------------------
    // Device-side flat patch arrays (uploaded in initialize) and the loaded
    // slots' gathered patches
    // -------------------------------------------------------------------------
    thrust::device_vector<int>            d_flat_k;
    thrust::device_vector<cuda_real_type> d_flat_delta_re;
    thrust::device_vector<cuda_real_type> d_flat_delta_im;
    SegmentGather                         patch_gather_;
    // Per-row |V| reseeds (Contingency::vm_reseed: a bus a strategy row holds PV -- a generator
    // moved onto it -- at its set-point, its Q row pinned), one segment per ACTIVE row
    std::vector<int>                      h_vr_bus_;
    std::vector<cuda_real_type>           h_vr_vm_;
    RowSegments                           vr_seg_;
    thrust::device_vector<int>            d_vr_bus;
    thrust::device_vector<cuda_real_type> d_vr_vm;
    SegmentGather                         vr_gather_;
    thrust::device_vector<int>            b_vr_bus;
    thrust::device_vector<cuda_real_type> b_vr_vm;
    thrust::device_vector<int>            b_flat_k;
    thrust::device_vector<cuda_real_type> b_flat_delta_re;
    thrust::device_vector<cuda_real_type> b_flat_delta_im;

    // -------------------------------------------------------------------------
    // handle_disconnected_grid masking data (empty / no-op when the mode is off).
    // Identity-row entries and masked-voltage entries, one segment per ACTIVE
    // row; bind_slots() gathers the batch's.
    // -------------------------------------------------------------------------
    bool        mask_mode_ = false;
    MaskStreams mask_;

    // -------------------------------------------------------------------------
    // compute_limit_violations: per-active-slot (global, not per-chunk)
    // tripped-branch lookup table — see build_tripped_branch_table. Built
    // unconditionally (cheap: O(n_active + total_trips) ints) so it costs
    // nothing when nobody enables compute_limit_violations.
    // -------------------------------------------------------------------------
    // -------------------------------------------------------------------------
    // Starting voltages by group (ContingencyAnalysisGPU.strategy_warm_start): a
    // row of group g >= 0 starts from row g of d_V_groups_ (a contingency's
    // converged V, owned by the session), its non-finite entries (masked buses)
    // from the base case; group -1 starts from the base case. d_group_of_active
    // is per ACTIVE row. Off (has_v_groups_ false) = today's base-case start.
    // -------------------------------------------------------------------------
    const cudaComplexType*     d_V_groups_   = nullptr;
    const cudaComplexType*     d_V_fallback_ = nullptr;
    thrust::device_vector<int> d_group_of_active;
    bool                       has_v_groups_ = false;

    // group_of_orig: one group per ORIGINAL row (-1 = base case), < n_groups
    void set_v_groups(const cudaComplexType* d_groups, int n_groups,
                      const std::vector<int>& group_of_orig,
                      const cudaComplexType* d_fallback, cudaStream_t cs);
    void clear_v_groups() { has_v_groups_ = false; }

    std::vector<int> h_trip_branch_flat_, h_trip_start_, h_trip_count_;
    thrust::device_vector<int> d_trip_branch_flat, d_trip_start, d_trip_count;
    // the rows' own branch blocks (Contingency::own_branches), see TrippedBranchTable
    std::vector<int> h_trip_own_;
    std::vector<RowBranchBlock> h_own_;
    thrust::device_vector<int> d_trip_own, d_own_ft;
    thrust::device_vector<cudaComplexType> d_own_y;
    thrust::device_vector<cuda_real_type> d_own_base;

    // -------------------------------------------------------------------------
    // Per-row distributed slack (redistribute_slack, see
    // slot_slack_redistribution.cuh): the saturated units' per-row weights and
    // the per-row Sbus correction; empty = base weights / shared base Sbus.
    // Set on the host (set_slack_redistribution_host) BEFORE the source is
    // handed to its driver, uploaded by initialize().
    // -------------------------------------------------------------------------
    SlotHvdcStatus                         hvdc_;
    SlotVcHold                             vc_hold_;
    SlotSlackRedistribution                slack_;
    // A multi-grid batch: what each slot takes from its row's snapshot (inactive otherwise)
    multi_grid::SnapshotSlots              snaps_;
    thrust::device_vector<cudaComplexType> d_Sbus_batch;   // batch_size × n_bus, only with a correction

    // Preprocess timing captured at construction (CPU work only).
    double t_preprocess_ms = 0.0;

    // -------------------------------------------------------------------------
    // Constructor (host-only): resolve_indices, check_connectivity, and
    // build_flat_patches.  No GPU work here — initialize(ctx, cs) uploads.
    //
    //   contingencies : modified in-place (triplets sorted/merged; .disconnected set)
    //   Ybus_rm_outer / Ybus_rm_inner : host RowMajor CSR (n_bus+1, nnz_Y)
    //   Ybus_rm       : full RowMajor SparseMatrix for check_connectivity
    //   max_batch_size: upper bound on systems per chunk (the user batch_size).
    //                   The effective per-chunk size is rebalanced over the
    //                   ACTIVE (connected) count and exposed via used_batch_size().
    //   n_spare       : spare buses of the union pattern (the last n_spare of Ybus_rm's,
    //                   topology actions' bus moves): left out of the connectivity graph;
    //                   every row's empty buses (Contingency::empty_effective) are masked.
    //   union_pattern : Ybus_rm is a union pattern (spare buses or merge entries): its
    //                   explicit zeros are no edges of the connectivity graph.
    // -------------------------------------------------------------------------
    ContingencyBatch(std::vector<Contingency>& contingencies,
                     const int*                Ybus_rm_outer,
                     const int*                Ybus_rm_inner,
                     const Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor>& Ybus_rm,
                     int                       max_batch_size,
                     const MaskConfig*         mask_cfg = nullptr,
                     bool                      mask_mode = true,
                     int                       n_spare = 0,
                     bool                      union_pattern = false)
    {
        auto t_start = std::chrono::steady_clock::now();
        n_total_ = static_cast<int>(contingencies.size());
        resolve_indices(contingencies, Ybus_rm_outer, Ybus_rm_inner);

        // handle_disconnected_grid: largest-component masking (mask the split-off
        // buses, only skip when the reference / a controller is stranded). Legacy
        // path: skip any contingency that disconnects the graph.
        // mask_cfg without mask_mode: no largest-component masking, only the
        // per-row pins (lightsim2grid's held controllers) need its positions
        mask_mode_ = (mask_cfg != nullptr) && mask_mode;
        const int n_graph = static_cast<int>(Ybus_rm.rows()) - n_spare;
        if (mask_mode_)
            compute_component_masks(contingencies, Ybus_rm, *mask_cfg, n_graph, union_pattern);
        else
            check_connectivity(contingencies, Ybus_rm, n_graph, union_pattern);
        // empty buses (no element in the row): masked whatever the mode, with the islands
        bool any_empty = false;
        for (auto& ctg : contingencies) {
            if (ctg.disconnected || ctg.empty_effective.empty()) continue;
            any_empty = true;
            std::vector<int> merged;
            std::set_union(ctg.masked_buses.begin(), ctg.masked_buses.end(),
                           ctg.empty_effective.begin(), ctg.empty_effective.end(), std::back_inserter(merged));
            ctg.masked_buses.swap(merged);
        }
        if (any_empty && mask_cfg == nullptr)
            throw std::runtime_error("ContingencyBatch: rows with empty buses need the mask configuration");

        // Rebalance the chunk size over the ACTIVE (simulated) contingencies —
        // the ones actually solved — rather than the full input count.  This
        // keeps the per-chunk buffers no larger than needed and the chunks
        // evenly filled when many contingencies are dropped (disconnected /
        // reference-stranding).
        int n_active = 0;
        for (const auto& ctg : contingencies)
            if (!ctg.disconnected) ++n_active;
        const int n_chunks = (n_active + max_batch_size - 1) / max_batch_size;
        used_batch_size_ = n_chunks > 0 ? (n_active + n_chunks - 1) / n_chunks : 1;

        // Every per-row stream is laid out one segment per ACTIVE row (the
        // builders' chunk size of 1); the load path gathers the slots' rows.
        build_flat_patches(contingencies, /*batch_size=*/1,
                           h_flat_ctg_id_, h_flat_k_,
                           h_flat_delta_re_, h_flat_delta_im_,
                           row_ranges_, active_to_orig_);
        patch_seg_.from_ranges(row_ranges_);

        bool any_pins = false;
        for (const auto& ctg : contingencies)
            if (!ctg.pinned_buses.empty() || !ctg.vc_pinned_ctrl.empty()) { any_pins = true; break; }
        if (mask_mode_ || (mask_cfg != nullptr && (any_pins || any_empty)))
            build_mask_entries(contingencies, active_to_orig_, /*batch_size=*/1,
                               *mask_cfg, mask_.h);

        build_tripped_branch_table(contingencies, active_to_orig_,
                                   h_trip_branch_flat_, h_trip_start_, h_trip_count_,
                                   &h_trip_own_, &h_own_);
        _build_vm_reseed(contingencies);

        t_preprocess_ms = cb_ms_since(t_start);
    }

    // -------------------------------------------------------------------------
    // A multi-grid batch (multi_grid/, docs/dev_notes/multi_network_plan.md): the rows of
    // every snapshot one after the other (snap_of_row non-decreasing), on the union
    // numbering, their connectivity already decided on their own grids
    // (multi_grid::build_snapshot_rows); cfg_of_snap[p] is snapshot p's MaskConfig on the
    // union system, which its rows' mask entries are built from. The caller then fills
    // snaps_ (all but snap_of_active, set here) and slot_sbus_ = true.
    // -------------------------------------------------------------------------
    struct MultiGridRows {
        const std::vector<int>*               snap_of_row = nullptr;
        const std::vector<const MaskConfig*>* cfg_of_snap = nullptr;
        bool                                  mask_mode   = true;
    };
    ContingencyBatch(std::vector<Contingency>& rows,
                     const int*                Ybus_rm_outer,
                     const int*                Ybus_rm_inner,
                     int                       max_batch_size,
                     const MultiGridRows&      mg)
    {
        auto t_start = std::chrono::steady_clock::now();
        if (mg.snap_of_row == nullptr || mg.cfg_of_snap == nullptr)
            throw std::invalid_argument("[contingency_batch] multi-grid rows need their snapshots and configs");
        const std::vector<int>& snap_of_row = *mg.snap_of_row;
        const auto& cfgs = *mg.cfg_of_snap;
        if (snap_of_row.size() != rows.size())
            throw std::invalid_argument("[contingency_batch] one snapshot per multi-grid row");
        for (size_t r = 0; r < snap_of_row.size(); ++r) {
            if (snap_of_row[r] < 0 || snap_of_row[r] >= static_cast<int>(cfgs.size()))
                throw std::out_of_range("[contingency_batch] multi-grid row: snapshot out of range");
            if (r > 0 && snap_of_row[r] < snap_of_row[r - 1])
                throw std::invalid_argument("[contingency_batch] multi-grid rows must come snapshot by snapshot");
        }
        n_total_ = static_cast<int>(rows.size());
        resolve_indices(rows, Ybus_rm_outer, Ybus_rm_inner);
        mask_mode_ = mg.mask_mode;

        int n_active = 0;
        for (const auto& ctg : rows)
            if (!ctg.disconnected) ++n_active;
        const int n_chunks = (n_active + max_batch_size - 1) / max_batch_size;
        used_batch_size_ = n_chunks > 0 ? (n_active + n_chunks - 1) / n_chunks : 1;

        build_flat_patches(rows, /*batch_size=*/1, h_flat_ctg_id_, h_flat_k_,
                           h_flat_delta_re_, h_flat_delta_im_, row_ranges_, active_to_orig_);
        patch_seg_.from_ranges(row_ranges_);

        // the mask entries, snapshot by snapshot (each its own config), one segment per
        // ACTIVE row in active order
        snaps_.h_snap_of_active.resize(active_to_orig_.size());
        size_t a0 = 0;
        while (a0 < active_to_orig_.size()) {
            const int p = snap_of_row[static_cast<size_t>(active_to_orig_[a0])];
            size_t a1 = a0;
            while (a1 < active_to_orig_.size() && snap_of_row[static_cast<size_t>(active_to_orig_[a1])] == p) ++a1;
            const std::vector<int> part(active_to_orig_.begin() + static_cast<std::ptrdiff_t>(a0),
                                        active_to_orig_.begin() + static_cast<std::ptrdiff_t>(a1));
            if (cfgs[static_cast<size_t>(p)] == nullptr)
                throw std::invalid_argument("[contingency_batch] multi-grid: a snapshot without its config");
            MaskEntries me;
            build_mask_entries(rows, part, /*batch_size=*/1, *cfgs[static_cast<size_t>(p)], me);
            multi_grid::append_mask_entries(mask_.h, me);
            for (size_t a = a0; a < a1; ++a) snaps_.h_snap_of_active[a] = p;
            a0 = a1;
        }
        if (!mask_.h.any()) mask_.h = MaskEntries{};

        build_tripped_branch_table(rows, active_to_orig_, h_trip_branch_flat_, h_trip_start_, h_trip_count_,
                                   &h_trip_own_, &h_own_);
        _build_vm_reseed(rows);
        t_preprocess_ms = cb_ms_since(t_start);
    }

    // Flatten the rows' Contingency::vm_reseed into the per-row h_vr_* stream (one segment
    // per ACTIVE row), as ScenarioSweepBatch.
    void _build_vm_reseed(const std::vector<Contingency>& contingencies)
    {
        h_vr_bus_.clear(); h_vr_vm_.clear(); vr_seg_.clear();
        bool any = false;
        for (int o : active_to_orig_)
            if (!contingencies[static_cast<size_t>(o)].vm_reseed.empty()) { any = true; break; }
        if (!any) return;
        std::vector<ChunkPatchRange> ranges(active_to_orig_.size(), ChunkPatchRange{0, 0});
        for (size_t a = 0; a < active_to_orig_.size(); ++a) {
            const int start = static_cast<int>(h_vr_bus_.size());
            for (const auto& bv : contingencies[static_cast<size_t>(active_to_orig_[a])].vm_reseed) {
                if (bv.first < 0) throw std::runtime_error("[contingency_batch] vm_reseed: negative bus");
                h_vr_bus_.push_back(bv.first);
                h_vr_vm_.push_back(static_cast<cuda_real_type>(bv.second));
            }
            ranges[a] = ChunkPatchRange{start, static_cast<int>(h_vr_bus_.size()) - start};
        }
        vr_seg_.from_ranges(ranges);
    }

    // Effective per-chunk size (rebalanced over the active/simulated count).
    int used_batch_size() const { return used_batch_size_; }
    const std::vector<int>& active_to_orig() const { return active_to_orig_; }

    // redistribute_slack: per-row weights ([n_ctg * n_slack], ORIGINAL order;
    // empty = base weights) and Sbus corrections (per ORIGINAL row, sorted
    // (bus, dP pu); empty = none). Host only -- initialize() uploads.
    void set_slack_redistribution_host(const std::vector<cuda_real_type>& w_orig, int n_slack,
                                       const std::vector<std::vector<std::pair<int, double>>>& dp_orig)
    {
        slack_.set_weights_host(w_orig, n_slack, active_to_orig_, n_total_);
        slack_.set_dp_host(dp_orig, active_to_orig_);
    }
    // ... with a reactive part in the correction (the element trips: a tripped
    // load or generator gives back its p + jq), (bus, dS pu) per ORIGINAL row,
    // sorted, one entry per bus
    void set_row_sbus_host(const std::vector<cuda_real_type>& w_orig, int n_slack,
                           const std::vector<std::vector<std::pair<int, std::complex<double>>>>& ds_orig)
    {
        slack_.set_weights_host(w_orig, n_slack, active_to_orig_, n_total_);
        slack_.set_dp_host_cplx(ds_orig, active_to_orig_);
    }

    // the lines in AC emulation each row trips (see SlotHvdcStatus), before initialize()
    void set_hvdc_off_host(const std::vector<int>& base_status, const std::vector<std::vector<int>>& off_orig)
    {
        hvdc_.set_host(base_status, off_orig, active_to_orig_);
    }

    // the controllers each row has lost (see SlotVcHold), before initialize()
    void set_vc_hold_host(int n_ctrl, const std::vector<std::vector<std::pair<int, double>>>& held_orig)
    {
        vc_hold_.set_host(n_ctrl, held_orig, active_to_orig_);
    }

    ContingencyBatch(ContingencyBatch&&) noexcept = default;
    ContingencyBatch(const ContingencyBatch&) = delete;
    ContingencyBatch& operator=(const ContingencyBatch&) = delete;
    ContingencyBatch& operator=(ContingencyBatch&&) = delete;

    // -------------------------------------------------------------------------
    // initialize  — upload flat-patch SoA arrays to device on the driver's stream.
    // Called once from BatchPfDriver's ctor after `cs` exists.
    // -------------------------------------------------------------------------
    void initialize(BatchPfDriverContext& ctx, cudaStream_t cs);
    void initialize_patches(cudaStream_t cs) {
        upload_h2d(d_flat_k,         h_flat_k_.data(),         h_flat_k_.size(),         cs);
        upload_h2d(d_flat_delta_re,  h_flat_delta_re_.data(),  h_flat_delta_re_.size(),  cs);
        upload_h2d(d_flat_delta_im,  h_flat_delta_im_.data(),  h_flat_delta_im_.size(),  cs);
        // Upload the active→original map only when compaction actually drops
        // some contingency; otherwise d_result_map() returns nullptr (identity).
        if (!active_to_orig_.empty()
                && static_cast<int>(active_to_orig_.size()) < n_total_)
            upload_h2d(d_active_to_orig, active_to_orig_.data(),
                       active_to_orig_.size(), cs);

        // handle_disconnected_grid masking entries (only when any bus is masked).
        mask_.upload(cs);

        // compute_limit_violations tripped-branch table (see the ctor's
        // build_tripped_branch_table call). h_trip_start_/h_trip_count_ are
        // always sized n_active (possibly all-zero counts); h_trip_branch_flat_
        // may be empty when no contingency in this batch trips any branch.
        if (!h_trip_start_.empty()) {
            upload_h2d(d_trip_start, h_trip_start_.data(), h_trip_start_.size(), cs);
            upload_h2d(d_trip_count, h_trip_count_.data(), h_trip_count_.size(), cs);
            if (!h_trip_branch_flat_.empty())
                upload_h2d(d_trip_branch_flat, h_trip_branch_flat_.data(),
                           h_trip_branch_flat_.size(), cs);
        }
        if (!h_own_.empty()) {
            const size_t n_own = h_own_.size();
            std::vector<cudaComplexType> y(4 * n_own);
            std::vector<int> ft(2 * n_own);
            std::vector<cuda_real_type> base(2 * n_own);
            for (size_t k = 0; k < n_own; ++k) {
                const RowBranchBlock& ob = h_own_[k];
                for (int q = 0; q < 4; ++q)
                    y[4 * k + q] = CudaFunHelper::my_make_cuComplex(static_cast<cuda_real_type>(ob.y[q].real()),
                                                                    static_cast<cuda_real_type>(ob.y[q].imag()));
                ft[2 * k] = ob.from;
                ft[2 * k + 1] = ob.to;
                base[2 * k] = static_cast<cuda_real_type>(ob.base_or_A);
                base[2 * k + 1] = static_cast<cuda_real_type>(ob.base_ex_A);
            }
            upload_h2d(d_trip_own, h_trip_own_.data(), h_trip_own_.size(), cs);
            upload_h2d(d_own_y, y.data(), y.size(), cs);
            upload_h2d(d_own_ft, ft.data(), ft.size(), cs);
            upload_h2d(d_own_base, base.data(), base.size(), cs);
            cudaStreamSynchronize(cs);   // the staging vectors die here
        }
    }

    // -------------------------------------------------------------------------
    // Active-set interface (consumed by BatchPfDriver to compact the batch).
    //   n_active()    — number of connected contingencies actually solved.
    //   d_result_map()— device active-slot → original-index map, or nullptr
    //                   when no contingency was dropped (identity mapping, so
    //                   the driver can use the contiguous fast path).
    // -------------------------------------------------------------------------
    int n_active() const { return static_cast<int>(active_to_orig_.size()); }

    const int* d_result_map() const {
        return (static_cast<int>(active_to_orig_.size()) < n_total_
                && !d_active_to_orig.empty())
               ? thrust::raw_pointer_cast(d_active_to_orig.data())
               : nullptr;
    }

    // -------------------------------------------------------------------------
    // tripped_branch_table — device pointers into this batch's tripped-branch
    // lookup table, indexed by GLOBAL active-slot id (see
    // build_tripped_branch_table). Consumed by check_limit_violations_kernel
    // to skip branches tripped by the contingency it is currently checking.
    // -------------------------------------------------------------------------
    TrippedBranchTable tripped_branch_table() const {
        TrippedBranchTable t{
            thrust::raw_pointer_cast(d_trip_start.data()),
            thrust::raw_pointer_cast(d_trip_count.data()),
            thrust::raw_pointer_cast(d_trip_branch_flat.data())};
        if (!h_own_.empty()) {
            t.d_own = thrust::raw_pointer_cast(d_trip_own.data());
            t.d_own_y = thrust::raw_pointer_cast(d_own_y.data());
            t.d_own_ft = thrust::raw_pointer_cast(d_own_ft.data());
            t.d_own_base = thrust::raw_pointer_cast(d_own_base.data());
        }
        return t;
    }

    // -------------------------------------------------------------------------
    // Load path of the batch schedulers (see slot_schedule.cuh and the file
    // doc): load_slots fills the listed slots with their rows (a phantom
    // slot, row -1, gets the base case and no patch, so it runs a trivial NR
    // that converges in one step); bind_slots points the NrIterBuffers at the
    // masks of the rows every slot holds and at the per-slot weights.
    // -------------------------------------------------------------------------
    void load_slots(BatchPfDriverContext& ctx, const SlotLoadView& L,
                    cudaStream_t cs, CudaTimer& timer, BatchTimings& t);

    // The listed slots' Sbus back to the base case's plus their row's correction (the
    // outer loops: a row re-solved in place, before its loops' new correction).
    // Needs slot_sbus_.
    void reload_sbus(BatchPfDriverContext& ctx, const SlotLoadView& L, cudaStream_t cs);

    void bind_slots(NrIterBuffers& buf, const SlotTableView& T, const int* d_J_outer,
                    cudaStream_t cs)
    {
        if (mask_.any()) mask_.bind(T, buf, d_J_outer, cs);
        slack_.fill(buf);
        snaps_.fill(buf, d_J_outer);
        hvdc_.fill(buf);
        vc_hold_.fill(buf);
    }

    // The continuous tail's compaction (BatchPfDriver::_compact_tail): this
    // source's per-slot rows follow their moves (the masks follow the slot
    // table at the next bind_slots).
    void move_slots(const SlotMoveView& M, int n_bus, cudaStream_t cs)
    {
        if (sbus_stride(n_bus) > 0 && !d_Sbus_batch.empty())
            launch_move_slot_rows(thrust::raw_pointer_cast(d_Sbus_batch.data()), n_bus, M, cs);
        slack_.move_slots(M, cs);
        snaps_.move_slots(M, cs);
        hvdc_.move_slots(M, cs);
        vc_hold_.move_slots(M, cs);
    }

    // -------------------------------------------------------------------------
    // d_Sbus_ptr  — the base-case Sbus pointer (shared across all batch
    // elements), or this chunk's per-slot copy when some row was corrected.
    // Used by the driver to populate NrIterBuffers.d_Sbus.
    // -------------------------------------------------------------------------
    const cudaComplexType* d_Sbus_ptr(const BatchPfDriverContext& ctx) const;

    // CPU preprocess time captured at construction.
    double cpu_preprocess_ms() const { return t_preprocess_ms; }
};

#endif // CONTINGENCY_BATCH_CUH