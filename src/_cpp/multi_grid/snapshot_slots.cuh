// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#ifndef GPUSIM2GRID_MULTI_GRID_SNAPSHOT_SLOTS_CUH
#define GPUSIM2GRID_MULTI_GRID_SNAPSHOT_SLOTS_CUH

// =============================================================================
// multi_grid/snapshot_slots.cuh -- what a slot of a multi-grid batch takes from its
// row's SNAPSHOT (docs/dev_notes/multi_network_plan.md, step 3), a part of
// ContingencyBatch like its SlotSlackRedistribution:
//   * the snapshot's Ybus values (every snapshot's on the one union pattern), before the
//     row's patch;
//   * its Sbus row (every slot has its own Sbus);
//   * its distributed slack's weights over the union participants (slack_w_stride);
//   * the union rows / columns it does not have, identity-pinned through the per-slot pin
//     flags of NrIterBuffers::d_sn_pin;
//   * its index (NrIterBuffers::d_slot_snap): the row of the VoltageControl / HVDC droop
//     tables it reads (AcPfNrState::adopt_snapshot_features).
// The N-state voltages a row starts from go through ContingencyBatch::set_v_groups (the
// snapshot is the row's group). A phantom slot (row -1) takes snapshot 0's.
// Host data set before the source is handed to its driver, uploaded by upload().
// =============================================================================

#include <stdexcept>
#include <string>
#include <vector>

#include <thrust/device_vector.h>

#include "../cuda_utils.h"
#include "../dtypes.hpp"
#include "../nr_iter_step.cuh"                  // NrIterBuffers, BS, nr_grid_size
#include "../contingency/slot_schedule.cuh"     // SlotLoadView, SlotMoveView, launch_move_slot_rows

namespace multi_grid {

// dst[slot[i] * width + j] = src[snap * width + j], snap = snap_of_active[row[i]] (0 for a
// phantom slot). One thread per (i, j).
template <typename T>
__global__ void gather_snapshot_rows_kernel(T* __restrict__ dst, const T* __restrict__ src,
                                            const int* __restrict__ snap_of_active,
                                            const int* __restrict__ d_slot, const int* __restrict__ d_row,
                                            int n, int width)
{
    const ptrdiff_t tid = static_cast<ptrdiff_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const ptrdiff_t i   = tid / width;
    const int       j   = static_cast<int>(tid % width);
    if (i >= n) return;
    const int row  = d_row[i];
    const int snap = row >= 0 ? snap_of_active[row] : 0;
    dst[static_cast<ptrdiff_t>(d_slot[i]) * width + j] = src[static_cast<ptrdiff_t>(snap) * width + j];
}

template <typename T>
inline void launch_gather_snapshot_rows(T* dst, const T* src, const int* snap_of_active,
                                        const SlotLoadView& L, int width, cudaStream_t cs)
{
    if (L.n <= 0 || width <= 0) return;
    gather_snapshot_rows_kernel<T><<<nr_grid_size((long long)L.n * width, BS), BS, 0, cs>>>(
        dst, src, snap_of_active, L.d_slot, L.d_row, L.n, width);
}

inline void sn_chk_cuda(cudaError_t e, const char* what)
{
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("[multi_grid] CUDA error in ") + what + ": " + cudaGetErrorString(e));
}

struct SnapshotSlots {
    // ---- host, set before upload() ----
    int n_snap = 0;                              // 0: not a multi-grid batch
    int n_bus = 0, nnz_Y = 0, n_slack = 0, n_pin = 0;
    std::vector<int>             h_snap_of_active;   // [n_active]
    std::vector<cudaComplexType> h_Ybus;             // [n_snap * nnz_Y]
    std::vector<cudaComplexType> h_Sbus;             // [n_snap * n_bus]
    std::vector<cuda_real_type>  h_w;                // [n_w * n_slack] (empty: no distributed slack)
    std::vector<int>             h_w_of_active;      // [n_active] each row's weights in h_w
    std::vector<int>             h_pin_row, h_pin_diag;   // [n_pin], the union of the absent pairs
    std::vector<unsigned char>   h_pin;              // [n_snap * n_pin] 1: absent in that snapshot

    // ---- device ----
    thrust::device_vector<int>             d_snap_of_active, d_w_of_active;
    thrust::device_vector<cudaComplexType> d_Ybus, d_Sbus;
    thrust::device_vector<cuda_real_type>  d_w, d_w_batch;
    thrust::device_vector<int>             d_pin_row, d_pin_diag;
    thrust::device_vector<unsigned char>   d_pin, d_pin_batch;
    thrust::device_vector<int>             d_iota, d_slot_snap;   // [n_snap] 0..P-1; [capacity] each slot's snapshot

    bool active() const { return n_snap > 0; }

    void check(int n_active) const
    {
        if (!active()) return;
        const auto sz = [](size_t a, long long b, const char* what) {
            if (static_cast<long long>(a) != b)
                throw std::invalid_argument(std::string("[multi_grid] snapshot slots: ") + what + " has the wrong size");
        };
        sz(h_snap_of_active.size(), n_active, "snap_of_active");
        sz(h_Ybus.size(), static_cast<long long>(n_snap) * nnz_Y, "Ybus");
        sz(h_Sbus.size(), static_cast<long long>(n_snap) * n_bus, "Sbus");
        if (!h_w.empty()) {
            sz(h_w_of_active.size(), n_active, "w_of_active");
            for (int w : h_w_of_active)
                if (w < 0 || static_cast<size_t>(w + 1) * static_cast<size_t>(n_slack) > h_w.size())
                    throw std::out_of_range("[multi_grid] snapshot slots: slack weights out of range");
        }
        sz(h_pin_row.size(), n_pin, "pin rows");
        sz(h_pin_diag.size(), n_pin, "pin diagonals");
        sz(h_pin.size(), static_cast<long long>(n_snap) * n_pin, "pin flags");
        for (int s : h_snap_of_active)
            if (s < 0 || s >= n_snap) throw std::out_of_range("[multi_grid] snapshot slots: snapshot out of range");
    }

    void upload(int batch_capacity, cudaStream_t cs)
    {
        if (!active()) return;
        upload_h2d(d_snap_of_active, h_snap_of_active.data(), h_snap_of_active.size(), cs);
        std::vector<int> iota(static_cast<size_t>(n_snap));
        for (int p = 0; p < n_snap; ++p) iota[static_cast<size_t>(p)] = p;
        upload_h2d(d_iota, iota.data(), iota.size(), cs);
        d_slot_snap.assign(static_cast<size_t>(batch_capacity), 0);
        upload_h2d(d_Ybus, h_Ybus.data(), h_Ybus.size(), cs);
        upload_h2d(d_Sbus, h_Sbus.data(), h_Sbus.size(), cs);
        if (!h_w.empty()) {
            upload_h2d(d_w, h_w.data(), h_w.size(), cs);
            upload_h2d(d_w_of_active, h_w_of_active.data(), h_w_of_active.size(), cs);
            d_w_batch.resize(static_cast<size_t>(batch_capacity) * n_slack);
        }
        if (n_pin > 0) {
            upload_h2d(d_pin_row, h_pin_row.data(), h_pin_row.size(), cs);
            upload_h2d(d_pin_diag, h_pin_diag.data(), h_pin_diag.size(), cs);
            upload_h2d(d_pin, h_pin.data(), h_pin.size(), cs);
            d_pin_batch.resize(static_cast<size_t>(batch_capacity) * n_pin);
        }
    }

    const int* snap_of_active() const { return thrust::raw_pointer_cast(d_snap_of_active.data()); }

    // The loaded slots' Ybus values (before their rows' patches).
    void load_ybus(cudaComplexType* d_Ybus_batch, const SlotLoadView& L, cudaStream_t cs) const
    {
        launch_gather_snapshot_rows(d_Ybus_batch, thrust::raw_pointer_cast(d_Ybus.data()), snap_of_active(),
                                    L, nnz_Y, cs);
        sn_chk_cuda(cudaGetLastError(), "Ybus rows");
    }

    // The loaded slots' Sbus rows (before their rows' corrections).
    void load_sbus(cudaComplexType* d_Sbus_batch, const SlotLoadView& L, cudaStream_t cs) const
    {
        launch_gather_snapshot_rows(d_Sbus_batch, thrust::raw_pointer_cast(d_Sbus.data()), snap_of_active(),
                                    L, n_bus, cs);
        sn_chk_cuda(cudaGetLastError(), "Sbus rows");
    }

    // The loaded slots' snapshot, slack weights and pin flags.
    void load(const SlotLoadView& L, cudaStream_t cs)
    {
        if (!active()) return;
        launch_gather_snapshot_rows(thrust::raw_pointer_cast(d_slot_snap.data()),
                                    thrust::raw_pointer_cast(d_iota.data()), snap_of_active(), L, 1, cs);
        if (!h_w.empty())
            launch_gather_snapshot_rows(thrust::raw_pointer_cast(d_w_batch.data()),
                                        thrust::raw_pointer_cast(d_w.data()),
                                        thrust::raw_pointer_cast(d_w_of_active.data()), L, n_slack, cs);
        if (n_pin > 0)
            launch_gather_snapshot_rows(thrust::raw_pointer_cast(d_pin_batch.data()),
                                        thrust::raw_pointer_cast(d_pin.data()), snap_of_active(), L, n_pin, cs);
        sn_chk_cuda(cudaGetLastError(), "slack weights / pins");
    }

    // dst[slot] = table[snapshot of the slot's row] for the loaded slots ([P x width] table)
    template <typename T>
    void gather_by_snapshot(T* dst, const T* table, int width, const SlotLoadView& L, cudaStream_t cs) const
    {
        launch_gather_snapshot_rows(dst, table, snap_of_active(), L, width, cs);
        sn_chk_cuda(cudaGetLastError(), "rows by snapshot");
    }

    void move_slots(const SlotMoveView& M, cudaStream_t cs)
    {
        if (!active()) return;
        launch_move_slot_rows(thrust::raw_pointer_cast(d_slot_snap.data()), 1, M, cs);
        if (!d_w_batch.empty()) launch_move_slot_rows(thrust::raw_pointer_cast(d_w_batch.data()), n_slack, M, cs);
        if (!d_pin_batch.empty()) launch_move_slot_rows(thrust::raw_pointer_cast(d_pin_batch.data()), n_pin, M, cs);
    }

    void fill(NrIterBuffers& buf, const int* d_J_outer) const
    {
        if (!active()) return;
        buf.d_slot_snap = thrust::raw_pointer_cast(d_slot_snap.data());
        if (!h_w.empty()) {
            buf.d_slack_w      = thrust::raw_pointer_cast(d_w_batch.data());
            buf.slack_w_stride = n_slack;
        }
        if (n_pin > 0) {
            buf.n_sn_pin       = n_pin;
            buf.d_sn_pin_row   = thrust::raw_pointer_cast(d_pin_row.data());
            buf.d_sn_pin_diag  = thrust::raw_pointer_cast(d_pin_diag.data());
            buf.d_sn_pin       = thrust::raw_pointer_cast(d_pin_batch.data());
            buf.d_J_outer_mask = d_J_outer;
        }
    }
};

}  // namespace multi_grid

#endif  // GPUSIM2GRID_MULTI_GRID_SNAPSHOT_SLOTS_CUH
