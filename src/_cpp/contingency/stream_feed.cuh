// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#ifndef GPUSIM2GRID_CONTINGENCY_STREAM_FEED_CUH
#define GPUSIM2GRID_CONTINGENCY_STREAM_FEED_CUH

// =============================================================================
// contingency/stream_feed.cuh -- streamed strategies (ContingencyAnalysisSession::set_streaming,
// MultiGridContingencySession::set_streaming): a RowFeed over a session's rows where the
// contingency rows run first and each releases its strategies when it finishes, if the condition
// holds (0 TRUE, 1 ANY_VIOLATION), each strategy then starting (warm) from its contingency's
// converged voltages. The strategies' V group of a contingency is its converged V where finite,
// its fallback (the N state of its grid) elsewhere (a bus the contingency masked) and when it did
// not converge. A spare bus (a new busbar a strategy may use), masked on every contingency row,
// takes its parent's converged V instead: the N state may be tens of degrees away from it.
// =============================================================================

#include <cstddef>
#include <deque>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <thrust/device_vector.h>

#include "batch_pf_driver.cuh"   // RowFeed, RowStatus
#include "../cu_complex_utils.h"

__device__ __forceinline__ bool stream_v_finite(cudaComplexType v)
{
    return isfinite(CudaFunHelper::my_cuCreal(v)) && isfinite(CudaFunHelper::my_cuCimag(v));
}

// dst[b] = src[b] where finite, else src[parent[b]] for a spare bus (parent[b] >= 0; parent null:
// none) whose parent is finite, else fallback[b]
__global__ inline void stream_group_merge_kernel(cudaComplexType* __restrict__ dst,
                                                 const cudaComplexType* __restrict__ src,
                                                 const cudaComplexType* __restrict__ fallback,
                                                 const int* __restrict__ parent, int n)
{
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= n) return;
    cudaComplexType w = src[b];
    if (!stream_v_finite(w) && parent != nullptr && parent[b] >= 0) w = src[parent[b]];
    dst[b] = stream_v_finite(w) ? w : fallback[b];
}

struct StreamFeed final : RowFeed {
    std::vector<int> a2o;                            // active -> original row
    std::vector<int> parent;                         // per original row (-1: a contingency row)
    std::vector<std::vector<int>> children;          // per original contingency row: its active strategy rows
    std::vector<int> group;                          // per original contingency row: its V group (-1: none)
    std::vector<const cudaComplexType*> fallback;    // per original row: its N state (warm only)
    // per bus, the bus a spare one starts from (-1: not a spare bus), one array of n_bus per grid,
    // and per original row its grid's array (empty / null: no spare bus)
    thrust::device_vector<int> d_spare_parent;
    std::vector<const int*>    spare_parent;
    std::deque<int>  ready;
    long long        pending = 0;
    int              condition = 0;
    bool             warm = false;
    int              n_bus = 0;
    const int*             d_count = nullptr;        // violation counts, per original row
    const std::vector<int>* status = nullptr;        // the driver's row_status_
    const cudaComplexType* d_V_results = nullptr;
    cudaComplexType*       d_V_groups = nullptr;
    std::vector<char>*     released = nullptr;       // per original row

    int next() override {
        if (ready.empty()) return -1;
        const int a = ready.front();
        ready.pop_front();
        return a;
    }
    bool more() const override { return !ready.empty() || pending > 0; }

    // contingency `o` is over (count: its violations, -1 never simulated; converged): its
    // strategies released or dropped, their V group written
    void settle(int o, int count, bool converged, cudaStream_t cs) {
        std::vector<int>& kids = children[static_cast<size_t>(o)];
        if (kids.empty()) return;
        pending -= static_cast<long long>(kids.size());
        const bool go = condition == 0 || count > 0;
        if (go) {
            const int g = group[static_cast<size_t>(o)];
            if (warm && g >= 0) {
                cudaComplexType* dst = d_V_groups + static_cast<size_t>(g) * n_bus;
                const cudaComplexType* fb = fallback[static_cast<size_t>(o)];
                if (converged) {
                    stream_group_merge_kernel<<<(n_bus + 255) / 256, 256, 0, cs>>>(
                        dst, d_V_results + static_cast<size_t>(o) * n_bus, fb,
                        spare_parent.empty() ? nullptr : spare_parent[static_cast<size_t>(o)], n_bus);
                } else {
                    cudaMemcpyAsync(dst, fb, sizeof(cudaComplexType) * static_cast<size_t>(n_bus),
                                    cudaMemcpyDeviceToDevice, cs);
                }
            }
            for (int a : kids) {
                ready.push_back(a);
                (*released)[static_cast<size_t>(a2o[static_cast<size_t>(a)])] = 1;
            }
        }
        kids.clear();
    }

    void finished(const std::vector<int>& rows, cudaStream_t cs) override {
        std::vector<int> ctg;
        for (int a : rows) {
            const int o = a2o[static_cast<size_t>(a)];
            if (parent[static_cast<size_t>(o)] < 0 && !children[static_cast<size_t>(o)].empty()) ctg.push_back(o);
        }
        if (ctg.empty()) return;
        std::vector<int> count(ctg.size(), -1);
        if (d_count != nullptr)
            for (size_t i = 0; i < ctg.size(); ++i)
                cudaMemcpyAsync(&count[i], d_count + ctg[i], sizeof(int), cudaMemcpyDeviceToHost, cs);
        cudaStreamSynchronize(cs);
        for (size_t i = 0; i < ctg.size(); ++i)
            settle(ctg[i], count[i], (*status)[static_cast<size_t>(ctg[i])] == static_cast<int>(RowStatus::Converged), cs);
    }

    // queue the active rows (contingency rows ready, strategies under their contingency), then
    // settle the contingencies that never run (islanded, unsupported: never simulated)
    void start(size_t n_rows, std::vector<char>& released_rows, cudaStream_t cs) {
        children.assign(n_rows, {});
        released_rows.assign(n_rows, 0);
        released = &released_rows;
        std::vector<char> active(n_rows, 0);
        for (size_t a = 0; a < a2o.size(); ++a) {
            const int o = a2o[a];
            active[static_cast<size_t>(o)] = 1;
            const int p = parent[static_cast<size_t>(o)];
            if (p < 0) {
                ready.push_back(static_cast<int>(a));
                released_rows[static_cast<size_t>(o)] = 1;
            } else {
                children[static_cast<size_t>(p)].push_back(static_cast<int>(a));
                ++pending;
            }
        }
        for (size_t o = 0; o < n_rows; ++o)
            if (parent[o] < 0 && !active[o]) settle(static_cast<int>(o), -1, false, cs);
    }
};

// set_streaming's checks and V groups: per row its contingency's row (-1: a contingency row); fills
// group (per contingency row with strategies, numbered from 0) and returns the group count
inline int stream_groups(const std::vector<int>& parent_of_row, int condition, std::vector<int>& group,
                         const char* who)
{
    const size_t n = parent_of_row.size();
    if (condition != 0 && condition != 1)
        throw std::runtime_error(std::string(who) + ": condition 0 (TRUE) or 1 (ANY_VIOLATION)");
    group.assign(n, -1);
    int n_groups = 0;
    for (size_t r = 0; r < n; ++r) {
        const int p = parent_of_row[r];
        if (p < 0) continue;
        if (p >= static_cast<int>(n) || parent_of_row[static_cast<size_t>(p)] >= 0)
            throw std::runtime_error(std::string(who) + ": row " + std::to_string(r) + "'s contingency row "
                                     + std::to_string(p) + " is not a contingency row");
        if (group[static_cast<size_t>(p)] < 0) group[static_cast<size_t>(p)] = n_groups++;
    }
    return n_groups;
}

#endif  // GPUSIM2GRID_CONTINGENCY_STREAM_FEED_CUH
