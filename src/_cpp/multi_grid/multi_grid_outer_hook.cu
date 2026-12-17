// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// =============================================================================
// multi_grid/multi_grid_outer_hook.cu -- see the header
// =============================================================================
#include "multi_grid_outer_hook.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

#include <cuda_runtime.h>
#include <thrust/device_vector.h>

#include "../cuda_utils.h"   // upload_h2d_grow

namespace multi_grid {

namespace {

[[noreturn]] void refuse(const std::string& why)
{
    throw std::invalid_argument("multi-grid outer loops: " + why);
}

void check_cuda(cudaError_t e, const char* what)
{
    if (e != cudaSuccess) throw std::runtime_error(std::string("multi-grid outer loops: ") + what + ": " +
                                                   cudaGetErrorString(e));
}

template <typename T> T* raw(thrust::device_vector<T>& v) { return thrust::raw_pointer_cast(v.data()); }
template <typename T> const T* raw(const thrust::device_vector<T>& v) { return thrust::raw_pointer_cast(v.data()); }

template <typename T>
void grow(thrust::device_vector<T>& v, size_t n)
{
    if (v.size() < n) v.resize(n + n / 2 + 64);
}

template <typename T>
void upload(thrust::device_vector<T>& v, const std::vector<T>& h)
{
    grow(v, std::max<size_t>(h.size(), 1));
    if (!h.empty()) check_cuda(cudaMemcpy(raw(v), h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}

constexpr int BS = 128;
int blocks(long long n) { return static_cast<int>(std::max<long long>(1, (n + BS - 1) / BS)); }

// snapshot p's share of a decide() list: its slots and inputs, its gathered rows' place
__global__ void split_kernel(const int* __restrict__ idx, int n_p,
                             const int* __restrict__ slots, const int* __restrict__ conv,
                             const int* __restrict__ nr, const int* __restrict__ inner, const int* __restrict__ grow_,
                             int* __restrict__ o_slots, int* __restrict__ o_conv, int* __restrict__ o_nr,
                             int* __restrict__ o_inner, int* __restrict__ o_grow)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_p) return;
    const int i = idx[j];
    o_slots[j] = slots[i];
    o_conv[j]  = conv[i];
    o_nr[j]    = nr[i];
    o_inner[j] = inner[i];
    o_grow[j]  = grow_[i] >= 0 ? j : -1;
}

// the gathered rows of snapshot p's slots in its own layout: 6 blocks of its watched buses (each a
// union watched bus), its controllers (its own order, the union row's first n_ctrl_p), the last two
// (slack_absorbed, the unrealistic flag)
__global__ void translate_gather_kernel(const int* __restrict__ idx, const int* __restrict__ grow_, int n_p,
                                        const double* __restrict__ src, int stride_u, int nw_u, int nc_u,
                                        double* __restrict__ dst, int stride_p, int nw_p, int nc_p,
                                        const int* __restrict__ wmap)
{
    const int per = nw_p + nc_p + 2;
    const long long tid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= static_cast<long long>(n_p) * per) return;
    const int j = static_cast<int>(tid / per);
    const int c = static_cast<int>(tid % per);
    const int g = grow_[idx[j]];
    if (g < 0) return;
    const double* s = src + static_cast<long long>(g) * stride_u;
    double* d = dst + static_cast<long long>(j) * stride_p;
    if (c < nw_p) {
        const int uw = wmap[c];
        for (int b = 0; b < 6; ++b) d[b * nw_p + c] = s[b * nw_u + uw];
    } else if (c < nw_p + nc_p) {
        const int k = c - nw_p;
        d[6 * nw_p + k] = s[6 * nw_u + k];
    } else {
        const int k = c - nw_p - nc_p;   // 0: slack_absorbed, 1: unrealistic
        d[stride_p - 2 + k] = s[stride_u - 2 + k];
    }
    (void)nc_u;
}

__global__ void merge_kernel(const int* __restrict__ idx, int n_p, const int* __restrict__ next_p,
                             const int* __restrict__ status_p, int* __restrict__ next, int* __restrict__ status)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_p) return;
    next[idx[j]] = next_p[j];
    status[idx[j]] = status_p[j];
}

// snapshot p's controls, written by its model in its widths, into the union's rows (one thread per
// listed slot): pins on the union's switchable buses (0 where it has none: PQ there, or an absent
// pair pinned by the snapshot slots), controllers / groups / hvdc entries in its own order (the rest
// inert), the Sbus correction and |V| resets with their buses on the union
struct CtlIn {
    const unsigned char* pin; const double* held_q; const unsigned char* plan_held; const double* v_set;
    const int* hvdc; const double* slack_w;
    const int* ds_slot; const int* ds_bus; const double* ds_p; const double* ds_q;
    const int* vr_slot; const int* vr_bus; const double* vr_vm;
};
struct CtlOut {
    unsigned char* pin; double* held_q; unsigned char* plan_held; double* v_set; int* hvdc; double* slack_w;
    int* ds_slot; int* ds_bus; double* ds_p; double* ds_q;
    int* vr_slot; int* vr_bus; double* vr_vm;
};
struct Widths { int pin, ctrl, grp, hvdc, sbus, vr, slack; };

// one block per listed slot, its threads over the entries (a thread per slot walked every union
// entry alone, strided across threads: ~1 ms a launch on a 7k-bus grid)
__global__ void translate_controls_kernel(const int* __restrict__ idx, const int* __restrict__ slots, int n_p,
                                          CtlIn in, Widths wp, CtlOut out, Widths wu,
                                          const int* __restrict__ pinmap, const int* __restrict__ bus_map,
                                          const int* __restrict__ slackmap)
{
    const int j = blockIdx.x;
    if (j >= n_p) return;
    const long long s = slots[j];
    const long long i = idx[j];
    const int t0 = threadIdx.x, nt = blockDim.x;
    if (out.pin != nullptr) {
        for (int k = t0; k < wu.pin; k += nt) out.pin[s * wu.pin + k] = 0;
        __syncthreads();   // the zeros before the snapshot's own pins
        for (int k = t0; k < wp.pin; k += nt) out.pin[s * wu.pin + pinmap[k]] = in.pin[s * wp.pin + k];
    }
    // a distributed-slack Newton's weights: the snapshot's participants on the union's, 0 elsewhere
    // (a participant of another grid, or a bus this one lacks: no share)
    if (out.slack_w != nullptr) {
        for (int k = t0; k < wu.slack; k += nt) out.slack_w[s * wu.slack + k] = 0.;
        __syncthreads();
        for (int k = t0; k < wp.slack; k += nt) out.slack_w[s * wu.slack + slackmap[k]] = in.slack_w[s * wp.slack + k];
    }
    if (out.held_q != nullptr)
        for (int k = t0; k < wu.ctrl; k += nt)
            out.held_q[s * wu.ctrl + k] = k < wp.ctrl ? in.held_q[s * wp.ctrl + k] : nan("");
    if (out.plan_held != nullptr)
        for (int k = t0; k < wu.ctrl; k += nt)
            out.plan_held[s * wu.ctrl + k] = k < wp.ctrl ? in.plan_held[s * wp.ctrl + k] : 0;
    if (out.v_set != nullptr)
        for (int k = t0; k < wu.grp; k += nt) out.v_set[s * wu.grp + k] = k < wp.grp ? in.v_set[s * wp.grp + k] : 0.;
    if (out.hvdc != nullptr)
        for (int k = t0; k < wu.hvdc; k += nt) out.hvdc[s * wu.hvdc + k] = k < wp.hvdc ? in.hvdc[s * wp.hvdc + k] : 0;
    for (int e = t0; e < wu.sbus; e += nt) {
        const long long o = i * wu.sbus + e;
        out.ds_slot[o] = static_cast<int>(s);
        if (e < wp.sbus) {
            const long long q = static_cast<long long>(j) * wp.sbus + e;
            const int b = in.ds_bus[q];
            out.ds_bus[o] = b >= 0 ? bus_map[b] : -1;
            out.ds_p[o] = in.ds_p[q];
            out.ds_q[o] = in.ds_q[q];
        } else {
            out.ds_bus[o] = -1; out.ds_p[o] = 0.; out.ds_q[o] = 0.;
        }
    }
    for (int e = t0; e < wu.vr; e += nt) {
        const long long o = i * wu.vr + e;
        out.vr_slot[o] = static_cast<int>(s);
        if (e < wp.vr) {
            const long long q = static_cast<long long>(j) * wp.vr + e;
            const int b = in.vr_bus[q];
            out.vr_bus[o] = b >= 0 ? bus_map[b] : -1;
            out.vr_vm[o] = in.vr_vm[q];
        } else {
            out.vr_bus[o] = -1; out.vr_vm[o] = 0.;
        }
    }
}

}  // namespace

struct OuterHookDevice {
    thrust::device_vector<int> wmap, pinmap, bus_map, slackmap;   // every snapshot's, end to end
    std::vector<long long> wmap_off, pinmap_off, bus_off, slackmap_off;
    thrust::device_vector<int> idx, sub, ints;
    thrust::device_vector<double> gather;
    // the controls a model writes, in its widths
    thrust::device_vector<unsigned char> pin, plan_held;
    thrust::device_vector<double> held_q, v_set, ds_p, ds_q, vr_vm, slack_w;
    thrust::device_vector<int> hvdc, ds_slot, ds_bus, vr_slot, vr_bus;
};

MultiGridOuterHook::MultiGridOuterHook(std::vector<std::shared_ptr<outer::OuterHook>> models,
                                       std::vector<std::vector<int>> solver_to_union, int n_union_bus,
                                       std::vector<int> pin_bus, std::vector<int> slack_bus)
    : models_(std::move(models)), to_union_(std::move(solver_to_union)), n_union_bus_(n_union_bus),
      d_(std::make_unique<OuterHookDevice>())
{
    const std::size_t P = models_.size();
    if (P == 0) refuse("no snapshot");
    if (to_union_.size() != P) refuse("one bus map per snapshot");
    for (std::size_t p = 0; p < P; ++p) {
        auto* dv = dynamic_cast<outer::DeviceOuterHook*>(models_[p].get());
        if (dv == nullptr) refuse("v1 runs the loops on the device (outer_loops_backend='device')");
        dev_.push_back(dv);
    }
    layout_.pin_bus = std::move(pin_bus);
    layout_.slack_bus = std::move(slack_bus);
    if (!std::is_sorted(layout_.pin_bus.begin(), layout_.pin_bus.end())) refuse("the switchable buses are not sorted");
    _refresh_layout();
}

// The union layout and the index maps from the models' own layouts and widths: at construction,
// and again whenever a model's tables change (a row moving a generator re-plans its ReactiveLimits
// loop: its watched buses, its Sbus block) -- the driver reads the layout when its run starts.
void MultiGridOuterHook::_refresh_layout()
{
    const std::size_t P = models_.size();
    n_watch_.clear(); n_ctrl_.clear(); n_grp_.clear(); n_hvdc_.clear(); n_pin_.clear(); n_slack_.clear();
    sbus_blk_.clear(); vr_blk_.clear();
    wmap_.clear(); pinmap_.clear(); slackmap_.clear();
    d_->wmap_off.clear(); d_->pinmap_off.clear(); d_->bus_off.clear(); d_->slackmap_off.clear();
    std::vector<int> watch, real;
    std::map<int, double> real_vn;   // union bus -> nominal voltage (kV)
    for (std::size_t p = 0; p < P; ++p) {
        outer::DeviceOuterHook* dv = dev_[p];
        const outer::Layout& L = models_[p]->layout();
        if (L.n_bc > 0 || L.n_sc > 0) refuse("snapshot " + std::to_string(p) + ": BranchControl / ShuntControl "
                                             "(PhaseControl, TransformerVoltageControl, ShuntVoltageControl) are not supported yet");
        if (L.slack_bus.empty() != layout_.slack_bus.empty())
            refuse("snapshot " + std::to_string(p) + ": distributed-slack (NROuterDist_*) and single-slack "
                   "(NROuter_*) inner Newtons mixed");
        if (L.min_realistic_v != models_[0]->layout().min_realistic_v || L.max_realistic_v != models_[0]->layout().max_realistic_v)
            refuse("snapshot " + std::to_string(p) + ": its unrealistic-voltage band differs from snapshot 0's");
        const std::vector<int>& u = to_union_[p];
        auto map = [&](int b) {
            if (b < 0 || static_cast<std::size_t>(b) >= u.size()) refuse("a bus out of its grid");
            return u[static_cast<std::size_t>(b)];
        };
        for (int b : L.watch_bus) watch.push_back(map(b));
        for (std::size_t k = 0; k < L.realistic_bus.size(); ++k) {
            const int ub = map(L.realistic_bus[k]);
            real.push_back(ub);
            if (k < L.realistic_vn_kv.size()) real_vn.emplace(ub, L.realistic_vn_kv[k]);   // the first grid's
        }
        n_watch_.push_back(static_cast<int>(L.watch_bus.size()));
        n_ctrl_.push_back(L.n_ctrl);
        n_grp_.push_back(L.n_grp);
        n_hvdc_.push_back(L.n_hvdc);
        n_pin_.push_back(static_cast<int>(L.pin_bus.size()));
        n_slack_.push_back(static_cast<int>(L.slack_bus.size()));
        sbus_blk_.push_back(dv->sbus_block());
        vr_blk_.push_back(dv->vm_reset_block());
    }
    auto sorted = [](std::vector<int> v) { std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); return v; };
    layout_.watch_bus = sorted(watch);
    layout_.realistic_bus = sorted(real);
    layout_.realistic_vn_kv.clear();
    for (int b : layout_.realistic_bus) {
        const auto it = real_vn.find(b);
        layout_.realistic_vn_kv.push_back(it != real_vn.end() ? it->second : 0.);
    }
    layout_.min_realistic_v = models_[0]->layout().min_realistic_v;
    layout_.max_realistic_v = models_[0]->layout().max_realistic_v;
    layout_.n_ctrl = *std::max_element(n_ctrl_.begin(), n_ctrl_.end());
    layout_.n_grp = *std::max_element(n_grp_.begin(), n_grp_.end());
    layout_.n_hvdc = *std::max_element(n_hvdc_.begin(), n_hvdc_.end());
    sbus_block_ = *std::max_element(sbus_blk_.begin(), sbus_blk_.end());
    vm_reset_block_ = *std::max_element(vr_blk_.begin(), vr_blk_.end());

    std::vector<int> wm, pm, bm, sm;
    for (std::size_t p = 0; p < P; ++p) {
        const outer::Layout& L = models_[p]->layout();
        const std::vector<int>& u = to_union_[p];
        std::vector<int> w, k, sk;
        for (int b : L.slack_bus) {
            const int ub = u.at(static_cast<std::size_t>(b));
            const auto it = std::find(layout_.slack_bus.begin(), layout_.slack_bus.end(), ub);
            if (it == layout_.slack_bus.end())
                refuse("snapshot " + std::to_string(p) + ": slack participant bus " + std::to_string(b) +
                       " is not one of the union system's");
            sk.push_back(static_cast<int>(it - layout_.slack_bus.begin()));
        }
        for (int b : L.watch_bus)
            w.push_back(static_cast<int>(std::lower_bound(layout_.watch_bus.begin(), layout_.watch_bus.end(),
                                                          u[static_cast<std::size_t>(b)]) - layout_.watch_bus.begin()));
        for (int b : L.pin_bus) {
            const int ub = u[static_cast<std::size_t>(b)];
            const auto it = std::lower_bound(layout_.pin_bus.begin(), layout_.pin_bus.end(), ub);
            if (it == layout_.pin_bus.end() || *it != ub)
                refuse("snapshot " + std::to_string(p) + ": switchable bus " + std::to_string(b) +
                       " is not one of the union system's");
            k.push_back(static_cast<int>(it - layout_.pin_bus.begin()));
        }
        d_->wmap_off.push_back(static_cast<long long>(wm.size()));
        d_->pinmap_off.push_back(static_cast<long long>(pm.size()));
        d_->bus_off.push_back(static_cast<long long>(bm.size()));
        d_->slackmap_off.push_back(static_cast<long long>(sm.size()));
        wm.insert(wm.end(), w.begin(), w.end());
        pm.insert(pm.end(), k.begin(), k.end());
        bm.insert(bm.end(), u.begin(), u.end());
        sm.insert(sm.end(), sk.begin(), sk.end());
        wmap_.push_back(std::move(w));
        pinmap_.push_back(std::move(k));
        slackmap_.push_back(std::move(sk));
    }
    upload(d_->wmap, wm);
    upload(d_->pinmap, pm);
    upload(d_->bus_map, bm);
    upload(d_->slackmap, sm);
}

MultiGridOuterHook::~MultiGridOuterHook() = default;

int MultiGridOuterHook::stride_of(std::size_t p) const { return 6 * n_watch_[p] + n_ctrl_[p] + 2; }

void MultiGridOuterHook::set_rows(const std::vector<int>& rows_of_snap)
{
    if (rows_of_snap.size() != models_.size()) refuse("one row count per snapshot");
    row0_.assign(1, 0);
    for (int n : rows_of_snap) row0_.push_back(row0_.back() + n);
    n_rows_ = row0_.back();
}

std::pair<int, int> MultiGridOuterHook::local(int row) const
{
    if (row < 0 || row >= n_rows_) throw std::out_of_range("multi-grid outer loops: row " + std::to_string(row));
    const int p = static_cast<int>(std::upper_bound(row0_.begin(), row0_.end(), row) - row0_.begin()) - 1;
    return {p, row - row0_[static_cast<std::size_t>(p)]};
}

void MultiGridOuterHook::set_snapshot_overrides(std::size_t p, outer::RowOverrides overrides)
{
    models_.at(p)->set_row_overrides(std::move(overrides));
    _refresh_layout();   // its tables may have changed (moved generators)
}

void MultiGridOuterHook::set_keep_adjoint(bool keep)
{
    if (keep) refuse("gradients (keep_final_jacobian) are not supported yet");
    for (auto& m : models_) m->set_keep_adjoint(false);
}

void MultiGridOuterHook::begin(int n_slots, int n_rows)
{
    if (row0_.empty() || n_rows != n_rows_) refuse("set_rows() first, with the batch's rows");
    S_ = n_slots;
    slot_snap_.assign(static_cast<std::size_t>(n_slots), -1);
    for (std::size_t p = 0; p < models_.size(); ++p)
        models_[p]->begin(n_slots, row0_[p + 1] - row0_[p]);
    // the controls a model writes, its widths at most the union's (pins: its own count)
    const std::size_t S = static_cast<std::size_t>(std::max(n_slots, 1));
    const int np = std::max(1, *std::max_element(n_pin_.begin(), n_pin_.end()));
    d_->pin.resize(S * static_cast<std::size_t>(np));
    d_->held_q.resize(S * static_cast<std::size_t>(std::max(layout_.n_ctrl, 1)));
    d_->plan_held.resize(S * static_cast<std::size_t>(std::max(layout_.n_ctrl, 1)));
    d_->v_set.resize(S * static_cast<std::size_t>(std::max(layout_.n_grp, 1)));
    d_->hvdc.resize(S * static_cast<std::size_t>(std::max(layout_.n_hvdc, 1)));
    d_->slack_w.resize(S * static_cast<std::size_t>(std::max(1, *std::max_element(n_slack_.begin(), n_slack_.end()))));
}

void MultiGridOuterHook::load(int, int) { refuse("the per-slot (host model) path is not used with device models"); }
const outer::SlotControls& MultiGridOuterHook::controls(int) const
{
    refuse("the per-slot (host model) path is not used with device models");
}
void MultiGridOuterHook::move(int, int) { refuse("the per-slot (host model) path is not used with device models"); }
void MultiGridOuterHook::clear_vm_reset(int) { refuse("the per-slot (host model) path is not used with device models"); }
outer::Next MultiGridOuterHook::on_solved(int, bool, int, int, const outer::SlotData*, int&)
{
    refuse("the per-slot (host model) path is not used with device models");
}

void MultiGridOuterHook::row_trafo_blocks(int row, std::vector<int>& trafo, std::vector<double>& block) const
{
    const auto [p, r] = local(row);
    models_[static_cast<std::size_t>(p)]->row_trafo_blocks(r, trafo, block);
}

const outer::RowResult& MultiGridOuterHook::row_result(int row) const
{
    const auto [p, r] = local(row);
    return models_[static_cast<std::size_t>(p)]->row_result(r);
}

void MultiGridOuterHook::set_row_targets(int n_rows, std::vector<double> gen_p, std::vector<double> storage_p)
{
    if (!gen_p.empty() || !storage_p.empty()) refuse("per-row targets are not supported yet");
    if (n_rows != n_rows_) refuse("set_row_targets: not the batch's rows");
    for (std::size_t p = 0; p < models_.size(); ++p) models_[p]->set_row_targets(row0_[p + 1] - row0_[p], {}, {});
}

void MultiGridOuterHook::set_row_overrides(outer::RowOverrides)
{
    refuse("set_row_overrides: give each snapshot its own (set_snapshot_overrides)");
}

void MultiGridOuterHook::keep_row_points(bool keep)
{
    for (auto& m : models_) m->keep_row_points(keep);
}

// the batch's rows resuming from other rows' points (a strategy from its contingency's): each
// snapshot's model gets its own rows, in its own numbering (a point is a row of the same snapshot)
void MultiGridOuterHook::set_row_resume(std::vector<int> point_of_row)
{
    if (point_of_row.empty()) {
        for (auto& m : models_) m->set_row_resume({});
        return;
    }
    if (row0_.empty() || point_of_row.size() != static_cast<std::size_t>(n_rows_))
        refuse("set_row_resume: set_rows() first, one entry per row of the batch");
    for (std::size_t p = 0; p < models_.size(); ++p) {
        const int r0 = row0_[p], n = row0_[p + 1] - r0;
        std::vector<int> own(static_cast<std::size_t>(n), -1);
        for (int r = 0; r < n; ++r) {
            const int k = point_of_row[static_cast<std::size_t>(r0 + r)];
            if (k < 0) continue;
            const auto [q, kl] = local(k);
            if (q != static_cast<int>(p))
                refuse("set_row_resume: row " + std::to_string(r0 + r) + " resumes from row " + std::to_string(k)
                       + ", of another snapshot");
            own[static_cast<std::size_t>(r)] = kl;
        }
        models_[p]->set_row_resume(std::move(own));
    }
}

void MultiGridOuterHook::set_diagnostics(const DiagnosticsConfig& diag)
{
    for (auto& m : models_) m->set_diagnostics(diag);
}

void MultiGridOuterHook::take_diagnostics(std::vector<DiagnosticEntry>& out)
{
    for (auto& m : models_) m->take_diagnostics(out);
}

void MultiGridOuterHook::set_stream(void* stream)
{
    stream_ = stream;
    for (auto* d : dev_) d->set_stream(stream);
}

void MultiGridOuterHook::load_rows(const std::vector<int>& slots, const std::vector<int>& rows)
{
    if (slots.size() != rows.size()) refuse("load_rows: one row per slot");
    const std::size_t P = models_.size();
    std::vector<std::vector<int>> sl(P), rl(P);
    for (std::size_t i = 0; i < slots.size(); ++i) {
        // row -1: a free slot loaded with the base case (snapshot 0's, as the snapshot slots load it)
        const auto [p, r] = rows[i] < 0 ? std::pair<int, int>{0, -1} : local(rows[i]);
        sl[static_cast<std::size_t>(p)].push_back(slots[i]);
        rl[static_cast<std::size_t>(p)].push_back(r);
        slot_snap_.at(static_cast<std::size_t>(slots[i])) = p;
    }
    for (std::size_t p = 0; p < P; ++p)
        if (!sl[p].empty()) dev_[p]->load_rows(sl[p], rl[p]);
}

long long MultiGridOuterHook::n_host_loads() const
{
    long long n = 0;
    for (auto* d : dev_) n += d->n_host_loads();
    return n;
}

std::vector<int> MultiGridOuterHook::download_slots(int n, const int* d_slots) const
{
    std::vector<int> h(static_cast<std::size_t>(n));
    if (n == 0) return h;
    auto cs = static_cast<cudaStream_t>(stream_);
    check_cuda(cudaMemcpyAsync(h.data(), d_slots, h.size() * sizeof(int), cudaMemcpyDeviceToHost, cs), "slot list");
    check_cuda(cudaStreamSynchronize(cs), "slot list");
    return h;
}

void MultiGridOuterHook::decide(int n, const int* d_slots, const int* d_conv, const int* d_nr, const int* d_inner,
                                const int* d_grow, const double* d_gather, int stride, int* d_next, int* d_status,
                                void* stream)
{
    const std::size_t P = models_.size();
    const int stride_u = 6 * static_cast<int>(layout_.watch_bus.size()) + layout_.n_ctrl + 2;
    if (stride != stride_u) refuse("decide: the gathered rows' width is not the union layout's");
    stream_ = stream;
    auto cs = static_cast<cudaStream_t>(stream);
    const std::vector<int> h = download_slots(n, d_slots);
    last_idx_.assign(P, {});
    for (int i = 0; i < n; ++i) {
        const int p = slot_snap_.at(static_cast<std::size_t>(h[static_cast<std::size_t>(i)]));
        if (p < 0) refuse("decide: a slot holds no row");
        last_idx_[static_cast<std::size_t>(p)].push_back(i);
    }
    // the lists end to end; each snapshot's sub-lists (7 x n ints) and translated rows in its region
    std::vector<int> all;
    std::vector<long long> off(P, 0);
    last_region_.assign(P, 0);
    long long g_size = 0;
    for (std::size_t p = 0; p < P; ++p) {
        off[p] = static_cast<long long>(all.size());
        all.insert(all.end(), last_idx_[p].begin(), last_idx_[p].end());
        last_region_[p] = g_size;
        g_size += static_cast<long long>(last_idx_[p].size()) * stride_of(p);
    }
    upload(d_->idx, all);
    grow(d_->sub, static_cast<std::size_t>(7) * static_cast<std::size_t>(std::max(n, 1)));
    grow(d_->gather, static_cast<std::size_t>(std::max<long long>(g_size, 1)));
    const int nw_u = static_cast<int>(layout_.watch_bus.size());
    for (std::size_t p = 0; p < P; ++p) {
        const int n_p = static_cast<int>(last_idx_[p].size());
        if (n_p == 0) continue;
        const int* idx = raw(d_->idx) + off[p];
        int* sub = raw(d_->sub);
        int* sl = sub + 0 * n + off[p];
        int* cv = sub + 1 * n + off[p];
        int* nr = sub + 2 * n + off[p];
        int* in = sub + 3 * n + off[p];
        int* gr = sub + 4 * n + off[p];
        int* nx = sub + 5 * n + off[p];
        int* st = sub + 6 * n + off[p];
        split_kernel<<<blocks(n_p), BS, 0, cs>>>(idx, n_p, d_slots, d_conv, d_nr, d_inner, d_grow, sl, cv, nr, in, gr);
        double* region = raw(d_->gather) + last_region_[p];
        const long long per = static_cast<long long>(n_watch_[p] + n_ctrl_[p] + 2);
        translate_gather_kernel<<<blocks(n_p * per), BS, 0, cs>>>(
            idx, d_grow, n_p, d_gather, stride_u, nw_u, layout_.n_ctrl, region, stride_of(p), n_watch_[p],
            n_ctrl_[p], raw(d_->wmap) + d_->wmap_off[p]);
        check_cuda(cudaGetLastError(), "decide: split");
        dev_[p]->decide(n_p, sl, cv, nr, in, gr, region, stride_of(p), nx, st, stream);
        merge_kernel<<<blocks(n_p), BS, 0, cs>>>(idx, n_p, nx, st, d_next, d_status);
        check_cuda(cudaGetLastError(), "decide: merge");
    }
}

void MultiGridOuterHook::export_points(int n, const int* h_slots, const int* h_rows, const int* h_next,
                                       const int* h_status, const int* h_grow, const double*, int)
{
    // the list decide() just split: its translated rows are still in their regions
    std::size_t total = 0;
    for (const auto& v : last_idx_) total += v.size();
    if (total != static_cast<std::size_t>(n)) refuse("export_points: not the list decide() was given");
    for (std::size_t p = 0; p < models_.size(); ++p) {
        const std::vector<int>& idx = last_idx_[p];
        if (idx.empty()) continue;
        std::vector<int> sl, rl, nx, st, gr;
        for (std::size_t j = 0; j < idx.size(); ++j) {
            const int i = idx[j];
            if (slot_snap_.at(static_cast<std::size_t>(h_slots[i])) != static_cast<int>(p))
                refuse("export_points: a slot changed snapshot since decide()");
            sl.push_back(h_slots[i]);
            rl.push_back(h_rows[i] < 0 ? -1 : local(h_rows[i]).second);
            nx.push_back(h_next[i]);
            st.push_back(h_status[i]);
            gr.push_back(h_grow[i] >= 0 ? static_cast<int>(j) : -1);
        }
        dev_[p]->export_points(static_cast<int>(idx.size()), sl.data(), rl.data(), nx.data(), st.data(), gr.data(),
                               raw(d_->gather) + last_region_[p], stride_of(p));
    }
}

void MultiGridOuterHook::move_slots(int n, const int*, const int*, const int* h_from, const int* h_to)
{
    const std::size_t P = models_.size();
    std::vector<std::vector<int>> fr(P), to(P);
    for (int i = 0; i < n; ++i) {
        const int p = slot_snap_.at(static_cast<std::size_t>(h_from[i]));
        if (p < 0) refuse("move_slots: a slot holds no row");
        fr[static_cast<std::size_t>(p)].push_back(h_from[i]);
        to[static_cast<std::size_t>(p)].push_back(h_to[i]);
    }
    std::vector<int> all;
    std::vector<long long> off(P);
    for (std::size_t p = 0; p < P; ++p) {
        off[p] = static_cast<long long>(all.size());
        all.insert(all.end(), fr[p].begin(), fr[p].end());
        all.insert(all.end(), to[p].begin(), to[p].end());
    }
    // the previous moves were read by the stream already (cudaMemcpy waits for the blocking streams)
    upload(d_->ints, all);
    for (std::size_t p = 0; p < P; ++p) {
        const int n_p = static_cast<int>(fr[p].size());
        if (n_p == 0) continue;
        const int* d = raw(d_->ints) + off[p];
        dev_[p]->move_slots(n_p, d, d + n_p, fr[p].data(), to[p].data());
    }
    // the two sets are disjoint: every destination takes its source's snapshot
    std::vector<int> moved(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) moved[static_cast<std::size_t>(i)] = slot_snap_[static_cast<std::size_t>(h_from[i])];
    for (int i = 0; i < n; ++i) slot_snap_[static_cast<std::size_t>(h_from[i])] = -1;
    for (int i = 0; i < n; ++i) slot_snap_[static_cast<std::size_t>(h_to[i])] = moved[static_cast<std::size_t>(i)];
}

void MultiGridOuterHook::write_controls(int n, const int*, const int* h, const ControlTargets& t, void* stream)
{
    if (t.sc_set != nullptr || t.bc_out != nullptr)
        refuse("write_controls: ShuntControl / BranchControl are not supported yet");
    if ((t.slack_w != nullptr) != !layout_.slack_bus.empty())
        refuse("write_controls: the driver's slack weights are not the union layout's");
    const std::size_t P = models_.size();
    stream_ = stream;
    auto cs = static_cast<cudaStream_t>(stream);
    // the driver's host list: no download, nothing here waits for the stream (the round's Newton
    // kernels are still running when the controls are written)
    std::vector<std::vector<int>> idx(P), sl(P);
    for (int i = 0; i < n; ++i) {
        const int s = h[i];
        const int p = slot_snap_.at(static_cast<std::size_t>(s));
        if (p < 0) refuse("write_controls: a slot holds no row");
        idx[static_cast<std::size_t>(p)].push_back(i);
        sl[static_cast<std::size_t>(p)].push_back(s);
    }
    std::vector<int> all;
    std::vector<long long> off(P);
    for (std::size_t p = 0; p < P; ++p) {
        off[p] = static_cast<long long>(all.size());
        all.insert(all.end(), idx[p].begin(), idx[p].end());
        all.insert(all.end(), sl[p].begin(), sl[p].end());
    }
    // stream-ordered (a pageable copy, staged before it returns): the previous call's kernels read
    // d_->ints before this copy lands
    upload_h2d_grow(d_->ints, all.data(), all.size(), cs);
    const std::size_t nb = static_cast<std::size_t>(std::max(n, 1)) * static_cast<std::size_t>(std::max(sbus_block_, 1));
    const std::size_t nv = static_cast<std::size_t>(std::max(n, 1)) * static_cast<std::size_t>(std::max(vm_reset_block_, 1));
    grow(d_->ds_slot, nb); grow(d_->ds_bus, nb); grow(d_->ds_p, nb); grow(d_->ds_q, nb);
    grow(d_->vr_slot, nv); grow(d_->vr_bus, nv); grow(d_->vr_vm, nv);
    const Widths wu{static_cast<int>(layout_.pin_bus.size()), layout_.n_ctrl, layout_.n_grp, layout_.n_hvdc,
                    sbus_block_, vm_reset_block_, static_cast<int>(layout_.slack_bus.size())};
    CtlOut out{t.pin, t.held_q, t.plan_held, t.v_set, t.hvdc, t.slack_w, t.ds_slot, t.ds_bus, t.ds_p, t.ds_q,
               t.vr_slot, t.vr_bus, t.vr_vm};
    for (std::size_t p = 0; p < P; ++p) {
        const int n_p = static_cast<int>(idx[p].size());
        if (n_p == 0) continue;
        const int* d_idx = raw(d_->ints) + off[p];
        const int* d_sl = d_idx + n_p;
        ControlTargets tp;
        tp.pin = raw(d_->pin);
        tp.held_q = raw(d_->held_q);
        tp.plan_held = raw(d_->plan_held);
        tp.v_set = raw(d_->v_set);
        tp.hvdc = raw(d_->hvdc);
        tp.slack_w = t.slack_w != nullptr ? raw(d_->slack_w) : nullptr;
        tp.ds_slot = raw(d_->ds_slot); tp.ds_bus = raw(d_->ds_bus); tp.ds_p = raw(d_->ds_p); tp.ds_q = raw(d_->ds_q);
        tp.vr_slot = raw(d_->vr_slot); tp.vr_bus = raw(d_->vr_bus); tp.vr_vm = raw(d_->vr_vm);
        dev_[p]->write_controls(n_p, d_sl, sl[p].data(), tp, stream);
        const Widths wp{n_pin_[p], n_ctrl_[p], n_grp_[p], n_hvdc_[p], sbus_blk_[p], vr_blk_[p], n_slack_[p]};
        const CtlIn in{tp.pin, tp.held_q, tp.plan_held, tp.v_set, tp.hvdc, tp.slack_w, tp.ds_slot, tp.ds_bus, tp.ds_p, tp.ds_q,
                       tp.vr_slot, tp.vr_bus, tp.vr_vm};
        translate_controls_kernel<<<n_p, BS, 0, cs>>>(d_idx, d_sl, n_p, in, wp, out, wu,
                                                               raw(d_->pinmap) + d_->pinmap_off[p],
                                                               raw(d_->bus_map) + d_->bus_off[p],
                                                               raw(d_->slackmap) + d_->slackmap_off[p]);
        check_cuda(cudaGetLastError(), "write_controls: translate");
    }
}

}  // namespace multi_grid
