// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// =============================================================================
// multi_grid/multi_grid_outer_hook.hpp -- the outer loops of a multi-grid batch
// (docs/dev_notes/multi_network_plan.md, § 3.5 and step 4).
//
// One device outer model per snapshot (outer_loops_backend='device', each built
// from its own grid as a single-grid contingency analysis builds it, unchanged)
// behind one hook the driver talks to. Its Layout is the union's: the switchable
// buses of the driver's ledger, every snapshot's watched and realistic buses on
// the union numbering, the largest controller / group / hvdc counts (each
// snapshot in its own ledger order, as the per-snapshot tables of
// AcPfNrState::adopt_snapshot_features). Every call is split by the snapshot of
// its slots; the gathered rows go to each model in its own layout and the
// controls it writes come back in the union's (index maps built here).
//
// v1: the device backend only, no BranchControl / ShuntControl, no adjoint. A
// strategy resumes from its contingency's point (keep_row_points / set_row_resume,
// split by snapshot: each model keeps and resumes its own rows).
// CUDA-free header: the class is defined in the .cu.
// =============================================================================
#ifndef GPUSIM2GRID_MULTI_GRID_OUTER_HOOK_HPP
#define GPUSIM2GRID_MULTI_GRID_OUTER_HOOK_HPP

#include <memory>
#include <vector>

#include "../outer/outer_hook.hpp"
#include "../outer/device_outer_model.hpp"

namespace multi_grid {

struct OuterHookDevice;   // device buffers, in the .cu

class MultiGridOuterHook final : public outer::OuterHook, public outer::DeviceOuterHook {
public:
    // models[p]: snapshot p's device model (also a DeviceOuterHook); solver_to_union[p] its buses
    // on the union; pin_bus: the driver's switchable buses (its ledger's, union numbering, sorted);
    // slack_bus: around a distributed-slack Newton (NROuterDist_*), the driver base state's buses of
    // the slack_absorbed column in its order (union numbering; every grid's participants), empty
    // with a single-slack Newton
    MultiGridOuterHook(std::vector<std::shared_ptr<outer::OuterHook>> models,
                       std::vector<std::vector<int>> solver_to_union, int n_union_bus,
                       std::vector<int> pin_bus, std::vector<int> slack_bus = {});
    ~MultiGridOuterHook() override;
    MultiGridOuterHook(const MultiGridOuterHook&) = delete;
    MultiGridOuterHook& operator=(const MultiGridOuterHook&) = delete;

    // the rows, snapshot by snapshot: rows_of_snap[p] of them for snapshot p. Before begin().
    void set_rows(const std::vector<int>& rows_of_snap);
    // snapshot p's row inputs, its own numbering and row ids (OuterHook::set_row_overrides)
    void set_snapshot_overrides(std::size_t p, outer::RowOverrides overrides);
    std::size_t n_snapshots() const { return models_.size(); }

    // ---- OuterHook
    const outer::Layout& layout() const override { return layout_; }
    void set_keep_adjoint(bool keep) override;
    void begin(int n_slots, int n_rows) override;
    void load(int slot, int row) override;
    const outer::SlotControls& controls(int slot) const override;
    void move(int from, int to) override;
    void clear_vm_reset(int slot) override;
    void row_trafo_blocks(int row, std::vector<int>& trafo, std::vector<double>& block) const override;
    outer::Next on_solved(int slot, bool converged, int nr_iter, int inner_status, const outer::SlotData* data,
                          int& row_status) override;
    const outer::RowResult& row_result(int row) const override;
    int n_rows() const override { return n_rows_; }
    void set_row_targets(int n_rows, std::vector<double> gen_p, std::vector<double> storage_p) override;
    void set_row_overrides(outer::RowOverrides overrides) override;
    void keep_row_points(bool keep) override;
    void set_row_resume(std::vector<int> point_of_row) override;
    void set_diagnostics(const DiagnosticsConfig& diag) override;
    void take_diagnostics(std::vector<DiagnosticEntry>& out) override;

    // ---- DeviceOuterHook
    void set_stream(void* stream) override;
    void load_rows(const std::vector<int>& slots, const std::vector<int>& rows) override;
    long long n_host_loads() const override;
    void decide(int n, const int* d_slots, const int* d_conv, const int* d_nr, const int* d_inner,
                const int* d_grow, const double* d_gather, int stride, int* d_next, int* d_status,
                void* stream) override;
    void move_slots(int n, const int* d_from, const int* d_to, const int* h_from, const int* h_to) override;
    void export_points(int n, const int* h_slots, const int* h_rows, const int* h_next, const int* h_status,
                       const int* h_grow, const double* d_gather, int stride) override;
    int sbus_block() const override { return sbus_block_; }
    int vm_reset_block() const override { return vm_reset_block_; }
    void write_controls(int n, const int* d_slots, const int* h_slots, const ControlTargets& t, void* stream) override;

private:
    void _refresh_layout();
    // a row of the batch: its snapshot and its row in that snapshot
    std::pair<int, int> local(int row) const;
    int stride_of(std::size_t p) const;
    std::vector<int> download_slots(int n, const int* d_slots) const;

    std::vector<std::shared_ptr<outer::OuterHook>> models_;
    std::vector<outer::DeviceOuterHook*> dev_;
    std::vector<std::vector<int>> to_union_;
    int n_union_bus_ = 0;
    outer::Layout layout_;
    // per snapshot: its widths, its watched buses' and pins' positions in the union's
    std::vector<int> n_watch_, n_ctrl_, n_grp_, n_hvdc_, n_pin_, n_slack_, sbus_blk_, vr_blk_;
    std::vector<std::vector<int>> wmap_, pinmap_, slackmap_;
    int sbus_block_ = 0, vm_reset_block_ = 0;
    std::vector<int> row0_;            // first row of each snapshot (and the total at the end)
    int n_rows_ = 0;
    int S_ = 0;
    std::vector<int> slot_snap_;       // the snapshot each slot holds a row of, -1 none
    void* stream_ = nullptr;
    // the last decide()'s split, reused by export_points (the driver passes the same list)
    std::vector<std::vector<int>> last_idx_;
    std::vector<long long> last_region_;   // offset of each snapshot's translated rows
    std::unique_ptr<OuterHookDevice> d_;
};

}  // namespace multi_grid

#endif  // GPUSIM2GRID_MULTI_GRID_OUTER_HOOK_HPP
