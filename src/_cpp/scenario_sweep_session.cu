// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// =============================================================================
// scenario_sweep_session.cu
// =============================================================================

#include "gen_contingency_rows.hpp"
#include "scenario_sweep_session.hpp"
#include "contingency/physical_checks_impl.cuh"
#include "acpf_nr_state.cuh"
#include "contingency/batch_pf_driver.cuh"
#include "contingency/batch_sources/scenario_sweep_batch.cuh"
#include "contingency/gen_v_override.hpp"   // GenVOverride, build_gen_v_override
#include <limits>
#include "acpf_nr_kernels.cuh"   // compute_branch_flows_kernel, zero_branch_flows_kernel
#include "contingency/own_branch_flows.cuh"   // override_own_branch_flows
#include "cu_complex_utils.h"
#include "cuda_utils.h"          // ms_since
#include "ledger_data.hpp"       // LedgerData (mask_cfg_ controller-bus setup)
#include "ledger_extend.hpp"     // add_switchable_vm_buses
#include "mask_config_builder.cuh"   // build_mask_config

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static constexpr int SESSION_BS = 256;

// =============================================================================
// ScenarioSweepDeviceData — the session's canonical ORIGINAL-row-order device
// inputs. Both input paths end here: numpy (set_injections / set_gen_v: host
// build then one H→D upload at run()) and device tensors (set_injections_
// device / set_gen_v_device: one D2D copy). The batch source then gathers
// rows into active-slot order on the device (ScenarioSweepBatch::
// set_sbus_from_orig / set_gen_v_from_orig), so no host permutation is ever
// done and a torch-resident input never touches the host.
// =============================================================================
struct ScenarioSweepDeviceData {
    thrust::device_vector<cudaComplexType> d_Sbus_orig;    // n_scenarios × n_bus, per-unit
    thrust::device_vector<cudaComplexType> d_V_init_orig;  // n_scenarios × n_bus (set_v_init_from_ptr)
    thrust::device_vector<cuda_real_type>  d_gen_v_orig;   // n_scenarios × n_gen (device path only)
    int              gen_v_n_gen = 0;
    // (n_scenarios × n_gen) uint8 copy of gen_off_ (ORIGINAL row order), read
    // by check_bus_q_violations_kernel (compute_physical_violations with generator
    // contingencies). Session-owned: the driver only keeps the pointer.
    thrust::device_vector<unsigned char>   d_gen_off;
    int              gen_off_n_gen = 0;
    std::vector<int> gv_active_cols;   // driven generator columns (device path)
    std::vector<int> gv_active_bus;    // ... and the AC-solver bus each regulates
    std::vector<int> gv_active_group;  // ... and the VoltageControl group it drives (-1: none)
};

// =============================================================================
// Destructor — defined here where AcPfNrState / BatchPfDriver<ScenarioSweepBatch>
// are complete types, enabling unique_ptr to call delete correctly.
// =============================================================================
ScenarioSweepSession::~ScenarioSweepSession() = default;

void ScenarioSweepSession::_wait_producer(std::uintptr_t producer_stream, void* cs)
{
    if (producer_stream == 0) return;
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess)
        throw std::runtime_error("ScenarioSweepSession: cudaEventCreate failed");
    cudaError_t e1 = cudaEventRecord(ev, reinterpret_cast<cudaStream_t>(producer_stream));
    cudaError_t e2 = cudaStreamWaitEvent(static_cast<cudaStream_t>(cs), ev, 0);
    cudaEventDestroy(ev);
    if (e1 != cudaSuccess || e2 != cudaSuccess)
        throw std::runtime_error(
            "ScenarioSweepSession: could not synchronize with the producer stream ("
            + std::string(cudaGetErrorString(e1 != cudaSuccess ? e1 : e2)) + ")");
}

ScenarioSweepDriverConfig ScenarioSweepSession::_current_config() const
{
    ScenarioSweepDriverConfig c;
    c.n_scenarios                = n_scenarios_;
    c.batch_size                 = batch_size_;
    c.refactor_period            = refactor_period_;
    c.strategy                   = strategy_type_;
    c.reordering_alg             = reordering_alg_;
    c.linear_solver              = linear_solver_;
    c.own_lu                     = own_lu_config_;
    c.diagnostics                = diagnostics_config_;
    c.matching_alg               = matching_alg_;
    c.pivot_epsilon_alg          = pivot_epsilon_alg_;
    c.ir_n_steps                 = ir_n_steps_;
    c.scaling_max_voltage_change = scaling_max_voltage_change_;
    c.max_dVa                    = max_dVa_;
    c.max_dVm                    = max_dVm_;
    c.mask_mode                  = handle_disconnected_grid_;
    c.fixed_batch_capacity       = fixed_batch_capacity_;
    c.base_state_generation      = base_state_generation_;
    c.scheduling                 = scheduling_;
    return c;
}

// =============================================================================
// Constructor — base-case NR to convergence.
// =============================================================================
ScenarioSweepSession::ScenarioSweepSession(
    const Eigen::SparseMatrix<eigen_cplx_type>& Ybus,
    Eigen::Ref<const CplxVect>                  Vinit,
    Eigen::Ref<const CplxVect>                  Sbus,
    Eigen::Ref<const Eigen::VectorXi>           slack_ids,
    Eigen::Ref<const RealVect>                  slack_weights,
    Eigen::Ref<const Eigen::VectorXi>           pv,
    Eigen::Ref<const Eigen::VectorXi>           pq,
    int    batch_size,
    int    nb_iter,
    int    max_iter_base,
    double tol_base,
    int    device,
    const LedgerData* ledger,
    bool   presolved_v,
    ReorderingAlg reordering_alg,
    MatchingAlg matching_alg,
    PivotEpsilonAlg pivot_epsilon_alg,
    int ir_n_steps,
    bool   debug_base_case,
    bool   scaling_max_voltage_change,
    double max_dVa,
    double max_dVm)
    : Ybus_rm_(Ybus)
    , batch_size_(batch_size)
    , nb_iter_(nb_iter)
    , reordering_alg_(reordering_alg)
    , matching_alg_(matching_alg)
    , pivot_epsilon_alg_(pivot_epsilon_alg)
    , ir_n_steps_(ir_n_steps)
    , scaling_max_voltage_change_(scaling_max_voltage_change)
    , max_dVa_(max_dVa)
    , max_dVm_(max_dVm)
    , Ybus_cm_(Ybus)
    , Vinit_(Vinit)
    , Sbus_(Sbus)
    , slack_ids_(slack_ids)
    , pv_(pv)
    , pq_(pq)
    , max_iter_base_(max_iter_base)
    , tol_base_(tol_base)
    , device_(device)
    , presolved_v_(presolved_v)
    , debug_base_case_(debug_base_case)
{
    (void)slack_weights;
    if (ledger != nullptr) base_ledger_ = std::make_unique<LedgerData>(*ledger);
    grid_ref_bus_ = base_ledger_ ? ledger_reference_bus(*base_ledger_) : -1;
    ref_bus_      = grid_ref_bus_;
    dev_ = std::make_unique<ScenarioSweepDeviceData>();

    _build_base_state(std::vector<int>{});

    // Bus maps for set_gen_v() (see build_gen_v_bus_maps): the Vm-fixed buses
    // (pv ∪ slack without a Vm unknown in the un-extended ledger -- a
    // switchable bus reserved later keeps its reseed, it is only the NR start
    // value on a row that releases it) and the VoltageControl group
    // regulating each bus, whose per-row v_set a gen_v column drives.
    build_gen_v_bus_maps(base_state_->n_bus, pv, slack_ids,
                         base_state_->h_vm_col_of_bus,
                         base_ledger_ ? base_ledger_->vc_reg_bus : std::vector<int>{},
                         h_is_vm_fixed_bus_, h_vc_group_of_bus_);
    // The outer loops' ledger gives the switchable buses a Vm column, pinned while PV:
    // their |V| is still the set-point a gen_v column re-seeds
    if (base_ledger_ && base_ledger_->outer_loops)
        for (int b : base_ledger_->switchable_vm_buses)
            if (b >= 0 && b < static_cast<int>(h_is_vm_fixed_bus_.size()))
                h_is_vm_fixed_bus_[static_cast<size_t>(b)] = 1;
}

// =============================================================================
// _build_base_state — base-case NR on the (possibly extended) ledger.
// =============================================================================
void ScenarioSweepSession::_build_base_state(const std::vector<int>& switchable_buses)
{
    // solver_ references *base_state_: drop it first. Its d_V_results /
    // DLPack views (and any lazily built adjoint) die with it; the next run()
    // is a cold one (the generation counter is part of the driver config).
    solver_.reset();
    has_violations_result_ = false;
    ++base_state_generation_;

    const LedgerData* ledger_ptr = nullptr;
    LedgerData ext;
    if (base_ledger_) {
        ext = *base_ledger_;
        if (ref_bus_ >= 0 && ref_bus_ != grid_ref_bus_)
            move_reference(ext, ref_bus_, Ybus_rm_);
        if (!switchable_buses.empty())
            add_switchable_vm_buses(ext, switchable_buses, Ybus_rm_);
        if (reserved_vc_trip_) reserve_tripped_controller_slots(ext);
        ledger_ptr = &ext;
    }

    auto t_base_start = std::chrono::steady_clock::now();
    base_state_ = std::make_unique<AcPfNrState>(
        Ybus_cm_, Vinit_, Sbus_, pv_, pq_,
        max_iter_base_,
        static_cast<eigen_real_type>(tol_base_),
        device_, ledger_ptr, presolved_v_,
        /*diag_stop_before_state_correction=*/false,
        reordering_alg_, matching_alg_, pivot_epsilon_alg_, ir_n_steps_,
        debug_base_case_, /*base_case_only=*/true,
        scaling_max_voltage_change_, max_dVa_, max_dVm_);
    t_base_case_ms_ = ms_since(t_base_start);

    // handle_disconnected_grid mask configuration (per-bus identity-row
    // metadata + angle reference + VC group topology / row positions); its
    // row_info also drives the per-row PV pins of generator contingencies, so
    // it is rebuilt with the base state. Shared builder with
    // ContingencyAnalysisSession.
    mask_cfg_ = build_mask_config(*base_state_, ledger_ptr);
    reserved_buses_ = base_state_->h_switchable_buses;
}

// =============================================================================
// set_gen_contingency_data / set_contingency_gens
// =============================================================================
void ScenarioSweepSession::set_gen_contingency_data(const GenContingencyData& data)
{
    gen_data_     = data;
    has_gen_data_ = (data.n_gen > 0);
}

void ScenarioSweepSession::set_contingency_gens(Eigen::Ref<const BoolMat> mask)
{
    if (!has_gen_data_)
        throw std::runtime_error(
            "ScenarioSweepSession::set_contingency_gens: this session has no "
            "generator data (explicit-array/tuple mode, or a build without the "
            "lightsim2grid bridge). Generator contingencies need a session built "
            "from a lightsim2grid grid.");
    if (mask.cols() != gen_data_.n_gen)
        throw std::runtime_error(
            "ScenarioSweepSession::set_contingency_gens: the mask has " +
            std::to_string(mask.cols()) + " columns but the grid has " +
            std::to_string(gen_data_.n_gen) + " generators");
    if (mask.rows() <= 0)
        throw std::runtime_error(
            "ScenarioSweepSession::set_contingency_gens: n_scenarios must be > 0");
    if (has_injections_ && static_cast<int>(mask.rows()) != n_scenarios_)
        throw std::runtime_error(
            "ScenarioSweepSession::set_contingency_gens: row count must match "
            "set_injections()'s n_scenarios");

    gen_off_       = mask;
    has_gen_off_   = true;
    gen_off_dirty_ = true;
}

// =============================================================================
// set_pv_pq_switches / set_*_row_skip -- the reactive-limit outer loop
// =============================================================================
void ScenarioSweepSession::set_pv_pq_switches(
    const std::vector<std::vector<int>>& to_pq,
    const std::vector<std::vector<std::pair<int, double>>>& to_pv)
{
    if (to_pq.size() != to_pv.size())
        throw std::runtime_error(
            "ScenarioSweepSession::set_pv_pq_switches: to_pq and to_pv must have one entry "
            "per row each");
    if (to_pq.empty())
        throw std::runtime_error(
            "ScenarioSweepSession::set_pv_pq_switches: n_scenarios must be > 0");
    if (has_injections_ && static_cast<int>(to_pq.size()) != n_scenarios_)
        throw std::runtime_error(
            "ScenarioSweepSession::set_pv_pq_switches: row count must match "
            "set_injections()'s n_scenarios");
    const int n_bus = base_state_->n_bus;
    const std::vector<int>& q_row = base_state_->h_q_row_of_bus;
    const std::vector<int>& vm_col = base_state_->h_vm_col_of_bus;
    for (size_t r = 0; r < to_pq.size(); ++r) {
        for (int b : to_pq[r]) {
            if (b < 0 || b >= n_bus)
                throw std::runtime_error(
                    "ScenarioSweepSession::set_pv_pq_switches: bus " + std::to_string(b) +
                    " out of range");
            if (!base_ledger_)
                throw std::runtime_error(
                    "ScenarioSweepSession::set_pv_pq_switches: switching a bus to PQ needs the "
                    "lightsim2grid ledger (a session built from a grid through the bridge)");
            if (!h_is_vm_fixed_bus_[static_cast<size_t>(b)] ||
                h_vc_group_of_bus_[static_cast<size_t>(b)] >= 0)
                throw std::runtime_error(
                    "ScenarioSweepSession::set_pv_pq_switches: bus " + std::to_string(b) +
                    " (row " + std::to_string(r) + ") is not a Vm-fixed bus its own machines hold "
                    "(a PV / slack bus outside any VoltageControl group): only those can be "
                    "switched to PQ.");
        }
        for (const auto& bv : to_pv[r]) {
            const int b = bv.first;
            if (b < 0 || b >= n_bus)
                throw std::runtime_error(
                    "ScenarioSweepSession::set_pv_pq_switches: bus " + std::to_string(b) +
                    " out of range");
            if (h_is_vm_fixed_bus_[static_cast<size_t>(b)] ||
                h_vc_group_of_bus_[static_cast<size_t>(b)] >= 0 ||
                q_row[static_cast<size_t>(b)] < 0 || vm_col[static_cast<size_t>(b)] < 0)
                throw std::runtime_error(
                    "ScenarioSweepSession::set_pv_pq_switches: bus " + std::to_string(b) +
                    " (row " + std::to_string(r) + ") is not a PQ bus outside any "
                    "VoltageControl group: only those can be held PV again.");
            if (!std::isfinite(bv.second) || !(bv.second > 0.))
                throw std::runtime_error(
                    "ScenarioSweepSession::set_pv_pq_switches: the |V| of bus " +
                    std::to_string(b) + " must be finite and > 0");
            if (std::find(to_pq[r].begin(), to_pq[r].end(), b) != to_pq[r].end())
                throw std::runtime_error(
                    "ScenarioSweepSession::set_pv_pq_switches: bus " + std::to_string(b) +
                    " is both switched to PQ and held PV on row " + std::to_string(r));
        }
    }
    sw_to_pq_ = to_pq;
    sw_to_pv_ = to_pv;
    has_switches_ = true;
    switches_dirty_ = true;
}

void ScenarioSweepSession::set_vc_controller_pins(
    const std::vector<std::vector<std::pair<int, double>>>& pins)
{
    if (pins.empty())
        throw std::runtime_error(
            "ScenarioSweepSession::set_vc_controller_pins: n_scenarios must be > 0");
    if (has_injections_ && static_cast<int>(pins.size()) != n_scenarios_)
        throw std::runtime_error(
            "ScenarioSweepSession::set_vc_controller_pins: row count must match "
            "set_injections()'s n_scenarios");
    const int n_ctrl = base_ledger_ ? base_ledger_->vc_n_controllers() : 0;
    for (size_t r = 0; r < pins.size(); ++r) {
        if (pins[r].empty()) continue;
        if (n_ctrl == 0)
            throw std::runtime_error(
                "ScenarioSweepSession::set_vc_controller_pins: this session has no "
                "VoltageControl controller");
        std::set<int> seen;
        for (const auto& pc : pins[r]) {
            const int j = pc.first;
            if (j < 0 || j >= n_ctrl)
                throw std::runtime_error(
                    "ScenarioSweepSession::set_vc_controller_pins: controller " +
                    std::to_string(j) + " out of range");
            if (!seen.insert(j).second)
                throw std::runtime_error(
                    "ScenarioSweepSession::set_vc_controller_pins: controller " +
                    std::to_string(j) + " listed twice on row " + std::to_string(r));
            if (!std::isfinite(pc.second))
                throw std::runtime_error(
                    "ScenarioSweepSession::set_vc_controller_pins: non-finite target");
            if (base_ledger_->vc_kind[static_cast<size_t>(j)] != 0)
                throw std::runtime_error(
                    "ScenarioSweepSession::set_vc_controller_pins: controller " + std::to_string(j) +
                    " is not a generator (an SVC / hvdc station): not supported.");
        }
    }
    sw_vc_pins_ = pins;
    has_vc_pins_ = true;
    switches_dirty_ = true;
}

void ScenarioSweepSession::set_vc_controller_releases(const std::vector<std::vector<int>>& releases)
{
    if (releases.empty())
        throw std::runtime_error(
            "ScenarioSweepSession::set_vc_controller_releases: n_scenarios must be > 0");
    if (has_injections_ && static_cast<int>(releases.size()) != n_scenarios_)
        throw std::runtime_error(
            "ScenarioSweepSession::set_vc_controller_releases: row count must match "
            "set_injections()'s n_scenarios");
    const std::vector<int>& held = base_state_->h_vc_held;
    for (size_t r = 0; r < releases.size(); ++r)
        for (int j : releases[r])
            if (j < 0 || j >= static_cast<int>(held.size()) || !held[static_cast<size_t>(j)])
                throw std::runtime_error(
                    "ScenarioSweepSession::set_vc_controller_releases: controller " +
                    std::to_string(j) + " (row " + std::to_string(r) + ") is not a held "
                    "controller (lightsim2grid's set_hold_frozen_regulators).");
    sw_vc_release_ = releases;
    for (auto& v : sw_vc_release_) std::sort(v.begin(), v.end());
    has_vc_release_ = true;
    switches_dirty_ = true;
}

void ScenarioSweepSession::clear_vc_controller_releases()
{
    if (!has_vc_release_) return;
    sw_vc_release_.clear();
    has_vc_release_ = false;
    switches_dirty_ = true;
}

std::vector<int> ScenarioSweepSession::vc_ctrl_held() const { return base_state_->h_vc_held; }
std::vector<double> ScenarioSweepSession::vc_ctrl_q_held() const { return base_state_->h_vc_q_held; }

void ScenarioSweepSession::clear_vc_controller_pins()
{
    if (!has_vc_pins_) return;
    sw_vc_pins_.clear();
    has_vc_pins_ = false;
    switches_dirty_ = true;
}

#define SS_LEDGER_VEC(name, field) \
    std::vector<int> ScenarioSweepSession::name() const \
    { return base_ledger_ ? base_ledger_->field : std::vector<int>{}; }
SS_LEDGER_VEC(vc_ctrl_bus,     vc_bus)
SS_LEDGER_VEC(vc_ctrl_kind,    vc_kind)
SS_LEDGER_VEC(vc_ctrl_group,   vc_group)
SS_LEDGER_VEC(vc_ctrl_elem_id, vc_elem_id)
SS_LEDGER_VEC(vc_grp_start,    vc_grp_start)
SS_LEDGER_VEC(vc_grp_count,    vc_grp_count)
SS_LEDGER_VEC(vc_reg_bus,      vc_reg_bus)
#undef SS_LEDGER_VEC

void ScenarioSweepSession::clear_pv_pq_switches()
{
    if (!has_switches_) return;
    sw_to_pq_.clear();
    sw_to_pv_.clear();
    has_switches_ = false;
    switches_dirty_ = true;
}

namespace {
void _store_row_skip(Eigen::Ref<const ScenarioSweepSession::BoolMat> mask,
                     std::vector<unsigned char>& out, int& cols, bool& dirty)
{
    out.clear();
    cols = 0;
    if (mask.size() > 0) {
        cols = static_cast<int>(mask.cols());
        out.resize(static_cast<size_t>(mask.rows()) * static_cast<size_t>(cols));
        for (Eigen::Index r = 0; r < mask.rows(); ++r)
            for (Eigen::Index c = 0; c < mask.cols(); ++c)
                out[static_cast<size_t>(r) * cols + static_cast<size_t>(c)] = mask(r, c) ? 1 : 0;
    }
    dirty = true;
}
}  // namespace

void ScenarioSweepSession::set_bus_q_row_skip(Eigen::Ref<const BoolMat> mask)
{
    _store_row_skip(mask, bus_q_row_skip_, bus_q_row_skip_cols_, bus_q_row_skip_dirty_);
}

void ScenarioSweepSession::set_gen_pv_release_row_skip(Eigen::Ref<const BoolMat> mask)
{
    _store_row_skip(mask, gen_pv_release_row_skip_, gen_pv_release_row_skip_cols_,
                    gen_pv_release_row_skip_dirty_);
}

std::uintptr_t ScenarioSweepSession::v_results_ptr() const
{
    return solver_ ? reinterpret_cast<std::uintptr_t>(solver_->d_V_results_ptr()) : 0;
}

int ScenarioSweepSession::result_rows() const
{
    return solver_ ? solver_->n_contingencies : 0;
}

void ScenarioSweepSession::set_v_init_from_ptr(std::uintptr_t d_V_src, const std::vector<int>& src_rows,
                                               int n_src_rows, int n_bus_src)
{
    if (d_V_src == 0)
        throw std::runtime_error("ScenarioSweepSession::set_v_init_from_ptr: null source buffer");
    if (src_rows.empty())
        throw std::runtime_error("ScenarioSweepSession::set_v_init_from_ptr: n_scenarios must be > 0");
    if (has_injections_ && static_cast<int>(src_rows.size()) != n_scenarios_)
        throw std::runtime_error(
            "ScenarioSweepSession::set_v_init_from_ptr: row count must match set_injections()'s n_scenarios");
    if (n_bus_src != base_state_->n_bus)
        throw std::runtime_error("ScenarioSweepSession::set_v_init_from_ptr: the source has " +
                                 std::to_string(n_bus_src) + " buses, this session " +
                                 std::to_string(base_state_->n_bus));
    for (int r : src_rows)
        if (r < 0 || r >= n_src_rows)
            throw std::runtime_error("ScenarioSweepSession::set_v_init_from_ptr: source row " +
                                     std::to_string(r) + " outside [0, " +
                                     std::to_string(n_src_rows) + ")");
    const int n = static_cast<int>(src_rows.size());
    const int n_bus = base_state_->n_bus;
    const cudaStream_t cs = static_cast<cudaStream_t>(base_state_->cs);
    dev_->d_V_init_orig.resize(static_cast<size_t>(n) * n_bus);
    std::vector<int> dst_rows(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) dst_rows[static_cast<size_t>(i)] = i;
    thrust::device_vector<int> d_dst, d_src;
    upload_h2d(d_dst, dst_rows.data(), dst_rows.size(), cs);
    upload_h2d(d_src, src_rows.data(), src_rows.size(), cs);
    launch_copy_rows(thrust::raw_pointer_cast(dev_->d_V_init_orig.data()),
                     reinterpret_cast<const cudaComplexType*>(d_V_src),
                     thrust::raw_pointer_cast(d_dst.data()), thrust::raw_pointer_cast(d_src.data()),
                     n_bus, n, cs);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("ScenarioSweepSession::set_v_init_from_ptr: ") +
                                 cudaGetErrorString(e));
    base_state_->cs.synchronize();
    has_v_init_ = true;
    v_init_rows_ = n;
}

void ScenarioSweepSession::clear_v_init()
{
    has_v_init_ = false;
    v_init_rows_ = 0;
}

std::uintptr_t ScenarioSweepSession::residuals_ptr() const
{
    return solver_ ? reinterpret_cast<std::uintptr_t>(
                         thrust::raw_pointer_cast(solver_->d_residuals.data()))
                   : 0;
}

// =============================================================================
// _row_vc_pins -- the VoltageControl controllers row r holds at a fixed Q
// =============================================================================
std::vector<std::pair<int, double>> ScenarioSweepSession::_row_vc_pins(int r) const
{
    std::vector<std::pair<int, double>> pins;
    std::set<int> listed;
    if (has_vc_pins_)
        for (const auto& pc : sw_vc_pins_[static_cast<size_t>(r)]) {
            pins.push_back(pc);
            listed.insert(pc.first);
        }
    const std::vector<int>& held = base_state_->h_vc_held;
    const std::vector<int>* rel = has_vc_release_ ? &sw_vc_release_[static_cast<size_t>(r)] : nullptr;
    for (size_t j = 0; j < held.size(); ++j) {
        if (!held[j] || listed.count(static_cast<int>(j))) continue;
        if (rel != nullptr && std::binary_search(rel->begin(), rel->end(), static_cast<int>(j))) continue;
        pins.emplace_back(static_cast<int>(j), base_state_->h_vc_q_held[j]);
    }
    if (pins.empty() || !base_ledger_) return pins;
    // a group's first controller is held through the voltage row: every other
    // controller of the group must then be held too (their sharing rows refer to it)
    std::set<int> pinned;
    for (const auto& pc : pins) pinned.insert(pc.first);
    for (const auto& pc : pins) {
        const int g = base_ledger_->vc_group[static_cast<size_t>(pc.first)];
        const int first = base_ledger_->vc_grp_start[static_cast<size_t>(g)];
        if (pc.first != first) continue;
        const int cnt = base_ledger_->vc_grp_count[static_cast<size_t>(g)];
        for (int k = first; k < first + cnt; ++k)
            if (!pinned.count(k))
                throw std::runtime_error(
                    "ScenarioSweepSession: row " + std::to_string(r) + " holds the first controller "
                    "of group " + std::to_string(g) + " at a fixed reactive injection but not its "
                    "controller " + std::to_string(k) + ": the group's sharing rows refer to the "
                    "first one, so either all of them are held or the first one is free.");
        if (mask_cfg_.vc_vrow_qcol_pos.size() <= static_cast<size_t>(g) ||
            mask_cfg_.vc_vrow_qcol_pos[static_cast<size_t>(g)] < 0)
            throw std::runtime_error(
                "ScenarioSweepSession: group " + std::to_string(g) + " has no reserved (voltage row, "
                "first controller) slot to hold its first controller.");
    }
    return pins;
}

int ScenarioSweepSession::dim_J() const
{
    return base_state_ ? base_state_->dim_J : 0;
}

// =============================================================================
// _prepare_gen_contingency — mirrors BaseBatchSweep::_maybe_prepare_gen_contingency
// =============================================================================
void ScenarioSweepSession::_prepare_gen_contingency(
    std::vector<int>&              required,
    std::vector<std::vector<int>>& row_pv_to_pq,
    std::vector<std::vector<int>>& row_slack_off) const
{
    if (!has_gen_off_ && !has_more_off_) {
        required.clear();
        row_pv_to_pq.assign(static_cast<size_t>(n_scenarios_), std::vector<int>());
        row_slack_off.assign(static_cast<size_t>(n_scenarios_), std::vector<int>());
        return;
    }
    const int n_rows = has_gen_off_ ? std::min(n_scenarios_, static_cast<int>(gen_off_.rows())) : n_scenarios_;
    const auto row_ok = [this](int r) { return row_unsupported_[static_cast<size_t>(r)].empty(); };
    gen_contingency::prepare_rows(gen_data_, n_rows,
                                  [this, row_ok](int r, gen_contingency::RowOff& off) {
                                      if (!row_ok(r)) return;
                                      if (has_gen_off_)
                                          for (int g = 0; g < static_cast<int>(gen_off_.cols()); ++g)
                                              if (gen_off_(r, g)) off.gens.push_back(g);
                                      if (has_more_off_ && static_cast<size_t>(r) < more_off_.size()) {
                                          off.stos  = more_off_[static_cast<size_t>(r)].storages;
                                          off.hvdcs = more_off_[static_cast<size_t>(r)].hvdcs;
                                      }
                                  },
                                  base_ledger_.get(), required, row_pv_to_pq, row_slack_off);
    row_pv_to_pq.resize(static_cast<size_t>(n_scenarios_));
    row_slack_off.resize(static_cast<size_t>(n_scenarios_));
}

// =============================================================================
// _row_slack_weights — mirrors BaseBatchSweep::_row_slack_weights /
// LSGrid::get_slack_weights_solver_without
// =============================================================================
std::vector<cuda_real_type> ScenarioSweepSession::_row_slack_weights(
    const std::vector<std::vector<int>>& row_slack_off) const
{
    // with the outer loops, a distributed-slack Newton's weights are its model's, per slot
    if (base_state_->n_slack <= 0 || outer_) return {};
    const int n_bus = base_state_->n_bus;
    int ref_bus = -1;
    for (int b = 0; b < n_bus; ++b)
        if (mask_cfg_.is_reference_bus[static_cast<size_t>(b)]) { ref_bus = b; break; }
    if (ref_bus < 0 && slack_ids_.size() > 0) ref_bus = slack_ids_(0);
    return gen_contingency::row_slack_weights(gen_data_, row_slack_off, n_scenarios_, n_bus,
                                              base_state_->h_slack_bus, base_state_->h_slack_w,
                                              ref_bus, "ScenarioSweepSession",
                                              [this](int r, int s) { return _row_trips(r, &MoreTrips::storages, s); },
                                              slack_w_rows_.empty() ? nullptr : &slack_w_rows_,
                                              [this](int r, int g) {
                                                  return has_gen_off_ && g < gen_off_.cols() && r < gen_off_.rows() && gen_off_(r, g);
                                              });
}

// =============================================================================
// redistribute_slack (lightsim2grid PR #216) -- see slack_redistribution.hpp
// =============================================================================
int ScenarioSweepSession::_reference_bus() const
{
    const int n_bus = base_state_->n_bus;
    for (int b = 0; b < n_bus && b < static_cast<int>(mask_cfg_.is_reference_bus.size()); ++b)
        if (mask_cfg_.is_reference_bus[static_cast<size_t>(b)]) return b;
    return slack_ids_.size() > 0 ? slack_ids_(0) : -1;
}

int ScenarioSweepSession::_wanted_reference_bus()
{
    if (grid_ref_bus_ < 0 || !auto_reference_slack_ || !handle_disconnected_grid_ || !has_topology_)
        return grid_ref_bus_;
    if (!auto_ref_valid_) {
        auto_ref_choice_ = choose_reference_bus_from_ledger(contingencies_, Ybus_rm_, *base_ledger_,
                                                            forced_ref_bus_, grid_ref_bus_);
        auto_ref_valid_ = true;
    }
    return auto_ref_choice_;
}

void ScenarioSweepSession::set_slack_redistribution_data(const SlackRedistributionData& data)
{
    data.validate(base_state_->n_bus);
    slack_rd_     = data;
    has_slack_rd_ = true;
}

void ScenarioSweepSession::set_gen_p_rows(Eigen::Ref<const RealMatRM> gen_p)
{
    gen_p_rows_ = gen_p;
}

// =============================================================================
// set_slack_weight_rows -- lightsim2grid PR #303's set_gen_slack_weights /
// set_storage_slack_weights (BaseBatchSweep::_set_slack_weights)
// =============================================================================
void ScenarioSweepSession::set_slack_weight_rows(Eigen::Ref<const Eigen::VectorXi> gen_ids,
                                                 Eigen::Ref<const SlackWeightRows::Mat> gen_w,
                                                 Eigen::Ref<const Eigen::VectorXi> sto_ids,
                                                 Eigen::Ref<const SlackWeightRows::Mat> sto_w)
{
    static const char* who = "ScenarioSweepSession::set_slack_weight_rows";
    if ((gen_ids.size() > 0 || sto_ids.size() > 0) && gen_data_.empty())
        throw std::runtime_error(std::string(who) + ": this session has no generator data (explicit-array/tuple "
                                 "mode): per-row slack weights need a session built from a lightsim2grid grid.");
    SlackWeightRows next;
    const auto fill = [&](SlackWeightRows::Family& fam, const Eigen::Ref<const Eigen::VectorXi>& ids,
                          const Eigen::Ref<const SlackWeightRows::Mat>& w, int nb_el, const char* setter) {
        const auto fail = [setter](const std::string& what) {
            throw std::invalid_argument(std::string(setter) + ": " + what);
        };
        if (ids.size() == 0) return;
        std::vector<int> sorted(ids.data(), ids.data() + ids.size());
        for (int id : sorted)
            if (id < 0 || id >= nb_el)
                fail("id " + std::to_string(id) + " is out of range, the grid has " + std::to_string(nb_el) + " of them.");
        std::sort(sorted.begin(), sorted.end());
        const auto dup = std::adjacent_find(sorted.begin(), sorted.end());
        if (dup != sorted.end()) fail("id " + std::to_string(*dup) + " is named twice.");
        if (w.cols() != ids.size())
            fail("`weights` has " + std::to_string(w.cols()) + " columns for " + std::to_string(ids.size()) +
                 " ids: one row per scenario, one column per id.");
        if (w.rows() <= 0) fail("`weights` has no row.");
        if (has_injections_ && w.rows() != n_scenarios_)
            fail("`weights` has " + std::to_string(w.rows()) + " rows, but set_injections() fixed " +
                 std::to_string(n_scenarios_) + " scenarios.");
        for (Eigen::Index r = 0; r < w.rows(); ++r)
            for (Eigen::Index c = 0; c < w.cols(); ++c) {
                const double x = w(r, c);
                if (std::isnan(x)) continue;
                if (!std::isfinite(x) || x < 0.)
                    fail("a weight that is negative or infinite at (row " + std::to_string(r) + ", column " +
                         std::to_string(c) + "): " + std::to_string(x) + ". Use 0 to take the unit out of the "
                         "slack, NaN to keep the grid's weight.");
            }
        fam.ids.assign(ids.data(), ids.data() + ids.size());
        fam.w = w;
        fam.col_of_el.assign(static_cast<size_t>(nb_el), -1);
        for (Eigen::Index c = 0; c < ids.size(); ++c) fam.col_of_el[static_cast<size_t>(ids(c))] = static_cast<int>(c);
    };
    fill(next.gen, gen_ids, gen_w, gen_data_.n_gen, "set_gen_slack_weights");
    fill(next.sto, sto_ids, sto_w, gen_data_.n_storage, "set_storage_slack_weights");
    if (!next.gen.empty() && !next.sto.empty() && next.gen.w.rows() != next.sto.w.rows())
        throw std::invalid_argument("set_gen_slack_weights / set_storage_slack_weights disagree on the number of "
                                    "scenarios (" + std::to_string(next.gen.w.rows()) + " and " +
                                    std::to_string(next.sto.w.rows()) + " rows).");
    next.refresh_rows();
    slack_w_rows_ = std::move(next);
    slack_w_rows_dirty_ = true;
}

void ScenarioSweepSession::_check_slack_weight_rows() const
{
    // Raised for the batch, not reported per row (row_unsupported_): these are inputs the caller
    // fixes, as lightsim2grid's _check_slack_weight_rows raises them from compute() -- not rows
    // the batch cannot solve yet
    if (slack_w_rows_.empty()) return;
    if (slack_w_rows_.n_rows() != n_scenarios_)
        throw std::runtime_error(
            "ScenarioSweepSession: set_gen_slack_weights / set_storage_slack_weights' row count no longer "
            "matches set_injections()'s n_scenarios -- set them again after changing set_injections()");
    // the outer loops' DistributedSlack loop shares with them: its model checks them (only a
    // unit that can take part in the grid's slack may get a positive weight)
    if (outer_) return;
    if (!base_state_ || base_state_->n_slack <= 0)
        throw std::invalid_argument(
            "set_gen_slack_weights / set_storage_slack_weights need the distributed slack "
            "(use_distributed_slack=True): the rows' weights are values of its column.");
    const int n_bus = base_state_->n_bus;
    std::vector<char> slack_bus(static_cast<size_t>(n_bus), 0);
    for (int b : base_state_->h_slack_bus)
        if (b >= 0 && b < n_bus) slack_bus[static_cast<size_t>(b)] = 1;
    // what shares with a row's weights must list the unit: the redistribute_slack pre-pass data
    // (build_row_weights builds the solve's row weights from it: a unit it lacks would silently
    // take no share, unlike without the pre-pass) and the active-power check's plan (each bus'
    // weight total). The grid's list every connected one (*_from_grid, which set_gen_slack_weights
    // refreshes); data set explicitly may not.
    const bool rd_needs = has_slack_rd_ && ((redistribute_slack_ && !outer_) || has_ext_sat_);
    const bool gp_needs = phys_.compute_physical_violations && phys_.has_gen_p_plan &&
                          phys_.gen_p_plan.n_entries > 0;   // none: nothing reported reads them
    std::set<std::pair<int, int>> rd_units, plan_units;   // (5 GENERATOR / 6 STORAGE, container id)
    if (rd_needs)
        for (int k = 0; k < slack_rd_.n_units; ++k) rd_units.emplace(slack_rd_.kind(k), slack_rd_.el_id(k));
    if (gp_needs)
        for (int p = 0; p < phys_.gen_p_plan.n_part; ++p)
            plan_units.emplace(phys_.gen_p_plan.part_el_type(p), phys_.gen_p_plan.part_el_id(p));
    const auto check = [&](const SlackWeightRows::Family& fam, int kind, const char* what, const char* setter,
                           const auto& bus_of, const auto& off) {
        for (int r = 0; r < n_scenarios_; ++r) {
            if (!slack_w_rows_.has_row(r)) continue;
            if (!row_unsupported_.empty() && !row_unsupported_[static_cast<size_t>(r)].empty()) continue;
            for (size_t c = 0; c < fam.ids.size(); ++c) {
                const int el = fam.ids[c];
                const double w = fam.w(r, static_cast<Eigen::Index>(c));
                if (!(w >= slack_weight_rows::MIN_WEIGHT)) continue;   // NaN, or out of the slack
                const int b = bus_of(el);
                if (b < 0 || off(r, el)) continue;                      // takes no share
                const auto unit = [&]() {
                    return std::string(setter) + ": row " + std::to_string(r) + " gives " + what + " " +
                           std::to_string(el) + " a slack weight";
                };
                if (!slack_bus[static_cast<size_t>(b)])
                    throw std::invalid_argument(
                        unit() + ", but it stands on solver bus " + std::to_string(b) + ", where no unit takes "
                        "part in the grid's distributed slack. The buses sharing the slack are fixed for the batch: "
                        "make that unit a participant of the grid's slack (add_gen_slackbus / add_storage_slackbus) "
                        "and give it 0 in the rows where it should take no share.");
                if (rd_needs && !rd_units.count({kind, el}))
                    throw std::invalid_argument(
                        unit() + ", but the redistribute_slack pre-pass data does not list it: data set with "
                        "set_slack_redistribution_data must list every unit a row gives a weight to (weight 0 where "
                        "it takes no part in the grid's slack), as set_slack_redistribution_data_from_grid() does.");
                if (gp_needs && !plan_units.count({kind, el}))
                    throw std::invalid_argument(
                        unit() + ", but the active-power check's plan does not list it among the units taking a "
                        "share: a plan set with set_gen_p_capability must list every unit a row gives a weight to, "
                        "as set_gen_p_capability_from_grid() does.");
            }
        }
    };
    check(slack_w_rows_.gen, SLACK_UNIT_GENERATOR, "generator", "set_gen_slack_weights",
          [this](int g) { return gen_data_.status[static_cast<size_t>(g)] ? gen_data_.bus[static_cast<size_t>(g)] : -1; },
          [this](int r, int g) { return has_gen_off_ && g < gen_off_.cols() && r < gen_off_.rows() && gen_off_(r, g); });
    check(slack_w_rows_.sto, SLACK_UNIT_STORAGE, "storage unit", "set_storage_slack_weights",
          [this](int st) {
              return static_cast<size_t>(st) < gen_data_.storage_any_bus.size() ? gen_data_.storage_any_bus[static_cast<size_t>(st)] : -1;
          },
          [this](int r, int st) { return _row_trips(r, &MoreTrips::storages, st); });
}

void ScenarioSweepSession::set_external_slack_saturation(
    const std::vector<std::vector<int>>& sat_units_per_row)
{
    if (!has_slack_rd_)
        throw std::runtime_error(
            "ScenarioSweepSession::set_external_slack_saturation: call "
            "set_slack_redistribution_data() first (the units are indices into it).");
    for (const auto& row : sat_units_per_row)
        for (int k : row)
            if (k < 0 || k >= slack_rd_.n_units)
                throw std::runtime_error(
                    "ScenarioSweepSession::set_external_slack_saturation: unit index " +
                    std::to_string(k) + " is outside the slack participants.");
    ext_sat_units_ = sat_units_per_row;
    for (auto& row : ext_sat_units_) std::sort(row.begin(), row.end());
    has_ext_sat_ = true;
}

void ScenarioSweepSession::set_external_lost_p(const std::vector<double>& lost_p_mw)
{
    if (!outer_)
        throw std::runtime_error(
            "ScenarioSweepSession::set_external_lost_p: only with the outer loops (without them, "
            "set_external_slack_saturation and the caller's own Sbus correction).");
    ext_lost_p_mw_ = lost_p_mw;
    has_ext_lost_  = true;
}

std::pair<std::vector<int>, std::vector<std::vector<int>>>
ScenarioSweepSession::preview_row_masks(const std::vector<std::vector<int>>& branch_ids_per_row) const
{
    if (!has_branch_data_)
        throw std::runtime_error(
            "ScenarioSweepSession::preview_row_masks: call set_branch_data() first");
    std::vector<Contingency> ctgs;
    ctgs.reserve(branch_ids_per_row.size());
    for (const auto& ids : branch_ids_per_row)
        ctgs.push_back(build_contingency_from_branch_ids(
            ids, h_branch_from_, h_branch_to_, h_yff_eff_, h_yft_eff_, h_ytf_eff_, h_ytt_eff_));
    resolve_indices(ctgs, Ybus_rm_.outerIndexPtr(), Ybus_rm_.innerIndexPtr());
    if (handle_disconnected_grid_)
        compute_component_masks(ctgs, Ybus_rm_, mask_cfg_);
    else
        check_connectivity(ctgs, Ybus_rm_);
    std::pair<std::vector<int>, std::vector<std::vector<int>>> out;
    out.first.reserve(ctgs.size());
    out.second.reserve(ctgs.size());
    for (auto& c : ctgs) {
        out.first.push_back(c.disconnected ? 1 : 0);
        out.second.push_back(std::move(c.masked_buses));
    }
    return out;
}

SlackRedistributionReport ScenarioSweepSession::get_slack_redistribution_report() const
{
    return make_slack_redistribution_report(slack_rows_);
}

void ScenarioSweepSession::_check_redistribute_slack() const
{
    if (!has_slack_rd_)
        throw std::runtime_error(
            "ScenarioSweepSession: redistribute_slack needs the slack participants -- call "
            "set_slack_redistribution_data() first (the ScenarioSweepGPU facade does it from a "
            "lightsim2grid grid).");
    // with the outer loops, the DistributedSlack loop's participants share it, not the Newton's
    if (!outer_ && base_state_->n_slack <= 0)
        throw std::runtime_error(
            "ScenarioSweepSession: redistribute_slack needs the distributed slack "
            "(use_distributed_slack=True): without it no participant takes a share.");
    if (injections_on_device_)
        throw std::runtime_error(
            "ScenarioSweepSession: redistribute_slack reads the per-row injections on the host; "
            "they were given on the device (set_injections_dlpack). Use set_injections, or let "
            "BatchPowerFlow hand the pre-pass' result in.");
    if (strategy_type_ == ContingencySolverType::DirectBaseCaseFactors)
        throw std::runtime_error(
            "ScenarioSweepSession: redistribute_slack is incompatible with the "
            "'direct_base_case_factors' strategy (it reuses the base-case factors, which cannot "
            "take a saturated unit out of a row's slack).");
    if (std::abs(slack_rd_.sn_mva - sn_mva_) > 1e-9 * std::max(1.0, std::abs(sn_mva_)))
        throw std::runtime_error(
            "ScenarioSweepSession: the slack participants were given with another sn_mva "
            "than the injections'.");
    if (gen_p_rows_.size() > 0 &&
        (gen_p_rows_.rows() != n_scenarios_ || gen_p_rows_.cols() != slack_rd_.n_gen))
        throw std::runtime_error(
            "ScenarioSweepSession: set_gen_p_rows()'s shape no longer matches (n_scenarios x "
            "n_gen) -- call it again after changing set_injections().");
}

std::vector<slack_redistribution::RowResult> ScenarioSweepSession::_slack_prepass()
{
    const bool has_rows = gen_p_rows_.size() > 0;
    // each row's total active injection (MW): term (c), what its injections take
    // out of the balance of the grid's set-points
    std::vector<double> row_p_mw(static_cast<size_t>(n_scenarios_), 0.);
    for (int r = 0; r < n_scenarios_; ++r)
        row_p_mw[static_cast<size_t>(r)] = static_cast<double>(p_mw_.row(r).sum());
    // term (e): the active power of the shunts a row trips (set_contingency_shunts) is not
    // in the AC Sbus, so its injections cannot carry it -- what the row loses is minus the
    // consumption it no longer has (element_trips::trip_lost_mw, as the contingency
    // analysis counts it). Folded into the row's total, which term (c) subtracts from the
    // grid's balance; a shunt on a masked bus is the island's, already in term (a).
    if (has_shunt_off_ && has_trip_data_) {
        std::vector<char> is_masked(static_cast<size_t>(base_state_->n_bus), 0);
        for (int r = 0; r < n_scenarios_ && static_cast<size_t>(r) < shunt_off_.size(); ++r) {
            const auto& m = contingencies_[static_cast<size_t>(r)].masked_buses;
            for (int b : m) if (b >= 0 && b < base_state_->n_bus) is_masked[static_cast<size_t>(b)] = 1;
            const double lost_e = element_trips::trip_lost_mw(
                trip_data_, {}, shunt_off_[static_cast<size_t>(r)],
                [&](int b) { return b >= 0 && b < base_state_->n_bus && is_masked[static_cast<size_t>(b)] != 0; });
            row_p_mw[static_cast<size_t>(r)] -= lost_e;
            for (int b : m) if (b >= 0 && b < base_state_->n_bus) is_masked[static_cast<size_t>(b)] = 0;
        }
    }
    const auto skipped = [this](int r) { return contingencies_[static_cast<size_t>(r)].disconnected; };
    const auto masked = [this](int r) -> const std::vector<int>& { return contingencies_[static_cast<size_t>(r)].masked_buses; };
    const auto gen_off = [this](int r, int g) { return has_gen_off_ && g < gen_off_.cols() && gen_off_(r, g); };
    const auto gen_p_row = [this, has_rows](int r, int g) {
        return has_rows ? static_cast<double>(gen_p_rows_(r, g))
                        : static_cast<double>(slack_rd_.gens_target_p_mw(g)); };
    const auto sbus_p_mw = [this](int r, int b) { return static_cast<double>(p_mw_(r, b)); };
    const auto row_p = [&row_p_mw](int r) { return row_p_mw[static_cast<size_t>(r)]; };
    row_lost_p_mw_.clear();
    if (outer_) {
        // the Newton has a single slack: what each row loses goes to its DistributedSlack loop,
        // which shares it before the row's first solve from the targets in force
        // (outer::RowOverrides::lost_p_mw) -- lightsim2grid's batch does the same
        row_lost_p_mw_.assign(static_cast<size_t>(n_scenarios_), std::numeric_limits<double>::quiet_NaN());
        for (int r = 0; r < n_scenarios_; ++r) {
            if (skipped(r)) continue;
            const double lost = slack_redistribution::row_lost_mw(slack_rd_, r, masked, gen_off, gen_p_row, sbus_p_mw, row_p);
            // (even nothing at the grid's targets: see ContingencyAnalysisSession::run)
            row_lost_p_mw_[static_cast<size_t>(r)] = lost;
        }
        return {};
    }
    return slack_redistribution::prepass_all(slack_rd_, n_scenarios_, base_state_->n_bus,
                                             skipped, masked, gen_off, gen_p_row, sbus_p_mw, row_p,
                                             [this](int r, int s) { return _row_trips(r, &MoreTrips::storages, s); },
                                             slack_w_rows_.empty() ? nullptr : &slack_w_rows_);
}

// =============================================================================
// set_gen_v
// =============================================================================
void ScenarioSweepSession::set_gen_v(
    Eigen::Ref<const Eigen::Matrix<eigen_real_type, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> gen_v,
    Eigen::Ref<const Eigen::VectorXi> gen_bus)
{
    if (gen_v.cols() != gen_bus.size())
        throw std::runtime_error(
            "ScenarioSweepSession::set_gen_v: gen_v's column count must "
            "equal gen_bus's length (one entry per generator)");
    if (gen_v.rows() <= 0)
        throw std::runtime_error(
            "ScenarioSweepSession::set_gen_v: n_scenarios must be > 0");

    gen_v_           = gen_v;
    gen_bus_         = gen_bus;
    has_gen_v_       = true;
    gen_v_dirty_     = true;
    gen_v_on_device_ = false;
}

void ScenarioSweepSession::set_gen_v_device(const void* d_ptr, int n_scen, int n_gen,
                                            Eigen::Ref<const Eigen::VectorXi> gen_bus,
                                            std::uintptr_t producer_stream)
{
    if (n_gen != gen_bus.size())
        throw std::runtime_error(
            "ScenarioSweepSession::set_gen_v_device: gen_v's column count must "
            "equal gen_bus's length (one entry per generator)");
    if (n_scen <= 0)
        throw std::runtime_error(
            "ScenarioSweepSession::set_gen_v_device: n_scenarios must be > 0");

    // Driven-column filter (same rule as build_gen_v_override).
    gen_v_active_columns(gen_bus, h_is_vm_fixed_bus_, h_vc_group_of_bus_,
                         dev_->gv_active_cols, dev_->gv_active_bus,
                         dev_->gv_active_group);
    dev_->gen_v_n_gen = n_gen;

    cudaStream_t cs = static_cast<cudaStream_t>(base_state_->cs);
    _wait_producer(producer_stream, cs);
    dev_->d_gen_v_orig.resize(static_cast<size_t>(n_scen) * n_gen);
    cudaError_t e = cudaMemcpyAsync(
        thrust::raw_pointer_cast(dev_->d_gen_v_orig.data()), d_ptr,
        static_cast<size_t>(n_scen) * n_gen * sizeof(cuda_real_type),
        cudaMemcpyDeviceToDevice, cs);
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("ScenarioSweepSession::set_gen_v_device: ")
                                 + cudaGetErrorString(e));
    base_state_->cs.synchronize();

    gen_v_.resize(n_scen, n_gen);   // row-count bookkeeping only (run() checks rows) ...
    if (outer_) {
        // ... but the outer loops read each row's set-points on the host (RowOverrides::gen_vm,
        // the groups' v_set): their values too
        std::vector<cuda_real_type> h(static_cast<size_t>(n_scen) * n_gen);
        e = cudaMemcpy(h.data(), thrust::raw_pointer_cast(dev_->d_gen_v_orig.data()),
                       h.size() * sizeof(cuda_real_type), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess)
            throw std::runtime_error(std::string("ScenarioSweepSession::set_gen_v_device: ")
                                     + cudaGetErrorString(e));
        for (size_t k = 0; k < h.size(); ++k) gen_v_.data()[k] = static_cast<eigen_real_type>(h[k]);
    }
    gen_bus_         = gen_bus;
    has_gen_v_       = true;
    gen_v_dirty_     = true;
    gen_v_on_device_ = true;
}

void ScenarioSweepSession::clear_gen_v()
{
    if (!has_gen_v_) return;
    has_gen_v_       = false;
    gen_v_dirty_     = true;
    gen_v_on_device_ = false;
}

// =============================================================================
// set_branch_data
// =============================================================================
void ScenarioSweepSession::set_branch_data(
    Eigen::Ref<const Eigen::VectorXi> branch_from,
    Eigen::Ref<const Eigen::VectorXi> branch_to,
    Eigen::Ref<const CplxVect>        yff_eff,
    Eigen::Ref<const CplxVect>        yft_eff,
    Eigen::Ref<const CplxVect>        ytf_eff,
    Eigen::Ref<const CplxVect>        ytt_eff,
    Eigen::Ref<const RealVect>        bus_vn_kv,
    double sn_mva)
{
    // The trip lists refer to branch ids: refuse data that no longer holds
    // one of them before anything is replaced (the session stays usable).
    const int n_bra_new = static_cast<int>(branch_from.size());
    if (has_topology_) {
        for (const auto& ids : tripped_branches_per_scenario_)
            for (int id : ids)
                if (id >= n_bra_new)
                    throw std::runtime_error(
                        "ScenarioSweepSession::set_branch_data: the current topology "
                        "trips branch " + std::to_string(id) + ", out of range for "
                        "the new " + std::to_string(n_bra_new) + " branches -- call "
                        "set_topology() with valid ids first");
    }
    // ... and so do the rows' own parameters: the topology rebuilt below reads the new data at
    // each branch they name (_append_branch_params)
    if (has_branch_params_)
        for (size_t r = 0; r < branch_params_.size(); ++r)
            for (const BranchParamBlock& bp : branch_params_[r])
                if (bp.first >= n_bra_new)
                    throw std::runtime_error(
                        "ScenarioSweepSession::set_branch_data: row " + std::to_string(r) + "'s parameters "
                        "(set_line_parameters / set_trafo_parameters) name branch " + std::to_string(bp.first) +
                        ", out of range for the new " + std::to_string(n_bra_new) + " branches -- set them "
                        "again (or clear them) first");

    h_branch_from_   = branch_from;
    h_branch_to_     = branch_to;
    h_yff_eff_           = yff_eff;
    h_yft_eff_           = yft_eff;
    h_ytf_eff_           = ytf_eff;
    h_ytt_eff_           = ytt_eff;
    h_bus_vn_kv_     = bus_vn_kv;
    sn_mva_          = sn_mva;
    has_branch_data_ = true;

    // Branch limits are per branch: a different count makes them stale, so
    // compute_limit_violations asks for set_limits() again instead of
    // reading past their end.
    if (has_limits_ && h_branch_limit_a1_ka_.size() != n_bra_new) {
        has_limits_            = false;
        has_violations_result_ = false;
    }

    // The per-row Ybus patches were built from the previous admittances:
    // rebuild them from the same trip lists (also marks the topology dirty,
    // so the next run() builds a new source). A trip list whose row count no
    // longer matches the injections is left as is: run() refuses it anyway.
    if (has_topology_ && (!has_injections_ ||
            static_cast<int>(tripped_branches_per_scenario_.size()) == n_scenarios_)) {
        const std::vector<std::vector<int>> trips = tripped_branches_per_scenario_;
        const bool implicit = topology_implicit_;   // a rebuild, not the caller's topology
        set_topology(trips);
        topology_implicit_ = implicit;
    }

    // A live driver caches the admittances / flow buffers it uploaded (once
    // per driver, see compute_flows() and run()). Invalidate them so the new
    // data -- possibly a different branch count -- is re-uploaded; otherwise
    // flows / limit violations keep using the old admittances, and a new
    // tripped-branch id >= the old count indexes past the flow buffers.
    if (solver_) {
        solver_->_has_branch_admittances = false;
        solver_->_has_branch_data        = false;
    }
}

// =============================================================================
// set_injections
// =============================================================================
void ScenarioSweepSession::set_injections(
    Eigen::Ref<const Eigen::Matrix<eigen_real_type, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> p_mw,
    Eigen::Ref<const Eigen::Matrix<eigen_real_type, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> q_mvar,
    double sn_mva)
{
    const int n_bus = base_state_->n_bus;

    if (p_mw.rows() != q_mvar.rows() || p_mw.cols() != q_mvar.cols())
        throw std::runtime_error(
            "ScenarioSweepSession::set_injections: p_mw and q_mvar must have the same shape");
    if (p_mw.cols() != n_bus)
        throw std::runtime_error(
            "ScenarioSweepSession::set_injections: second dim must equal n_bus");
    if (p_mw.rows() <= 0)
        throw std::runtime_error(
            "ScenarioSweepSession::set_injections: n_scenarios must be > 0");
    if (sn_mva <= 0.0)
        throw std::runtime_error(
            "ScenarioSweepSession::set_injections: sn_mva must be > 0");

    p_mw_           = p_mw;
    q_mvar_         = q_mvar;
    sn_mva_         = sn_mva;
    n_scenarios_    = static_cast<int>(p_mw.rows());
    has_injections_ = true;
    injections_dirty_     = true;
    injections_on_device_ = false;
}

void ScenarioSweepSession::set_injections_device(const void* d_ptr, int n_scen, int n_bus,
                                                 std::uintptr_t producer_stream)
{
    if (n_bus != base_state_->n_bus)
        throw std::runtime_error(
            "ScenarioSweepSession::set_injections_device: second dim must equal n_bus");
    if (n_scen <= 0)
        throw std::runtime_error(
            "ScenarioSweepSession::set_injections_device: n_scenarios must be > 0");

    cudaStream_t cs = static_cast<cudaStream_t>(base_state_->cs);
    _wait_producer(producer_stream, cs);
    dev_->d_Sbus_orig.resize(static_cast<size_t>(n_scen) * n_bus);
    cudaError_t e = cudaMemcpyAsync(
        thrust::raw_pointer_cast(dev_->d_Sbus_orig.data()), d_ptr,
        static_cast<size_t>(n_scen) * n_bus * sizeof(cudaComplexType),
        cudaMemcpyDeviceToDevice, cs);
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("ScenarioSweepSession::set_injections_device: ")
                                 + cudaGetErrorString(e));
    // Host-sync before returning: the caller's buffer may be a temporary that
    // its allocator recycles as soon as we return.
    base_state_->cs.synchronize();

    n_scenarios_          = n_scen;
    has_injections_       = true;
    injections_dirty_     = true;
    injections_on_device_ = true;
}

// =============================================================================
// set_topology
// =============================================================================
void ScenarioSweepSession::set_topology(
    const std::vector<std::vector<int>>& branch_ids_per_scenario)
{
    if (!has_branch_data_)
        throw std::runtime_error(
            "ScenarioSweepSession: call set_branch_data() before set_topology()");
    if (has_injections_
            && static_cast<int>(branch_ids_per_scenario.size()) != n_scenarios_)
        throw std::runtime_error(
            "ScenarioSweepSession::set_topology: row count must match "
            "set_injections()'s n_scenarios");

    contingencies_.clear();
    contingencies_.reserve(branch_ids_per_scenario.size());
    tripped_branches_per_scenario_.clear();
    tripped_branches_per_scenario_.reserve(branch_ids_per_scenario.size());

    for (size_t r = 0; r < branch_ids_per_scenario.size(); ++r) {
        const auto& branch_ids = branch_ids_per_scenario[r];
        contingencies_.push_back(build_contingency_from_branch_ids(
            branch_ids,
            h_branch_from_, h_branch_to_,
            h_yff_eff_, h_yft_eff_, h_ytf_eff_, h_ytt_eff_));
        // the shunts the row trips (set_contingency_shunts): their diagonal coefficients
        if (has_shunt_off_ && r < shunt_off_.size())
            for (const auto& t : element_trips::shunt_triplets(trip_data_, shunt_off_[r]))
                contingencies_.back().triplets.push_back({t.bus, t.bus, t.re, t.im});
        // the SVCs it trips (set_contingency_svcs): their b0
        if (has_more_off_ && r < more_off_.size())
            for (const auto& t : element_trips::svc_triplets(trip_data_, more_off_[r].svcs))
                contingencies_.back().triplets.push_back({t.bus, t.bus, t.re, t.im});
        // the parameters it gives some branches (set_branch_param_blocks)
        _append_branch_params(static_cast<int>(r), contingencies_.back());
        tripped_branches_per_scenario_.push_back(branch_ids);
    }
    has_topology_      = true;
    topology_implicit_ = false;
    topology_dirty_    = true;
    auto_ref_valid_    = false;
    ++topology_generation_;
}

// =============================================================================
// set_branch_param_blocks (lightsim2grid PR #303's set_line_parameters /
// set_trafo_parameters)
// =============================================================================
void ScenarioSweepSession::set_branch_param_blocks(const std::vector<int>& rows,
                                                   const std::vector<int>& branches,
                                                   const std::vector<std::complex<double>>& y,
                                                   int n_rows)
{
    static const char* who = "ScenarioSweepSession::set_branch_param_blocks";
    if (!has_branch_data_)
        throw std::runtime_error(std::string(who) + ": call set_branch_data() first");
    if (branches.size() != rows.size() || y.size() != 4 * rows.size())
        throw std::runtime_error(std::string(who) + ": rows, branches and y (4 per entry) disagree in length");
    if (!rows.empty() && n_rows <= 0)
        throw std::runtime_error(std::string(who) + ": n_rows must be > 0");
    if (has_injections_ && n_rows > 0 && n_rows != n_scenarios_)
        throw std::runtime_error(std::string(who) + ": " + std::to_string(n_rows) + " rows, but set_injections() "
                                 "fixed " + std::to_string(n_scenarios_) + " scenarios");
    const int n_bra = static_cast<int>(h_branch_from_.size());
    std::vector<std::vector<BranchParamBlock>> per_row(rows.empty() ? 0 : static_cast<size_t>(n_rows));
    for (size_t k = 0; k < rows.size(); ++k) {
        if (rows[k] < 0 || rows[k] >= n_rows)
            throw std::runtime_error(std::string(who) + ": row " + std::to_string(rows[k]) + " is outside [0, " +
                                     std::to_string(n_rows) + ")");
        if (branches[k] < 0 || branches[k] >= n_bra)
            throw std::runtime_error(std::string(who) + ": branch " + std::to_string(branches[k]) +
                                     " is outside the " + std::to_string(n_bra) + " branches");
        BranchParamBlock b;
        b.first = branches[k];
        for (int q = 0; q < 4; ++q) b.second[static_cast<size_t>(q)] = y[4 * k + static_cast<size_t>(q)];
        per_row[static_cast<size_t>(rows[k])].push_back(b);
    }
    for (auto& row : per_row) {
        std::sort(row.begin(), row.end(), [](const BranchParamBlock& a, const BranchParamBlock& b) { return a.first < b.first; });
        for (size_t k = 1; k < row.size(); ++k)
            if (row[k].first == row[k - 1].first)
                throw std::runtime_error(std::string(who) + ": branch " + std::to_string(row[k].first) +
                                         " is given twice in one row");
    }
    // nothing set, or nothing left after a clear: no rebuild needed when there was nothing before
    const bool had = has_branch_params_;
    const bool has = !rows.empty();
    if (!had && !has) return;
    // the rows' Ybus patches, rebuilt with them (the caller's branch trips kept; the
    // implicit "none" follows the new row count). The rebuild must be accepted before anything
    // is replaced, so that a refused call leaves the session as it was: a kept topology whose
    // row count the injections changed since is refused by set_topology
    const bool keep = has_topology_ && !topology_implicit_;
    if (keep && has_injections_ && static_cast<int>(tripped_branches_per_scenario_.size()) != n_scenarios_)
        throw std::invalid_argument(std::string(who) + ": the topology (set_topology) has " +
                                    std::to_string(tripped_branches_per_scenario_.size()) + " rows, but "
                                    "set_injections() fixed " + std::to_string(n_scenarios_) + " scenarios: set "
                                    "the topology again first");
    const size_t n_implicit = has ? per_row.size()
                            : (has_injections_ ? static_cast<size_t>(n_scenarios_) : contingencies_.size());
    const std::vector<std::vector<int>> trips = keep
        ? tripped_branches_per_scenario_
        : std::vector<std::vector<int>>(n_implicit);
    std::vector<std::vector<BranchParamBlock>> previous = std::move(branch_params_);
    branch_params_    = std::move(per_row);
    has_branch_params_ = has;
    try {
        set_topology(trips);
    } catch (...) {
        branch_params_     = std::move(previous);
        has_branch_params_ = had;
        throw;
    }
    topology_implicit_ = !keep;
}

void ScenarioSweepSession::_append_branch_params(int r, Contingency& ctg) const
{
    if (!has_branch_params_ || r < 0 || static_cast<size_t>(r) >= branch_params_.size()) return;
    const double sqrt3 = std::sqrt(3.0);
    for (const BranchParamBlock& bp : branch_params_[static_cast<size_t>(r)]) {
        const int b = bp.first;
        // tripped by the row: its grid block went, the parameters do not matter
        if (std::find(ctg.tripped_branches.begin(), ctg.tripped_branches.end(), b) != ctg.tripped_branches.end())
            continue;
        const int f = h_branch_from_(b), t = h_branch_to_(b);
        if (f < 0 && t < 0) continue;   // in no matrix
        const std::complex<double> grid[4] = {
            std::complex<double>(static_cast<double>(h_yff_eff_(b).real()), static_cast<double>(h_yff_eff_(b).imag())),
            std::complex<double>(static_cast<double>(h_yft_eff_(b).real()), static_cast<double>(h_yft_eff_(b).imag())),
            std::complex<double>(static_cast<double>(h_ytf_eff_(b).real()), static_cast<double>(h_ytf_eff_(b).imag())),
            std::complex<double>(static_cast<double>(h_ytt_eff_(b).real()), static_cast<double>(h_ytt_eff_(b).imag()))};
        // subtracted from the row's Ybus: grid block - row block, on the entries the
        // branch stamps (lightsim2grid's YbusPolicy::Contingency::_append_param_coeffs)
        const auto add = [&ctg](int i, int j, std::complex<double> d) { ctg.triplets.push_back({i, j, d.real(), d.imag()}); };
        if (f >= 0) add(f, f, grid[0] - bp.second[0]);
        if (t >= 0) add(t, t, grid[3] - bp.second[3]);
        if (f >= 0 && t >= 0) {
            add(f, t, grid[1] - bp.second[1]);
            add(t, f, grid[2] - bp.second[2]);
        }
        // the row's own block: its flows and current check (a side's current base is the
        // nominal voltage of its bus, the other end's when it is Kron-reduced, as
        // BatchPfDriver::upload_branch_admittances)
        RowBranchBlock ob;
        ob.branch = b;
        ob.from = f;
        ob.to = t;
        for (int q = 0; q < 4; ++q) ob.y[q] = bp.second[static_cast<size_t>(q)];
        const int vn_or = f >= 0 ? f : t, vn_ex = t >= 0 ? t : f;
        ob.base_or_A = sn_mva_ * 1e6 / (sqrt3 * static_cast<double>(h_bus_vn_kv_(vn_or)) * 1e3);
        ob.base_ex_A = sn_mva_ * 1e6 / (sqrt3 * static_cast<double>(h_bus_vn_kv_(vn_ex)) * 1e3);
        ctg.own_branches.push_back(ob);
    }
    std::sort(ctg.own_branches.begin(), ctg.own_branches.end(),
              [](const RowBranchBlock& a, const RowBranchBlock& b) { return a.branch < b.branch; });
}

// =============================================================================
// set_contingency_sgens / _storages / _svcs / _hvdcs (lightsim2grid PR #292)
// =============================================================================
void ScenarioSweepSession::_set_more_off(Eigen::Ref<const BoolMat> mask, int n_el,
                                         std::vector<int> MoreTrips::*member, const char* who)
{
    const std::string name = std::string("ScenarioSweepSession::") + who;
    if (!has_trip_data_)
        throw std::runtime_error(name + ": this session has no element data (explicit-array/tuple mode, or a "
                                 "build without the lightsim2grid bridge)");
    if (mask.cols() != n_el)
        throw std::runtime_error(name + ": the mask has " + std::to_string(mask.cols()) + " columns, the grid " +
                                 std::to_string(n_el) + " such elements");
    if (mask.rows() <= 0) throw std::runtime_error(name + ": n_scenarios must be > 0");
    if (has_injections_ && static_cast<int>(mask.rows()) != n_scenarios_)
        throw std::runtime_error(name + ": row count must match set_injections()'s n_scenarios");
    more_off_.resize(static_cast<size_t>(mask.rows()));
    for (Eigen::Index r = 0; r < mask.rows(); ++r) {
        std::vector<int>& ids = more_off_[static_cast<size_t>(r)].*member;
        ids.clear();
        for (Eigen::Index c = 0; c < mask.cols(); ++c)
            if (mask(r, c)) ids.push_back(static_cast<int>(c));
    }
    has_more_off_ = false;
    for (const MoreTrips& t : more_off_) has_more_off_ = has_more_off_ || t.any();
    gen_off_dirty_ = true;
    // the rows' Ybus patches, rebuilt with them (the caller's branch trips kept; the
    // implicit "none" a previous mask filled in follows the new row count, as
    // set_contingency_shunts)
    const bool keep = has_topology_ && !topology_implicit_;
    const std::vector<std::vector<int>> trips = keep
        ? tripped_branches_per_scenario_
        : std::vector<std::vector<int>>(static_cast<size_t>(mask.rows()));
    if (has_branch_data_) {
        set_topology(trips);
        topology_implicit_ = !keep;
    }
}
void ScenarioSweepSession::set_contingency_sgens(Eigen::Ref<const BoolMat> mask)
{ _set_more_off(mask, trip_data_.n_sgen, &MoreTrips::sgens, "set_contingency_sgens"); }
void ScenarioSweepSession::set_contingency_storages(Eigen::Ref<const BoolMat> mask)
{ _set_more_off(mask, trip_data_.n_storage, &MoreTrips::storages, "set_contingency_storages"); }
void ScenarioSweepSession::set_contingency_svcs(Eigen::Ref<const BoolMat> mask)
{ _set_more_off(mask, trip_data_.n_svc, &MoreTrips::svcs, "set_contingency_svcs"); }
void ScenarioSweepSession::set_contingency_hvdcs(Eigen::Ref<const BoolMat> mask)
{ _set_more_off(mask, trip_data_.n_hvdc, &MoreTrips::hvdcs, "set_contingency_hvdcs"); }

std::pair<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>,
          Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
ScenarioSweepSession::more_trips_injection_delta() const
{
    using Mat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    const Eigen::Index n_rows = static_cast<Eigen::Index>(more_off_.size());
    const Eigen::Index n_bus = static_cast<Eigen::Index>(base_state_->n_bus);
    Mat dp = Mat::Zero(n_rows, n_bus), dq = Mat::Zero(n_rows, n_bus);
    const std::vector<int> none;
    for (Eigen::Index r = 0; r < n_rows; ++r) {
        const MoreTrips& t = more_off_[static_cast<size_t>(r)];
        if (!t.any()) continue;
        for (const auto& bd : element_trips::sbus_delta(trip_data_, none, none, gen_data_.bus, gen_data_.vreg_on,
                                                        gen_data_.target_q_mvar, &t)) {
            dp(r, bd.first) = bd.second.real() * trip_data_.sn_mva;
            dq(r, bd.first) = bd.second.imag() * trip_data_.sn_mva;
        }
    }
    return {dp, dq};
}

// What the batch cannot do yet leaves the row out (NaN, BATCH_UNSUPPORTED), not the whole batch
std::vector<std::string> ScenarioSweepSession::_row_unsupported_reasons() const
{
    std::vector<std::string> out(static_cast<size_t>(n_scenarios_));
    for (int r = 0; r < n_scenarios_; ++r) {
        std::string why;
        if (has_gen_off_ && r < gen_off_.rows())
            for (int g = 0; g < gen_data_.n_gen && why.empty(); ++g)
                if (gen_off_(r, g)) why = gen_contingency::gen_unsupported(gen_data_, g, phys_.compute_physical_violations, keep_final_jacobian_);
        if (why.empty() && has_more_off_ && static_cast<size_t>(r) < more_off_.size())
            why = element_trips::more_unsupported(trip_data_, more_off_[static_cast<size_t>(r)], phys_.compute_physical_violations);
        if (why.empty() && outer_ && has_shunt_off_ && static_cast<size_t>(r) < shunt_off_.size())
            for (int sh : shunt_off_[static_cast<size_t>(r)])
                if (trip_data_.shunt_regulating[static_cast<size_t>(sh)] && trip_data_.shunt_bus[static_cast<size_t>(sh)] >= 0) {
                    why = "disconnects shunt " + std::to_string(sh) + ", which regulates a voltage: the "
                          "ShuntVoltageControl loop owns its sections";
                    break;
                }
        // with the outer loops, a transformer a TransformerVoltageControl / PhaseControl loop
        // regulates is re-stamped from the GRID's parameters at each new tap (BranchControl):
        // the row's own would be undone (lightsim2grid leaves that row out too)
        if (why.empty() && outer_ && has_branch_params_ && base_ledger_ && !base_ledger_->bc_trafo.empty()
                && static_cast<size_t>(r) < branch_params_.size()) {
            const int n_lines = base_ledger_->bc_n_lines;
            const std::vector<int>* trips = (has_topology_ && static_cast<size_t>(r) < tripped_branches_per_scenario_.size())
                ? &tripped_branches_per_scenario_[static_cast<size_t>(r)] : nullptr;
            for (const BranchParamBlock& bp : branch_params_[static_cast<size_t>(r)]) {
                const int t = bp.first - n_lines;
                if (t < 0) continue;
                if (trips != nullptr && std::find(trips->begin(), trips->end(), bp.first) != trips->end()) continue;
                if (std::find(base_ledger_->bc_trafo.begin(), base_ledger_->bc_trafo.end(), t) == base_ledger_->bc_trafo.end())
                    continue;
                why = "changes the parameters of transformer " + std::to_string(t) + ", whose taps a "
                      "TransformerVoltageControl / PhaseControl loop regulates (it re-stamps the "
                      "transformer from the grid's parameters)";
                break;
            }
        }
        if (why.empty() && base_ledger_) {
            std::vector<int> gens;
            if (has_gen_off_ && r < gen_off_.rows())
                for (int g = 0; g < gen_data_.n_gen; ++g) if (gen_off_(r, g)) gens.push_back(g);
            static const std::vector<int> none;
            const bool have_more = has_more_off_ && static_cast<size_t>(r) < more_off_.size();
            why = gen_contingency::tripped_controllers_unsupported(*base_ledger_, gen_contingency::tripped_controllers(
                *base_ledger_, gens, have_more ? more_off_[static_cast<size_t>(r)].svcs : none,
                have_more ? more_off_[static_cast<size_t>(r)].hvdcs : none));
        }
        out[static_cast<size_t>(r)] = why;
    }
    return out;
}

// =============================================================================
// set_contingency_shunts / set_contingency_loads
// =============================================================================
void ScenarioSweepSession::set_contingency_shunts(Eigen::Ref<const BoolMat> mask)
{
    if (!has_trip_data_)
        throw std::runtime_error(
            "ScenarioSweepSession::set_contingency_shunts: this session has no element data "
            "(explicit-array/tuple mode, or a build without the lightsim2grid bridge). Shunt "
            "contingencies need a session built from a lightsim2grid grid.");
    if (mask.cols() != trip_data_.n_shunt)
        throw std::runtime_error(
            "ScenarioSweepSession::set_contingency_shunts: the mask has " + std::to_string(mask.cols()) +
            " columns but the grid has " + std::to_string(trip_data_.n_shunt) + " shunts");
    if (mask.rows() <= 0)
        throw std::runtime_error("ScenarioSweepSession::set_contingency_shunts: n_scenarios must be > 0");
    if (has_injections_ && static_cast<int>(mask.rows()) != n_scenarios_)
        throw std::runtime_error(
            "ScenarioSweepSession::set_contingency_shunts: row count must match set_injections()'s n_scenarios");
    shunt_off_.assign(static_cast<size_t>(mask.rows()), std::vector<int>());
    bool any = false;
    for (Eigen::Index r = 0; r < mask.rows(); ++r)
        for (Eigen::Index s = 0; s < mask.cols(); ++s)
            if (mask(r, s)) { shunt_off_[static_cast<size_t>(r)].push_back(static_cast<int>(s)); any = true; }
    has_shunt_off_ = any;
    // the rows' Ybus patches, rebuilt with them (the caller's branch trips kept; the
    // implicit "none" a previous mask filled in follows the new row count)
    const bool keep = has_topology_ && !topology_implicit_;
    const std::vector<std::vector<int>> trips = keep
        ? tripped_branches_per_scenario_
        : std::vector<std::vector<int>>(static_cast<size_t>(mask.rows()));
    set_topology(trips);
    topology_implicit_ = !keep;
}

void ScenarioSweepSession::set_contingency_loads(Eigen::Ref<const BoolMat> mask)
{
    if (!has_trip_data_)
        throw std::runtime_error(
            "ScenarioSweepSession::set_contingency_loads: this session has no element data "
            "(explicit-array/tuple mode, or a build without the lightsim2grid bridge). Load "
            "contingencies need a session built from a lightsim2grid grid.");
    if (mask.cols() != trip_data_.n_load)
        throw std::runtime_error(
            "ScenarioSweepSession::set_contingency_loads: the mask has " + std::to_string(mask.cols()) +
            " columns but the grid has " + std::to_string(trip_data_.n_load) + " loads");
    if (mask.rows() <= 0)
        throw std::runtime_error("ScenarioSweepSession::set_contingency_loads: n_scenarios must be > 0");
    if (has_injections_ && static_cast<int>(mask.rows()) != n_scenarios_)
        throw std::runtime_error(
            "ScenarioSweepSession::set_contingency_loads: row count must match set_injections()'s n_scenarios");
    load_off_ = mask;
    has_load_off_ = false;
    for (Eigen::Index r = 0; r < mask.rows() && !has_load_off_; ++r)
        for (Eigen::Index l = 0; l < mask.cols(); ++l)
            if (mask(r, l)) { has_load_off_ = true; break; }
}

// =============================================================================
// set_skipped_rows / clear_skipped_rows
// =============================================================================
void ScenarioSweepSession::set_skipped_rows(const std::vector<char>& mask)
{
    if (mask.empty())
        throw std::runtime_error(
            "ScenarioSweepSession::set_skipped_rows: n_scenarios must be > 0");
    if (has_injections_ && static_cast<int>(mask.size()) != n_scenarios_)
        throw std::runtime_error(
            "ScenarioSweepSession::set_skipped_rows: row count must match "
            "set_injections()'s n_scenarios");
    skip_rows_  = mask;
    has_skip_   = true;
    skip_dirty_ = true;
}

void ScenarioSweepSession::clear_skipped_rows()
{
    if (!has_skip_) return;
    skip_rows_.clear();
    has_skip_   = false;
    skip_dirty_ = true;
}

// =============================================================================
// set_limits
// =============================================================================
void ScenarioSweepSession::set_limits(
    Eigen::Ref<const RealVect> bus_vmin_kv,
    Eigen::Ref<const RealVect> bus_vmax_kv,
    Eigen::Ref<const RealVect> branch_limit_a1_ka,
    Eigen::Ref<const RealVect> branch_limit_a2_ka,
    int n_lines)
{
    const int n_bus = base_state_->n_bus;
    if (bus_vmin_kv.size() != n_bus || bus_vmax_kv.size() != n_bus)
        throw std::runtime_error(
            "ScenarioSweepSession::set_limits: bus_vmin_kv/bus_vmax_kv "
            "must have size n_bus");
    if (has_branch_data_) {
        const int n_bra = static_cast<int>(h_branch_from_.size());
        if (branch_limit_a1_ka.size() != n_bra || branch_limit_a2_ka.size() != n_bra)
            throw std::runtime_error(
                "ScenarioSweepSession::set_limits: branch_limit_a1_ka/"
                "branch_limit_a2_ka must have size n_branches");
    }

    h_bus_vmin_kv_ = bus_vmin_kv;
    h_bus_vmax_kv_ = bus_vmax_kv;
    h_branch_limit_a1_ka_ = branch_limit_a1_ka;
    h_branch_limit_a2_ka_ = branch_limit_a2_ka;
    n_lines_ = n_lines;
    has_limits_ = true;
    has_violations_result_ = false;
}

// =============================================================================
// set_violation_cutoffs  (set_violation_increase_thresholds)
// =============================================================================
void ScenarioSweepSession::set_violation_cutoffs(
    Eigen::Ref<const RealVect> bus_low_kv,
    Eigen::Ref<const RealVect> bus_high_kv,
    Eigen::Ref<const RealVect> branch_side1_ka,
    Eigen::Ref<const RealVect> branch_side2_ka)
{
    const bool none = bus_low_kv.size() == 0 && bus_high_kv.size() == 0 &&
                      branch_side1_ka.size() == 0 && branch_side2_ka.size() == 0;
    if (!none) {
        const int n_bus = base_state_->n_bus;
        if (bus_low_kv.size() != n_bus || bus_high_kv.size() != n_bus)
            throw std::invalid_argument(
                "ScenarioSweepSession::set_violation_cutoffs: bus_low_kv/bus_high_kv must have size n_bus");
        const Eigen::Index n_bra = has_branch_data_ ? static_cast<Eigen::Index>(h_branch_from_.size())
                                                    : branch_side1_ka.size();
        if (branch_side1_ka.size() != n_bra || branch_side2_ka.size() != n_bra)
            throw std::invalid_argument(
                "ScenarioSweepSession::set_violation_cutoffs: branch_side1_ka/branch_side2_ka "
                "must have size n_branches");
    }
    h_viol_cut_bus_low_kv_  = bus_low_kv;
    h_viol_cut_bus_high_kv_ = bus_high_kv;
    h_viol_cut_side1_ka_    = branch_side1_ka;
    h_viol_cut_side2_ka_    = branch_side2_ka;
    has_violations_result_ = false;
}

// =============================================================================
// run
// =============================================================================
void ScenarioSweepSession::run()
{
    const auto t_run0 = std::chrono::steady_clock::now();
    // Counted on entry, not on success: a run() that throws part-way may
    // already have swapped the batch source or overwritten the chunk
    // buffers, so a pending alias-mode backward (run_counter guard) must no
    // longer trust them -- nor the Jacobian of the previous forward.
    ++run_counter_;
    last_run_kept_jacobian_ = false;

    if (!has_injections_)
        throw std::runtime_error(
            "ScenarioSweepSession: call set_injections() before run()");

    if (has_gen_v_ && static_cast<int>(gen_v_.rows()) != n_scenarios_)
        throw std::runtime_error(
            "ScenarioSweepSession: set_gen_v()'s row count no longer "
            "matches set_injections()'s n_scenarios -- call set_gen_v() "
            "again after changing set_injections()");

    if (has_branch_params_ && static_cast<int>(branch_params_.size()) != n_scenarios_)
        throw std::runtime_error(
            "ScenarioSweepSession: set_line_parameters / set_trafo_parameters' row count no longer "
            "matches set_injections()'s n_scenarios -- set them again after changing set_injections()");

    if (has_topology_
            && static_cast<int>(contingencies_.size()) != n_scenarios_)
        throw std::runtime_error(
            "ScenarioSweepSession: set_topology()'s row count no longer "
            "matches set_injections()'s n_scenarios — call set_topology() "
            "again after changing set_injections()");

    if (handle_disconnected_grid_ &&
        strategy_type_ == ContingencySolverType::DirectBaseCaseFactors)
        throw std::runtime_error(
            "ScenarioSweepSession: handle_disconnected_grid is incompatible "
            "with the 'direct_base_case_factors' strategy (it reuses the unmasked "
            "base-case factors). Use 'direct_refactor_every' (default), "
            "'direct_iter0_only', or 'direct_refactor_every_n'.");

    const bool continuous = (scheduling_ == BatchScheduling::Continuous);
    if (continuous)   // before any allocation / cuDSS ANALYSIS
        check_continuous_scheduling(strategy_type_, nb_iter_, nb_iter_per_round_, tol_);
    check_tail_config(tail_config_);
    if (outer_) {
        auto refuse = [](const std::string& what) {
            throw std::runtime_error("ScenarioSweepSession: the outer loops do not support " + what + " yet");
        };
        check_outer_loops_scheduling("ScenarioSweepSession", continuous, nb_iter_per_round_);
        if (strategy_type_ != ContingencySolverType::DirectRefactorEvery)
            refuse("a strategy other than 'direct_refactor_every'");
        if (has_switches_ || has_vc_pins_ || has_vc_release_)
            refuse("the reactive-limit switches (set_pv_pq_switches / set_vc_controller_*)");
        if (phys_.compute_physical_violations) refuse("compute_physical_violations");
    }
    if (has_shunt_off_ && static_cast<int>(shunt_off_.size()) != n_scenarios_)
        throw std::runtime_error(
            "ScenarioSweepSession: set_contingency_shunts()'s row count no longer matches "
            "set_injections()'s n_scenarios -- call it again after changing set_injections()");

    if (has_more_off_ && static_cast<int>(more_off_.size()) != n_scenarios_)
        throw std::runtime_error(
            "ScenarioSweepSession: the row count of set_contingency_sgens / _storages / _svcs / _hvdcs no "
            "longer matches set_injections()'s n_scenarios -- call them again after changing set_injections()");

    if (has_load_off_ && static_cast<int>(load_off_.rows()) != n_scenarios_)
        throw std::runtime_error(
            "ScenarioSweepSession: set_contingency_loads()'s row count no longer matches "
            "set_injections()'s n_scenarios -- call it again after changing set_injections()");

    if (has_gen_off_ && static_cast<int>(gen_off_.rows()) != n_scenarios_)
        throw std::runtime_error(
            "ScenarioSweepSession: set_contingency_gens()'s row count no longer "
            "matches set_injections()'s n_scenarios -- call set_contingency_gens() "
            "again after changing set_injections()");

    if (has_skip_ && static_cast<int>(skip_rows_.size()) != n_scenarios_)
        throw std::runtime_error(
            "ScenarioSweepSession: set_skipped_rows()'s row count no longer "
            "matches set_injections()'s n_scenarios -- call set_skipped_rows() "
            "again after changing set_injections()");

    // Generator contingencies: derive what the mask needs -- the buses that
    // must own a reserved Vm column + Q equation (union over rows), the
    // per-row PV→PQ releases, the per-row slack participants taken out -- and
    // rebuild the base state whenever the reserved set differs from the
    // current one (mirrors lightsim2grid's _maybe_prepare_gen_contingency,
    // whose "n" warm-up solve rebuilds the sparsity each compute()).
    std::vector<int>              required;
    std::vector<std::vector<int>> row_pv_to_pq, row_slack_off;
    const std::vector<std::string> prev_unsupported = row_unsupported_;
    row_unsupported_ = _row_unsupported_reasons();
    _check_slack_weight_rows();
    _prepare_gen_contingency(required, row_pv_to_pq, row_slack_off);
    // Reactive-limit outer loop: the Vm-fixed buses a row solves as PQ join
    // the reserved switchable set, exactly like a generator contingency's.
    bool any_switch = false;
    if (has_switches_) {
        if (static_cast<int>(sw_to_pq_.size()) != n_scenarios_ ||
            static_cast<int>(sw_to_pv_.size()) != n_scenarios_)
            throw std::runtime_error(
                "ScenarioSweepSession: set_pv_pq_switches()'s row count no longer matches "
                "set_injections()'s n_scenarios -- call set_pv_pq_switches() again after "
                "changing set_injections()");
        std::set<int> req(required.begin(), required.end());
        for (int r = 0; r < n_scenarios_; ++r) {
            std::vector<int>& to_pq = row_pv_to_pq[static_cast<size_t>(r)];
            for (int b : sw_to_pq_[static_cast<size_t>(r)]) {
                to_pq.push_back(b);
                if (base_ledger_->vm_col_of_bus[static_cast<size_t>(b)] < 0 &&
                    base_ledger_->q_row_of_bus[static_cast<size_t>(b)] < 0)
                    req.insert(b);
            }
            std::sort(to_pq.begin(), to_pq.end());
            to_pq.erase(std::unique(to_pq.begin(), to_pq.end()), to_pq.end());
            if (!sw_to_pq_[static_cast<size_t>(r)].empty() || !sw_to_pv_[static_cast<size_t>(r)].empty())
                any_switch = true;
        }
        required.assign(req.begin(), req.end());
    }
    if (has_vc_pins_) {
        if (static_cast<int>(sw_vc_pins_.size()) != n_scenarios_)
            throw std::runtime_error(
                "ScenarioSweepSession: set_vc_controller_pins()'s row count no longer matches "
                "set_injections()'s n_scenarios -- call set_vc_controller_pins() again after "
                "changing set_injections()");
        for (const auto& v : sw_vc_pins_) if (!v.empty()) { any_switch = true; break; }
    }
    if (has_v_init_ && v_init_rows_ != n_scenarios_)
        throw std::runtime_error(
            "ScenarioSweepSession: set_v_init_from_ptr()'s row count no longer matches "
            "set_injections()'s n_scenarios -- call it again after changing set_injections()");
    if (has_vc_release_) {
        if (static_cast<int>(sw_vc_release_.size()) != n_scenarios_)
            throw std::runtime_error(
                "ScenarioSweepSession: set_vc_controller_releases()'s row count no longer matches "
                "set_injections()'s n_scenarios -- call it again after changing set_injections()");
        for (const auto& v : sw_vc_release_) if (!v.empty()) { any_switch = true; break; }
    }
    const int want_ref = _wanted_reference_bus();
    // the outer loops' ledger carries its own switchable buses: nothing to rebuild, and a
    // generator contingency may only release one of them
    if (outer_ && !required.empty()) {
        for (int r = 0; r < n_scenarios_; ++r) {
            auto& to_pq = row_pv_to_pq[static_cast<size_t>(r)];
            for (int b : to_pq)
                if (std::binary_search(required.begin(), required.end(), b)) {
                    row_unsupported_[static_cast<size_t>(r)] =
                        "releases bus " + std::to_string(b) + ", which the outer loops' ledger has not reserved";
                    break;
                }
            if (!row_unsupported_[static_cast<size_t>(r)].empty()) {
                to_pq.clear();
                row_slack_off[static_cast<size_t>(r)].clear();
            }
        }
        required.clear();
    }
    // a row's status is settled with its masks: a change means a new source
    if (row_unsupported_ != prev_unsupported) topology_dirty_ = true;
    // the controllers each row trips; a change is a new source as well
    bool want_vc_trip = false;
    {
        std::vector<std::vector<int>> vc_trips(static_cast<size_t>(n_scenarios_));
        if (base_ledger_ && (has_gen_off_ || has_more_off_)) {
            static const std::vector<int> none;
            for (int r = 0; r < n_scenarios_; ++r) {
                if (!row_unsupported_[static_cast<size_t>(r)].empty()) continue;
                std::vector<int> gens;
                if (has_gen_off_ && r < gen_off_.rows())
                    for (int g = 0; g < gen_data_.n_gen; ++g) if (gen_off_(r, g)) gens.push_back(g);
                const bool have_more = has_more_off_ && static_cast<size_t>(r) < more_off_.size();
                vc_trips[static_cast<size_t>(r)] = gen_contingency::tripped_controllers(
                    *base_ledger_, gens, have_more ? more_off_[static_cast<size_t>(r)].svcs : none,
                    have_more ? more_off_[static_cast<size_t>(r)].hvdcs : none);
                want_vc_trip = want_vc_trip || !vc_trips[static_cast<size_t>(r)].empty();
            }
        }
        if (vc_trips != row_vc_tripped_) { row_vc_tripped_ = std::move(vc_trips); topology_dirty_ = true; }
    }
    if (!outer_ && (required != reserved_buses_ || want_ref != ref_bus_ || want_vc_trip != reserved_vc_trip_)) {
        reserved_vc_trip_ = want_vc_trip;
        ref_bus_ = want_ref;
        _build_base_state(required);
    }
    row_pv_to_pq_ = row_pv_to_pq;

    if (any_switch && strategy_type_ == ContingencySolverType::DirectBaseCaseFactors)
        throw std::runtime_error(
            "ScenarioSweepSession: set_pv_pq_switches / set_vc_controller_pins are "
            "incompatible with the 'direct_base_case_factors' strategy (it reuses the base-case factors, which "
            "cannot switch a bus between PV and PQ per row). Use 'direct_refactor_every' "
            "(default), 'direct_iter0_only', or 'direct_refactor_every_n'.");
    if ((has_gen_off_ || has_more_off_) &&
        strategy_type_ == ContingencySolverType::DirectBaseCaseFactors) {
        bool any_effect = !reserved_buses_.empty();
        for (const auto& v : row_slack_off) if (!v.empty()) { any_effect = true; break; }
        if (any_effect)
            throw std::runtime_error(
                "ScenarioSweepSession: set_contingency_gens is incompatible with "
                "the 'direct_base_case_factors' strategy (it reuses the base-case "
                "factors, which cannot release a bus' voltage pinning per row). "
                "Use 'direct_refactor_every' (default), 'direct_iter0_only', or "
                "'direct_refactor_every_n'.");
    }

    // -------------------------------------------------------------------------
    // Cold / warm / hot path selection against the live driver. Decided first:
    // the per-row flags of contingencies_ (disconnected, masked_buses,
    // stranded_groups) are an OUTPUT of the source build, so they are only
    // reset -- and recomputed by the new source -- when a source is built. A
    // hot run keeps the source, hence the flags, of the last cold/warm run
    // (get_disconnected(), n_disconnected, get_row_stranded_vc_groups()).
    // -------------------------------------------------------------------------
    const ScenarioSweepDriverConfig cfg = _current_config();
    // The continuous schedule reuses its driver too (each solve() reloads every
    // slot from the source), except with the outer loops, whose repeated runs on
    // one driver are not tested yet. BatchPowerFlow's continuous backward
    // rebuilds J from the live source, so it refuses any forward in between
    // (run_counter), hot ones included.
    const bool cold = !solver_ || cfg != driver_cfg_ || (continuous && outer_);
    const bool warm = !cold && (topology_dirty_ || gen_off_dirty_ || skip_dirty_ || switches_dirty_);
    const bool new_source = cold || warm;

    if (new_source && !has_topology_) {
        // Default: no branches tripped for any scenario (pure injection sweep).
        contingencies_.assign(static_cast<size_t>(n_scenarios_), Contingency{});
        tripped_branches_per_scenario_.assign(
            static_cast<size_t>(n_scenarios_), std::vector<int>{});
        ++topology_generation_;
    }

    // Per-row state a new batch source computes from scratch: reset the
    // disconnected flags from any previous run() (contingencies_ is mutated
    // in place across runs, and the connectivity checks only ever set them)
    // and re-derive the per-row PV pins -- every reserved bus stays PV
    // (identity Q row) except the ones this row turned PQ; nothing reserved
    // → nothing to pin. A hot run has the same mask, hence the same pins, as
    // the live source, so it leaves all of this alone.
    auto reset_rows = [&]() {
        for (size_t r = 0; r < contingencies_.size(); ++r) {
            Contingency& ctg = contingencies_[r];
            ctg.disconnected = false;
            ctg.masked_buses.clear();
            ctg.stranded_groups.clear();
            ctg.pinned_buses.clear();
            ctg.vm_reseed.clear();
            ctg.vc_pinned_ctrl.clear();
            ctg.vc_released.clear();
            if (has_vc_release_) ctg.vc_released = sw_vc_release_[r];
            ctg.skip = (has_skip_ && skip_rows_[r] != 0) || !row_unsupported_[r].empty();
            ctg.vc_tripped = row_vc_tripped_[r];
        }
        // (the outer loops pin the switchable buses per slot themselves)
        if (!reserved_buses_.empty() && !outer_) {
            for (int r = 0; r < n_scenarios_; ++r) {
                const std::vector<int>& to_pq = row_pv_to_pq[static_cast<size_t>(r)];
                std::vector<int>& pinned = contingencies_[static_cast<size_t>(r)].pinned_buses;
                for (int b : reserved_buses_)
                    if (!std::binary_search(to_pq.begin(), to_pq.end(), b)) pinned.push_back(b);
            }
        }

        // Reactive-limit outer loop: a PQ bus a row holds PV again -- its Q
        // row pinned, |V| re-seeded to the value the machine regulates.
        if (has_switches_) {
            for (int r = 0; r < n_scenarios_; ++r) {
                Contingency& ctg = contingencies_[static_cast<size_t>(r)];
                for (const auto& bv : sw_to_pv_[static_cast<size_t>(r)]) {
                    ctg.pinned_buses.push_back(bv.first);
                    ctg.vm_reseed.push_back(bv);
                }
            }
        }
        // ... and the VoltageControl controllers held at a fixed Q: lightsim2grid's held
        // ones on every row that does not release them, then the caller's
        if (!outer_ && (has_vc_pins_ || base_state_->has_vc_held))
            for (int r = 0; r < n_scenarios_; ++r)
                contingencies_[static_cast<size_t>(r)].vc_pinned_ctrl = _row_vc_pins(r);
    };
    if (new_source) reset_rows();

    const int n_bus = base_state_->n_bus;

    // -------------------------------------------------------------------------
    // Canonical per-unit Sbus on the device (ORIGINAL row order). The numpy
    // path builds it on the host from the MW/MVAr matrices and uploads it
    // once per changed injection; the device path (set_injections_device)
    // already filled it. The batch source gathers it into active-slot order
    // below, whatever the path.
    // -------------------------------------------------------------------------
    t_sbus_build_ms_ = 0.;
    if (injections_dirty_ && !injections_on_device_) {
        auto t_sbus_start = std::chrono::steady_clock::now();
        std::vector<cudaComplexType> h_Sbus_all(
            static_cast<size_t>(n_scenarios_) * static_cast<size_t>(n_bus));
        const double inv_sn = 1.0 / sn_mva_;
        for (int s = 0; s < n_scenarios_; ++s) {
            for (int b = 0; b < n_bus; ++b) {
                h_Sbus_all[static_cast<size_t>(s) * n_bus + b] =
                    CudaFunHelper::my_make_cuComplex(
                        static_cast<cuda_real_type>(p_mw_(s, b)   * inv_sn),
                        static_cast<cuda_real_type>(q_mvar_(s, b) * inv_sn));
            }
        }
        upload_h2d(dev_->d_Sbus_orig, h_Sbus_all.data(), h_Sbus_all.size(),
                   static_cast<cudaStream_t>(base_state_->cs));
        base_state_->cs.synchronize();
        t_sbus_build_ms_ = ms_since(t_sbus_start);
    }
    if (dev_->d_Sbus_orig.size() != static_cast<size_t>(n_scenarios_) * n_bus)
        throw std::runtime_error(
            "ScenarioSweepSession: injection buffer size does not match "
            "n_scenarios x n_bus (call set_injections() again)");

    // A warm run keeps the live driver's chunk capacity, which the cold run
    // sized for ITS active rows. If this topology leaves many more rows
    // active (e.g. the cold run had most rows islanded or skipped), that
    // capacity would split them into far more chunks than a fresh driver
    // would use -- rebuild the driver instead once it would take more than
    // twice a fresh driver's chunk count (a small growth is cheaper served by
    // one extra chunk than by a new cuDSS analysis). fixed_batch_capacity
    // keeps batch_size verbatim, so it never needs this.
    bool build_driver = cold;
    if (warm) {
        // New topology / generator mask on the live driver: rebuild only the
        // source (CPU connectivity + patches + H→D of those) at the driver's
        // capacity; no analysis, no allocation of the chunk buffers.
        const int live_capacity = solver_->batch_size_;
        ScenarioSweepBatch source(
            contingencies_,
            Ybus_rm_.outerIndexPtr(),
            Ybus_rm_.innerIndexPtr(),
            Ybus_rm_,
            batch_size_,
            mask_cfg_,
            handle_disconnected_grid_,
            GenVOverride{},
            /*forced_batch_size=*/live_capacity);
        int n_active = 0;
        for (const auto& ctg : contingencies_)
            if (!ctg.disconnected) ++n_active;
        const int chunks_live  = (n_active + live_capacity - 1) / live_capacity;
        const int chunks_fresh = (n_active + batch_size_ - 1) / batch_size_;
        // keep_final_jacobian needs ONE chunk: rebuild whenever a fresh driver
        // would give it one and the live capacity would not (the forward
        // would otherwise refuse a batch_size that is already large enough).
        const bool too_many_chunks =
            chunks_live > 2 * chunks_fresh
            || (keep_final_jacobian_ && chunks_live > 1 && chunks_fresh <= 1);
        // Continuous: S = min(batch_size, active rows) slots, no chunks. Fewer
        // active rows than S: the extra slots run the base case; more than S
        // while batch_size allows more: a fresh driver would have more slots.
        const bool too_few_slots = std::min(batch_size_, n_active) > live_capacity;
        if (continuous ? too_few_slots : (!fixed_batch_capacity_ && too_many_chunks)) {
            build_driver = true;
            reset_rows();          // the cold source below recomputes them
        } else {
            solver_->replace_source(std::move(source));
            used_batch_size_ = live_capacity;
            solver_->mark_reused(/*hot=*/false);
            ++source_build_counter_;
        }
    }

    if (build_driver) {
        // Host preprocessing (resolve_indices + connectivity/masking +
        // build_flat_patches), mutates contingencies_ in-place so the
        // disconnected flags are observable below. gen_v is set afterwards
        // through the same setter every path uses.
        ScenarioSweepBatch source(
            contingencies_,
            Ybus_rm_.outerIndexPtr(),
            Ybus_rm_.innerIndexPtr(),
            Ybus_rm_,
            batch_size_,
            mask_cfg_,
            handle_disconnected_grid_,
            GenVOverride{},
            /*forced_batch_size=*/fixed_batch_capacity_ ? batch_size_ : 0);
        // Continuous: batch_size_ slots, never more than the simulated rows.
        used_batch_size_ = continuous ? std::max(1, std::min(batch_size_, source.n_active()))
                                      : source.used_batch_size();

        // New driver: allocation, block-diagonal structure, cuDSS ANALYSIS.
        // Free the old one first so the two never coexist on the device.
        solver_.reset();
        solver_ = std::make_unique<ScenarioSweepSolver>(
            *base_state_,
            std::move(source),
            n_scenarios_,
            used_batch_size_,
            nb_iter_,
            strategy_type_,
            refactor_period_,
            reordering_alg_,
            matching_alg_,
            pivot_epsilon_alg_,
            ir_n_steps_,
            scaling_max_voltage_change_,
            max_dVa_,
            max_dVm_,
            scheduling_,
            nb_iter_per_round_,
            tol_,
            linear_solver_,
            own_lu_config_,
            diagnostics_config_);
        driver_cfg_ = cfg;
        ++driver_build_counter_;
        ++source_build_counter_;
    } else if (!warm) {
        // Hot: only injections / gen_v changed (or nothing at all).
        solver_->mark_reused(/*hot=*/true);
    }

    // Sbus rows: original order → active slots, one gather on every path.
    const cudaStream_t scs = static_cast<cudaStream_t>(solver_->cs);
    solver_->source_.set_sbus_from_orig(
        thrust::raw_pointer_cast(dev_->d_Sbus_orig.data()), scs);
    // ... and so are the rows' own starting voltages, when given
    if (has_v_init_)
        solver_->source_.set_v_init_from_orig(
            thrust::raw_pointer_cast(dev_->d_V_init_orig.data()),
            thrust::raw_pointer_cast(base_state_->d_V_base.data()), scs);
    else
        solver_->source_.clear_v_init();

    // gen_v override: (re)applied whenever the source is new or gen_v changed.
    if (cold || warm || gen_v_dirty_) {
        if (!has_gen_v_) {
            solver_->source_.clear_gen_v();
        } else if (gen_v_on_device_) {
            solver_->source_.set_gen_v_from_orig(
                thrust::raw_pointer_cast(dev_->d_gen_v_orig.data()),
                dev_->gen_v_n_gen, dev_->gv_active_cols, dev_->gv_active_bus,
                dev_->gv_active_group, scs);
        } else {
            solver_->source_.set_gen_v(
                build_gen_v_override(gen_v_, gen_bus_, h_is_vm_fixed_bus_, h_vc_group_of_bus_), scs);
        }
    }

    // Per-row distributed slack on the live source: the generator
    // contingencies' weights (a new source has none yet) and, with
    // redistribute_slack, the pre-pass of what each row loses -- recomputed on
    // every run, since it reads the injections (a hot change) as well as the
    // masks and generator mask of the live source.
    if (redistribute_slack_ && (has_ext_sat_ || has_ext_lost_))
        throw std::runtime_error(
            "ScenarioSweepSession: redistribute_slack and set_external_slack_saturation / "
            "set_external_lost_p are exclusive (the pre-pass runs here, or the caller ran it).");
    if (redistribute_slack_) {
        _check_redistribute_slack();
        slack_rows_ = _slack_prepass();
    } else if (has_ext_lost_) {
        if (!outer_)
            throw std::runtime_error(
                "ScenarioSweepSession: set_external_lost_p is only for the outer loops.");
        if (static_cast<int>(ext_lost_p_mw_.size()) != n_scenarios_)
            throw std::runtime_error(
                "ScenarioSweepSession: set_external_lost_p()'s row count no longer matches "
                "set_injections()'s n_scenarios.");
        slack_rows_.clear();
        row_lost_p_mw_ = ext_lost_p_mw_;
    } else if (has_ext_sat_) {
        if (static_cast<int>(ext_sat_units_.size()) != n_scenarios_)
            throw std::runtime_error(
                "ScenarioSweepSession: set_external_slack_saturation()'s row count no longer "
                "matches set_injections()'s n_scenarios.");
        if (base_state_->n_slack <= 0)
            throw std::runtime_error(
                "ScenarioSweepSession: set_external_slack_saturation needs the distributed slack.");
        slack_rows_.assign(ext_sat_units_.size(), slack_redistribution::RowResult{});
        for (size_t r = 0; r < ext_sat_units_.size(); ++r)
            slack_rows_[r].saturated_units = ext_sat_units_[r];
    } else {
        slack_rows_.clear();
        row_lost_p_mw_.clear();
    }
    // with the outer loops, the pre-pass only measured what each row loses (row_lost_p_mw_)
    const bool rd_active = (redistribute_slack_ && !outer_) || has_ext_sat_;
    // the rows' own weights (set_gen_slack_weights) are values only: every run sets them
    const bool weights_rows = !slack_w_rows_.empty() && !outer_;
    if (cold || warm || rd_active || rd_applied_ || weights_rows || slack_w_applied_) {
        std::vector<cuda_real_type> w_rows;
        std::vector<std::vector<std::pair<int, double>>> dp_rows;
        if (rd_active) {
            const auto gen_off = [this](int r, int g) {
                return has_gen_off_ && g < gen_off_.cols() && gen_off_(r, g);
            };
            w_rows = slack_redistribution::build_row_weights(
                slack_rd_, slack_rows_, n_scenarios_, gen_off, n_bus,
                base_state_->h_slack_bus, base_state_->h_slack_w, _reference_bus(),
                [this](int r, int s) { return _row_trips(r, &MoreTrips::storages, s); },
                weights_rows ? &slack_w_rows_ : nullptr);
            dp_rows.resize(slack_rows_.size());
            for (size_t r = 0; r < slack_rows_.size(); ++r) dp_rows[r] = slack_rows_[r].dp_pu;
        } else {
            w_rows = _row_slack_weights(row_slack_off);
        }
        solver_->source_.set_slack_redistribution(w_rows, base_state_->n_slack, dp_rows,
                                                  base_state_->n_slack, solver_->batch_size_, scs);
        rd_applied_ = rd_active;
        slack_w_applied_ = weights_rows;
    }

    // the controllers each row has lost: tripped, or on a bus it masks
    if (!outer_ && reserved_vc_trip_) {
        std::vector<std::vector<std::pair<int, double>>> lost(static_cast<size_t>(n_scenarios_));
        for (int r = 0; r < n_scenarios_; ++r) {
            const Contingency& ctg = contingencies_[static_cast<size_t>(r)];
            lost[static_cast<size_t>(r)] = gen_contingency::held_by_value(
                *base_ledger_, gen_contingency::lost_controllers(*base_ledger_, row_vc_tripped_[static_cast<size_t>(r)],
                                                                 ctg.masked_buses),
                ctg.vc_pinned_ctrl);
        }
        solver_->source_.set_vc_hold(base_state_->n_vc_ctrl, lost, solver_->batch_size_, scs);
    }
    // the lines in AC emulation each row trips (the outer loops own the slots' regimes)
    if (!outer_ && base_state_->n_hvdc > 0) {
        std::vector<std::vector<int>> droop_off(static_cast<size_t>(n_scenarios_));
        if (has_more_off_)
            for (size_t r = 0; r < more_off_.size(); ++r)
                if (row_unsupported_[r].empty() && !more_off_[r].hvdcs.empty())
                    droop_off[r] = element_trips::droop_entries(base_state_->h_hvdc_id, more_off_[r].hvdcs);
        solver_->source_.set_hvdc_off(base_state_->h_hvdc_status, droop_off, solver_->batch_size_, scs);
    }

    // Per-run knobs that need no rebuild.
    solver_->nb_iter_             = nb_iter_;
    solver_->keep_final_jacobian_ = keep_final_jacobian_;
    solver_->nb_iter_per_round_   = nb_iter_per_round_;
    solver_->tol_                 = tol_;
    solver_->tail_                = tail_config_;

    // compute_limit_violations: the fused per-chunk kernel needs branch
    // admittances + limits on device BEFORE solve() runs its chunk loop
    // (unlike compute_flows(), which uploads AFTER solve() and only for
    // callers who explicitly want full flows). Mirrors
    // ContingencyAnalysisSession::run() exactly; the admittances are uploaded
    // once per driver, the limits (which reset the per-row sentinels) every run.
    double t_admittance_upload_ms = 0.;
    double t_limits_setup_ms      = 0.;
    if (compute_limit_violations_) {
        if (!has_branch_data_)
            throw std::runtime_error(
                "ScenarioSweepSession: compute_limit_violations requires "
                "set_branch_data() to have been called first.");
        if (!has_limits_)
            throw std::runtime_error(
                "ScenarioSweepSession: compute_limit_violations requires "
                "set_limits() to have been called first.");

        if (!solver_->_has_branch_admittances) {
            solver_->upload_branch_admittances(
                h_branch_from_, h_branch_to_, h_yff_eff_, h_yft_eff_, h_ytf_eff_, h_ytt_eff_,
                h_bus_vn_kv_, sn_mva_);
            t_admittance_upload_ms = solver_->branch_data_upload_ms();
        }

        solver_->set_violation_limits(
            h_bus_vmin_kv_, h_bus_vmax_kv_,
            h_branch_limit_a1_ka_, h_branch_limit_a2_ka_,
            violation_tol_, violation_rel_tol_, violation_capacity_, n_lines_);
        solver_->set_violation_cutoffs(h_viol_cut_bus_low_kv_, h_viol_cut_bus_high_kv_,
                                       h_viol_cut_side1_ka_, h_viol_cut_side2_ka_);
        t_limits_setup_ms = solver_->violation_setup_ms();
    } else {
        // The driver outlives the flag: a previous run's set_violation_limits
        // left the fused check armed, so disarm it explicitly.
        solver_->_fused_violations_enabled = false;
    }

    // Post-solve physical checks (compute_physical_violations / compute_hvdc_p_
    // violations). Called on EVERY run, like the limits above: it is what
    // resets the per-row sentinels on a reused driver. The generator mask
    // (a generator this row disconnects leaves its bus' summed capability)
    // travels as a device uint8 copy of gen_off_, refreshed whenever it changed.
    const unsigned char* d_gen_off_ptr = nullptr;
    int n_gen_off = 0;
    if (phys_.compute_physical_violations && has_gen_off_) {
        n_gen_off = static_cast<int>(gen_off_.cols());
        const size_t want = static_cast<size_t>(n_scenarios_) * static_cast<size_t>(n_gen_off);
        if (cold || warm || gen_off_dirty_ || dev_->d_gen_off.size() != want
                || dev_->gen_off_n_gen != n_gen_off) {
            std::vector<unsigned char> h(want, 0);
            for (int r = 0; r < n_scenarios_; ++r)
                for (int g = 0; g < n_gen_off; ++g)
                    h[static_cast<size_t>(r) * n_gen_off + g] = gen_off_(r, g) ? 1 : 0;
            dev_->d_gen_off.assign(h.begin(), h.end());
            dev_->gen_off_n_gen = n_gen_off;
        }
        d_gen_off_ptr = thrust::raw_pointer_cast(dev_->d_gen_off.data());
    }
    // redistribute_slack: a unit the pre-pass moved is checked at its new
    // set-point, and one it saturated takes no share (upstream's GenPCheck)
    RealMatRM rd_targets;
    std::vector<unsigned char> rd_ns_gen, rd_ns_sto;
    const bool rd_gp = redistribute_slack_ && phys_.compute_physical_violations &&
        gen_p_check_inputs(slack_rd_, slack_rows_, phys_.gen_p_plan.el_type, phys_.gen_p_plan.el_id,
                           gen_p_targets_, rd_targets, rd_ns_gen, rd_ns_sto);
    const RealMatRM* gp_targets = (rd_gp && rd_targets.size() > 0) ? &rd_targets : &gen_p_targets_;
    // the release plan's entries of the SVCs a row trips (a standby one's automaton) leave it
    int gr_skip_cols = gen_pv_release_row_skip_cols_;
    std::vector<unsigned char> gr_skip;
    if (phys_.compute_physical_violations)
        gr_skip = release_skip_with_svc_trips(phys_.gen_pv_release_plan, n_scenarios_, gen_pv_release_row_skip_,
                                              gen_pv_release_row_skip_cols_,
                                              [this](int r, int s) { return _row_trips(r, &MoreTrips::svcs, s); },
                                              gr_skip_cols);
    const bool gr_skip_dirty = gen_pv_release_row_skip_dirty_ || cold || gr_skip != gr_skip_last_;
    const physical_checks::SetupTimes t_phys = physical_checks::before_solve(
        phys_, *solver_, "ScenarioSweepSession", violation_tol_, sn_mva_,
        base_state_->timings.converged, d_gen_off_ptr, n_gen_off,
        physical_checks::RowTargets{gp_targets, gen_p_targets_dirty_ || rd_gp || rd_gp_last_,
                                    &gen_pv_release_targets_, gen_pv_release_targets_dirty_,
                                    &bus_q_row_skip_, bus_q_row_skip_cols_,
                                    bus_q_row_skip_dirty_ || cold,
                                    &gr_skip, gr_skip_cols, gr_skip_dirty});
    // The targets (and skip masks) reached the driver only if the checks ran
    // their setup: with them off, keep the flags so turning them back on on
    // this same driver uploads what changed meanwhile.
    if (phys_.compute_physical_violations) {
        solver_->upload_gen_p_no_share(rd_ns_gen, slack_rd_.n_gen, rd_ns_sto, slack_rd_.n_sto);
        // the weights the rows share the slack with (set_gen_slack_weights): their machines' shares,
        // uploaded when they changed or the driver is new (it keeps them across runs)
        if (slack_w_rows_dirty_ || cold) solver_->upload_gen_p_row_weights(slack_w_rows_);
        slack_w_rows_dirty_ = false;
        rd_gp_last_ = rd_gp;
        gen_p_targets_dirty_ = false;
        gen_pv_release_targets_dirty_ = false;
        bus_q_row_skip_dirty_ = false;
        gen_pv_release_row_skip_dirty_ = false;
        gr_skip_last_ = std::move(gr_skip);
    }

    // The outer loops: the model decides on every row; it starts the rows' loops
    // from their own generator set-points.
    solver_->outer_hook_ = outer_.get();
    if (outer_) outer_->set_diagnostics(diagnostics_config_);
    // gradients through the loops: each row's last control state is kept (the adjoint of its
    // last inner solve, every decision of its loops held, as lightsim2grid)
    solver_->keep_outer_adjoint_ = outer_ && keep_final_jacobian_;
    if (outer_) {
        std::vector<double> gp;
        if (gen_p_rows_.size() > 0 && gen_p_rows_.rows() == n_scenarios_)
            gp.assign(gen_p_rows_.data(), gen_p_rows_.data() + gen_p_rows_.size());
        outer_->set_row_targets(n_scenarios_, std::move(gp), {});
        // ... and what else the rows change, as their loops see it
        outer::RowOverrides ov;
        const int n_gen = static_cast<int>(gen_bus_.size());
        if (handle_disconnected_grid_) {
            ov.masked.resize(static_cast<size_t>(n_scenarios_));
            for (int r = 0; r < n_scenarios_; ++r)
                ov.masked[static_cast<size_t>(r)] = contingencies_[static_cast<size_t>(r)].masked_buses;
        }
        // the branches each row opens (a transformer it opens holds nothing in its Ybus)
        if (contingencies_.size() == static_cast<size_t>(n_scenarios_)) {
            ov.branch_off.resize(static_cast<size_t>(n_scenarios_));
            for (int r = 0; r < n_scenarios_; ++r)
                ov.branch_off[static_cast<size_t>(r)] = contingencies_[static_cast<size_t>(r)].tripped_branches;
        }
        ov.vc_tripped = row_vc_tripped_;
        if (has_gen_off_ && gen_off_.rows() == n_scenarios_) {
            ov.gen_off.assign(static_cast<size_t>(n_scenarios_) * gen_off_.cols(), 0);
            for (int r = 0; r < n_scenarios_; ++r)
                for (Eigen::Index g = 0; g < gen_off_.cols(); ++g)
                    ov.gen_off[static_cast<size_t>(r) * gen_off_.cols() + g] = gen_off_(r, g) ? 1 : 0;
            ov.pq_buses = row_pv_to_pq_;
        }
        if (has_more_off_) {
            ov.pq_buses = row_pv_to_pq_;
            ov.hvdc_off.resize(more_off_.size());
            for (size_t r = 0; r < more_off_.size(); ++r) ov.hvdc_off[r] = more_off_[r].hvdcs;
            bool any_storage = false;
            for (const MoreTrips& t : more_off_) any_storage = any_storage || !t.storages.empty();
            if (any_storage) {
                const size_t n_sto = static_cast<size_t>(trip_data_.n_storage);
                ov.storage_off.assign(static_cast<size_t>(n_scenarios_) * n_sto, 0);
                for (size_t r = 0; r < more_off_.size(); ++r)
                    for (int st : more_off_[r].storages) ov.storage_off[r * n_sto + static_cast<size_t>(st)] = 1;
            }
        }
        if (has_load_off_ && load_off_.rows() == n_scenarios_) {
            ov.load_off.assign(static_cast<size_t>(n_scenarios_) * load_off_.cols(), 0);
            for (int r = 0; r < n_scenarios_; ++r)
                for (Eigen::Index l = 0; l < load_off_.cols(); ++l)
                    ov.load_off[static_cast<size_t>(r) * load_off_.cols() + l] = load_off_(r, l) ? 1 : 0;
        }
        if (has_gen_v_ && gen_v_.rows() == n_scenarios_ && gen_v_.cols() == n_gen) {
            ov.gen_vm.resize(static_cast<size_t>(n_scenarios_) * n_gen);
            for (int r = 0; r < n_scenarios_; ++r)
                for (int g = 0; g < n_gen; ++g) ov.gen_vm[static_cast<size_t>(r) * n_gen + g] = gen_v_(r, g);
            // the groups' v_set the rows' gen_v drives (build_gen_v_override's columns)
            const GenVOverride gvo = build_gen_v_override(gen_v_, gen_bus_, h_is_vm_fixed_bus_, h_vc_group_of_bus_);
            const int n_grp = base_state_->n_vc_grp;
            if (gvo.has_vc_columns() && n_grp > 0) {
                const int k = gvo.k_active();
                ov.vc_v_set.assign(static_cast<size_t>(n_scenarios_) * n_grp, std::numeric_limits<double>::quiet_NaN());
                for (int r = 0; r < n_scenarios_; ++r)
                    for (int j = 0; j < k; ++j) {
                        const int grp = gvo.h_active_vc_group[static_cast<size_t>(j)];
                        const double val = static_cast<double>(gvo.h_gen_v_all[static_cast<size_t>(r) * k + j]);
                        if (grp >= 0 && std::isfinite(val)) ov.vc_v_set[static_cast<size_t>(r) * n_grp + grp] = val;
                    }
            }
        }
        // ... and what it loses, for its DistributedSlack loop to share (redistribute_slack)
        ov.lost_p_mw = row_lost_p_mw_;
        // ... and the weights it shares the slack with (set_gen_slack_weights): only those that act --
        // not a row the batch leaves out (never solved), nor a unit the row disconnects (it takes
        // no share, as without the outer loops). The model refuses a positive weight to a unit
        // that cannot take part in the grid's slack (lightsim2grid's rule under outer loops, which
        // refuses those two too: gpusim2grid follows its rule without the outer loops there), and
        // a row left with none of its own resumes like the others.
        const auto dense_w = [this](const SlackWeightRows::Family& fam, std::vector<double>& out, const auto& off) {
            if (fam.empty()) return;
            const size_t n_el = fam.col_of_el.size();
            out.assign(static_cast<size_t>(n_scenarios_) * n_el, std::numeric_limits<double>::quiet_NaN());
            for (int r = 0; r < n_scenarios_; ++r) {
                if (!row_unsupported_.empty() && !row_unsupported_[static_cast<size_t>(r)].empty()) continue;
                for (size_t c = 0; c < fam.ids.size(); ++c) {
                    if (off(r, fam.ids[c])) continue;
                    out[static_cast<size_t>(r) * n_el + static_cast<size_t>(fam.ids[c])] = fam.w(r, static_cast<Eigen::Index>(c));
                }
            }
        };
        dense_w(slack_w_rows_.gen, ov.gen_slack_w,
                [this](int r, int g) { return has_gen_off_ && g < gen_off_.cols() && r < gen_off_.rows() && gen_off_(r, g); });
        dense_w(slack_w_rows_.sto, ov.storage_slack_w,
                [this](int r, int st) { return _row_trips(r, &MoreTrips::storages, st); });
        outer_->set_row_overrides(std::move(ov));
    }

    timings_ = solver_->solve();
    timings_.t_base_case_ms = t_base_case_ms_;
    timings_.t_preprocess_ms += t_sbus_build_ms_;
    if (cold) {
        // Base-state costs belong to the construction that this driver
        // amortises; report them with the cold run only.
        timings_.t_preprocess_ms   += base_state_->timings.t_build_J_ms;
        timings_.t_alloc_ms        += base_state_->timings.t_upload_ms;
        timings_.t_context_init_ms += base_state_->timings.t_context_init_ms;
        timings_.t_base_case_solve_only_ms =
            t_base_case_ms_ - base_state_->timings.t_build_J_ms
                             - base_state_->timings.t_upload_ms
                             - base_state_->timings.t_context_init_ms;
        timings_.t_ground_truth_check_ms = base_state_->timings.t_ground_truth_check_ms;
    }
    if (compute_limit_violations_) {
        timings_.t_branch_data_upload_ms += t_admittance_upload_ms;
        timings_.t_violation_setup_ms    += t_limits_setup_ms;
    }

    // Scenarios whose topology change disconnects the grid are compacted out
    // of the batch by the source and never solved; the driver pre-fills their
    // result slots with NaN. Count them for the timing report.
    int n_disconnected = 0;
    for (const auto& ctg : contingencies_)
        if (ctg.disconnected) ++n_disconnected;
    timings_.n_disconnected = n_disconnected;
    has_violations_result_ = compute_limit_violations_;
    physical_checks::after_solve(phys_, timings_, t_phys);

    injections_dirty_ = topology_dirty_ = gen_v_dirty_ = gen_off_dirty_ = false;
    skip_dirty_ = false;
    switches_dirty_ = false;
    last_run_kept_jacobian_ = keep_final_jacobian_;
    run_topology_generation_ = topology_generation_;

    solver_->cs.synchronize();
    timings_.t_session_run_wall_ms = ms_since(t_run0);
}

// =============================================================================
// Batched adjoint + structure accessors
// =============================================================================
void ScenarioSweepSession::solve_JT_batch(const void* d_rhs_orig, const void* d_J_ext,
                                          bool want_gen_v_grad,
                                          const void* d_Ybus_ext, const void* d_V_ext_orig,
                                          std::uintptr_t producer_stream)
{
    if (!solver_)
        throw std::runtime_error(
            "ScenarioSweepSession::solve_JT_batch: call run() first");
    // A continuous run keeps no Jacobian: the driver rebuilds each row's from
    // its converged V (see BatchPfDriver::solve_JT_batch).
    if (d_J_ext == nullptr && !last_run_kept_jacobian_ && !solver_->last_continuous_)
        throw std::runtime_error(
            "ScenarioSweepSession::solve_JT_batch: the last run() did not keep "
            "the converged Jacobian (set keep_final_jacobian = True before run(), "
            "or pass a J snapshot)");
    if (want_gen_v_grad && d_V_ext_orig == nullptr && d_J_ext != nullptr)
        throw std::runtime_error(
            "ScenarioSweepSession::solve_JT_batch: a J snapshot needs the matching "
            "V (and Ybus) snapshots for the gen_v gradient");
    _wait_producer(producer_stream, static_cast<cudaStream_t>(solver_->cs));
    solver_->solve_JT_batch(
        static_cast<const cuda_real_type*>(d_rhs_orig),
        static_cast<const cuda_real_type*>(d_J_ext),
        want_gen_v_grad,
        static_cast<const cudaComplexType*>(d_Ybus_ext),
        static_cast<const cudaComplexType*>(d_V_ext_orig),
        h_is_vm_fixed_bus_);
}

bool ScenarioSweepSession::adjoint_ready() const { return solver_ && solver_->adjoint_ready(); }
int  ScenarioSweepSession::capacity() const { return solver_ ? solver_->batch_size_ : 0; }
int  ScenarioSweepSession::n_active() const { return solver_ ? solver_->n_active_ : 0; }
int  ScenarioSweepSession::nnz_J() const { return base_state_ ? base_state_->nnz_J : 0; }
int  ScenarioSweepSession::nnz_Y() const { return base_state_ ? base_state_->nnz_Y : 0; }
std::vector<int> ScenarioSweepSession::p_row_of_bus()     const { return base_state_->h_p_row_of_bus; }
std::vector<int> ScenarioSweepSession::q_row_of_bus()     const { return base_state_->h_q_row_of_bus; }
std::vector<int> ScenarioSweepSession::theta_col_of_bus() const { return base_state_->h_theta_col_of_bus; }
std::vector<int> ScenarioSweepSession::vm_col_of_bus()    const { return base_state_->h_vm_col_of_bus; }
std::vector<int> ScenarioSweepSession::is_vm_fixed_bus()  const
{
    return std::vector<int>(h_is_vm_fixed_bus_.begin(), h_is_vm_fixed_bus_.end());
}
std::vector<int> ScenarioSweepSession::vc_group_of_bus() const { return h_vc_group_of_bus_; }
std::vector<int> ScenarioSweepSession::vc_v_row_of_group() const { return base_state_->h_vc_vrow; }
std::vector<double> ScenarioSweepSession::vc_v_set() const
{
    return base_ledger_ ? base_ledger_->vc_v_set : std::vector<double>{};
}
std::vector<int> ScenarioSweepSession::vc_group_has_fixed_member() const
{
    // a member whose set-point no gen_v column can move (an SVC, an hvdc
    // converter station): the group's v_set is then pinned at its base value
    std::vector<int> out;
    if (!base_ledger_) return out;
    out.assign(base_ledger_->vc_reg_bus.size(), 0);
    for (size_t j = 0; j < base_ledger_->vc_kind.size(); ++j)
        if (base_ledger_->vc_kind[j] != 0)
            out[static_cast<size_t>(base_ledger_->vc_group[j])] = 1;
    return out;
}
std::vector<std::vector<int>> ScenarioSweepSession::get_row_stranded_vc_groups() const
{
    std::vector<std::vector<int>> out(contingencies_.size());
    for (size_t r = 0; r < contingencies_.size(); ++r) out[r] = contingencies_[r].stranded_groups;
    return out;
}

Eigen::VectorXi ScenarioSweepSession::get_active_to_orig() const
{
    if (!solver_) {
        Eigen::VectorXi out(n_scenarios_);
        for (int i = 0; i < n_scenarios_; ++i) out(i) = i;
        return out;
    }
    const std::vector<int>& a2o = solver_->source_.active_to_orig();
    Eigen::VectorXi out(static_cast<Eigen::Index>(a2o.size()));
    for (size_t i = 0; i < a2o.size(); ++i) out(static_cast<Eigen::Index>(i)) = a2o[i];
    return out;
}

std::pair<std::vector<int>, std::vector<int>> ScenarioSweepSession::j_skeleton() const
{
    thrust::host_vector<int> h_outer(base_state_->d_J_outer);
    thrust::host_vector<int> h_inner(base_state_->d_J_inner);
    return {std::vector<int>(h_outer.begin(), h_outer.end()),
            std::vector<int>(h_inner.begin(), h_inner.end())};
}

BatchTimings ScenarioSweepSession::get_timings() const
{
    BatchTimings t = timings_;
    if (solver_ && solver_->adjoint_) {
        const BatchAdjoint& A = *solver_->adjoint_;
        t.t_adjoint_build_ms       = A.t_build_ms;
        t.t_adjoint_first_factorize = A.t_first_factorize;
        t.t_adjoint_refactorize    = A.t_refactorize;
        t.t_adjoint_solve          = A.t_solve;
        t.t_adjoint_rebuild_J      = A.t_rebuild_J;
        t.adjoint_n_analysis       = A.n_analysis;
        t.adjoint_n_factorize      = A.n_factorize;
        t.adjoint_n_refactorize    = A.n_refactorize;
        t.adjoint_n_solve          = A.n_solve;
    }
    return t;
}

// =============================================================================
// compute_flows
// =============================================================================
void ScenarioSweepSession::compute_flows()
{
    if (!has_branch_data_)
        throw std::runtime_error(
            "ScenarioSweepSession: call set_branch_data() before compute_flows()");
    if (!solver_)
        throw std::runtime_error(
            "ScenarioSweepSession: call run() before compute_flows()");
    // the last run's V through the rows' branches as they are NOW (their trips zeroed, their own
    // blocks written over): a topology or parameter change since would give no row's flows
    if (topology_generation_ != run_topology_generation_)
        throw std::runtime_error(
            "ScenarioSweepSession::compute_flows: the rows' branches changed since the last run() "
            "(set_topology, set_line_parameters / set_trafo_parameters, set_branch_data, a "
            "contingency setter...): call run() first");

    // The admittances + dense flow buffers survive on a persistent driver:
    // upload them once per driver, not once per compute_flows() call.
    if (!solver_->_has_branch_data) {
        solver_->set_branch_data(
            h_branch_from_, h_branch_to_,
            h_yff_eff_, h_yft_eff_, h_ytf_eff_, h_ytt_eff_,
            h_bus_vn_kv_, sn_mva_);
        timings_.t_branch_data_upload_ms += solver_->branch_data_upload_ms();
    }

    const int n_scen = solver_->n_contingencies;
    const int n_bra  = solver_->n_branches_;
    const int n_bus  = base_state_->n_bus;
    // 64-bit: n_rows * n_branches passes INT32_MAX on large grids (70k buses, ~20k rows)
    const long long total = static_cast<long long>(n_scen) * n_bra;
    const cudaStream_t cs = solver_->cs;

    CudaTimer flow_timer(cs);
    flow_timer.start();

    compute_branch_flows_kernel<<<static_cast<unsigned>((total + SESSION_BS - 1) / SESSION_BS), SESSION_BS, 0, cs>>>(
        thrust::raw_pointer_cast(solver_->d_V_results.data()),
        thrust::raw_pointer_cast(solver_->d_branch_from.data()),
        thrust::raw_pointer_cast(solver_->d_branch_to.data()),
        thrust::raw_pointer_cast(solver_->d_yff_eff.data()),
        thrust::raw_pointer_cast(solver_->d_yft_eff.data()),
        thrust::raw_pointer_cast(solver_->d_ytf_eff.data()),
        thrust::raw_pointer_cast(solver_->d_ytt_eff.data()),
        thrust::raw_pointer_cast(solver_->d_base_current_A.data()),
        thrust::raw_pointer_cast(solver_->d_base_current_ex_A.data()),
        thrust::raw_pointer_cast(solver_->d_or_amps_results.data()),
        thrust::raw_pointer_cast(solver_->d_ex_amps_results.data()),
        n_bus, n_bra, 0, n_scen, /*d_result_map=*/nullptr);
    // the transformers the outer loops left on other taps: at the row's final taps
    solver_->override_outer_trafo_flows();

    // Zero flows for each scenario's own tripped branches (they carry no
    // current by definition) — same pattern as ContingencyAnalysisSession.
    std::vector<long long> h_zero;   // flat row * n_bra + l: 64-bit
    for (int s = 0; s < n_scen; ++s)
        for (int l : tripped_branches_per_scenario_[static_cast<size_t>(s)])
            h_zero.push_back(static_cast<long long>(s) * n_bra + l);

    thrust::device_vector<long long> d_zero;   // kept alive until after sync
    if (!h_zero.empty()) {
        const long long n_z = static_cast<long long>(h_zero.size());
        upload_h2d(d_zero, h_zero.data(), static_cast<size_t>(n_z), cs);
        zero_branch_flows_kernel<<<static_cast<unsigned>((n_z + SESSION_BS - 1) / SESSION_BS), SESSION_BS, 0, cs>>>(
            thrust::raw_pointer_cast(solver_->d_or_amps_results.data()),
            thrust::raw_pointer_cast(solver_->d_ex_amps_results.data()),
            thrust::raw_pointer_cast(d_zero.data()),
            n_z);
    }
    // the branches a row gives parameters of its own (set_line_parameters /
    // set_trafo_parameters): at the row's block
    override_own_branch_flows(*solver_, contingencies_, n_bus, "ScenarioSweepSession::compute_flows");

    timings_.t_flow_computation += flow_timer.stop_ms();
    // d_zero dies at the end of the scope: wait for the kernel reading it (stop_ms() does not under
    // GPUSIM2GRID_ASYNC_TIMERS)
    if (!h_zero.empty()) cudaStreamSynchronize(cs);

    const Eigen::Index n = static_cast<Eigen::Index>(n_scen) * n_bra;
    auto t_copy_start = std::chrono::steady_clock::now();
    {
        // Through the driver's pinned staging buffer (download_into).
        h_or_amps_.resize(n);
        h_ex_amps_.resize(n);
        solver_->download_into(h_or_amps_.data(), static_cast<size_t>(n), solver_->d_or_amps_results);
        solver_->download_into(h_ex_amps_.data(), static_cast<size_t>(n), solver_->d_ex_amps_results);
    }
    timings_.t_copy_flows_to_host_ms = ms_since(t_copy_start);
}

// =============================================================================
// Metadata
// =============================================================================
int ScenarioSweepSession::n_scenarios() const
{
    return solver_ ? solver_->n_contingencies : n_scenarios_;
}

int ScenarioSweepSession::n_bus() const
{
    return base_state_ ? base_state_->n_bus : 0;
}

int ScenarioSweepSession::n_branches() const
{
    return solver_ ? solver_->n_branches_
                   : static_cast<int>(h_branch_from_.size());
}

// =============================================================================
// Result accessors
// =============================================================================
CplxVect ScenarioSweepSession::get_V_results() const
{
    if (!solver_)
        throw std::runtime_error("ScenarioSweepSession: call run() first");
    solver_->cs.synchronize();
    auto t_copy_start = std::chrono::steady_clock::now();
    // 64-bit: n_rows * n_bus passes INT32_MAX on large grids (70k buses x 30k rows)
    const Eigen::Index n = static_cast<Eigen::Index>(solver_->n_contingencies) * base_state_->n_bus;
    CplxVect out(n);
    solver_->download_into(out.data(), static_cast<size_t>(n), solver_->d_V_results);   // pinned, pipelined
    timings_.t_copy_V_to_host_ms = ms_since(t_copy_start);
    return out;
}

Eigen::VectorXi ScenarioSweepSession::get_row_iterations() const
{
    if (!solver_) return Eigen::VectorXi();
    const std::vector<int>& v = solver_->row_iterations();
    return Eigen::Map<const Eigen::VectorXi>(v.data(), static_cast<Eigen::Index>(v.size()));
}

Eigen::VectorXi ScenarioSweepSession::get_row_status() const
{
    if (!solver_) return Eigen::VectorXi();
    const std::vector<int>& v = solver_->row_status();
    return Eigen::Map<const Eigen::VectorXi>(v.data(), static_cast<Eigen::Index>(v.size()));
}

RealVect ScenarioSweepSession::get_residuals() const
{
    if (!solver_)
        throw std::runtime_error("ScenarioSweepSession: call run() first");
    solver_->cs.synchronize();
    auto t_copy_start = std::chrono::steady_clock::now();
    const int n = solver_->n_contingencies;
    RealVect out(n);
    solver_->download_into(out.data(), static_cast<size_t>(n), solver_->d_residuals);   // pinned, pipelined
    timings_.t_copy_residuals_to_host_ms = ms_since(t_copy_start);
    return out;
}

RealVect ScenarioSweepSession::get_or_amps() const
{
    if (h_or_amps_.size() == 0)
        throw std::runtime_error(
            "ScenarioSweepSession: call run() and compute_flows() first");
    return h_or_amps_;
}

RealVect ScenarioSweepSession::get_ex_amps() const
{
    if (h_ex_amps_.size() == 0)
        throw std::runtime_error(
            "ScenarioSweepSession: call run() and compute_flows() first");
    return h_ex_amps_;
}

Eigen::VectorXi ScenarioSweepSession::get_disconnected() const
{
    Eigen::VectorXi out(static_cast<Eigen::Index>(contingencies_.size()));
    for (size_t i = 0; i < contingencies_.size(); ++i)
        out(static_cast<Eigen::Index>(i)) = contingencies_[i].disconnected ? 1 : 0;
    return out;
}

// =============================================================================
// compute_limit_violations D→H result accessors
// =============================================================================
Eigen::VectorXi ScenarioSweepSession::get_violation_element_type() const
{
    if (!has_violations_result_)
        throw std::runtime_error(
            "ScenarioSweepSession: call run() with compute_limit_violations=True first");
    solver_->cs.synchronize();
    auto t_copy_start = std::chrono::steady_clock::now();
    thrust::host_vector<int> h = solver_->d_viol_element_type;
    Eigen::VectorXi out(static_cast<Eigen::Index>(h.size()));
    for (size_t i = 0; i < h.size(); ++i) out(static_cast<Eigen::Index>(i)) = h[i];
    timings_.t_copy_violations_to_host_ms += ms_since(t_copy_start);
    return out;
}

Eigen::VectorXi ScenarioSweepSession::get_violation_element_id() const
{
    if (!has_violations_result_)
        throw std::runtime_error(
            "ScenarioSweepSession: call run() with compute_limit_violations=True first");
    solver_->cs.synchronize();
    auto t_copy_start = std::chrono::steady_clock::now();
    thrust::host_vector<int> h = solver_->d_viol_element_id;
    Eigen::VectorXi out(static_cast<Eigen::Index>(h.size()));
    for (size_t i = 0; i < h.size(); ++i) out(static_cast<Eigen::Index>(i)) = h[i];
    timings_.t_copy_violations_to_host_ms += ms_since(t_copy_start);
    return out;
}

Eigen::VectorXi ScenarioSweepSession::get_violation_side() const
{
    if (!has_violations_result_)
        throw std::runtime_error(
            "ScenarioSweepSession: call run() with compute_limit_violations=True first");
    solver_->cs.synchronize();
    auto t_copy_start = std::chrono::steady_clock::now();
    thrust::host_vector<int> h = solver_->d_viol_side;
    Eigen::VectorXi out(static_cast<Eigen::Index>(h.size()));
    for (size_t i = 0; i < h.size(); ++i) out(static_cast<Eigen::Index>(i)) = h[i];
    timings_.t_copy_violations_to_host_ms += ms_since(t_copy_start);
    return out;
}

Eigen::VectorXi ScenarioSweepSession::get_violation_type() const
{
    if (!has_violations_result_)
        throw std::runtime_error(
            "ScenarioSweepSession: call run() with compute_limit_violations=True first");
    solver_->cs.synchronize();
    auto t_copy_start = std::chrono::steady_clock::now();
    thrust::host_vector<int> h = solver_->d_viol_type;
    Eigen::VectorXi out(static_cast<Eigen::Index>(h.size()));
    for (size_t i = 0; i < h.size(); ++i) out(static_cast<Eigen::Index>(i)) = h[i];
    timings_.t_copy_violations_to_host_ms += ms_since(t_copy_start);
    return out;
}

RealVect ScenarioSweepSession::get_violation_value() const
{
    if (!has_violations_result_)
        throw std::runtime_error(
            "ScenarioSweepSession: call run() with compute_limit_violations=True first");
    solver_->cs.synchronize();
    auto t_copy_start = std::chrono::steady_clock::now();
    thrust::host_vector<cuda_real_type> h = solver_->d_viol_value;
    RealVect out(static_cast<Eigen::Index>(h.size()));
    for (size_t i = 0; i < h.size(); ++i) out(static_cast<Eigen::Index>(i)) = static_cast<eigen_real_type>(h[i]);
    timings_.t_copy_violations_to_host_ms += ms_since(t_copy_start);
    return out;
}

RealVect ScenarioSweepSession::get_violation_limit() const
{
    if (!has_violations_result_)
        throw std::runtime_error(
            "ScenarioSweepSession: call run() with compute_limit_violations=True first");
    solver_->cs.synchronize();
    auto t_copy_start = std::chrono::steady_clock::now();
    thrust::host_vector<cuda_real_type> h = solver_->d_viol_limit;
    RealVect out(static_cast<Eigen::Index>(h.size()));
    for (size_t i = 0; i < h.size(); ++i) out(static_cast<Eigen::Index>(i)) = static_cast<eigen_real_type>(h[i]);
    timings_.t_copy_violations_to_host_ms += ms_since(t_copy_start);
    return out;
}

Eigen::VectorXi ScenarioSweepSession::get_violation_count() const
{
    if (!has_violations_result_)
        throw std::runtime_error(
            "ScenarioSweepSession: call run() with compute_limit_violations=True first");
    solver_->cs.synchronize();
    auto t_copy_start = std::chrono::steady_clock::now();
    thrust::host_vector<int> h = solver_->d_violation_count;
    Eigen::VectorXi out(static_cast<Eigen::Index>(h.size()));
    for (size_t i = 0; i < h.size(); ++i) out(static_cast<Eigen::Index>(i)) = h[i];
    timings_.t_copy_violations_to_host_ms += ms_since(t_copy_start);
    return out;
}

Eigen::VectorXi ScenarioSweepSession::get_violation_truncated() const
{
    if (!has_violations_result_)
        throw std::runtime_error(
            "ScenarioSweepSession: call run() with compute_limit_violations=True first");
    solver_->cs.synchronize();
    auto t_copy_start = std::chrono::steady_clock::now();
    thrust::host_vector<int> h = solver_->d_violation_truncated;
    Eigen::VectorXi out(static_cast<Eigen::Index>(h.size()));
    for (size_t i = 0; i < h.size(); ++i) out(static_cast<Eigen::Index>(i)) = h[i];
    timings_.t_copy_violations_to_host_ms += ms_since(t_copy_start);
    return out;
}

Eigen::VectorXi ScenarioSweepSession::get_violation_count_low_voltage() const
{
    if (!has_violations_result_)
        throw std::runtime_error(
            "ScenarioSweepSession: call run() with compute_limit_violations=True first");
    solver_->cs.synchronize();
    auto t_copy_start = std::chrono::steady_clock::now();
    thrust::host_vector<int> h = solver_->d_violation_count_low_voltage;
    Eigen::VectorXi out(static_cast<Eigen::Index>(h.size()));
    for (size_t i = 0; i < h.size(); ++i) out(static_cast<Eigen::Index>(i)) = h[i];
    timings_.t_copy_violations_to_host_ms += ms_since(t_copy_start);
    return out;
}

Eigen::VectorXi ScenarioSweepSession::get_violation_count_high_voltage() const
{
    if (!has_violations_result_)
        throw std::runtime_error(
            "ScenarioSweepSession: call run() with compute_limit_violations=True first");
    solver_->cs.synchronize();
    auto t_copy_start = std::chrono::steady_clock::now();
    thrust::host_vector<int> h = solver_->d_violation_count_high_voltage;
    Eigen::VectorXi out(static_cast<Eigen::Index>(h.size()));
    for (size_t i = 0; i < h.size(); ++i) out(static_cast<Eigen::Index>(i)) = h[i];
    timings_.t_copy_violations_to_host_ms += ms_since(t_copy_start);
    return out;
}

Eigen::VectorXi ScenarioSweepSession::get_violation_count_current() const
{
    if (!has_violations_result_)
        throw std::runtime_error(
            "ScenarioSweepSession: call run() with compute_limit_violations=True first");
    solver_->cs.synchronize();
    auto t_copy_start = std::chrono::steady_clock::now();
    thrust::host_vector<int> h = solver_->d_violation_count_current;
    Eigen::VectorXi out(static_cast<Eigen::Index>(h.size()));
    for (size_t i = 0; i < h.size(); ++i) out(static_cast<Eigen::Index>(i)) = h[i];
    timings_.t_copy_violations_to_host_ms += ms_since(t_copy_start);
    return out;
}


// =============================================================================
// Post-solve physical checks (compute_physical_violations / compute_hvdc_p_
// violations) -- shared glue in contingency/physical_checks_impl.cuh
// =============================================================================
void ScenarioSweepSession::set_bus_q_capability(const BusQPlanData& plan)
{
    phys_.set_bus_q_plan(plan, base_state_->n_bus);
}

BusQViolationsResult ScenarioSweepSession::get_bus_q_violations() const
{
    if (!solver_) throw std::runtime_error("ScenarioSweepSession: call run() first");
    return physical_checks::fetch_bus_q(phys_, *solver_, /*n_case=*/false, "ScenarioSweepSession",
                                        timings_.t_copy_violations_to_host_ms);
}

BusQViolationsResult ScenarioSweepSession::get_bus_q_violations_n() const
{
    if (!solver_) throw std::runtime_error("ScenarioSweepSession: call run() first");
    return physical_checks::fetch_bus_q(phys_, *solver_, /*n_case=*/true, "ScenarioSweepSession",
                                        timings_.t_copy_violations_to_host_ms);
}

HvdcPViolationsResult ScenarioSweepSession::get_hvdc_p_violations() const
{
    if (!solver_) throw std::runtime_error("ScenarioSweepSession: call run() first");
    return physical_checks::fetch_hvdc_p(phys_, *solver_, /*n_case=*/false, "ScenarioSweepSession",
                                         timings_.t_copy_violations_to_host_ms);
}

HvdcPViolationsResult ScenarioSweepSession::get_hvdc_p_violations_n() const
{
    if (!solver_) throw std::runtime_error("ScenarioSweepSession: call run() first");
    return physical_checks::fetch_hvdc_p(phys_, *solver_, /*n_case=*/true, "ScenarioSweepSession",
                                         timings_.t_copy_violations_to_host_ms);
}

void ScenarioSweepSession::set_gen_p_capability(const GenPPlanData& plan)
{
    phys_.set_gen_p_plan(plan, base_state_->n_bus);
}

GenPViolationsResult ScenarioSweepSession::get_gen_p_violations() const
{
    if (!solver_) throw std::runtime_error("ScenarioSweepSession: call run() first");
    return physical_checks::fetch_gen_p(phys_, *solver_, /*n_case=*/false, "ScenarioSweepSession",
                                        timings_.t_copy_violations_to_host_ms);
}

GenPViolationsResult ScenarioSweepSession::get_gen_p_violations_n() const
{
    if (!solver_) throw std::runtime_error("ScenarioSweepSession: call run() first");
    return physical_checks::fetch_gen_p(phys_, *solver_, /*n_case=*/true, "ScenarioSweepSession",
                                        timings_.t_copy_violations_to_host_ms);
}

void ScenarioSweepSession::set_gen_p_targets(Eigen::Ref<const RealMatRM> targets)
{
    gen_p_targets_       = targets;
    gen_p_targets_dirty_ = true;
}

void ScenarioSweepSession::set_gen_pv_release_capability(const GenPvReleasePlanData& plan)
{
    phys_.set_gen_pv_release_plan(plan, base_state_->n_bus);
}

GenPvReleaseViolationsResult ScenarioSweepSession::get_gen_pv_release_violations() const
{
    if (!solver_) throw std::runtime_error("ScenarioSweepSession: call run() first");
    return physical_checks::fetch_gen_pv_release(phys_, *solver_, /*n_case=*/false, "ScenarioSweepSession",
                                                 timings_.t_copy_violations_to_host_ms);
}

GenPvReleaseViolationsResult ScenarioSweepSession::get_gen_pv_release_violations_n() const
{
    if (!solver_) throw std::runtime_error("ScenarioSweepSession: call run() first");
    return physical_checks::fetch_gen_pv_release(phys_, *solver_, /*n_case=*/true, "ScenarioSweepSession",
                                                 timings_.t_copy_violations_to_host_ms);
}

void ScenarioSweepSession::set_gen_pv_release_targets(Eigen::Ref<const RealMatRM> targets)
{
    gen_pv_release_targets_       = targets;
    gen_pv_release_targets_dirty_ = true;
}

std::vector<DiagnosticEntry> ScenarioSweepSession::collect_diagnostics()
{
    std::vector<DiagnosticEntry> out;
    if (solver_) solver_->take_diagnostics(out);
    if (outer_) outer_->take_diagnostics(out);
    timings_.diagnostics = out;
    return out;
}

LinearSolverApplied ScenarioSweepSession::get_linear_solver_applied() const
{
    return solver_ ? solver_->linear_solver_applied() : LinearSolverApplied{};
}

TailApplied ScenarioSweepSession::get_tail_applied() const
{
    return solver_ ? solver_->tail_applied() : TailApplied{};
}
