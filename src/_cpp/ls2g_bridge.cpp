// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// =============================================================================
// ls2g_bridge.cpp  —  extract solved state from an LSGrid into a GPU session
// =============================================================================

#include "ls2g_bridge.hpp"
#include "ledger_extend.hpp"   // materialize_vc_custom_rows, reserve_stranded_controller_slots
#include "outer/ls2g_outer_model.hpp"   // the outer loops' model (lightsim2grid's NROuter_*)
#include "outer/outer_row_seed.hpp"     // seed_rows_vm (extract_outer_inputs)
#include "timing_utils.hpp"    // ms_since
#include "user_ordering.hpp"    // prototype: constrained_order_hook

#include <linear_solvers/KLUStaticPivotSolver.hpp>   // ls2g::constrained_order

#include <batch_algorithm/BusQCheck.hpp>   // ls2g::bus_q_check::build_bus_q_plan (lightsim2grid >= PR #206)
#include <batch_algorithm/GenPCheck.hpp>   // ls2g::gen_p_check::build_gen_p_plan (lightsim2grid >= 1.1.0)
#if __has_include(<batch_algorithm/GenPvReleaseCheck.hpp>)
#include <batch_algorithm/GenPvReleaseCheck.hpp>   // ls2g::gen_pv_release_check (lightsim2grid PR #216)
#define GPUSIM2GRID_HAVE_LS2G_GEN_PV_RELEASE 1
#endif
#if __has_include(<batch_algorithm/SvcStandbyCheck.hpp>)
#include <batch_algorithm/SvcStandbyCheck.hpp>   // ls2g::svc_standby_check (LSGrid::set_svc_standby)
#define GPUSIM2GRID_HAVE_LS2G_SVC_STANDBY 1
#endif
#if __has_include(<batch_algorithm/RemoteVoltageControlCheck.hpp>)
#include <batch_algorithm/RemoteVoltageControlCheck.hpp>   // ls2g::remote_voltage_control_check (LSGrid::set_remote_voltage_control_vm_range)
#define GPUSIM2GRID_HAVE_LS2G_REMOTE_VOLTAGE_CONTROL 1
#endif

#if __has_include(<batch_algorithm/HvdcPCheck.hpp>)
#include <batch_algorithm/HvdcPCheck.hpp>   // ls2g::hvdc_p_check (LSGrid::set_hvdc_ac_emulation_frozen)
#endif

// lightsim2grid's outer loops (NROuter_*, branch dev_outer_batch_perf): its check plans
// are then built on an OuterGridView (the grid as one batch row sees it; a null row is
// the grid itself, in its AC labelling).
#if __has_include(<powerflow_algorithm/outer_loop/OuterRowView.hpp>)
#include <powerflow_algorithm/outer_loop/OuterRowView.hpp>
#define GPUSIM2GRID_HAVE_LS2G_OUTER_LOOPS 1
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

// Concatenate two complex vectors (lines then trafos ordering).
CplxVect concat_cplx(Eigen::Ref<const ls2g::CplxVect> a,
                     Eigen::Ref<const ls2g::CplxVect> b)
{
    CplxVect out(a.size() + b.size());
    out.head(a.size()) = a;
    out.tail(b.size()) = b;
    return out;
}

}  // namespace

// Resolve the (scaling_max_voltage_change, max_dVa, max_dVm) triple to hand to
// AcPfNrState. By default (all three *_override args at their sentinel: -1
// for the tri-state bool, negative for the doubles) this mirrors whatever the
// grid's OWN get_ac_algo_config() already has set -- opt-in, and it inherits
// lightsim2grid's own configured values rather than introducing a separate
// gpusim2grid-level default. A caller (the Python facades) can force it on/off
// or override max_dVa/max_dVm regardless of what the grid itself is
// configured with. int_params[0]==1 is ls2g::ScalingPolicyType::MaxVoltageChange
// (ScalingPolicies.hpp) -- not named via the enum here to avoid depending on
// ScalingPolicies.hpp being transitively visible from this translation unit.
std::tuple<bool, double, double> resolve_scaling_policy(
    const ls2g::LSGrid& grid,
    int scaling_max_voltage_change_override,
    double max_dVa_override,
    double max_dVm_override)
{
    const ls2g::AlgoConfig cfg = grid.get_ac_algo_config();
    const bool grid_max_vchange =
        !cfg.int_params.empty() && cfg.int_params[0] == 1;
    const double grid_max_dVa = cfg.real_params.size() > 0 ? cfg.real_params[0] : 0.5;
    const double grid_max_dVm = cfg.real_params.size() > 1 ? cfg.real_params[1] : 0.1;

    const bool scaling = (scaling_max_voltage_change_override >= 0)
        ? (scaling_max_voltage_change_override == 1) : grid_max_vchange;
    const double max_dVa = (max_dVa_override >= 0.0) ? max_dVa_override : grid_max_dVa;
    const double max_dVm = (max_dVm_override >= 0.0) ? max_dVm_override : grid_max_dVm;
    return {scaling, max_dVa, max_dVm};
}

namespace {

// Concatenate two branch bus-id vectors (global ids), relabeling each to the
// AC-solver bus numbering used by Ybus_solver. The relabel map is global→solver
// (id_me_to_ac_solver); isolated buses map to a negative id. When the grid has
// no relabeling (fully connected, identity), this is a straight copy.
Eigen::VectorXi concat_busids_to_solver(
    Eigen::Ref<const ls2g::IntVect> a,
    Eigen::Ref<const ls2g::IntVect> b,
    const std::vector<int>&         me_to_solver)
{
    const int na = static_cast<int>(a.size());
    const int nb = static_cast<int>(b.size());
    Eigen::VectorXi out(na + nb);

    auto relabel = [&](int global_id) -> int {
        if (me_to_solver.empty()) return global_id;  // identity numbering
        if (global_id < 0 || global_id >= static_cast<int>(me_to_solver.size()))
            return global_id;
        return me_to_solver[global_id];
    };

    for (int i = 0; i < na; ++i) out[i]      = relabel(a[i]);
    for (int i = 0; i < nb; ++i) out[na + i] = relabel(b[i]);
    return out;
}

// Pull the eight set_branch_data() arguments off the grid (lines then trafos).
struct BranchData {
    Eigen::VectorXi branch_from, branch_to;
    CplxVect        yff_eff, yft_eff, ytf_eff, ytt_eff;
    RealVect        bus_vn_kv;
    double          sn_mva;
};

BranchData extract_branch_data(const ls2g::LSGrid& grid, int n_bus_solver)
{
    const auto& lines  = grid.get_powerlines_as_data();
    const auto& trafos = grid.get_trafos_as_data();

    // Relabel branch endpoints (global → AC-solver) so they index Ybus_solver.
    std::vector<int> me_to_solver = grid.id_me_to_ac_solver_numpy();

    BranchData bd;
    bd.branch_from = concat_busids_to_solver(
        lines.get_bus_id_side_1_numpy(), trafos.get_bus_id_side_1_numpy(),
        me_to_solver);
    bd.branch_to = concat_busids_to_solver(
        lines.get_bus_id_side_2_numpy(), trafos.get_bus_id_side_2_numpy(),
        me_to_solver);
    bd.yff_eff = concat_cplx(lines.yac_eff_11(), trafos.yac_eff_11());
    bd.yft_eff = concat_cplx(lines.yac_eff_12(), trafos.yac_eff_12());
    bd.ytf_eff = concat_cplx(lines.yac_eff_21(), trafos.yac_eff_21());
    bd.ytt_eff = concat_cplx(lines.yac_eff_22(), trafos.yac_eff_22());
    // bus_vn_kv must be relabeled global(model)->AC-solver the same way
    // branch_from/branch_to above and bus_vmin_kv/bus_vmax_kv in
    // extract_limits() are, or it silently pairs the wrong nominal voltage
    // with the wrong bus (used below to derive d_base_current_A) whenever
    // id_me_to_ac_solver is not the identity -- e.g. isolated/Kron-reduced
    // buses from keep_half_open_lines or a disconnected grid. A solver bus
    // id with no model-side entry can't happen (every solver bus originates
    // from some model bus); left at 0 defensively.
    {
        ls2g::RealVect vn_model = grid.get_bus_vn_kv();
        RealVect vn_solver = RealVect::Zero(n_bus_solver);
        for (size_t grid_id = 0; grid_id < me_to_solver.size(); ++grid_id) {
            const int solver_id = me_to_solver[grid_id];
            if (solver_id >= 0 && solver_id < n_bus_solver)
                vn_solver(solver_id) = vn_model(static_cast<Eigen::Index>(grid_id));
        }
        bd.bus_vn_kv = vn_solver;
    }
    bd.sn_mva    = const_cast<ls2g::LSGrid&>(grid).get_sn_mva();
    return bd;
}

// Convert an ls2g IntVect (Eigen) to a std::vector<int>.
std::vector<int> to_int_vector(const ls2g::IntVect& v)
{
    return std::vector<int>(v.data(), v.data() + v.size());
}

// compute_limit_violations limits pulled off the grid (lines-then-trafos for
// branch limits; solver bus numbering for bus limits), for
// ContingencyAnalysisSession::set_limits().
struct LimitData {
    RealVect bus_vmin_kv, bus_vmax_kv;    // solver numbering, size n_bus_solver
    RealVect limit_a1_ka, limit_a2_ka;    // lines-then-trafos, size n_branches
};

// n_bus_solver is passed in (rather than re-derived from get_Ybus_solver(),
// which is non-const and returns a full copy) since every caller already has
// it on hand: make_ca_session_from_lsgrid from its own Ybus, and the
// standalone pybind wrapper from the already-constructed session's n_bus().
LimitData extract_limits(const ls2g::LSGrid& grid, int n_bus_solver)
{
    const auto& lines  = grid.get_powerlines_as_data();
    const auto& trafos = grid.get_trafos_as_data();

    LimitData ld;

    const eigen_real_type nan_val = std::numeric_limits<eigen_real_type>::quiet_NaN();

    // Branch limits: bulk C++ accessor exists (TwoSidesContainer_rxh_A::
    // get_limit_a1_ka/a2_ka) -- straight concat, same head/tail pattern as
    // concat_cplx above. NaN entries ("not configured") pass through as-is.
    // Like the bus limits below, a container whose limits were NEVER
    // configured hands back an EMPTY vector, not a NaN-filled nb() one (e.g.
    // any pandapower case without thermal limits): pad it to nb() NaNs per
    // container, so the concatenation is always n_lines + n_trafos long and
    // lines/trafos never misalign when only one of the two is configured.
    {
        auto padded = [&](Eigen::Ref<const ls2g::RealVect> v, Eigen::Index nb) -> RealVect {
            if (v.size() == nb) return RealVect(v);
            if (v.size() != 0)
                throw std::runtime_error(
                    "extract_limits: a branch current-limit vector has " +
                    std::to_string(v.size()) + " entries for " + std::to_string(nb) +
                    " elements");
            return RealVect::Constant(nb, nan_val);
        };
        const Eigen::Index nl = static_cast<Eigen::Index>(lines.nb());
        const Eigen::Index nt = static_cast<Eigen::Index>(trafos.nb());
        const RealVect l1_lines  = padded(lines.get_limit_a1_ka(),  nl);
        const RealVect l1_trafos = padded(trafos.get_limit_a1_ka(), nt);
        ld.limit_a1_ka.resize(nl + nt);
        ld.limit_a1_ka.head(nl) = l1_lines;
        ld.limit_a1_ka.tail(nt) = l1_trafos;

        const RealVect l2_lines  = padded(lines.get_limit_a2_ka(),  nl);
        const RealVect l2_trafos = padded(trafos.get_limit_a2_ka(), nt);
        ld.limit_a2_ka.resize(nl + nt);
        ld.limit_a2_ka.head(nl) = l2_lines;
        ld.limit_a2_ka.tail(nt) = l2_trafos;
    }

    // Bus limits: grid.get_bus_vmin_kv()/get_bus_vmax_kv() return an EMPTY
    // array when never configured (not a NaN-filled n_bus array) -- and are
    // in grid-model bus numbering, requiring the same model->solver relabel
    // ls2g_bridge.cpp already applies to branch endpoints
    // (concat_busids_to_solver). Buses with no model-side entry at all (empty
    // input) or isolated (negative solver id) are reported as NaN =
    // "not configured", matching the per-element NaN convention.
    ls2g::RealVect vmin_model = grid.get_bus_vmin_kv();
    ls2g::RealVect vmax_model = grid.get_bus_vmax_kv();
    std::vector<int> me_to_solver = grid.id_me_to_ac_solver_numpy();

    ld.bus_vmin_kv = RealVect::Constant(n_bus_solver, nan_val);
    ld.bus_vmax_kv = RealVect::Constant(n_bus_solver, nan_val);
    if (vmin_model.size() > 0) {
        for (size_t grid_id = 0; grid_id < me_to_solver.size(); ++grid_id) {
            const int solver_id = me_to_solver[grid_id];
            if (solver_id >= 0 && solver_id < n_bus_solver) {
                ld.bus_vmin_kv(solver_id) = vmin_model(static_cast<Eigen::Index>(grid_id));
                ld.bus_vmax_kv(solver_id) = vmax_model(static_cast<Eigen::Index>(grid_id));
            }
        }
    }
    return ld;
}

// Pick the ledger a session is built on, honouring use_distributed_slack.
//
// use_distributed_slack=true (default) → the augmented ledger, i.e. the same
// system lightsim2grid poses. false → nullptr, which AcPfNrState turns into
// the trivial feature-free ledger (bare [pvpq | pq]); that is exactly what
// "remove the slack row/column" means, since MultiSlack contributes exactly
// one extra row (the reference bus' P equation) and one extra column
// (slack_absorbed) on top of that bare layout, whatever the participant count.
//
// The other in-Jacobian controls live in the very same ledger, so dropping it
// would drop them too. Refuse rather than silently change the physics.
const LedgerData* select_ledger(const LedgerData& ledger,
                                bool              use_distributed_slack,
                                const char*       who)
{
    if (use_distributed_slack) return &ledger;
    if (ledger.has_hvdc() || ledger.has_voltage_control())
        throw std::runtime_error(
            std::string(who) + ": use_distributed_slack=false is not supported on a "
            "grid carrying HVDC-droop or VoltageControl (SVC / remote generator "
            "voltage control) features -- they share the augmented Jacobian with "
            "the MultiSlack row/column and cannot be kept while it is dropped. "
            "Use use_distributed_slack=true, or remove those controls from the "
            "grid first.");
    return nullptr;
}

// Remap one bus-keyed map in place through old→new (negatives stay negative).
void remap_map(std::vector<int>& m, const std::vector<int>& old_to_new)
{
    for (int& v : m) v = (v < 0) ? -1 : old_to_new[v];
}

// Remap a compact (bus, row_or_col) pair list, dropping every registration
// whose row/col no longer exists.
void remap_pairs(std::vector<int>& buses, std::vector<int>& idx,
                 const std::vector<int>& old_to_new)
{
    std::vector<int> kb, ki;
    kb.reserve(buses.size());
    ki.reserve(idx.size());
    for (size_t k = 0; k < idx.size(); ++k) {
        const int v = idx[k];
        const int nv = (v < 0) ? -1 : old_to_new[v];
        if (nv < 0) continue;
        kb.push_back(buses[k]);
        ki.push_back(nv);
    }
    buses.swap(kb);
    idx.swap(ki);
}

// The per-generator "local / remote voltage controller" predicates changed
// name in lightsim2grid: dev_1.0.1 has GeneratorContainer::
// gen_is_local_voltage_controller / gen_is_voltage_controller (the latter
// meaning REMOTE), the later VoltageSourceContainer refactor renamed them
// is_local_voltage_controller / is_remote_voltage_controller. Same gating
// either way (status, regulator on, regulates_remote, pseudo-off rule).
// Detect whichever the installed headers provide so the bridge builds
// against both.
template <class C, class = void>
struct has_new_vc_predicates : std::false_type {};
template <class C>
struct has_new_vc_predicates<
    C, std::void_t<decltype(std::declval<const C&>().is_remote_voltage_controller(0))>>
    : std::true_type {};

template <class C>
bool gen_local_vreg(const C& gens, int g)
{
    if constexpr (has_new_vc_predicates<C>::value) return gens.is_local_voltage_controller(g);
    else                                           return gens.gen_is_local_voltage_controller(g);
}

template <class C>
bool gen_remote_vreg(const C& gens, int g)
{
    if constexpr (has_new_vc_predicates<C>::value) return gens.is_remote_voltage_controller(g);
    else                                           return gens.gen_is_voltage_controller(g);
}

// The held controllers of lightsim2grid's set_hold_frozen_regulators
// (VoltageControlSolverData::held), when the installed headers have them;
// empty otherwise (no controller is ever held).
template <class D, class = void>
struct has_vc_held : std::false_type {};
template <class D>
struct has_vc_held<D, std::void_t<decltype(std::declval<const D&>().held)>> : std::true_type {};

template <class D>
std::vector<int> vc_held_flags(const D& v, int)
{
    if constexpr (has_vc_held<D>::value) {
        if (v.held.size() != v.bus.size()) return {};
        return std::vector<int>(v.held.data(), v.held.data() + v.held.size());
    } else {
        return {};
    }
}

// lightsim2grid PR #303's per-row batch inputs: LineContainer::pi_model_with (with
// TrafoContainer::pi_model_with, BranchContainer::kron_block, build_gen_p_plan's row-weighted
// units and OuterRowView::Units::slack_weight, which came with it)
template <class C, class = void>
struct has_pi_model_with : std::false_type {};
template <class C>
struct has_pi_model_with<C, std::void_t<decltype(std::declval<const C&>().pi_model_with(
    0, ls2g::real_type(), ls2g::real_type(), ls2g::cplx_type(), ls2g::cplx_type()))>> : std::true_type {};

// set_line_parameters / set_trafo_parameters: lightsim2grid's own checks (BaseBatchSweep::
// _set_branch_parameters), before anything is computed. `ratio` / `shift` null for lines.
void check_branch_params(const char* setter, int nb_el, const Eigen::Ref<const Eigen::VectorXi>& ids,
                         const Eigen::Ref<const ParamRealMatRM>& r, const Eigen::Ref<const ParamRealMatRM>& x,
                         const Eigen::Ref<const ParamCplxMatRM>& h1, const Eigen::Ref<const ParamCplxMatRM>& h2,
                         const Eigen::Ref<const ParamRealMatRM>* ratio, const Eigen::Ref<const ParamRealMatRM>* shift)
{
    const auto fail = [setter](const std::string& what) {
        throw std::invalid_argument(std::string(setter) + ": " + what);
    };
    const Eigen::Index nb_ids = ids.size();
    std::vector<int> sorted(ids.data(), ids.data() + nb_ids);
    for (int id : sorted)
        if (id < 0 || id >= nb_el)
            fail("id " + std::to_string(id) + " is out of range, the grid has " + std::to_string(nb_el) + " of them.");
    std::sort(sorted.begin(), sorted.end());
    const auto dup = std::adjacent_find(sorted.begin(), sorted.end());
    if (dup != sorted.end()) fail("id " + std::to_string(*dup) + " is named twice.");
    const Eigen::Index nb_rows = r.rows();
    const auto check_shape = [&](Eigen::Index rows, Eigen::Index cols, const char* name) {
        if (rows == nb_rows && cols == nb_ids) return;
        fail(std::string("`") + name + "` has shape (" + std::to_string(rows) + ", " + std::to_string(cols) +
             "), expected (" + std::to_string(nb_rows) + ", " + std::to_string(nb_ids) +
             "): one row per simulation, one column per id.");
    };
    check_shape(r.rows(), r.cols(), "r");
    check_shape(x.rows(), x.cols(), "x");
    check_shape(h1.rows(), h1.cols(), "h1");
    check_shape(h2.rows(), h2.cols(), "h2");
    if (ratio != nullptr) check_shape(ratio->rows(), ratio->cols(), "ratio");
    if (shift != nullptr) check_shape(shift->rows(), shift->cols(), "shift_rad");
    const auto cell = [](Eigen::Index row, Eigen::Index col) {
        return "(row " + std::to_string(row) + ", column " + std::to_string(col) + ")";
    };
    for (Eigen::Index row = 0; row < nb_rows; ++row) {
        for (Eigen::Index col = 0; col < nb_ids; ++col) {
            const std::complex<double> a = h1(row, col), b = h2(row, col);
            if (std::isinf(r(row, col)) || std::isinf(x(row, col)) || std::isinf(a.real()) || std::isinf(a.imag()) ||
                std::isinf(b.real()) || std::isinf(b.imag()) || (shift != nullptr && std::isinf((*shift)(row, col))))
                fail("an infinite value at " + cell(row, col) + ". Use NaN to keep the grid's value.");
            if (r(row, col) == 0. && x(row, col) == 0.)
                fail("r and x are both 0 at " + cell(row, col) + ": the series impedance would be 0.");
            if (ratio != nullptr) {
                const double rho = (*ratio)(row, col);
                if (!std::isnan(rho) && !(rho > 0. && std::isfinite(rho)))
                    fail("a ratio that is not a positive number at " + cell(row, col) + ".");
            }
        }
    }
}

// every cell of that branch NaN in that row: the row keeps the grid's parameters
// (lightsim2grid's YbusPolicy keeps_grid)
bool keeps_grid_params(Eigen::Index row, Eigen::Index col, const Eigen::Ref<const ParamRealMatRM>& r,
                       const Eigen::Ref<const ParamRealMatRM>& x, const Eigen::Ref<const ParamCplxMatRM>& h1,
                       const Eigen::Ref<const ParamCplxMatRM>& h2, const Eigen::Ref<const ParamRealMatRM>* ratio,
                       const Eigen::Ref<const ParamRealMatRM>* shift)
{
    const auto nan_c = [](std::complex<double> v) { return std::isnan(v.real()) || std::isnan(v.imag()); };
    if (!std::isnan(r(row, col)) || !std::isnan(x(row, col))) return false;
    if (!nan_c(h1(row, col)) || !nan_c(h2(row, col))) return false;
    if (ratio != nullptr && !std::isnan((*ratio)(row, col))) return false;
    if (shift != nullptr && !std::isnan((*shift)(row, col))) return false;
    return true;
}

// the per-row stamped blocks of one container; Lines / Trafos are templates so that a
// lightsim2grid without pi_model_with still compiles (the call is never instantiated then)
template <class Container, class ModelOf>
void append_branch_param_blocks(const Container& branches, int branch_offset, const char* kind,
                                const Eigen::Ref<const Eigen::VectorXi>& ids,
                                const Eigen::Ref<const ParamRealMatRM>& r, const Eigen::Ref<const ParamRealMatRM>& x,
                                const Eigen::Ref<const ParamCplxMatRM>& h1, const Eigen::Ref<const ParamCplxMatRM>& h2,
                                const Eigen::Ref<const ParamRealMatRM>* ratio,
                                const Eigen::Ref<const ParamRealMatRM>* shift,
                                ModelOf model_of, BranchParamBlocks& out)
{
    const auto& on = branches.get_status_global();
    const auto& s1 = branches.get_status_side_1();
    const auto& s2 = branches.get_status_side_2();
    for (Eigen::Index row = 0; row < r.rows(); ++row) {
        for (Eigen::Index col = 0; col < ids.size(); ++col) {
            if (keeps_grid_params(row, col, r, x, h1, h2, ratio, shift)) continue;
            const int el = ids(col);
            if (!on[static_cast<size_t>(el)]) continue;   // in no matrix, nothing to change
            const auto model = model_of(el, row, col);
            // lightsim2grid's check_finite_model (AC): r and x both 0 through the grid's values
            for (const auto& y : model.yac)
                if (!std::isfinite(std::real(y)) || !std::isfinite(std::imag(y)))
                    throw std::invalid_argument(
                        std::string("set_") + kind + "_parameters: row " + std::to_string(row) + " gives " + kind +
                        " " + std::to_string(el) + " parameters whose admittance is not finite (r and x both 0).");
            const auto stamped = Container::kron_block(model.yac, true, s1[static_cast<size_t>(el)],
                                                       s2[static_cast<size_t>(el)]);
            out.rows.push_back(static_cast<int>(row));
            out.branches.push_back(branch_offset + el);
            for (int q = 0; q < 4; ++q)
                out.y.emplace_back(static_cast<double>(std::real(stamped[static_cast<size_t>(q)])),
                                   static_cast<double>(std::imag(stamped[static_cast<size_t>(q)])));
        }
    }
}

template <class Lines, class Trafos>
BranchParamBlocks branch_param_blocks_impl(const Lines& lines, const Trafos& trafos,
                                           const Eigen::Ref<const Eigen::VectorXi>& line_ids,
                                           const Eigen::Ref<const ParamRealMatRM>& line_r,
                                           const Eigen::Ref<const ParamRealMatRM>& line_x,
                                           const Eigen::Ref<const ParamCplxMatRM>& line_h1,
                                           const Eigen::Ref<const ParamCplxMatRM>& line_h2,
                                           const Eigen::Ref<const Eigen::VectorXi>& trafo_ids,
                                           const Eigen::Ref<const ParamRealMatRM>& trafo_r,
                                           const Eigen::Ref<const ParamRealMatRM>& trafo_x,
                                           const Eigen::Ref<const ParamCplxMatRM>& trafo_h1,
                                           const Eigen::Ref<const ParamCplxMatRM>& trafo_h2,
                                           const Eigen::Ref<const ParamRealMatRM>& trafo_ratio,
                                           const Eigen::Ref<const ParamRealMatRM>& trafo_shift)
{
    BranchParamBlocks out;
    if constexpr (!has_pi_model_with<Lines>::value) {
        throw std::runtime_error(
            "set_line_parameters / set_trafo_parameters need a lightsim2grid with per-row branch "
            "parameters (LineContainer::pi_model_with, lightsim2grid PR #303); this gpusim2grid was "
            "built against an older one (gpusim2grid._gpusim2grid.have_ls2g_branch_params is False).");
    } else {
        using real_t_ = ls2g::real_type;
        using cplx_t_ = ls2g::cplx_type;
        const int n_lines = static_cast<int>(lines.nb());
        if (line_ids.size() > 0)
            check_branch_params("set_line_parameters", n_lines, line_ids, line_r, line_x, line_h1, line_h2,
                                nullptr, nullptr);
        if (trafo_ids.size() > 0)
            check_branch_params("set_trafo_parameters", static_cast<int>(trafos.nb()), trafo_ids, trafo_r, trafo_x,
                                trafo_h1, trafo_h2, &trafo_ratio, &trafo_shift);
        const auto c = [](std::complex<double> v) { return cplx_t_(static_cast<real_t_>(v.real()), static_cast<real_t_>(v.imag())); };
        if (line_ids.size() > 0)
            append_branch_param_blocks(lines, 0, "line", line_ids, line_r, line_x, line_h1, line_h2, nullptr, nullptr,
                [&](int el, Eigen::Index row, Eigen::Index col) {
                    return lines.pi_model_with(el, static_cast<real_t_>(line_r(row, col)), static_cast<real_t_>(line_x(row, col)),
                                               c(line_h1(row, col)), c(line_h2(row, col)));
                }, out);
        if (trafo_ids.size() > 0)
            append_branch_param_blocks(trafos, n_lines, "trafo", trafo_ids, trafo_r, trafo_x, trafo_h1, trafo_h2,
                                       &trafo_ratio, &trafo_shift,
                [&](int el, Eigen::Index row, Eigen::Index col) {
                    return trafos.pi_model_with(el, static_cast<real_t_>(trafo_r(row, col)), static_cast<real_t_>(trafo_x(row, col)),
                                                c(trafo_h1(row, col)), c(trafo_h2(row, col)),
                                                static_cast<real_t_>(trafo_ratio(row, col)),
                                                static_cast<real_t_>(trafo_shift(row, col)));
                }, out);
    }
    return out;
}

}  // namespace

BranchParamBlocks branch_param_blocks(const ls2g::LSGrid& grid,
                                      const Eigen::Ref<const Eigen::VectorXi>& line_ids,
                                      const Eigen::Ref<const ParamRealMatRM>& line_r,
                                      const Eigen::Ref<const ParamRealMatRM>& line_x,
                                      const Eigen::Ref<const ParamCplxMatRM>& line_h1,
                                      const Eigen::Ref<const ParamCplxMatRM>& line_h2,
                                      const Eigen::Ref<const Eigen::VectorXi>& trafo_ids,
                                      const Eigen::Ref<const ParamRealMatRM>& trafo_r,
                                      const Eigen::Ref<const ParamRealMatRM>& trafo_x,
                                      const Eigen::Ref<const ParamCplxMatRM>& trafo_h1,
                                      const Eigen::Ref<const ParamCplxMatRM>& trafo_h2,
                                      const Eigen::Ref<const ParamRealMatRM>& trafo_ratio,
                                      const Eigen::Ref<const ParamRealMatRM>& trafo_shift)
{
    return branch_param_blocks_impl(grid.get_powerlines_as_data(), grid.get_trafos_as_data(),
                                    line_ids, line_r, line_x, line_h1, line_h2,
                                    trafo_ids, trafo_r, trafo_x, trafo_h1, trafo_h2, trafo_ratio, trafo_shift);
}

bool bridge_has_branch_params()
{
    return has_pi_model_with<std::decay_t<decltype(std::declval<const ls2g::LSGrid&>().get_powerlines_as_data())>>::value;
}

LedgerData drop_multislack_augmentation(LedgerData in,
                                        const Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor>& Ybus_rm)
{
    if (!in.has_multislack()) return in;

    // an angle reference no unit of which shares the slack would take the balance of a bus
    // with nothing to give it: the bus with the largest share is the reference instead
    int ref = ledger_reference_bus(in);
    if (ref < 0)
        throw std::runtime_error("drop_multislack_augmentation: the ledger has no single reference");
    if (in.slack_weights[static_cast<size_t>(ref)] == 0.) {
        const auto best = std::max_element(in.slack_weights.begin(), in.slack_weights.end());
        if (best != in.slack_weights.end() && *best > 0.) {
            ref = static_cast<int>(best - in.slack_weights.begin());
            move_reference(in, ref, Ybus_rm);
        }
    }

    const int old_dim = in.dim_J;
    const int n_bus   = static_cast<int>(in.p_row_of_bus.size());

    // The fixed phasors of the bare layout, which own no P equation without MultiSlack: the
    // reference and every bus sharing the slack. A slack bus of weight 0 (its units held at a
    // bound) is an ordinary one.
    std::vector<char> in_pvpq(n_bus, 1);
    for (int b = 0; b < n_bus; ++b)
        if (b == ref || in.slack_weights[static_cast<size_t>(b)] != 0.) in_pvpq[b] = 0;

    // Surplus rows/cols = everything the bare layout would not have.
    std::vector<char> row_drop(old_dim, 0), col_drop(old_dim, 0);
    int n_row_drop = 0, n_col_drop = 0;
    col_drop[in.slack_col] = 1;
    ++n_col_drop;
    for (int b = 0; b < n_bus; ++b) {
        if (in_pvpq[b]) continue;
        const int pr = in.p_row_of_bus[b];
        const int tc = in.theta_col_of_bus[b];
        if (pr >= 0 && !row_drop[pr]) { row_drop[pr] = 1; ++n_row_drop; }
        if (tc >= 0 && !col_drop[tc]) { col_drop[tc] = 1; ++n_col_drop; }
    }
    if (n_row_drop != n_col_drop)
        throw std::runtime_error(
            "drop_multislack_augmentation: the MultiSlack augmentation is not "
            "square (" + std::to_string(n_row_drop) + " surplus rows vs "
            + std::to_string(n_col_drop) + " surplus columns) — the ledger does "
            "not have the layout this transform assumes. Use "
            "use_distributed_slack=true.");

    // old → new index maps (-1 = deleted).
    std::vector<int> row_new(old_dim, -1), col_new(old_dim, -1);
    for (int i = 0, r = 0, c = 0; i < old_dim; ++i) {
        if (!row_drop[i]) row_new[i] = r++;
        if (!col_drop[i]) col_new[i] = c++;
    }
    const int new_dim = old_dim - n_row_drop;

    LedgerData out = in;
    // deleting indices invalidates lightsim2grid's ordering constraints (prototype)
    out.ord_constraints_read = false;
    out.ord_follow_ptr.clear(); out.ord_follow.clear();
    out.ord_lead_ptr.clear();   out.ord_lead.clear(); out.ord_in_order.clear();
    out.dim_J = new_dim;

    // Skeleton: drop the surplus rows, and the surplus columns of every kept
    // row. Nothing is ever added — the augmented pattern is a superset.
    out.J_outer.clear();
    out.J_inner.clear();
    out.J_outer.reserve(static_cast<size_t>(new_dim) + 1);
    out.J_inner.reserve(in.J_inner.size());
    out.J_outer.push_back(0);
    for (int r = 0; r < old_dim; ++r) {
        if (row_drop[r]) continue;
        for (int k = in.J_outer[r]; k < in.J_outer[r + 1]; ++k) {
            const int c = in.J_inner[k];
            if (!col_drop[c]) out.J_inner.push_back(col_new[c]);
        }
        out.J_outer.push_back(static_cast<int>(out.J_inner.size()));
    }

    remap_map(out.p_row_of_bus,     row_new);
    remap_map(out.q_row_of_bus,     row_new);
    remap_map(out.theta_col_of_bus, col_new);
    remap_map(out.vm_col_of_bus,    col_new);
    remap_map(out.q_col_of_bus,     col_new);

    remap_pairs(out.p_buses,     out.p_rows,     row_new);
    remap_pairs(out.q_buses,     out.q_rows,     row_new);
    remap_pairs(out.theta_buses, out.theta_cols, col_new);
    remap_pairs(out.vm_buses,    out.vm_cols,    col_new);

    // VoltageControl keeps its own per-controller Q columns (never surplus:
    // they are not theta columns and not slack_col). Its custom rows are
    // reconstructed downstream as the LAST vc_n_controllers() rows of J, which
    // stays correct under deletion because only P rows — all of which precede
    // them — are removed.
    for (int& c : out.vc_q_col) {
        if (c < 0) continue;
        const int nc = col_new[c];
        if (nc < 0)
            throw std::runtime_error(
                "drop_multislack_augmentation: a VoltageControl Q column "
                "collided with the MultiSlack augmentation — cannot drop the "
                "distributed slack without also dropping that controller.");
        c = nc;
    }

    // Explicit VC custom rows (only present once ledger_extend.hpp froze them;
    // the factories drop the slack BEFORE that, so normally empty here).
    for (int& r : out.vc_v_rows) if (r >= 0) r = row_new[r];
    for (auto& rows : out.vc_share_rows)
        for (int& r : rows) if (r >= 0) r = row_new[r];
    if (!out.switchable_vm_buses.empty())
        throw std::runtime_error(
            "drop_multislack_augmentation: must run before add_switchable_vm_buses");

    // MultiSlack itself is gone: the feature kernels are gated on slack_col>=0.
    out.slack_col = -1;
    out.slack_weights.clear();
    out.slack_absorbed_gt = 0.0;
    return out;
}

int forced_reference_bus_solver(const ls2g::LSGrid& grid, int n_bus_solver)
{
    // grid bus id, -1 when the reference is the grid's own choice
    const int forced = grid.get_angle_ref_bus_by_user() ? grid.get_angle_ref_bus() : -1;
    if (forced < 0) return -1;
    const std::vector<int> me_to_solver = grid.id_me_to_ac_solver_numpy();
    int b = forced;
    if (!me_to_solver.empty())
        b = (forced < static_cast<int>(me_to_solver.size())) ? me_to_solver[forced] : -1;
    return (b >= 0 && b < n_bus_solver) ? b : -1;
}

std::vector<int> reference_rank_solver(const ls2g::LSGrid& grid, int n_bus_solver)
{
    // LSGrid::_angle_ref_rule as a rank: nominal voltage, branch ends, the generators'
    // total max_p, then the lower grid id
    const std::vector<int> me_to_solver = grid.id_me_to_ac_solver_numpy();
    const auto vn_kv = grid.get_bus_vn_kv();
    const int nb_me = static_cast<int>(vn_kv.size());
    std::vector<int> ends(static_cast<size_t>(nb_me), 0);
    grid.get_powerlines_as_data().nb_line_end(ends);
    grid.get_trafos_as_data().nb_line_end(ends);
    grid.get_dclines().nb_line_end(ends);
    std::vector<double> max_p(static_cast<size_t>(nb_me), 0.);
    const ls2g::GeneratorContainer& gens = grid.get_generators();
    for (int g = 0; g < gens.nb(); ++g) {
        if (!gens.get_status(g)) continue;
        const int b = gens.get_bus(g).cast_int();
        const double p = static_cast<double>(gens.get_max_p(g));
        if (b >= 0 && b < nb_me && std::isfinite(p)) max_p[static_cast<size_t>(b)] += p;
    }
    std::vector<std::pair<int, int>> in_solver;   // (grid id, solver id)
    for (int b = 0; b < nb_me; ++b) {
        const int k = me_to_solver.empty() ? b
            : (b < static_cast<int>(me_to_solver.size()) ? me_to_solver[static_cast<size_t>(b)] : -1);
        if (k >= 0 && k < n_bus_solver) in_solver.emplace_back(b, k);
    }
    std::sort(in_solver.begin(), in_solver.end(), [&](const auto& x, const auto& y) {
        const size_t a = static_cast<size_t>(x.first), b = static_cast<size_t>(y.first);
        if (vn_kv(x.first) != vn_kv(y.first)) return vn_kv(x.first) > vn_kv(y.first);
        if (ends[a] != ends[b]) return ends[a] > ends[b];
        if (max_p[a] != max_p[b]) return max_p[a] > max_p[b];
        return a < b;
    });
    std::vector<int> rank(static_cast<size_t>(std::max(n_bus_solver, 0)), n_bus_solver);
    for (size_t k = 0; k < in_solver.size(); ++k) rank[static_cast<size_t>(in_solver[k].second)] = static_cast<int>(k);
    return rank;
}

// lightsim2grid 1.4.0 lets loads and static generators join the slack too. The base solve
// takes them (its weights are per bus); what works per unit here -- the rows' re-weighting,
// the pre-pass, the active-power check, the DistributedSlack loop -- knows generators and
// storage units only: refused rather than solved with their share left out.
static void refuse_load_sgen_slack(const ls2g::LSGrid& grid, const char* who)
{
    const auto check = [&](const auto& container, const char* family, const char* setter) {
        for (int k = 0; k < container.nb(); ++k) {
            if (!container.get_status()[static_cast<size_t>(k)] || !(container.get_join_slack_weight(k) > 0.)) continue;
            throw std::runtime_error(std::string(who) + ": " + family + " " + std::to_string(k) + " can join the slack, "
                "which gpusim2grid does not support here (only generators and storage units; AcPfGPU and "
                "InjectionSweepGPU without outer loops nor physical checks take it). Take it out with " + setter + ".");
        }
    };
    check(grid.get_loads_as_data(), "load", "LSGrid.set_load_can_join_slack");
    check(grid.get_static_generators(), "static generator", "LSGrid.set_sgen_can_join_slack");
}

SlackRedistributionData extract_slack_redistribution_data(const ls2g::LSGrid& grid, int n_bus_solver,
                                                          const std::vector<int>& extra_gens,
                                                          const std::vector<int>& extra_stos)
{
    // the units only a row's own weight brings in (set_gen_slack_weights): listed where the
    // grid would list them, with weight 0 (inert unless a row gives them one)
    const std::set<int> extra_gen(extra_gens.begin(), extra_gens.end());
    const std::set<int> extra_sto(extra_stos.begin(), extra_stos.end());
    const std::vector<int> me_to_solver = grid.id_me_to_ac_solver_numpy();
    auto to_solver = [&](int bus_me) -> int {
        int b = bus_me;
        if (!me_to_solver.empty())
            b = (bus_me >= 0 && bus_me < static_cast<int>(me_to_solver.size())) ? me_to_solver[bus_me] : -1;
        return (b >= 0 && b < n_bus_solver) ? b : -1;
    };
    std::vector<int>    kind, el_id, bus, in_slack;
    std::vector<double> weight, min_p, max_p, target;

    // generators by id, then storage units by id (upstream's append_participants
    // order): connected, able to join the slack with a positive weight, in the solved
    // system; one held at a bound (its slack_status) is in the pre-pass only, in_slack 0
    const ls2g::GeneratorContainer& gens = grid.get_generators();
    SlackRedistributionData d;
    d.n_gen = gens.nb();
    d.gen_bus_solver.resize(d.n_gen);
    d.gens_target_p_mw.resize(d.n_gen);
    for (int g = 0; g < d.n_gen; ++g) {
        const ls2g::GenInfo gi(gens, g);
        const int b = gi.connected ? to_solver(gi.bus_id) : -1;
        d.gen_bus_solver(g)  = b;
        d.gens_target_p_mw(g) = static_cast<eigen_real_type>(gi.target_p_mw);
        if (b < 0) continue;
        const bool g_in_slack = gens.is_slack(g);
        double g_w = static_cast<double>(gens.get_join_slack_weight(g));
        if (!(g_w > 1e-12)) {
            if (!extra_gen.count(g)) continue;
            g_w = 0.;
        }
        kind.push_back(SLACK_UNIT_GENERATOR);
        el_id.push_back(g);
        bus.push_back(b);
        in_slack.push_back(g_in_slack ? 1 : 0);
        weight.push_back(g_w);
        min_p.push_back(static_cast<double>(gi.min_p_mw));
        max_p.push_back(static_cast<double>(gi.max_p_mw));
        target.push_back(static_cast<double>(gi.target_p_mw));
    }
    const ls2g::StorageContainer& stos = grid.get_storages();
    d.n_sto = stos.nb();
    for (int s = 0; s < d.n_sto; ++s) {
        const ls2g::StorageInfo si(stos, s);
        const int b = si.connected ? to_solver(si.bus_id) : -1;
        if (b < 0) continue;
        const bool s_in_slack = stos.is_slack(s);
        double s_w = static_cast<double>(stos.get_join_slack_weight(s));
        if (!(s_w > 1e-12)) {
            if (!extra_sto.count(s)) continue;
            s_w = 0.;
        }
        kind.push_back(SLACK_UNIT_STORAGE);
        el_id.push_back(s);
        bus.push_back(b);
        in_slack.push_back(s_in_slack ? 1 : 0);
        weight.push_back(s_w);
        min_p.push_back(static_cast<double>(si.min_p_mw));
        max_p.push_back(static_cast<double>(si.max_p_mw));
        target.push_back(-static_cast<double>(si.target_p_mw));   // load -> generator convention
    }
    auto iv = [](const std::vector<int>& v) { return Eigen::VectorXi::Map(v.data(), static_cast<Eigen::Index>(v.size())).eval(); };
    auto rv = [](const std::vector<double>& v) {
        RealVect r(static_cast<Eigen::Index>(v.size()));
        for (size_t i = 0; i < v.size(); ++i) r(static_cast<Eigen::Index>(i)) = static_cast<eigen_real_type>(v[i]);
        return r;
    };
    d.n_units     = static_cast<int>(kind.size());
    d.kind        = iv(kind);
    d.el_id       = iv(el_id);
    d.bus_solver  = iv(bus);
    d.weight      = rv(weight);
    d.min_p_mw    = rv(min_p);
    d.max_p_mw    = rv(max_p);
    d.target_p_mw = rv(target);
    d.in_slack    = iv(in_slack);

    // the shunts' active power at 1 pu per solver bus: not in the AC Sbus
    d.shunt_p_mw = RealVect::Zero(std::max(n_bus_solver, 0));
    const ls2g::ShuntContainer& shunts = grid.get_shunts();
    const std::vector<bool>& sh_status = shunts.get_status();
    const auto& sh_bus = shunts.get_bus_id();
    const auto sh_p = shunts.get_target_p();
    for (int k = 0; k < shunts.nb(); ++k) {
        if (!sh_status[static_cast<size_t>(k)]) continue;
        const int b = to_solver(sh_bus(k).cast_int());
        if (b < 0) continue;
        d.shunt_p_mw(b) += static_cast<eigen_real_type>(sh_p(k));
    }
    d.sn_mva = static_cast<double>(grid.get_sn_mva());
    // the active injection of the grid's own set-points (what a scenario row's
    // injection change is measured against): its solver Sbus, when it has one
    const CplxVect sbus = grid.get_Sbus_solver();
    if (sbus.size() == n_bus_solver && n_bus_solver > 0)
        d.base_p_mw = static_cast<double>(sbus.real().sum()) * d.sn_mva;
    d.validate(n_bus_solver);
    return d;
}

ElementTripData extract_element_trip_data(const ls2g::LSGrid& grid, int n_bus_solver)
{
    const std::vector<int> me_to_solver = grid.id_me_to_ac_solver_numpy();
    auto to_solver = [&](int bus_me) -> int {
        int b = bus_me;
        if (!me_to_solver.empty())
            b = (bus_me >= 0 && bus_me < static_cast<int>(me_to_solver.size())) ? me_to_solver[bus_me] : -1;
        return (b >= 0 && b < n_bus_solver) ? b : -1;
    };
    ElementTripData d;
    d.sn_mva = static_cast<double>(grid.get_sn_mva());
    const double sn = d.sn_mva;

    // shunts: the coefficient lightsim2grid's ShuntContainer::_fillYbus stamps
    const ls2g::ShuntContainer& shunts = grid.get_shunts();
    d.n_shunt = shunts.nb();
    d.shunt_bus.assign(static_cast<size_t>(d.n_shunt), -1);
    d.shunt_y_re.assign(static_cast<size_t>(d.n_shunt), 0.);
    d.shunt_y_im.assign(static_cast<size_t>(d.n_shunt), 0.);
    d.shunt_p_mw.assign(static_cast<size_t>(d.n_shunt), 0.);
    d.shunt_regulating.assign(static_cast<size_t>(d.n_shunt), 0);
    {
        const std::vector<bool>& status = shunts.get_status();
        const auto& bus = shunts.get_bus_id();
        const auto p = shunts.get_target_p();
        const auto q = shunts.get_target_q();
        for (int k = 0; k < d.n_shunt; ++k) {
            const size_t kk = static_cast<size_t>(k);
            d.shunt_regulating[kk] = (shunts.has_sections(k) && shunts.get_section_regulating(k)) ? 1 : 0;
            if (!status[kk]) continue;
            d.shunt_bus[kk] = to_solver(bus(k).cast_int());
            d.shunt_p_mw[kk] = static_cast<double>(p(k));
            const bool sn_not_1 = std::abs(sn - 1.) > 1e-8;
            d.shunt_y_re[kk] = static_cast<double>(p(k)) / (sn_not_1 ? sn : 1.);
            d.shunt_y_im[kk] = -static_cast<double>(q(k)) / (sn_not_1 ? sn : 1.);
        }
    }

    // loads
    const auto& loads = grid.get_loads_as_data();
    d.n_load = loads.nb();
    d.load_bus.assign(static_cast<size_t>(d.n_load), -1);
    d.load_p_mw.assign(static_cast<size_t>(d.n_load), 0.);
    d.load_q_mvar.assign(static_cast<size_t>(d.n_load), 0.);
    {
        const std::vector<bool>& status = loads.get_status();
        const auto& bus = loads.get_bus_id();
        const auto p = loads.get_target_p();
        const auto q = loads.get_target_q();
        for (int k = 0; k < d.n_load; ++k) {
            const size_t kk = static_cast<size_t>(k);
            if (!status[kk]) continue;
            d.load_bus[kk] = to_solver(bus(k).cast_int());
            d.load_p_mw[kk] = static_cast<double>(p(k));
            d.load_q_mvar[kk] = static_cast<double>(q(k));
        }
    }

    // generators' active set-points
    const auto gen_p = grid.get_gen_target_p();
    d.n_gen = static_cast<int>(gen_p.size());
    d.gen_target_p_mw.assign(static_cast<size_t>(d.n_gen), 0.);
    for (int g = 0; g < d.n_gen; ++g) d.gen_target_p_mw[static_cast<size_t>(g)] = static_cast<double>(gen_p(g));

    const std::set<int> group_buses = grid.get_group_controlled_buses();  // GRID bus ids
    const auto on_group = [&](int bus_me) { return bus_me >= 0 && group_buses.count(bus_me) > 0; };

    // static generators
    const auto& sgens = grid.get_static_generators();
    d.n_sgen = sgens.nb();
    d.sgen_bus.assign(static_cast<size_t>(d.n_sgen), -1);
    d.sgen_p_mw.assign(static_cast<size_t>(d.n_sgen), 0.);
    d.sgen_q_mvar.assign(static_cast<size_t>(d.n_sgen), 0.);
    for (int k = 0; k < d.n_sgen; ++k) {
        if (!sgens.get_status()[static_cast<size_t>(k)]) continue;
        d.sgen_bus[static_cast<size_t>(k)] = to_solver(sgens.get_bus_id()(k).cast_int());
        d.sgen_p_mw[static_cast<size_t>(k)] = static_cast<double>(sgens.get_target_p()(k));
        d.sgen_q_mvar[static_cast<size_t>(k)] = static_cast<double>(sgens.get_target_q()(k));
    }

    // storage units
    const auto& storages = grid.get_storages();
    d.n_storage = storages.nb();
    d.storage_bus.assign(static_cast<size_t>(d.n_storage), -1);
    d.storage_p_mw.assign(static_cast<size_t>(d.n_storage), 0.);
    d.storage_q_mvar.assign(static_cast<size_t>(d.n_storage), 0.);
    d.storage_on_group.assign(static_cast<size_t>(d.n_storage), 0);
    d.storage_checked.assign(static_cast<size_t>(d.n_storage), 0);
    for (int k = 0; k < d.n_storage; ++k) {
        const size_t kk = static_cast<size_t>(k);
        if (!storages.get_status()[kk]) continue;
        const int bus_me = storages.get_bus_id()(k).cast_int();
        const bool regulates = storages.is_local_voltage_controller(k);
        d.storage_bus[kk] = to_solver(bus_me);
        d.storage_p_mw[kk] = static_cast<double>(storages.get_target_p()(k));
        if (!storages.get_voltage_regulator_on(k)) d.storage_q_mvar[kk] = static_cast<double>(storages.get_target_q()(k));
        d.storage_on_group[kk] = (regulates && on_group(bus_me)) ? 1 : 0;
        d.storage_checked[kk] = (regulates || storages.get_join_slack_weight(k) > 0.) ? 1 : 0;
    }

    // static var compensators
    const auto& svcs = grid.get_svcs();
    d.n_svc = svcs.nb();
    d.svc_bus.assign(static_cast<size_t>(d.n_svc), -1);
    d.svc_b0_pu.assign(static_cast<size_t>(d.n_svc), 0.);
    d.svc_q_mvar.assign(static_cast<size_t>(d.n_svc), 0.);
    d.svc_voltage.assign(static_cast<size_t>(d.n_svc), 0);
    d.svc_standby.assign(static_cast<size_t>(d.n_svc), 0);
    d.svc_frozen.assign(static_cast<size_t>(d.n_svc), 0);
    for (int k = 0; k < d.n_svc; ++k) {
        const size_t kk = static_cast<size_t>(k);
        if (!svcs.get_status(k)) continue;
        d.svc_bus[kk] = to_solver(svcs.get_bus_id()(k).cast_int());
        d.svc_b0_pu[kk] = static_cast<double>(svcs.get_b0_pu(k));
        if (svcs.get_regulation_mode(k) == ls2g::SvcContainer::RegulationMode::REACTIVE_POWER)
            d.svc_q_mvar[kk] = static_cast<double>(svcs.get_target_q()(k));
        d.svc_voltage[kk] = svcs.get_regulation_mode(k) == ls2g::SvcContainer::RegulationMode::VOLTAGE ? 1 : 0;
        d.svc_standby[kk] = svcs.get_standby(k) ? 1 : 0;
        d.svc_frozen[kk] = svcs.get_can_be_pv(k) ? 1 : 0;
    }

    // HVDC lines
    const auto& hvdc_lines = grid.get_dclines();
    d.n_hvdc = static_cast<int>(hvdc_lines.nb());
    d.hvdc_on.assign(static_cast<size_t>(d.n_hvdc), 0);
    d.hvdc_droop.assign(static_cast<size_t>(d.n_hvdc), 0);
    d.hvdc_regulating.assign(static_cast<size_t>(d.n_hvdc), 0);
    d.hvdc_station_bus.assign(2 * static_cast<size_t>(d.n_hvdc), -1);
    d.hvdc_station_p_mw.assign(2 * static_cast<size_t>(d.n_hvdc), 0.);
    d.hvdc_station_q_mvar.assign(2 * static_cast<size_t>(d.n_hvdc), 0.);
    for (int h = 0; h < d.n_hvdc; ++h) {
        const size_t hh = static_cast<size_t>(h);
        if (!hvdc_lines.get_status_global()[hh]) continue;
        d.hvdc_on[hh] = 1;
        d.hvdc_droop[hh] = hvdc_lines.is_droop_active(h) ? 1 : 0;
        for (int side = 1; side <= 2; ++side) {
            const ls2g::ConverterStationContainer& st = side == 1 ? hvdc_lines.get_stations_side_1()
                                                                  : hvdc_lines.get_stations_side_2();
            const size_t k = 2 * hh + static_cast<size_t>(side - 1);
            const int bus_me = hvdc_lines.get_station_bus(h, side).cast_int();
            const bool regulates = hvdc_lines.station_is_voltage_controller(h, side);
            if (regulates) d.hvdc_regulating[hh] = 1;
            if (!st.get_status()[hh]) continue;
            d.hvdc_station_bus[k] = to_solver(bus_me);
            d.hvdc_station_p_mw[k] = static_cast<double>(st.get_target_p(h));
            if (!st.get_voltage_regulator_on(h)) d.hvdc_station_q_mvar[k] = static_cast<double>(st.get_target_q()(h));
        }
    }
    return d;
}

GenContingencyData extract_gen_contingency_data(const ls2g::LSGrid& grid, int n_bus_solver)
{
    const ls2g::GeneratorContainer& gens = grid.get_generators();
    const int n_gen = gens.nb();
    const std::vector<int> me_to_solver = grid.id_me_to_ac_solver_numpy();
    const std::set<int> group_buses = grid.get_group_controlled_buses();  // GRID bus ids

    GenContingencyData d;
    d.n_gen = n_gen;
    d.bus.assign(n_gen, -1);
    d.status.assign(n_gen, 0);
    d.local_vreg.assign(n_gen, 0);
    d.remote_vreg.assign(n_gen, 0);
    d.on_group_bus.assign(n_gen, 0);
    d.slack_participant.assign(n_gen, 0);
    d.slack_weight.assign(n_gen, 0.0);
    d.vreg_on.assign(n_gen, 0);
    d.target_q_mvar.assign(n_gen, 0.0);

    for (int g = 0; g < n_gen; ++g) {
        const ls2g::GenInfo gi(gens, g);
        d.status[g]        = gi.connected ? 1 : 0;
        // the raw weight is kept by a unit that takes no share: 0 for those
        d.slack_weight[g]  = gens.is_slack(g) ? static_cast<double>(gens.get_slack_weight(g)) : 0.;
        d.vreg_on[g]       = gi.voltage_regulator_on ? 1 : 0;
        d.target_q_mvar[g] = static_cast<double>(gi.target_q_mvar);
        if (!gi.connected) continue;
        const int bus_me = gi.bus_id;
        int bus_solver = bus_me;
        if (!me_to_solver.empty()) {
            bus_solver = (bus_me >= 0 && bus_me < static_cast<int>(me_to_solver.size()))
                         ? me_to_solver[bus_me] : -1;
        }
        if (bus_solver < 0 || bus_solver >= n_bus_solver) bus_solver = -1;
        d.bus[g]          = bus_solver;
        d.local_vreg[g]   = gen_local_vreg(gens, g)  ? 1 : 0;
        d.remote_vreg[g]  = gen_remote_vreg(gens, g) ? 1 : 0;
        d.on_group_bus[g] = (bus_me >= 0 && group_buses.count(bus_me) > 0) ? 1 : 0;
        d.slack_participant[g] = gens.is_slack(g) ? 1 : 0;
    }

    // the storage units taking part in the distributed slack: a constant term of
    // every row's re-weighting, since no row disconnects one
    d.storage_slack_weight_bus.assign(static_cast<size_t>(std::max(n_bus_solver, 0)), 0.0);
    const ls2g::StorageContainer& storages = grid.get_storages();
    for (int s = 0; s < storages.nb(); ++s) {
        const ls2g::StorageInfo si(storages, s);
        if (!si.connected || !si.is_slack || std::abs(static_cast<double>(si.slack_weight)) <= 1e-12) continue;
        const int bus_me = si.bus_id;
        int bus_solver = bus_me;
        if (!me_to_solver.empty()) {
            bus_solver = (bus_me >= 0 && bus_me < static_cast<int>(me_to_solver.size()))
                         ? me_to_solver[bus_me] : -1;
        }
        if (bus_solver < 0 || bus_solver >= n_bus_solver) continue;
        d.storage_slack_weight_bus[static_cast<size_t>(bus_solver)] += static_cast<double>(si.slack_weight);
    }

    // the other local regulators of a bus (BaseBatchSweep::_maybe_prepare_gen_contingency's
    // storages_of_bus / stations_of_bus), and the storage units of the slack by id
    const auto bus_of = [&](int bus_me) {
        int bus_solver = bus_me;
        if (!me_to_solver.empty())
            bus_solver = (bus_me >= 0 && bus_me < static_cast<int>(me_to_solver.size())) ? me_to_solver[bus_me] : -1;
        return (bus_solver >= 0 && bus_solver < n_bus_solver) ? bus_solver : -1;
    };
    d.n_storage = storages.nb();
    d.storage_vreg_bus.assign(static_cast<size_t>(d.n_storage), -1);
    d.storage_bus.assign(static_cast<size_t>(d.n_storage), -1);
    d.storage_slack_weight.assign(static_cast<size_t>(d.n_storage), 0.);
    d.storage_any_bus.assign(static_cast<size_t>(d.n_storage), -1);
    for (int s = 0; s < d.n_storage; ++s) {
        const ls2g::StorageInfo si(storages, s);
        if (!si.connected) continue;
        const int b = bus_of(si.bus_id);
        d.storage_any_bus[static_cast<size_t>(s)] = b;
        if (storages.is_local_voltage_controller(s)) d.storage_vreg_bus[static_cast<size_t>(s)] = b;
        if (si.is_slack && std::abs(static_cast<double>(si.slack_weight)) > 1e-12) {
            d.storage_bus[static_cast<size_t>(s)] = b;
            d.storage_slack_weight[static_cast<size_t>(s)] = static_cast<double>(si.slack_weight);
        }
    }
    const auto& hvdc_lines = grid.get_dclines();
    d.n_hvdc = static_cast<int>(hvdc_lines.nb());
    d.station_vreg_bus.assign(2 * static_cast<size_t>(d.n_hvdc), -1);
    for (int h = 0; h < d.n_hvdc; ++h) {
        if (!hvdc_lines.get_status_global()[static_cast<size_t>(h)]) continue;
        for (int side = 1; side <= 2; ++side)
            // (a station on a bus a group holds is a controller of that group, not of the PV path)
            if (hvdc_lines.station_is_voltage_controller(h, side) &&
                group_buses.count(hvdc_lines.get_station_bus(h, side).cast_int()) == 0)
                d.station_vreg_bus[static_cast<size_t>(2 * h + side - 1)] = bus_of(hvdc_lines.get_station_bus(h, side).cast_int());
    }
    return d;
}

LedgerData extract_ledger_data(const ls2g::LSGrid& grid, bool presolved_v, double tol)
{
    LedgerData ld;
    {
        const std::set<int> free_vm = grid.get_pq_slack_solver_buses();
        ld.vc_free_vm_slack_buses.assign(free_vm.begin(), free_vm.end());
    }

    // Augmented J sparsity skeleton in RowMajor CSR (structure only). get_J_solver
    // hands back lightsim2grid's compressed ColMajor J; its index arrays are
    // transposed into gpusim2grid's CSR convention (outer = row) with one
    // counting sort -- walking the columns in order leaves every row's column
    // indices sorted -- rather than converting through a second Eigen matrix
    // and makeCompressed.
    {
        const Eigen::Ref<const Eigen::SparseMatrix<eigen_real_type>> J_cm = grid.get_J_solver();
        ld.dim_J = static_cast<int>(J_cm.rows());
        const int  nnz_J    = static_cast<int>(J_cm.nonZeros());
        const int* cm_outer = J_cm.outerIndexPtr();
        const int* cm_inner = J_cm.innerIndexPtr();
        ld.J_outer.assign(static_cast<size_t>(ld.dim_J) + 1, 0);
        for (int p = 0; p < nnz_J; ++p) ++ld.J_outer[static_cast<size_t>(cm_inner[p]) + 1];
        for (int r = 0; r < ld.dim_J; ++r) ld.J_outer[r + 1] += ld.J_outer[r];
        ld.J_inner.resize(static_cast<size_t>(nnz_J));
        std::vector<int> head(ld.J_outer.begin(), ld.J_outer.end() - 1);
        for (int c = 0; c < static_cast<int>(J_cm.outerSize()); ++c)
            for (int p = cm_outer[c]; p < cm_outer[c + 1]; ++p)
                ld.J_inner[static_cast<size_t>(head[cm_inner[p]]++)] = c;
    }

    // NRLedger bus→row/col maps (solver numbering, size n_bus, -1 absent).
    ld.p_row_of_bus     = to_int_vector(grid.get_p_to_J_row_solver());
    ld.q_row_of_bus     = to_int_vector(grid.get_q_to_J_row_solver());
    ld.theta_col_of_bus = to_int_vector(grid.get_theta_to_J_col_solver());
    ld.vm_col_of_bus    = to_int_vector(grid.get_vm_to_J_col_solver());
    ld.q_col_of_bus     = to_int_vector(grid.get_q_to_J_col_solver());
    ld.n_bus            = static_cast<int>(ld.p_row_of_bus.size());

    // NRLedger compact (bus, row/col) registration pair lists -- preserve every
    // registration (unlike the bus-keyed maps above, "last registration wins").
    // NRSystem's own residual assembly iterates these; the augmented-Jacobian
    // scatter/residual reconstruction below must match it exactly.
    ld.p_buses     = to_int_vector(grid.get_p_buses_solver());
    ld.p_rows      = to_int_vector(grid.get_p_rows_solver());
    ld.q_buses     = to_int_vector(grid.get_q_buses_solver());
    ld.q_rows      = to_int_vector(grid.get_q_rows_solver());
    ld.theta_buses = to_int_vector(grid.get_theta_buses_solver());
    ld.theta_cols  = to_int_vector(grid.get_theta_cols_solver());
    ld.vm_buses    = to_int_vector(grid.get_vm_buses_solver());
    ld.vm_cols     = to_int_vector(grid.get_vm_cols_solver());

    // MultiSlack: slack_col (-1 when distributed slack inactive) + slack weights.
    ld.slack_col = grid.get_slack_col_solver();
    if (ld.slack_col >= 0) {
        ls2g::RealVect sw = grid.get_slack_weights_solver();
        ld.slack_weights.assign(sw.data(), sw.data() + sw.size());
    }

    // HVDC angle-droop: pull the connected droop lines (solver numbering, pu) via
    // the same path the NRSystem's Hvdc extension uses. Empty when none.
    {
        ls2g::HvdcDroopSolverData h;
        ls2g::fill_hvdc_droop_data_from_grid(&grid, h, /*ac=*/true);
        const int nh = h.size();
        auto to_iv = [](const Eigen::VectorXi& v) {
            return std::vector<int>(v.data(), v.data() + v.size());
        };
        auto to_dv = [](const ls2g::RealVect& v) {
            return std::vector<double>(v.data(), v.data() + v.size());
        };
        if (nh > 0) {
            ld.hvdc_bus1   = to_iv(h.bus1);
            ld.hvdc_bus2   = to_iv(h.bus2);
            ld.hvdc_status = to_iv(h.status);
            ld.hvdc_p0     = to_dv(h.p0);
            ld.hvdc_k      = to_dv(h.k);
            ld.hvdc_lf1    = to_dv(h.lf1);
            ld.hvdc_lf2    = to_dv(h.lf2);
            ld.hvdc_r      = to_dv(h.r);
            ld.hvdc_pmax12 = to_dv(h.pmax12);
            ld.hvdc_pmax21 = to_dv(h.pmax21);
            ld.hvdc_connected1.assign(h.connected1.begin(), h.connected1.end());
            ld.hvdc_connected2.assign(h.connected2.begin(), h.connected2.end());
            // Grid hvdc id of each entry, replaying LSGrid::fill_hvdc_droop_solver_data's
            // own selection (droop enabled AND globally connected, ascending id) --
            // what compute_physical_violations reports. Only trusted when the replay
            // lands on the same count; otherwise left empty (entry index).
            {
                const ls2g::HvdcLineContainer& hv = grid.get_dclines();
                const std::vector<bool>& droop_on = hv.get_droop_enabled();
                const std::vector<bool>& glob_on  = hv.get_status_global();
                std::vector<int> ids;
                for (int hid = 0; hid < hv.nb(); ++hid)
                    if (droop_on[hid] && glob_on[hid]) ids.push_back(hid);
                if (static_cast<int>(ids.size()) == nh) ld.hvdc_id = ids;
            }
        }
    }

#ifdef LS2G_HAS_HVDC_AC_EMULATION_FROZEN
    // the lines an outer loop froze at their AC-emulation limit (droop off, so not in the
    // list above): nothing in the solve reads them, only the check of their release
    {
        ls2g::hvdc_p_check::HvdcPPlan plan;
        ls2g::hvdc_p_check::build_hvdc_p_plan(grid, grid.id_me_to_ac_solver(), plan);
        const double sn = static_cast<double>(grid.get_sn_mva());
        for (const ls2g::hvdc_p_check::HvdcPEntry& e : plan.lines) {
            if (e.frozen_dir == 0) continue;
            ld.hvdc_frz_bus1.push_back(e.bus1_solver);
            ld.hvdc_frz_bus2.push_back(e.bus2_solver);
            ld.hvdc_frz_dir.push_back(e.frozen_dir);
            ld.hvdc_frz_id.push_back(e.hvdc_id);
            ld.hvdc_frz_p0.push_back(static_cast<double>(e.p0_mw) / sn);
            ld.hvdc_frz_k.push_back(static_cast<double>(e.k_mw_per_rad) / sn);
            ld.hvdc_frz_limit.push_back(static_cast<double>(e.frozen_dir > 0 ? e.pmax_1to2_mw
                                                                               : e.pmax_2to1_mw) / sn);
        }
    }
#endif

    // VoltageControl (remote-regulating generators + voltage-mode SVCs): pull the
    // bordered-block physics (solver numbering, pu). Empty when none active.
    {
        ls2g::VoltageControlSolverData v;
        grid.fill_voltage_control_solver_data(v, /*ac=*/true);
        auto to_iv = [](const Eigen::VectorXi& a) {
            return std::vector<int>(a.data(), a.data() + a.size());
        };
        auto to_dv = [](const ls2g::RealVect& a) {
            return std::vector<double>(a.data(), a.data() + a.size());
        };
        if (v.n_controllers() > 0) {
            ld.vc_bus       = to_iv(v.bus);
            ld.vc_kind      = to_iv(v.kind);
            ld.vc_group     = to_iv(v.group);
            ld.vc_slope     = to_dv(v.slope);
            ld.vc_weight    = to_dv(v.weight);
            ld.vc_elem_id   = to_iv(v.elem_id);
            // held controllers (lightsim2grid's set_hold_frozen_regulators), when the
            // lightsim2grid built against has them: pinned at the generator's target Q
            ld.vc_held = vc_held_flags(v, 0);
            bool any_held = false;
            for (int h : ld.vc_held) any_held = any_held || h != 0;
            if (any_held) {
                ld.vc_q_held.assign(ld.vc_held.size(), 0.);
                const auto& gens = grid.get_generators();
                for (size_t j = 0; j < ld.vc_held.size(); ++j) {
                    // a held generator holds its target Q; a held SVC (a voltage
                    // monitor of the outer loops) 0 (VoltageControl::update_state)
                    if (!ld.vc_held[j] || ld.vc_kind[j] != 0) continue;
                    const int gen_id = ld.vc_elem_id[j];
                    if (gens.get_status(gen_id))
                        ld.vc_q_held[j] = gens.get_target_q_mvar(gen_id) / grid.get_sn_mva();
                }
            } else {
                ld.vc_held.clear();
            }
            ld.vc_reg_bus   = to_iv(v.reg_bus);
            ld.vc_grp_start = to_iv(v.grp_start);
            ld.vc_grp_count = to_iv(v.grp_count);
            ld.vc_v_set     = to_dv(v.v_set);
            // Per-controller Q column -- NOT ledger.q_col_of_bus (bus-keyed,
            // collides whenever two controllers share a bus). See LedgerData::
            // vc_q_col's own doc.
            ld.vc_q_col     = to_iv(grid.get_controller_q_col_solver());
        }
    }

    // presolved_v (init_from_n_powerflow) precondition: verify the grid is
    // actually solved before trusting anything derived from its converged
    // state, and (when an extension is active) pull lightsim2grid's own
    // converged extension state as ground truth for AcPfNrState's
    // presolved_v fast path to seed slack_absorbed/vc_q from directly,
    // instead of deriving them via a cuDSS solve. Mandatory and unconditional
    // whenever presolved_v is requested -- regardless of whether an
    // extension happens to be active.
    if (presolved_v) {
        auto& g = const_cast<ls2g::LSGrid&>(grid);
        auto t0 = std::chrono::steady_clock::now();
        // check_solution(V, check_q_limits=false): "check the kirchoff law"
        // against the CALLER-supplied V as-is, without lightsim2grid's own
        // NR-initialization heuristics (see LSGrid.hpp).
        //
        // MUST be grid-model (original) bus numbering -- get_V(), NOT
        // get_V_solver(). check_solution() internally calls pre_process_solver()
        // with V_proposed.size() as the ORIGINAL bus count and rebuilds its own
        // id_me_to_ac_solver_ mapping from it; passing the already-reduced
        // solver-numbering vector (get_V_solver(), size == n_bus_solver, smaller
        // whenever any bus is isolated/disconnected) makes that mapping too
        // small, and later bus-id lookups (e.g. fill_hvdc_droop_solver_data)
        // index past the end of it -- heap corruption ("free(): corrupted
        // unsorted chunks"), confirmed via gdb on a real ~47k-bus / 7270-solver-
        // bus grid with distributed slack + SVCs + HVDC droop (reproduces with
        // plain lightsim2grid alone, no gpusim2grid involved). get_V() relabels
        // back to the full original numbering LSGrid.cpp's own check_solution()
        // comment already warns about this exact class of bug.
        ls2g::CplxVect mismatch = g.check_solution(grid.get_V(), false);
        // it takes what a sharing generator or storage unit absorbs out of its bus' active
        // mismatch, not what a load or a static generator does (lightsim2grid 1.4.0): same here
        // -- the GPU then checks the whole residual, slack_absorbed included
        const auto takes_a_share = [&](const auto& container) {
            for (int k = 0; k < container.nb(); ++k) {
                if (!container.get_status()[static_cast<size_t>(k)] || !container.is_slack(k)) continue;
                const int b = container.get_bus(k).cast_int();
                if (b >= 0 && b < mismatch.size()) mismatch(b) = {0., std::imag(mismatch(b))};
            }
        };
        takes_a_share(g.get_loads_as_data());
        takes_a_share(g.get_static_generators());
        ld.t_ground_truth_check_ms = ms_since(t0);

        // check_solution() scales its result by sn_mva_ into physical (MW/MVAr)
        // units (LSGrid.cpp: "if (sn_mva_ != 1) res *= sn_mva_"), but `tol`/
        // `tol_base` is a per-unit ||F||_inf tolerance everywhere else in this
        // codebase (the GPU-side check, ac_pf's own convergence criterion, ...).
        // Undo that scaling before comparing so both sides are the same unit.
        const double sn_mva = static_cast<double>(g.get_sn_mva());
        const double norm_inf_pu = (mismatch.size() > 0
            ? mismatch.cwiseAbs().maxCoeff() : 0.0) / (sn_mva > 0. ? sn_mva : 1.);
        if (norm_inf_pu > tol) {
            throw std::runtime_error(
                "extract_ledger_data: presolved_v/init_from_n_powerflow requested "
                "but LSGrid::check_solution() reports ||mismatch||_inf (per-unit) = " +
                std::to_string(norm_inf_pu) + " exceeds tol = " + std::to_string(tol) +
                ". The grid is not actually solved for its own Ybus/Sbus (or was "
                "mutated since its last ac_pf()) -- re-solve before trusting Vinit, "
                "or disable init_from_n_powerflow.");
        }

        if (ld.slack_col >= 0) {
            ld.slack_absorbed_gt = static_cast<double>(g.get_slack_absorbed_solver());
            ld.has_ext_state_ground_truth = true;
        }
        if (!ld.vc_bus.empty()) {
            ls2g::RealVect qgt = g.get_controller_q_solver();
            ld.vc_q_gt.assign(qgt.data(), qgt.data() + qgt.size());
            ld.has_ext_state_ground_truth = true;
        }
    }

    // lightsim2grid's ordering constraints of this J (prototype,
    // docs/dev_notes/batched_lu_and_constrained_ordering.md): read whatever the
    // grid's linear solver, flattened (LedgerData::ord_*).
    {
        const ls2g::OrderingConstraints cons = grid.get_algo().get_ordering_constraints();
        ld.ord_follow_ptr.assign(1, 0);
        ld.ord_lead_ptr.assign(1, 0);
        for (const ls2g::OrderingConstraint& c : cons) {
            ld.ord_follow.insert(ld.ord_follow.end(), c.follow.begin(), c.follow.end());
            ld.ord_lead.insert(ld.ord_lead.end(), c.lead.begin(), c.lead.end());
            ld.ord_follow_ptr.push_back(static_cast<int>(ld.ord_follow.size()));
            ld.ord_lead_ptr.push_back(static_cast<int>(ld.ord_lead.size()));
            ld.ord_in_order.push_back(c.in_order ? 1 : 0);
        }
        ld.ord_constraints_read = true;
        // the fill-reducing order the grid's Newton starts from: bit 1 of its
        // config's ordering flags (int_params[4], NRAlgo::_ordering_flags; an
        // outer-loop algorithm forwards its inner Newton's config first)
        const ls2g::AlgoConfig cfg = grid.get_algo().get_config();
        ld.ord_fill_reducing = (cfg.int_params.size() > 4 && (cfg.int_params[4] & 2) != 0) ? 1 : 0;
    }
    return ld;
}

std::shared_ptr<AcPfNrSession>
make_acpf_session_from_lsgrid(
    const ls2g::LSGrid& grid,
    int    max_iter,
    double tol,
    int    device,
    bool   init_from_n_powerflow,
    bool   diag_stop_before_state_correction,
    ReorderingAlg reordering_alg,
    MatchingAlg matching_alg,
    PivotEpsilonAlg pivot_epsilon_alg,
    int ir_n_steps,
    bool   debug_base_case,
    int    scaling_max_voltage_change_override,
    double max_dVa_override,
    double max_dVm_override,
    bool   use_distributed_slack)
{
    auto& g = const_cast<ls2g::LSGrid&>(grid);
    Eigen::SparseMatrix<eigen_cplx_type> Ybus = g.get_Ybus_solver();
    if (Ybus.rows() == 0)
        throw std::runtime_error(
            "make_acpf_session_from_lsgrid: empty Ybus — has the grid been solved "
            "(ac_pf) before being handed to gpusim2grid?");

    CplxVect        V0    = grid.get_V_solver();
    CplxVect        Sbus  = grid.get_Sbus_solver();
    Eigen::VectorXi slack = grid.get_slack_ids_solver_numpy();
    RealVect        sw    = grid.get_slack_weights_solver();
    Eigen::VectorXi pv    = grid.get_pv_solver_numpy();
    Eigen::VectorXi pq    = grid.get_pq_solver_numpy();

    LedgerData ledger = extract_ledger_data(grid, init_from_n_powerflow, tol);
    if (!use_distributed_slack)
        ledger = drop_multislack_augmentation(ledger, Ybus);

    const auto [scaling, max_dVa, max_dVm] = resolve_scaling_policy(
        grid, scaling_max_voltage_change_override, max_dVa_override, max_dVm_override);

    return std::make_shared<AcPfNrSession>(
        Ybus, V0, Sbus, slack, sw, pv, pq, max_iter, tol, device, &ledger,
        /*presolved_v=*/init_from_n_powerflow,
        diag_stop_before_state_correction,
        reordering_alg, matching_alg, pivot_epsilon_alg, ir_n_steps, debug_base_case,
        scaling, max_dVa, max_dVm);
}

std::shared_ptr<AcPfNrSession>
make_acpf_session_from_lsgrid_with_sbus(
    const ls2g::LSGrid& grid,
    Eigen::Ref<const CplxVect> Sbus,
    int    max_iter,
    double tol,
    int    device,
    ReorderingAlg reordering_alg,
    MatchingAlg matching_alg,
    PivotEpsilonAlg pivot_epsilon_alg,
    int ir_n_steps)
{
    // Same as make_acpf_session_from_lsgrid, but with a caller-supplied Sbus
    // (solver numbering) instead of the grid's own get_Sbus_solver(). Used by
    // the differentiable power-flow path: the ledger's structural content
    // (row/col maps, sparsity, HVDC/VC constant params, slack weights) depends
    // only on topology/control configuration, not on the numeric Sbus of the
    // solve that produced it, so it can be reused across many different Sbus
    // values — exactly like the injection-sweep path already does.
    auto& g = const_cast<ls2g::LSGrid&>(grid);
    Eigen::SparseMatrix<eigen_cplx_type> Ybus = g.get_Ybus_solver();
    if (Ybus.rows() == 0)
        throw std::runtime_error(
            "make_acpf_session_from_lsgrid_with_sbus: empty Ybus — has the grid "
            "been solved (ac_pf) before being handed to gpusim2grid?");
    if (Sbus.size() != Ybus.rows())
        throw std::runtime_error(
            "make_acpf_session_from_lsgrid_with_sbus: Sbus size does not match "
            "the solver bus count.");

    CplxVect        V0    = grid.get_V_solver();
    Eigen::VectorXi slack = grid.get_slack_ids_solver_numpy();
    RealVect        sw    = grid.get_slack_weights_solver();
    Eigen::VectorXi pv    = grid.get_pv_solver_numpy();
    Eigen::VectorXi pq    = grid.get_pq_solver_numpy();

    LedgerData ledger = extract_ledger_data(grid);

    return std::make_shared<AcPfNrSession>(
        Ybus, V0, Sbus, slack, sw, pv, pq, max_iter, tol, device, &ledger,
        /*presolved_v=*/false, /*diag_stop_before_state_correction=*/false,
        reordering_alg, matching_alg, pivot_epsilon_alg, ir_n_steps);
}

std::shared_ptr<ContingencyAnalysisSession>
make_ca_session_from_lsgrid(
    const ls2g::LSGrid& grid,
    bool   init_from_n_powerflow,
    int    batch_size,
    int    nb_iter,
    int    max_iter_base,
    double tol_base,
    int    device,
    bool   compute_limit_violations,
    ReorderingAlg reordering_alg,
    MatchingAlg matching_alg,
    PivotEpsilonAlg pivot_epsilon_alg,
    int ir_n_steps,
    bool   debug_base_case,
    int    scaling_max_voltage_change_override,
    double max_dVa_override,
    double max_dVm_override,
    bool   use_distributed_slack)
{
    refuse_load_sgen_slack(grid, "ContingencyAnalysisGPU");
    // get_Ybus_solver() is non-const (returns a copy) — cast away constness;
    // we only read it.
    auto& g = const_cast<ls2g::LSGrid&>(grid);
    Eigen::SparseMatrix<eigen_cplx_type> Ybus = g.get_Ybus_solver();
    if (Ybus.rows() == 0)
        throw std::runtime_error(
            "make_ca_session_from_lsgrid: empty Ybus — has the grid been solved "
            "(ac_pf) before being handed to gpusim2grid?");

    CplxVect        V0    = grid.get_V_solver();
    CplxVect        Sbus  = grid.get_Sbus_solver();
    Eigen::VectorXi slack = grid.get_slack_ids_solver_numpy();
    RealVect        sw    = grid.get_slack_weights_solver();
    Eigen::VectorXi pv    = grid.get_pv_solver_numpy();
    Eigen::VectorXi pq    = grid.get_pq_solver_numpy();

    LedgerData ledger = extract_ledger_data(grid, init_from_n_powerflow, tol_base);
    if (!use_distributed_slack)
        ledger = drop_multislack_augmentation(ledger, Ybus);
    // handle_disconnected_grid: one structural zero per lone remote-regulating
    // generator so a contingency stranding its own bus can repurpose its
    // voltage row by value (lightsim2grid PR #192). Negligible cost, always on
    // for the batch sessions (handle_disconnected_grid is a mutable property).
    reserve_stranded_controller_slots(ledger);
    const auto [scaling, max_dVa, max_dVm] = resolve_scaling_policy(
        grid, scaling_max_voltage_change_override, max_dVa_override, max_dVm_override);
    auto session = std::make_shared<ContingencyAnalysisSession>(
        Ybus, V0, Sbus, slack, sw, pv, pq,
        batch_size, nb_iter, max_iter_base, tol_base, device, &ledger,
        /*presolved_v=*/init_from_n_powerflow,
        reordering_alg, matching_alg, pivot_epsilon_alg, ir_n_steps, debug_base_case,
        scaling, max_dVa, max_dVm);

    BranchData bd = extract_branch_data(grid, static_cast<int>(Ybus.rows()));
    session->set_branch_data(bd.branch_from, bd.branch_to,
                             bd.yff_eff, bd.yft_eff, bd.ytf_eff, bd.ytt_eff,
                             bd.bus_vn_kv, bd.sn_mva);

    // The slack participants of the redistribute_slack pre-pass (cheap, always).
    session->set_slack_redistribution_data(
        extract_slack_redistribution_data(grid, static_cast<int>(Ybus.rows())));
    // What a contingency tripping shunts / loads / generators changes (cheap, always)
    session->set_element_trip_data(extract_element_trip_data(grid, static_cast<int>(Ybus.rows())));
    session->set_gen_contingency_data(extract_gen_contingency_data(grid, static_cast<int>(Ybus.rows())));
    // A reference the caller forced on the grid is kept by the automatic
    // reference slack (lightsim2grid keeps it for the whole batch too).
    session->set_forced_reference_bus(forced_reference_bus_solver(grid, static_cast<int>(Ybus.rows())));
    session->set_reference_rank(reference_rank_solver(grid, static_cast<int>(Ybus.rows())));

    if (compute_limit_violations) {
        session->set_compute_limit_violations(true);
        LimitData ld = extract_limits(grid, static_cast<int>(Ybus.rows()));
        const int n_lines = static_cast<int>(grid.get_powerlines_as_data().nb());
        session->set_limits(ld.bus_vmin_kv, ld.bus_vmax_kv,
                            ld.limit_a1_ka, ld.limit_a2_ka, n_lines);
    }
    return session;
}

std::tuple<RealVect, RealVect, RealVect, RealVect>
extract_limits_from_lsgrid(const ls2g::LSGrid& grid, int n_bus_solver)
{
    LimitData ld = extract_limits(grid, n_bus_solver);
    return std::make_tuple(ld.bus_vmin_kv, ld.bus_vmax_kv, ld.limit_a1_ka, ld.limit_a2_ka);
}

BusQPlanData extract_bus_q_plan_from_lsgrid(const ls2g::LSGrid& grid, int n_bus_solver)
{
    // lightsim2grid's own routing, on the labelling the session solves in (the
    // AC cache of a solved grid) and the same controller list the ledger was
    // read from (extract_ledger_data).
    ls2g::bus_q_check::BusQPlan plan;
#ifdef GPUSIM2GRID_HAVE_LS2G_OUTER_LOOPS
    ls2g::bus_q_check::build_bus_q_plan(ls2g::OuterGridView(grid, nullptr), plan);
#else
    ls2g::VoltageControlSolverData ctrl;
    grid.fill_voltage_control_solver_data(ctrl, /*ac=*/true);
    ls2g::bus_q_check::build_bus_q_plan(grid, grid.id_me_to_ac_solver(), ctrl, plan);
#endif

    const ls2g::GeneratorContainer& gens  = grid.get_generators();
    const ls2g::StorageContainer&   stos  = grid.get_storages();
    const ls2g::SvcContainer&       svcs  = grid.get_svcs();
    const ls2g::HvdcLineContainer&  hvdcs = grid.get_dclines();

    BusQPlanData out;
    out.sn_mva = static_cast<double>(grid.get_sn_mva());
    std::vector<int>    bus_solver, n_fixed, gen_start{0}, gen_id;
    std::vector<double> qmin_fixed, qmax_fixed, bmin_sum, bmax_sum, gen_qmin, gen_qmax;
    for (const ls2g::bus_q_check::BusQEntry& e : plan.buses) {
        if (e.bus_solver < 0 || e.bus_solver >= n_bus_solver) continue;   // not in the solved system
        double qmin = 0., qmax = 0., bmin = 0., bmax = 0.;
        for (const auto& st : e.station_ids) {
            qmin += static_cast<double>(hvdcs.get_station_min_q_mvar(st.first, st.second));
            qmax += static_cast<double>(hvdcs.get_station_max_q_mvar(st.first, st.second));
        }
        // a voltage-regulating storage unit: a fixed [min_q, max_q] MVAr (generator
        // convention), and no row disconnects one -- a fixed term like a station
        for (int s : e.storage_ids) {
            qmin += static_cast<double>(stos.get_min_q(s));
            qmax += static_cast<double>(stos.get_max_q(s));
        }
        for (int svc : e.svc_ids) {
            bmin += static_cast<double>(svcs.get_b_min(svc));
            bmax += static_cast<double>(svcs.get_b_max(svc));
        }
        for (int g : e.gen_ids) {
            gen_id.push_back(g);
            gen_qmin.push_back(static_cast<double>(gens.get_min_q(g)));
            gen_qmax.push_back(static_cast<double>(gens.get_max_q(g)));
        }
        bus_solver.push_back(e.bus_solver);
        n_fixed.push_back(static_cast<int>(e.station_ids.size() + e.storage_ids.size() + e.svc_ids.size()));
        qmin_fixed.push_back(qmin); qmax_fixed.push_back(qmax);
        bmin_sum.push_back(bmin);   bmax_sum.push_back(bmax);
        gen_start.push_back(static_cast<int>(gen_id.size()));
    }
    auto iv = [](const std::vector<int>& v) { return Eigen::VectorXi::Map(v.data(), static_cast<Eigen::Index>(v.size())).eval(); };
    auto rv = [](const std::vector<double>& v) {
        RealVect r(static_cast<Eigen::Index>(v.size()));
        for (size_t i = 0; i < v.size(); ++i) r(static_cast<Eigen::Index>(i)) = static_cast<eigen_real_type>(v[i]);
        return r;
    };
    out.n_check         = static_cast<int>(bus_solver.size());
    out.bus_solver      = iv(bus_solver);
    out.n_fixed         = iv(n_fixed);
    out.gen_start       = iv(gen_start);
    out.gen_id          = iv(gen_id);
    out.qmin_fixed_mvar = rv(qmin_fixed);
    out.qmax_fixed_mvar = rv(qmax_fixed);
    out.bmin_sum_pu     = rv(bmin_sum);
    out.bmax_sum_pu     = rv(bmax_sum);
    out.gen_qmin_mvar   = rv(gen_qmin);
    out.gen_qmax_mvar   = rv(gen_qmax);
    out.validate(n_bus_solver);
    return out;
}

namespace {
// lightsim2grid PR #303's build_gen_p_plan(..., gen_row_weighted, storage_row_weighted): the
// units some row gives a slack weight of its own are in the plan too
template <class Grid, class Ids>
auto build_gen_p_plan_rw(const Grid& grid, const Ids& ids, ls2g::gen_p_check::GenPPlan& plan,
                         const std::vector<int>* gen_rw, const std::vector<int>* sto_rw, int)
    -> decltype(ls2g::gen_p_check::build_gen_p_plan(grid, ids, plan, gen_rw, sto_rw), void())
{
    ls2g::gen_p_check::build_gen_p_plan(grid, ids, plan, gen_rw, sto_rw);
}
template <class Grid, class Ids>
void build_gen_p_plan_rw(const Grid& grid, const Ids& ids, ls2g::gen_p_check::GenPPlan& plan,
                         const std::vector<int>* gen_rw, const std::vector<int>* sto_rw, long)
{
    if (gen_rw != nullptr || sto_rw != nullptr)
        throw std::runtime_error(
            "the generator active-power check of rows giving slack weights of their own needs a lightsim2grid "
            "with per-row slack weights (lightsim2grid PR #303); this gpusim2grid was built against an older one.");
    ls2g::gen_p_check::build_gen_p_plan(grid, ids, plan);
}
}  // namespace

GenPPlanData extract_gen_p_plan_from_lsgrid(const ls2g::LSGrid& grid, int n_bus_solver,
                                            const std::vector<int>& row_weighted_gens,
                                            const std::vector<int>& row_weighted_stos)
{
    refuse_load_sgen_slack(grid, "the generator active-power check");
    // lightsim2grid's own selection, on the labelling the session solves in (with the units a
    // row gives a slack weight of its own: one entry per element, >= 0 for those)
    ls2g::gen_p_check::GenPPlan plan;
    std::vector<int> gen_rw, sto_rw;
    const auto mark = [](const std::vector<int>& ids, int n, std::vector<int>& out) {
        if (ids.empty()) return;
        out.assign(static_cast<size_t>(n), -1);
        for (size_t k = 0; k < ids.size(); ++k)
            if (ids[k] >= 0 && ids[k] < n) out[static_cast<size_t>(ids[k])] = static_cast<int>(k);
    };
    mark(row_weighted_gens, grid.get_generators().nb(), gen_rw);
    mark(row_weighted_stos, grid.get_storages().nb(), sto_rw);
    build_gen_p_plan_rw(grid, grid.id_me_to_ac_solver(), plan, gen_rw.empty() ? nullptr : &gen_rw,
                        sto_rw.empty() ? nullptr : &sto_rw, 0);

    GenPPlanData out;
    out.sn_mva = static_cast<double>(grid.get_sn_mva());
    std::vector<int>    el_type, el_id, bus_solver, part_el_type, part_el_id, part_bus_solver;
    std::vector<double> weight, min_p, max_p, target_p, part_weight;
    for (const ls2g::gen_p_check::GenPEntry& e : plan.gens) {
        if (e.bus_solver < 0 || e.bus_solver >= n_bus_solver) continue;   // not in the solved system
        el_type.push_back(static_cast<int>(e.el_type));   // 5 GENERATOR / 6 STORAGE, same codes
        el_id.push_back(e.el_id);
        bus_solver.push_back(e.bus_solver);
        weight.push_back(static_cast<double>(e.slack_weight));
        min_p.push_back(static_cast<double>(e.min_p_mw));
        max_p.push_back(static_cast<double>(e.max_p_mw));
        // a generator's target is the ROW's upstream (target_p_of); here the
        // grid's own is the base every row falls back to, see set_gen_p_targets
        const double target = (e.el_type == ls2g::ViolationElementType::GENERATOR)
            ? static_cast<double>(grid.get_gen_target_p()(e.el_id))
            : static_cast<double>(e.target_p_mw);
        target_p.push_back(target);
    }
    for (const ls2g::gen_p_check::GenPParticipant& q : plan.participants) {
        if (q.bus_solver < 0 || q.bus_solver >= n_bus_solver) continue;
        part_el_type.push_back(static_cast<int>(q.el_type));
        part_el_id.push_back(q.el_id);
        part_bus_solver.push_back(q.bus_solver);
        part_weight.push_back(static_cast<double>(q.slack_weight));
    }
    auto iv = [](const std::vector<int>& v) { return Eigen::VectorXi::Map(v.data(), static_cast<Eigen::Index>(v.size())).eval(); };
    auto rv = [](const std::vector<double>& v) {
        RealVect r(static_cast<Eigen::Index>(v.size()));
        for (size_t i = 0; i < v.size(); ++i) r(static_cast<Eigen::Index>(i)) = static_cast<eigen_real_type>(v[i]);
        return r;
    };
    out.n_entries       = static_cast<int>(el_type.size());
    out.el_type         = iv(el_type);
    out.el_id           = iv(el_id);
    out.bus_solver      = iv(bus_solver);
    out.slack_weight    = rv(weight);
    out.min_p_mw        = rv(min_p);
    out.max_p_mw        = rv(max_p);
    out.target_p_mw     = rv(target_p);
    out.n_part          = static_cast<int>(part_el_type.size());
    out.part_el_type    = iv(part_el_type);
    out.part_el_id      = iv(part_el_id);
    out.part_bus_solver = iv(part_bus_solver);
    out.part_weight     = rv(part_weight);
    out.validate(n_bus_solver);
    return out;
}

bool bridge_has_gen_pv_release()
{
#ifdef GPUSIM2GRID_HAVE_LS2G_GEN_PV_RELEASE
    return true;
#else
    return false;
#endif
}

bool bridge_has_hold_frozen()
{
    return has_vc_held<ls2g::VoltageControlSolverData>::value;
}

bool bridge_has_outer_loops()
{
#ifdef GPUSIM2GRID_HAVE_LS2G_OUTER_LOOPS
    return true;
#else
    return false;
#endif
}

// the station's end of a release entry (an HVDC one: a VSC station frozen at a limit);
// 0 against a lightsim2grid whose entries have no side yet
#ifdef LS2G_HAS_RELEASE_ENTRY_SIDE
#define GPUSIM2GRID_RELEASE_ENTRY_SIDE(e) ((e).side)
#else
#define GPUSIM2GRID_RELEASE_ENTRY_SIDE(e) 0
#endif

GenPvReleasePlanData extract_gen_pv_release_plan_from_lsgrid(const ls2g::LSGrid& grid,
                                                             int n_bus_solver, double tol_mva)
{
#ifdef GPUSIM2GRID_HAVE_LS2G_GEN_PV_RELEASE
    // lightsim2grid's own selection (flagged can_be_pv, PQ, a reactive range of
    // at least 1 MVAr, pinned at the nearer of its limits), on the labelling
    // the session solves in
    ls2g::gen_pv_release_check::GenPvReleasePlan plan;
    // tol_mva no longer decides anything: a flagged machine is pinned at the nearer of
    // its limits (kept in the signature for the callers)
    (void)tol_mva;
    ls2g::gen_pv_release_check::build_gen_pv_release_plan(grid, grid.id_me_to_ac_solver(), plan);

    std::vector<int>    gen_id, reg_bus, gen_bus, at_min, el_type, standby, side;
    std::vector<double> target, vn;
    for (const ls2g::gen_pv_release_check::GenPvReleaseEntry& e : plan.gens) {
        if (e.reg_bus_solver < 0 || e.reg_bus_solver >= n_bus_solver) continue;   // not in the solved system
        if (e.gen_bus_solver < 0 || e.gen_bus_solver >= n_bus_solver) continue;
        gen_id.push_back(e.gen_id);
        reg_bus.push_back(e.reg_bus_solver);
        gen_bus.push_back(e.gen_bus_solver);
        at_min.push_back(e.at_min ? 1 : 0);
        target.push_back(static_cast<double>(e.target_vm_pu));
        vn.push_back(static_cast<double>(e.vn_kv));
        // a generator, an SVC frozen at a limit (LSGrid::set_svc_can_be_pv), or a VSC
        // station frozen at a limit (LSGrid::set_hvdc_can_be_pv: its hvdc line and side)
        el_type.push_back(e.el_type == ls2g::ViolationElementType::SVC ? GenPvReleasePlanData::EL_SVC
                          : e.el_type == ls2g::ViolationElementType::HVDC ? GenPvReleasePlanData::EL_HVDC
                                                                            : GenPvReleasePlanData::EL_GENERATOR);
        standby.push_back(0);
        side.push_back(GPUSIM2GRID_RELEASE_ENTRY_SIDE(e));
    }
#ifdef GPUSIM2GRID_HAVE_LS2G_SVC_STANDBY
    // the idle standby SVCs the caller flagged (LSGrid::set_svc_standby), lightsim2grid's
    // own selection: two entries each, the low threshold reported below and the high
    // one above -- the release test (see gen_pv_release_check_data.hpp)
    ls2g::svc_standby_check::SvcStandbyPlan svc_plan;
    ls2g::svc_standby_check::build_svc_standby_plan(grid, grid.id_me_to_ac_solver(), svc_plan);
    for (const ls2g::svc_standby_check::SvcStandbyEntry& e : svc_plan.svcs) {
        if (e.reg_bus_solver < 0 || e.reg_bus_solver >= n_bus_solver) continue;
        if (e.svc_bus_solver < 0 || e.svc_bus_solver >= n_bus_solver) continue;
        for (int bound = 0; bound < 2; ++bound) {
            const bool low = (bound == 0);
            gen_id.push_back(e.svc_id);
            reg_bus.push_back(e.reg_bus_solver);
            gen_bus.push_back(e.svc_bus_solver);
            at_min.push_back(low ? 1 : 0);
            target.push_back(static_cast<double>(low ? e.low_vm_pu : e.high_vm_pu));
            vn.push_back(static_cast<double>(e.vn_kv));
            el_type.push_back(GenPvReleasePlanData::EL_SVC);
            standby.push_back(GenPvReleasePlanData::CHECK_SVC_STANDBY);
            side.push_back(0);
        }
    }
#endif
#ifdef GPUSIM2GRID_HAVE_LS2G_REMOTE_VOLTAGE_CONTROL
    // the generators holding a remote bus, when the caller set a realistic range
    // (LSGrid::set_remote_voltage_control_vm_range), lightsim2grid's own selection on the
    // voltage-control plan of this labelling: one entry per finite bound, on the
    // generator's OWN bus (see gen_pv_release_check_data.hpp)
    {
        ls2g::VoltageControlSolverData vc;
        grid.fill_voltage_control_solver_data(vc, /*ac=*/true);
        ls2g::remote_voltage_control_check::RemoteVoltageControlPlan rc_plan;
        ls2g::remote_voltage_control_check::build_remote_voltage_control_plan(
            grid, grid.id_me_to_ac_solver(), vc, rc_plan);
        for (const ls2g::remote_voltage_control_check::RemoteVoltageControlEntry& e : rc_plan.gens) {
            if (e.gen_bus_solver < 0 || e.gen_bus_solver >= n_bus_solver) continue;
            if (e.reg_bus_solver < 0 || e.reg_bus_solver >= n_bus_solver) continue;
            for (int bound = 0; bound < 2; ++bound) {
                const bool low = (bound == 0);
                const double vm_bound = static_cast<double>(low ? rc_plan.min_vm_pu : rc_plan.max_vm_pu);
                if (!std::isfinite(vm_bound)) continue;
                gen_id.push_back(e.gen_id);
                reg_bus.push_back(e.gen_bus_solver);   // the bus checked: its own
                gen_bus.push_back(e.reg_bus_solver);   // the remote one, for its mask
                at_min.push_back(low ? 1 : 0);
                target.push_back(vm_bound);
                vn.push_back(static_cast<double>(e.vn_kv));
                el_type.push_back(GenPvReleasePlanData::EL_GENERATOR);
                standby.push_back(GenPvReleasePlanData::CHECK_REMOTE_CONTROL);
                side.push_back(0);
            }
        }
    }
#endif
    auto iv = [](const std::vector<int>& v) { return Eigen::VectorXi::Map(v.data(), static_cast<Eigen::Index>(v.size())).eval(); };
    auto rv = [](const std::vector<double>& v) {
        RealVect r(static_cast<Eigen::Index>(v.size()));
        for (size_t i = 0; i < v.size(); ++i) r(static_cast<Eigen::Index>(i)) = static_cast<eigen_real_type>(v[i]);
        return r;
    };
    GenPvReleasePlanData out;
    out.n_entries      = static_cast<int>(gen_id.size());
    out.gen_id         = iv(gen_id);
    out.reg_bus_solver = iv(reg_bus);
    out.gen_bus_solver = iv(gen_bus);
    out.at_min         = iv(at_min);
    out.target_vm_pu   = rv(target);
    out.vn_kv          = rv(vn);
    out.el_type        = iv(el_type);
    out.standby        = iv(standby);
    out.side           = iv(side);
    out.validate(n_bus_solver);
    return out;
#else
    (void)grid; (void)n_bus_solver; (void)tol_mva;
    throw std::runtime_error(
        "extract_gen_pv_release_plan_from_lsgrid: the lightsim2grid gpusim2grid was built "
        "against has no GenPvReleaseCheck.hpp (it needs lightsim2grid PR #216, the can_be_pv "
        "flag); rebuild against a newer lightsim2grid or hand the plan in with "
        "set_gen_pv_release_capability(...).");
#endif
}

std::shared_ptr<InjectionSweepSession>
make_is_session_from_lsgrid(
    const ls2g::LSGrid& grid,
    bool   init_from_n_powerflow,
    int    batch_size,
    int    nb_iter,
    int    max_iter_base,
    double tol_base,
    int    device,
    bool   with_branch_data,
    ReorderingAlg reordering_alg,
    MatchingAlg matching_alg,
    PivotEpsilonAlg pivot_epsilon_alg,
    int ir_n_steps,
    bool   debug_base_case,
    int    scaling_max_voltage_change_override,
    double max_dVa_override,
    double max_dVm_override,
    bool   use_distributed_slack)
{
    auto& g = const_cast<ls2g::LSGrid&>(grid);
    Eigen::SparseMatrix<eigen_cplx_type> Ybus = g.get_Ybus_solver();
    if (Ybus.rows() == 0)
        throw std::runtime_error(
            "make_is_session_from_lsgrid: empty Ybus — has the grid been solved "
            "(ac_pf) before being handed to gpusim2grid?");

    CplxVect        V0    = grid.get_V_solver();
    CplxVect        Sbus  = grid.get_Sbus_solver();
    Eigen::VectorXi slack = grid.get_slack_ids_solver_numpy();
    RealVect        sw    = grid.get_slack_weights_solver();
    Eigen::VectorXi pv    = grid.get_pv_solver_numpy();
    Eigen::VectorXi pq    = grid.get_pq_solver_numpy();

    LedgerData ledger = extract_ledger_data(grid, init_from_n_powerflow, tol_base);
    if (!use_distributed_slack)
        ledger = drop_multislack_augmentation(ledger, Ybus);
    const auto [scaling, max_dVa, max_dVm] = resolve_scaling_policy(
        grid, scaling_max_voltage_change_override, max_dVa_override, max_dVm_override);
    auto session = std::make_shared<InjectionSweepSession>(
        Ybus, V0, Sbus, slack, sw, pv, pq,
        batch_size, nb_iter, max_iter_base, tol_base, device, &ledger,
        /*presolved_v=*/init_from_n_powerflow,
        reordering_alg, matching_alg, pivot_epsilon_alg, ir_n_steps, debug_base_case,
        scaling, max_dVa, max_dVm);

    if (with_branch_data) {
        BranchData bd = extract_branch_data(grid, static_cast<int>(Ybus.rows()));
        session->set_branch_data(bd.branch_from, bd.branch_to,
                                 bd.yff_eff, bd.yft_eff, bd.ytf_eff, bd.ytt_eff,
                                 bd.bus_vn_kv, bd.sn_mva);
    }
    return session;
}

std::shared_ptr<ScenarioSweepSession>
make_ss_session_from_lsgrid(
    const ls2g::LSGrid& grid,
    bool   init_from_n_powerflow,
    int    batch_size,
    int    nb_iter,
    int    max_iter_base,
    double tol_base,
    int    device,
    bool   compute_limit_violations,
    ReorderingAlg reordering_alg,
    MatchingAlg matching_alg,
    PivotEpsilonAlg pivot_epsilon_alg,
    int ir_n_steps,
    bool   debug_base_case,
    int    scaling_max_voltage_change_override,
    double max_dVa_override,
    double max_dVm_override,
    bool   use_distributed_slack)
{
    refuse_load_sgen_slack(grid, "ScenarioSweepGPU");
    auto& g = const_cast<ls2g::LSGrid&>(grid);
    Eigen::SparseMatrix<eigen_cplx_type> Ybus = g.get_Ybus_solver();
    if (Ybus.rows() == 0)
        throw std::runtime_error(
            "make_ss_session_from_lsgrid: empty Ybus — has the grid been solved "
            "(ac_pf) before being handed to gpusim2grid?");

    CplxVect        V0    = grid.get_V_solver();
    CplxVect        Sbus  = grid.get_Sbus_solver();
    Eigen::VectorXi slack = grid.get_slack_ids_solver_numpy();
    RealVect        sw    = grid.get_slack_weights_solver();
    Eigen::VectorXi pv    = grid.get_pv_solver_numpy();
    Eigen::VectorXi pq    = grid.get_pq_solver_numpy();

    LedgerData ledger = extract_ledger_data(grid, init_from_n_powerflow, tol_base);
    if (!use_distributed_slack)
        ledger = drop_multislack_augmentation(ledger, Ybus);
    // See make_ca_session_from_lsgrid. The switchable Vm buses of generator
    // contingencies are NOT reserved here: the session derives them from the
    // mask it is given later and extends a copy of this ledger itself.
    reserve_stranded_controller_slots(ledger);
    const auto [scaling, max_dVa, max_dVm] = resolve_scaling_policy(
        grid, scaling_max_voltage_change_override, max_dVa_override, max_dVm_override);
    auto session = std::make_shared<ScenarioSweepSession>(
        Ybus, V0, Sbus, slack, sw, pv, pq,
        batch_size, nb_iter, max_iter_base, tol_base, device, &ledger,
        /*presolved_v=*/init_from_n_powerflow,
        reordering_alg, matching_alg, pivot_epsilon_alg, ir_n_steps, debug_base_case,
        scaling, max_dVa, max_dVm);

    // Per-generator snapshot for set_contingency_gens() (cheap, always).
    session->set_gen_contingency_data(
        extract_gen_contingency_data(grid, static_cast<int>(Ybus.rows())));
    session->set_element_trip_data(extract_element_trip_data(grid, static_cast<int>(Ybus.rows())));

    // Always set — set_topology() needs branch admittances to build each
    // scenario's Ybus triplets, not just compute_flows().
    BranchData bd = extract_branch_data(grid, static_cast<int>(Ybus.rows()));
    session->set_branch_data(bd.branch_from, bd.branch_to,
                             bd.yff_eff, bd.yft_eff, bd.ytf_eff, bd.ytt_eff,
                             bd.bus_vn_kv, bd.sn_mva);

    // The slack participants of the redistribute_slack pre-pass (cheap, always).
    session->set_slack_redistribution_data(
        extract_slack_redistribution_data(grid, static_cast<int>(Ybus.rows())));
    // A reference the caller forced on the grid is kept by the automatic
    // reference slack (lightsim2grid keeps it for the whole batch too).
    session->set_forced_reference_bus(forced_reference_bus_solver(grid, static_cast<int>(Ybus.rows())));
    session->set_reference_rank(reference_rank_solver(grid, static_cast<int>(Ybus.rows())));

    if (compute_limit_violations) {
        session->set_compute_limit_violations(true);
        LimitData ld = extract_limits(grid, static_cast<int>(Ybus.rows()));
        const int n_lines = static_cast<int>(grid.get_powerlines_as_data().nb());
        session->set_limits(ld.bus_vmin_kv, ld.bus_vmax_kv,
                            ld.limit_a1_ka, ld.limit_a2_ka, n_lines);
    }
    return session;
}

// =============================================================================
// The outer loops (docs/dev_notes/continuous_batching.md, Part B): a scenario
// sweep posing the system of the grid's NROuter_* solve -- its single-slack
// inner Newton (the reference bus alone P-free, the other slack buses PV with
// their P equation) on the union pattern its loops reserved -- with the model
// of those loops deciding on every row (outer/ls2g_outer_model.hpp).
// =============================================================================
OuterInputs extract_outer_inputs(const ls2g::LSGrid& grid, bool resume_from_n)
{
#ifndef GPUSIM2GRID_HAVE_LS2G_OUTER_LOOPS
    (void)grid; (void)resume_from_n;
    throw std::runtime_error("gpusim2grid was built against a lightsim2grid without outer loops "
                             "(NROuter_*, branch dev_outer_batch_perf)");
#else
    if (!grid.get_algo().supports_outer_loops())
        throw std::runtime_error("the outer loops need a grid whose algorithm is an NROuter_* (or NROuterDist_*) one, "
                                 "solved (grid.change_algorithm('NROuter_KLU'); grid.ac_pf(...))");
    // the loops ported (outer/ls2g_outer_model.cpp)
    for (const auto& loop : grid.get_outer_loops()) {
        const std::string name = loop->name();
        if (name != "DistributedSlack" && name != "AcHvdcAcEmulationLimits" &&
            name != "VoltageMonitoring" && name != "ReactiveLimits" && name != "PhaseControl" &&
            name != "TransformerVoltageControl" && name != "ShuntVoltageControl")
            throw std::runtime_error("gpusim2grid's outer loops: the loop '" + name + "' is not "
                                     "supported (DistributedSlack, AcHvdcAcEmulationLimits, "
                                     "VoltageMonitoring, ReactiveLimits, PhaseControl, "
                                     "TransformerVoltageControl and ShuntVoltageControl are)");
    }
    refuse_load_sgen_slack(grid, "outer_loops");
    OuterInputs in;
    auto& g = const_cast<ls2g::LSGrid&>(grid);
    in.Ybus = g.get_Ybus_solver();
    if (in.Ybus.rows() == 0)
        throw std::runtime_error("extract_outer_inputs: empty Ybus -- solve the grid first");
    const int n_bus = static_cast<int>(in.Ybus.rows());

    // OuterLoopAlgo::compute_pf: the reference alone is a slack bus; the others are PV
    Eigen::VectorXi slack = grid.get_slack_ids_solver_numpy();
    Eigen::VectorXi pv    = grid.get_pv_solver_numpy();
    in.pq = grid.get_pq_solver_numpy();
    if (slack.size() == 0) throw std::runtime_error("extract_outer_inputs: no slack bus");
    in.slack = slack.head(1);
    in.pv.resize(pv.size() + slack.size() - 1);
    in.pv.head(pv.size()) = pv;
    in.pv.tail(slack.size() - 1) = slack.tail(slack.size() - 1);
    in.slack_weights = RealVect::Ones(1);

    // the inner Newton's ledger, as it is (the NROuter_* accessors forward to it)
    in.ledger = extract_ledger_data(grid, /*presolved_v=*/false, 0.);
    in.ledger.outer_loops = true;
    // NROuterDist_*: its Newton shares the slack itself (MultiSlack with participant buses).
    // Every bus its DistributedSlack loop reserved has an entry in the slack_absorbed column,
    // the reference's P row included, whatever the weight the last solve gave it: they are
    // the column's rows, mapped back to their buses
    if (in.ledger.slack_col >= 0) {
        LedgerData& L = in.ledger;
        std::vector<int> bus_of_p_row(static_cast<size_t>(L.dim_J), -1);
        for (size_t k = 0; k < L.p_rows.size(); ++k) bus_of_p_row[static_cast<size_t>(L.p_rows[k])] = L.p_buses[k];
        for (int r = 0; r < L.dim_J; ++r) {
            const auto s = L.J_inner.begin() + L.J_outer[static_cast<size_t>(r)];
            const auto e = L.J_inner.begin() + L.J_outer[static_cast<size_t>(r) + 1];
            if (!std::binary_search(s, e, L.slack_col)) continue;
            const int b = bus_of_p_row[static_cast<size_t>(r)];
            if (b < 0)
                throw std::runtime_error("extract_outer_inputs: the slack_absorbed column has an entry on "
                                         "a row that is no bus' P equation");
            L.slack_participant_buses.push_back(b);
        }
        std::sort(L.slack_participant_buses.begin(), L.slack_participant_buses.end());
        if (!std::binary_search(L.slack_participant_buses.begin(), L.slack_participant_buses.end(),
                                static_cast<int>(slack(0))))
            throw std::runtime_error("extract_outer_inputs: the reference bus has no entry in the "
                                     "slack_absorbed column");
        // the slots start their own (_init_slot_state): nothing to derive on the base system
        L.slack_absorbed_gt = 0.;
        L.has_ext_state_ground_truth = true;
    }
    // BranchControl / ShuntControl, as the grid's solve reserved them; their custom rows come
    // after VoltageControl's, so these are no longer "the last rows of J": read off the system
    {
        const ls2g::OuterControlLayout lay = grid.get_algo().get_outer_control_layout();
        const auto& trafos = grid.get_trafos();
        LedgerData& L = in.ledger;
        L.bc_n_lines = grid.get_lines().nb();
        for (const auto& b : lay.branches) {
            L.bc_trafo.push_back(b.trafo);
            L.bc_bus1.push_back(b.bus1_solver);
            L.bc_bus2.push_back(b.bus2_solver);
            L.bc_phase.push_back(b.phase ? 1 : 0);
            L.bc_ratio.push_back(b.ratio ? 1 : 0);
            L.bc_shift_col.push_back(b.shift_column ? b.shift_col : -1);
            L.bc_shift_row.push_back(b.shift_column ? b.shift_row : -1);
            L.bc_ratio_col.push_back(b.ratio_column ? b.ratio_col : -1);
            L.bc_sign.push_back(static_cast<double>(trafos.shift_sign(b.trafo)));
            L.bc_rexp.push_back(static_cast<double>(trafos.ratio_exponent(b.trafo)));
            // BranchControl::_reset, the grid's taps
            const auto& ptc = trafos.get_tap_changers(true);
            const auto& rtc = trafos.get_tap_changers(false);
            const ls2g::TrafoInfo info = trafos[b.trafo];
            const int t = b.trafo;
            const int pos = ptc.has(t) ? ptc.position(t) : 0;
            const int rpos = rtc.has(t) ? rtc.position(t) : 0;
            L.bc_side.push_back(ptc.has(t) && ptc.regulated(t) == 2 ? 2 : 1);
            L.bc_p_target.push_back(ptc.has(t) ? static_cast<double>(ptc.target(t) / grid.get_sn_mva()) : 0.);
            L.bc_a_tap0.push_back(static_cast<double>(info.shift_rad));
            L.bc_rho_tap0.push_back(static_cast<double>((ptc.has(t) || rtc.has(t)) ? trafos.ratio_at(t, rpos, pos) : info.ratio));
            const auto tap = trafos.pi_block_at(t, rpos, pos, info.shift_rad);
            const ls2g::cplx_type yeff[4] = {info.yac_eff_11, info.yac_eff_12, info.yac_eff_21, info.yac_eff_22};
            for (int k = 0; k < 4; ++k) {
                L.bc_tap0.push_back(static_cast<double>(tap[k].real()));
                L.bc_tap0.push_back(static_cast<double>(tap[k].imag()));
                L.bc_yeff0.push_back(static_cast<double>(yeff[k].real()));
                L.bc_yeff0.push_back(static_cast<double>(yeff[k].imag()));
            }
        }
        for (const auto& g : lay.ratio_groups) {
            L.bc_grp_bus.push_back(g.bus_solver);
            L.bc_grp_vm_col.push_back(g.vm_col);
            L.bc_grp_target.push_back(static_cast<double>(g.target_vm));
            L.bc_grp_members.push_back(g.members);
            L.bc_grp_rows.push_back(g.rows);
        }
        const auto& shunts = grid.get_shunts();
        for (const auto& c : lay.shunts) {
            L.sc_bus.push_back(c.bus_solver);
            L.sc_col.push_back(c.column ? c.col : -1);
            L.sc_q_row.push_back(c.column ? c.q_row : -1);
            L.sc_shunts.push_back(c.shunts);
            // ShuntControl::_reset: the shunts' own q (MVar at 1 pu, absorbing), what Ybus holds
            double b0 = 0.;
            for (int s : c.shunts)
                if (shunts.get_status()[static_cast<size_t>(s)]) b0 -= shunts.get_target_q()(s) / grid.get_sn_mva();
            L.sc_b0.push_back(b0);
        }
        for (const auto& g : lay.shunt_groups) {
            L.sc_grp_bus.push_back(g.bus_solver);
            L.sc_grp_vm_col.push_back(g.vm_col);
            L.sc_grp_target.push_back(static_cast<double>(g.target_vm));
            L.sc_grp_members.push_back(g.members);
            L.sc_grp_rows.push_back(g.rows);
        }
        // VoltageControl's rows: per group its voltage row, then its sharing rows
        if (L.has_voltage_control()) {
            const Eigen::VectorXi v_rows = grid.get_algo().get_group_v_row();
            if (v_rows.size() != L.vc_n_groups())
                throw std::runtime_error("extract_outer_inputs: the grid's voltage-control rows are not the ledger's");
            L.vc_v_rows.assign(static_cast<size_t>(L.vc_n_groups()), -1);
            L.vc_share_rows.assign(static_cast<size_t>(L.vc_n_groups()), std::vector<int>());
            for (int g = 0; g < L.vc_n_groups(); ++g) {
                const int v_row = v_rows(g);
                L.vc_v_rows[static_cast<size_t>(g)] = v_row;
                for (int k = 1; k < L.vc_grp_count[static_cast<size_t>(g)]; ++k)
                    L.vc_share_rows[static_cast<size_t>(g)].push_back(v_row + k);
            }
        }
    }
    // the base state trusts V0 without a check; its controllers' Q is never read by
    // the slots (they start from the plan's held output, _init_slot_state): seed it
    // instead of deriving it with a cuDSS solve on the base system
    if (in.ledger.vc_n_controllers() > 0) {
        in.ledger.vc_q_gt.assign(static_cast<size_t>(in.ledger.vc_n_controllers()), 0.);
        if (in.ledger.vc_q_held.size() == in.ledger.vc_q_gt.size()) in.ledger.vc_q_gt = in.ledger.vc_q_held;
        in.ledger.has_ext_state_ground_truth = true;
    }
    // the switchable buses: a Vm column and a Q row on a bus the labelling holds at
    // its set-point (PV or a slack), except the slack buses nothing pins locally --
    // the reference included (VoltageControlPlan::pq_slack_buses): Base gives
    // those a live Q equation, not a reserved, pinned one
    {
        const std::set<int> free_vm = grid.get_pq_slack_solver_buses();
        std::vector<int> sw_buses;
        auto consider = [&](int b) {
            if (b < 0 || b >= n_bus) return;
            if (in.ledger.vm_col_of_bus[static_cast<size_t>(b)] < 0 ||
                in.ledger.q_row_of_bus[static_cast<size_t>(b)] < 0) return;
            if (free_vm.count(b)) return;
            sw_buses.push_back(b);
        };
        for (Eigen::Index k = 0; k < in.pv.size(); ++k) consider(in.pv(k));
        consider(in.slack(0));
        std::sort(sw_buses.begin(), sw_buses.end());
        sw_buses.erase(std::unique(sw_buses.begin(), sw_buses.end()), sw_buses.end());
        in.ledger.switchable_vm_buses = sw_buses;
    }

    // the rows start from the grid's voltages: as they are when they resume from its
    // solve (init_from_n_powerflow: the buses it froze keep their magnitude), else its
    // generators' buses at their set-points (BaseBatchSolverSynch::_solve_n_case's
    // seed_vm_keeping): a PV bus keeps the magnitude it starts from
    in.V0 = grid.get_V_solver();
    if (!resume_from_n) outer::seed_rows_vm(grid, in.V0);
    in.Sbus = grid.get_Sbus_solver();
    return in;
#endif
}

std::shared_ptr<ScenarioSweepSession>
make_ss_outer_session_from_lsgrid(
    const ls2g::LSGrid& grid,
    int    batch_size,
    int    nb_iter,
    int    device,
    bool   compute_limit_violations,
    ReorderingAlg reordering_alg,
    MatchingAlg matching_alg,
    PivotEpsilonAlg pivot_epsilon_alg,
    int ir_n_steps,
    bool   keep_trace,
    bool   resume_from_n,
    int    scaling_max_voltage_change_override,
    double max_dVa_override,
    double max_dVm_override,
    bool   device_backend)
{
    OuterInputs in = extract_outer_inputs(grid, resume_from_n);
    const int n_bus = static_cast<int>(in.Ybus.rows());
    // the step scaling of the inner Newton: the grid's own unless the caller forces it
    const auto [scaling, max_dVa, max_dVm] = resolve_scaling_policy(
        grid, scaling_max_voltage_change_override, max_dVa_override, max_dVm_override);
    // the base state trusts V0 as it is (no residual check: the grid's own state was
    // solved with its loops' controls, which the base state does not carry)
    auto session = std::make_shared<ScenarioSweepSession>(
        in.Ybus, in.V0, in.Sbus, in.slack, in.slack_weights, in.pv, in.pq,
        batch_size, nb_iter, /*max_iter_base=*/1, /*tol_base=*/std::numeric_limits<double>::infinity(),
        device, &in.ledger, /*presolved_v=*/true,
        reordering_alg, matching_alg, pivot_epsilon_alg, ir_n_steps, /*debug_base_case=*/false,
        scaling, max_dVa, max_dVm);
    session->scheduling_ = BatchScheduling::Continuous;

    session->set_gen_contingency_data(extract_gen_contingency_data(grid, n_bus));
    session->set_element_trip_data(extract_element_trip_data(grid, n_bus));
    BranchData bd = extract_branch_data(grid, n_bus);
    session->set_branch_data(bd.branch_from, bd.branch_to,
                             bd.yff_eff, bd.yft_eff, bd.ytf_eff, bd.ytt_eff,
                             bd.bus_vn_kv, bd.sn_mva);
    session->set_slack_redistribution_data(extract_slack_redistribution_data(grid, n_bus));
    if (compute_limit_violations) {
        session->set_compute_limit_violations(true);
        LimitData ld = extract_limits(grid, n_bus);
        const int n_lines = static_cast<int>(grid.get_powerlines_as_data().nb());
        session->set_limits(ld.bus_vmin_kv, ld.bus_vmax_kv, ld.limit_a1_ka, ld.limit_a2_ka, n_lines);
    }

    outer::Ls2gModelOptions opt;
    opt.keep_trace = keep_trace;
    opt.resume_from_n = resume_from_n;
    session->set_outer_model(device_backend ? outer::make_device_outer_model(grid, in.ledger, opt)
                                            : outer::make_ls2g_outer_model(grid, in.ledger, opt));
    return session;
}

std::shared_ptr<ContingencyAnalysisSession>
make_ca_outer_session_from_lsgrid(
    const ls2g::LSGrid& grid,
    int    batch_size,
    int    nb_iter,
    int    device,
    bool   compute_limit_violations,
    ReorderingAlg reordering_alg,
    MatchingAlg matching_alg,
    PivotEpsilonAlg pivot_epsilon_alg,
    int ir_n_steps,
    bool   keep_trace,
    bool   resume_from_n,
    int    scaling_max_voltage_change_override,
    double max_dVa_override,
    double max_dVm_override,
    bool   device_backend)
{
    OuterInputs in = extract_outer_inputs(grid, resume_from_n);
    const int n_bus = static_cast<int>(in.Ybus.rows());
    // the step scaling of the inner Newton: the grid's own unless the caller forces it
    const auto [scaling, max_dVa, max_dVm] = resolve_scaling_policy(
        grid, scaling_max_voltage_change_override, max_dVa_override, max_dVm_override);
    auto session = std::make_shared<ContingencyAnalysisSession>(
        in.Ybus, in.V0, in.Sbus, in.slack, in.slack_weights, in.pv, in.pq,
        batch_size, nb_iter, /*max_iter_base=*/1, /*tol_base=*/std::numeric_limits<double>::infinity(),
        device, &in.ledger, /*presolved_v=*/true,
        reordering_alg, matching_alg, pivot_epsilon_alg, ir_n_steps, /*debug_base_case=*/false,
        scaling, max_dVa, max_dVm);
    session->scheduling_ = BatchScheduling::Continuous;
    BranchData bd = extract_branch_data(grid, n_bus);
    session->set_branch_data(bd.branch_from, bd.branch_to,
                             bd.yff_eff, bd.yft_eff, bd.ytf_eff, bd.ytt_eff,
                             bd.bus_vn_kv, bd.sn_mva);
    session->set_slack_redistribution_data(extract_slack_redistribution_data(grid, n_bus));
    session->set_element_trip_data(extract_element_trip_data(grid, n_bus));
    session->set_gen_contingency_data(extract_gen_contingency_data(grid, n_bus));
    if (compute_limit_violations) {
        session->set_compute_limit_violations(true);
        LimitData ld = extract_limits(grid, n_bus);
        const int n_lines = static_cast<int>(grid.get_powerlines_as_data().nb());
        session->set_limits(ld.bus_vmin_kv, ld.bus_vmax_kv, ld.limit_a1_ka, ld.limit_a2_ka, n_lines);
    }
    outer::Ls2gModelOptions opt;
    opt.keep_trace = keep_trace;
    opt.resume_from_n = resume_from_n;
    session->set_outer_model(device_backend ? outer::make_device_outer_model(grid, in.ledger, opt)
                                            : outer::make_ls2g_outer_model(grid, in.ledger, opt));
    return session;
}

std::shared_ptr<InjectionSweepSession>
make_is_outer_session_from_lsgrid(
    const ls2g::LSGrid& grid,
    int    batch_size,
    int    nb_iter,
    int    device,
    bool   with_branch_data,
    ReorderingAlg reordering_alg,
    MatchingAlg matching_alg,
    PivotEpsilonAlg pivot_epsilon_alg,
    int ir_n_steps,
    bool   keep_trace,
    bool   resume_from_n,
    int    scaling_max_voltage_change_override,
    double max_dVa_override,
    double max_dVm_override,
    bool   device_backend)
{
    OuterInputs in = extract_outer_inputs(grid, resume_from_n);
    const int n_bus = static_cast<int>(in.Ybus.rows());
    // the step scaling of the inner Newton: the grid's own unless the caller forces it
    const auto [scaling, max_dVa, max_dVm] = resolve_scaling_policy(
        grid, scaling_max_voltage_change_override, max_dVa_override, max_dVm_override);
    auto session = std::make_shared<InjectionSweepSession>(
        in.Ybus, in.V0, in.Sbus, in.slack, in.slack_weights, in.pv, in.pq,
        batch_size, nb_iter, /*max_iter_base=*/1, /*tol_base=*/std::numeric_limits<double>::infinity(),
        device, &in.ledger, /*presolved_v=*/true,
        reordering_alg, matching_alg, pivot_epsilon_alg, ir_n_steps, /*debug_base_case=*/false,
        scaling, max_dVa, max_dVm);
    session->scheduling_ = BatchScheduling::Continuous;
    if (with_branch_data) {
        BranchData bd = extract_branch_data(grid, n_bus);
        session->set_branch_data(bd.branch_from, bd.branch_to,
                                 bd.yff_eff, bd.yft_eff, bd.ytf_eff, bd.ytt_eff,
                                 bd.bus_vn_kv, bd.sn_mva);
    }
    outer::Ls2gModelOptions opt;
    opt.keep_trace = keep_trace;
    opt.resume_from_n = resume_from_n;
    session->set_outer_model(device_backend ? outer::make_device_outer_model(grid, in.ledger, opt)
                                            : outer::make_ls2g_outer_model(grid, in.ledger, opt));
    return session;
}

// ---- prototype: lightsim2grid's constrained order for ReorderingAlg::Ls2gConstrained
// (user_ordering.hpp). Installed when the module loads: the CUDA side only sees the hook.
namespace {
bool g2g_ls2g_constrained_order(int n, const int* row_ptr, const int* col_idx,
                                const LedgerData& ledger, Ls2gFillReducing fill,
                                std::vector<int>& perm)
{
    ls2g::OrderingConstraints cons(static_cast<size_t>(ledger.ord_n_constraints()));
    for (int c = 0; c < ledger.ord_n_constraints(); ++c) {
        cons[c].follow.assign(ledger.ord_follow.begin() + ledger.ord_follow_ptr[c],
                              ledger.ord_follow.begin() + ledger.ord_follow_ptr[c + 1]);
        cons[c].lead.assign(ledger.ord_lead.begin() + ledger.ord_lead_ptr[c],
                            ledger.ord_lead.begin() + ledger.ord_lead_ptr[c + 1]);
        cons[c].in_order = ledger.ord_in_order[c] != 0;
    }
    // J is CSR here, CSC in lightsim2grid: the order is computed on A + A^T,
    // which is the same pattern either way.
    return ls2g::constrained_order(n, row_ptr, col_idx, cons,
                                   fill == Ls2gFillReducing::MinFill
                                       ? ls2g::FillReducingOrdering::MinFill
                                       : ls2g::FillReducingOrdering::AMD,
                                   perm);
}
struct InstallConstrainedOrderHook {
    InstallConstrainedOrderHook() { constrained_order_hook() = &g2g_ls2g_constrained_order; }
} g_install_constrained_order_hook;
}  // namespace
