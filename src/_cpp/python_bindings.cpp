// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#include "linear_solver.hpp"
#include "async_timers.hpp"
#include "timing_utils.hpp"
#include "acpf_nr.hpp"
#include "contingency_analysis_helper.hpp"   // Contingency, Triplet
#include "contingency_analysis_session.hpp"  // ContingencyAnalysisSession
#include "injection_sweep.hpp"               // run_injection_sweep_gpu
#include "injection_sweep_session.hpp"       // InjectionSweepSession
#include "scenario_sweep_session.hpp"        // ScenarioSweepSession
#include "contingency/physical_checks_data.hpp"  // PhysicalChecksConfig, BusQPlanData, *ViolationsResult
#include "contingency/row_status.hpp"           // BatchScheduling, RowStatus
#include "contingency/tail_config.hpp"          // TailConfig, TailPlan, TailApplied
#include "dlpack_export.hpp"                 // export_v_base_dlpack etc.
#include "own_lu/lu_order.hpp"               // own_lu::check_config
#include "raw_cudss_solve.hpp"               // solve_cudss_raw
#include "warmup.hpp"                        // warmup
#include "own_lu/lu_plan.hpp"                // clear_plan_cache
#ifdef GPUSIM2GRID_HAVE_TOP_LU
#include "fused_lu/top_lu_process.hpp"         // pdl_probe, clear_template_cache
#endif

#ifdef GPUSIM2GRID_HAVE_LS2G
#include "ls2g_bridge.hpp"                   // make_*_session_from_lsgrid
#include "outer/ls2g_outer_model.hpp"        // the outer-loop model (test harness)
#include "outer/device_outer_model.hpp"     // DeviceNotImplemented -> NotImplementedError
#include "ledger_extend.hpp"                 // move_reference (test hook)
#include "multi_grid/union_ledger.hpp"      // merge_ledgers (test hook)
#ifdef GPUSIM2GRID_HAVE_LS2G
#include "multi_grid/multi_grid_bridge.hpp" // extract_multi_grid_inputs (test hook)
#endif
#include "contingency/slot_ranges.hpp"       // slot_upload_ranges (test hook)
#include "Ls2gAbiTag.hpp"                    // ls2g_current_abi_tag, core_abi_tag
#endif

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>
#include <pybind11/eigen.h>
#include <pybind11/operators.h>

#include <optional>
#include <tuple>
#include <vector>
#include <string>
#include <cstring>
#if defined(__linux__)
#include <link.h>   // dl_iterate_phdr
#endif

// -----------------------------------------------------------------------------
// The shared libraries loaded in this process whose file name starts with one of
// `prefixes`, each with its DT_NEEDED entries, read from its dynamic section in
// memory. gpusim2grid/_build_checks.py reads the CUDA major of the cuDSS /
// cuSPARSE actually loaded off them (libcudss.so.1 NEEDs libcublas.so.<major>,
// a CUDA 12 cuSPARSE libnvJitLink.so.12): the sonames alone are the same for
// both majors. Empty on a platform without dl_iterate_phdr.
// -----------------------------------------------------------------------------
namespace {
struct LoadedLibsQuery {
    std::vector<std::string> prefixes;
    std::vector<std::pair<std::string, std::vector<std::string>>> found;
};

std::vector<std::pair<std::string, std::vector<std::string>>>
loaded_library_needs(const std::vector<std::string>& prefixes)
{
    LoadedLibsQuery q{prefixes, {}};
#if defined(__linux__)
    dl_iterate_phdr([](struct dl_phdr_info* info, size_t, void* data) -> int {
        auto* q = static_cast<LoadedLibsQuery*>(data);
        if (info->dlpi_name == nullptr || info->dlpi_name[0] == '\0') return 0;
        const char* slash = std::strrchr(info->dlpi_name, '/');
        const std::string base = slash ? slash + 1 : info->dlpi_name;
        bool match = false;
        for (const auto& p : q->prefixes) match = match || base.rfind(p, 0) == 0;
        if (!match) return 0;
        std::vector<std::string> needed;
        for (int i = 0; i < info->dlpi_phnum; ++i) {
            if (info->dlpi_phdr[i].p_type != PT_DYNAMIC) continue;
            const auto* dyn = reinterpret_cast<const ElfW(Dyn)*>(
                info->dlpi_addr + info->dlpi_phdr[i].p_vaddr);
            ElfW(Addr) strtab = 0;
            for (const auto* d = dyn; d->d_tag != DT_NULL; ++d)
                if (d->d_tag == DT_STRTAB) strtab = d->d_un.d_ptr;
            if (strtab == 0) break;
            // glibc relocates d_ptr in place on most targets, not on all of them
            if (strtab < info->dlpi_addr) strtab += info->dlpi_addr;
            for (const auto* d = dyn; d->d_tag != DT_NULL; ++d)
                if (d->d_tag == DT_NEEDED)
                    needed.emplace_back(reinterpret_cast<const char*>(strtab + d->d_un.d_val));
        }
        q->found.emplace_back(info->dlpi_name, std::move(needed));
        return 0;
    }, &q);
#endif
    return q.found;
}
}  // namespace

// -----------------------------------------------------------------------------
// Post-solve physical checks (compute_physical_violations / compute_hvdc_p_
// violations): the same five entries on the three batch sessions. The config
// and result types are bound once (bind_physical_checks_types); this wraps a
// session class_ at the head of its definition chain.
// -----------------------------------------------------------------------------
template <class Cls>
Cls bind_physical_checks(Cls cls)
{
    using Session = typename Cls::type;
    cls.def_property_readonly("physical_checks",
            [](Session& self) -> PhysicalChecksConfig& { return self.physical_checks(); },
            pybind11::return_value_policy::reference_internal,
            "Configuration of the opt-in post-solve PHYSICAL checks (a "
            "PhysicalChecksConfig, live: set its attributes before run()): one flag, "
            "compute_physical_violations, for the per-bus reactive capability "
            "(lightsim2grid PR #206) and the droop hvdc P-saturation together.")
       .def("set_bus_q_capability", &Session::set_bus_q_capability, pybind11::arg("plan"),
            "Hand in the BusQPlanData the reactive-capability check needs (which "
            "buses are held by a machine, and what each can produce). Built from a "
            "solved lightsim2grid grid by _extract_bus_q_plan_from_lsgrid, or by "
            "hand in array mode. Validated against n_bus; drops any previous report.")
       .def("get_bus_q_violations", &Session::get_bus_q_violations,
            "BusQViolationsResult of the last run(): per row, the buses whose "
            "machines had to produce more (or less) reactive power than the SUM of "
            "what they own (the BUS part of the physical report). Requires "
            "compute_physical_violations to have been on.")
       .def("get_bus_q_violations_n", &Session::get_bus_q_violations_n,
            "The same for the base (\"n\") case every row is solved from (one row; "
            "count 0 when the base solve did not converge).")
       .def("get_hvdc_p_violations", &Session::get_hvdc_p_violations,
            "HvdcPViolationsResult of the last run(): per row, the linear-regime "
            "droop hvdc lines whose flow exceeds pmax in the direction it flows. "
            "(the HVDC part of the physical report). Requires "
            "compute_physical_violations to have been on.")
       .def("get_hvdc_p_violations_n", &Session::get_hvdc_p_violations_n,
            "The same for the base (\"n\") case.")
       .def("set_gen_p_capability", &Session::set_gen_p_capability, pybind11::arg("plan"),
            "Hand in the GenPPlanData the active-power check of the distributed slack "
            "needs (which generators and storage units take a share of it, their raw "
            "participation factor, their [min_p, max_p] in MW and their base set-point, "
            "generator convention). Built from a solved lightsim2grid grid by "
            "_extract_gen_p_plan_from_lsgrid (lightsim2grid's own build_gen_p_plan), or "
            "by hand in array mode. OPTIONAL: left unset, nothing has a limit and "
            "nothing is reported. Validated against n_bus; drops any previous report.")
       .def("get_gen_p_violations", &Session::get_gen_p_violations,
            "GenPViolationsResult of the last run(): per row, the slack generators / "
            "storage units whose converged active power (target + share of the slack) "
            "left their [min_p, max_p] (the GENERATOR / STORAGE part of the physical "
            "report). Requires compute_physical_violations to have been on.")
       .def("get_gen_p_violations_n", &Session::get_gen_p_violations_n,
            "The same for the base (\"n\") case.")
       .def("set_gen_pv_release_capability", &Session::set_gen_pv_release_capability,
            pybind11::arg("plan"),
            "Hand in the GenPvReleasePlanData the PQ -> PV release check needs (the PQ "
            "generators a caller flagged as pinned at a reactive limit, the bus each "
            "would regulate and its target). Built from a solved lightsim2grid grid by "
            "_extract_gen_pv_release_plan_from_lsgrid (lightsim2grid's own "
            "build_gen_pv_release_plan), or by hand in array mode. OPTIONAL: left unset, "
            "nothing is flagged and nothing is reported. Validated against n_bus; drops "
            "any previous report.")
       .def("get_gen_pv_release_violations", &Session::get_gen_pv_release_violations,
            "GenPvReleaseViolationsResult of the last run(): per row, the flagged PQ "
            "generators whose regulated bus sits on the release side of their target "
            "(LOW_VOLTAGE_AT_MIN_Q / HIGH_VOLTAGE_AT_MAX_Q). Requires "
            "compute_physical_violations to have been on.")
       .def("get_gen_pv_release_violations_n", &Session::get_gen_pv_release_violations_n,
            "The same for the base (\"n\") case.");
    return cls;
}

static void bind_physical_checks_types(pybind11::module_& m)
{
    pybind11::class_<BusQPlanData>(m, "BusQPlanData",
        "Flattened plan of the per-bus reactive-capability check "
        "(compute_physical_violations): per checked bus (SOLVER numbering) the summed "
        "fixed capability of its hvdc converter stations and voltage-regulating storage "
        "units (MVAr), how many always-live machines (stations + storage units + "
        "voltage-mode SVCs) hold it, the summed SVC susceptance "
        "range (pu, worth b*|V|^2*sn_mva MVAr at the row's voltage) and a CSR of its "
        "voltage-regulating generators (container id, min_q/max_q MVAr). Built from a "
        "solved lightsim2grid grid by _extract_bus_q_plan_from_lsgrid (lightsim2grid's "
        "own build_bus_q_plan), or from arrays here.")
        .def(pybind11::init([](Eigen::Ref<const Eigen::VectorXi> bus_solver,
                               Eigen::Ref<const RealVect> qmin_fixed_mvar,
                               Eigen::Ref<const RealVect> qmax_fixed_mvar,
                               Eigen::Ref<const Eigen::VectorXi> n_fixed,
                               Eigen::Ref<const RealVect> bmin_sum_pu,
                               Eigen::Ref<const RealVect> bmax_sum_pu,
                               Eigen::Ref<const Eigen::VectorXi> gen_start,
                               Eigen::Ref<const Eigen::VectorXi> gen_id,
                               Eigen::Ref<const RealVect> gen_qmin_mvar,
                               Eigen::Ref<const RealVect> gen_qmax_mvar,
                               double sn_mva) {
                 BusQPlanData p;
                 p.n_check = static_cast<int>(bus_solver.size());
                 p.bus_solver = bus_solver; p.qmin_fixed_mvar = qmin_fixed_mvar;
                 p.qmax_fixed_mvar = qmax_fixed_mvar; p.n_fixed = n_fixed;
                 p.bmin_sum_pu = bmin_sum_pu; p.bmax_sum_pu = bmax_sum_pu;
                 p.gen_start = gen_start; p.gen_id = gen_id;
                 p.gen_qmin_mvar = gen_qmin_mvar; p.gen_qmax_mvar = gen_qmax_mvar;
                 p.sn_mva = sn_mva;
                 return p;
             }),
             pybind11::arg("bus_solver"), pybind11::arg("qmin_fixed_mvar"),
             pybind11::arg("qmax_fixed_mvar"), pybind11::arg("n_fixed"),
             pybind11::arg("bmin_sum_pu"), pybind11::arg("bmax_sum_pu"),
             pybind11::arg("gen_start"), pybind11::arg("gen_id"),
             pybind11::arg("gen_qmin_mvar"), pybind11::arg("gen_qmax_mvar"),
             pybind11::arg("sn_mva"))
        .def_readonly("n_check",         &BusQPlanData::n_check)
        .def_readonly("bus_solver",      &BusQPlanData::bus_solver)
        .def_readonly("qmin_fixed_mvar", &BusQPlanData::qmin_fixed_mvar)
        .def_readonly("qmax_fixed_mvar", &BusQPlanData::qmax_fixed_mvar)
        .def_readonly("n_fixed",         &BusQPlanData::n_fixed)
        .def_readonly("bmin_sum_pu",     &BusQPlanData::bmin_sum_pu)
        .def_readonly("bmax_sum_pu",     &BusQPlanData::bmax_sum_pu)
        .def_readonly("gen_start",       &BusQPlanData::gen_start)
        .def_readonly("gen_id",          &BusQPlanData::gen_id)
        .def_readonly("gen_qmin_mvar",   &BusQPlanData::gen_qmin_mvar)
        .def_readonly("gen_qmax_mvar",   &BusQPlanData::gen_qmax_mvar)
        .def_readonly("sn_mva",          &BusQPlanData::sn_mva);

    pybind11::class_<GenPPlanData>(m, "GenPPlanData",
        "Flattened plan of the per-machine active-power check of the distributed slack "
        "(compute_physical_violations; lightsim2grid's GenPCheck.hpp -- generators AND "
        "storage units). `entries` are the machines that can be reported: el_type 5 "
        "(GENERATOR) / 6 (STORAGE), el_id the container id, bus_solver (SOLVER "
        "numbering), slack_weight the raw participation factor, min_p_mw / max_p_mw "
        "(NaN = none) and target_p_mw the base set-point -- MW, GENERATOR convention for "
        "both families (a storage unit's load-convention target negated). `participants` "
        "are EVERY machine taking a share, limits or not (part_*): the share of a "
        "machine is a fraction of the raw participation of its whole bus, both families "
        "included. Built from a solved lightsim2grid grid by _extract_gen_p_plan_from_"
        "lsgrid (lightsim2grid's own build_gen_p_plan), or from arrays here.")
        .def(pybind11::init([](Eigen::Ref<const Eigen::VectorXi> el_type,
                               Eigen::Ref<const Eigen::VectorXi> el_id,
                               Eigen::Ref<const Eigen::VectorXi> bus_solver,
                               Eigen::Ref<const RealVect> slack_weight,
                               Eigen::Ref<const RealVect> min_p_mw,
                               Eigen::Ref<const RealVect> max_p_mw,
                               Eigen::Ref<const RealVect> target_p_mw,
                               Eigen::Ref<const Eigen::VectorXi> part_el_type,
                               Eigen::Ref<const Eigen::VectorXi> part_el_id,
                               Eigen::Ref<const Eigen::VectorXi> part_bus_solver,
                               Eigen::Ref<const RealVect> part_weight,
                               double sn_mva) {
                 GenPPlanData p;
                 p.n_entries = static_cast<int>(el_type.size());
                 p.el_type = el_type; p.el_id = el_id; p.bus_solver = bus_solver;
                 p.slack_weight = slack_weight; p.min_p_mw = min_p_mw; p.max_p_mw = max_p_mw;
                 p.target_p_mw = target_p_mw;
                 p.n_part = static_cast<int>(part_el_type.size());
                 p.part_el_type = part_el_type; p.part_el_id = part_el_id;
                 p.part_bus_solver = part_bus_solver; p.part_weight = part_weight;
                 p.sn_mva = sn_mva;
                 return p;
             }),
             pybind11::arg("el_type"), pybind11::arg("el_id"), pybind11::arg("bus_solver"),
             pybind11::arg("slack_weight"), pybind11::arg("min_p_mw"), pybind11::arg("max_p_mw"),
             pybind11::arg("target_p_mw"), pybind11::arg("part_el_type"), pybind11::arg("part_el_id"),
             pybind11::arg("part_bus_solver"), pybind11::arg("part_weight"), pybind11::arg("sn_mva"))
        .def_readonly("n_entries",       &GenPPlanData::n_entries)
        .def_readonly("el_type",         &GenPPlanData::el_type)
        .def_readonly("el_id",           &GenPPlanData::el_id)
        .def_readonly("bus_solver",      &GenPPlanData::bus_solver)
        .def_readonly("slack_weight",    &GenPPlanData::slack_weight)
        .def_readonly("min_p_mw",        &GenPPlanData::min_p_mw)
        .def_readonly("max_p_mw",        &GenPPlanData::max_p_mw)
        .def_readonly("target_p_mw",     &GenPPlanData::target_p_mw)
        .def_readonly("n_part",          &GenPPlanData::n_part)
        .def_readonly("part_el_type",    &GenPPlanData::part_el_type)
        .def_readonly("part_el_id",      &GenPPlanData::part_el_id)
        .def_readonly("part_bus_solver", &GenPPlanData::part_bus_solver)
        .def_readonly("part_weight",     &GenPPlanData::part_weight)
        .def_readonly("sn_mva",          &GenPPlanData::sn_mva);

    pybind11::class_<GenPvReleasePlanData>(m, "GenPvReleasePlanData",
        "Routing of the PQ -> PV release check (compute_physical_violations, "
        "lightsim2grid's GenPvReleaseCheck.hpp): one entry per PQ generator a caller "
        "flagged as pinned at a reactive limit -- gen_id, the SOLVER bus it would "
        "regulate (reg_bus_solver) and its own (gen_bus_solver), at_min (1 = at min_q, "
        "reported when the regulated voltage is BELOW the target; 0 = at max_q, reported "
        "when ABOVE), the grid's target_vm_pu and the nominal kV of the regulated bus "
        "(value / limit are reported in kV).\n\n"
        "The same plan routes the SVCs: el_type (optional, empty = every entry a "
        "generator) says 5 for a GENERATOR entry and 7 for an SVC one (gen_id its svc "
        "id). An SVC frozen at a reactive limit (LSGrid.set_svc_can_be_pv) is one entry, "
        "the generators' release test, reported on the SVC. An idle SVC flagged as "
        "carrying a standby automaton (LSGrid.set_svc_standby) is two entries with "
        "standby = 1 (optional, empty = none): at_min = 1 with target_vm_pu its low "
        "threshold, at_min = 0 with its high one, reported as LOW_VOLTAGE_SVC_STANDBY / "
        "HIGH_VOLTAGE_SVC_STANDBY. A generator holding a remote bus, when a realistic range "
        "is set (LSGrid.set_remote_voltage_control_vm_range), is up to two GENERATOR entries "
        "with standby = 2: reg_bus_solver its OWN bus (the one checked), gen_bus_solver the "
        "remote bus (only its mask matters), at_min = 1 with target_vm_pu the low bound and "
        "at_min = 0 with the high one, reported as LOW_VOLTAGE_REMOTE_CONTROL / "
        "HIGH_VOLTAGE_REMOTE_CONTROL.")
        .def(pybind11::init<>())
        .def(pybind11::init([](Eigen::Ref<const Eigen::VectorXi> gen_id,
                               Eigen::Ref<const Eigen::VectorXi> reg_bus_solver,
                               Eigen::Ref<const Eigen::VectorXi> gen_bus_solver,
                               Eigen::Ref<const Eigen::VectorXi> at_min,
                               Eigen::Ref<const RealVect> target_vm_pu,
                               Eigen::Ref<const RealVect> vn_kv,
                               Eigen::Ref<const Eigen::VectorXi> el_type,
                               Eigen::Ref<const Eigen::VectorXi> standby,
                               Eigen::Ref<const Eigen::VectorXi> side) {
                 GenPvReleasePlanData p;
                 p.n_entries = static_cast<int>(gen_id.size());
                 p.gen_id = gen_id; p.reg_bus_solver = reg_bus_solver;
                 p.gen_bus_solver = gen_bus_solver; p.at_min = at_min;
                 p.target_vm_pu = target_vm_pu; p.vn_kv = vn_kv;
                 p.el_type = el_type;
                 p.standby = standby;
                 p.side = side;
                 return p;
             }),
             pybind11::arg("gen_id"), pybind11::arg("reg_bus_solver"),
             pybind11::arg("gen_bus_solver"), pybind11::arg("at_min"),
             pybind11::arg("target_vm_pu"), pybind11::arg("vn_kv"),
             pybind11::arg("el_type") = Eigen::VectorXi(),
             pybind11::arg("standby") = Eigen::VectorXi(),
             pybind11::arg("side") = Eigen::VectorXi())
        .def_readonly("n_entries",      &GenPvReleasePlanData::n_entries)
        .def_readonly("gen_id",         &GenPvReleasePlanData::gen_id)
        .def_readonly("reg_bus_solver", &GenPvReleasePlanData::reg_bus_solver)
        .def_readonly("gen_bus_solver", &GenPvReleasePlanData::gen_bus_solver)
        .def_readonly("at_min",         &GenPvReleasePlanData::at_min)
        .def_readonly("target_vm_pu",   &GenPvReleasePlanData::target_vm_pu)
        .def_readonly("vn_kv",          &GenPvReleasePlanData::vn_kv)
        .def_readonly("el_type",        &GenPvReleasePlanData::el_type)
        .def_readonly("standby",        &GenPvReleasePlanData::standby)
        .def_readonly("side",           &GenPvReleasePlanData::side);

    pybind11::class_<SlackRedistributionData>(m, "SlackRedistributionData",
        "The distributed-slack participants of the redistribute_slack pre-pass "
        "(lightsim2grid PR #216): per unit (generators then storage units, by id) its "
        "kind (5 GENERATOR / 6 STORAGE), container id, solver bus, raw weight, [min_p, "
        "max_p] (NaN = unbounded) and set-point (MW, GENERATOR convention); every "
        "generator's solver bus (-1 = not in the solved system) and set-point; the shunts' "
        "active power at 1 pu per solver bus (MW); sn_mva. Optional in_slack (one per unit, "
        "empty = all 1): 0 for a unit of the pre-pass only -- one lightsim2grid holds "
        "at a bound of its active range (LSGrid.set_gen_slack_status): it can join the slack "
        "but takes no share while held -- which never enters the solve's slack weights. Optional base_p_mw: the active injection of the grid's own "
        "set-points summed over the solved system (MW), what a scenario row's injection "
        "change is pre-shared against (NaN = unknown: no such term).")
        .def(pybind11::init<>())
        .def(pybind11::init([](Eigen::Ref<const Eigen::VectorXi> kind,
                               Eigen::Ref<const Eigen::VectorXi> el_id,
                               Eigen::Ref<const Eigen::VectorXi> bus_solver,
                               Eigen::Ref<const RealVect> weight,
                               Eigen::Ref<const RealVect> min_p_mw,
                               Eigen::Ref<const RealVect> max_p_mw,
                               Eigen::Ref<const RealVect> target_p_mw,
                               Eigen::Ref<const Eigen::VectorXi> gen_bus_solver,
                               Eigen::Ref<const RealVect> gens_target_p_mw,
                               int n_sto,
                               Eigen::Ref<const RealVect> shunt_p_mw,
                               double sn_mva,
                               Eigen::Ref<const Eigen::VectorXi> in_slack,
                               double base_p_mw) {
                 SlackRedistributionData d;
                 d.n_units = static_cast<int>(kind.size());
                 d.kind = kind; d.el_id = el_id; d.bus_solver = bus_solver;
                 d.weight = weight; d.min_p_mw = min_p_mw; d.max_p_mw = max_p_mw;
                 d.target_p_mw = target_p_mw;
                 d.n_gen = static_cast<int>(gen_bus_solver.size());
                 d.gen_bus_solver = gen_bus_solver; d.gens_target_p_mw = gens_target_p_mw;
                 d.n_sto = n_sto; d.shunt_p_mw = shunt_p_mw; d.sn_mva = sn_mva;
                 d.in_slack = in_slack;
                 d.base_p_mw = base_p_mw;
                 return d;
             }),
             pybind11::arg("kind"), pybind11::arg("el_id"), pybind11::arg("bus_solver"),
             pybind11::arg("weight"), pybind11::arg("min_p_mw"), pybind11::arg("max_p_mw"),
             pybind11::arg("target_p_mw"), pybind11::arg("gen_bus_solver"),
             pybind11::arg("gens_target_p_mw"), pybind11::arg("n_sto"),
             pybind11::arg("shunt_p_mw"), pybind11::arg("sn_mva"),
             pybind11::arg("in_slack") = Eigen::VectorXi(),
             pybind11::arg("base_p_mw") = std::numeric_limits<double>::quiet_NaN())
        .def_readonly("n_units",         &SlackRedistributionData::n_units)
        .def_readonly("kind",            &SlackRedistributionData::kind)
        .def_readonly("el_id",           &SlackRedistributionData::el_id)
        .def_readonly("bus_solver",      &SlackRedistributionData::bus_solver)
        .def_readonly("weight",          &SlackRedistributionData::weight)
        .def_readonly("min_p_mw",        &SlackRedistributionData::min_p_mw)
        .def_readonly("max_p_mw",        &SlackRedistributionData::max_p_mw)
        .def_readonly("target_p_mw",     &SlackRedistributionData::target_p_mw)
        .def_readonly("in_slack",        &SlackRedistributionData::in_slack)
        .def_readonly("n_gen",           &SlackRedistributionData::n_gen)
        .def_readonly("gen_bus_solver",  &SlackRedistributionData::gen_bus_solver)
        .def_readonly("gens_target_p_mw", &SlackRedistributionData::gens_target_p_mw)
        .def_readonly("n_sto",           &SlackRedistributionData::n_sto)
        .def_readonly("shunt_p_mw",      &SlackRedistributionData::shunt_p_mw)
        .def_readonly("sn_mva",          &SlackRedistributionData::sn_mva)
        .def_readonly("base_p_mw",       &SlackRedistributionData::base_p_mw);

    pybind11::class_<SlackRedistributionReport>(m, "SlackRedistributionReport",
        "Per row (ORIGINAL order) of the last run(), what the redistribute_slack pre-pass "
        "did (lightsim2grid's SlackRedistributionReport, one entry per row): mismatch_mw "
        "what had to be shared (> 0: the units inject more), not_distributed_mw what no "
        "unit could take, nb_participants, nb_saturated (the units that reached a bound and "
        "left the row's slack), nb_rounds (0: nothing shared), all_saturated (1: every unit "
        "hit its bound, all of them stay in the slack).")
        .def_readonly("mismatch_mw",        &SlackRedistributionReport::mismatch_mw)
        .def_readonly("not_distributed_mw", &SlackRedistributionReport::not_distributed_mw)
        .def_readonly("nb_participants",    &SlackRedistributionReport::nb_participants)
        .def_readonly("nb_saturated",       &SlackRedistributionReport::nb_saturated)
        .def_readonly("nb_rounds",          &SlackRedistributionReport::nb_rounds)
        .def_readonly("all_saturated",      &SlackRedistributionReport::all_saturated);

    // the pure OLF loop, for the tests (a verbatim port of lightsim2grid's
    // slack_redistribution::distribute): (new set-points, saturated flags, report tuple)
    m.def("_slack_distribute",
        [](Eigen::Ref<const RealVect> injection_mw, Eigen::Ref<const RealVect> weight,
           Eigen::Ref<const RealVect> min_p_mw, Eigen::Ref<const RealVect> max_p_mw,
           double mismatch_mw, double eps_mw) {
            std::vector<slack_redistribution::Participant> units(static_cast<size_t>(injection_mw.size()));
            for (Eigen::Index k = 0; k < injection_mw.size(); ++k)
                units[static_cast<size_t>(k)] = {static_cast<int>(k), injection_mw(k), weight(k),
                                                 min_p_mw(k), max_p_mw(k)};
            std::vector<double> new_inj;
            std::vector<char> sat;
            const slack_redistribution::Report rep =
                slack_redistribution::distribute(units, mismatch_mw, eps_mw, new_inj, sat);
            RealVect p(static_cast<Eigen::Index>(new_inj.size()));
            Eigen::VectorXi s(static_cast<Eigen::Index>(sat.size()));
            for (size_t k = 0; k < new_inj.size(); ++k) { p(static_cast<Eigen::Index>(k)) = new_inj[k]; s(static_cast<Eigen::Index>(k)) = sat[k]; }
            return pybind11::make_tuple(p, s, rep.mismatch_mw, rep.nb_participants, rep.nb_saturated,
                                        rep.nb_rounds, rep.not_distributed_mw, rep.all_saturated);
        },
        pybind11::arg("injection_mw"), pybind11::arg("weight"), pybind11::arg("min_p_mw"),
        pybind11::arg("max_p_mw"), pybind11::arg("mismatch_mw"),
        pybind11::arg("eps_mw") = slack_redistribution::DEFAULT_EPS_MW);

    // the OLF loop over many rows at once (BatchPowerFlow's pre-pass): per row
    // r, the units with pool[r, k] share lost[r] at their injection[r, k].
    // Returns (new injections [n_rows x n_units], clamped [n_rows x n_units]:
    // reached a bound -- every pool unit when all saturated --, saturated
    // [n_rows x n_units]: leaves the row's slack, not_distributed [n_rows]).
    m.def("_slack_distribute_rows",
        [](Eigen::Ref<const RealMatRM> injection_mw,
           Eigen::Ref<const Eigen::Matrix<int, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> pool,
           Eigen::Ref<const RealVect> weight, Eigen::Ref<const RealVect> min_p_mw,
           Eigen::Ref<const RealVect> max_p_mw, Eigen::Ref<const RealVect> lost_mw, double eps_mw) {
            const Eigen::Index n_rows = injection_mw.rows(), n_units = injection_mw.cols();
            RealMatRM new_inj = injection_mw;
            Eigen::Matrix<int, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> clamped =
                Eigen::Matrix<int, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>::Zero(n_rows, n_units);
            Eigen::Matrix<int, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> saturated = clamped;
            RealVect remaining = RealVect::Zero(n_rows);
            std::vector<slack_redistribution::Participant> units;
            std::vector<int> cols;
            std::vector<double> out;
            std::vector<char> sat;
            for (Eigen::Index r = 0; r < n_rows; ++r) {
                units.clear(); cols.clear();
                for (Eigen::Index k = 0; k < n_units; ++k) {
                    if (!pool(r, k)) continue;
                    units.push_back({static_cast<int>(k), injection_mw(r, k), weight(k),
                                     min_p_mw(k), max_p_mw(k)});
                    cols.push_back(static_cast<int>(k));
                }
                const slack_redistribution::Report rep = slack_redistribution::distribute(
                    units, lost_mw(r), eps_mw, out, sat);
                remaining(r) = rep.not_distributed_mw;
                for (size_t i = 0; i < cols.size(); ++i) {
                    new_inj(r, cols[i]) = out[i];
                    saturated(r, cols[i]) = sat[i];
                    clamped(r, cols[i]) = (sat[i] || rep.all_saturated) ? 1 : 0;
                }
            }
            return pybind11::make_tuple(new_inj, clamped, saturated, remaining);
        },
        pybind11::arg("injection_mw"), pybind11::arg("pool"), pybind11::arg("weight"),
        pybind11::arg("min_p_mw"), pybind11::arg("max_p_mw"), pybind11::arg("lost_mw"),
        pybind11::arg("eps_mw") = slack_redistribution::DEFAULT_EPS_MW);

    pybind11::class_<PhysicalChecksConfig>(m, "PhysicalChecksConfig",
        "Settings of the opt-in post-solve PHYSICAL checks of a batch session "
        "(mutable, taken into account at the next run()). One flag for the whole "
        "category (lightsim2grid's compute_physical_violations): every record has "
        "category PHYSICAL -- a state the grid cannot reach -- whatever the element. "
        "They only REPORT: nothing is enforced, no row is re-solved.\n\n"
        "Today two checks: every converged row reports (a) the buses whose "
        "voltage-holding machines (regulating generators, hvdc converter stations, "
        "voltage-mode SVCs) had to produce more (or less) reactive power than the SUM "
        "of what they own (LOW_Q / HIGH_Q on a BUS; OpenLoadFlow's ReactiveLimits "
        "outer loop; per bus, not per machine; needs set_bus_q_capability()), and (b) "
        "the linear-regime droop hvdc lines whose theta-driven flow exceeds pmax in "
        "the direction it flows (HVDC_P_SATURATION on an HVDC, side 1 = would "
        "saturate 1->2, 2 = 2->1; OpenLoadFlow's HvdcAcEmulationLimits), and (c) the "
        "generators and storage units carrying the distributed slack whose converged "
        "active power (target + share of the slack) left their [min_p, max_p] (LOW_P / "
        "HIGH_P on a GENERATOR / STORAGE, MW, generator convention; OpenLoadFlow's "
        "DistributedSlack outer loop; needs set_gen_p_capability() -- optional, unset = "
        "no limit anywhere), and (d) the PQ generators a caller flagged as pinned at a "
        "reactive limit whose regulated bus sits below (at min_q) or above (at max_q) "
        "the target they would hold (LOW_VOLTAGE_AT_MIN_Q / HIGH_VOLTAGE_AT_MAX_Q on a "
        "GENERATOR, kV; the PQ -> PV direction of ReactiveLimits; needs "
        "set_gen_pv_release_capability() -- optional, unset = nothing flagged).")
        .def_property("compute_physical_violations",
                      [](const PhysicalChecksConfig& c) { return c.compute_physical_violations; },
                      &PhysicalChecksConfig::set_compute_physical_violations,
                      "Opt-in flag of the physical checks (default False). Changing it "
                      "drops the previous report.")
        .def_property("physical_violation_tol_mva",
                      [](const PhysicalChecksConfig& c) { return c.physical_violation_tol_mva; },
                      &PhysicalChecksConfig::set_physical_violation_tol_mva,
                      "Slack (MVA) on every comparison -- MVAr for the reactive check "
                      "(q_bus < sum(min_q) - tol or q_bus > sum(max_q) + tol), MW for the "
                      "hvdc one (p_flow > pmax + tol). Default 1e-4; must be finite and >= 0.")
        .def_property("physical_violation_tol_vm_pu",
                      [](const PhysicalChecksConfig& c) { return c.physical_violation_tol_vm_pu; },
                      &PhysicalChecksConfig::set_physical_violation_tol_vm_pu,
                      "Slack (pu) on the one comparison made on a voltage: the PQ -> PV "
                      "release check reports a flagged machine whose regulated voltage is "
                      "below (at min_q) or above (at max_q) its target by more than this. "
                      "Default 1e-4; must be finite and >= 0.")
        .def_property("physical_violation_capacity",
                      [](const PhysicalChecksConfig& c) { return c.physical_violation_capacity; },
                      &PhysicalChecksConfig::set_physical_violation_capacity,
                      "Records kept per row, per check and per violation type -- the most "
                      "severe ones, by |value - limit|, sorted most severe first (bounds each "
                      "output at n_rows * n_types * capacity); a row with more is flagged "
                      "truncated. Default 16.")
        .def_property_readonly("has_bus_q_capability",
                      [](const PhysicalChecksConfig& c) { return c.has_bus_q_plan; },
                      "Whether set_bus_q_capability() was called on the session.")
        .def_property_readonly("bus_q_plan",
                      [](const PhysicalChecksConfig& c) { return c.bus_q_plan; },
                      "A copy of the BusQPlanData in use (empty if none was set).")
        .def_property_readonly("has_gen_p_capability",
                      [](const PhysicalChecksConfig& c) { return c.has_gen_p_plan; },
                      "Whether set_gen_p_capability() was called on the session.")
        .def_property_readonly("gen_p_plan",
                      [](const PhysicalChecksConfig& c) { return c.gen_p_plan; },
                      "A copy of the GenPPlanData in use (empty if none was set).")
        .def_property_readonly("has_gen_pv_release_capability",
                      [](const PhysicalChecksConfig& c) { return c.has_gen_pv_release_plan; },
                      "Whether set_gen_pv_release_capability() was called on the session.")
        .def_property_readonly("gen_pv_release_plan",
                      [](const PhysicalChecksConfig& c) { return c.gen_pv_release_plan; },
                      "A copy of the GenPvReleasePlanData in use (empty if none was set).");

    pybind11::class_<BusQViolationsResult>(m, "BusQViolationsResult",
        "Flat per-row records of the reactive-capability check: row r owns "
        "bus_id/type/value/limit[r*stride : r*stride + count[r]]; per violation type, "
        "the `capacity` records of largest |value - limit| are kept, most severe first, "
        "types one after the other (LOW_Q, then HIGH_Q; stride = 2 * capacity); count -1 = the "
        "row was never simulated (compacted out), 0 = simulated, no violation (or not "
        "converged); type 5 = LOW_Q, 6 = HIGH_Q; bus_id the SOLVER bus id; value the "
        "reactive power the machines holding that bus had to produce (MVAr), limit "
        "their SUMMED capability (MVAr); truncated 1 when more than `capacity` buses "
        "violated with one type on that row.")
        .def_readonly("bus_id",    &BusQViolationsResult::bus_id)
        .def_readonly("type",      &BusQViolationsResult::type)
        .def_readonly("value",     &BusQViolationsResult::value)
        .def_readonly("limit",     &BusQViolationsResult::limit)
        .def_readonly("count",     &BusQViolationsResult::count)
        .def_readonly("truncated", &BusQViolationsResult::truncated)
        .def_readonly("capacity",  &BusQViolationsResult::capacity)
        .def_readonly("stride",    &BusQViolationsResult::stride);

    pybind11::class_<HvdcPViolationsResult>(m, "HvdcPViolationsResult",
        "Flat per-row records of the droop hvdc P-saturation check, same layout as "
        "BusQViolationsResult: hvdc_id the GRID hvdc id, side 1 (would saturate 1->2: "
        "p1 > pmax_1to2) or 2 (2->1), value the flow leaving the AC bus into the hvdc "
        "(MW), limit pmax (MW). Every record is element type HVDC (4); type "
        "HVDC_P_SATURATION (7) or, for a line frozen at its AC-emulation limit whose droop "
        "asks for less, HVDC_AC_EMULATION_RELEASE (15, side its frozen direction).")
        .def_readonly("hvdc_id",   &HvdcPViolationsResult::hvdc_id)
        .def_readonly("side",      &HvdcPViolationsResult::side)
        .def_readonly("type",      &HvdcPViolationsResult::type)
        .def_readonly("value",     &HvdcPViolationsResult::value)
        .def_readonly("limit",     &HvdcPViolationsResult::limit)
        .def_readonly("count",     &HvdcPViolationsResult::count)
        .def_readonly("truncated", &HvdcPViolationsResult::truncated)
        .def_readonly("capacity",  &HvdcPViolationsResult::capacity)
        .def_readonly("stride",    &HvdcPViolationsResult::stride);

    pybind11::class_<GenPViolationsResult>(m, "GenPViolationsResult",
        "Flat per-row records of the distributed-slack active-power check, same layout "
        "as BusQViolationsResult (groups LOW_P then HIGH_P, generators and storage units "
        "ranked together): element_type 5 (GENERATOR) or 6 (STORAGE), element_id "
        "the container id of that family, type 7 (HIGH_P, above max_p) or 8 (LOW_P, "
        "below min_p), value the machine's converged active power (its target plus its "
        "share of the slack, MW, GENERATOR convention for both families) and limit the "
        "bound it crossed (MW).")
        .def_readonly("element_type", &GenPViolationsResult::element_type)
        .def_readonly("element_id",   &GenPViolationsResult::element_id)
        .def_readonly("type",         &GenPViolationsResult::type)
        .def_readonly("value",        &GenPViolationsResult::value)
        .def_readonly("limit",        &GenPViolationsResult::limit)
        .def_readonly("count",        &GenPViolationsResult::count)
        .def_readonly("truncated",    &GenPViolationsResult::truncated)
        .def_readonly("capacity",     &GenPViolationsResult::capacity)
        .def_readonly("stride",       &GenPViolationsResult::stride);

    pybind11::class_<GenPvReleaseViolationsResult>(m, "GenPvReleaseViolationsResult",
        "Flat per-row records of the PQ -> PV release check, same layout as "
        "BusQViolationsResult (groups LOW_VOLTAGE_AT_MIN_Q, HIGH_VOLTAGE_AT_MAX_Q, "
        "LOW_VOLTAGE_SVC_STANDBY, HIGH_VOLTAGE_SVC_STANDBY, LOW_VOLTAGE_REMOTE_CONTROL, "
        "HIGH_VOLTAGE_REMOTE_CONTROL, each ranked by |value / limit "
        "- 1|): gen_id the element id, of element type el_type (5 GENERATOR, or 7 SVC for "
        "a frozen SVC's release or a standby SVC's switch on), type 9 "
        "(LOW_VOLTAGE_AT_MIN_Q) / 10 (HIGH_VOLTAGE_AT_MAX_Q) / 11 / 12 (the standby "
        "ones) / 13 / 14 (a remote controller's own bus), value the voltage of the bus it "
        "would regulate (its own bus for 13 / 14) and limit the target it would hold (the "
        "threshold for a standby SVC, the realistic bound for 13 / 14), both in kV.")
        .def_readonly("gen_id",    &GenPvReleaseViolationsResult::gen_id)
        .def_readonly("type",      &GenPvReleaseViolationsResult::type)
        .def_readonly("el_type",   &GenPvReleaseViolationsResult::el_type)
        .def_readonly("side",      &GenPvReleaseViolationsResult::side)
        .def_readonly("value",     &GenPvReleaseViolationsResult::value)
        .def_readonly("limit",     &GenPvReleaseViolationsResult::limit)
        .def_readonly("count",     &GenPvReleaseViolationsResult::count)
        .def_readonly("truncated", &GenPvReleaseViolationsResult::truncated)
        .def_readonly("capacity",  &GenPvReleaseViolationsResult::capacity)
        .def_readonly("stride",    &GenPvReleaseViolationsResult::stride);
}

#ifdef GPUSIM2GRID_HAVE_LS2G
// outer_loops_backend: "host" (Ls2gOuterModel) or "device" (outer/device_outer_model.hpp)
static bool outer_backend_flag(const std::string& b)
{
    if (b == "host") return false;
    if (b == "device") return true;
    throw std::invalid_argument("outer_backend must be 'host' or 'device', got '" + b + "'");
}
#endif

PYBIND11_MODULE(_gpusim2grid, m)
{
    m.doc() =
        "Low-level CUDA extension for gpusim2grid: GPU AC power flow, batched "
        "contingency analysis and injection sweeps, plus zero-copy DLPack "
        "export. End users should normally import the Python wrappers from the "
        "gpusim2grid package rather than calling this module directly.";

    bind_physical_checks_types(m);

#ifdef GPUSIM2GRID_HAVE_LS2G
    // Guard against the exact bug lightsim2grid itself hit (see its
    // CHANGELOG.rst / docs/solver_plugin.rst): _gpusim2grid and
    // lightsim2grid_core are two separate shared libraries, and
    // ls2g_bridge.cpp exchanges Eigen objects with lightsim2grid_core by
    // value (get_J_solver() -> Eigen::SparseMatrix<...>, etc.). If they were
    // compiled with different -march (or otherwise disagree on Eigen's SIMD/
    // alignment settings), such an object allocated in one and freed in the
    // other silently corrupts the heap. Comparing the two ABI tags here --
    // this module's own view vs. core's compiled-in view, queried via a real
    // cross-.so function call -- catches the mismatch at import time instead.
    // PYBIND11_MODULE wraps this function body in a try/catch, so throwing
    // here surfaces as a clean Python ImportError.
    {
        const ls2g::Ls2gAbiTag bindings_tag = ls2g::ls2g_current_abi_tag();
        const ls2g::Ls2gAbiTag core_tag = ls2g::core_abi_tag();
        if (bindings_tag != core_tag) {
            throw std::runtime_error(
                "gpusim2grid: _gpusim2grid and lightsim2grid_core were compiled with "
                "different Eigen SIMD/alignment settings -- loading them together would "
                "silently corrupt the heap the first time an Eigen object crosses the "
                "module boundary. lightsim2grid_core was built with [" + core_tag.describe() +
                "], _gpusim2grid was built with [" + bindings_tag.describe() + "]. This "
                "should not happen with the provided build system; if you customized the "
                "build, make sure both are compiled with identical -march flags -- see "
                "lightsim2grid's docs/solver_plugin.rst, section \"Matching build flags\".");
        }
    }
#endif

    // -----------------------------------------------------------------
    // TimingEntry — the building block of AcPfTimings per-phase fields.
    //
    // Exposed to Python so callers can inspect both dimensions:
    //   timings.t_spmv.gpu_ms   — pure GPU timeline (excludes launch overhead)
    //   timings.t_spmv.wall_ms  — wall-clock after GPU sync (>= gpu_ms)
    //   timings.t_spmv.overhead_ms  — difference: driver/launch overhead
    // -----------------------------------------------------------------
    pybind11::class_<TimingEntry>(m, "TimingEntry",
        "Two-dimensional timing of a single phase: the pure GPU-timeline "
        "elapsed time (``gpu_ms``, from CUDA events) and the wall-clock time "
        "after stream synchronization (``wall_ms``). Their difference is "
        "driver/kernel-launch overhead.")
        .def_readonly("gpu_ms",  &TimingEntry::gpu_ms,
                      "GPU-timeline elapsed time (cudaEventElapsedTime), "
                      "excluding kernel-launch and driver overhead (ms)")
        .def_readonly("wall_ms", &TimingEntry::wall_ms,
                      "Wall-clock elapsed time from start() to "
                      "cudaEventSynchronize() completion (ms). "
                      "Always >= gpu_ms.")
        .def_property_readonly("overhead_ms",
                      [](const TimingEntry& e) { return e.wall_ms - e.gpu_ms; },
                      "Driver + kernel-launch overhead: wall_ms - gpu_ms (ms)")
        .def("__repr__", [](const TimingEntry& e) {
            return std::string("TimingEntry(gpu_ms=")
                + std::to_string(e.gpu_ms)
                + ", wall_ms=" + std::to_string(e.wall_ms)
                + ", overhead_ms=" + std::to_string(e.wall_ms - e.gpu_ms)
                + ")";
        });

    // -----------------------------------------------------------------
    // AcPfTimings — timing results returned by acpf_nr_gpu.
    // -----------------------------------------------------------------
    pybind11::class_<AcPfTimings>(m, "AcPfTimings",
        "Per-phase timing breakdown and convergence status for a single AC "
        "Newton-Raphson solve (``acpf_nr_gpu`` / ``AcPfNrSession``). One-time "
        "setup fields are wall-clock only; per-iteration fields are "
        ":class:`TimingEntry` totals accumulated over all NR iterations.")
        // --- one-time setup (wall-clock only) ---
        .def_readonly("t_init_ms",    &AcPfTimings::t_init_ms,
                      "Wall-clock: sparsity build, host uploads, "
                      "cuSPARSE/cuDSS descriptor creation (ms)")
        .def_readonly("t_build_J_ms", &AcPfTimings::t_build_J_ms,
                      "Wall-clock sub-phase of t_init_ms: pvpq sort + J sparsity "
                      "build + scatter maps (CPU only) (ms)")
        .def_readonly("t_upload_ms",  &AcPfTimings::t_upload_ms,
                      "Wall-clock sub-phase of t_init_ms: H->D transfers -- Ybus "
                      "values/indices, scatter maps, Sbus, V_init, J skeleton (ms)")
        .def_readonly("t_context_init_ms", &AcPfTimings::t_context_init_ms,
                      "Wall-clock sub-phase of t_init_ms: cuSPARSE/cuDSS handle + "
                      "descriptor creation. On the first such call in a process this "
                      "also pays CUDA-context creation and the cuSPARSE/cuDSS "
                      "dlopen + PTX-JIT -- tens of ms independent of grid size, ~0 on "
                      "every later solve in the same process. Call "
                      "gpusim2grid.warmup() before timing to move it out of the "
                      "measured region (ms)")
        .def_readonly("t_analyze_ms", &AcPfTimings::t_analyze_ms,
                      "Wall-clock: cuDSS symbolic analysis — done once, "
                      "sparsity pattern of J never changes (ms)")
        .def_readonly("t_prepare_jt_ms", &AcPfTimings::t_prepare_jt_ms,
                      "Wall-clock: ensure_JT() -- builds (first call: structure + "
                      "cuDSS ANALYSIS) and factorizes Jᵀ for the adjoint "
                      "(backward-pass) solve. Paid by the first solve_JT_dlpack(), "
                      "not at construction, so 0 for a forward-only session (ms)")
        .def_readonly("t_ground_truth_check_ms", &AcPfTimings::t_ground_truth_check_ms,
                      "Wall-clock: LSGrid::check_solution() precondition, measured "
                      "BEFORE this object existed (inside extract_ledger_data(), "
                      "ls2g_bridge.cpp), but folded into t_cpu_preprocess_ms()/"
                      "t_grand_total_ms() as CPU preprocessing within the same "
                      "caller-facing construction call. Zero without a ledger or "
                      "presolved_v (ms)")
        // --- per-iteration totals (TimingEntry: gpu_ms + wall_ms) ---
        .def_readonly("t_spmv",      &AcPfTimings::t_spmv,
                      "cuSPARSE SpMV: Ibus = Ybus·V — total across all NR iterations")
        .def_readonly("t_fill_F",    &AcPfTimings::t_fill_F,
                      "fill_FP_kernel + fill_FQ_kernel — total across all NR iterations")
        .def_readonly("t_fill_J",    &AcPfTimings::t_fill_J,
                      "fill_J_kernel: compute J non-zeros from V and Ibus — total")
        .def_readonly("t_first_factorize", &AcPfTimings::t_first_factorize,
                      "cuDSS FACTORIZATION — first NR iteration only (iter 0)")
        .def_readonly("t_refactorize",     &AcPfTimings::t_refactorize,
                      "cuDSS REFACTORIZATION — all subsequent NR iterations (iter > 0) — total")
        .def_readonly("t_solve",     &AcPfTimings::t_solve,
                      "cuDSS SOLVE: dx = J⁻¹·(−F) — total across all NR iterations")
        .def_readonly("t_update_V",  &AcPfTimings::t_update_V,
                      "update_Va_kernel + update_Vm_kernel — total across all NR iterations")
        .def_readonly("t_mismatch",  &AcPfTimings::t_mismatch,
                      "compute the mismatch  ‖F‖∞ -total across all NR iterations")
        // --- D→H (wall-clock only) ---
        .def_readonly("t_copy_v_to_host_ms", &AcPfTimings::t_copy_v_to_host_ms,
                      "Wall-clock: D→H copy of the converged voltage behind get_v() (ms)")
        // --- scalar metadata ---
        .def_readonly("nb_iter",        &AcPfTimings::nb_iter,
                      "Number of Newton-Raphson iterations executed")
        .def_readonly("n_refactorize",  &AcPfTimings::n_refactorize,
                      "Number of REFACTORIZATION calls (nb_iter - 1)")
        .def_readonly("converged", &AcPfTimings::converged,
                      "True if ‖F‖∞ < tol at exit")
        // --- computed property ---
        .def_property_readonly("t_per_iter",
                      [](const AcPfTimings& t) { return t.t_per_iter(); },
                      "Mean TimingEntry per NR iteration "
                      "(sum of all per-phase totals / nb_iter); "
                      "zero entry if nb_iter == 0")
        .def_property_readonly("t_total",
                      [](const AcPfTimings& t) { return t.t_total(); },
                      "Total time (for all iterations). Only the transfer H->D and D->H are "
                      "omitted. This takes into account symbolic factorization (done once) and all the time for all iterations.")
        // --- coarse aggregation (read-only, computed from the fields above) ---
        .def_property_readonly("t_cpu_preprocess_ms",
                      [](const AcPfTimings& t) { return t.t_cpu_preprocess_ms(); },
                      "Alias for t_build_J_ms: all CPU-only preprocessing (ms)")
        .def_property_readonly("t_host_to_device_ms",
                      [](const AcPfTimings& t) { return t.t_host_to_device_ms(); },
                      "t_init_ms - t_build_J_ms - t_context_init_ms: H->D data "
                      "transfers only (the non-overlapping remainder of t_init_ms "
                      "after CPU preprocessing and library/context init) (ms)")
        .def_property_readonly("t_device_to_host_ms",
                      [](const AcPfTimings& t) { return t.t_device_to_host_ms(); },
                      "Alias for t_copy_v_to_host_ms: all D->H data transfers (ms)")
        .def_property_readonly("t_gpu_compute_ms",
                      [](const AcPfTimings& t) { return t.t_gpu_compute_ms(); },
                      "cuDSS analysis + adjoint (Jᵀ) setup + all NR-iteration "
                      "GPU-phase wall time (ms)")
        .def_property_readonly("t_grand_total_ms",
                      [](const AcPfTimings& t) { return t.t_grand_total_ms(); },
                      "Sum of t_cpu_preprocess_ms + t_host_to_device_ms + "
                      "t_gpu_compute_ms + t_device_to_host_ms. Should match an "
                      "external stopwatch wrapped around construction -> get_v().")
        // --- repr ---
        .def("__repr__", [](const AcPfTimings & t) {
            auto pi = t.t_per_iter();
            std::string status = t.converged ? "CONVERGED" : "NOT CONVERGED";
            return std::string("AcPfTimings(")
                + status
                + ", nb_iter="         + std::to_string(t.nb_iter)
                + ", t_init_ms="       + std::to_string(t.t_init_ms)
                + ", t_analyze_ms="    + std::to_string(t.t_analyze_ms)
                + ", t_spmv="         + std::to_string(t.t_spmv.wall_ms)
                + ", t_fill_F="       + std::to_string(t.t_fill_F.wall_ms)
                + ", t_fill_J="       + std::to_string(t.t_fill_J.wall_ms)
                + ", t_first_factorize=" + std::to_string(t.t_first_factorize.wall_ms)
                + ", t_refactorize="    + std::to_string(t.t_refactorize.wall_ms)
                + ", n_refactorize="    + std::to_string(t.n_refactorize)
                + ", t_solve="        + std::to_string(t.t_solve.wall_ms)
                + ", t_update_V="     + std::to_string(t.t_update_V.wall_ms)
                + ", t_per_iter_wall_ms=" + std::to_string(pi.wall_ms)
                + ", t_per_iter_gpu_ms="  + std::to_string(pi.gpu_ms)
                + ")";
        });

    // -----------------------------------------------------------------
    // Run options report (run_options.hpp, docs/dev_notes/run_options.md)
    // -----------------------------------------------------------------
    auto option_record_dict = [](const OptionRecord& r) {
        pybind11::dict d;
        d["name"] = r.name; d["value"] = r.value; d["origin"] = r.origin;
        d["env_name"] = r.env_name; d["applied"] = r.applied; d["note"] = r.note;
        d["overridden"] = r.overridden;
        return d;
    };
    pybind11::class_<OptionRecord>(m, "OptionRecord",
        "One row of a run's options report: the requested value (as text), its origin "
        "('argument' | 'process_default' | 'env_var' | 'default'), the variable it is read from, "
        "what the solver applied ('-': no read-back), a note, and the lower origins it overrode. "
        "Built by gpusim2grid._options after each run; see effective_options() on the facades.")
        .def(pybind11::init<>())
        .def_readwrite("name", &OptionRecord::name)
        .def_readwrite("value", &OptionRecord::value)
        .def_readwrite("origin", &OptionRecord::origin)
        .def_readwrite("env_name", &OptionRecord::env_name)
        .def_readwrite("applied", &OptionRecord::applied)
        .def_readwrite("note", &OptionRecord::note)
        .def_readwrite("overridden", &OptionRecord::overridden)
        .def("to_dict", option_record_dict)
        .def("__repr__", [](const OptionRecord& r) {
            return "OptionRecord(" + r.name + "=" + r.value + ", origin=" + r.origin
                 + ", applied=" + r.applied + ")";
        });

    pybind11::class_<OwnLuConfig>(m, "OwnLuConfig",
        "linear_solver='own_lu's options as the batch solvers take them (own_lu_config.hpp). Filled by "
        "gpusim2grid._options from OwnLuOptions; a field left at -1 (integers, flags) or NaN (doubles) is "
        "'not given' and falls back to its GPUSIM2GRID_* variable.")
        .def(pybind11::init<>())
        .def_readwrite("top", &OwnLuConfig::top)
        .def_readwrite("top_block", &OwnLuConfig::top_block)
        .def_readwrite("top_block_large", &OwnLuConfig::top_block_large)
        .def_readwrite("top_large_until", &OwnLuConfig::top_large_until)
        .def_readwrite("top_fuse_until", &OwnLuConfig::top_fuse_until)
        .def_readwrite("pdl", &OwnLuConfig::pdl)
        .def_readwrite("low_rank", &OwnLuConfig::low_rank)
        .def_readwrite("low_rank_max_rows", &OwnLuConfig::low_rank_max_rows)
        .def_readwrite("low_rank_max_rhs_rows", &OwnLuConfig::low_rank_max_rhs_rows)
        .def_readwrite("low_rank_min_matrices", &OwnLuConfig::low_rank_min_matrices)
        .def_readwrite("low_rank_max_mb", &OwnLuConfig::low_rank_max_mb)
        .def_readwrite("pivot_eps", &OwnLuConfig::pivot_eps)
        .def_readwrite("refine_all", &OwnLuConfig::refine_all)
        .def_readwrite("fuse", &OwnLuConfig::fuse)
        .def_readwrite("plan_cache", &OwnLuConfig::plan_cache)
        .def("__eq__", [](const OwnLuConfig& a, const OwnLuConfig& b) { return a == b; });

    // Diagnostics as data (diagnostics.hpp, docs/dev_notes/run_options.md)
    pybind11::class_<DiagnosticsConfig>(m, "DiagnosticsConfig",
        "The diagnostics a session's next run takes, every field resolved by the Python side "
        "(gpusim2grid.Diagnostics, then process default, then GPUSIM2GRID_* variable, then default). "
        "Part of the driver's configuration: a change builds a new driver.")
        .def(pybind11::init<>())
        .def_readwrite("count_pivots", &DiagnosticsConfig::count_pivots)
        .def_readwrite("profile", &DiagnosticsConfig::profile)
        .def_readwrite("low_rank_check", &DiagnosticsConfig::low_rank_check)
        .def_readwrite("dump_j", &DiagnosticsConfig::dump_j)
        .def_readwrite("dump_j_max", &DiagnosticsConfig::dump_j_max)
        .def("__eq__", [](const DiagnosticsConfig& a, const DiagnosticsConfig& b) { return a == b; });
    pybind11::class_<DiagnosticEntry>(m, "DiagnosticEntry",
        "One value a run measured about itself: who (source, e.g. 'forward/low_rank', 'outer/host'), "
        "what (name), the value in `unit` ('' = a count), and the calls behind a time (count, -1 = n/a).")
        .def(pybind11::init<>())
        .def_readwrite("source", &DiagnosticEntry::source)
        .def_readwrite("name", &DiagnosticEntry::name)
        .def_readwrite("value", &DiagnosticEntry::value)
        .def_readwrite("count", &DiagnosticEntry::count)
        .def_readwrite("unit", &DiagnosticEntry::unit)
        .def("__repr__", [](const DiagnosticEntry& e) {
            return "<DiagnosticEntry " + e.source + " | " + e.name + " = " + std::to_string(e.value)
                + (e.unit.empty() ? "" : " " + e.unit) + ">";
        });

    pybind11::class_<LinearSolverApplied>(m, "LinearSolverApplied",
        "What the forward batch solver of a session's live driver does (valid = False before "
        "the first run): the 'applied' column of the run options report.")
        .def_readonly("valid", &LinearSolverApplied::valid)
        .def_readonly("solver", &LinearSolverApplied::solver)
        .def_readonly("top", &LinearSolverApplied::top)
        .def_readonly("pivot_eps", &LinearSolverApplied::pivot_eps)
        .def_readonly("refine_all", &LinearSolverApplied::refine_all)
        .def_readonly("fuse", &LinearSolverApplied::fuse)
        .def_readonly("plan_cache", &LinearSolverApplied::plan_cache)
        .def_readonly("top_block", &LinearSolverApplied::top_block)
        .def_readonly("top_block_large", &LinearSolverApplied::top_block_large)
        .def_readonly("top_large_until", &LinearSolverApplied::top_large_until)
        .def_readonly("top_fuse_until", &LinearSolverApplied::top_fuse_until)
        .def_readonly("pdl", &LinearSolverApplied::pdl)
        .def_readonly("low_rank_requested", &LinearSolverApplied::low_rank_requested)
        .def_readonly("low_rank_armed", &LinearSolverApplied::low_rank_armed)
        .def_readonly("low_rank_reason", &LinearSolverApplied::low_rank_reason)
        .def_readonly("low_rank_max_rows", &LinearSolverApplied::low_rank_max_rows)
        .def_readonly("low_rank_max_rhs_rows", &LinearSolverApplied::low_rank_max_rhs_rows)
        .def_readonly("low_rank_min_matrices", &LinearSolverApplied::low_rank_min_matrices)
        .def_readonly("low_rank_max_mb", &LinearSolverApplied::low_rank_max_mb)
        .def_readonly("low_rank_factorizations", &LinearSolverApplied::low_rank_factorizations)
        .def_readonly("low_rank_matrices_seen", &LinearSolverApplied::low_rank_matrices_seen)
        .def_readonly("low_rank_matrices_taken", &LinearSolverApplied::low_rank_matrices_taken);

    // -----------------------------------------------------------------
    // BatchTimings — returned by run_contingency_analysis_gpu and
    // run_injection_sweep_gpu.  Exposed under the legacy alias
    // "ContingencyTimings" as well (see m.attr() below) so that existing
    // Python code continues to work unchanged.
    // -----------------------------------------------------------------
    pybind11::class_<BatchTimings>(m, "BatchTimings",
        "Per-phase timing breakdown for a batched run "
        "(``run_contingency_analysis_gpu`` / ``run_injection_sweep_gpu`` and "
        "their session classes). One-time setup fields are wall-clock only; "
        "per-chunk fields are :class:`TimingEntry` totals accumulated over all "
        "chunks and iterations. Also exposed under the legacy alias "
        "``ContingencyTimings``. In addition to the fine-grained per-phase "
        "fields, coarse read-only aggregates (t_cpu_preprocess_ms, "
        "t_host_to_device_ms, t_device_to_host_ms, t_gpu_compute_ms, "
        "t_grand_total_ms) are exposed for a quick CPU/H2D/GPU/D2H breakdown; "
        "t_grand_total_ms should match an external stopwatch wrapped around "
        "solver construction -> first run() -> compute_flows() -> "
        ".to_numpy() calls (see each property's docstring for caveats).")
        // --- one-time setup (wall-clock only) ---
        .def_readonly("t_base_case_ms",  &BatchTimings::t_base_case_ms,
                      "Wall-clock: base-case NR to convergence (AcPfNrState construction) (ms). "
                      "Kept for convenience/backwards-compat; captured once at construction, so "
                      "it still gets reported on subsequent run() calls that reuse the base case. "
                      "See t_base_case_solve_only_ms for the piece used by the grand-total aggregation.")
        .def_readonly("t_preprocess_ms", &BatchTimings::t_preprocess_ms,
                      "Wall-clock: all CPU-only preprocessing -- base-case pvpq sort/build_J "
                      "(folded in) + resolve_indices/build_flat_patches/build_blockdiag "
                      "(contingency) or per-scenario Sbus build (injection) (ms)")
        .def_readonly("t_alloc_ms",      &BatchTimings::t_alloc_ms,
                      "Wall-clock: H->D data transfers + device buffer allocation -- base-case "
                      "upload (folded in) + block-diagonal structure upload + chunk-sized "
                      "working buffers (ms)")
        .def_readonly("t_analysis_ms",   &BatchTimings::t_analysis_ms,
                      "Wall-clock: cuDSS ANALYSIS + policy init only (uniform-batch "
                      "context) -- NOT the cuDSS context creation (see "
                      "t_context_init_ms) and NOT source-specific setup (see "
                      "t_source_init_ms) (ms)")
        .def_readonly("t_context_init_ms", &BatchTimings::t_context_init_ms,
                      "Wall-clock: one-time CUDA/cuSPARSE/cuDSS library + context init "
                      "-- the base case's handle/descriptor creation plus the batch "
                      "solver's cuDSS context creation. On the FIRST session in a "
                      "process this is where CUDA-context creation and the "
                      "cuSPARSE/cuDSS dlopen + PTX-JIT land: tens of ms that scale with "
                      "nothing and drop to ~0 for every later session in the same "
                      "process. Its own grand-total bucket, deliberately NOT part of "
                      "t_gpu_compute_ms -- it is process warm-up, not work done for "
                      "this batch. Call gpusim2grid.warmup() before timing to move it "
                      "out of the measured region entirely (ms)")
        .def_readonly("t_source_init_ms", &BatchTimings::t_source_init_ms,
                      "Wall-clock: source-specific one-time GPU setup -- flat-patch/mask H->D "
                      "upload (contingency) or Sbus_all H->D upload + one-time Ybus D->D tiling "
                      "(injection) (ms)")
        .def_readonly("t_branch_data_upload_ms", &BatchTimings::t_branch_data_upload_ms,
                      "Wall-clock: H->D upload of branch admittances (set_branch_data(), "
                      "called from compute_flows()) (ms)")
        .def_readonly("t_violation_setup_ms", &BatchTimings::t_violation_setup_ms,
                      "Wall-clock: H->D upload of bus/branch limit arrays + device buffer "
                      "allocation (set_violation_limits()); zero unless "
                      "compute_limit_violations is enabled (ms)")
        .def_readonly("t_physical_setup_ms", &BatchTimings::t_physical_setup_ms,
                      "Wall-clock: H->D upload of the reactive-capability plan + device buffer "
                      "allocation + the base-case (\"n\") physical checks; zero unless "
                      "compute_physical_violations is enabled (ms)")
        .def_readonly("t_base_case_solve_only_ms", &BatchTimings::t_base_case_solve_only_ms,
                      "Wall-clock: non-overlapping remainder of t_base_case_ms -- cuDSS analyze "
                      "+ NR iterations (or the presolved_v validation step) only, excluding the "
                      "build_J/upload share already folded into t_preprocess_ms/t_alloc_ms and "
                      "the context-init share split into t_context_init_ms. Under "
                      "init_from_n_powerflow=True with lightsim2grid ground truth there is no "
                      "solve and no cuDSS context at all, so this is ~0.2 ms (ms)")
        .def_readonly("t_ground_truth_check_ms", &BatchTimings::t_ground_truth_check_ms,
                      "Wall-clock: LSGrid::check_solution() precondition, measured BEFORE "
                      "this session existed (inside extract_ledger_data(), ls2g_bridge.cpp), "
                      "but folded into t_cpu_preprocess_ms()/t_grand_total_ms() as CPU "
                      "preprocessing within the same caller-facing construction call. Zero "
                      "without a ledger or presolved_v (ms)")
        .def_readonly("t_copy_flows_to_host_ms", &BatchTimings::t_copy_flows_to_host_ms,
                      "Wall-clock: D→H download of or_amps / ex_amps flow results (ms)")
        .def_readonly("t_copy_V_to_host_ms", &BatchTimings::t_copy_V_to_host_ms,
                      "Wall-clock: D→H download behind get_V_results() / V_results.to_numpy() (ms)")
        .def_readonly("t_copy_residuals_to_host_ms", &BatchTimings::t_copy_residuals_to_host_ms,
                      "Wall-clock: D→H download behind get_residuals() / residuals.to_numpy() (ms)")
        .def_readonly("t_copy_violations_to_host_ms", &BatchTimings::t_copy_violations_to_host_ms,
                      "Wall-clock: D→H download behind the 10 get_violation_*() accessors "
                      "-- accumulated across however many are called; zero unless "
                      "compute_limit_violations is enabled and at least one has been called (ms)")
        // --- per-chunk accumulated totals (TimingEntry: gpu_ms + wall_ms) ---
        .def_readonly("t_tile_V",      &BatchTimings::t_tile_V,
                      "D→D tiling of d_V_base into d_V_batch — total across all chunks")
        .def_readonly("t_tile_Ybus",   &BatchTimings::t_tile_Ybus,
                      "D→D tiling of base Ybus values into d_Ybus_values_batch — total across all chunks")
        .def_readonly("t_patch_Ybus",  &BatchTimings::t_patch_Ybus,
                      "apply_contingencies_kernel: subtract Ybus deltas — total across all chunks")
        .def_readonly("t_tile_Sbus",   &BatchTimings::t_tile_Sbus,
                      "Injection sweep only: D→D Sbus row-slice copy + phantom-pad — total "
                      "across all chunks (stays zero for contingency analysis)")
        .def_readonly("t_spmv",        &BatchTimings::t_spmv,
                      "cuSPARSE block-diagonal SpMV: Ibus_batch = Ybus_batch·V_batch — total")
        .def_readonly("t_fill_F",      &BatchTimings::t_fill_F,
                      "fill_FP_kernel + fill_FQ_kernel — total across all chunks × nb_iter")
        .def_readonly("t_fill_J",      &BatchTimings::t_fill_J,
                      "fill_J_kernel — total across all chunks × nb_iter")
        .def_readonly("t_first_factorize", &BatchTimings::t_first_factorize,
                      "cuDSS FACTORIZATION — single call at chunk 0, iter 0")
        .def_readonly("t_refactorize",     &BatchTimings::t_refactorize,
                      "cuDSS REFACTORIZATION — all subsequent calls (n_chunks × nb_iter − 1) — total")
        .def_readonly("t_solve",       &BatchTimings::t_solve,
                      "cuDSS SOLVE — total across all chunks × nb_iter")
        .def_readonly("t_update_V",    &BatchTimings::t_update_V,
                      "step scaling + update_Va_kernel + update_Vm_kernel — total across all chunks × nb_iter")
        .def_readonly("t_residual",    &BatchTimings::t_residual,
                      "Post-loop SpMV + fill_F + compute_residuals_kernel — total across all chunks")
        .def_readonly("t_store_V",     &BatchTimings::t_store_V,
                      "D→D copy d_V_batch → d_V_results (+ handle_disconnected_grid's "
                      "NaN mask) — total across all chunks")
        .def_readonly("t_violation_check", &BatchTimings::t_violation_check,
                      "check_limit_violations_kernel — total across all chunks; zero "
                      "unless compute_limit_violations is enabled")
        .def_readonly("t_bus_q_check", &BatchTimings::t_bus_q_check,
                      "check_bus_q_violations_kernel (the reactive part of compute_physical_"
                      "violations) — total across all chunks; zero unless enabled")
        .def_readonly("t_hvdc_p_check", &BatchTimings::t_hvdc_p_check,
                      "check_hvdc_p_violations_kernel (the hvdc part of compute_physical_"
                      "violations) — total across all chunks; zero unless enabled")
        .def_readonly("t_gen_p_check", &BatchTimings::t_gen_p_check,
                      "check_gen_p_violations_kernel (the generator / storage part of "
                      "compute_physical_violations) — total across all chunks; zero unless enabled")
        .def_readonly("t_gen_pv_release_check", &BatchTimings::t_gen_pv_release_check,
                      "check_gen_pv_release_violations_kernel (the PQ -> PV release part of "
                      "compute_physical_violations) — total across all chunks; zero unless enabled")
        .def_readonly("t_flow_computation", &BatchTimings::t_flow_computation,
                      "compute_branch_flows_kernel — total across all chunks (0 if no branch data)")
        .def_readonly("t_schedule", &BatchTimings::t_schedule,
                      "Continuous scheduling only: the scheduler's per-round host work (D->H of "
                      "the slots' residuals, decisions, H->D of the eviction map / load list), wall")
        .def_readonly("t_sched_res_sync", &BatchTimings::t_sched_res_sync,
                      "Part of t_schedule: the D->H of the slots' residuals and its sync, wall")
        .def_readonly("t_oc_gather", &BatchTimings::t_oc_gather,
                      "Part of t_schedule, outer loops: gather of the converged leaving slots "
                      "(kernels, D->H, sync), wall")
        .def_readonly("t_oc_decide", &BatchTimings::t_oc_decide,
                      "Part of t_schedule, outer loops: the host model's decisions (on_solved), wall")
        .def_readonly("t_oc_controls", &BatchTimings::t_oc_controls,
                      "Outer loops: upload of the re-entering / loaded slots' controls, wall")
        .def_readonly("t_oc_load", &BatchTimings::t_oc_load,
                      "Outer loops: the host model's setup of the run and of each (re)loaded slot "
                      "(begin, load), wall")
        .def_readonly("t_tail_compact", &BatchTimings::t_tail_compact,
                      "Continuous scheduling, the tail: moves of the live rows into the first "
                      "slots and the set-up of the prefix SpMV / small cuDSS handle, wall")
        .def_readonly("t_driver_solve_wall_ms", &BatchTimings::t_driver_solve_wall_ms,
                      "Wall clock of the batch driver's whole solve() (ms); not in any total")
        .def_readonly("t_session_run_wall_ms", &BatchTimings::t_session_run_wall_ms,
                      "Wall clock of the session's whole run() (ms), solve() included; not in any total")
        .def_readonly("t_main_phase_wall_ms", &BatchTimings::t_main_phase_wall_ms,
                      "Continuous scheduling: wall clock (ms) of the rounds on all the slots, from the "
                      "initial load to the tail's first compaction; not in any total")
        .def_readonly("t_tail_phase_wall_ms", &BatchTimings::t_tail_phase_wall_ms,
                      "Continuous scheduling: wall clock (ms) of the tail, from its first compaction to "
                      "the end of the rounds (0 without a tail); not in any total")
        .def_readonly("scheduling", &BatchTimings::scheduling,
                      "BatchScheduling of the run: 0 = chunked, 1 = continuous")
        .def_readonly("nb_iter_per_round", &BatchTimings::nb_iter_per_round,
                      "Continuous scheduling: Newton iterations between two convergence checks (k)")
        .def_readonly("n_rounds", &BatchTimings::n_rounds,
                      "Continuous scheduling: rounds of nb_iter_per_round iterations run")
        .def_readonly("occupancy", &BatchTimings::occupancy,
                      "Continuous scheduling: useful row-iterations / slot-iterations run (all S slots "
                      "per round, the compacted ones in the tail)")
        .def_readonly("n_tail_rounds", &BatchTimings::n_tail_rounds,
                      "Continuous scheduling: rounds run on the compacted live rows (the tail: "
                      "cudss_tail / own_lu_tail)")
        .def_readonly("n_main_row_rounds", &BatchTimings::n_main_row_rounds,
                      "Continuous scheduling: live rows summed over the rounds before the tail")
        .def_property_readonly("round_records", [](const BatchTimings& t) {
            auto col = [&](auto m) {
                pybind11::list l;
                for (const RoundRecord& r : t.round_records) l.append(r.*m);
                return l;
            };
            pybind11::dict d;
            d["n_cur"] = col(&RoundRecord::n_cur);
            d["n_live"] = col(&RoundRecord::n_live);
            d["n_leave"] = col(&RoundRecord::n_leave);
            d["n_resolve"] = col(&RoundRecord::n_resolve);
            d["n_load_real"] = col(&RoundRecord::n_load_real);
            d["n_load_base"] = col(&RoundRecord::n_load_base);
            d["n_moves"] = col(&RoundRecord::n_moves);
            d["t_round_ms"] = col(&RoundRecord::t_round_ms);
            d["t_newton_wall_ms"] = col(&RoundRecord::t_newton_wall_ms);
            d["t_newton_gpu_ms"] = col(&RoundRecord::t_newton_gpu_ms);
            d["t_residual_ms"] = col(&RoundRecord::t_residual_ms);
            d["t_res_sync_ms"] = col(&RoundRecord::t_res_sync_ms);
            d["t_gather_ms"] = col(&RoundRecord::t_gather_ms);
            d["t_decide_ms"] = col(&RoundRecord::t_decide_ms);
            d["t_load_ms"] = col(&RoundRecord::t_load_ms);
            d["t_controls_ms"] = col(&RoundRecord::t_controls_ms);
            d["t_compact_ms"] = col(&RoundRecord::t_compact_ms);
            return d;
        }, "continuous: one list per field, one entry per round (the first includes the initial load)")
        .def_readonly("t_sess_ref_ms", &BatchTimings::t_sess_ref_ms)
        .def_readonly("t_sess_source_ms", &BatchTimings::t_sess_source_ms)
        .def_readonly("t_sess_prepass_ms", &BatchTimings::t_sess_prepass_ms)
        .def_readonly("t_sess_driver_ctor_ms", &BatchTimings::t_sess_driver_ctor_ms)
        .def_readonly("t_sess_overrides_ms", &BatchTimings::t_sess_overrides_ms)
        .def_readonly("t_sess_after_ms", &BatchTimings::t_sess_after_ms)
        .def_readonly("n_base_loads", &BatchTimings::n_base_loads,
                      "continuous: base-case loads of freed slots once the queue is empty")
        .def_readonly("n_base_loads_skipped", &BatchTimings::n_base_loads_skipped,
                      "continuous: base-case loads the tail made unnecessary (slot overwritten or out of the rounds)")
        .def_readonly("n_oc_host_loads", &BatchTimings::n_oc_host_loads,
                      "outer loops: rows whose loops' state the host model set up (backend HOST: every load; "
                      "DEVICE: those not copied from a template on the device)")
        .def_readonly("n_tail_row_rounds", &BatchTimings::n_tail_row_rounds,
                      "Continuous scheduling: live rows summed over the rounds of the tail")
        .def_readonly("n_slot_moves", &BatchTimings::n_slot_moves,
                      "Continuous scheduling: rows moved to another slot by the tail compaction")
        // --- metadata ---
        .def_readonly("n_contingencies", &BatchTimings::n_contingencies,
                      "Total number of contingencies")
        .def_readonly("n_chunks",        &BatchTimings::n_chunks,
                      "Number of chunks: ceil(n_contingencies / chunk_size)")
        .def_readonly("chunk_size",      &BatchTimings::chunk_size,
                      "Maximum contingencies per chunk (batch_size parameter)")
        .def_readonly("nb_iter",         &BatchTimings::nb_iter,
                      "Fixed NR iterations per chunk (no convergence check mid-loop)")
        .def_readonly("n_refactorize",   &BatchTimings::n_refactorize,
                      "Number of REFACTORIZATION calls (n_chunks × nb_iter − 1)")
        // --- batched adjoint (ScenarioSweepSession only; cumulative per driver life) ---
        .def_readonly("t_adjoint_build_ms", &BatchTimings::t_adjoint_build_ms,
                      "Wall-clock: transposed-Jacobian skeleton + position map + buffers + "
                      "cuDSS ANALYSIS of J^T -- paid by the FIRST backward only (ms)")
        .def_readonly("t_adjoint_first_factorize", &BatchTimings::t_adjoint_first_factorize,
                      "cuDSS FACTORIZATION of J^T -- first backward only")
        .def_readonly("t_adjoint_refactorize", &BatchTimings::t_adjoint_refactorize,
                      "cuDSS REFACTORIZATION of J^T -- every later backward after a new run() -- total")
        .def_readonly("t_adjoint_solve", &BatchTimings::t_adjoint_solve,
                      "cuDSS SOLVE with J^T -- every backward -- total")
        .def_readonly("t_adjoint_rebuild_J", &BatchTimings::t_adjoint_rebuild_J,
                      "Continuous scheduling: reload of the rows into the slots + J at their "
                      "converged V (no row's J is kept by the run) -- every backward -- total")
        .def_readonly("adjoint_n_analysis", &BatchTimings::adjoint_n_analysis,
                      "Number of J^T ANALYSIS calls over the driver's life (0 or 1)")
        .def_readonly("adjoint_n_factorize", &BatchTimings::adjoint_n_factorize,
                      "Number of J^T FACTORIZATION calls over the driver's life (0 or 1)")
        .def_readonly("adjoint_n_refactorize", &BatchTimings::adjoint_n_refactorize,
                      "Number of J^T REFACTORIZATION calls over the driver's life")
        .def_readonly("adjoint_n_solve", &BatchTimings::adjoint_n_solve,
                      "Number of J^T SOLVE calls over the driver's life")
        .def_readonly("cudss_user_perm_honoured", &BatchTimings::cudss_user_perm_honoured,
                      "Prototype: 1 if cuDSS's reordering equals the user permutation "
                      "(reordering_alg='ls2g_constrained'), 0 if not, -1 without one")
        .def_readonly("options", &BatchTimings::options,
                      "list[OptionRecord]: the run's options report (empty when the run did not "
                      "go through a facade or engine). See effective_options() on the facades.")
        .def_readonly("options_warnings", &BatchTimings::options_warnings,
                      "list[str]: the warnings of the run's options report (unknown or ineffective "
                      "GPUSIM2GRID_* variables, ...).")
        .def_readonly("diagnostics", &BatchTimings::diagnostics,
                      "list[DiagnosticEntry]: what the run measured about itself (the batch solvers' "
                      "structure and counters, the low-rank path's, the outer-loop models' profile...). "
                      "See diagnostic_data() on the facades.")
        .def_readonly("cudss_npivots_total", &BatchTimings::cudss_npivots_total,
                      "Prototype: CUDSS_DATA_NPIVOTS summed over the forward factorizations "
                      "(GPUSIM2GRID_COUNT_PIVOTS set; -1 otherwise)")
        .def_readonly("cudss_npivots_max", &BatchTimings::cudss_npivots_max,
                      "Prototype: the largest CUDSS_DATA_NPIVOTS of one factorization (-1 if not counted)")
        .def_readonly("cudss_npivots_reads", &BatchTimings::cudss_npivots_reads,
                      "Prototype: factorizations whose CUDSS_DATA_NPIVOTS was read")
        .def_readonly("cudss_lu_nnz", &BatchTimings::cudss_lu_nnz,
                      "cuDSS CUDSS_DATA_LU_NNZ after the forward solver's last ANALYSIS "
                      "(non-zeros of the L+U factors of ONE system, i.e. the fill-in; -1 = not "
                      "reported). The cudss_mem_* estimates cover the whole chunk.")
        .def_readonly("cudss_mem_device_permanent_bytes", &BatchTimings::cudss_mem_device_permanent_bytes,
                      "cuDSS CUDSS_DATA_MEMORY_ESTIMATES[0]: permanent device memory (bytes)")
        .def_readonly("cudss_mem_device_peak_bytes", &BatchTimings::cudss_mem_device_peak_bytes,
                      "cuDSS CUDSS_DATA_MEMORY_ESTIMATES[1]: peak device memory (bytes)")
        .def_readonly("cudss_mem_host_permanent_bytes", &BatchTimings::cudss_mem_host_permanent_bytes,
                      "cuDSS CUDSS_DATA_MEMORY_ESTIMATES[2]: permanent host memory (bytes)")
        .def_readonly("cudss_mem_host_peak_bytes", &BatchTimings::cudss_mem_host_peak_bytes,
                      "cuDSS CUDSS_DATA_MEMORY_ESTIMATES[3]: peak host memory (bytes)")
        .def_readonly("n_disconnected",  &BatchTimings::n_disconnected,
                      "Contingencies skipped because they would disconnect the Ybus graph; "
                      "their residuals are set to NaN in the output. With "
                      "handle_disconnected_grid enabled this counts only the splits that "
                      "strand the angle reference or a controller bus (the rest are solved "
                      "on their largest connected component, not skipped).")
        // --- computed properties ---
        .def_property_readonly("t_chunks_total_wall_ms",
                      [](const BatchTimings& t) { return t.t_chunks_total_wall_ms(); },
                      "Total wall-clock time for all chunk work (excludes one-time setup) (ms)")
        .def_property_readonly("t_per_contingency_ms",
                      [](const BatchTimings& t) { return t.t_per_contingency_ms(); },
                      "Mean wall-clock time per contingency across all chunks (ms)")
        // --- coarse aggregation (read-only, computed from the fields above) ---
        .def_property_readonly("t_cpu_preprocess_ms",
                      [](const BatchTimings& t) { return t.t_cpu_preprocess_ms(); },
                      "Alias for t_preprocess_ms: all CPU-only preprocessing (ms)")
        .def_property_readonly("t_host_to_device_ms",
                      [](const BatchTimings& t) { return t.t_host_to_device_ms(); },
                      "t_alloc_ms + t_source_init_ms + t_branch_data_upload_ms + "
                      "t_violation_setup_ms. Approximate: t_source_init_ms includes a D->D "
                      "Ybus tile for the injection sweep (not host-touching), bundled here "
                      "as one-time setup rather than GPU compute (ms)")
        .def_property_readonly("t_device_to_host_ms",
                      [](const BatchTimings& t) { return t.t_device_to_host_ms(); },
                      "t_copy_flows_to_host_ms + t_copy_V_to_host_ms + "
                      "t_copy_residuals_to_host_ms + t_copy_violations_to_host_ms -- exact, "
                      "pure D->H (ms)")
        .def_property_readonly("t_gpu_compute_ms",
                      [](const BatchTimings& t) { return t.t_gpu_compute_ms(); },
                      "t_base_case_solve_only_ms + t_analysis_ms + t_chunks_total_wall_ms. "
                      "Excludes t_context_init_ms (one-time process warm-up) (ms)")
        .def_property_readonly("t_grand_total_ms",
                      [](const BatchTimings& t) { return t.t_grand_total_ms(); },
                      "Sum of t_cpu_preprocess_ms + t_host_to_device_ms + t_context_init_ms + "
                      "t_gpu_compute_ms + t_device_to_host_ms. Should match an external "
                      "stopwatch wrapped around "
                      "construction -> first run() -> compute_flows() -> .to_numpy() calls. "
                      "Caveat: t_base_case_solve_only_ms (like t_base_case_ms) is captured once "
                      "at construction -- a second run() reusing the same base case will still "
                      "report it, overstating that call's true incremental wall time by roughly "
                      "that amount.")
        // --- to_dict: nested dict view of the coarse buckets and what they're made of ---
        .def("to_dict", [option_record_dict](const BatchTimings& t) {
            namespace py = pybind11;

            auto entry_dict = [](const TimingEntry& e) {
                py::dict d;
                d["wall_ms"] = e.wall_ms;
                d["gpu_ms"]  = e.gpu_ms;
                return d;
            };

            py::dict cpu_preproc;
            cpu_preproc["total"]                    = t.t_cpu_preprocess_ms();
            cpu_preproc["preprocess_ms"]             = t.t_preprocess_ms;
            cpu_preproc["ground_truth_check_ms"]     = t.t_ground_truth_check_ms;

            py::dict h2d;
            h2d["total"]                 = t.t_host_to_device_ms();
            h2d["alloc_ms"]               = t.t_alloc_ms;
            h2d["source_init_ms"]         = t.t_source_init_ms;
            h2d["branch_data_upload_ms"]  = t.t_branch_data_upload_ms;
            h2d["violation_setup_ms"]     = t.t_violation_setup_ms;
            h2d["physical_setup_ms"]      = t.t_physical_setup_ms;

            // One-time CUDA/cuSPARSE/cuDSS warm-up, kept out of gpu_compute on
            // purpose -- see BatchTimings::t_context_init_ms.
            py::dict context_init;
            context_init["total"] = t.t_context_init_ms;

            py::dict gpu_compute;
            gpu_compute["total"]                    = t.t_gpu_compute_ms();
            gpu_compute["base_case_solve_only_ms"]  = t.t_base_case_solve_only_ms;
            gpu_compute["analysis_ms"]              = t.t_analysis_ms;
            gpu_compute["tile_V"]            = entry_dict(t.t_tile_V);
            gpu_compute["tile_Ybus"]         = entry_dict(t.t_tile_Ybus);
            gpu_compute["patch_Ybus"]        = entry_dict(t.t_patch_Ybus);
            gpu_compute["tile_Sbus"]         = entry_dict(t.t_tile_Sbus);
            gpu_compute["spmv"]              = entry_dict(t.t_spmv);
            gpu_compute["fill_F"]            = entry_dict(t.t_fill_F);
            gpu_compute["fill_J"]            = entry_dict(t.t_fill_J);
            gpu_compute["first_factorize"]   = entry_dict(t.t_first_factorize);
            gpu_compute["refactorize"]       = entry_dict(t.t_refactorize);
            gpu_compute["solve"]             = entry_dict(t.t_solve);
            gpu_compute["update_V"]          = entry_dict(t.t_update_V);
            gpu_compute["residual"]          = entry_dict(t.t_residual);
            gpu_compute["store_V"]           = entry_dict(t.t_store_V);
            gpu_compute["violation_check"]   = entry_dict(t.t_violation_check);
            gpu_compute["bus_q_check"]       = entry_dict(t.t_bus_q_check);
            gpu_compute["hvdc_p_check"]      = entry_dict(t.t_hvdc_p_check);
            gpu_compute["gen_p_check"]       = entry_dict(t.t_gen_p_check);
            gpu_compute["gen_pv_release_check"] = entry_dict(t.t_gen_pv_release_check);
            gpu_compute["flow_computation"]  = entry_dict(t.t_flow_computation);
            gpu_compute["schedule"]          = entry_dict(t.t_schedule);
            gpu_compute["sched_res_sync"]    = entry_dict(t.t_sched_res_sync);
            gpu_compute["oc_gather"]         = entry_dict(t.t_oc_gather);
            gpu_compute["oc_decide"]         = entry_dict(t.t_oc_decide);
            gpu_compute["oc_controls"]       = entry_dict(t.t_oc_controls);
            gpu_compute["oc_load"]           = entry_dict(t.t_oc_load);
            gpu_compute["tail_compact"]      = entry_dict(t.t_tail_compact);

            py::dict d2h;
            d2h["total"]                      = t.t_device_to_host_ms();
            d2h["copy_flows_to_host_ms"]      = t.t_copy_flows_to_host_ms;
            d2h["copy_V_to_host_ms"]          = t.t_copy_V_to_host_ms;
            d2h["copy_residuals_to_host_ms"]  = t.t_copy_residuals_to_host_ms;
            d2h["copy_violations_to_host_ms"] = t.t_copy_violations_to_host_ms;

            // Batched adjoint (differentiable path): cumulative over the driver's
            // life, separate from run() -- NOT part of 'total'.
            py::dict adjoint;
            adjoint["build_ms"]        = t.t_adjoint_build_ms;
            adjoint["first_factorize"] = entry_dict(t.t_adjoint_first_factorize);
            adjoint["refactorize"]     = entry_dict(t.t_adjoint_refactorize);
            adjoint["solve"]           = entry_dict(t.t_adjoint_solve);
            adjoint["rebuild_J"]       = entry_dict(t.t_adjoint_rebuild_J);
            adjoint["n_analysis"]      = t.adjoint_n_analysis;
            adjoint["n_factorize"]     = t.adjoint_n_factorize;
            adjoint["n_refactorize"]   = t.adjoint_n_refactorize;
            adjoint["n_solve"]         = t.adjoint_n_solve;

            py::dict result;
            result["total"]        = t.t_grand_total_ms();
            result["cpu_preproc"]  = cpu_preproc;
            result["h2d"]          = h2d;
            result["context_init"] = context_init;
            result["gpu_compute"]  = gpu_compute;
            result["d2h"]          = d2h;
            result["adjoint"]      = adjoint;
            // whole-call wall clocks, outside every bucket above
            py::dict wall;
            wall["driver_solve_ms"] = t.t_driver_solve_wall_ms;
            wall["session_run_ms"]  = t.t_session_run_wall_ms;
            wall["session_ref_ms"] = t.t_sess_ref_ms;
            wall["session_source_ms"] = t.t_sess_source_ms;
            wall["session_prepass_ms"] = t.t_sess_prepass_ms;
            wall["session_driver_ctor_ms"] = t.t_sess_driver_ctor_ms;
            wall["session_overrides_ms"] = t.t_sess_overrides_ms;
            wall["session_after_ms"] = t.t_sess_after_ms;
            wall["main_phase_ms"]   = t.t_main_phase_wall_ms;
            wall["tail_phase_ms"]   = t.t_tail_phase_wall_ms;
            result["wall"]         = wall;
            py::list options;
            for (const OptionRecord& r : t.options) options.append(option_record_dict(r));
            result["options"]      = options;
            result["options_warnings"] = t.options_warnings;
            py::list diagnostics;
            for (const DiagnosticEntry& e : t.diagnostics) {
                py::dict d;
                d["source"] = e.source; d["name"] = e.name; d["value"] = e.value;
                d["count"] = e.count; d["unit"] = e.unit;
                diagnostics.append(d);
            }
            result["diagnostics"]  = diagnostics;
            return result;
        }, "Nested dict view of the coarse timing buckets: "
           "{'total': ms, 'cpu_preproc': {'total': ms, ...}, 'h2d': {'total': ms, ...}, "
           "'context_init': {'total': ms}, 'gpu_compute': {'total': ms, ...}, "
           "'d2h': {'total': ms, ...}}. Each bucket's "
           "'total' matches its t_*_ms coarse property; the remaining keys are the "
           "fine-grained fields it's composed of. Fine fields that are TimingEntry in C++ "
           "(the per-chunk fields under 'gpu_compute') become nested "
           "{'wall_ms': ms, 'gpu_ms': ms} dicts; plain-double fields stay scalars.")
        // --- repr ---
        .def("__repr__", [](const BatchTimings& t) {
            return std::string("BatchTimings(")
                + "n_contingencies=" + std::to_string(t.n_contingencies)
                + ", n_chunks="      + std::to_string(t.n_chunks)
                + ", chunk_size="    + std::to_string(t.chunk_size)
                + ", nb_iter="       + std::to_string(t.nb_iter)
                + ", t_base_case_ms="  + std::to_string(t.t_base_case_ms)
                + ", t_analysis_ms="   + std::to_string(t.t_analysis_ms)
                + ", t_spmv_wall="     + std::to_string(t.t_spmv.wall_ms)
                + ", t_fill_F_wall="   + std::to_string(t.t_fill_F.wall_ms)
                + ", t_fill_J_wall="   + std::to_string(t.t_fill_J.wall_ms)
                + ", t_first_factorize_wall=" + std::to_string(t.t_first_factorize.wall_ms)
                + ", t_refactorize_wall="     + std::to_string(t.t_refactorize.wall_ms)
                + ", n_refactorize="          + std::to_string(t.n_refactorize)
                + ", t_solve_wall="    + std::to_string(t.t_solve.wall_ms)
                + ", t_update_V_wall=" + std::to_string(t.t_update_V.wall_ms)
                + ", t_residual_wall=" + std::to_string(t.t_residual.wall_ms)
                + ", t_per_contingency_ms=" + std::to_string(t.t_per_contingency_ms())
                + ")";
        });

    // Legacy Python alias — existing user code referencing
    // gpusim2grid._gpusim2grid.ContingencyTimings continues to work.
    m.attr("ContingencyTimings") = m.attr("BatchTimings");

  // -----------------------------------------------------------------
  // Functions
  // -----------------------------------------------------------------
  m.def("acpf_nr_gpu", acpf_nr_gpu,
        pybind11::call_guard<pybind11::gil_scoped_release>(),
        pybind11::arg("out"),
        pybind11::arg("ac_Ybus"),
        pybind11::arg("V"),
        pybind11::arg("Sbus"),
        pybind11::arg("slack_ids"),
        pybind11::arg("slack_weights"),
        pybind11::arg("pv"),
        pybind11::arg("pq"),
        pybind11::arg("max_iter"),
        pybind11::arg("tol"),
        pybind11::arg("nb_solve"),
        pybind11::arg("device") = -1,
        "Run the Newton-Raphson AC power-flow on the GPU.\n\n"
        "Returns an AcPfTimings struct with per-phase timing breakdowns\n"
        "and convergence status. The solution vector `out` is written\n"
        "in-place (resized to n_bus if needed).\n\n"
        "device: CUDA device ordinal (-1 = current device).");

  // -----------------------------------------------------------------
  // ReorderingAlg enum — selects CUDSS_CONFIG_REORDERING_ALG ahead of
  // CUDSS_PHASE_ANALYSIS. Registered BEFORE any binding that uses it as a
  // default argument (e.g. AcPfNrSession's reordering_alg kwarg just below),
  // same rationale as ContingencySolverType further down.
  // -----------------------------------------------------------------
  // LinearSolver -- who factorizes / solves the batch Jacobians (linear_solver.hpp);
  // registered before any binding that takes it as a default argument.
  pybind11::enum_<LinearSolver>(m, "LinearSolver")
      .value("Cudss", LinearSolver::Cudss, "cuDSS's uniform batch.")
      .value("OwnLu", LinearSolver::OwnLu,
             "The batched LU of our own: static diagonal pivots along an order chosen on the "
             "host (lightsim2grid's constrained order, AMD, ...), no cuDSS call.");

  pybind11::enum_<ReorderingAlg>(m, "ReorderingAlg")
      .value("Default", ReorderingAlg::Default,
             "cuDSS's own default reordering heuristic.")
      .value("BtfColamd", ReorderingAlg::BtfColamd,
             "Block Triangular Form + COLAMD.")
      .value("Colamd", ReorderingAlg::Colamd,
             "Column Approximate Minimum Degree.")
      .value("Amd", ReorderingAlg::Amd,
             "Approximate Minimum Degree.")
      .value("NestedDissection", ReorderingAlg::NestedDissection,
             "Nested dissection.")
      .value("NoReordering", ReorderingAlg::None,
             "Natural (identity) ordering — no reordering applied.")
      .value("Ls2gConstrained", ReorderingAlg::Ls2gConstrained,
             "Prototype: lightsim2grid's constrained order of the batch Jacobian "
             "(the grid's fill-reducing order, AMD or MinFill, post-moved by its "
             "OrderingConstraints), given to cuDSS as "
             "CUDSS_DATA_USER_PERM. Needs a lightsim2grid grid (bridge).")
      .value("Ls2gConstrainedNd", ReorderingAlg::Ls2gConstrainedNd,
             "Prototype: cuDSS's own (nested dissection) order of the batch Jacobian, "
             "post-moved by the grid's OrderingConstraints, given to cuDSS as "
             "CUDSS_DATA_USER_PERM. Needs a lightsim2grid grid.")
      .value("Ls2gConstrainedMinFill", ReorderingAlg::Ls2gConstrainedMinFill,
             "Prototype: lightsim2grid's constrained order started from its minimum-fill "
             "order (FillReducingOrdering.MinFill) whatever the grid's own setting; "
             "Ls2gConstrained follows the grid's. Needs a lightsim2grid grid (bridge).");

  // -----------------------------------------------------------------
  // MatchingAlg enum — selects CUDSS_CONFIG_MATCHING_ALG ahead of
  // CUDSS_PHASE_ANALYSIS. Registered BEFORE any binding that uses it as a
  // default argument (e.g. AcPfNrSession's matching_alg kwarg just below),
  // same rationale as ReorderingAlg above.
  // -----------------------------------------------------------------
  pybind11::enum_<MatchingAlg>(m, "MatchingAlg")
      .value("NoMatching", MatchingAlg::None,
             "Matching disabled (cuDSS's own default).")
      .value("MaxDiagCount", MatchingAlg::MaxDiagCount,
             "Maximize the number of nonzero diagonal entries.")
      .value("MaxMinDiag", MatchingAlg::MaxMinDiag,
             "Maximize the smallest diagonal entry.")
      .value("MaxMinDiagAlt", MatchingAlg::MaxMinDiagAlt,
             "Alternative algorithm maximizing the smallest diagonal entry.")
      .value("MaxDiagSum", MatchingAlg::MaxDiagSum,
             "Maximize the sum of the diagonal entries.")
      .value("MaxDiagProduct", MatchingAlg::MaxDiagProduct,
             "Maximize the product of the diagonal entries.")
      .value("Auto", MatchingAlg::Auto,
             "cuDSS selects the matching algorithm to apply.");

  // -----------------------------------------------------------------
  // PivotEpsilonAlg enum — selects CUDSS_CONFIG_PIVOT_EPSILON_ALG ahead of
  // CUDSS_PHASE_ANALYSIS. Registered BEFORE any binding that uses it as a
  // default argument (e.g. AcPfNrSession's pivot_epsilon_alg kwarg just
  // below), same rationale as ReorderingAlg/MatchingAlg above.
  // -----------------------------------------------------------------
  pybind11::enum_<PivotEpsilonAlg>(m, "PivotEpsilonAlg")
      .value("Default", PivotEpsilonAlg::Default,
             "cuDSS's own default pivot-epsilon algorithm.")
      .value("Scaled", PivotEpsilonAlg::Scaled,
             "Pivot epsilon scaled relative to the matrix/column norm.")
      .value("Static", PivotEpsilonAlg::Static,
             "Static (fixed) pivot epsilon.");

  // -----------------------------------------------------------------
  // AcPfNrSession — stateful single-system NR solver.
  // Keeps the voltage vector on device so it can be exported via DLPack
  // without a host copy.  Use v_dlpack() for zero-copy PyTorch/JAX interop
  // or get_v() to copy back to a NumPy array.
  // -----------------------------------------------------------------
  pybind11::class_<AcPfNrSession, std::shared_ptr<AcPfNrSession>>(
      m, "AcPfNrSession",
      "Stateful single-system AC Newton-Raphson solver.\n\n"
      "Solves the AC power flow to convergence at construction and keeps the "
      "voltage vector and the converged Jacobian factorization on the device, "
      "so results can be exported zero-copy via DLPack (``v_dlpack()``) and the "
      "adjoint system can be solved (``solve_JT_dlpack()``) without re-running "
      "the forward solve. Use ``get_v()`` to copy the voltages back to NumPy.")
    .def(pybind11::init(
           [](const Eigen::SparseMatrix<eigen_cplx_type>& Ybus,
              Eigen::Ref<const CplxVect>                  Vinit,
              Eigen::Ref<const CplxVect>                  Sbus,
              Eigen::Ref<const Eigen::VectorXi>           slack_ids,
              Eigen::Ref<const RealVect>                  slack_weights,
              Eigen::Ref<const Eigen::VectorXi>           pv,
              Eigen::Ref<const Eigen::VectorXi>           pq,
              int max_iter, eigen_real_type tol, int device,
              bool presolved_v, ReorderingAlg reordering_alg,
              MatchingAlg matching_alg, PivotEpsilonAlg pivot_epsilon_alg, int ir_n_steps,
              bool debug_base_case, bool scaling_max_voltage_change,
              double max_dVa, double max_dVm) {
               pybind11::gil_scoped_release nogil;  // base-case solve
               return std::make_shared<AcPfNrSession>(
                   Ybus, Vinit, Sbus, slack_ids, slack_weights, pv, pq,
                   max_iter, tol, device, /*ledger=*/nullptr, presolved_v,
                   /*diag_stop_before_state_correction=*/false, reordering_alg,
                   matching_alg, pivot_epsilon_alg, ir_n_steps, debug_base_case,
                   scaling_max_voltage_change, max_dVa, max_dVm);
           }),
         pybind11::arg("Ybus"),
         pybind11::arg("Vinit"),
         pybind11::arg("Sbus"),
         pybind11::arg("slack_ids"),
         pybind11::arg("slack_weights"),
         pybind11::arg("pv"),
         pybind11::arg("pq"),
         pybind11::arg("max_iter"),
         pybind11::arg("tol"),
         pybind11::arg("device") = -1,
         pybind11::arg("presolved_v") = false,
         pybind11::arg("reordering_alg") = ReorderingAlg::Default,
         pybind11::arg("matching_alg") = MatchingAlg::None,
         pybind11::arg("pivot_epsilon_alg") = PivotEpsilonAlg::Default,
         pybind11::arg("ir_n_steps") = 0,
         pybind11::arg("debug_base_case") = false,
         pybind11::arg("scaling_max_voltage_change") = false,
         pybind11::arg("max_dVa") = 0.5,
         pybind11::arg("max_dVm") = 0.1,
         "Construct and immediately solve the base-case AC power flow.\n\n"
         "Ybus          : scipy.sparse complex (n_bus x n_bus) admittance matrix.\n"
         "Vinit         : (n_bus,) complex128 warm-start voltages.\n"
         "Sbus          : (n_bus,) complex128 per-unit complex injections.\n"
         "slack_ids     : (n_slack,) int32 slack bus indices.\n"
         "slack_weights : (n_slack,) float distributed-slack weights.\n"
         "pv, pq        : int32 PV / PQ bus indices.\n"
         "max_iter      : int, maximum NR iterations.\n"
         "tol           : float, convergence tolerance on ||F||inf.\n"
         "device        : CUDA device ordinal (-1 = current device).\n"
         "presolved_v   : if True, Vinit is trusted as already converged -- "
         "validate ||F(Vinit)||inf once and skip the NR loop entirely "
         "(raises if the residual check fails).\n"
         "reordering_alg: ReorderingAlg, CUDSS_CONFIG_REORDERING_ALG choice for "
         "the (once-only) cuDSS ANALYSIS phase, applied to both the forward and "
         "the adjoint (transpose) factorization. Default: cuDSS's own default.\n"
         "matching_alg  : MatchingAlg, CUDSS_CONFIG_MATCHING_ALG choice, same "
         "scope as reordering_alg. Default (NoMatching): cuDSS's own default "
         "(matching off). WARNING: MaxDiagProduct and Auto have been observed "
         "to produce NaN voltages on real power-flow Jacobians (reported as "
         "AcPfTimings.converged == False) -- do not rely on them. "
         "NoMatching/MaxDiagCount/MaxMinDiag/"
         "MaxMinDiagAlt/MaxDiagSum have been verified to reproduce the "
         "reference solution.\n"
         "pivot_epsilon_alg: PivotEpsilonAlg, CUDSS_CONFIG_PIVOT_EPSILON_ALG "
         "choice, same scope as reordering_alg. Default: cuDSS's own default.\n"
         "ir_n_steps: int, CUDSS_CONFIG_IR_N_STEPS, steps of cuDSS iterative "
         "refinement per SOLVE (forward and adjoint). Default 0 (none).\n"
         "debug_base_case (default False): only meaningful with presolved_v=True "
         "and a MultiSlack/VoltageControl extension active. Forces the "
         "pre-ground-truth cuDSS-solve derivation of slack_absorbed/vc_q even "
         "when lightsim2grid's own converged values are available -- an "
         "opt-in diagnostic, e.g. to keep testing cuDSS config choices in "
         "isolation.\n"
         "scaling_max_voltage_change / max_dVa / max_dVm (default False / 0.5 / "
         "0.1): NR step-scaling, mirrors lightsim2grid's own "
         "MaxVoltageChangeScalingPolicy -- after solving J*dx=F, scale the WHOLE "
         "step by alpha<=1 so max|dtheta|<=max_dVa and max|dvm|<=max_dVm before "
         "applying it anywhere. Off by default (this constructor has no grid to "
         "inherit a policy from -- see _make_acpf_session_from_lsgrid for the "
         "grid-inheriting bridge path). Only meaningful with presolved_v=False "
         "(the GPU actually iterates); without it, an undamped GPU Newton step "
         "can converge onto a different (sometimes spurious) root than "
         "lightsim2grid's own damped trajectory when seeded far from the "
         "solution (e.g. a flat/DC start).")
    .def_property_readonly("timings", &AcPfNrSession::timings,
         "AcPfTimings struct with per-phase timing breakdowns.")
    .def("resolve",
         [](AcPfNrSession& self, Eigen::Ref<const CplxVect> Vinit,
            std::optional<CplxVect> Sbus, int max_iter, eigen_real_type tol) {
             return self.resolve(Vinit, Sbus ? &*Sbus : nullptr, max_iter, tol);
         },
         pybind11::call_guard<pybind11::gil_scoped_release>(),
         pybind11::arg("Vinit"),
         pybind11::arg("Sbus") = pybind11::none(),
         pybind11::arg("max_iter") = -1,
         pybind11::arg("tol") = -1.,
         "Solve again on this session, from Vinit (n_bus complex), reusing "
         "everything construction built: Ybus, the ledger / Jacobian "
         "structure, the cuSPARSE descriptor and the cuDSS handle with its "
         "ANALYSIS -- only the Newton-Raphson iterations run (FACTORIZATION "
         "at the first, REFACTORIZATION after).\n\n"
         "Sbus (n_bus complex, optional): new injections; None keeps the "
         "current ones. pv/pq labelling and Ybus cannot change.\n"
         "max_iter / tol: < 0 (default) uses the constructor's.\n\n"
         "Always iterates (never the presolved_v shortcut). The distributed "
         "slack / voltage-control running state restarts as at construction, "
         "so the result is that of a fresh presolved_v=False session on the "
         "same inputs. get_v(), v_dlpack() memory (overwritten in place) and "
         "solve_JT_dlpack() (Jᵀ refactorized on its next call) follow the new "
         "solution. Returns the AcPfTimings of this solve, which also becomes "
         "``timings`` (one-time fields 0); check ``converged``.")
    .def("get_v", &AcPfNrSession::get_v,
         "Copy the voltage vector from device to a NumPy array (one D→H transfer).")
    .def("get_F", &AcPfNrSession::get_F,
         "The mismatch RHS gpusim2grid actually computed on the GPU (D->H copy "
         "of d_F, widened to float64). Normally F after any has_ext_state "
         "correction; if the session was built with "
         "diag_stop_before_state_correction=True, this is the RAW "
         "F(Vinit, state=0) instead, letting an external solver (e.g. "
         "scipy.sparse.linalg.spsolve on get_J()) redo the correction step "
         "independently of cuDSS on the exact same data.")
    .def("solve_cudss", &AcPfNrSession::solve_cudss,
         pybind11::arg("rhs"),
         "DEBUG: solve J*dx = rhs using gpusim2grid's OWN cuDSS context and "
         "the SAME factorization of J already computed at construction (J "
         "itself is not re-uploaded/re-factorized). rhs must have length "
         "dim_J. Returns dx (float64). Compare directly against "
         "scipy.sparse.linalg.spsolve(J, rhs) built from get_J() on the exact "
         "same rhs -- e.g.:\n"
         "  indptr, indices, data = session.get_J()\n"
         "  J = scipy.sparse.csr_matrix((data, indices, indptr), shape=(session.dim_J,)*2)\n"
         "  dx_scipy = scipy.sparse.linalg.spsolve(J.tocsc(), F)\n"
         "  dx_cudss = session.solve_cudss(F)")
    .def("residual", &AcPfNrSession::residual,
         pybind11::arg("dx"), pybind11::arg("rhs"),
         "DEBUG: close the loop on solve_cudss()/scipy -- compute J*dx - rhs "
         "as a plain host-side CSR matvec (get_J()'s own sparsity/values, no "
         "GPU/cuSPARSE involved) and return the residual (float64, length "
         "dim_J). A correct dx (e.g. from scipy) gives ~0 everywhere; cuDSS's "
         "own (broken) dx on this system does not. Call with BOTH "
         "dx_scipy and dx_cudss (same rhs) to see the contrast:\n"
         "  session.residual(dx_scipy, F)  # -> ~0\n"
         "  session.residual(dx_cudss, F)  # -> huge")
    .def("v_dlpack", &export_v_acpfnr_dlpack,
         "Export the voltage vector as a DLPack capsule, shape [n_bus].\n"
         "Zero-copy: the tensor aliases live GPU memory owned by this session.\n"
         "Syncs the solver stream before returning.")
    .def("solve_JT_dlpack", &export_jt_solve_dlpack,
         pybind11::arg("rhs"),
         "Solve Jᵀλ = rhs using the converged LU factorization of Jᵀ.\n"
         "Jᵀ is built (structure + cuDSS ANALYSIS + FACTORIZATION) by the "
         "first call, not at construction, and refactorized by the first call "
         "after a resolve(); its cost lands in timings.t_prepare_jt_ms.\n"
         "rhs: DLPack capsule, shape [dim_J], real float, on the same device.\n"
         "Returns a DLPack capsule for λ (shape [dim_J], real float).\n"
         "WARNING: the result aliases an internal buffer — clone the tensor\n"
         "before calling solve_JT_dlpack again to avoid overwriting.")
    .def_property_readonly("n_pvpq", &AcPfNrSession::n_pvpq,
        "Number of PV+PQ buses (first block of the NR state vector).")
    .def_property_readonly("n_pq", &AcPfNrSession::n_pq,
        "Number of PQ buses (second block of the NR state vector).")
    .def_property_readonly("dim_J", &AcPfNrSession::dim_J,
        "Jacobian dimension: n_pvpq + n_pq for the bare system; larger when an "
        "augmented ledger (distributed slack / HVDC droop / SVC / remote "
        "voltage control) is active.")
    .def_property_readonly("pvpq", &AcPfNrSession::pvpq,
        "Sorted PV+PQ bus indices (D→H copy, called once per backward pass).")
    .def_property_readonly("pq", &AcPfNrSession::pq,
        "PQ bus indices (D→H copy, called once per backward pass).")
    .def_property_readonly("p_row_of_bus", &AcPfNrSession::p_row_of_bus,
        "P-equation J row of each bus, length n_bus, -1 where the bus owns no "
        "P row (solver numbering). Identical to the bare pvpq-position layout "
        "when no augmented ledger is active.")
    .def_property_readonly("q_row_of_bus", &AcPfNrSession::q_row_of_bus,
        "Q-equation J row of each bus, length n_bus, -1 where the bus owns no "
        "Q row (solver numbering).")
    .def_property_readonly("theta_col_of_bus", &AcPfNrSession::theta_col_of_bus,
        "Angle (theta) unknown J column of each bus, length n_bus, -1 for the "
        "angle reference bus (solver numbering).")
    .def_property_readonly("vm_col_of_bus", &AcPfNrSession::vm_col_of_bus,
        "Voltage-magnitude (Vm) unknown J column of each bus, length n_bus, -1 "
        "for PV/slack buses (solver numbering).")
    .def("get_J", &AcPfNrSession::get_J,
        "The augmented Jacobian gpusim2grid actually built and factorized on "
        "the GPU (D->H copy), as (indptr, indices, data) in RowMajor CSR "
        "convention. Rebuild in Python with:\n"
        "  from scipy.sparse import csr_matrix\n"
        "  indptr, indices, data = session.get_J()\n"
        "  J = csr_matrix((data, indices, indptr), shape=(session.dim_J, session.dim_J))\n"
        "Values are widened to float64 regardless of the FP32/FP64 build.");

  // -----------------------------------------------------------------
  // ContingencySolverType enum — selects the linear-solve strategy.
  // Registered BEFORE bindings that use it as a default argument
  // (e.g. acpf_nr_gpu_injection's strategy_type kwarg).
  // -----------------------------------------------------------------
  // BatchScheduling / RowStatus (contingency/row_status.hpp): the batch
  // sessions' scheduling knob and the per-row outcome of a run.
  pybind11::enum_<BatchScheduling>(m, "BatchScheduling")
      .value("Chunked", BatchScheduling::Chunked,
             "ceil(n_rows / batch_size) chunks, every row runs exactly nb_iter iterations.")
      .value("Continuous", BatchScheduling::Continuous,
             "batch_size slots; a row leaves as soon as it converged (residual < tol), "
             "diverged or used its nb_iter budget, and its slot is refilled at once.");
  pybind11::class_<outer::UnrealisticVoltage>(m, "UnrealisticVoltage",
      "One bus the unrealistic-voltage check rejected a row on (lightsim2grid's UnrealisticVoltage): "
      "bus_id its SOLVER bus (lightsim2grid's is the grid bus), vm_pu its magnitude and limit_pu "
      "the bound of the realistic band it crossed.")
      .def_readonly("bus_id", &outer::UnrealisticVoltage::bus_id)
      .def_readonly("vm_pu", &outer::UnrealisticVoltage::vm_pu)
      .def_readonly("limit_pu", &outer::UnrealisticVoltage::limit_pu)
      .def_readonly("vn_kv", &outer::UnrealisticVoltage::vn_kv);
  pybind11::class_<outer::RowResult>(m, "OuterRowResult",
      "The outcome of one row's outer loops (lightsim2grid's OuterRowResult).")
      .def_readonly("status", &outer::RowResult::status,
                    "OuterLoopStatus: 0 STABLE, 1 UNSTABLE (max_outer_iterations), 2 FAILED; -1 never ran")
      .def_readonly("unrealistic_state", &outer::RowResult::unrealistic)
      .def_readonly("unrealistic_voltages", &outer::RowResult::unrealistic_voltages,
                    "The buses the row was rejected on, solver bus order (empty unless unrealistic_state).")
      .def_readonly("failed_loop", &outer::RowResult::failed_loop)
      .def_readonly("nb_outer_iterations", &outer::RowResult::nb_outer_iterations)
      .def_readonly("nb_nr_iterations", &outer::RowResult::nb_nr_iterations,
                    "Newton steps summed over every inner solve (0 for a solve within tolerance from its start, as lightsim2grid's batch counts them)")
      .def_property_readonly("gen_target_p", [](const outer::RowResult& r) { return r.gen_targets(); }, "(generator id, MW): the target a loop (DistributedSlack) moved it to")
      .def_property_readonly("storage_target_p", [](const outer::RowResult& r) {
            std::vector<std::pair<int, double>> out;
            for (size_t k = 0; k < r.storage_ids.size(); ++k) out.emplace_back(r.storage_ids[k], r.storage_target_p_mw[k]);
            return out;
        }, "(storage id, MW, load convention): the same for the storage units")
      .def_property_readonly("hvdc_regime", [](const outer::RowResult& r) {
            std::vector<std::pair<int, int>> out;
            for (size_t k = 0; k < r.hvdc_ids.size(); ++k) out.emplace_back(r.hvdc_ids[k], r.hvdc_regime[k]);
            return out;
        }, "(hvdc line id, regime) where AcHvdcAcEmulationLimits changed it")
      .def_property_readonly("phase_tap", [](const outer::RowResult& r) {
            std::vector<std::pair<int, int>> out;
            for (size_t k = 0; k < r.phase_tap_ids.size(); ++k) out.emplace_back(r.phase_tap_ids[k], r.phase_tap[k]);
            return out;
        }, "(trafo id, phase tap position) where the loops left it off the grid's (PhaseControl)")
      .def_property_readonly("ratio_tap", [](const outer::RowResult& r) {
            std::vector<std::pair<int, int>> out;
            for (size_t k = 0; k < r.ratio_tap_ids.size(); ++k) out.emplace_back(r.ratio_tap_ids[k], r.ratio_tap[k]);
            return out;
        }, "(trafo id, ratio tap position) the same for the ratio tap changers")
      .def_property_readonly("shunt_sections", [](const outer::RowResult& r) {
            std::vector<std::pair<int, int>> out;
            for (size_t k = 0; k < r.shunt_ids.size(); ++k) out.emplace_back(r.shunt_ids[k], r.shunt_sections[k]);
            return out;
        }, "(shunt id, section count) the same for the shunt sections")
      .def_readonly("decisions", &outer::RowResult::decisions,
                    "the decision trace, when the session keeps it (keep_trace)")
      .def_readonly("pq_buses", &outer::RowResult::pq_buses,
                    "the adjoint of the last inner solve (only with gradients, keep_final_jacobian; empty otherwise): the switchable solver buses PQ in it")
      .def_readonly("vset_lost_groups", &outer::RowResult::vset_lost_groups,
                    "... the VoltageControl groups whose voltage row lost its set-point")
      .def_readonly("gen_p_fixed", &outer::RowResult::gen_p_fixed,
                    "... the generators DistributedSlack holds at a bound (no gen_p gradient)")
      .def_property_readonly("gen_p_slope", [](const outer::RowResult& r) {
            std::vector<std::tuple<int, int, double>> out;
            for (size_t k = 0; k < r.gen_p_slope_gen.size(); ++k)
                out.emplace_back(r.gen_p_slope_gen[k], r.gen_p_slope_row[k], r.gen_p_slope_coeff[k]);
            return out;
        }, "... (generator, J row, pu per MW): a generator frozen at a limit of its capability "
           "curve, whose reactive output follows its target P");

  pybind11::enum_<RowStatus>(m, "RowStatus")
      .value("Converged",    RowStatus::Converged,    "||F||inf < tol")
      .value("MaxIter",      RowStatus::MaxIter,      "nb_iter budget used, residual >= tol")
      .value("Diverged",     RowStatus::Diverged,     "residual not finite")
      .value("NotSimulated", RowStatus::NotSimulated, "dropped by the pre-check, never solved")
      .value("OuterFailed",   RowStatus::OuterFailed,   "an outer loop failed")
      .value("OuterUnstable", RowStatus::OuterUnstable, "max_outer_iterations reached")
      .value("Unrealistic",   RowStatus::Unrealistic,   "converged to an unrealistic voltage");

  pybind11::enum_<ContingencySolverType>(m, "ContingencySolverType")
      .value("DirectRefactorEvery",   ContingencySolverType::DirectRefactorEvery,
             "Fill J every iteration; FACTORIZE once globally, REFACTORIZE for all "
             "subsequent calls.  Highest accuracy (default).")
      .value("DirectBaseCaseFactors", ContingencySolverType::DirectBaseCaseFactors,
             "Reuse base-case LU factors for all contingencies (no per-contingency "
             "factorize).  Cheapest; approximate (uses base-case J).")
      .value("DirectIter0Only",       ContingencySolverType::DirectIter0Only,
             "Fill J at iter==0 per chunk; FACTORIZE/REFACTORIZE once per chunk; "
             "SOLVE-only for remaining iterations.  Compromise between accuracy and cost.")
      .value("DirectRefactorEveryN",  ContingencySolverType::DirectRefactorEveryN,
             "Fill J every iteration; REFACTORIZE every N NR calls (N set via refactor_period). "
             "N=1 degenerates to DirectRefactorEvery.");

  // -----------------------------------------------------------------
  // acpf_nr_gpu_injection
  //
  // Batched-injection AC power flow sweep using GPU-accelerated Newton-Raphson.
  // Runs n_scenarios power flows in parallel, each with the SAME base Ybus
  // but a DIFFERENT (p_mw, q_mvar) injection profile.
  //
  // Parameters
  // ----------
  // Ybus, Vinit, Sbus, slack_ids, slack_weights, pv, pq
  //     Same convention as run_contingency_analysis_gpu.  Sbus is the per-unit
  //     complex injection used for the base-case NR (the warm-start).
  // p_mw       : (n_scenarios, n_bus) float64, row-major
  //              Per-scenario active power in MW.
  // q_mvar     : (n_scenarios, n_bus) float64, row-major
  //              Per-scenario reactive power in MVAr.
  // sn_mva     : float — system base apparent power (MVA).  Used internally to
  //              convert (p_mw, q_mvar) → per-unit complex Sbus.
  // batch_size : int — scenarios per GPU chunk.
  // nb_iter    : int — fixed NR iterations per chunk.
  // max_iter_base, tol_base : as in run_contingency_analysis_gpu.
  //
  // Returns
  // -------
  // (V_results, residuals, timings) tuple
  //   V_results : (n_scenarios * n_bus,) complex128 voltages (per-unit)
  //   residuals : (n_scenarios,) float64 ‖F‖∞ residual per scenario
  //   timings   : BatchTimings — same struct used by contingency analysis;
  //               n_disconnected = 0, t_patch_Ybus = 0.
  //
  // strategy_type   : one of ContingencySolverType.{DirectRefactorEvery,
  //                   DirectIter0Only, DirectBaseCaseFactors,
  //                   DirectRefactorEveryN}.  Default: DirectRefactorEvery.
  // refactor_period : only used when strategy_type == DirectRefactorEveryN.
  // -----------------------------------------------------------------
  m.def("acpf_nr_gpu_injection",
    [](const Eigen::SparseMatrix<eigen_cplx_type>&     Ybus,
       Eigen::Ref<const CplxVect>                      Vinit,
       Eigen::Ref<const CplxVect>                      Sbus,
       Eigen::Ref<const Eigen::VectorXi>               slack_ids,
       Eigen::Ref<const RealVect>                      slack_weights,
       Eigen::Ref<const Eigen::VectorXi>               pv,
       Eigen::Ref<const Eigen::VectorXi>               pq,
       Eigen::Ref<const Eigen::Matrix<eigen_real_type, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> p_mw,
       Eigen::Ref<const Eigen::Matrix<eigen_real_type, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> q_mvar,
       double sn_mva,
       int batch_size,
       int nb_iter,
       int max_iter_base,
       double tol_base,
       ContingencySolverType strategy_type,
       int refactor_period)
       -> pybind11::tuple
    {
        CplxVect V_out;
        RealVect res_out;
        BatchTimings timings;
        {
            pybind11::gil_scoped_release nogil;
            timings = run_injection_sweep_gpu(
                V_out, res_out,
                Ybus, Vinit, Sbus, slack_ids, slack_weights, pv, pq,
                p_mw, q_mvar, sn_mva,
                batch_size, nb_iter, max_iter_base, tol_base,
                strategy_type, refactor_period);
        }
        return pybind11::make_tuple(V_out, res_out, timings);
    },
    pybind11::arg("Ybus"),
    pybind11::arg("Vinit"),
    pybind11::arg("Sbus"),
    pybind11::arg("slack_ids"),
    pybind11::arg("slack_weights"),
    pybind11::arg("pv"),
    pybind11::arg("pq"),
    pybind11::arg("p_mw"),
    pybind11::arg("q_mvar"),
    pybind11::arg("sn_mva"),
    pybind11::arg("batch_size"),
    pybind11::arg("nb_iter"),
    pybind11::arg("max_iter_base")   = 10,
    pybind11::arg("tol_base")        = 1e-6,
    pybind11::arg("strategy_type")   = ContingencySolverType::DirectRefactorEvery,
    pybind11::arg("refactor_period") = 1);

  // -----------------------------------------------------------------
  // ContingencyAnalysisSession (exposed as ContingencyAnalysisSession;
  // the recommended Python entry point is gpusim2grid.ContingencyAnalysisGPU)
  // -----------------------------------------------------------------
  bind_physical_checks(pybind11::class_<ContingencyAnalysisSession,
                   std::shared_ptr<ContingencyAnalysisSession>>(
      m, "ContingencyAnalysisSession",
      "Stateful GPU N-k contingency analysis solver (low-level binding).\n\n"
      "Solves the base case once at construction, then evaluates a batch of "
      "contingencies in GPU chunks, reusing the base-case factorization. "
      "Prefer the Python facade "
      ":class:`gpusim2grid.ContingencyAnalysisGPU`, "
      "which adds string strategy selection, device parsing, and lazy "
      "host-transfer result buffers.\n\n"
      "Lifecycle: set_branch_data() -> build_contingencies() -> run() -> "
      "compute_flows()."))
    .def(pybind11::init(
           [](const Eigen::SparseMatrix<eigen_cplx_type>& Ybus,
              Eigen::Ref<const CplxVect>                  Vinit,
              Eigen::Ref<const CplxVect>                  Sbus,
              Eigen::Ref<const Eigen::VectorXi>           slack_ids,
              Eigen::Ref<const RealVect>                  slack_weights,
              Eigen::Ref<const Eigen::VectorXi>           pv,
              Eigen::Ref<const Eigen::VectorXi>           pq,
              int batch_size, int nb_iter, int max_iter_base, double tol_base,
              int device, bool presolved_v, ReorderingAlg reordering_alg,
              MatchingAlg matching_alg, PivotEpsilonAlg pivot_epsilon_alg, int ir_n_steps,
              bool debug_base_case, bool scaling_max_voltage_change,
              double max_dVa, double max_dVm) {
               pybind11::gil_scoped_release nogil;  // base-case solve
               return std::make_shared<ContingencyAnalysisSession>(
                   Ybus, Vinit, Sbus, slack_ids, slack_weights, pv, pq,
                   batch_size, nb_iter, max_iter_base, tol_base, device,
                   /*ledger=*/nullptr, presolved_v,
                   reordering_alg, matching_alg, pivot_epsilon_alg, ir_n_steps,
                   debug_base_case,
                   scaling_max_voltage_change, max_dVa, max_dVm);
           }),
         pybind11::arg("Ybus"),
         pybind11::arg("Vinit"),
         pybind11::arg("Sbus"),
         pybind11::arg("slack_ids"),
         pybind11::arg("slack_weights"),
         pybind11::arg("pv"),
         pybind11::arg("pq"),
         pybind11::arg("batch_size"),
         pybind11::arg("nb_iter"),
         pybind11::arg("max_iter_base") = 10,
         pybind11::arg("tol_base")      = 1e-6,
         pybind11::arg("device")        = -1,
         pybind11::arg("presolved_v")   = false,
         pybind11::arg("reordering_alg") = ReorderingAlg::Default,
         pybind11::arg("matching_alg") = MatchingAlg::None,
         pybind11::arg("pivot_epsilon_alg") = PivotEpsilonAlg::Default,
         pybind11::arg("ir_n_steps") = 0,
         pybind11::arg("debug_base_case") = false,
         pybind11::arg("scaling_max_voltage_change") = false,
         pybind11::arg("max_dVa") = 0.5,
         pybind11::arg("max_dVm") = 0.1,
         "Construct and solve the base case.\n\n"
         "Ybus, Vinit, Sbus, slack_ids, slack_weights, pv, pq : grid arrays "
         "(same convention as AcPfNrSession).\n"
         "batch_size    : contingencies processed per GPU chunk.\n"
         "nb_iter       : fixed NR iterations per chunk (no mid-loop convergence check).\n"
         "max_iter_base : max NR iterations for the base-case solve.\n"
         "tol_base      : ||F||inf tolerance for the base-case solve.\n"
         "device        : CUDA device ordinal (-1 = current device).\n"
         "reordering_alg, matching_alg, pivot_epsilon_alg : cuDSS config, "
         "applied at construction to BOTH the base-case solve above AND the "
         "batch solver used by run() (single source of truth; the mutable "
         "properties of the same name only affect the latter afterward).\n"
         "debug_base_case (default False): only meaningful with presolved_v=True "
         "and a MultiSlack/VoltageControl extension active. Forces the "
         "pre-ground-truth cuDSS-solve derivation of slack_absorbed/vc_q for "
         "the base-case solve -- an opt-in diagnostic.\n"
         "presolved_v   : if True, Vinit is trusted as already converged -- "
         "validate ||F(Vinit)||inf once and skip the base-case NR loop entirely "
         "(raises if the residual check fails).")
    .def("set_branch_data",
         &ContingencyAnalysisSession::set_branch_data,
         pybind11::arg("branch_from"),
         pybind11::arg("branch_to"),
         pybind11::arg("yff_eff"),
         pybind11::arg("yft_eff"),
         pybind11::arg("ytf_eff"),
         pybind11::arg("ytt_eff"),
         pybind11::arg("bus_vn_kv"),
         pybind11::arg("sn_mva"),
         "Store per-branch pi-model effective admittances (yff_eff, yft_eff, ytf_eff, ytt_eff), "
         "the from/to bus indices, per-bus nominal voltage (kV) and system base "
         "(MVA). Branches are ordered lines-then-trafos. Required before "
         "build_contingencies() and compute_flows().")
    .def("build_contingencies",
         &ContingencyAnalysisSession::build_contingencies,
         pybind11::arg("branch_ids_per_ctg"),
         "Define the contingency set from a list of branch-index lists; each "
         "inner list is the branches tripped in that contingency. Requires "
         "set_branch_data() first.")
    .def("build_contingencies_full",
         &ContingencyAnalysisSession::build_contingencies_full,
         pybind11::arg("branch_ids_per_ctg"), pybind11::arg("shunt_ids_per_ctg"),
         pybind11::arg("load_ids_per_ctg"), pybind11::arg("gen_ids_per_ctg"),
         pybind11::arg("branch_ids_side1_per_ctg") = std::vector<std::vector<int>>(),
         pybind11::arg("branch_ids_side2_per_ctg") = std::vector<std::vector<int>>(),
         pybind11::arg("sgen_ids_per_ctg") = std::vector<std::vector<int>>(),
         pybind11::arg("storage_ids_per_ctg") = std::vector<std::vector<int>>(),
         pybind11::arg("svc_ids_per_ctg") = std::vector<std::vector<int>>(),
         pybind11::arg("hvdc_ids_per_ctg") = std::vector<std::vector<int>>(),
         "Define the contingency set, each contingency tripping branches, shunts, "
         "loads and generators together (aligned lists, one entry per "
         "contingency; lightsim2grid's ContingencyAnalysis.add_contingency). A shunt "
         "leaves the row's Ybus (its diagonal coefficient), a load / generator its "
         "Sbus; a generator that was the last one regulating its bus turns that bus "
         "PQ for the row and leaves its distributed slack. Needs the element and "
         "generator data of a session built from a lightsim2grid grid. "
         "branch_ids_side1_per_ctg / branch_ids_side2_per_ctg (empty, or one entry "
         "per contingency): the branches opened at that end only, their other end "
         "keeping the branch's Kron-reduced part (its charging).")
    .def_property_readonly("has_element_trip_data", &ContingencyAnalysisSession::has_element_trip_data)
    .def_property_readonly("ctg_shunts", &ContingencyAnalysisSession::ctg_shunts)
    .def_property_readonly("ctg_loads", &ContingencyAnalysisSession::ctg_loads)
    .def_property_readonly("ctg_gens", &ContingencyAnalysisSession::ctg_gens)
    .def("run",   &ContingencyAnalysisSession::run,
         pybind11::call_guard<pybind11::gil_scoped_release>(),
         "Solve all contingencies. Fills the device-side voltage and residual "
         "buffers; contingencies that would disconnect the graph get NaN residuals "
         "(unless handle_disconnected_grid is set, in which case only those "
         "stranding the angle reference or a controller bus are left as NaN).")
    .def("compute_flows", &ContingencyAnalysisSession::compute_flows,
         pybind11::call_guard<pybind11::gil_scoped_release>(),
         "Compute per-branch ampere flows for every contingency from the stored "
         "voltages (tripped branches zeroed). Requires run() and set_branch_data().")
    .def("get_V_rows", &ContingencyAnalysisSession::get_V_rows, pybind11::arg("rows"),
         pybind11::call_guard<pybind11::gil_scoped_release>(),
         "Copy the voltages of the listed rows only to host: (len(rows) * n_bus,) complex128.")
    .def("get_V_results",  &ContingencyAnalysisSession::get_V_results,
         pybind11::call_guard<pybind11::gil_scoped_release>(),
         "Copy batch voltages to host: (n_contingencies * n_bus,) complex128.")
    .def("get_residuals",  &ContingencyAnalysisSession::get_residuals,
         "Copy per-contingency ||F||inf residuals to host: (n_contingencies,) float64.")
    .def("get_row_iterations", &ContingencyAnalysisSession::get_row_iterations,
         "(n_rows,) int: Newton iterations each row ran in the last run().")
    .def_property_readonly("has_outer_model", &ContingencyAnalysisSession::has_outer_model,
                   "Whether the outer loops (lightsim2grid's NROuter_* ones) decide on every row.")
    .def("get_outer_results", [](const ContingencyAnalysisSession& s) {
            const outer::OuterHook* m = s.outer_model();
            if (m == nullptr)
                throw std::runtime_error("no outer loops on this session");
            std::vector<outer::RowResult> out;
            for (int r = 0; r < m->n_rows(); ++r) out.push_back(m->full_row_result(r));
            return out;
        },
        "Per row (original order), the outcome of its outer loops after the last run() "
        "(lightsim2grid's OuterRowResult).")
    .def("get_batch_unsupported_reasons", &ContingencyAnalysisSession::get_batch_unsupported_reasons,
         "Per contingency, why the batch left it out (\"\": it did not), after run().")
    .def("get_row_status", &ContingencyAnalysisSession::get_row_status,
         "(n_rows,) int: RowStatus of each row in the last run().")
    .def("overwrite_row_outcomes", &ContingencyAnalysisSession::overwrite_row_outcomes,
         pybind11::arg("rows"), pybind11::arg("iterations"), pybind11::arg("status"),
         "Overwrite the per-row outcome (iterations, RowStatus) of the given rows "
         "(the reactive-limit outer loop's second pass). Requires run().")
    .def("overwrite_rows",
         [](ContingencyAnalysisSession& self, const std::vector<int>& dst_rows,
            const std::vector<int>& src_rows, const ScenarioSweepSession& src) {
             // the source's buffers and their extent, read off the session
             // itself at call time: never a pointer handed in from Python
             self.overwrite_rows(dst_rows, src_rows, src.v_results_ptr(), src.residuals_ptr(),
                                 src.result_rows(), src.n_bus());
         },
         pybind11::arg("dst_rows"), pybind11::arg("src_rows"), pybind11::arg("src"),
         "Overwrite the voltages and residuals of rows dst_rows[i] with row "
         "src_rows[i] of the last run() of the ScenarioSweepSession src (a "
         "source row outside its rows is refused): the reactive-limit outer "
         "loop's second pass. Requires run() on both.")
    .def("v_results_ptr", &ContingencyAnalysisSession::v_results_ptr,
         "Device pointer (int) of the last run's (n_contingencies, n_bus) voltages, 0 before run().")
    .def("compute_max_loading", &ContingencyAnalysisSession::compute_max_loading,
         pybind11::arg("lim1_ka"), pybind11::arg("lim2_ka"),
         "Per row of the last run(): (rho, branch), the highest |I| / limit over the branches and "
         "their two sides and the branch reaching it (-1: none), reduced on the device (the rows' "
         "own branch blocks included, set_row_branch_blocks).")
    .def("get_or_amps",    &ContingencyAnalysisSession::get_or_amps,
         pybind11::call_guard<pybind11::gil_scoped_release>(),
         "Copy origin-terminal ampere flows to host: (n_contingencies * n_branches,). "
         "Requires compute_flows().")
    .def("get_ex_amps",    &ContingencyAnalysisSession::get_ex_amps,
         pybind11::call_guard<pybind11::gil_scoped_release>(),
         "Copy extremity-terminal ampere flows to host: (n_contingencies * n_branches,). "
         "Requires compute_flows().")
    .def("set_run_options", &ContingencyAnalysisSession::set_run_options, pybind11::arg("records"),
         pybind11::arg("warnings") = std::vector<std::string>{},
         "Store the run options report (list[OptionRecord], list[str]) in the last run's timings "
         "(gpusim2grid._options; see effective_options() on the facades).")
    .def("collect_diagnostics", &ContingencyAnalysisSession::collect_diagnostics,
         "list[DiagnosticEntry]: the last run's diagnostics, taken from the batch solvers and the "
         "outer-loop model (their counters reset) and stored in the timings. Call once, right after run().")
    .def("get_linear_solver_applied", &ContingencyAnalysisSession::get_linear_solver_applied,
         "LinearSolverApplied: what the live driver's forward solver does (valid = False "
         "before the first run).")
    .def("get_timings",    &ContingencyAnalysisSession::get_timings,
         "Return the :class:`BatchTimings` from the most recent run().")
    .def_property_readonly("n_contingencies", &ContingencyAnalysisSession::n_contingencies,
         "Number of contingencies in the current set.")
    .def_property_readonly("n_bus",           &ContingencyAnalysisSession::n_bus,
         "Number of buses in the grid.")
    .def_property_readonly("n_branches",      &ContingencyAnalysisSession::n_branches,
         "Number of branches (lines + trafos); available after set_branch_data().")
    .def("add_row_triplets", &ContingencyAnalysisSession::add_row_triplets, pybind11::arg("rows"),
         "Per-row Ybus value changes after build_contingencies*(): one list of (row, col, re, im) per "
         "row, solver numbering, subtracted from the row's Ybus as the trips' own (a change to y_new is "
         "y_base - y_new). Every entry must be in the base pattern.")
    .def("set_spare_buses", &ContingencyAnalysisSession::set_spare_buses,
         pybind11::arg("parents"), pybind11::arg("entries"), pybind11::arg("spare_grid_bus") = std::vector<int>(),
         "Bus moves (topology actions): m = len(parents) spare buses appended after the n solver "
         "buses (ids n..n+m-1), spare k starting from solver bus parents[k]'s voltage; entries: the "
         "Ybus entries (i, j) over the n+m buses the rows need (explicit zeros in the base case). "
         "Rebuilds the base state on that union at once (n_bus is n+m afterwards); empty lists "
         "restore the original base. Grid mode only. spare_grid_bus: each spare's grid bus (an empty "
         "busbar), needed with the outer loops.")
    .def_property_readonly("n_spare_buses", &ContingencyAnalysisSession::n_spare_buses)
    .def("set_row_empty_buses", &ContingencyAnalysisSession::set_row_empty_buses, pybind11::arg("rows"),
         "After build_contingencies*(): per row, the BASE buses its moves leave without any element, "
         "always masked (identity rows, NaN voltage) whatever handle_disconnected_grid. Optional: a "
         "spare bus is masked by default in every row that does not use it (no add_row_triplets entry "
         "and no add_row_sbus_deltas bus on it), with no call.")
    .def("set_row_branch_blocks", &ContingencyAnalysisSession::set_row_branch_blocks,
         pybind11::arg("rows"), pybind11::arg("branches"), pybind11::arg("ends"), pybind11::arg("y"),
         pybind11::arg("base_A"),
         "After build_contingencies*(): the branches whose admittance or ends on a row are not the "
         "shared ones (a strategy's transformer values, its bus moves), one entry each: rows[i], "
         "branches[i], ends[2i:2i+2] (from, to solver buses, -1: Kron-reduced), y[4i:4i+4] "
         "(y11 y12 y21 y22), base_A[2i:2i+2] (current bases of the two sides, A). The current check "
         "(records and counts), compute_flows and compute_max_loading use them. Replaces the "
         "previous set.")
    .def("set_streaming", &ContingencyAnalysisSession::set_streaming,
         pybind11::arg("parent_of_row"), pybind11::arg("condition"), pybind11::arg("warm"),
         "Streamed strategies (continuous scheduling): per row, the row of its contingency (-1: a "
         "contingency row); each contingency releases its strategies when it finishes, if the "
         "condition holds (0 TRUE, 1 ANY_VIOLATION), each starting from its contingency's converged "
         "state when warm (voltages, outer-loop state).")
    .def("clear_streaming", &ContingencyAnalysisSession::clear_streaming)
    .def_property_readonly("streamed_rows", [](const ContingencyAnalysisSession& s) {
            std::vector<bool> out(s.streamed_rows().begin(), s.streamed_rows().end());
            return out;
        }, "Last streamed run: per row, whether it was released (a contingency row: always).")
    .def("set_row_pv_moves", &ContingencyAnalysisSession::set_row_pv_moves,
         pybind11::arg("release"), pybind11::arg("pv"),
         pybind11::arg("gen_bus") = std::vector<std::vector<std::pair<int, int>>>(),
         "After build_contingencies*(): per row, the voltage control of its moved generators: "
         "`release` the base PV buses it leaves without a regulator (PQ on that row), `pv` the "
         "(bus, |V| pu) it holds PV (Q row pinned, |V| seeded at the set-point); gen_bus the "
         "(generator, solver bus) placements, for the outer loops.")
    .def("set_row_load_bus", &ContingencyAnalysisSession::set_row_load_bus, pybind11::arg("load_bus"),
         "After build_contingencies*(): per row, the (load, solver bus) placements of its moved "
         "loads, for the outer loops.")
    .def("add_row_sbus_deltas", &ContingencyAnalysisSession::add_row_sbus_deltas, pybind11::arg("rows"),
         "After build_contingencies*(): per row, (bus, dS pu) added to the row's Sbus (an injection "
         "moved between buses), merged per bus with the row's trips.")
    .def_readonly("driver_build_counter", &ContingencyAnalysisSession::driver_build_counter_,
        "Batch drivers built so far. run() keeps the driver (allocations, cuDSS "
        "ANALYSIS, factorization state) while the settings it was built with "
        "and the contingency list are unchanged, so this only grows when one of them changed.")
    .def_readonly("base_state_generation", &ContingencyAnalysisSession::base_state_generation_,
        "Base states built so far (base-case solve and its cuDSS ANALYSIS): grows when the "
        "reference slack, the reserved buses or the union pattern of the bus moves change.")
    .def_readwrite("batch_size", &ContingencyAnalysisSession::batch_size_,
                   "Contingencies per GPU chunk (takes effect on the next run())")
    .def_readonly("used_batch_size", &ContingencyAnalysisSession::used_batch_size_,
                   "Batch size effectively used during the last run()")
    .def_readwrite("nb_iter",    &ContingencyAnalysisSession::nb_iter_,
                   "Chunked: NR iterations every row runs. Continuous: each row's iteration "
                   "budget (takes effect on the next run())")
    .def_readwrite("scheduling", &ContingencyAnalysisSession::scheduling_,
                   "BatchScheduling (takes effect on the next run())")
    .def_readwrite("nb_iter_per_round", &ContingencyAnalysisSession::nb_iter_per_round_,
                   "Continuous scheduling: NR iterations between two convergence checks "
                   "(takes effect on the next run())")
    .def_readwrite("tail_config", &ContingencyAnalysisSession::tail_config_,
                   "TailConfig: the continuous tail's settings, cuDSS's and the own LU's (the run "
                   "uses its linear solver's). Takes effect on the next run(), no new driver")
    .def("get_tail_applied", &ContingencyAnalysisSession::get_tail_applied,
         "TailApplied: what the live driver's last run did with its continuous tail "
         "(valid = False before the first run)")
    .def("calibrate_tail_cudss",
         [](ContingencyAnalysisSession& s, int n_repeat, int batch_size, int group_size) {
             return calibrate_tail_cudss(*s.base_state_, batch_size > 0 ? batch_size : s.batch_size_,
                                         group_size > 0 ? group_size : s.tail_config_.cudss.group_size,
                                         n_repeat, s.reordering_alg_, s.matching_alg_,
                                         s.pivot_epsilon_alg_, s.ir_n_steps_);
         },
         pybind11::call_guard<pybind11::gil_scoped_release>(),
         pybind11::arg("n_repeat") = 5, pybind11::arg("batch_size") = -1, pybind11::arg("group_size") = -1,
         "Measure a cudss_tail nb_groups for this session: REFACTORIZATION + SOLVE of the "
         "base case's J with cuDSS on a handle of batch_size matrices (-1: the session's) "
         "and on one of group_size matrices (-1: tail_config.cudss.group_size), n_repeat "
         "times each (TailCalibration). Sets nothing. Allocates batch_size systems and "
         "their factors while it runs.")
    .def_readwrite("tol", &ContingencyAnalysisSession::tol_,
                   "A row has converged when ||F||inf < tol: decides when it leaves "
                   "(continuous) and its RowStatus (both schedules). Takes effect on the next run()")
    .def_readwrite("refactor_period", &ContingencyAnalysisSession::refactor_period_,
                   "Refactor period N for DirectRefactorEveryN strategy (takes effect on the next run())")
    .def_readwrite("strategy_type", &ContingencyAnalysisSession::strategy_type_,
                   "Linear-solve strategy (ContingencySolverType enum; takes effect on the next run())")
    .def_readwrite("reordering_alg", &ContingencyAnalysisSession::reordering_alg_,
                   "CUDSS_CONFIG_REORDERING_ALG choice for the batch cuDSS ANALYSIS "
                   "(ReorderingAlg enum; takes effect on the next run(), which always "
                   "reruns ANALYSIS). NOTE: cuDSS rejects BtfColamd/Colamd with "
                   "CUDSS_STATUS_NOT_SUPPORTED when CUDSS_CONFIG_UBATCH_SIZE is also "
                   "set (this session's batch mode) -- only Default/Amd/"
                   "NestedDissection/NoReordering are supported here; BtfColamd/Colamd "
                   "work only on AcPfNrSession's single-system solve.")
    .def_readwrite("matching_alg", &ContingencyAnalysisSession::matching_alg_,
                   "CUDSS_CONFIG_MATCHING_ALG choice for the batch cuDSS ANALYSIS "
                   "(MatchingAlg enum; takes effect on the next run(), which always "
                   "reruns ANALYSIS). NOTE: cuDSS rejects EVERY non-default value "
                   "(CUDSS_STATUS_NOT_SUPPORTED) when CUDSS_CONFIG_UBATCH_SIZE is "
                   "also set (this session's batch mode) -- only NoMatching (the "
                   "default) works here. The other values only work on "
                   "AcPfNrSession's single-system solve, and even there "
                   "MaxDiagProduct/Auto have been observed to silently produce NaN.")
    .def_readwrite("diagnostics_config", &ContingencyAnalysisSession::diagnostics_config_,
                   "DiagnosticsConfig: the diagnostics of the next run (a new driver when it changes).")
    .def_readwrite("own_lu_config", &ContingencyAnalysisSession::own_lu_config_,
                   "OwnLuConfig: linear_solver='own_lu's options (fields not given: their variables). "
                   "Takes effect on the next run (a new driver when it changes).")
    .def_readwrite("linear_solver", &ContingencyAnalysisSession::linear_solver_,
                   "LinearSolver: who factorizes and solves the batch Jacobians (Cudss, or OwnLu: "
                   "the batched LU of our own, its order chosen on the host from reordering_alg). "
                   "The base case stays on cuDSS. Takes effect on the next run() (a new driver)")
    .def_readwrite("ir_n_steps", &ContingencyAnalysisSession::ir_n_steps_,
                   "CUDSS_CONFIG_IR_N_STEPS: steps of cuDSS iterative refinement per "
                   "batch SOLVE (int >= 0, 0 = none; forward and adjoint). Takes effect on "
                   "the next run() (a new driver); the base case keeps the construction value.")
    .def_readwrite("pivot_epsilon_alg", &ContingencyAnalysisSession::pivot_epsilon_alg_,
                   "CUDSS_CONFIG_PIVOT_EPSILON_ALG choice for the batch cuDSS "
                   "ANALYSIS (PivotEpsilonAlg enum; takes effect on the next "
                   "run(), which always reruns ANALYSIS).")
    .def_readwrite("scaling_max_voltage_change",
                   &ContingencyAnalysisSession::scaling_max_voltage_change_,
                   "NR step-scaling (mirrors lightsim2grid's own "
                   "MaxVoltageChangeScalingPolicy); takes effect on the next "
                   "run(). Each batch slot (contingency/scenario) gets its own "
                   "alpha from its own max|dtheta|/max|dvm|, not one alpha "
                   "shared across the whole chunk -- a 'hard' scenario is "
                   "damped on its own terms. Off by default.")
    .def_readwrite("max_dVa", &ContingencyAnalysisSession::max_dVa_,
                   "MaxVoltageChangeScalingPolicy max angle step (rad); only "
                   "meaningful with scaling_max_voltage_change=True.")
    .def_readwrite("max_dVm", &ContingencyAnalysisSession::max_dVm_,
                   "MaxVoltageChangeScalingPolicy max voltage-magnitude step "
                   "(pu); only meaningful with scaling_max_voltage_change=True.")
    .def_readwrite("handle_disconnected_grid",
                   &ContingencyAnalysisSession::handle_disconnected_grid_,
                   "When True, a contingency that splits the grid is solved on its "
                   "largest connected component (the rest reported as NaN) instead "
                   "of being skipped; contingencies stranding the angle reference or "
                   "a controller bus are still skipped. Incompatible with the "
                   "'direct_base_case_factors' strategy. Takes effect on the next run().")
    .def_property("auto_reference_slack",
                  &ContingencyAnalysisSession::get_auto_reference_slack, &ContingencyAnalysisSession::set_auto_reference_slack,
                  "With handle_disconnected_grid and the distributed slack, make the angle "
                  "reference the bus the fewest rows strand (the grid's own reference when it is "
                  "one of them, else the grid's rule among them) -- lightsim2grid's batch rule, fewer rows "
                  "skipped for stranding it. A change moves the reference in the ledger and "
                  "rebuilds the base state; the solution is the same up to a constant angle "
                  "shift. Off by default at this level (the *GPU facades default to on).")
    .def_property("forced_reference_bus",
                  &ContingencyAnalysisSession::get_forced_reference_bus, &ContingencyAnalysisSession::set_forced_reference_bus,
                  "Solver bus kept as reference whatever the counts (-1: none); the bridge "
                  "sets it from LSGrid.set_angle_ref_bus.")
    .def("set_reference_rank", &ContingencyAnalysisSession::set_reference_rank, pybind11::arg("rank"),
                  "Per solver bus, its place in the grid's rule for an angle reference "
                  "(LSGrid.angle_ref_rule_among): the lowest wins among the buses the fewest rows "
                  "strand. The bridge sets it; empty: the lower bus id.")
    .def_property_readonly("reference_bus", &ContingencyAnalysisSession::reference_bus,
                  "The solver bus the current base state uses as angle reference (-1: none, "
                  "e.g. without the distributed slack).")
    .def_property("redistribute_slack",
                  &ContingencyAnalysisSession::get_redistribute_slack, &ContingencyAnalysisSession::set_redistribute_slack,
                  "Whether a contingency's island is redistributed (lightsim2grid PR #216): what a row loses -- the net injection of the island it cuts off with handle_disconnected_grid -- is first "
                  "shared on the remaining units of the distributed slack as OpenLoadFlow's "
                  "DistributedSlack outer loop does (proportionally to their weight, each "
                  "clamped to its [min_p, max_p] and never crossing 0 MW, a clamped unit leaving "
                  "the pool and that row's distributed slack), the solve then only sharing what "
                  "is left (the change in the losses) on the units that can still move. Off by "
                  "default; takes effect on the next run(). Needs set_slack_redistribution_data "
                  "(the bridge factory sets it) and the distributed slack.")
    .def("set_slack_redistribution_data", &ContingencyAnalysisSession::set_slack_redistribution_data,
         pybind11::arg("data"),
         "Hand in the SlackRedistributionData the redistribute_slack pre-pass needs (the "
         "slack participants with their limits, every generator's set-point, the shunts' "
         "active power per bus). Built from a solved lightsim2grid grid by "
         "_extract_slack_redistribution_data_from_lsgrid, or by hand in array mode.")
    .def_property_readonly("has_slack_redistribution_data",
                  &ContingencyAnalysisSession::has_slack_redistribution_data)
    .def("get_slack_redistribution_report", &ContingencyAnalysisSession::get_slack_redistribution_report,
         "SlackRedistributionReport of the last run(): per row (ORIGINAL order), what the "
         "redistribute_slack pre-pass shared and how (all zero with the option off).")
    // -------------------------------------------------------------------
    // compute_limit_violations: fused on-device per-chunk voltage/current/
    // divergence check (mirrors lightsim2grid's ContingencyAnalysis flag of
    // the same name). Off by default -- zero extra device memory or kernels
    // when unused.
    // -------------------------------------------------------------------
    .def_property("compute_limit_violations",
                  &ContingencyAnalysisSession::get_compute_limit_violations,
                  &ContingencyAnalysisSession::set_compute_limit_violations,
                  "When True, an extra per-contingency voltage/current/divergence "
                  "check runs fused into each chunk's solve (see set_limits()), "
                  "writing only a bounded compact buffer (never the full dense "
                  "V_results/or_amps/ex_amps). Changing this value clears any "
                  "previously computed violation results. Default False. Takes "
                  "effect on the next run().")
    .def("set_limits", &ContingencyAnalysisSession::set_limits,
         pybind11::arg("bus_vmin_kv"), pybind11::arg("bus_vmax_kv"),
         pybind11::arg("branch_limit_a1_ka"), pybind11::arg("branch_limit_a2_ka"),
         pybind11::arg("n_lines"),
         "Configure per-bus voltage (kV, solver numbering) and per-branch "
         "current (kA, lines-then-trafos) limits for compute_limit_violations. "
         "NaN = not configured for that element (matches lightsim2grid's "
         "convention). Required before run() when compute_limit_violations is "
         "True. n_lines splits the lines-then-trafos branch ordering for "
         "LimitViolation element_type/element_id de-concatenation.")
    .def_readwrite("violation_tol", &ContingencyAnalysisSession::violation_tol_,
                   "Residual tolerance for the fused kernel's DIVERGED check "
                   "(independent of tol_base). Takes effect on the next run().")
    .def_property("violation_rel_tol",
                  [](const ContingencyAnalysisSession& s) { return s.violation_rel_tol_; },
                  [](ContingencyAnalysisSession& s, double v) {
                      if (!(v >= 0. && v < 1.))
                          throw std::invalid_argument(
                              "violation_rel_tol must be a real number in [0, 1[");
                      s.violation_rel_tol_ = v;
                  },
                  "Relative margin a value must clear past its limit to be reported "
                  "(lightsim2grid's violation_rel_tol, default 1e-9): CURRENT when "
                  "ka > limit*(1+tol), HIGH_VOLTAGE when v > vmax*(1+tol), LOW_VOLTAGE "
                  "when v < vmin*(1-tol), so a value on its limit up to rounding is not "
                  "reported. 0 = bare strict comparisons. Takes effect on the next run().")
    .def_property("violation_capacity",
                  [](const ContingencyAnalysisSession& s) { return s.violation_capacity_; },
                  [](ContingencyAnalysisSession& s, int k) {
                      if (k < 1)
                          throw pybind11::value_error("violation_capacity must be >= 1, got " + std::to_string(k));
                      s.violation_capacity_ = k;
                  },
                   "Violation records kept per contingency AND per type (K): the K "
                   "most severe CURRENT, LOW_VOLTAGE and HIGH_VOLTAGE ones, by "
                   "|value/limit - 1|, each type sorted most severe first. Bounds "
                   "the compact output at n_contingencies * 3 * K regardless of grid "
                   "size. Takes effect on the next run(); default 16.")
    .def("get_violation_element_type", &ContingencyAnalysisSession::get_violation_element_type,
         "(n_contingencies * 3 * violation_capacity,) int: 0=BUS,1=LINE,2=TRAFO per slot.")
    .def("get_violation_element_id",   &ContingencyAnalysisSession::get_violation_element_id,
         "(n_contingencies * 3 * violation_capacity,) int: grid-model bus id for BUS "
         "(solver numbering); local (own-type, 0-based) id for LINE/TRAFO; -1 for DIVERGED.")
    .def("get_violation_side",         &ContingencyAnalysisSession::get_violation_side,
         "(n_contingencies * 3 * violation_capacity,) int: 0 for BUS/DIVERGED; 1 or 2 for LINE/TRAFO.")
    .def("get_violation_type",         &ContingencyAnalysisSession::get_violation_type,
         "(n_contingencies * 3 * violation_capacity,) int: "
         "0=LOW_VOLTAGE,1=HIGH_VOLTAGE,2=CURRENT,3=DIVERGED per slot.")
    .def("get_violation_value",        &ContingencyAnalysisSession::get_violation_value,
         "(n_contingencies * 3 * violation_capacity,) float: value reached "
         "(kV for voltage, kA for current, residual for DIVERGED).")
    .def("get_violation_limit",        &ContingencyAnalysisSession::get_violation_limit,
         "(n_contingencies * 3 * violation_capacity,) float: limit that was "
         "violated (kV, kA, or tol for DIVERGED).")
    .def("get_violation_count",        &ContingencyAnalysisSession::get_violation_count,
         "(n_contingencies,) int: -1 = not simulated (disconnected/masked-skip), "
         "else number of valid slots in [0, 3 * violation_capacity].")
    .def("get_violation_truncated",    &ContingencyAnalysisSession::get_violation_truncated,
         "(n_contingencies,) int (0/1): 1 if more than violation_capacity "
         "violations of one type were found for that contingency (records clamped "
         "to the most severe; the exact per-type totals are get_violation_count_*()).")
    .def("get_violation_count_low_voltage", &ContingencyAnalysisSession::get_violation_count_low_voltage,
         "(n_contingencies,) int: -1 = not simulated, else the TRUE, uncapped "
         "count of LOW_VOLTAGE violations (independent of violation_capacity, "
         "unlike get_violation_count()).")
    .def("get_violation_count_high_voltage", &ContingencyAnalysisSession::get_violation_count_high_voltage,
         "(n_contingencies,) int: -1 = not simulated, else the TRUE, uncapped "
         "count of HIGH_VOLTAGE violations.")
    .def("get_violation_count_current", &ContingencyAnalysisSession::get_violation_count_current,
         "(n_contingencies,) int: -1 = not simulated, else the TRUE, uncapped "
         "count of CURRENT violations (both sides combined).")
    // -------------------------------------------------------------------
    // Zero-copy DLPack exporters.
    // The returned capsule aliases live device memory; calling run() again
    // overwrites it in place.  Clone the tensor before a subsequent run()
    // if a snapshot is needed.
    // -------------------------------------------------------------------
    .def("v_base_dlpack",    &export_v_base_dlpack,
         "Export base-case voltages as DLPack capsule, shape [n_bus].\n"
         "Syncs the base-case stream before returning.")
    .def("v_results_dlpack", &export_v_results_dlpack,
         "Export batch voltages as DLPack capsule, shape [n_contingencies, n_bus].\n"
         "Requires run() to have been called.  Syncs the solver stream.");

  // -----------------------------------------------------------------
  // InjectionSweepSession — stateful batched-injection PF solver.
  // Base-case NR runs once at construction; set_injections() + run() may be
  // called repeatedly to sweep different injection sets reusing that base.
  // -----------------------------------------------------------------
  bind_physical_checks(pybind11::class_<InjectionSweepSession,
                   std::shared_ptr<InjectionSweepSession>>(
      m, "InjectionSweepSession",
      "Stateful GPU batched-injection power flow solver (low-level binding).\n\n"
      "Solves the base case once at construction; set_injections() + run() may "
      "be called repeatedly to sweep different (P, Q) injection sets reusing "
      "that base case. Prefer the Python facade "
      ":class:`gpusim2grid.InjectionSweepGPU`."))
    .def(pybind11::init(
           [](const Eigen::SparseMatrix<eigen_cplx_type>& Ybus,
              Eigen::Ref<const CplxVect>                  Vinit,
              Eigen::Ref<const CplxVect>                  Sbus,
              Eigen::Ref<const Eigen::VectorXi>           slack_ids,
              Eigen::Ref<const RealVect>                  slack_weights,
              Eigen::Ref<const Eigen::VectorXi>           pv,
              Eigen::Ref<const Eigen::VectorXi>           pq,
              int batch_size, int nb_iter, int max_iter_base, double tol_base,
              int device, bool presolved_v, ReorderingAlg reordering_alg,
              MatchingAlg matching_alg, PivotEpsilonAlg pivot_epsilon_alg, int ir_n_steps,
              bool debug_base_case, bool scaling_max_voltage_change,
              double max_dVa, double max_dVm) {
               pybind11::gil_scoped_release nogil;  // base-case solve
               return std::make_shared<InjectionSweepSession>(
                   Ybus, Vinit, Sbus, slack_ids, slack_weights, pv, pq,
                   batch_size, nb_iter, max_iter_base, tol_base, device,
                   /*ledger=*/nullptr, presolved_v,
                   reordering_alg, matching_alg, pivot_epsilon_alg, ir_n_steps,
                   debug_base_case,
                   scaling_max_voltage_change, max_dVa, max_dVm);
           }),
         pybind11::arg("Ybus"),
         pybind11::arg("Vinit"),
         pybind11::arg("Sbus"),
         pybind11::arg("slack_ids"),
         pybind11::arg("slack_weights"),
         pybind11::arg("pv"),
         pybind11::arg("pq"),
         pybind11::arg("batch_size"),
         pybind11::arg("nb_iter"),
         pybind11::arg("max_iter_base") = 10,
         pybind11::arg("tol_base")      = 1e-6,
         pybind11::arg("device")        = -1,
         pybind11::arg("presolved_v")   = false,
         pybind11::arg("reordering_alg") = ReorderingAlg::Default,
         pybind11::arg("matching_alg") = MatchingAlg::None,
         pybind11::arg("pivot_epsilon_alg") = PivotEpsilonAlg::Default,
         pybind11::arg("ir_n_steps") = 0,
         pybind11::arg("debug_base_case") = false,
         pybind11::arg("scaling_max_voltage_change") = false,
         pybind11::arg("max_dVa") = 0.5,
         pybind11::arg("max_dVm") = 0.1,
         "Construct and solve the base case. Arguments match "
         "ContingencyAnalysisSession, except batch_size counts injection "
         "scenarios per GPU chunk.")
    .def("set_injections",
         &InjectionSweepSession::set_injections,
         pybind11::arg("p_mw"),
         pybind11::arg("q_mvar"),
         pybind11::arg("sn_mva"),
         "Store the (n_scenarios × n_bus) MW / MVAr injection arrays "
         "(converted to per-unit on run()). May be called repeatedly.")
    .def("set_gen_p_targets", &InjectionSweepSession::set_gen_p_targets, pybind11::arg("targets"),
         "Per-row active set-points of the machines of the active-power plan (set_gen_p_capability): (n_rows x n_entries) float64, one column per entry of the plan in its order, MW in the GENERATOR convention, NaN = keep the grid's own; row-aligned with set_injections. What a row's generator produces is ITS target plus its share of the slack, and only the caller knows that target (the *GPU facades fill it from set_injections_from_elements' gen_p). Left unset, every row is checked against the base set-points. An empty array drops them. Taken into account at the next run().")
    .def("set_gen_pv_release_targets", &InjectionSweepSession::set_gen_pv_release_targets, pybind11::arg("targets"),
         "Per-row voltage targets of the flagged machines of the release plan (set_gen_pv_release_capability): (n_rows x n_entries) float64, one column per entry of the plan in its order, pu, NaN = keep the grid's own; row-aligned with set_injections. The target a flagged PQ machine would hold if released (the *GPU facades fill it from set_gen_v). Left unset, every row is checked against the grid's targets. An empty array drops them. Taken into account at the next run().")
    .def("set_gen_v",
         &InjectionSweepSession::set_gen_v,
         pybind11::arg("gen_v"),
         pybind11::arg("gen_bus"),
         "Per-scenario generator target voltage magnitude (vm_pu, NOT kV), "
         "(n_scenarios x n_gen). Does NOT feed Sbus. gen_bus[g] is the "
         "AC-solver bus generator g REGULATES (-1: none). When that bus is "
         "Vm-fixed (is_vm_fixed_bus) |V| is re-seeded there before the solve "
         "(lightsim2grid's modify_gen_v / set_vm); when a VoltageControl group "
         "regulates it (vc_group_of_bus) the value is that group's per-row "
         "v_set. Any other column is ignored; NaN entries leave that (row, "
         "gen) untouched.")
    .def_property_readonly("is_vm_fixed_bus", &InjectionSweepSession::is_vm_fixed_bus,
         "(n_bus,) 0/1: pv or slack bus without a |V| unknown -- a gen_v "
         "column regulating it re-seeds |V| there.")
    .def_property_readonly("vc_group_of_bus", &InjectionSweepSession::vc_group_of_bus,
         "(n_bus,) int: VoltageControl group regulating the bus, -1 for none -- "
         "a gen_v column regulating it sets that group's per-row v_set.")
    .def_property_readonly("vc_group_has_fixed_member", &InjectionSweepSession::vc_group_has_fixed_member,
         "(n_groups,) 0/1: the group holds a member no gen_v column can move "
         "(SVC, hvdc converter station), pinning its v_set.")
    .def_property_readonly("vc_v_set", &InjectionSweepSession::vc_v_set,
         "(n_groups,) float: base VoltageControl set-points (pu).")
    .def("set_branch_data",
         &InjectionSweepSession::set_branch_data,
         pybind11::arg("branch_from"),
         pybind11::arg("branch_to"),
         pybind11::arg("yff_eff"),
         pybind11::arg("yft_eff"),
         pybind11::arg("ytf_eff"),
         pybind11::arg("ytt_eff"),
         pybind11::arg("bus_vn_kv"),
         pybind11::arg("sn_mva"),
         "Store π-model branch admittances. Must be called before compute_flows().")
    .def("run",            &InjectionSweepSession::run,
         pybind11::call_guard<pybind11::gil_scoped_release>(),
         "Solve all injection scenarios. Fills the device-side voltage and "
         "residual buffers. Requires set_injections() first.")
    .def("compute_flows",  &InjectionSweepSession::compute_flows,
         pybind11::call_guard<pybind11::gil_scoped_release>(),
         "Compute branch flows for all scenarios from d_V_results. "
         "Requires run() and set_branch_data() to have been called.")
    .def("get_V_results",  &InjectionSweepSession::get_V_results,
         pybind11::call_guard<pybind11::gil_scoped_release>(),
         "Copy batch voltages to host: (n_scenarios * n_bus,) complex128.")
    .def("get_residuals",  &InjectionSweepSession::get_residuals,
         "Copy per-scenario ||F||inf residuals to host: (n_scenarios,) float64.")
    .def("get_row_iterations", &InjectionSweepSession::get_row_iterations,
         "(n_scenarios,) int: Newton iterations each row ran in the last run().")
    .def_property_readonly("has_outer_model", &InjectionSweepSession::has_outer_model,
                   "Whether the outer loops (lightsim2grid's NROuter_* ones) decide on every row.")
    .def("get_outer_results", [](const InjectionSweepSession& s) {
            const outer::OuterHook* m = s.outer_model();
            if (m == nullptr)
                throw std::runtime_error("no outer loops on this session");
            std::vector<outer::RowResult> out;
            for (int r = 0; r < m->n_rows(); ++r) out.push_back(m->full_row_result(r));
            return out;
        },
        "Per row (original order), the outcome of its outer loops after the last run() "
        "(lightsim2grid's OuterRowResult).")
    .def("set_outer_gen_p_rows",
         [](InjectionSweepSession& s,
            pybind11::array_t<double, pybind11::array::c_style | pybind11::array::forcecast> gen_p) {
             // one copy of the buffer (a list of floats is still taken, converted by numpy)
             s.set_outer_gen_p_rows(std::vector<double>(gen_p.data(), gen_p.data() + gen_p.size()));
         },
         pybind11::arg("gen_p"),
         "The rows' generator targets (MW, an (n_rows, n_gen) float64 array or its row-major "
         "flattening; empty: the grid's), what their outer loops start from.")
    .def("get_row_status", &InjectionSweepSession::get_row_status,
         "(n_scenarios,) int: RowStatus of each row in the last run().")
    .def("get_or_amps",    &InjectionSweepSession::get_or_amps,
         pybind11::call_guard<pybind11::gil_scoped_release>(),
         "Copy origin-terminal ampere flows to host: (n_scenarios * n_branches,). "
         "Requires compute_flows().")
    .def("get_ex_amps",    &InjectionSweepSession::get_ex_amps,
         pybind11::call_guard<pybind11::gil_scoped_release>(),
         "Copy extremity-terminal ampere flows to host: (n_scenarios * n_branches,). "
         "Requires compute_flows().")
    .def("set_run_options", &InjectionSweepSession::set_run_options, pybind11::arg("records"),
         pybind11::arg("warnings") = std::vector<std::string>{},
         "Store the run options report (list[OptionRecord], list[str]) in the last run's timings "
         "(gpusim2grid._options; see effective_options() on the facades).")
    .def("collect_diagnostics", &InjectionSweepSession::collect_diagnostics,
         "list[DiagnosticEntry]: the last run's diagnostics, taken from the batch solvers and the "
         "outer-loop model (their counters reset) and stored in the timings. Call once, right after run().")
    .def("get_linear_solver_applied", &InjectionSweepSession::get_linear_solver_applied,
         "LinearSolverApplied: what the live driver's forward solver does (valid = False "
         "before the first run).")
    .def("get_timings",    &InjectionSweepSession::get_timings,
         "Return the :class:`BatchTimings` from the most recent run().")
    .def_property_readonly("n_scenarios", &InjectionSweepSession::n_scenarios,
         "Number of injection scenarios in the current set.")
    .def_property_readonly("n_bus",       &InjectionSweepSession::n_bus,
         "Number of buses in the grid.")
    .def_property_readonly("n_branches",  &InjectionSweepSession::n_branches,
         "Number of branches (lines + trafos); available after set_branch_data().")
    .def_readonly("driver_build_counter", &InjectionSweepSession::driver_build_counter_,
        "Batch drivers built so far. run() keeps the driver (allocations, cuDSS "
        "ANALYSIS, factorization state) while the settings it was built with "
        "and the scenario count are unchanged, so this only grows when one of them changed.")
    .def_readwrite("batch_size", &InjectionSweepSession::batch_size_,
                   "Scenarios per GPU chunk (takes effect on the next run())")
    .def_readonly("used_batch_size", &InjectionSweepSession::used_batch_size_,
                   "Batch size effectively used during the last run()")
    .def_readwrite("nb_iter",    &InjectionSweepSession::nb_iter_,
                   "Chunked: NR iterations every row runs. Continuous: each row's iteration "
                   "budget (takes effect on the next run())")
    .def_readwrite("scheduling", &InjectionSweepSession::scheduling_,
                   "BatchScheduling (takes effect on the next run())")
    .def_readwrite("nb_iter_per_round", &InjectionSweepSession::nb_iter_per_round_,
                   "Continuous scheduling: NR iterations between two convergence checks "
                   "(takes effect on the next run())")
    .def_readwrite("tail_config", &InjectionSweepSession::tail_config_,
                   "TailConfig: the continuous tail's settings, cuDSS's and the own LU's (the run "
                   "uses its linear solver's). Takes effect on the next run(), no new driver")
    .def("get_tail_applied", &InjectionSweepSession::get_tail_applied,
         "TailApplied: what the live driver's last run did with its continuous tail "
         "(valid = False before the first run)")
    .def("calibrate_tail_cudss",
         [](InjectionSweepSession& s, int n_repeat, int batch_size, int group_size) {
             return calibrate_tail_cudss(*s.base_state_, batch_size > 0 ? batch_size : s.batch_size_,
                                         group_size > 0 ? group_size : s.tail_config_.cudss.group_size,
                                         n_repeat, s.reordering_alg_, s.matching_alg_,
                                         s.pivot_epsilon_alg_, s.ir_n_steps_);
         },
         pybind11::call_guard<pybind11::gil_scoped_release>(),
         pybind11::arg("n_repeat") = 5, pybind11::arg("batch_size") = -1, pybind11::arg("group_size") = -1,
         "Measure a cudss_tail nb_groups for this session: REFACTORIZATION + SOLVE of the "
         "base case's J with cuDSS on a handle of batch_size matrices (-1: the session's) "
         "and on one of group_size matrices (-1: tail_config.cudss.group_size), n_repeat "
         "times each (TailCalibration). Sets nothing. Allocates batch_size systems and "
         "their factors while it runs.")
    .def_readwrite("tol", &InjectionSweepSession::tol_,
                   "A row has converged when ||F||inf < tol: decides when it leaves "
                   "(continuous) and its RowStatus (both schedules). Takes effect on the next run()")
    .def_readwrite("refactor_period", &InjectionSweepSession::refactor_period_,
                   "Refactor period N for DirectRefactorEveryN strategy (takes effect on the next run())")
    .def_readwrite("strategy_type", &InjectionSweepSession::strategy_type_,
                   "Linear-solve strategy (ContingencySolverType enum; takes effect on the next run())")
    .def_readwrite("reordering_alg", &InjectionSweepSession::reordering_alg_,
                   "CUDSS_CONFIG_REORDERING_ALG choice for the batch cuDSS ANALYSIS "
                   "(ReorderingAlg enum; takes effect on the next run(), which always "
                   "reruns ANALYSIS). NOTE: cuDSS rejects BtfColamd/Colamd with "
                   "CUDSS_STATUS_NOT_SUPPORTED when CUDSS_CONFIG_UBATCH_SIZE is also "
                   "set (this session's batch mode) -- only Default/Amd/"
                   "NestedDissection/NoReordering are supported here; BtfColamd/Colamd "
                   "work only on AcPfNrSession's single-system solve.")
    .def_readwrite("matching_alg", &InjectionSweepSession::matching_alg_,
                   "CUDSS_CONFIG_MATCHING_ALG choice for the batch cuDSS ANALYSIS "
                   "(MatchingAlg enum; takes effect on the next run(), which always "
                   "reruns ANALYSIS). NOTE: cuDSS rejects EVERY non-default value "
                   "(CUDSS_STATUS_NOT_SUPPORTED) when CUDSS_CONFIG_UBATCH_SIZE is "
                   "also set (this session's batch mode) -- only NoMatching (the "
                   "default) works here. The other values only work on "
                   "AcPfNrSession's single-system solve, and even there "
                   "MaxDiagProduct/Auto have been observed to silently produce NaN.")
    .def_readwrite("diagnostics_config", &InjectionSweepSession::diagnostics_config_,
                   "DiagnosticsConfig: the diagnostics of the next run (a new driver when it changes).")
    .def_readwrite("own_lu_config", &InjectionSweepSession::own_lu_config_,
                   "OwnLuConfig: linear_solver='own_lu's options (fields not given: their variables). "
                   "Takes effect on the next run (a new driver when it changes).")
    .def_readwrite("linear_solver", &InjectionSweepSession::linear_solver_,
                   "LinearSolver: who factorizes and solves the batch Jacobians (Cudss, or OwnLu: "
                   "the batched LU of our own, its order chosen on the host from reordering_alg). "
                   "The base case stays on cuDSS. Takes effect on the next run() (a new driver)")
    .def_readwrite("ir_n_steps", &InjectionSweepSession::ir_n_steps_,
                   "CUDSS_CONFIG_IR_N_STEPS: steps of cuDSS iterative refinement per "
                   "batch SOLVE (int >= 0, 0 = none; forward and adjoint). Takes effect on "
                   "the next run() (a new driver); the base case keeps the construction value.")
    .def_readwrite("pivot_epsilon_alg", &InjectionSweepSession::pivot_epsilon_alg_,
                   "CUDSS_CONFIG_PIVOT_EPSILON_ALG choice for the batch cuDSS "
                   "ANALYSIS (PivotEpsilonAlg enum; takes effect on the next "
                   "run(), which always reruns ANALYSIS).")
    .def_readwrite("scaling_max_voltage_change",
                   &InjectionSweepSession::scaling_max_voltage_change_,
                   "NR step-scaling (mirrors lightsim2grid's own "
                   "MaxVoltageChangeScalingPolicy); takes effect on the next "
                   "run(). Each batch slot (scenario) gets its own alpha from "
                   "its own max|dtheta|/max|dvm|, not one alpha shared across "
                   "the whole chunk. Off by default.")
    .def_readwrite("max_dVa", &InjectionSweepSession::max_dVa_,
                   "MaxVoltageChangeScalingPolicy max angle step (rad); only "
                   "meaningful with scaling_max_voltage_change=True.")
    .def_readwrite("max_dVm", &InjectionSweepSession::max_dVm_,
                   "MaxVoltageChangeScalingPolicy max voltage-magnitude step "
                   "(pu); only meaningful with scaling_max_voltage_change=True.")
    // -------------------------------------------------------------------
    // Zero-copy DLPack exporters.
    // -------------------------------------------------------------------
    .def("v_base_dlpack",    &export_v_base_dlpack_inj,
         "Export base-case voltages as DLPack capsule, shape [n_bus].\n"
         "Syncs the base-case stream before returning.")
    .def("v_results_dlpack", &export_v_results_dlpack_inj,
         "Export batch voltages as DLPack capsule, shape [n_scenarios, n_bus].\n"
         "Requires run() to have been called.  Syncs the solver stream.");

  // -----------------------------------------------------------------
  // ScenarioSweepSession — stateful row-aligned combined topology +
  // injection sweep. Base-case NR runs once at construction; set_branch_data()
  // + set_injections() (+ optional set_topology()) + run() may be called
  // repeatedly reusing that base.
  // -----------------------------------------------------------------
  bind_physical_checks(pybind11::class_<ScenarioSweepSession,
                   std::shared_ptr<ScenarioSweepSession>>(
      m, "ScenarioSweepSession",
      "Stateful GPU row-aligned combined topology + injection sweep "
      "(low-level binding). Row i of the injection matrices is solved "
      "together with row i of set_topology()'s branch-trip lists, "
      "independently of every other row. Solves the base case once at "
      "construction. Prefer the Python facade "
      ":class:`gpusim2grid.ScenarioSweepGPU`.\n\n"
      "A scenario whose topology change disconnects the grid is skipped "
      "(NaN) unless handle_disconnected_grid is set, in which case it is "
      "solved on its largest connected component instead (masked buses "
      "reported as NaN) -- same convention as ContingencyAnalysisSession. "
      "compute_limit_violations enables the fused per-chunk voltage/current/"
      "divergence check, also mirroring ContingencyAnalysisSession."))
    .def(pybind11::init(
           [](const Eigen::SparseMatrix<eigen_cplx_type>& Ybus,
              Eigen::Ref<const CplxVect>                  Vinit,
              Eigen::Ref<const CplxVect>                  Sbus,
              Eigen::Ref<const Eigen::VectorXi>           slack_ids,
              Eigen::Ref<const RealVect>                  slack_weights,
              Eigen::Ref<const Eigen::VectorXi>           pv,
              Eigen::Ref<const Eigen::VectorXi>           pq,
              int batch_size, int nb_iter, int max_iter_base, double tol_base,
              int device, bool presolved_v, ReorderingAlg reordering_alg,
              MatchingAlg matching_alg, PivotEpsilonAlg pivot_epsilon_alg, int ir_n_steps,
              bool debug_base_case, bool scaling_max_voltage_change,
              double max_dVa, double max_dVm) {
               pybind11::gil_scoped_release nogil;  // base-case solve
               return std::make_shared<ScenarioSweepSession>(
                   Ybus, Vinit, Sbus, slack_ids, slack_weights, pv, pq,
                   batch_size, nb_iter, max_iter_base, tol_base, device,
                   /*ledger=*/nullptr, presolved_v,
                   reordering_alg, matching_alg, pivot_epsilon_alg, ir_n_steps,
                   debug_base_case,
                   scaling_max_voltage_change, max_dVa, max_dVm);
           }),
         pybind11::arg("Ybus"),
         pybind11::arg("Vinit"),
         pybind11::arg("Sbus"),
         pybind11::arg("slack_ids"),
         pybind11::arg("slack_weights"),
         pybind11::arg("pv"),
         pybind11::arg("pq"),
         pybind11::arg("batch_size"),
         pybind11::arg("nb_iter"),
         pybind11::arg("max_iter_base") = 10,
         pybind11::arg("tol_base")      = 1e-6,
         pybind11::arg("device")        = -1,
         pybind11::arg("presolved_v")   = false,
         pybind11::arg("reordering_alg") = ReorderingAlg::Default,
         pybind11::arg("matching_alg") = MatchingAlg::None,
         pybind11::arg("pivot_epsilon_alg") = PivotEpsilonAlg::Default,
         pybind11::arg("ir_n_steps") = 0,
         pybind11::arg("debug_base_case") = false,
         pybind11::arg("scaling_max_voltage_change") = false,
         pybind11::arg("max_dVa") = 0.5,
         pybind11::arg("max_dVm") = 0.1,
         "Construct and solve the base case. Arguments match "
         "ContingencyAnalysisSession/InjectionSweepSession, except "
         "batch_size counts scenarios (injection + topology pairs) per GPU "
         "chunk.")
    .def("set_branch_data",
         &ScenarioSweepSession::set_branch_data,
         pybind11::arg("branch_from"),
         pybind11::arg("branch_to"),
         pybind11::arg("yff_eff"),
         pybind11::arg("yft_eff"),
         pybind11::arg("ytf_eff"),
         pybind11::arg("ytt_eff"),
         pybind11::arg("bus_vn_kv"),
         pybind11::arg("sn_mva"),
         "Store π-model branch admittances. Must be called before "
         "set_topology() and before compute_flows().")
    .def("set_injections",
         &ScenarioSweepSession::set_injections,
         pybind11::arg("p_mw"),
         pybind11::arg("q_mvar"),
         pybind11::arg("sn_mva"),
         "Store the (n_scenarios × n_bus) MW / MVAr injection arrays "
         "(converted to per-unit on run()). Fixes n_scenarios. May be "
         "called repeatedly.")
    .def("set_gen_p_targets", &ScenarioSweepSession::set_gen_p_targets, pybind11::arg("targets"),
         "Per-row active set-points of the machines of the active-power plan (set_gen_p_capability): (n_rows x n_entries) float64, one column per entry of the plan in its order, MW in the GENERATOR convention, NaN = keep the grid's own; row-aligned with set_injections. What a row's generator produces is ITS target plus its share of the slack, and only the caller knows that target (the *GPU facades fill it from set_injections_from_elements' gen_p). Left unset, every row is checked against the base set-points. An empty array drops them. Taken into account at the next run().")
    .def("set_gen_pv_release_targets", &ScenarioSweepSession::set_gen_pv_release_targets, pybind11::arg("targets"),
         "Per-row voltage targets of the flagged machines of the release plan (set_gen_pv_release_capability): (n_rows x n_entries) float64, one column per entry of the plan in its order, pu, NaN = keep the grid's own; row-aligned with set_injections. The target a flagged PQ machine would hold if released (the *GPU facades fill it from set_gen_v). Left unset, every row is checked against the grid's targets. An empty array drops them. Taken into account at the next run().")
    .def("set_gen_v",
         &ScenarioSweepSession::set_gen_v,
         pybind11::arg("gen_v"),
         pybind11::arg("gen_bus"),
         "Per-scenario generator target voltage magnitude (vm_pu, NOT kV), "
         "(n_scenarios x n_gen). Does NOT feed Sbus. gen_bus[g] is the "
         "AC-solver bus generator g REGULATES (-1: none). When that bus is "
         "Vm-fixed (is_vm_fixed_bus) |V| is re-seeded there before the solve "
         "(lightsim2grid's modify_gen_v / set_vm); when a VoltageControl group "
         "regulates it (vc_group_of_bus) the value is that group's per-row "
         "v_set. Any other column is ignored; NaN entries leave that (row, "
         "gen) untouched.")
    .def("set_topology",
         &ScenarioSweepSession::set_topology,
         pybind11::arg("branch_ids_per_scenario"),
         "One branch-id list per scenario (lines-then-trafos, same "
         "convention as ContingencyAnalysisSession.build_contingencies), "
         "row-aligned with set_injections(). Requires set_branch_data() "
         "first. Optional: if never called, run() defaults every scenario "
         "to \"no branches tripped\" (a plain injection sweep).")
    .def("set_skipped_rows",
         [](ScenarioSweepSession& self,
            pybind11::array_t<bool, pybind11::array::c_style | pybind11::array::forcecast> mask) {
             if (mask.ndim() != 1)
                 throw std::runtime_error(
                     "ScenarioSweepSession::set_skipped_rows: mask must be 1-D (n_scenarios,)");
             const bool* p = mask.data();
             std::vector<char> m(static_cast<size_t>(mask.shape(0)));
             for (size_t i = 0; i < m.size(); ++i) m[i] = p[i] ? 1 : 0;
             self.set_skipped_rows(m);
         },
         pybind11::arg("mask"),
         "(n_scenarios,) bool, row-aligned with set_injections(): True drops "
         "that row from the batch as NOT SIMULATED (NaN voltage / residual, "
         "disconnected flag = 1, GRID/NOT_SIMULATED violation) without "
         "touching the graph -- e.g. two connected generators on one bus with "
         "different voltage set-points. Takes effect on the next run() (a warm "
         "source rebuild).")
    .def("clear_skipped_rows", &ScenarioSweepSession::clear_skipped_rows,
         "Drop any set_skipped_rows() mask.")
    .def_property_readonly("has_skipped_rows", &ScenarioSweepSession::has_skipped_rows)
    .def("set_contingency_shunts",
         [](ScenarioSweepSession& self,
            pybind11::array_t<bool, pybind11::array::c_style | pybind11::array::forcecast> mask) {
             if (mask.ndim() != 2)
                 throw std::runtime_error("ScenarioSweepSession::set_contingency_shunts: mask must be 2-D (n_scenarios, n_shunt)");
             ScenarioSweepSession::BoolMat m(static_cast<Eigen::Index>(mask.shape(0)), static_cast<Eigen::Index>(mask.shape(1)));
             auto r = mask.unchecked<2>();
             for (Eigen::Index i = 0; i < m.rows(); ++i)
                 for (Eigen::Index j = 0; j < m.cols(); ++j) m(i, j) = r(i, j);
             self.set_contingency_shunts(m);
         },
         pybind11::arg("mask"),
         "Per-row shunt contingency mask, shape (n_scenarios, n_shunt), dtype bool: True "
         "disconnects that shunt for that row (lightsim2grid's "
         "ScenarioSweep.set_contingency_shunts). Its diagonal Ybus coefficient joins the "
         "row's patch; refused with the outer loops for a shunt regulating a voltage. "
         "Needs a session built from a lightsim2grid grid.")
    .def("set_contingency_loads",
         [](ScenarioSweepSession& self,
            pybind11::array_t<bool, pybind11::array::c_style | pybind11::array::forcecast> mask) {
             if (mask.ndim() != 2)
                 throw std::runtime_error("ScenarioSweepSession::set_contingency_loads: mask must be 2-D (n_scenarios, n_load)");
             ScenarioSweepSession::BoolMat m(static_cast<Eigen::Index>(mask.shape(0)), static_cast<Eigen::Index>(mask.shape(1)));
             auto r = mask.unchecked<2>();
             for (Eigen::Index i = 0; i < m.rows(); ++i)
                 for (Eigen::Index j = 0; j < m.cols(); ++j) m(i, j) = r(i, j);
             self.set_contingency_loads(m);
         },
         pybind11::arg("mask"),
         "Per-row load contingency mask, shape (n_scenarios, n_load), dtype bool. The "
         "injection side (the load leaving Sbus) is the caller's job "
         "(ScenarioSweepGPU.set_contingency_loads does it in set_injections_from_elements); "
         "this is what the outer loops' view of the row reads.")
#define G2G_BIND_MORE_TRIP(NAME)                                                                          \
    .def("set_contingency_" #NAME,                                                                        \
         [](ScenarioSweepSession& self, pybind11::array_t<bool, pybind11::array::c_style> mask) {         \
             if (mask.ndim() != 2)                                                                        \
                 throw std::runtime_error("set_contingency_" #NAME ": the mask must be 2-D");             \
             ScenarioSweepSession::BoolMat m(static_cast<Eigen::Index>(mask.shape(0)),                    \
                                             static_cast<Eigen::Index>(mask.shape(1)));                   \
             auto r = mask.unchecked<2>();                                                                \
             for (Eigen::Index i = 0; i < m.rows(); ++i)                                                  \
                 for (Eigen::Index j = 0; j < m.cols(); ++j) m(i, j) = r(i, j);                           \
             self.set_contingency_##NAME(m);                                                              \
         }, pybind11::arg("mask"), "Per-row mask (n_scenarios, n_element), True = the row disconnects it.")
    G2G_BIND_MORE_TRIP(sgens)
    G2G_BIND_MORE_TRIP(storages)
    G2G_BIND_MORE_TRIP(svcs)
    G2G_BIND_MORE_TRIP(hvdcs)
#undef G2G_BIND_MORE_TRIP
    .def_property_readonly("has_element_trip_data", &ScenarioSweepSession::has_element_trip_data)
    .def("set_contingency_gens",
         [](ScenarioSweepSession& self,
            pybind11::array_t<bool, pybind11::array::c_style | pybind11::array::forcecast> mask) {
             if (mask.ndim() != 2)
                 throw std::runtime_error(
                     "ScenarioSweepSession::set_contingency_gens: mask must be 2-D "
                     "(n_scenarios, n_gen)");
             const auto n_rows = static_cast<Eigen::Index>(mask.shape(0));
             const auto n_cols = static_cast<Eigen::Index>(mask.shape(1));
             ScenarioSweepSession::BoolMat m(n_rows, n_cols);
             auto r = mask.unchecked<2>();
             for (Eigen::Index i = 0; i < n_rows; ++i)
                 for (Eigen::Index j = 0; j < n_cols; ++j)
                     m(i, j) = r(i, j);
             self.set_contingency_gens(m);
         },
         pybind11::arg("mask"),
         "Per-row generator contingency mask, shape (n_scenarios, n_gen), dtype "
         "bool: True disconnects that generator for that row (mirrors "
         "lightsim2grid's ScenarioSweep.set_contingency_gens). Labelling side "
         "only -- when the LAST generator locally regulating a bus is off, that "
         "bus turns PQ for the row (its reserved Q row is released; still-PV "
         "rows identity-pin it), and the distributed slack is re-weighted "
         "without the disconnected participants. The INJECTION side (the "
         "generator's P, and its target Q when it does not regulate voltage, "
         "leaving Sbus) is the caller's job: ScenarioSweepGPU."
         "set_injections_from_elements does it. The buses that need a reserved "
         "Vm column + Q equation are derived from the mask by the next run(), "
         "which rebuilds the base state (one base-case setup + cuDSS analysis) "
         "whenever that set changes. Raises for a generator regulating a "
         "remote bus or standing on a bus a control group holds, and in "
         "explicit-array (tuple) mode (no generator data).")
    .def("set_pv_pq_switches", &ScenarioSweepSession::set_pv_pq_switches,
         pybind11::arg("to_pq"), pybind11::arg("to_pv"),
         "Labelling side of one reactive-limit outer-loop pass, row-aligned with "
         "set_injections(): to_pq[r] the Vm-fixed buses (a local PV / slack bus "
         "outside any VoltageControl group) row r solves as PQ -- reserved like a "
         "generator contingency's, every other row keeping them PV --, to_pv[r] "
         "the (bus, |V| pu) pairs of PQ buses (outside any VoltageControl group) "
         "row r holds PV (Q row pinned, |V| re-seeded). The injection side is "
         "the caller's. A change is a warm source rebuild (plus a base-state "
         "rebuild when the reserved set changes).")
    .def("clear_pv_pq_switches", &ScenarioSweepSession::clear_pv_pq_switches,
         "Drop any set_pv_pq_switches() labelling.")
    .def("set_vc_controller_pins", &ScenarioSweepSession::set_vc_controller_pins,
         pybind11::arg("pins"),
         "The VoltageControl side of a reactive-limit outer-loop pass, row-aligned "
         "with set_injections(): pins[r] = [(controller index, Q pu, generator "
         "convention), ...] of the controllers row r holds at a fixed reactive "
         "injection (generators only): a controller's sharing row -- the group's "
         "voltage row for its first one -- is rewritten by value. A row holding a "
         "group's first controller must hold all of them (checked at run(), with "
         "the held controllers). A change is a warm source rebuild.")
    .def("clear_vc_controller_pins", &ScenarioSweepSession::clear_vc_controller_pins,
         "Drop any set_vc_controller_pins() data.")
    .def("set_vc_controller_releases", &ScenarioSweepSession::set_vc_controller_releases,
         pybind11::arg("releases"),
         "lightsim2grid's held controllers (set_hold_frozen_regulators) are pinned at "
         "their frozen output on every row; releases[r] lists the controller indices "
         "row r releases. A change is a warm source rebuild.")
    .def("clear_vc_controller_releases", &ScenarioSweepSession::clear_vc_controller_releases,
         "Drop any set_vc_controller_releases() data.")
    .def_property_readonly("vc_ctrl_held", &ScenarioSweepSession::vc_ctrl_held,
         "Per controller: 1 for a held one (lightsim2grid's set_hold_frozen_regulators).")
    .def_property_readonly("vc_ctrl_q_held", &ScenarioSweepSession::vc_ctrl_q_held,
         "Per controller: the frozen reactive output (pu, generator convention) a held one is pinned at.")
    .def_property_readonly("vc_ctrl_bus", &ScenarioSweepSession::vc_ctrl_bus,
         "Per VoltageControl controller: its solver bus.")
    .def_property_readonly("vc_ctrl_kind", &ScenarioSweepSession::vc_ctrl_kind,
         "Per controller: 0 GEN, 1 SVC, 2 / 3 hvdc station (side 1 / 2).")
    .def_property_readonly("vc_ctrl_group", &ScenarioSweepSession::vc_ctrl_group,
         "Per controller: its group.")
    .def_property_readonly("vc_ctrl_elem_id", &ScenarioSweepSession::vc_ctrl_elem_id,
         "Per controller: its id in its own container (the hvdc line id for a station).")
    .def_property_readonly("vc_grp_start", &ScenarioSweepSession::vc_grp_start,
         "Per group: its first controller.")
    .def_property_readonly("vc_grp_count", &ScenarioSweepSession::vc_grp_count,
         "Per group: its number of controllers.")
    .def_property_readonly("vc_reg_bus", &ScenarioSweepSession::vc_reg_bus,
         "Per group: the solver bus it regulates.")
    .def_property_readonly("has_pv_pq_switches", &ScenarioSweepSession::has_pv_pq_switches)
    .def("set_bus_q_row_skip",
         [](ScenarioSweepSession& self,
            pybind11::array_t<bool, pybind11::array::c_style | pybind11::array::forcecast> mask) {
             if (mask.ndim() != 2)
                 throw std::runtime_error(
                     "ScenarioSweepSession::set_bus_q_row_skip: mask must be 2-D (n_scenarios, n_check)");
             ScenarioSweepSession::BoolMat m(mask.shape(0), mask.shape(1));
             auto r = mask.unchecked<2>();
             for (Eigen::Index i = 0; i < m.rows(); ++i)
                 for (Eigen::Index j = 0; j < m.cols(); ++j) m(i, j) = r(i, j);
             self.set_bus_q_row_skip(m);
         },
         pybind11::arg("mask"),
         "(n_scenarios, n_check) bool: True leaves that entry of the reactive-"
         "capability plan unchecked on that row (a bus the outer loop switched "
         "to PQ at its limit there). An empty (0, 0) mask drops it.")
    .def("set_gen_pv_release_row_skip",
         [](ScenarioSweepSession& self,
            pybind11::array_t<bool, pybind11::array::c_style | pybind11::array::forcecast> mask) {
             if (mask.ndim() != 2)
                 throw std::runtime_error(
                     "ScenarioSweepSession::set_gen_pv_release_row_skip: mask must be 2-D "
                     "(n_scenarios, n_entries)");
             ScenarioSweepSession::BoolMat m(mask.shape(0), mask.shape(1));
             auto r = mask.unchecked<2>();
             for (Eigen::Index i = 0; i < m.rows(); ++i)
                 for (Eigen::Index j = 0; j < m.cols(); ++j) m(i, j) = r(i, j);
             self.set_gen_pv_release_row_skip(m);
         },
         pybind11::arg("mask"),
         "(n_scenarios, n_entries) bool: True leaves that entry of the release "
         "plan unchecked on that row (a machine the outer loop released there). "
         "An empty (0, 0) mask drops it.")
    .def("v_results_ptr", &ScenarioSweepSession::v_results_ptr,
         "Device pointer (int) of the last run's (n_scenarios, n_bus) voltages, 0 before run().")
    .def("residuals_ptr", &ScenarioSweepSession::residuals_ptr,
         "Device pointer (int) of the last run's (n_scenarios,) residuals, 0 before run().")
    // the source's buffer and its extent, read off the session itself at call
    // time: never a pointer handed in from Python
    .def("set_v_init_from",
         [](ScenarioSweepSession& self, const ContingencyAnalysisSession& src,
            const std::vector<int>& src_rows) {
             self.set_v_init_from_ptr(src.v_results_ptr(), src_rows, src.result_rows(), src.n_bus());
         },
         pybind11::arg("src"), pybind11::arg("src_rows"),
         "Per-row starting voltages, row-aligned with set_injections(): row i starts "
         "from row src_rows[i] of the last run() of src (a ContingencyAnalysisSession "
         "or a ScenarioSweepSession; a source row outside its rows is refused), "
         "copied at once; a non-finite entry starts from the base case. A hot change.")
    .def("set_v_init_from",
         [](ScenarioSweepSession& self, const ScenarioSweepSession& src,
            const std::vector<int>& src_rows) {
             self.set_v_init_from_ptr(src.v_results_ptr(), src_rows, src.result_rows(), src.n_bus());
         },
         pybind11::arg("src"), pybind11::arg("src_rows"))
    .def("clear_v_init", &ScenarioSweepSession::clear_v_init,
         "Drop set_v_init_from(): every row starts from the base-case voltages again.")
    .def_property_readonly("has_v_init", &ScenarioSweepSession::has_v_init)
    .def_property_readonly("dim_J", &ScenarioSweepSession::dim_J,
         "Augmented Jacobian dimension of the current base state (grows by "
         "one per reserved switchable Vm bus -- see set_contingency_gens).")
    .def("get_reserved_buses", &ScenarioSweepSession::get_reserved_buses,
         "Sorted AC-solver bus ids currently owning a reserved Vm column + Q "
         "equation for generator contingencies (empty unless run() derived "
         "some from set_contingency_gens' mask).")
    .def_property_readonly("has_gen_contingency", &ScenarioSweepSession::has_gen_contingency,
         "True once set_contingency_gens() has been called.")
    .def("get_row_pv_to_pq", &ScenarioSweepSession::get_row_pv_to_pq,
         "list[list[int]]: per scenario (original row order), the AC-solver "
         "buses the last run() turned PV->PQ because set_contingency_gens' "
         "mask took out every generator locally regulating them. All empty "
         "without a mask; empty before run().")
    .def("run",            &ScenarioSweepSession::run,
         pybind11::call_guard<pybind11::gil_scoped_release>(),
         "Solve all scenarios. Fills the device-side voltage and residual "
         "buffers. Requires set_injections() first. A scenario whose "
         "topology change disconnects the grid is skipped (NaN).")
    .def("compute_flows",  &ScenarioSweepSession::compute_flows,
         pybind11::call_guard<pybind11::gil_scoped_release>(),
         "Compute branch flows for all scenarios from d_V_results, zeroing "
         "each scenario's own tripped branches. Requires run() and "
         "set_branch_data() to have been called.")
    .def("get_V_results",  &ScenarioSweepSession::get_V_results,
         pybind11::call_guard<pybind11::gil_scoped_release>(),
         "Copy batch voltages to host: (n_scenarios * n_bus,) complex128.")
    .def("get_residuals",  &ScenarioSweepSession::get_residuals,
         "Copy per-scenario ||F||inf residuals to host: (n_scenarios,) float64.")
    .def("get_row_iterations", &ScenarioSweepSession::get_row_iterations,
         "(n_rows,) int: Newton iterations each row ran in the last run().")
    .def("get_batch_unsupported_reasons", &ScenarioSweepSession::get_batch_unsupported_reasons,
         "Per row, why the batch left it out (\"\": it did not), after run().")
    .def("more_trips_injection_delta", &ScenarioSweepSession::more_trips_injection_delta,
         "(dp_mw, dq_mvar), each (n_scenarios, n_bus): what the rows' tripped static generators, "
         "storage units, SVCs and hvdc stations add to their injection.")
    .def_property_readonly("has_more_trips", &ScenarioSweepSession::has_more_trips)
    .def("set_branch_param_blocks",
         [](ScenarioSweepSession& s, Eigen::Ref<const Eigen::VectorXi> rows,
            Eigen::Ref<const Eigen::VectorXi> branches,
            Eigen::Ref<const Eigen::Matrix<std::complex<double>, Eigen::Dynamic, 4, Eigen::RowMajor>> y,
            int n_rows) {
             if (y.rows() != rows.size())
                 throw std::invalid_argument("set_branch_param_blocks: y must have one row (y11 y12 y21 y22) per entry");
             // element by element: the Ref maps a strided array (a column slice of a wider one) as
             // it is, its rows not 4 apart
             std::vector<std::complex<double>> flat(static_cast<size_t>(y.size()));
             for (Eigen::Index k = 0; k < y.rows(); ++k)
                 for (Eigen::Index q = 0; q < 4; ++q) flat[static_cast<size_t>(4 * k + q)] = y(k, q);
             s.set_branch_param_blocks(std::vector<int>(rows.data(), rows.data() + rows.size()),
                                       std::vector<int>(branches.data(), branches.data() + branches.size()),
                                       flat, n_rows);
         },
         pybind11::arg("rows"), pybind11::arg("branches"), pybind11::arg("y"), pybind11::arg("n_rows"),
         "set_line_parameters / set_trafo_parameters (lightsim2grid PR #303): per entry, a row, a "
         "branch (lines then transformers) and the block its parameters STAMP there ((n, 4) "
         "complex: y11 y12 y21 y22 pu, Kron-reduced for the branch's end statuses -- what "
         "_branch_param_blocks gives). The row's Ybus is patched by value on the entries the "
         "branch has; its flows and current check read that block; a row tripping the branch "
         "ignores it. Replaces the previous set, empty clears it.")
    .def_property_readonly("has_branch_params", &ScenarioSweepSession::has_branch_params)
    .def("set_slack_weight_rows", &ScenarioSweepSession::set_slack_weight_rows,
         pybind11::arg("gen_ids"), pybind11::arg("gen_weights"), pybind11::arg("storage_ids"),
         pybind11::arg("storage_weights"),
         "set_gen_slack_weights / set_storage_slack_weights (lightsim2grid PR #303): per row, the raw "
         "distributed-slack weight of some units (container ids, one column each in an (n_rows, n_ids) "
         "matrix; NaN keeps the unit's own, 0 takes it out). The Jacobian's slack column changes by value "
         "only; run() refuses a positive weight to a unit on a bus that does not share the grid's slack. "
         "Both families empty clears it.")
    .def_property_readonly("has_slack_weight_rows", &ScenarioSweepSession::has_slack_weight_rows)
    .def("get_row_status", &ScenarioSweepSession::get_row_status,
         "(n_rows,) int: RowStatus of each row in the last run().")
    .def("get_or_amps",    &ScenarioSweepSession::get_or_amps,
         pybind11::call_guard<pybind11::gil_scoped_release>(),
         "Copy origin-terminal ampere flows to host: (n_scenarios * n_branches,). "
         "Requires compute_flows().")
    .def("get_ex_amps",    &ScenarioSweepSession::get_ex_amps,
         pybind11::call_guard<pybind11::gil_scoped_release>(),
         "Copy extremity-terminal ampere flows to host: (n_scenarios * n_branches,). "
         "Requires compute_flows().")
    .def("set_run_options", &ScenarioSweepSession::set_run_options, pybind11::arg("records"),
         pybind11::arg("warnings") = std::vector<std::string>{},
         "Store the run options report (list[OptionRecord], list[str]) in the last run's timings "
         "(gpusim2grid._options; see effective_options() on the facades).")
    .def("collect_diagnostics", &ScenarioSweepSession::collect_diagnostics,
         "list[DiagnosticEntry]: the last run's diagnostics, taken from the batch solvers and the "
         "outer-loop model (their counters reset) and stored in the timings. Call once, right after run().")
    .def("get_linear_solver_applied", &ScenarioSweepSession::get_linear_solver_applied,
         "LinearSolverApplied: what the live driver's forward solver does (valid = False "
         "before the first run).")
    .def("get_timings",    &ScenarioSweepSession::get_timings,
         "Return the :class:`BatchTimings` from the most recent run().")
    .def("get_disconnected", &ScenarioSweepSession::get_disconnected,
         "Per-scenario disconnected flag: (n_scenarios,) int, 1 == topology "
         "change islanded the grid (scenario skipped/NaN), 0 == solved. "
         "Empty before run() has been called.")
    .def_property_readonly("n_scenarios", &ScenarioSweepSession::n_scenarios,
         "Number of scenarios in the current set.")
    .def_property_readonly("n_bus",       &ScenarioSweepSession::n_bus,
         "Number of buses in the grid.")
    .def_property_readonly("n_branches",  &ScenarioSweepSession::n_branches,
         "Number of branches (lines + trafos); available after set_branch_data().")
    .def_readwrite("batch_size", &ScenarioSweepSession::batch_size_,
                   "Scenarios per GPU chunk (takes effect on the next run())")
    .def_readonly("used_batch_size", &ScenarioSweepSession::used_batch_size_,
                   "Batch size effectively used during the last run()")
    .def_readwrite("nb_iter",    &ScenarioSweepSession::nb_iter_,
                   "Chunked: NR iterations every row runs. Continuous: each row's iteration "
                   "budget (takes effect on the next run())")
    .def_readwrite("scheduling", &ScenarioSweepSession::scheduling_,
                   "BatchScheduling (takes effect on the next run())")
    .def_property_readonly("has_outer_model", &ScenarioSweepSession::has_outer_model,
                   "Whether the outer loops (lightsim2grid's NROuter_* ones) decide on every row.")
    .def("get_outer_trafo_blocks", [](const ScenarioSweepSession& s) {
            const outer::OuterHook* m = s.outer_model();
            if (m == nullptr)
                throw std::runtime_error("ScenarioSweepSession: no outer loops (build the session "
                                         "with _make_ss_outer_session_from_lsgrid)");
            std::vector<int> rows, trafos;
            std::vector<std::complex<double>> blocks;
            for (int r = 0; r < m->n_rows(); ++r) {
                std::vector<int> t;
                std::vector<double> b;
                m->row_trafo_blocks(r, t, b);
                for (size_t k = 0; k < t.size(); ++k) {
                    rows.push_back(r);
                    trafos.push_back(t[k]);
                    for (int q = 0; q < 4; ++q) blocks.emplace_back(b[8 * k + 2 * q], b[8 * k + 2 * q + 1]);
                }
            }
            return std::make_tuple(rows, trafos, blocks);
        },
        "(rows, trafo ids, blocks): the pi block (y11, y12, y21, y22, pu, 4 per entry, flat) of "
        "every transformer the outer loops left off the grid's taps in a row of the last run(), "
        "at its final taps (lightsim2grid's get_outer_trafo_admittances): what that row's flows "
        "are computed with")
    .def("get_outer_results", [](const ScenarioSweepSession& s) {
            const outer::OuterHook* m = s.outer_model();
            if (m == nullptr)
                throw std::runtime_error("ScenarioSweepSession: no outer loops (build the session "
                                         "with _make_ss_outer_session_from_lsgrid)");
            std::vector<outer::RowResult> out;
            for (int r = 0; r < m->n_rows(); ++r) out.push_back(m->full_row_result(r));
            return out;
        },
        "Per row (original order), the outcome of its outer loops after the last run() "
        "(lightsim2grid's OuterRowResult).")
    .def_readwrite("nb_iter_per_round", &ScenarioSweepSession::nb_iter_per_round_,
                   "Continuous scheduling: NR iterations between two convergence checks "
                   "(takes effect on the next run())")
    .def_readwrite("tail_config", &ScenarioSweepSession::tail_config_,
                   "TailConfig: the continuous tail's settings, cuDSS's and the own LU's (the run "
                   "uses its linear solver's). Takes effect on the next run(), no new driver")
    .def("get_tail_applied", &ScenarioSweepSession::get_tail_applied,
         "TailApplied: what the live driver's last run did with its continuous tail "
         "(valid = False before the first run)")
    .def("calibrate_tail_cudss",
         [](ScenarioSweepSession& s, int n_repeat, int batch_size, int group_size) {
             return calibrate_tail_cudss(*s.base_state_, batch_size > 0 ? batch_size : s.batch_size_,
                                         group_size > 0 ? group_size : s.tail_config_.cudss.group_size,
                                         n_repeat, s.reordering_alg_, s.matching_alg_,
                                         s.pivot_epsilon_alg_, s.ir_n_steps_);
         },
         pybind11::call_guard<pybind11::gil_scoped_release>(),
         pybind11::arg("n_repeat") = 5, pybind11::arg("batch_size") = -1, pybind11::arg("group_size") = -1,
         "Measure a cudss_tail nb_groups for this session: REFACTORIZATION + SOLVE of the "
         "base case's J with cuDSS on a handle of batch_size matrices (-1: the session's) "
         "and on one of group_size matrices (-1: tail_config.cudss.group_size), n_repeat "
         "times each (TailCalibration). Sets nothing. Allocates batch_size systems and "
         "their factors while it runs.")
    .def_readwrite("tol", &ScenarioSweepSession::tol_,
                   "A row has converged when ||F||inf < tol: decides when it leaves "
                   "(continuous) and its RowStatus (both schedules). Takes effect on the next run()")
    .def_readwrite("refactor_period", &ScenarioSweepSession::refactor_period_,
                   "Refactor period N for DirectRefactorEveryN strategy (takes effect on the next run())")
    .def_readwrite("strategy_type", &ScenarioSweepSession::strategy_type_,
                   "Linear-solve strategy (ContingencySolverType enum; takes effect on the next run())")
    .def_readwrite("reordering_alg", &ScenarioSweepSession::reordering_alg_,
                   "CUDSS_CONFIG_REORDERING_ALG choice for the batch cuDSS ANALYSIS "
                   "(ReorderingAlg enum; takes effect on the next run(), which always "
                   "reruns ANALYSIS). Only Default/Amd/NestedDissection/NoReordering "
                   "are supported here; BtfColamd/Colamd work only on AcPfNrSession's "
                   "single-system solve.")
    .def_readwrite("matching_alg", &ScenarioSweepSession::matching_alg_,
                   "CUDSS_CONFIG_MATCHING_ALG choice for the batch cuDSS ANALYSIS "
                   "(MatchingAlg enum; takes effect on the next run(), which always "
                   "reruns ANALYSIS). Only NoMatching (the default) works in this "
                   "session's batch mode.")
    .def_readwrite("diagnostics_config", &ScenarioSweepSession::diagnostics_config_,
                   "DiagnosticsConfig: the diagnostics of the next run (a new driver when it changes).")
    .def_readwrite("own_lu_config", &ScenarioSweepSession::own_lu_config_,
                   "OwnLuConfig: linear_solver='own_lu's options (fields not given: their variables). "
                   "Takes effect on the next run (a new driver when it changes).")
    .def_readwrite("linear_solver", &ScenarioSweepSession::linear_solver_,
                   "LinearSolver: who factorizes and solves the batch Jacobians (Cudss, or OwnLu: "
                   "the batched LU of our own, its order chosen on the host from reordering_alg). "
                   "The base case stays on cuDSS. Takes effect on the next run() (a new driver)")
    .def_readwrite("ir_n_steps", &ScenarioSweepSession::ir_n_steps_,
                   "CUDSS_CONFIG_IR_N_STEPS: steps of cuDSS iterative refinement per "
                   "batch SOLVE (int >= 0, 0 = none; forward and adjoint). Takes effect on "
                   "the next run() (a new driver); the base case keeps the construction value.")
    .def_readwrite("pivot_epsilon_alg", &ScenarioSweepSession::pivot_epsilon_alg_,
                   "CUDSS_CONFIG_PIVOT_EPSILON_ALG choice for the batch cuDSS "
                   "ANALYSIS (PivotEpsilonAlg enum; takes effect on the next "
                   "run(), which always reruns ANALYSIS).")
    .def_readwrite("scaling_max_voltage_change",
                   &ScenarioSweepSession::scaling_max_voltage_change_,
                   "NR step-scaling (mirrors lightsim2grid's own "
                   "MaxVoltageChangeScalingPolicy); takes effect on the next "
                   "run(). Each batch slot (scenario) gets its own alpha from "
                   "its own max|dtheta|/max|dvm|, not one alpha shared across "
                   "the whole chunk. Off by default.")
    .def_readwrite("max_dVa", &ScenarioSweepSession::max_dVa_,
                   "MaxVoltageChangeScalingPolicy max angle step (rad); only "
                   "meaningful with scaling_max_voltage_change=True.")
    .def_readwrite("max_dVm", &ScenarioSweepSession::max_dVm_,
                   "MaxVoltageChangeScalingPolicy max voltage-magnitude step "
                   "(pu); only meaningful with scaling_max_voltage_change=True.")
    .def_readwrite("handle_disconnected_grid",
                   &ScenarioSweepSession::handle_disconnected_grid_,
                   "When True, a scenario whose topology change splits the grid "
                   "is solved on its largest connected component (the rest "
                   "reported as NaN) instead of being skipped; scenarios "
                   "stranding the angle reference or a controller bus are still "
                   "skipped. Incompatible with the 'direct_base_case_factors' "
                   "strategy. Takes effect on the next run().")
    .def_property("auto_reference_slack",
                  &ScenarioSweepSession::get_auto_reference_slack, &ScenarioSweepSession::set_auto_reference_slack,
                  "With handle_disconnected_grid and the distributed slack, make the angle "
                  "reference the bus the fewest rows strand (the grid's own reference when it is "
                  "one of them, else the grid's rule among them) -- lightsim2grid's batch rule, fewer rows "
                  "skipped for stranding it. A change moves the reference in the ledger and "
                  "rebuilds the base state; the solution is the same up to a constant angle "
                  "shift. Off by default at this level (the *GPU facades default to on).")
    .def_property("forced_reference_bus",
                  &ScenarioSweepSession::get_forced_reference_bus, &ScenarioSweepSession::set_forced_reference_bus,
                  "Solver bus kept as reference whatever the counts (-1: none); the bridge "
                  "sets it from LSGrid.set_angle_ref_bus.")
    .def("set_reference_rank", &ScenarioSweepSession::set_reference_rank, pybind11::arg("rank"),
                  "Per solver bus, its place in the grid's rule for an angle reference "
                  "(LSGrid.angle_ref_rule_among): the lowest wins among the buses the fewest rows "
                  "strand. The bridge sets it; empty: the lower bus id.")
    .def_property_readonly("reference_bus", &ScenarioSweepSession::reference_bus,
                  "The solver bus the current base state uses as angle reference (-1: none, "
                  "e.g. without the distributed slack).")
    .def_property("redistribute_slack",
                  &ScenarioSweepSession::get_redistribute_slack, &ScenarioSweepSession::set_redistribute_slack,
                  "Whether a row's loss is redistributed (lightsim2grid PR #216): what a row loses -- the generators its generator contingency disconnects and the island it cuts off with handle_disconnected_grid -- is first "
                  "shared on the remaining units of the distributed slack as OpenLoadFlow's "
                  "DistributedSlack outer loop does (proportionally to their weight, each "
                  "clamped to its [min_p, max_p] and never crossing 0 MW, a clamped unit leaving "
                  "the pool and that row's distributed slack), the solve then only sharing what "
                  "is left (the change in the losses) on the units that can still move. Off by "
                  "default; takes effect on the next run(). Needs set_slack_redistribution_data "
                  "(the bridge factory sets it) and the distributed slack.")
    .def("set_slack_redistribution_data", &ScenarioSweepSession::set_slack_redistribution_data,
         pybind11::arg("data"),
         "Hand in the SlackRedistributionData the redistribute_slack pre-pass needs (the "
         "slack participants with their limits, every generator's set-point, the shunts' "
         "active power per bus). Built from a solved lightsim2grid grid by "
         "_extract_slack_redistribution_data_from_lsgrid, or by hand in array mode.")
    .def_property_readonly("has_slack_redistribution_data",
                  &ScenarioSweepSession::has_slack_redistribution_data)
    .def("get_slack_redistribution_report", &ScenarioSweepSession::get_slack_redistribution_report,
         "SlackRedistributionReport of the last run(): per row (ORIGINAL order), what the "
         "redistribute_slack pre-pass shared and how (all zero with the option off).")
    .def("set_external_slack_saturation", &ScenarioSweepSession::set_external_slack_saturation,
         pybind11::arg("sat_units_per_row"),
         "The redistribute_slack pre-pass run by the caller (BatchPowerFlow): per row, the "
         "units (indices into the SlackRedistributionData participants) it saturated, which "
         "leave that row's distributed slack. The caller's Sbus already carries the "
         "correction. Exclusive with redistribute_slack.")
    .def("clear_external_slack_saturation", &ScenarioSweepSession::clear_external_slack_saturation)
    .def("set_external_lost_p", &ScenarioSweepSession::set_external_lost_p,
         pybind11::arg("lost_p_mw"),
         "With the outer loops: what each row loses (MW, generator convention, NaN: nothing), "
         "measured by the caller (BatchPowerFlow), for the rows' DistributedSlack loop to share "
         "before their first solve. Exclusive with redistribute_slack.")
    .def("clear_external_lost_p", &ScenarioSweepSession::clear_external_lost_p)
    .def("preview_row_masks", &ScenarioSweepSession::preview_row_masks,
         pybind11::arg("branch_ids_per_row"),
         "(disconnected, masked buses per row) that these per-row branch trips would give, "
         "with this session's handle_disconnected_grid mode; host only, the session is "
         "untouched.")
    .def("set_gen_p_rows", &ScenarioSweepSession::set_gen_p_rows, pybind11::arg("gen_p"),
         "Per-row generator active set-points the redistribute_slack pre-pass reads (MW, "
         "(n_scenarios x n_gen) float64, row-aligned with set_injections): what a row "
         "disconnects, and where a participant starts from. An empty array = the grid's own "
         "(the *GPU facade fills it from set_injections_from_elements' gen_p).")
    // -------------------------------------------------------------------
    // compute_limit_violations: fused on-device per-chunk voltage/current/
    // divergence check (mirrors ContingencyAnalysisSession's flag of the
    // same name). Off by default -- zero extra device memory or kernels
    // when unused.
    // -------------------------------------------------------------------
    .def_property("compute_limit_violations",
                  &ScenarioSweepSession::get_compute_limit_violations,
                  &ScenarioSweepSession::set_compute_limit_violations,
                  "When True, an extra per-scenario voltage/current/divergence "
                  "check runs fused into each chunk's solve (see set_limits()), "
                  "writing only a bounded compact buffer (never the full dense "
                  "V_results/or_amps/ex_amps). Changing this value clears any "
                  "previously computed violation results. Default False. Takes "
                  "effect on the next run().")
    .def("set_limits", &ScenarioSweepSession::set_limits,
         pybind11::arg("bus_vmin_kv"), pybind11::arg("bus_vmax_kv"),
         pybind11::arg("branch_limit_a1_ka"), pybind11::arg("branch_limit_a2_ka"),
         pybind11::arg("n_lines"),
         "Configure per-bus voltage (kV, solver numbering) and per-branch "
         "current (kA, lines-then-trafos) limits for compute_limit_violations. "
         "NaN = not configured for that element (matches lightsim2grid's "
         "convention). Required before run() when compute_limit_violations is "
         "True. n_lines splits the lines-then-trafos branch ordering for "
         "LimitViolation element_type/element_id de-concatenation.")
    .def_readwrite("violation_tol", &ScenarioSweepSession::violation_tol_,
                   "Residual tolerance for the fused kernel's DIVERGED check "
                   "(independent of tol_base). Takes effect on the next run().")
    .def_property("violation_rel_tol",
                  [](const ScenarioSweepSession& s) { return s.violation_rel_tol_; },
                  [](ScenarioSweepSession& s, double v) {
                      if (!(v >= 0. && v < 1.))
                          throw std::invalid_argument(
                              "violation_rel_tol must be a real number in [0, 1[");
                      s.violation_rel_tol_ = v;
                  },
                  "Relative margin a value must clear past its limit to be reported "
                  "(lightsim2grid's violation_rel_tol, default 1e-9): CURRENT when "
                  "ka > limit*(1+tol), HIGH_VOLTAGE when v > vmax*(1+tol), LOW_VOLTAGE "
                  "when v < vmin*(1-tol), so a value on its limit up to rounding is not "
                  "reported. 0 = bare strict comparisons. Takes effect on the next run().")
    .def_property("violation_capacity",
                  [](const ScenarioSweepSession& s) { return s.violation_capacity_; },
                  [](ScenarioSweepSession& s, int k) {
                      if (k < 1)
                          throw pybind11::value_error("violation_capacity must be >= 1, got " + std::to_string(k));
                      s.violation_capacity_ = k;
                  },
                   "Violation records kept per scenario AND per type (K): the K "
                   "most severe CURRENT, LOW_VOLTAGE and HIGH_VOLTAGE ones, by "
                   "|value/limit - 1|, each type sorted most severe first. Bounds "
                   "the compact output at n_scenarios * 3 * K regardless of grid "
                   "size. Takes effect on the next run(); default 16.")
    .def("get_violation_element_type", &ScenarioSweepSession::get_violation_element_type,
         "(n_scenarios * 3 * violation_capacity,) int: 0=BUS,1=LINE,2=TRAFO per slot.")
    .def("get_violation_element_id",   &ScenarioSweepSession::get_violation_element_id,
         "(n_scenarios * 3 * violation_capacity,) int: grid-model bus id for BUS "
         "(solver numbering); local (own-type, 0-based) id for LINE/TRAFO; -1 for DIVERGED.")
    .def("get_violation_side",         &ScenarioSweepSession::get_violation_side,
         "(n_scenarios * 3 * violation_capacity,) int: 0 for BUS/DIVERGED; 1 or 2 for LINE/TRAFO.")
    .def("get_violation_type",         &ScenarioSweepSession::get_violation_type,
         "(n_scenarios * 3 * violation_capacity,) int: "
         "0=LOW_VOLTAGE,1=HIGH_VOLTAGE,2=CURRENT,3=DIVERGED per slot.")
    .def("get_violation_value",        &ScenarioSweepSession::get_violation_value,
         "(n_scenarios * 3 * violation_capacity,) float: value reached "
         "(kV for voltage, kA for current, residual for DIVERGED).")
    .def("get_violation_limit",        &ScenarioSweepSession::get_violation_limit,
         "(n_scenarios * 3 * violation_capacity,) float: limit that was "
         "violated (kV, kA, or tol for DIVERGED).")
    .def("get_violation_count",        &ScenarioSweepSession::get_violation_count,
         "(n_scenarios,) int: -1 = not simulated (disconnected/masked-skip), "
         "else number of valid slots in [0, 3 * violation_capacity].")
    .def("get_violation_truncated",    &ScenarioSweepSession::get_violation_truncated,
         "(n_scenarios,) int (0/1): 1 if more than violation_capacity "
         "violations of one type were found for that scenario (records clamped "
         "to the most severe; the exact per-type totals are get_violation_count_*()).")
    .def("get_violation_count_low_voltage", &ScenarioSweepSession::get_violation_count_low_voltage,
         "(n_scenarios,) int: -1 = not simulated, else the TRUE, uncapped "
         "count of LOW_VOLTAGE violations (independent of violation_capacity, "
         "unlike get_violation_count()).")
    .def("get_violation_count_high_voltage", &ScenarioSweepSession::get_violation_count_high_voltage,
         "(n_scenarios,) int: -1 = not simulated, else the TRUE, uncapped "
         "count of HIGH_VOLTAGE violations.")
    .def("get_violation_count_current", &ScenarioSweepSession::get_violation_count_current,
         "(n_scenarios,) int: -1 = not simulated, else the TRUE, uncapped "
         "count of CURRENT violations (both sides combined).")
    // -------------------------------------------------------------------
    // Zero-copy DLPack exporters.
    // -------------------------------------------------------------------
    .def("v_base_dlpack",    &export_v_base_dlpack_ss,
         "Export base-case voltages as DLPack capsule, shape [n_bus].\n"
         "Syncs the base-case stream before returning.")
    .def("v_results_dlpack", &export_v_results_dlpack_ss,
         "Export batch voltages as DLPack capsule, shape [n_scenarios, n_bus].\n"
         "Requires run() to have been called.  Syncs the solver stream. The "
         "memory is overwritten IN PLACE by the next run() that reuses the "
         "batch driver (same n_scenarios and settings) and freed by one that "
         "rebuilds it -- clone the tensor for a snapshot either way.")
    // -------------------------------------------------------------------
    // Driver persistence + differentiable path (see the Python
    // gpusim2grid.differentiable.BatchPowerFlow wrapper).
    // -------------------------------------------------------------------
    .def_readwrite("fixed_batch_capacity", &ScenarioSweepSession::fixed_batch_capacity_,
                   "When True, batch_size is used verbatim as the batch driver's "
                   "chunk capacity (no rebalancing over the active count): with "
                   "batch_size >= n_scenarios the whole batch is always solved as "
                   "ONE chunk whatever rows get islanded. Needed by the adjoint "
                   "(keep_final_jacobian). Default False. Takes effect on the "
                   "next run() (rebuilds the driver when changed).")
    .def_readwrite("keep_final_jacobian", &ScenarioSweepSession::keep_final_jacobian_,
                   "When True, a chunked run() refills the batched Jacobian at the "
                   "CONVERGED voltages after the NR loop (one extra fill_J), so that "
                   "solve_JT_batch_dlpack() can use it. Requires the batch to be "
                   "solved in one chunk (see fixed_batch_capacity). No effect on a "
                   "continuous run, which needs nothing kept: solve_JT_batch_dlpack() "
                   "rebuilds each row's Jacobian from its converged V. Default False.")
    .def_readonly("run_counter", &ScenarioSweepSession::run_counter_,
                  "Number of run() calls so far (an autograd backward checks it "
                  "against the forward it belongs to).")
    .def_readonly("driver_build_counter", &ScenarioSweepSession::driver_build_counter_,
                  "Number of batch-driver (cold) builds so far: allocation + cuDSS "
                  "ANALYSIS. Stays constant across run() calls that reuse the driver.")
    .def_readonly("source_build_counter", &ScenarioSweepSession::source_build_counter_,
                  "Number of batch-source builds so far (cold + warm runs: topology "
                  "preprocessing + patch upload). Constant across hot runs.")
    .def_property_readonly("adjoint_ready", &ScenarioSweepSession::adjoint_ready,
         "True once the batched transposed system exists (first solve_JT_batch_dlpack()).")
    .def_property_readonly("capacity", &ScenarioSweepSession::capacity,
         "Live driver's chunk capacity (0 before run()).")
    .def_property_readonly("n_active", &ScenarioSweepSession::n_active,
         "Rows actually solved by the last run() (n_scenarios minus the islanded ones).")
    .def_property_readonly("nnz_J", &ScenarioSweepSession::nnz_J,
         "Non-zeros of one (augmented) Jacobian.")
    .def_property_readonly("nnz_Y", &ScenarioSweepSession::nnz_Y,
         "Non-zeros of Ybus.")
    .def_property_readonly("p_row_of_bus", &ScenarioSweepSession::p_row_of_bus,
         "Bus-keyed J row of each bus' P equation (length n_bus, -1 if none). "
         "Re-read after every run(): set_contingency_gens can grow dim_J.")
    .def_property_readonly("q_row_of_bus", &ScenarioSweepSession::q_row_of_bus,
         "Bus-keyed J row of each bus' Q equation (length n_bus, -1 if none).")
    .def_property_readonly("theta_col_of_bus", &ScenarioSweepSession::theta_col_of_bus,
         "Bus-keyed J column of each bus' angle unknown (length n_bus, -1 if none).")
    .def_property_readonly("vm_col_of_bus", &ScenarioSweepSession::vm_col_of_bus,
         "Bus-keyed J column of each bus' |V| unknown (length n_bus, -1 for a "
         "Vm-fixed bus).")
    .def_property_readonly("is_vm_fixed_bus", &ScenarioSweepSession::is_vm_fixed_bus,
         "(n_bus,) 0/1: pv or slack bus without a |V| unknown -- a gen_v "
         "column regulating it re-seeds |V| there (direct + dS/d|V| gradient).")
    .def_property_readonly("vc_group_of_bus", &ScenarioSweepSession::vc_group_of_bus,
         "(n_bus,) int: VoltageControl group regulating the bus, -1 for none -- "
         "a gen_v column regulating it sets that group's per-row v_set.")
    .def_property_readonly("vc_v_row_of_group", &ScenarioSweepSession::vc_v_row_of_group,
         "(n_groups,) int: J row of each group's bordered voltage equation "
         "|V_reg| + s.Q - v_set = 0 (the v_set gradient is lambda there).")
    .def_property_readonly("vc_v_set", &ScenarioSweepSession::vc_v_set,
         "(n_groups,) float: base VoltageControl set-points (pu).")
    .def_property_readonly("vc_group_has_fixed_member", &ScenarioSweepSession::vc_group_has_fixed_member,
         "(n_groups,) 0/1: the group holds a member no gen_v column can move "
         "(SVC, hvdc converter station), pinning its v_set.")
    .def("get_row_stranded_vc_groups", &ScenarioSweepSession::get_row_stranded_vc_groups,
         "list[list[int]]: per scenario (original row order), the VoltageControl "
         "groups the last run() stranded (handle_disconnected_grid: voltage row "
         "repurposed into Q_c == 0, so it no longer depends on v_set).")
    .def("get_active_to_orig", &ScenarioSweepSession::get_active_to_orig,
         "(n_active,) int: original scenario index of each active batch slot "
         "(identity before run() or without islanded rows).")
    .def("j_skeleton", &ScenarioSweepSession::j_skeleton,
         "(outer, inner) int32 CSR structure of one Jacobian (host copies), "
         "for tests / external assembly of j_values_dlpack().")
    .def("clear_gen_v", &ScenarioSweepSession::clear_gen_v,
         "Drop any set_gen_v() override: every row keeps the base-case voltage "
         "again. Takes effect on the next run().")
    .def("set_injections_dlpack", &import_injections_dlpack_ss,
         pybind11::arg("capsule"), pybind11::arg("producer_stream") = 0,
         "Device path of set_injections(): a DLPack capsule of a (n_scenarios, "
         "n_bus) contiguous complex tensor (this build's precision) of PER-UNIT "
         "Sbus rows (AC-solver bus numbering) on this session's device. One "
         "device-to-device copy, host-synchronized before returning; the capsule "
         "is consumed. producer_stream: the CUDA stream handle the tensor was "
         "produced on (torch.cuda.current_stream().cuda_stream), 0 = default. "
         "Fixes n_scenarios.")
    .def("set_gen_v_dlpack", &import_gen_v_dlpack_ss,
         pybind11::arg("capsule"), pybind11::arg("gen_bus"),
         pybind11::arg("producer_stream") = 0,
         "Device path of set_gen_v(): (n_scenarios, n_gen) contiguous real "
         "tensor of vm_pu (this build's precision) on this device; same "
         "semantics as set_gen_v(gen_v, gen_bus). Capsule consumed.")
    .def("solve_JT_batch_dlpack", &export_solve_jt_batch_dlpack_ss,
         pybind11::arg("rhs"),
         pybind11::arg("j_values") = pybind11::none(),
         pybind11::arg("ybus_values") = pybind11::none(),
         pybind11::arg("v") = pybind11::none(),
         pybind11::arg("want_gen_v_grad") = false,
         pybind11::arg("producer_stream") = 0,
         "Batched adjoint solve J_s^T lambda_s = rhs_s for every scenario s, "
         "with the Jacobians at the converged voltages of the last run() "
         "(keep_final_jacobian=True) -- or with the j_values / ybus_values / v "
         "snapshots taken right after that run (j_values_dlpack(), "
         "ybus_values_dlpack(), v_results_dlpack(), cloned). After a continuous "
         "run, the Jacobians are rebuilt batch_size rows at a time from the "
         "converged voltages (v, else the session's own results) and the batch "
         "source of that run; j_values / ybus_values are refused. rhs: (n_scenarios, "
         "dim_J) real, original row order, non-finite entries treated as 0. "
         "Returns (lambda, gvm): lambda (n_scenarios, dim_J); gvm (n_scenarios, "
         "n_bus) when want_gen_v_grad else None -- the adjoint contraction of "
         "each Vm-fixed bus' dS/dVm column (the indirect part of d/d gen_v, "
         "sign included), 0 elsewhere. Rows of islanded scenarios are 0. Both "
         "capsules alias driver buffers overwritten by the next call: clone. "
         "The first call builds the transposed system (J->J^T position map, "
         "buffers, one cuDSS ANALYSIS + FACTORIZATION); later calls only "
         "permute values, REFACTORIZE (once per new run()) and SOLVE. The "
         "capsules given are consumed.")
    .def("j_values_dlpack", &export_j_values_dlpack_ss,
         "(capacity, nnz_J) real: the batched Jacobian values of the last chunk "
         "(active-slot order; rows >= n_active are phantom base-case copies). "
         "Aliases the chunk buffer: clone right after run() for a snapshot. "
         "Refused after a continuous run (no chunk holds every row's Jacobian).")
    .def("ybus_values_dlpack", &export_ybus_values_dlpack_ss,
         "(capacity, nnz_Y) complex: the per-slot patched Ybus values of the last "
         "chunk (active-slot order). Aliases the chunk buffer: clone for a snapshot. "
         "Refused after a continuous run.");

    // -----------------------------------------------------------------
    // Zero-copy construction from a solved lightsim2grid LSGrid
    // (only when gpusim2grid was built against lightsim2grid_core)
    // -----------------------------------------------------------------
#ifdef GPUSIM2GRID_HAVE_LS2G
    m.def("_make_ca_session_from_lsgrid",
        [](pybind11::object grid_py, bool init_from_n_powerflow,
           int batch_size, int nb_iter, int max_iter_base, double tol_base,
           int device, bool compute_limit_violations,
           ReorderingAlg reordering_alg, MatchingAlg matching_alg,
           PivotEpsilonAlg pivot_epsilon_alg, int ir_n_steps, bool debug_base_case,
           int scaling_max_voltage_change_override,
           double max_dVa_override, double max_dVm_override,
           bool use_distributed_slack) {
            ls2g::LSGrid& grid = grid_py.cast<ls2g::LSGrid&>();
            pybind11::gil_scoped_release nogil;  // base-case solve
            return make_ca_session_from_lsgrid(
                grid, init_from_n_powerflow, batch_size, nb_iter,
                max_iter_base, tol_base, device, compute_limit_violations,
                reordering_alg, matching_alg, pivot_epsilon_alg, ir_n_steps, debug_base_case,
                scaling_max_voltage_change_override, max_dVa_override, max_dVm_override,
                use_distributed_slack);
        },
        pybind11::arg("grid"),
        pybind11::arg("init_from_n_powerflow")   = true,
        pybind11::arg("batch_size")              = 100,
        pybind11::arg("nb_iter")                 = 4,
        pybind11::arg("max_iter_base")            = 10,
        pybind11::arg("tol_base")                = 1e-6,
        pybind11::arg("device")                  = -1,
        pybind11::arg("compute_limit_violations") = false,
        pybind11::arg("reordering_alg") = ReorderingAlg::Default,
        pybind11::arg("matching_alg") = MatchingAlg::None,
        pybind11::arg("pivot_epsilon_alg") = PivotEpsilonAlg::Default,
        pybind11::arg("ir_n_steps") = 0,
        pybind11::arg("debug_base_case") = false,
        pybind11::arg("scaling_max_voltage_change_override") = -1,
        pybind11::arg("max_dVa_override") = -1.0,
        pybind11::arg("max_dVm_override") = -1.0,
        pybind11::arg("use_distributed_slack") = true,
        "Build a ContingencyAnalysisSession directly from a solved lightsim2grid "
        "LSGrid (zero-copy: Ybus/Sbus/V/pv/pq/slack + branch admittances are "
        "read off the C++ object). Branch data is set automatically. Solves the "
        "same augmented system lightsim2grid poses (distributed slack / HVDC "
        "droop / SVC / remote voltage control) via the NRLedger read off the grid. "
        "When compute_limit_violations is True, also pulls bus/branch limits off "
        "the grid and enables the session's fused on-device violation check. "
        "reordering_alg/matching_alg/pivot_epsilon_alg: cuDSS config, applied at "
        "construction to BOTH the base-case solve AND the batch solver used by "
        "run() (single source of truth). debug_base_case (default False): opt-in "
        "diagnostic -- see AcPfNrState's own doc. When init_from_n_powerflow=True, "
        "the grid's own solved state is verified via LSGrid::check_solution() "
        "before being trusted (raises RuntimeError if it fails).\n"
        "scaling_max_voltage_change_override / max_dVa_override / "
        "max_dVm_override: NR step-scaling (mirrors lightsim2grid's own "
        "MaxVoltageChangeScalingPolicy), same sentinel convention as "
        "_make_acpf_session_from_lsgrid (-1/negative = inherit the grid's own "
        "get_ac_algo_config()). init_from_n_powerflow only gates the BASE-CASE "
        "solve's own presolved-vs-iterative choice; the per-contingency/"
        "scenario batch loop that run() drives always iterates regardless, so "
        "this is meaningful there either way. Each batch slot gets its own "
        "alpha from its own max|dtheta|/max|dvm|, not one alpha shared across "
        "the whole chunk.\n"
        "use_distributed_slack (default True): see _make_is_session_from_lsgrid.");

    m.def("_extract_limits_from_lsgrid",
        [](pybind11::object grid_py, int n_bus_solver) {
            ls2g::LSGrid& grid = grid_py.cast<ls2g::LSGrid&>();
            return extract_limits_from_lsgrid(grid, n_bus_solver);
        },
        pybind11::arg("grid"),
        pybind11::arg("n_bus_solver"),
        "Extract compute_limit_violations limits off a solved lightsim2grid "
        "LSGrid: (bus_vmin_kv, bus_vmax_kv, limit_a1_ka, limit_a2_ka). Bus "
        "arrays are relabeled to AC-solver bus numbering (size n_bus_solver); "
        "branch arrays are lines-then-trafos. NaN = not configured.");

    m.def("_extract_bus_q_plan_from_lsgrid",
        [](pybind11::object grid_py, int n_bus_solver) {
            ls2g::LSGrid& grid = grid_py.cast<ls2g::LSGrid&>();
            return extract_bus_q_plan_from_lsgrid(grid, n_bus_solver);
        },
        pybind11::arg("grid"),
        pybind11::arg("n_bus_solver"),
        "BusQPlanData of compute_physical_violations off a solved lightsim2grid LSGrid, "
        "built by lightsim2grid's own bus_q_check::build_bus_q_plan (so the routing "
        "-- which machines hold which bus -- is identical to its batch classes'): "
        "voltage-regulating generators (min_q/max_q MVAr), storage units and hvdc "
        "converter stations (MVAr) and voltage-mode SVCs (b_min/b_max, pu). Solver bus "
        "numbering; n_bus_solver "
        "is the session's n_bus.");

    // Test hook: the slot ranges BatchPfDriver::_oc_write_controls uploads a slot list by.
    m.def("_slot_upload_ranges",
        [](const std::vector<int>& slots, int max_gap, std::size_t max_ranges) {
            return slot_upload_ranges(slots, max_gap, max_ranges);
        },
        pybind11::arg("slots"), pybind11::arg("max_gap") = 8, pybind11::arg("max_ranges") = 32);

    // Test hook: the augmented-J skeleton and maps a solved grid gives, with its
    // angle reference optionally moved (move_reference) -- what the automatic
    // reference slack builds, to compare with lightsim2grid's own ledger.
    m.def("_ledger_skeleton",
        [](pybind11::object grid_py, int move_reference_to, bool presolved_v) {
            ls2g::LSGrid& grid = grid_py.cast<ls2g::LSGrid&>();
            LedgerData ld = extract_ledger_data(grid, presolved_v, 1e-8);
            if (move_reference_to >= 0) {
                const Eigen::SparseMatrix<eigen_cplx_type, Eigen::RowMajor> Y = grid.get_Ybus_solver();
                move_reference(ld, move_reference_to, Y);
            }
            pybind11::dict d;
            d["J_outer"] = ld.J_outer;
            d["J_inner"] = ld.J_inner;
            d["p_row_of_bus"] = ld.p_row_of_bus;
            d["q_row_of_bus"] = ld.q_row_of_bus;
            d["theta_col_of_bus"] = ld.theta_col_of_bus;
            d["vm_col_of_bus"] = ld.vm_col_of_bus;
            d["p_buses"] = ld.p_buses; d["p_rows"] = ld.p_rows;
            d["theta_buses"] = ld.theta_buses; d["theta_cols"] = ld.theta_cols;
            d["slack_col"] = ld.slack_col;
            d["reference_bus"] = ledger_reference_bus(ld);
            // lightsim2grid's ordering constraints, as the batch solvers order with them
            d["ord_constraints_read"] = ld.ord_constraints_read ? 1 : 0;
            d["ord_follow_ptr"] = ld.ord_follow_ptr; d["ord_follow"] = ld.ord_follow;
            d["ord_lead_ptr"] = ld.ord_lead_ptr;     d["ord_lead"] = ld.ord_lead;
            d["ord_in_order"] = std::vector<int>(ld.ord_in_order.begin(), ld.ord_in_order.end());
            return d;
        },
        pybind11::arg("grid"), pybind11::arg("move_reference_to") = -1,
        pybind11::arg("presolved_v") = true);

    // Test hook: the union ledger of P solved grids (multi_grid::merge_ledgers), each
    // grid's ledger extracted as a session would; solver_to_union from GridUnion.
    m.def("_merge_ledgers",
        [](const std::vector<pybind11::object>& grids_py,
           const std::vector<std::vector<int>>& solver_to_union, int n_union_bus, bool presolved_v, bool outer) {
            std::vector<LedgerData> ledgers;
            for (const pybind11::object& g : grids_py) {
                ls2g::LSGrid& grid = g.cast<ls2g::LSGrid&>();
                ledgers.push_back(outer ? extract_outer_inputs(grid).ledger
                                        : extract_ledger_data(grid, presolved_v, 1e-8));
            }
            const multi_grid::UnionLedger U = multi_grid::merge_ledgers(ledgers, solver_to_union, n_union_bus);
            const LedgerData& L = U.ledger;
            auto keys = [](const std::vector<multi_grid::EqKey>& ks) {
                std::vector<std::tuple<int, int, int>> out;
                for (const auto& k : ks) out.emplace_back(static_cast<int>(k.kind), k.bus, k.occ);
                return out;
            };
            pybind11::dict d;
            d["dim_J"] = L.dim_J;
            d["J_outer"] = L.J_outer;
            d["J_inner"] = L.J_inner;
            d["p_row_of_bus"] = L.p_row_of_bus;
            d["q_row_of_bus"] = L.q_row_of_bus;
            d["theta_col_of_bus"] = L.theta_col_of_bus;
            d["vm_col_of_bus"] = L.vm_col_of_bus;
            d["p_buses"] = L.p_buses; d["p_rows"] = L.p_rows;
            d["q_buses"] = L.q_buses; d["q_rows"] = L.q_rows;
            d["theta_buses"] = L.theta_buses; d["theta_cols"] = L.theta_cols;
            d["vm_buses"] = L.vm_buses; d["vm_cols"] = L.vm_cols;
            d["slack_col"] = L.slack_col;
            d["slack_weights"] = L.slack_weights;
            d["slack_participant_buses"] = L.slack_participant_buses;
            d["reference_bus"] = ledger_reference_bus(L);
            d["row_keys"] = keys(U.row_keys);
            d["col_keys"] = keys(U.col_keys);
            d["row_of"] = U.row_of;
            d["col_of"] = U.col_of;
            d["absent"] = U.absent;
            d["off_diagonal"] = U.off_diagonal;
            d["outer_loops"] = L.outer_loops;
            d["ord_constraints_read"] = L.ord_constraints_read;
            d["ord_n_constraints"] = L.ord_n_constraints();
            pybind11::list per_grid;
            for (const LedgerData& G : U.grids) {
                pybind11::dict g;
                g["vc_bus"] = G.vc_bus; g["vc_q_col"] = G.vc_q_col; g["vc_reg_bus"] = G.vc_reg_bus;
                g["vc_v_rows"] = G.vc_v_rows; g["vc_share_rows"] = G.vc_share_rows;
                g["vc_grp_count"] = G.vc_grp_count; g["hvdc_bus1"] = G.hvdc_bus1; g["hvdc_bus2"] = G.hvdc_bus2;
                g["switchable_vm_buses"] = G.switchable_vm_buses;
                g["p_row_of_bus"] = G.p_row_of_bus; g["q_row_of_bus"] = G.q_row_of_bus;
                g["theta_col_of_bus"] = G.theta_col_of_bus; g["vm_col_of_bus"] = G.vm_col_of_bus;
                g["ord_n_constraints"] = G.ord_n_constraints();
                per_grid.append(g);
            }
            d["grids"] = per_grid;
            return d;
        },
        pybind11::arg("grids"), pybind11::arg("solver_to_union"), pybind11::arg("n_union_bus"),
        pybind11::arg("presolved_v") = true, pybind11::arg("outer") = false);

    // Test hook (multi-grid step 2): one base session per grid, each on the union system
    // (the union Ybus pattern, the union Jacobian pattern, its absent rows pinned).
    // Multi-grid contingency analysis (docs/dev_notes/multi_network_plan.md): P solved grids'
    // contingencies in one batch on their union system; public through
    // gpusim2grid.MultiGridContingencyAnalysisGPU.
    using MGS = multi_grid::MultiGridContingencySession;
    pybind11::class_<MGS::Violations>(m, "MultiGridViolations",
        "A multi-grid run's limit violations: row r's records are [r * stride, r * stride + count[r]) "
        "(count -1: not simulated; stride = len(element_type) // len(count)); a BUS record names a "
        "union bus, a branch record (LINE) a union branch.")
        .def_readonly("count", &MGS::Violations::count)
        .def_readonly("truncated", &MGS::Violations::truncated)
        .def_readonly("count_low_voltage", &MGS::Violations::count_low_voltage)
        .def_readonly("count_high_voltage", &MGS::Violations::count_high_voltage)
        .def_readonly("count_current", &MGS::Violations::count_current)
        .def_readonly("element_type", &MGS::Violations::element_type)
        .def_readonly("element_id", &MGS::Violations::element_id)
        .def_readonly("side", &MGS::Violations::side)
        .def_readonly("type", &MGS::Violations::type)
        .def_readonly("value", &MGS::Violations::value)
        .def_readonly("limit", &MGS::Violations::limit);
    pybind11::class_<multi_grid::SnapshotRowLists>(m, "MultiGridRowLists",
        "One grid's rows in a multi-grid batch, its own ids: per row the branches it opens at both "
        "ends, at side 1 / side 2 only, the shunts, loads and generators it takes out, and Ybus value "
        "changes (row, col, re, im) in its solver numbering, subtracted (a transformer's new tap). "
        "A list left empty is none on every row; otherwise one entry per row.")
        .def(pybind11::init<>())
        .def_readwrite("branches", &multi_grid::SnapshotRowLists::branches)
        .def_readwrite("side1", &multi_grid::SnapshotRowLists::side1)
        .def_readwrite("side2", &multi_grid::SnapshotRowLists::side2)
        .def_readwrite("shunts", &multi_grid::SnapshotRowLists::shunts)
        .def_readwrite("loads", &multi_grid::SnapshotRowLists::loads)
        .def_readwrite("gens", &multi_grid::SnapshotRowLists::gens)
        .def_readwrite("triplets", &multi_grid::SnapshotRowLists::triplets)
        .def_readwrite("blocks", &multi_grid::SnapshotRowLists::blocks,
                       "per row, (own branch id, y11, y12, y21, y22, from, to) of the branches whose admittance "
                       "or ends it changes (own buses, -1 an open end, -2 the grid's ends)")
        .def_readwrite("reasons", &multi_grid::SnapshotRowLists::reasons,
                       "per row, why it cannot run ('' when it can): not simulated, the reason in row_reasons")
        .def_readwrite("empty_buses", &multi_grid::SnapshotRowLists::empty_buses,
                       "bus moves: per row, the solver buses it leaves with no element (always masked)")
        .def_readwrite("sbus", &multi_grid::SnapshotRowLists::sbus,
                       "bus moves: per row, (bus, dS pu) of the injections it moves (own buses, spares too)")
        .def_readwrite("pv_release", &multi_grid::SnapshotRowLists::pv_release,
                       "bus moves: per row, the PV buses its moved generators release (outer loops)")
        .def_readwrite("pv_set", &multi_grid::SnapshotRowLists::pv_set,
                       "bus moves: per row, (bus, |V| pu) its moved generators hold PV (outer loops)")
        .def_readwrite("gen_bus", &multi_grid::SnapshotRowLists::gen_bus,
                       "bus moves: per row, (generator, bus) of every generator it moves (outer loops)")
        .def_readwrite("load_bus", &multi_grid::SnapshotRowLists::load_bus,
                       "bus moves: per row, (load, bus) of every load it moves (outer loops)");
    pybind11::class_<multi_grid::MultiGridContingencySession,
                     std::shared_ptr<multi_grid::MultiGridContingencySession>>(
        m, "_MultiGridContingencySession",
        "P solved grids' contingency analyses in ONE batch, every grid on the union system "
        "of their Jacobians (multi_grid/), each row its own grid's contingency. Results on the "
        "union numbering; rows grid by grid.")
        .def("set_rows", &multi_grid::MultiGridContingencySession::set_rows, pybind11::arg("rows"),
             "rows[p]: grid p's rows (MultiGridRowLists, its own ids); rows grid by grid")
        .def_property_readonly("row_reasons", &multi_grid::MultiGridContingencySession::row_reasons,
             "Per row, why it is not simulated because the batch cannot run it yet ('' otherwise)")
        .def("set_streaming", &multi_grid::MultiGridContingencySession::set_streaming,
             pybind11::arg("parent_of_row"), pybind11::arg("condition"), pybind11::arg("warm"),
             "Streamed strategies: per row, the row of its contingency (-1: a contingency row, the same "
             "grid's); each contingency releases its strategies when it finishes, if the condition holds "
             "(0 TRUE, 1 ANY_VIOLATION), each starting from its contingency's converged voltages when warm.")
        .def("clear_streaming", &multi_grid::MultiGridContingencySession::clear_streaming)
        .def_property_readonly("streamed_rows", [](const multi_grid::MultiGridContingencySession& s) {
                 std::vector<bool> out(s.streamed_rows().begin(), s.streamed_rows().end());
                 return out;
             }, "Last streamed run: per row, whether it was released (a contingency row: always).")
        .def("run", &multi_grid::MultiGridContingencySession::run, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("copy_options_from",
             [](multi_grid::MultiGridContingencySession& s, const multi_grid::MultiGridContingencySession& o) {
                 s.opt = o.opt;
             }, pybind11::arg("other"), "every option of `other` (a session rebuilt on new spare buses)")
        .def_property_readonly("n_snapshots", &multi_grid::MultiGridContingencySession::n_snapshots)
        .def_property_readonly("n_bus", &multi_grid::MultiGridContingencySession::n_bus)
        .def_property_readonly("dim_J", &multi_grid::MultiGridContingencySession::dim_J)
        .def_property_readonly("n_rows", &multi_grid::MultiGridContingencySession::n_rows)
        .def("row_snapshot", &multi_grid::MultiGridContingencySession::row_snapshot)
        .def("disconnected", &multi_grid::MultiGridContingencySession::disconnected)
        .def("masked_buses", &multi_grid::MultiGridContingencySession::masked_buses)
        .def("get_V_results", &multi_grid::MultiGridContingencySession::get_V_results)
        .def("get_outer_results", &multi_grid::MultiGridContingencySession::get_outer_results,
             "With the outer loops, each row's OuterRowResult (its grid's own ids).")
        .def("get_V_rows", &multi_grid::MultiGridContingencySession::get_V_rows, pybind11::arg("rows"),
             "The voltages of those rows only (len(rows) x n_bus, union numbering).")
        .def("get_residuals", &multi_grid::MultiGridContingencySession::get_residuals)
        .def("get_row_iterations", &multi_grid::MultiGridContingencySession::get_row_iterations)
        .def("get_row_status", &multi_grid::MultiGridContingencySession::get_row_status)
        .def("get_V_base", &multi_grid::MultiGridContingencySession::get_V_base, pybind11::arg("p"))
        // the options a run reads (MultiGridOptions): mutable, the next run() takes them
        .def_property("batch_size", [](const MGS& s) { return s.opt.batch_size; },
                      [](MGS& s, int v) {
                          if (v < 1) throw std::invalid_argument("batch_size must be >= 1");
                          s.opt.batch_size = v;
                      })
        .def_property("nb_iter", [](const MGS& s) { return s.opt.nb_iter; },
                      [](MGS& s, int v) {
                          if (v < 1) throw std::invalid_argument("nb_iter must be >= 1");
                          s.opt.nb_iter = v;
                      })
        .def_property("tol", [](const MGS& s) { return s.opt.tol; }, [](MGS& s, double v) { s.opt.tol = v; })
        .def_property("scheduling", [](const MGS& s) { return s.opt.scheduling; },
                      [](MGS& s, BatchScheduling v) { s.opt.scheduling = v; })
        .def_property("nb_iter_per_round", [](const MGS& s) { return s.opt.nb_iter_per_round; },
                      [](MGS& s, int v) { s.opt.nb_iter_per_round = v; })
        .def_property("linear_solver", [](const MGS& s) { return s.opt.linear_solver; },
                      [](MGS& s, LinearSolver v) { s.opt.linear_solver = v; })
        .def_property("ir_n_steps", [](const MGS& s) { return s.opt.ir_n_steps; },
                      [](MGS& s, int v) {
                          if (v < 0) throw std::invalid_argument("ir_n_steps must be >= 0");
                          s.opt.ir_n_steps = v;
                      })
        .def_property("own_lu_config", [](const MGS& s) { return s.opt.own_lu; },
                      [](MGS& s, const OwnLuConfig& v) { s.opt.own_lu = v; })
        .def_property("diagnostics_config", [](const MGS& s) { return s.opt.diagnostics; },
                      [](MGS& s, const DiagnosticsConfig& v) { s.opt.diagnostics = v; })
        .def_property("tail_config", [](const MGS& s) { return s.opt.tail; },
                      [](MGS& s, const TailConfig& v) { check_tail_config(v); s.opt.tail = v; })
        // the batch's analysis settings: fixed (cuDSS's defaults, no matching)
        .def_property_readonly("reordering_alg", [](const MGS&) { return ReorderingAlg::Default; })
        .def_property_readonly("matching_alg", [](const MGS&) { return MatchingAlg::None; })
        // construction time
        .def_property_readonly("init_from_n_powerflow", [](const MGS& s) { return s.opt.init_from_n_powerflow; })
        .def_property_readonly("outer_loops", [](const MGS& s) { return s.opt.outer_loops; })
        .def_property_readonly("handle_disconnected_grid",
                               [](const MGS& s) { return s.opt.handle_disconnected_grid; })
        .def_property("compute_limit_violations", [](const MGS& s) { return s.opt.compute_limit_violations; },
                      [](MGS& s, bool v) { s.opt.compute_limit_violations = v; })
        .def_property("violation_tol", [](const MGS& s) { return s.opt.violation_tol; },
                      [](MGS& s, double v) {
                          if (!(v > 0.)) throw std::invalid_argument("violation_tol must be > 0");
                          s.opt.violation_tol = v;
                      })
        .def_property("violation_rel_tol", [](const MGS& s) { return s.opt.violation_rel_tol; },
                      [](MGS& s, double v) {
                          if (!(v >= 0. && v < 1.)) throw std::invalid_argument("violation_rel_tol must be in [0, 1[");
                          s.opt.violation_rel_tol = v;
                      })
        .def_property("violation_capacity", [](const MGS& s) { return s.opt.violation_capacity; },
                      [](MGS& s, int v) {
                          if (v < 1) throw std::invalid_argument("violation_capacity must be >= 1");
                          s.opt.violation_capacity = v;
                      })
        .def_property("violation_threshold", [](const MGS& s) { return s.opt.violation_threshold; },
                      [](MGS& s, double v) {
                          if (!(v > 0. && v <= 1.))
                              throw std::invalid_argument("violation_threshold must be in ]0, 1]");
                          s.opt.violation_threshold = v;
                      })
        .def("compute_max_loading", &MGS::compute_max_loading,
             "Per row of the last run: (rho, branch), the highest |I| / limit over the branches and "
             "their two sides (the grids' own current limits, not the threshold's) and the branch "
             "reaching it (its grid's own id), reduced on the device; NaN / -1: none.")
        .def_property_readonly("build_ms", [](const MGS& s) { return s.build_ms; },
                               "The construction's wall time by phase: (phase, ms) pairs, in order.")
        .def_property_readonly("driver_build_counter", &MGS::driver_build_counter,
                               "Drivers built so far: a compute() reusing the last one builds none.")
        .def("get_violations", &MGS::get_violations,
             "The last run's limit violations (compute_limit_violations): the compact arrays, union ids.")
        .def("get_timings", &MGS::get_timings)
        .def("set_run_options", &MGS::set_run_options, pybind11::arg("records"), pybind11::arg("warnings"))
        .def("get_linear_solver_applied", &MGS::get_linear_solver_applied)
        .def("get_tail_applied", &MGS::get_tail_applied)
        .def("collect_diagnostics", &MGS::collect_diagnostics);

    m.def("_multi_grid_session",
        [](const std::vector<pybind11::object>& grids_py, const std::vector<std::vector<int>>& solver_to_union,
           const std::vector<std::vector<int>>& branch_to_union, int n_union_bus, int batch_size, int nb_iter,
           double tol, BatchScheduling scheduling, int nb_iter_per_round, bool handle_disconnected_grid,
           LinearSolver linear_solver, int ir_n_steps, bool init_from_n_powerflow, int max_iter_base, double tol_base,
           int device, bool outer_loops, const std::string& outer_loops_backend,
           const std::vector<std::tuple<std::vector<int>, std::vector<std::pair<int, int>>, std::vector<int>>>& spares) {
            if (outer_loops && outer_loops_backend != "device")
                throw std::invalid_argument("a multi-grid batch runs the outer loops on the device only "
                                            "(outer_loops_backend='device'), not '" + outer_loops_backend + "'");
            std::vector<const ls2g::LSGrid*> grids;
            for (const pybind11::object& g : grids_py) grids.push_back(&g.cast<const ls2g::LSGrid&>());
            multi_grid::MultiGridOptions o;
            o.outer_loops = outer_loops;
            o.batch_size = batch_size; o.nb_iter = nb_iter; o.tol = tol; o.scheduling = scheduling;
            o.nb_iter_per_round = nb_iter_per_round; o.handle_disconnected_grid = handle_disconnected_grid;
            o.linear_solver = linear_solver; o.ir_n_steps = ir_n_steps; o.init_from_n_powerflow = init_from_n_powerflow;
            o.max_iter_base = max_iter_base; o.tol_base = tol_base; o.device = device;
            std::vector<multi_grid::SpareBuses> sp;
            for (const auto& [parents, entries, grid_bus] : spares) sp.push_back({parents, entries, grid_bus});
            return multi_grid::make_multi_grid_session(grids, solver_to_union, branch_to_union, n_union_bus, o, sp);
        },
        pybind11::arg("grids"), pybind11::arg("solver_to_union"), pybind11::arg("branch_to_union"),
        pybind11::arg("n_union_bus"), pybind11::arg("batch_size") = 2048, pybind11::arg("nb_iter") = 30,
        pybind11::arg("tol") = 1e-8, pybind11::arg("scheduling") = BatchScheduling::Continuous,
        pybind11::arg("nb_iter_per_round") = 1, pybind11::arg("handle_disconnected_grid") = true,
        pybind11::arg("linear_solver") = LinearSolver::Cudss, pybind11::arg("ir_n_steps") = 0,
        pybind11::arg("init_from_n_powerflow") = true, pybind11::arg("max_iter_base") = 30,
        pybind11::arg("tol_base") = 1e-8, pybind11::arg("device") = -1, pybind11::arg("outer_loops") = false,
        pybind11::arg("outer_loops_backend") = "device",
        pybind11::arg("spares") = std::vector<std::tuple<std::vector<int>, std::vector<std::pair<int, int>>, std::vector<int>>>(),
        "spares[p] (empty: none): grid p's spare buses (bus moves) as (parents, entries, grid_bus), appended "
        "after its solver buses (solver_to_union[p] maps them too)");

    m.def("_multi_grid_base_sessions",
        [](const std::vector<pybind11::object>& grids_py, const std::vector<std::vector<int>>& solver_to_union,
           int n_union_bus, bool outer, bool presolved_v, int max_iter, double tol, int device) {
            std::vector<const ls2g::LSGrid*> grids;
            for (const pybind11::object& g : grids_py) grids.push_back(&g.cast<const ls2g::LSGrid&>());
            const multi_grid::MultiGridInputs in = multi_grid::extract_multi_grid_inputs(
                grids, solver_to_union, n_union_bus, outer, /*resume_from_n=*/false, presolved_v, tol);
            std::vector<std::shared_ptr<AcPfNrSession>> out;
            for (std::size_t p = 0; p < grids.size(); ++p) {
                const multi_grid::SnapshotInputs& s = in.snaps[p];
                const LedgerData L = multi_grid::snapshot_ledger(in.U, p);
                out.push_back(std::make_shared<AcPfNrSession>(
                    s.Ybus, s.V0, s.Sbus, s.slack, RealVect::Ones(s.slack.size()), s.pv, s.pq, max_iter, tol,
                    device, &L, presolved_v, /*diag_stop_before_state_correction=*/false,
                    ReorderingAlg::Default, MatchingAlg::None, PivotEpsilonAlg::Default, /*ir_n_steps=*/0,
                    /*debug_base_case=*/false, s.scaling, s.max_dVa, s.max_dVm));
            }
            return out;
        },
        pybind11::arg("grids"), pybind11::arg("solver_to_union"), pybind11::arg("n_union_bus"),
        pybind11::arg("outer") = false, pybind11::arg("presolved_v") = true, pybind11::arg("max_iter") = 30,
        pybind11::arg("tol") = 1e-8, pybind11::arg("device") = -1);

    m.def("_extract_slack_redistribution_data_from_lsgrid",
        [](pybind11::object grid_py, int n_bus_solver, std::vector<int> extra_gens, std::vector<int> extra_stos) {
            ls2g::LSGrid& grid = grid_py.cast<ls2g::LSGrid&>();
            return extract_slack_redistribution_data(grid, n_bus_solver, extra_gens, extra_stos);
        },
        pybind11::arg("grid"),
        pybind11::arg("n_bus_solver"),
        pybind11::arg("extra_gens") = std::vector<int>(),
        pybind11::arg("extra_stos") = std::vector<int>(),
        "SlackRedistributionData of the redistribute_slack pre-pass off a lightsim2grid "
        "LSGrid: the generators / storage units of the distributed slack with their "
        "[min_p, max_p] (set_gen_p_limits / set_storage_p_limits), every generator's "
        "set-point and the shunts' active power, solver bus numbering.");

    m.def("_extract_gen_pv_release_plan_from_lsgrid",
        [](pybind11::object grid_py, int n_bus_solver, double tol_mva) {
            ls2g::LSGrid& grid = grid_py.cast<ls2g::LSGrid&>();
            return extract_gen_pv_release_plan_from_lsgrid(grid, n_bus_solver, tol_mva);
        },
        pybind11::arg("grid"),
        pybind11::arg("n_bus_solver"),
        pybind11::arg("tol_mva") = 1e-4,
        "GenPvReleasePlanData of compute_physical_violations off a solved lightsim2grid "
        "LSGrid, built by lightsim2grid's own gen_pv_release_check::build_gen_pv_release_plan: "
        "the PQ generators flagged with LSGrid.set_gen_can_be_pv, each pinned at the nearer of "
        "its reactive limits (tol_mva is ignored, kept for the callers). Solver bus numbering. "
        "Raises when the lightsim2grid built against predates PR #216.");

    m.def("_branch_param_blocks",
        [](pybind11::object grid_py,
           Eigen::Ref<const Eigen::VectorXi> line_ids, Eigen::Ref<const ParamRealMatRM> line_r,
           Eigen::Ref<const ParamRealMatRM> line_x, Eigen::Ref<const ParamCplxMatRM> line_h1,
           Eigen::Ref<const ParamCplxMatRM> line_h2,
           Eigen::Ref<const Eigen::VectorXi> trafo_ids, Eigen::Ref<const ParamRealMatRM> trafo_r,
           Eigen::Ref<const ParamRealMatRM> trafo_x, Eigen::Ref<const ParamCplxMatRM> trafo_h1,
           Eigen::Ref<const ParamCplxMatRM> trafo_h2, Eigen::Ref<const ParamRealMatRM> trafo_ratio,
           Eigen::Ref<const ParamRealMatRM> trafo_shift) {
            const ls2g::LSGrid& grid = grid_py.cast<ls2g::LSGrid&>();
            const BranchParamBlocks b = branch_param_blocks(grid, line_ids, line_r, line_x, line_h1, line_h2,
                                                            trafo_ids, trafo_r, trafo_x, trafo_h1, trafo_h2,
                                                            trafo_ratio, trafo_shift);
            const Eigen::Index n = static_cast<Eigen::Index>(b.rows.size());
            Eigen::VectorXi rows = Eigen::VectorXi::Map(b.rows.data(), n);
            Eigen::VectorXi branches = Eigen::VectorXi::Map(b.branches.data(), n);
            Eigen::Matrix<std::complex<double>, Eigen::Dynamic, 4, Eigen::RowMajor> y(n, 4);
            for (Eigen::Index k = 0; k < n; ++k)
                for (int q = 0; q < 4; ++q) y(k, q) = b.y[static_cast<size_t>(4 * k + q)];
            return pybind11::make_tuple(rows, branches, y);
        },
        pybind11::arg("grid"),
        pybind11::arg("line_ids"), pybind11::arg("line_r"), pybind11::arg("line_x"),
        pybind11::arg("line_h1"), pybind11::arg("line_h2"),
        pybind11::arg("trafo_ids"), pybind11::arg("trafo_r"), pybind11::arg("trafo_x"),
        pybind11::arg("trafo_h1"), pybind11::arg("trafo_h2"), pybind11::arg("trafo_ratio"),
        pybind11::arg("trafo_shift"),
        "ScenarioSweep set_line_parameters / set_trafo_parameters (lightsim2grid PR #303): "
        "(rows, branches, y), per row and branch whose parameters it changes, the block they "
        "stamp ((n, 4) complex, y11 y12 y21 y22 pu), computed by lightsim2grid's own "
        "pi_model_with and kron_block. Ids are container ids, each matrix (n_rows, n_ids), NaN "
        "keeps the grid's value. Raises ValueError for what lightsim2grid's setters refuse, "
        "RuntimeError when built against a lightsim2grid without it.");

    m.def("_extract_gen_p_plan_from_lsgrid",
        [](pybind11::object grid_py, int n_bus_solver, std::vector<int> row_weighted_gens,
           std::vector<int> row_weighted_stos) {
            ls2g::LSGrid& grid = grid_py.cast<ls2g::LSGrid&>();
            return extract_gen_p_plan_from_lsgrid(grid, n_bus_solver, row_weighted_gens, row_weighted_stos);
        },
        pybind11::arg("grid"),
        pybind11::arg("n_bus_solver"),
        pybind11::arg("row_weighted_gens") = std::vector<int>(),
        pybind11::arg("row_weighted_stos") = std::vector<int>(),
        "GenPPlanData of compute_physical_violations off a solved lightsim2grid LSGrid, "
        "built by lightsim2grid's own gen_p_check::build_gen_p_plan (so which machines "
        "take a share of the distributed slack, and which of them can be reported, is "
        "decided exactly as its batch classes do): generators (set_gen_p_limits) and "
        "storage units (set_storage_p_limits), MW in the GENERATOR convention. Solver "
        "bus numbering; n_bus_solver is the session's n_bus.");

    m.def("_make_is_session_from_lsgrid",
        [](pybind11::object grid_py, bool init_from_n_powerflow,
           int batch_size, int nb_iter, int max_iter_base, double tol_base,
           int device, bool with_branch_data,
           ReorderingAlg reordering_alg, MatchingAlg matching_alg,
           PivotEpsilonAlg pivot_epsilon_alg, int ir_n_steps, bool debug_base_case,
           int scaling_max_voltage_change_override,
           double max_dVa_override, double max_dVm_override,
           bool use_distributed_slack) {
            ls2g::LSGrid& grid = grid_py.cast<ls2g::LSGrid&>();
            pybind11::gil_scoped_release nogil;  // base-case solve
            return make_is_session_from_lsgrid(
                grid, init_from_n_powerflow, batch_size, nb_iter,
                max_iter_base, tol_base, device, with_branch_data,
                reordering_alg, matching_alg, pivot_epsilon_alg, ir_n_steps, debug_base_case,
                scaling_max_voltage_change_override, max_dVa_override, max_dVm_override,
                use_distributed_slack);
        },
        pybind11::arg("grid"),
        pybind11::arg("init_from_n_powerflow") = true,
        pybind11::arg("batch_size")            = 100,
        pybind11::arg("nb_iter")               = 4,
        pybind11::arg("max_iter_base")         = 10,
        pybind11::arg("tol_base")              = 1e-6,
        pybind11::arg("device")                = -1,
        pybind11::arg("with_branch_data")      = true,
        pybind11::arg("reordering_alg") = ReorderingAlg::Default,
        pybind11::arg("matching_alg") = MatchingAlg::None,
        pybind11::arg("pivot_epsilon_alg") = PivotEpsilonAlg::Default,
        pybind11::arg("ir_n_steps") = 0,
        pybind11::arg("debug_base_case") = false,
        pybind11::arg("scaling_max_voltage_change_override") = -1,
        pybind11::arg("max_dVa_override") = -1.0,
        pybind11::arg("max_dVm_override") = -1.0,
        pybind11::arg("use_distributed_slack") = true,
        "Build an InjectionSweepSession directly from a solved lightsim2grid "
        "LSGrid (zero-copy). Branch data is set automatically when requested. "
        "Solves the same augmented system lightsim2grid poses (distributed slack / "
        "HVDC droop / SVC / remote voltage control) via the NRLedger read off the "
        "grid. reordering_alg/matching_alg/pivot_epsilon_alg: cuDSS config, "
        "applied at construction to BOTH the base-case solve AND the batch "
        "solver used by run() (single source of truth). debug_base_case "
        "(default False): opt-in diagnostic -- see AcPfNrState's own doc. When "
        "init_from_n_powerflow=True, the grid's own solved state is verified "
        "via LSGrid::check_solution() before being trusted (raises "
        "RuntimeError if it fails).\n"
        "scaling_max_voltage_change_override / max_dVa_override / "
        "max_dVm_override: NR step-scaling (mirrors lightsim2grid's own "
        "MaxVoltageChangeScalingPolicy), same sentinel convention as "
        "_make_acpf_session_from_lsgrid (-1/negative = inherit the grid's own "
        "get_ac_algo_config()). Applied to BOTH the base-case solve and the "
        "batch solver used by run() -- each scenario gets its own alpha from "
        "its own max|dtheta|/max|dvm|, not one alpha shared across the whole "
        "chunk.\n"
        "use_distributed_slack (default True): with False, the MultiSlack "
        "row/column of the augmented Jacobian is dropped and the classic bare "
        "[pvpq | pq] system is solved instead (dim_J shrinks by the participant "
        "count). Every OTHER in-Jacobian control -- HVDC angle-droop, SVC / "
        "remote generator voltage control -- is preserved either way. With a "
        "single (non-distributed) slack this is an exact reformulation; with "
        "several participants the mismatch stops being shared per slack_weights, "
        "which is a genuine model change, and combining it with "
        "init_from_n_powerflow=True then legitimately fails the residual check "
        "since the grid's own V solves the other system.");

    m.def("_make_ss_session_from_lsgrid",
        [](pybind11::object grid_py, bool init_from_n_powerflow,
           int batch_size, int nb_iter, int max_iter_base, double tol_base,
           int device, bool compute_limit_violations,
           ReorderingAlg reordering_alg, MatchingAlg matching_alg,
           PivotEpsilonAlg pivot_epsilon_alg, int ir_n_steps, bool debug_base_case,
           int scaling_max_voltage_change_override,
           double max_dVa_override, double max_dVm_override,
           bool use_distributed_slack) {
            ls2g::LSGrid& grid = grid_py.cast<ls2g::LSGrid&>();
            pybind11::gil_scoped_release nogil;  // base-case solve
            return make_ss_session_from_lsgrid(
                grid, init_from_n_powerflow, batch_size, nb_iter,
                max_iter_base, tol_base, device, compute_limit_violations,
                reordering_alg, matching_alg, pivot_epsilon_alg, ir_n_steps, debug_base_case,
                scaling_max_voltage_change_override, max_dVa_override, max_dVm_override,
                use_distributed_slack);
        },
        pybind11::arg("grid"),
        pybind11::arg("init_from_n_powerflow") = true,
        pybind11::arg("batch_size")            = 100,
        pybind11::arg("nb_iter")               = 4,
        pybind11::arg("max_iter_base")         = 10,
        pybind11::arg("tol_base")              = 1e-6,
        pybind11::arg("device")                = -1,
        pybind11::arg("compute_limit_violations") = false,
        pybind11::arg("reordering_alg") = ReorderingAlg::Default,
        pybind11::arg("matching_alg") = MatchingAlg::None,
        pybind11::arg("pivot_epsilon_alg") = PivotEpsilonAlg::Default,
        pybind11::arg("ir_n_steps") = 0,
        pybind11::arg("debug_base_case") = false,
        pybind11::arg("scaling_max_voltage_change_override") = -1,
        pybind11::arg("max_dVa_override") = -1.0,
        pybind11::arg("max_dVm_override") = -1.0,
        pybind11::arg("use_distributed_slack") = true,
        "Build a ScenarioSweepSession directly from a solved lightsim2grid "
        "LSGrid (zero-copy). Branch data is always set (set_topology() needs "
        "it). Solves the same augmented system lightsim2grid poses "
        "(distributed slack / HVDC droop / SVC / remote voltage control) via "
        "the NRLedger read off the grid. When compute_limit_violations is True, "
        "also pulls bus/branch limits off the grid and enables the session's "
        "fused on-device violation check. reordering_alg/matching_alg/"
        "pivot_epsilon_alg: cuDSS config, applied at construction to BOTH the "
        "base-case solve AND the batch solver used by run() (single source of "
        "truth). debug_base_case (default False): opt-in diagnostic -- see "
        "AcPfNrState's own doc. When init_from_n_powerflow=True, the grid's "
        "own solved state is verified via LSGrid::check_solution() before "
        "being trusted (raises RuntimeError if it fails).\n"
        "scaling_max_voltage_change_override / max_dVa_override / "
        "max_dVm_override: NR step-scaling, same sentinel convention as "
        "_make_acpf_session_from_lsgrid (-1/negative = inherit the grid's own "
        "get_ac_algo_config()). Each scenario gets its own alpha from its own "
        "max|dtheta|/max|dvm|, not one alpha shared across the whole chunk.\n"
        "use_distributed_slack (default True): see _make_is_session_from_lsgrid.\n"
        "handle_disconnected_grid is a mutable property on the returned "
        "session (set it after construction), mirroring "
        "ContingencyAnalysisSession.");

    m.def("_make_acpf_session_from_lsgrid",
        [](pybind11::object grid_py, int max_iter, double tol, int device,
           bool init_from_n_powerflow, bool diag_stop_before_state_correction,
           ReorderingAlg reordering_alg, MatchingAlg matching_alg,
           PivotEpsilonAlg pivot_epsilon_alg, int ir_n_steps, bool debug_base_case,
           int scaling_max_voltage_change_override,
           double max_dVa_override, double max_dVm_override,
           bool use_distributed_slack) {
            ls2g::LSGrid& grid = grid_py.cast<ls2g::LSGrid&>();
            pybind11::gil_scoped_release nogil;  // base-case solve
            return make_acpf_session_from_lsgrid(
                grid, max_iter, tol, device, init_from_n_powerflow,
                diag_stop_before_state_correction, reordering_alg, matching_alg,
                pivot_epsilon_alg, ir_n_steps, debug_base_case,
                scaling_max_voltage_change_override, max_dVa_override, max_dVm_override,
                use_distributed_slack);
        },
        pybind11::arg("grid"),
        pybind11::arg("max_iter") = 10,
        pybind11::arg("tol")      = 1e-8,
        pybind11::arg("device")   = -1,
        pybind11::arg("init_from_n_powerflow") = true,
        pybind11::arg("diag_stop_before_state_correction") = false,
        pybind11::arg("reordering_alg") = ReorderingAlg::Default,
        pybind11::arg("matching_alg") = MatchingAlg::None,
        pybind11::arg("pivot_epsilon_alg") = PivotEpsilonAlg::Default,
        pybind11::arg("ir_n_steps") = 0,
        pybind11::arg("debug_base_case") = false,
        pybind11::arg("scaling_max_voltage_change_override") = -1,
        pybind11::arg("max_dVa_override") = -1.0,
        pybind11::arg("max_dVm_override") = -1.0,
        pybind11::arg("use_distributed_slack") = true,
        "Build a single-system AcPfNrSession from a solved lightsim2grid LSGrid, "
        "solving the same augmented system (distributed slack / extensions) via "
        "the NRLedger read off the C++ object. With init_from_n_powerflow=True "
        "(default), the CPU-converged V (get_V_solver()) is trusted as already "
        "solved (verified via LSGrid::check_solution(), raises RuntimeError if "
        "it fails): the GPU NR loop is skipped entirely (one validation fill_F/"
        "fill_J/FACTORIZE only). With False, the GPU runs up to max_iter "
        "iterations from that same V0 seed.\n"
        "diag_stop_before_state_correction (DEBUG, default False): only "
        "meaningful with init_from_n_powerflow=True. Returns right after fill_F/"
        "fill_J/FACTORIZE, BEFORE the cuDSS-based has_ext_state correction and "
        "BEFORE the ||F||_inf residual check (so it never throws). "
        "session.get_J() / session.get_F() then expose J(V0) and the RAW "
        "F(V0, state=0) so an external solver (e.g. scipy.sparse.linalg.spsolve) "
        "can redo the state-correction linear solve independently of cuDSS, on "
        "the exact same data.\n"
        "debug_base_case (default False): only meaningful with "
        "init_from_n_powerflow=True and a MultiSlack/VoltageControl extension "
        "active. Forces the pre-ground-truth cuDSS-solve derivation of "
        "slack_absorbed/vc_q even when lightsim2grid's own converged values are "
        "available -- an opt-in diagnostic, e.g. to keep testing cuDSS config "
        "choices in isolation.\n"
        "scaling_max_voltage_change_override / max_dVa_override / "
        "max_dVm_override: NR step-scaling (mirrors lightsim2grid's own "
        "MaxVoltageChangeScalingPolicy). By default (-1 / negative sentinels) "
        "mirrors whatever the grid's OWN get_ac_algo_config() has set -- opt-in, "
        "inheriting lightsim2grid's own configured policy. Pass 0/1 to force it "
        "off/on regardless of the grid's own config, and/or a non-negative "
        "max_dVa/max_dVm to override those specifically. Only meaningful when "
        "init_from_n_powerflow=False (the GPU actually iterates); without it, an "
        "undamped GPU Newton step can converge onto a different (sometimes "
        "spurious) root than lightsim2grid's own damped trajectory when seeded "
        "far from the solution (e.g. a flat/DC start).\n"
        "use_distributed_slack (default True): see _make_is_session_from_lsgrid.");

    m.def("_make_acpf_session_from_lsgrid_with_sbus",
        [](pybind11::object grid_py, Eigen::Ref<const CplxVect> Sbus,
           int max_iter, double tol, int device, ReorderingAlg reordering_alg,
           MatchingAlg matching_alg, PivotEpsilonAlg pivot_epsilon_alg, int ir_n_steps) {
            ls2g::LSGrid& grid = grid_py.cast<ls2g::LSGrid&>();
            pybind11::gil_scoped_release nogil;  // base-case solve
            return make_acpf_session_from_lsgrid_with_sbus(
                grid, Sbus, max_iter, tol, device, reordering_alg, matching_alg,
                pivot_epsilon_alg, ir_n_steps);
        },
        pybind11::arg("grid"),
        pybind11::arg("Sbus"),
        pybind11::arg("max_iter") = 10,
        pybind11::arg("tol")      = 1e-8,
        pybind11::arg("device")   = -1,
        pybind11::arg("reordering_alg") = ReorderingAlg::Default,
        pybind11::arg("matching_alg") = MatchingAlg::None,
        pybind11::arg("pivot_epsilon_alg") = PivotEpsilonAlg::Default,
        pybind11::arg("ir_n_steps") = 0,
        "Same as _make_acpf_session_from_lsgrid, but with a caller-supplied "
        "complex Sbus (solver numbering) instead of the grid's own Sbus. The "
        "augmented ledger structure is still read off the (previously solved) "
        "grid; only the numeric injections differ. Used by the differentiable "
        "power-flow path.");

    // Test-only: the outer-loop model driven from Python, its inner solves done by
    // the caller (tests/python/outer_loops/test_outer_model_cpu.py checks the host port of
    // lightsim2grid's loops without a GPU).
    struct OuterModelHarness {
        OuterInputs in;
        std::shared_ptr<outer::OuterHook> model;
    };
    pybind11::class_<OuterModelHarness>(m, "_OuterModelHarness")
        .def(pybind11::init([](pybind11::object grid_py, bool keep_trace, bool resume_from_n, const std::string& backend) {
                ls2g::LSGrid& grid = grid_py.cast<ls2g::LSGrid&>();
                OuterModelHarness h;
                h.in = extract_outer_inputs(grid, resume_from_n);
                outer::Ls2gModelOptions opt;
                opt.keep_trace = keep_trace;
                opt.resume_from_n = resume_from_n;
                if (backend == "host") h.model = outer::make_ls2g_outer_model(grid, h.in.ledger, opt);
                else if (backend == "device") h.model = outer::make_device_outer_model(grid, h.in.ledger, opt);
                else throw std::invalid_argument("backend must be 'host' or 'device'");
                return h;
            }), pybind11::arg("grid"), pybind11::arg("keep_trace") = true,
            pybind11::arg("resume_from_n") = false, pybind11::arg("backend") = "host")
        .def_property_readonly("V0", [](const OuterModelHarness& h) { return h.in.V0; })
        .def_property_readonly("slack", [](const OuterModelHarness& h) { return h.in.slack; })
        .def_property_readonly("pv", [](const OuterModelHarness& h) { return h.in.pv; })
        .def_property_readonly("pq", [](const OuterModelHarness& h) { return h.in.pq; })
        .def_property_readonly("pin_bus", [](const OuterModelHarness& h) { return h.model->layout().pin_bus; })
        .def_property_readonly("watch_bus", [](const OuterModelHarness& h) { return h.model->layout().watch_bus; })
        .def_property_readonly("realistic_bus", [](const OuterModelHarness& h) { return h.model->layout().realistic_bus; })
        .def_property_readonly("vm_col_of_bus", [](const OuterModelHarness& h) { return h.in.ledger.vm_col_of_bus; })
        .def_property_readonly("n_ctrl", [](const OuterModelHarness& h) { return h.model->layout().n_ctrl; })
        .def_property_readonly("slack_bus", [](const OuterModelHarness& h) { return h.model->layout().slack_bus; })
        .def_property_readonly("slack_col", [](const OuterModelHarness& h) { return h.in.ledger.slack_col; })
        .def_property_readonly("ledger", [](const OuterModelHarness& h) {
                const LedgerData& L = h.in.ledger;
                pybind11::dict d;
                d["p_row_of_bus"] = L.p_row_of_bus;   d["q_row_of_bus"] = L.q_row_of_bus;
                d["theta_col_of_bus"] = L.theta_col_of_bus; d["vm_col_of_bus"] = L.vm_col_of_bus;
                d["vc_bus"] = L.vc_bus; d["vc_kind"] = L.vc_kind; d["vc_group"] = L.vc_group;
                d["vc_slope"] = L.vc_slope; d["vc_weight"] = L.vc_weight; d["vc_q_held"] = L.vc_q_held;
                d["vc_reg_bus"] = L.vc_reg_bus; d["vc_grp_start"] = L.vc_grp_start;
                d["vc_grp_count"] = L.vc_grp_count; d["vc_v_set"] = L.vc_v_set;
                d["hvdc_bus1"] = L.hvdc_bus1; d["hvdc_bus2"] = L.hvdc_bus2; d["hvdc_p0"] = L.hvdc_p0;
                d["hvdc_k"] = L.hvdc_k; d["hvdc_lf1"] = L.hvdc_lf1; d["hvdc_lf2"] = L.hvdc_lf2;
                d["hvdc_r"] = L.hvdc_r; d["hvdc_pmax12"] = L.hvdc_pmax12; d["hvdc_pmax21"] = L.hvdc_pmax21;
                d["bc_trafo"] = L.bc_trafo; d["bc_bus1"] = L.bc_bus1; d["bc_bus2"] = L.bc_bus2;
                d["bc_phase"] = L.bc_phase; d["bc_ratio"] = L.bc_ratio;
                d["bc_shift_col"] = L.bc_shift_col; d["bc_ratio_col"] = L.bc_ratio_col;
                d["bc_sign"] = L.bc_sign; d["bc_rexp"] = L.bc_rexp; d["bc_side"] = L.bc_side;
                d["bc_p_target"] = L.bc_p_target; d["bc_yeff0"] = L.bc_yeff0;
                d["bc_grp_bus"] = L.bc_grp_bus; d["bc_grp_target"] = L.bc_grp_target;
                d["bc_grp_members"] = L.bc_grp_members;
                d["sc_bus"] = L.sc_bus; d["sc_col"] = L.sc_col; d["sc_b0"] = L.sc_b0;
                d["sc_grp_bus"] = L.sc_grp_bus; d["sc_grp_target"] = L.sc_grp_target;
                d["sc_grp_members"] = L.sc_grp_members;
                return d;
            })
        .def("set_row_targets", [](OuterModelHarness& h, int n_rows, std::vector<double> gen_p) {
                h.model->set_row_targets(n_rows, std::move(gen_p), {});
            })
        .def("begin", [](OuterModelHarness& h, int n_slots, int n_rows) { h.model->begin(n_slots, n_rows); })
        .def("load", [](OuterModelHarness& h, int slot, int row) { h.model->load(slot, row); })
        .def("controls", [](OuterModelHarness& h, int slot) {
                const outer::SlotControls& c = h.model->controls(slot);
                pybind11::dict d;
                d["pin"] = std::vector<int>(c.pin.begin(), c.pin.end());
                d["held_q"] = c.held_q;
                d["plan_held"] = std::vector<int>(c.plan_held.begin(), c.plan_held.end());
                d["v_set"] = c.v_set;
                d["hvdc_status"] = c.hvdc_status;
                d["sbus_bus"] = c.sbus_bus;
                d["sbus_dp"] = c.sbus_dp;
                d["sbus_dq"] = c.sbus_dq;
                d["vm_reset_bus"] = c.vm_reset_bus;
                d["vm_reset_vm"] = c.vm_reset_vm;
                d["bc_out"] = std::vector<int>(c.bc_out.begin(), c.bc_out.end());
                d["bc_retap"] = c.bc_retap;
                d["bc_tap"] = c.bc_tap;
                d["bc_a_tap"] = c.bc_a_tap;
                d["bc_rho_tap"] = c.bc_rho_tap;
                d["bc_ctl"] = std::vector<int>(c.bc_ctl.begin(), c.bc_ctl.end());
                d["bc_rctl"] = std::vector<int>(c.bc_rctl.begin(), c.bc_rctl.end());
                d["sc_set"] = c.sc_set;
                d["sc_b_new"] = c.sc_b_new;
                d["sc_ctl"] = std::vector<int>(c.sc_ctl.begin(), c.sc_ctl.end());
                d["slack_w"] = c.slack_w;
                return d;
            })
        .def("clear_vm_reset", [](OuterModelHarness& h, int slot) { h.model->clear_vm_reset(slot); })
        .def("set_row_overrides", [](OuterModelHarness& h, std::vector<std::vector<int>> branch_off,
                                     std::vector<std::vector<int>> masked,
                                     std::vector<std::vector<std::pair<int, int>>> gen_bus,
                                     std::vector<double> gen_slack_w, std::vector<double> storage_slack_w) {
                outer::RowOverrides ov;
                ov.branch_off = std::move(branch_off);
                ov.masked = std::move(masked);
                ov.gen_bus = std::move(gen_bus);
                ov.gen_slack_w = std::move(gen_slack_w);
                ov.storage_slack_w = std::move(storage_slack_w);
                h.model->set_row_overrides(std::move(ov));
            }, pybind11::arg("branch_off") = std::vector<std::vector<int>>{},
            pybind11::arg("masked") = std::vector<std::vector<int>>{},
            pybind11::arg("gen_bus") = std::vector<std::vector<std::pair<int, int>>>{},
            pybind11::arg("gen_slack_w") = std::vector<double>{},
            pybind11::arg("storage_slack_w") = std::vector<double>{},
            "per row, the branches it opens (lines then trafos), the solver buses "
            "handle_disconnected_grid masks, the generators it moves as (generator id, solver bus) "
            "and the slack weights it gives its units (n_rows x n_gen / n_rows x n_storage, "
            "row-major, NaN: the grid's; set_gen_slack_weights) (RowOverrides). Replaces ALL the "
            "rows' overrides (generators off, gen_v, lost power... are cleared): call it before "
            "begin().")
        .def("row_trafo_blocks", [](const OuterModelHarness& h, int row) {
                std::vector<int> t;
                std::vector<double> b;
                h.model->row_trafo_blocks(row, t, b);
                return std::make_pair(t, b);
            })
        .def("on_solved", [](OuterModelHarness& h, int slot, bool converged, int nr_iter, int inner_status,
                             std::vector<std::complex<double>> V, std::vector<std::complex<double>> S,
                             std::vector<std::complex<double>> Sb, std::vector<double> vc_q, bool unrealistic,
                             std::vector<double> bc_a, std::vector<double> bc_rho, std::vector<double> sc_b,
                             double slack_absorbed) {
                std::vector<double> vr, vi, sr, si, br, bi;
                for (auto z : V)  { vr.push_back(z.real()); vi.push_back(z.imag()); }
                for (auto z : S)  { sr.push_back(z.real()); si.push_back(z.imag()); }
                for (auto z : Sb) { br.push_back(z.real()); bi.push_back(z.imag()); }
                outer::SlotData d;
                d.v_re = vr.data(); d.v_im = vi.data(); d.s_re = sr.data(); d.s_im = si.data();
                d.sb_re = br.data(); d.sb_im = bi.data(); d.vc_q = vc_q.data(); d.unrealistic = unrealistic;
                d.slack_absorbed = slack_absorbed;
                const size_t n_bc = static_cast<size_t>(h.model->layout().n_bc);
                if (converged && (bc_a.size() != n_bc || bc_rho.size() != n_bc))
                    throw std::invalid_argument("on_solved: bc_a / bc_rho must hold one value per BranchControl transformer");
                d.bc_a = bc_a.data(); d.bc_rho = bc_rho.data();
                if (converged && sc_b.size() != static_cast<size_t>(h.model->layout().n_sc))
                    throw std::invalid_argument("on_solved: sc_b must hold one value per ShuntControl controller");
                d.sc_b = sc_b.data();
                int row_status = inner_status;
                const outer::Next next = h.model->on_solved(slot, converged, nr_iter, inner_status,
                                                            converged ? &d : nullptr, row_status);
                return std::make_pair(static_cast<int>(next), row_status);
            }, pybind11::arg("slot"), pybind11::arg("converged"), pybind11::arg("nr_iter"),
            pybind11::arg("inner_status"), pybind11::arg("V"), pybind11::arg("S"), pybind11::arg("Sb"),
            pybind11::arg("vc_q"), pybind11::arg("unrealistic"),
            pybind11::arg("bc_a") = std::vector<double>(), pybind11::arg("bc_rho") = std::vector<double>(),
            pybind11::arg("sc_b") = std::vector<double>(), pybind11::arg("slack_absorbed") = 0.)
        .def("row_result", [](const OuterModelHarness& h, int row) { return h.model->row_result(row); });

    pybind11::register_exception<outer::DeviceNotImplemented>(m, "OuterDeviceNotImplemented", PyExc_NotImplementedError);
    m.def("_outer_device_census",
        [](pybind11::object grid_py, bool resume_from_n) {
            const ls2g::LSGrid& grid = grid_py.cast<ls2g::LSGrid&>();
            const OuterInputs in = extract_outer_inputs(grid, resume_from_n);
            outer::Ls2gModelOptions opt;
            opt.resume_from_n = resume_from_n;
            std::vector<std::tuple<std::string, int, bool>> out;
            for (const auto& f : outer::outer_device_census(grid, in.ledger, opt))
                out.emplace_back(f.name, f.count, f.supported);
            return out;
        },
        pybind11::arg("grid"), pybind11::arg("resume_from_n") = false,
        "The features of a solved NROuter_* grid's outer loops, as (name, count, supported) "
        "triples: how many of each the grid has (0: none) and whether "
        "outer_loops_backend='device' implements it (docs/outer_loops_on_device.md).");

    m.def("_make_ca_outer_session_from_lsgrid",
        [](pybind11::object grid_py, int batch_size, int nb_iter, int device, bool flag,
           ReorderingAlg reordering_alg, MatchingAlg matching_alg, PivotEpsilonAlg pivot_epsilon_alg, int ir_n_steps,
           bool keep_trace, bool resume_from_n,
           int scaling_override, double max_dVa_override, double max_dVm_override, const std::string& outer_backend) {
            ls2g::LSGrid& grid = grid_py.cast<ls2g::LSGrid&>();
            pybind11::gil_scoped_release nogil;  // base-case solve
            return make_ca_outer_session_from_lsgrid(
                grid, batch_size, nb_iter, device, flag,
                reordering_alg, matching_alg, pivot_epsilon_alg, ir_n_steps, keep_trace, resume_from_n,
                scaling_override, max_dVa_override, max_dVm_override, outer_backend_flag(outer_backend));
        },
        pybind11::arg("grid"),
        pybind11::arg("batch_size") = 100,
        pybind11::arg("nb_iter") = 10,
        pybind11::arg("device") = -1,
        pybind11::arg("compute_limit_violations") = false,
        pybind11::arg("reordering_alg") = ReorderingAlg::Default,
        pybind11::arg("matching_alg") = MatchingAlg::None,
        pybind11::arg("pivot_epsilon_alg") = PivotEpsilonAlg::Default,
        pybind11::arg("ir_n_steps") = 0,
        pybind11::arg("keep_trace") = false,
        pybind11::arg("resume_from_n") = false,
        pybind11::arg("scaling_max_voltage_change_override") = -1,
        pybind11::arg("max_dVa_override") = -1.0,
        pybind11::arg("max_dVm_override") = -1.0,
        pybind11::arg("outer_backend") = "host",
        "A ContingencyAnalysisSession running the grid's outer loops (see _make_ss_outer_session_from_lsgrid).");

    m.def("_make_is_outer_session_from_lsgrid",
        [](pybind11::object grid_py, int batch_size, int nb_iter, int device, bool flag,
           ReorderingAlg reordering_alg, MatchingAlg matching_alg, PivotEpsilonAlg pivot_epsilon_alg, int ir_n_steps,
           bool keep_trace, bool resume_from_n,
           int scaling_override, double max_dVa_override, double max_dVm_override, const std::string& outer_backend) {
            ls2g::LSGrid& grid = grid_py.cast<ls2g::LSGrid&>();
            pybind11::gil_scoped_release nogil;  // base-case solve
            return make_is_outer_session_from_lsgrid(
                grid, batch_size, nb_iter, device, flag,
                reordering_alg, matching_alg, pivot_epsilon_alg, ir_n_steps, keep_trace, resume_from_n,
                scaling_override, max_dVa_override, max_dVm_override, outer_backend_flag(outer_backend));
        },
        pybind11::arg("grid"),
        pybind11::arg("batch_size") = 100,
        pybind11::arg("nb_iter") = 10,
        pybind11::arg("device") = -1,
        pybind11::arg("with_branch_data") = true,
        pybind11::arg("reordering_alg") = ReorderingAlg::Default,
        pybind11::arg("matching_alg") = MatchingAlg::None,
        pybind11::arg("pivot_epsilon_alg") = PivotEpsilonAlg::Default,
        pybind11::arg("ir_n_steps") = 0,
        pybind11::arg("keep_trace") = false,
        pybind11::arg("resume_from_n") = false,
        pybind11::arg("scaling_max_voltage_change_override") = -1,
        pybind11::arg("max_dVa_override") = -1.0,
        pybind11::arg("max_dVm_override") = -1.0,
        pybind11::arg("outer_backend") = "host",
        "An InjectionSweepSession running the grid's outer loops (see _make_ss_outer_session_from_lsgrid).");

    m.def("_make_ss_outer_session_from_lsgrid",
        [](pybind11::object grid_py, int batch_size, int nb_iter, int device,
           bool compute_limit_violations, ReorderingAlg reordering_alg,
           MatchingAlg matching_alg, PivotEpsilonAlg pivot_epsilon_alg, int ir_n_steps, bool keep_trace,
           bool resume_from_n,
           int scaling_override, double max_dVa_override, double max_dVm_override, const std::string& outer_backend) {
            ls2g::LSGrid& grid = grid_py.cast<ls2g::LSGrid&>();
            pybind11::gil_scoped_release nogil;  // base-case solve
            return make_ss_outer_session_from_lsgrid(
                grid, batch_size, nb_iter, device, compute_limit_violations,
                reordering_alg, matching_alg, pivot_epsilon_alg, ir_n_steps, keep_trace, resume_from_n,
                scaling_override, max_dVa_override, max_dVm_override, outer_backend_flag(outer_backend));
        },
        pybind11::arg("grid"),
        pybind11::arg("batch_size") = 100,
        pybind11::arg("nb_iter") = 10,
        pybind11::arg("device") = -1,
        pybind11::arg("compute_limit_violations") = false,
        pybind11::arg("reordering_alg") = ReorderingAlg::Default,
        pybind11::arg("matching_alg") = MatchingAlg::None,
        pybind11::arg("pivot_epsilon_alg") = PivotEpsilonAlg::Default,
        pybind11::arg("ir_n_steps") = 0,
        pybind11::arg("keep_trace") = false,
        pybind11::arg("resume_from_n") = false,
        pybind11::arg("scaling_max_voltage_change_override") = -1,
        pybind11::arg("max_dVa_override") = -1.0,
        pybind11::arg("max_dVm_override") = -1.0,
        pybind11::arg("outer_backend") = "host",
        "A ScenarioSweepSession running the grid's outer loops (its algorithm an "
        "NROuter_* one, solved): continuous scheduling; each row starts from the grid's "
        "voltages, its generators' buses at their set-points, and default controls. "
        "nb_iter is the iteration budget of each inner solve.");

    m.attr("have_ls2g_bridge") = true;
    // the outer loops need lightsim2grid's NROuter_* (branch dev_outer_batch_perf)
    m.attr("have_ls2g_outer_loops") = bridge_has_outer_loops();
    // ... and resuming its rows from the grid's own solve needs its loops' state
    m.attr("have_ls2g_outer_resume") = bridge_has_outer_loops();
    // the PQ -> PV release plan needs lightsim2grid PR #216 (can_be_pv)
    m.attr("have_ls2g_gen_pv_release") = bridge_has_gen_pv_release();
    // the held controllers need lightsim2grid PR #220 (set_hold_frozen_regulators)
    m.attr("have_ls2g_hold_frozen") = bridge_has_hold_frozen();
    // ScenarioSweep's per-row branch parameters / slack weights need lightsim2grid PR #303
    m.attr("have_ls2g_branch_params") = bridge_has_branch_params();
#else
    m.attr("have_ls2g_bridge") = false;
    m.attr("have_ls2g_outer_loops") = false;
    m.attr("have_ls2g_outer_resume") = false;
    m.attr("have_ls2g_gen_pv_release") = false;
    m.attr("have_ls2g_hold_frozen") = false;
    m.attr("have_ls2g_branch_params") = false;
#endif

    m.def("solve_cudss_raw", &solve_cudss_raw,
        pybind11::call_guard<pybind11::gil_scoped_release>(),
        pybind11::arg("dim"),
        pybind11::arg("indptr"),
        pybind11::arg("indices"),
        pybind11::arg("data"),
        pybind11::arg("rhs"),
        pybind11::arg("device") = -1,
        pybind11::arg("reordering_alg") = ReorderingAlg::Default,
        pybind11::arg("matching_alg") = MatchingAlg::None,
        pybind11::arg("pivot_epsilon_alg") = PivotEpsilonAlg::Default,
        pybind11::arg("ir_n_steps") = 0,
        "Solve J*dx = rhs via gpusim2grid's own cuDSS wrapper (analyze -> "
        "factorize -> solve), completely decoupled from any grid/power-flow "
        "construction: J is supplied directly as CSR (indptr, indices, data). "
        "reordering_alg: ReorderingAlg, CUDSS_CONFIG_REORDERING_ALG choice for "
        "the ANALYSIS phase. "
        "matching_alg: MatchingAlg, CUDSS_CONFIG_MATCHING_ALG choice for the "
        "ANALYSIS phase. "
        "pivot_epsilon_alg: PivotEpsilonAlg, CUDSS_CONFIG_PIVOT_EPSILON_ALG "
        "choice for the ANALYSIS phase. "
        "For validating cuDSS on an arbitrary dumped (J, F) pair (e.g. from "
        "AcPfNrSession::get_J()/get_F()), see repro_cudss_bug_standalone.py.");

    pybind11::class_<CudssBatchBenchResult>(m, "CudssBatchBenchResult",
        "benchmark_cudss_batch_raw() output: wall-clock ms per cuDSS phase "
        "(stream-synchronized), cuDSS factor statistics, solution sanity check.")
        .def_readonly("dim", &CudssBatchBenchResult::dim)
        .def_readonly("nnz", &CudssBatchBenchResult::nnz)
        .def_readonly("batch_size", &CudssBatchBenchResult::batch_size)
        .def_readonly("context_init_ms", &CudssBatchBenchResult::context_init_ms)
        .def_readonly("analysis_ms", &CudssBatchBenchResult::analysis_ms)
        .def_readonly("factorize_ms", &CudssBatchBenchResult::factorize_ms)
        .def_readonly("refactorize_ms", &CudssBatchBenchResult::refactorize_ms,
                      "Mean REFACTORIZATION wall ms")
        .def_readonly("solve_ms", &CudssBatchBenchResult::solve_ms, "Mean SOLVE wall ms")
        .def_readonly("n_refactorize", &CudssBatchBenchResult::n_refactorize)
        .def_readonly("lu_nnz", &CudssBatchBenchResult::lu_nnz, "CUDSS_DATA_LU_NNZ of one system (-1 = not reported)")
        .def_readonly("mem_device_permanent", &CudssBatchBenchResult::mem_device_permanent)
        .def_readonly("mem_device_peak", &CudssBatchBenchResult::mem_device_peak)
        .def_readonly("mem_host_permanent", &CudssBatchBenchResult::mem_host_permanent)
        .def_readonly("mem_host_peak", &CudssBatchBenchResult::mem_host_peak)
        .def_readonly("max_rel_residual", &CudssBatchBenchResult::max_rel_residual,
                      "max over slots of ||A x - b||inf / ||b||inf (b = A*1)")
        .def_readonly("n_nonfinite_slots", &CudssBatchBenchResult::n_nonfinite_slots)
        .def_readonly("n_groups", &CudssBatchBenchResult::n_groups)
        .def_readonly("group_cycle_ms", &CudssBatchBenchResult::group_cycle_ms,
                      "Mean wall ms per group of one cycle (rebind + REFACTORIZATION + "
                      "SOLVE per group, one stream sync per cycle)")
        .def_readonly("n_handles", &CudssBatchBenchResult::n_handles)
        .def_readonly("handle_launch", &CudssBatchBenchResult::handle_launch)
        .def_readonly("handle_setup_ms", &CudssBatchBenchResult::handle_setup_ms,
                      "Wall ms to create, analyse and factorize handles 1..n_handles-1")
        .def_readonly("handle_round_ms", &CudssBatchBenchResult::handle_round_ms,
                      "Mean wall ms of one round over all the handles (rhs reset + "
                      "REFACTORIZATION + SOLVE each)")
        .def_readonly("n_active", &CudssBatchBenchResult::n_active)
        .def_readonly("active_max_rel_residual", &CudssBatchBenchResult::active_max_rel_residual,
                      "Own LU active prefix: residual of its first n_active matrices, their "
                      "values tripled before that call, refactorized and solved alone "
                      "(-1 = not run)")
        .def_readonly("n_inactive_touched", &CudssBatchBenchResult::n_inactive_touched,
                      "Solution entries past the prefix that call changed (0 expected; -1 = not run)")
        .def_readonly("inactive_max_rel_residual", &CudssBatchBenchResult::inactive_max_rel_residual,
                      "Past the prefix, the solve on the factors held from before (their "
                      "values were doubled meanwhile; -1 = not run)");

    pybind11::class_<TailCalibration>(m, "TailCalibration",
        "calibrate_tail_cudss() output: mean wall ms of one cuDSS REFACTORIZATION + SOLVE on "
        "the full batch and on one group of the continuous tail, and the cudss_tail "
        "nb_groups they imply.")
        .def_readonly("batch_size", &TailCalibration::batch_size)
        .def_readonly("group_size", &TailCalibration::group_size)
        .def_readonly("n_repeat", &TailCalibration::n_repeat)
        .def_readonly("t_full_ms", &TailCalibration::t_full_ms,
                      "Mean wall ms of REFACTORIZATION + SOLVE on batch_size matrices")
        .def_readonly("t_group_ms", &TailCalibration::t_group_ms,
                      "Mean wall ms of REFACTORIZATION + SOLVE on group_size matrices")
        .def_readonly("nb_groups", &TailCalibration::nb_groups,
                      "floor(t_full_ms / t_group_ms): the tail's groups pay up to this many "
                      "(0 when group_size >= batch_size)")
        .def("__repr__", [](const TailCalibration& c) {
            return "TailCalibration(batch_size=" + std::to_string(c.batch_size)
                + ", group_size=" + std::to_string(c.group_size)
                + ", t_full_ms=" + std::to_string(c.t_full_ms)
                + ", t_group_ms=" + std::to_string(c.t_group_ms)
                + ", nb_groups=" + std::to_string(c.nb_groups) + ")";
        });

    pybind11::class_<CudssTailConfig>(m, "CudssTailConfig",
        "The continuous tail with cuDSS (contingency/tail_config.hpp): whole groups of "
        "group_size matrices on one more cuDSS handle, at most nb_groups of them "
        "(-1: floor((slots / 2) / group_size), the tail starts once half the batch is free).")
        .def(pybind11::init<>())
        .def_readwrite("enabled", &CudssTailConfig::enabled)
        .def_readwrite("group_size", &CudssTailConfig::group_size)
        .def_readwrite("nb_groups", &CudssTailConfig::nb_groups)
        .def(pybind11::self == pybind11::self);
    pybind11::class_<OwnLuTailConfig>(m, "OwnLuTailConfig",
        "The continuous tail with the own LU (contingency/tail_config.hpp): the batch starts "
        "decreasing once decrease_start_free_slots slots are free, then by "
        "decrease_step_size slots at a time (S - f, S - f - k, ..., then 1).")
        .def(pybind11::init<>())
        .def_readwrite("enabled", &OwnLuTailConfig::enabled)
        .def_readwrite("decrease_start_free_slots", &OwnLuTailConfig::decrease_start_free_slots)
        .def_readwrite("decrease_step_size", &OwnLuTailConfig::decrease_step_size)
        .def(pybind11::self == pybind11::self);
    pybind11::class_<TailConfig>(m, "TailConfig",
        "Both linear solvers' tail settings; a run uses its solver's (built by the facades "
        "from cudss_tail / own_lu_tail).")
        .def(pybind11::init<>())
        .def_readwrite("cudss", &TailConfig::cudss)
        .def_readwrite("own_lu", &TailConfig::own_lu)
        .def(pybind11::self == pybind11::self);
    pybind11::class_<TailPlan>(m, "TailPlan",
        "make_tail_plan() output: what a continuous run of n_slots slots does with its tail.")
        .def_readonly("on", &TailPlan::on)
        .def_readonly("prefix", &TailPlan::prefix)
        .def_readonly("n_slots", &TailPlan::n_slots)
        .def_readonly("first", &TailPlan::first)
        .def_readonly("step", &TailPlan::step)
        .def_readonly("nb_groups", &TailPlan::nb_groups)
        .def_readonly("reason", &TailPlan::reason);
    m.def("check_tail_config", &check_tail_config, pybind11::arg("config"),
          "Raise ValueError naming the first out-of-range field of a TailConfig.");
    m.def("default_cudss_tail_nb_groups", &default_cudss_tail_nb_groups,
          pybind11::arg("n_slots"), pybind11::arg("group_size"),
          "floor((n_slots / 2) / group_size): cudss_tail's default nb_groups.");
    m.def("make_tail_plan", &make_tail_plan, pybind11::arg("config"), pybind11::arg("own_lu"),
          pybind11::arg("refactor_every"), pybind11::arg("n_slots"),
          "The tail a continuous run of n_slots slots runs (host only, what the driver uses).");
    m.def("tail_slots", &tail_slots, pybind11::arg("plan"), pybind11::arg("n_cur"), pybind11::arg("n_live"),
          "The slot count a round runs on with n_live live rows and an empty queue, the rounds "
          "running on n_cur slots now (0 = unchanged). Host only, what the driver uses.");
    pybind11::class_<TailApplied>(m, "TailApplied",
        "What a session's last run did with its continuous tail (valid = False before the "
        "first run): the 'applied' column of the run options report.")
        .def_readonly("valid", &TailApplied::valid)
        .def_readonly("solver", &TailApplied::solver)
        .def_readonly("on", &TailApplied::on)
        .def_readonly("reason", &TailApplied::reason)
        .def_readonly("n_slots", &TailApplied::n_slots)
        .def_readonly("group_size", &TailApplied::group_size)
        .def_readonly("nb_groups", &TailApplied::nb_groups)
        .def_readonly("decrease_start_free_slots", &TailApplied::decrease_start_free_slots)
        .def_readonly("decrease_step_size", &TailApplied::decrease_step_size)
        .def_readonly("entered_slots", &TailApplied::entered_slots)
        .def_readonly("entered_live", &TailApplied::entered_live)
        .def_readonly("last_slots", &TailApplied::last_slots)
        .def_readonly("rounds", &TailApplied::rounds);

    m.def("check_own_lu_config", &own_lu::check_config,
        pybind11::arg("reordering_alg"), pybind11::arg("matching_alg"),
        "Raise ValueError unless linear_solver='own_lu' can take this reordering_alg "
        "and matching_alg (it never pivots: no matching, an order computed on the host).");

    m.def("benchmark_cudss_batch_raw", &benchmark_cudss_batch_raw,
        pybind11::call_guard<pybind11::gil_scoped_release>(),
        pybind11::arg("dim"),
        pybind11::arg("indptr"),
        pybind11::arg("indices"),
        pybind11::arg("data"),
        pybind11::arg("batch_size"),
        pybind11::arg("n_refactorize") = 4,
        pybind11::arg("device") = -1,
        pybind11::arg("reordering_alg") = ReorderingAlg::Default,
        pybind11::arg("matching_alg") = MatchingAlg::None,
        pybind11::arg("pivot_epsilon_alg") = PivotEpsilonAlg::Default,
        pybind11::arg("ir_n_steps") = 0,
        pybind11::arg("n_groups") = 1,
        pybind11::arg("n_handles") = 1,
        pybind11::arg("handle_launch") = "serial",
        pybind11::arg("linear_solver") = LinearSolver::Cudss,
        pybind11::arg("n_active") = 0,
        pybind11::arg("own_lu_config") = OwnLuConfig{},
        "Time gpusim2grid's CudssBatchSolver (the NR driver's own cuDSS path, "
        "same batch-mode env variables and config knobs) on an arbitrary CSR "
        "matrix replicated batch_size times: ANALYSIS, FACTORIZATION, then "
        "n_refactorize REFACTORIZATION + SOLVE pairs. rhs = A*1. Returns a "
        "CudssBatchBenchResult with per-phase wall ms, CUDSS_DATA_LU_NNZ and "
        "CUDSS_DATA_MEMORY_ESTIMATES. For sizing a Jacobian no session builds yet. "
        "n_groups > 1: one handle of batch_size matrices cycled over n_groups "
        "slices (rebind, REFACTORIZATION, SOLVE per slice; group_cycle_ms), as "
        "the continuous schedule's tail does. "
        "n_handles > 1: that many independent handles of batch_size matrices "
        "(handle_round_ms), launched from one stream ('serial'), one stream "
        "each ('streams') or one stream and one host thread each ('threads'). "
        "n_active > 0 (own LU): the active-prefix check (active_max_rel_residual, "
        "n_inactive_touched, inactive_max_rel_residual).");

    m.def("set_async_timers", &set_async_timers, pybind11::arg("on"),
          "Process-wide: the per-phase timers stop waiting for the GPU (their gpu_ms reads 0). The batch "
          "facades set it before every run from the async_timers option (process default, else "
          "GPUSIM2GRID_ASYNC_TIMERS); see docs/dev_notes/run_options.md.");
    m.def("get_async_timers", &get_async_timers,
          "Whether the per-phase timers run without waiting for the GPU (set_async_timers).");
    m.def("clear_solver_cache", [] {
            own_lu::clear_plan_cache();
#ifdef GPUSIM2GRID_HAVE_TOP_LU
            top_lu::clear_template_cache();
#endif
        },
        pybind11::call_guard<pybind11::gil_scoped_release>(),
        "Free what linear_solver='own_lu' keeps per Jacobian pattern after its solvers are gone (the last 4 "
        "patterns, so that a new session on one of them starts faster): host memory, and device memory with "
        "own LU top (OwnLuOptions.top). Safe while sessions are alive: they keep what they use. The next session "
        "on a pattern rebuilds it.");
#ifdef GPUSIM2GRID_HAVE_TOP_LU
    m.def("_own_lu_top_pdl_probe", &top_lu::pdl_probe,
        "Test only: (a kernel of own_lu_top may start before its predecessor has finished, the compiled "
        "kernels wait for that predecessor), on the current device.");
    m.def("_own_lu_top_low_rank_templates", &top_lu::low_rank_templates,
        "Test only: how many of the Jacobian patterns kept for own_lu_top hold the low-rank path's tables.");
#endif
    m.def("warmup", &warmup,
        pybind11::call_guard<pybind11::gil_scoped_release>(),
        pybind11::arg("device") = -1,
        "Pay CUDA/cuSPARSE/cuDSS one-time initialization up front and return "
        "the wall-clock milliseconds it took.\n\n"
        "The first AcPfGPU / ContingencyAnalysisGPU / InjectionSweepGPU built "
        "in a process absorbs CUDA-context creation plus the cuSPARSE/cuDSS "
        "dlopen + PTX-JIT -- tens of ms that scale with nothing and never "
        "recur. That cost is reported separately as t_context_init_ms, but it "
        "still sits inside whatever stopwatch wraps construction, and in a "
        "benchmark loop over several grids it is charged entirely to whichever "
        "grid runs first. Call this once before the loop and every session "
        "afterwards reports (and takes) only its own work.\n\n"
        "Runs a trivial 2x2 cuSPARSE SpMV and cuDSS analyze/factorize/solve, "
        "single-system and uniform-batch, then throws the results away. "
        "device: CUDA device ordinal, or -1 for the current device. "
        "Idempotent.");

    // -----------------------------------------------------------------
    // Compilation options — queryable at runtime
    // -----------------------------------------------------------------
#ifdef GPUSIM2GRID_REAL_FLOAT
    m.attr("is_fp32") = true;
#else
    m.attr("is_fp32") = false;
#endif
    m.def("_loaded_library_needs", &loaded_library_needs, pybind11::arg("prefixes"),
        "[(path, [DT_NEEDED...])] of the shared libraries loaded in this process whose "
        "file name starts with one of `prefixes` (Linux; empty elsewhere). Used by "
        "gpusim2grid._build_checks.");
    m.def("_cuda_driver_version", &cuda_driver_version,
        "cudaDriverGetVersion (e.g. 13000), 0 without a driver.");
}