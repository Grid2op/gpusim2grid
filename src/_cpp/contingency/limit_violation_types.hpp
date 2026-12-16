// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#ifndef LIMIT_VIOLATION_TYPES_HPP
#define LIMIT_VIOLATION_TYPES_HPP

// =============================================================================
// contingency/limit_violation_types.hpp
//
// Shared int codes for compute_limit_violations, mirroring lightsim2grid's
// ls2g::ViolationElementType / ls2g::LimitViolationType (LimitViolation.hpp,
// improve_const_ref branch) exactly, GRID/NOT_SIMULATED/DIVERGENCE included.
// The fused GPU kernel (check_limit_violations_kernel) already computes a
// per-contingency residual check as a precondition to trusting V for the
// bus/branch checks, so folding a GRID-element-type record into the same
// compact output avoids a second round trip for callers of get_violations().
// Note the two codes are written from two different layers, not both from
// the kernel: DIVERGENCE is written by check_limit_violations_kernel itself
// (a contingency it was actually invoked on, but whose residual is NaN or
// exceeds tol); NOT_SIMULATED is written by the Python session layer
// (contingency_analysis/__init__.py's get_violations()) for a contingency
// the pre-check dropped before the chunk loop ever reached this kernel --
// see BatchPfDriver's d_violation_count -1 sentinel.
//
// Not pybind-bound: the kernel writes raw ints, and the Python facade mirrors
// these values as plain enum.IntEnum. Kept in one named place so the codes
// used by the kernels (violation_kernels.cu's constexpr mirror), the Python
// facade (_limit_violations.py), and this doc all agree by construction --
// THREE places to update for any new code.
// =============================================================================

// HVDC (=4): the element a droop P-saturation violation is reported on.
// GENERATOR (=5) / STORAGE (=6): a machine carrying the distributed slack whose
// converged ACTIVE power left its own [min_p, max_p] (lightsim2grid's
// GenPCheck.hpp; the two families take a share under the same rule, so one
// check walks both). A storage unit's value/limit are in the GENERATOR
// convention (positive = injected), like an IIDM battery's own min_p/max_p and
// unlike the LOAD-convention target_p_mw lightsim2grid stores for it.
// SVC (=7): an idle SVC carrying a standby automaton that the voltage of the
// bus it regulates would switch on (lightsim2grid's SvcStandbyCheck.hpp).
enum class ViolationElementType : int {
    BUS = 0, LINE = 1, TRAFO = 2, GRID = 3, HVDC = 4, GENERATOR = 5, STORAGE = 6, SVC = 7
};
enum class LimitViolationType  : int {
    LOW_VOLTAGE = 0, HIGH_VOLTAGE = 1, CURRENT = 2,
    NOT_SIMULATED = 3,  // pre-check (graph connectivity) skipped it, solver never invoked
    DIVERGENCE = 4,     // solver was invoked but did not converge (or produced NaN)
    // The reactive power the machines holding ONE BUS' voltage had to produce
    // left the SUM of what they own (lightsim2grid PR #206,
    // compute_physical_violations). Not a limit one may choose to exceed: the
    // converged solution is not a state the grid can reach. Written by
    // check_bus_q_violations_kernel; element_id is the SOLVER bus id (unlike
    // lightsim2grid, which reports the grid-model id), value/limit in MVAr.
    LOW_Q = 5,
    HIGH_Q = 6,
    // A droop ("AC emulation") HVDC line in LINEAR regime whose theta-driven
    // flow exceeds pmax in the direction it flows -- OpenLoadFlow's
    // HvdcAcEmulationLimits outer loop would saturate it (compute_hvdc_p_
    // violations). element_type HVDC, element_id the grid hvdc id, side 1
    // (saturates 1->2, p1 > pmax_1to2) or 2 (saturates 2->1, p2 > pmax_2to1),
    // value/limit in MW. Written by check_hvdc_p_violations_kernel.
    // On a GENERATOR / STORAGE (check_gen_p_violations_kernel): the distributed
    // slack -- solved inside the Jacobian by participation factors that know
    // nothing about limits -- asked the machine for more than its max_p_mw
    // (lightsim2grid's name for both cases, HIGH_P).
    HVDC_P_SATURATION = 7,
    HIGH_P = 7,
    // ... and the other way: a slack GENERATOR / STORAGE below its min_p_mw
    // (an hvdc line's two directions are two HIGH_P with a different side).
    LOW_P = 8,
    // A PQ GENERATOR the caller flagged as pinned at its MINIMUM reactive power
    // by an outer loop (lightsim2grid's can_be_pv) whose regulated bus sits
    // BELOW the target it would hold: it absorbs too much for that target, and
    // OpenLoadFlow's ReactiveLimits loop would switch it back to PV (its
    // PQ -> PV direction, the mirror of LOW_Q / HIGH_Q; lightsim2grid PR #216).
    // element_id the generator id, value the regulated bus' voltage and limit
    // the target, both in kV. Written by check_gen_pv_release_violations_kernel.
    LOW_VOLTAGE_AT_MIN_Q = 9,
    // ... and the mirror: pinned at its MAXIMUM, regulated bus ABOVE the target.
    HIGH_VOLTAGE_AT_MAX_Q = 10,
    // A non-regulating SVC the caller flagged as left idle under its standby
    // automaton (lightsim2grid's LSGrid::set_svc_standby) whose regulated bus
    // sits BELOW the automaton's low threshold: OpenLoadFlow's
    // MonitoringVoltageOuterLoop would switch it to voltage control.
    // element_type SVC, element_id the svc id, value the regulated bus'
    // voltage and limit the threshold, both in kV. Written by
    // check_gen_pv_release_violations_kernel (the SVC entries of its plan).
    LOW_VOLTAGE_SVC_STANDBY = 11,
    // ... and the mirror: regulated bus ABOVE the high threshold.
    HIGH_VOLTAGE_SVC_STANDBY = 12,
    // A generator regulating a REMOTE bus whose OWN bus sits BELOW the
    // realistic range the caller set (lightsim2grid's
    // LSGrid::set_remote_voltage_control_vm_range): OpenLoadFlow's robust
    // remote voltage control would switch it to PQ. element_type GENERATOR,
    // value its own bus' voltage and limit the bound, both in kV. Written by
    // check_gen_pv_release_violations_kernel (the remote control entries of
    // its plan).
    LOW_VOLTAGE_REMOTE_CONTROL = 13,
    // ... and the mirror: own bus ABOVE the range.
    HIGH_VOLTAGE_REMOTE_CONTROL = 14,
    // An HVDC line an outer loop froze at its AC-emulation limit (lightsim2grid's
    // LSGrid::set_hvdc_ac_emulation_frozen) whose droop, from this row's angles, asks for
    // less than that limit: OpenLoadFlow would have left it in AC emulation. element_type
    // HVDC, side the direction it is frozen in, value that flow, limit the pmax, MW.
    // Written by check_hvdc_p_violations_kernel.
    HVDC_AC_EMULATION_RELEASE = 15,
    // The types 16-20 mirror lightsim2grid's outer-loop detection (LimitViolation.hpp,
    // ViolationCategory::CONTROL); no gpusim2grid kernel writes them yet.
    // The single slack bus absorbed more than OpenLoadFlow's slackBusPMaxMismatch: its
    // DistributedSlack loop would share it. element_type GRID, value the mismatch and
    // limit the threshold, MW.
    SLACK_MISMATCH = 16,
    // A phase tap changer regulating the active power of one side off its target by more
    // than its deadband (TRAFO, value / limit in MW).
    PHASE_CONTROL_P = 17,
    // A phase tap changer limiting the current of one side above that limit (TRAFO, A).
    PHASE_LIMITER_CURRENT = 18,
    // A bus that ratio tap changers regulate off their target by more than half the
    // deadband (BUS, kV).
    TRANSFORMER_VOLTAGE_DEADBAND = 19,
    // A bus that shunt sections regulate off its target (BUS, kV).
    SHUNT_VOLTAGE_CONTROL = 20,
    // GRID, written by the Python session layer: what the batch could not run (a row
    // get_batch_unsupported_reasons names)
    BATCH_UNSUPPORTED = 21,
    // A row the outer loops gave up on (lightsim2grid PR #314), GRID, written by the Python
    // session layer from the row's status: its last state was outside the realistic voltage
    // band (followed by one BUS record per bus outside it, value its voltage and limit the
    // bound it crossed, kV; element_id the solver bus) ...
    UNREALISTIC_STATE = 22,
    // ... or a loop failed (an OUTER_UNSTABLE row is a DIVERGENCE, as lightsim2grid's).
    OUTER_LOOP_FAILED = 23,
    // The linear solver failed (lightsim2grid's SingularMatrix, ...): mirrored, never written.
    SOLVER_FAILED = 24
};

// What KIND of statement a violation is -- a pure function of its type, so the
// two can never disagree (mirrors lightsim2grid's ViolationCategory exactly).
//   OPERATIONAL : a limit the grid CAN leave (voltage band, current rating).
//   PHYSICAL    : a limit of the equipment itself, which nothing can leave: the
//                 converged solution is not physically realizable (LOW_Q,
//                 HIGH_Q, HIGH_P / HVDC_P_SATURATION, LOW_P,
//                 LOW_VOLTAGE_REMOTE_CONTROL, HIGH_VOLTAGE_REMOTE_CONTROL).
//   SOLVER      : not a limit at all (NOT_SIMULATED, DIVERGENCE, BATCH_UNSUPPORTED,
//                 UNREALISTIC_STATE, OUTER_LOOP_FAILED, SOLVER_FAILED).
//   CONTROL     : a control or automaton the solution did not apply; the state is
//                 reachable, just not the one the controls settle in
//                 (LOW_VOLTAGE_AT_MIN_Q, HIGH_VOLTAGE_AT_MAX_Q,
//                 LOW_VOLTAGE_SVC_STANDBY, HIGH_VOLTAGE_SVC_STANDBY,
//                 HVDC_AC_EMULATION_RELEASE and the types 16-20).
enum class ViolationCategory : int { OPERATIONAL = 0, PHYSICAL = 1, SOLVER = 2, CONTROL = 3 };

inline ViolationCategory violation_category(LimitViolationType t) noexcept
{
    switch (t) {
        case LimitViolationType::LOW_VOLTAGE:
        case LimitViolationType::HIGH_VOLTAGE:
        case LimitViolationType::CURRENT:
            return ViolationCategory::OPERATIONAL;
        case LimitViolationType::LOW_Q:
        case LimitViolationType::HIGH_Q:
        case LimitViolationType::HVDC_P_SATURATION:   // == HIGH_P
        case LimitViolationType::LOW_P:
        case LimitViolationType::LOW_VOLTAGE_REMOTE_CONTROL:
        case LimitViolationType::HIGH_VOLTAGE_REMOTE_CONTROL:
            return ViolationCategory::PHYSICAL;
        case LimitViolationType::LOW_VOLTAGE_AT_MIN_Q:
        case LimitViolationType::HIGH_VOLTAGE_AT_MAX_Q:
        case LimitViolationType::LOW_VOLTAGE_SVC_STANDBY:
        case LimitViolationType::HIGH_VOLTAGE_SVC_STANDBY:
        case LimitViolationType::HVDC_AC_EMULATION_RELEASE:
        case LimitViolationType::SLACK_MISMATCH:
        case LimitViolationType::PHASE_CONTROL_P:
        case LimitViolationType::PHASE_LIMITER_CURRENT:
        case LimitViolationType::TRANSFORMER_VOLTAGE_DEADBAND:
        case LimitViolationType::SHUNT_VOLTAGE_CONTROL:
            return ViolationCategory::CONTROL;
        default:  // NOT_SIMULATED, DIVERGENCE, BATCH_UNSUPPORTED, UNREALISTIC_STATE, ...
            return ViolationCategory::SOLVER;
    }
}

// Record groups per row of each batched check: the kernels keep, for EACH
// violation type, the `capacity` most severe records (sorted most severe
// first), so a row's slice of the flat output buffers is
// N_*_VIOLATION_GROUPS * capacity long (the records themselves packed at its
// front, group after group, `count` of them). DIVERGENCE (a single record
// replacing everything else) needs no group of its own.
constexpr int N_OPERATIONAL_VIOLATION_GROUPS = 3;   // CURRENT, LOW_VOLTAGE, HIGH_VOLTAGE
constexpr int N_BUS_Q_VIOLATION_GROUPS       = 2;   // LOW_Q, HIGH_Q
constexpr int N_HVDC_P_VIOLATION_GROUPS      = 2;   // HIGH_P (either side), HVDC_AC_EMULATION_RELEASE
constexpr int N_GEN_P_VIOLATION_GROUPS       = 2;   // LOW_P, HIGH_P (generators and storage units together)
// LOW_VOLTAGE_AT_MIN_Q, HIGH_VOLTAGE_AT_MAX_Q (generators), then
// LOW_VOLTAGE_SVC_STANDBY, HIGH_VOLTAGE_SVC_STANDBY (the SVC entries of the same plan),
// then LOW_VOLTAGE_REMOTE_CONTROL, HIGH_VOLTAGE_REMOTE_CONTROL (its remote control entries)
constexpr int N_GEN_PV_RELEASE_VIOLATION_GROUPS = 6;

#endif  // LIMIT_VIOLATION_TYPES_HPP
