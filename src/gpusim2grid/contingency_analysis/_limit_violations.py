# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Types and pre-contingency ("n") helper for compute_limit_violations.

The batch (contingency) case is computed on-device, fused into each chunk's
power flow (see ContingencyAnalysisSession::set_limits() /
check_limit_violations_kernel) -- these types are the Python-facing mirror of
that kernel's compact int-coded output. The pre-contingency case is a single
voltage vector, not a batch, so it stays pure Python/CPU (compute_violations_n
below).
"""

from __future__ import annotations

__all__ = [
    "ViolationElementType",
    "LimitViolationType",
    "ViolationCategory",
    "violation_category",
    "LimitViolation",
    "compute_violations_n",
    "bus_q_violations_from_result",
    "hvdc_p_violations_from_result",
    "gen_p_violations_from_result",
    "gen_pv_release_violations_from_result",
    "LimitViolationsEngineMixin",
    "LimitViolationsFacadeMixin",
]

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Any, Generic, TypeVar

import numpy as np

if TYPE_CHECKING:
    from .._gpusim2grid import (
        BusQViolationsResult,
        ContingencyAnalysisSession,
        GenPViolationsResult,
        GenPvReleaseViolationsResult,
        HvdcPViolationsResult,
        ScenarioSweepSession,
    )
    from .._typing import ComplexArray, FloatArray, IntArray


class ViolationElementType(IntEnum):
    """Mirrors lightsim2grid's ls2g::ViolationElementType exactly (including
    GRID, NOT_SIMULATED's element, and HVDC / GENERATOR / STORAGE / SVC, the
    elements the PHYSICAL checks of ``compute_physical_violations`` report on)."""
    BUS = 0
    LINE = 1
    TRAFO = 2
    GRID = 3  # the whole grid/contingency, not a specific element
    HVDC = 4  # an hvdc line (compute_physical_violations)
    #: A generator / a storage unit, by its own container id: its ACTIVE power
    #: (LOW_P / HIGH_P, the distributed slack asked it for more than it has)
    #: and, for a PQ generator flagged as pinned at a reactive limit, the
    #: voltage of the bus it would regulate (LOW_VOLTAGE_AT_MIN_Q /
    #: HIGH_VOLTAGE_AT_MAX_Q). A REGULATING machine's reactive violation is
    #: reported on the BUS instead, because how a bus' reactive power is
    #: divided between its machines is a convention, while the active one is
    #: divided by the participation factors the caller chose. A STORAGE record's
    #: value/limit are in the GENERATOR convention (positive = injected), like its
    #: min_q/max_q and unlike the LOAD-convention target_p_mw lightsim2grid stores for it.
    GENERATOR = 5
    STORAGE = 6
    #: A static var compensator, by its own id: an idle SVC flagged as carrying
    #: a standby automaton, which the voltage of the bus it regulates would
    #: switch on (LOW_VOLTAGE_SVC_STANDBY / HIGH_VOLTAGE_SVC_STANDBY), or a
    #: fixed-Q SVC flagged as frozen at a reactive limit that would regulate
    #: again (LOW_VOLTAGE_AT_MIN_Q / HIGH_VOLTAGE_AT_MAX_Q).
    SVC = 7
    #: A load / a static generator (lightsim2grid 1.4.0: they may share the slack). Mirrors
    #: lightsim2grid; no gpusim2grid check reports one.
    LOAD = 8
    SGEN = 9


class LimitViolationType(IntEnum):
    """Mirrors lightsim2grid's ls2g::LimitViolationType exactly, including
    NOT_SIMULATED/DIVERGENCE (added on lightsim2grid's improve_const_ref
    branch, alongside ViolationElementType.GRID). Both are written under
    element_type=GRID, but from two different layers:

    - DIVERGENCE is written by the fused GPU kernel itself
      (check_limit_violations_kernel) for a contingency it actually ran the
      solver on but whose residual is NaN or exceeds violation_tol -- V is
      unreliable, so folding this into the same compact output avoids a
      second round trip to get_residuals() for callers of get_violations().
    - NOT_SIMULATED is written by the Python session layer (get_violations())
      for a contingency the pre-check dropped before it ever reached that
      kernel (graph connectivity; see BatchPfDriver's d_violation_count -1
      sentinel) -- the solver was never invoked at all.

    gpusim2grid additionally populates value/limit with the actual
    residual/tol for DIVERGENCE entries; lightsim2grid's own convention
    leaves value/limit NaN/unused for both GRID violation types."""
    LOW_VOLTAGE = 0
    HIGH_VOLTAGE = 1
    CURRENT = 2
    NOT_SIMULATED = 3
    DIVERGENCE = 4
    #: The reactive power the machines holding ONE BUS' voltage had to produce
    #: went BELOW / ABOVE the SUM of what they own (lightsim2grid PR #206,
    #: ``compute_physical_violations``). Category PHYSICAL: a machine cannot
    #: produce reactive power it does not have, so the converged solution is
    #: not a state the grid can reach. Reported, never enforced.
    LOW_Q = 5
    HIGH_Q = 6
    #: A droop ("AC emulation") hvdc line in linear regime whose flow exceeds
    #: pmax in the direction it flows -- OpenLoadFlow's HvdcAcEmulationLimits
    #: outer loop would saturate it (``compute_physical_violations``). Category
    #: PHYSICAL. On a GENERATOR / STORAGE: the distributed slack -- solved
    #: inside the Jacobian by participation factors that know nothing about
    #: limits -- asked the machine for more than its max_p_mw (lightsim2grid's
    #: GenPCheck.hpp; OpenLoadFlow's DistributedSlack outer loop).
    HIGH_P = 7               # lightsim2grid's name for it (LimitViolation.hpp)
    HVDC_P_SATURATION = 7    # alias: the name it was introduced under here
    #: ... and the other way: a slack GENERATOR / STORAGE below its min_p_mw
    #: (an hvdc line's two directions are two HIGH_P with a different side).
    LOW_P = 8
    #: A PQ GENERATOR flagged as pinned at its MINIMUM reactive power by an
    #: outer loop (lightsim2grid's ``can_be_pv``) whose regulated bus sits BELOW
    #: the target it would hold: it absorbs too much for that target, and
    #: OpenLoadFlow's ReactiveLimits loop would switch it back to PV (the PQ ->
    #: PV direction, the mirror of LOW_Q / HIGH_Q; lightsim2grid PR #216).
    #: Category CONTROL. value the regulated voltage, limit the target, kV.
    LOW_VOLTAGE_AT_MIN_Q = 9
    #: ... and the mirror: pinned at its MAXIMUM, regulated bus ABOVE the target.
    HIGH_VOLTAGE_AT_MAX_Q = 10
    #: A non-regulating SVC flagged as left idle under its standby automaton
    #: (lightsim2grid's ``LSGrid.set_svc_standby``) whose regulated bus sits
    #: BELOW the automaton's low threshold: OpenLoadFlow's
    #: MonitoringVoltageOuterLoop would switch it to voltage control. Category
    #: CONTROL. value the regulated voltage, limit the threshold, kV.
    LOW_VOLTAGE_SVC_STANDBY = 11
    #: ... and the mirror: regulated bus ABOVE the high threshold.
    HIGH_VOLTAGE_SVC_STANDBY = 12
    #: A GENERATOR regulating a REMOTE bus whose OWN bus sits BELOW the
    #: realistic range the caller set (lightsim2grid's
    #: ``LSGrid.set_remote_voltage_control_vm_range``): OpenLoadFlow's robust
    #: remote voltage control would switch it to PQ. Category PHYSICAL. value
    #: its own bus' voltage, limit the bound, kV.
    LOW_VOLTAGE_REMOTE_CONTROL = 13
    #: ... and the mirror: own bus ABOVE the range.
    HIGH_VOLTAGE_REMOTE_CONTROL = 14
    #: An HVDC line an outer loop froze at its AC-emulation limit (lightsim2grid's
    #: ``LSGrid.set_hvdc_ac_emulation_frozen``) whose droop, from the row's angles,
    #: asks for less than that limit: OpenLoadFlow would have left it in AC
    #: emulation. Category CONTROL. side the frozen direction, value that flow,
    #: limit the pmax, MW.
    HVDC_AC_EMULATION_RELEASE = 15
    #: The types 16-20 mirror lightsim2grid's outer-loop detection (category
    #: CONTROL); no gpusim2grid check reports them yet. The single slack bus
    #: absorbed more than OpenLoadFlow's slackBusPMaxMismatch (GRID, MW).
    SLACK_MISMATCH = 16
    #: A phase tap changer's regulated active power off its target (TRAFO, MW).
    PHASE_CONTROL_P = 17
    #: A phase tap changer's limited current above its limit (TRAFO, A).
    PHASE_LIMITER_CURRENT = 18
    #: A bus ratio tap changers regulate, off half their deadband (BUS, kV).
    TRANSFORMER_VOLTAGE_DEADBAND = 19
    #: A bus shunt sections regulate, off its target (BUS, kV).
    SHUNT_VOLTAGE_CONTROL = 20
    BATCH_UNSUPPORTED = 21
    #: The outer loops rejected the converged state on its voltages (lightsim2grid
    #: 1.3.2, OpenLoadFlow's UNREALISTIC_STATE): one GRID entry (value / limit NaN),
    #: then one BUS entry per bus outside the realistic band -- element_id its
    #: solver bus, value its voltage and limit the bound it crossed, kV. SOLVER.
    UNREALISTIC_STATE = 22
    #: An outer loop declared the solve failed (GRID). SOLVER.
    OUTER_LOOP_FAILED = 23
    #: The linear solver failed (GRID). Mirrors lightsim2grid; gpusim2grid never
    #: reports it. SOLVER.
    SOLVER_FAILED = 24
    #: The active power no unit able to share it took (GRID, MW), lightsim2grid 1.4.0.
    #: PHYSICAL. Mirrors lightsim2grid; gpusim2grid does not report it: such a row is
    #: solved, its reference bus taking the whole balance.
    ACTIVE_POWER_UNBALANCED = 25


class ViolationCategory(IntEnum):
    """What KIND of statement a violation is (mirrors lightsim2grid's
    ``ViolationCategory`` exactly) -- a pure function of its type, see
    :func:`violation_category` / :attr:`LimitViolation.category`.

    OPERATIONAL : a limit an operator chose and the grid CAN leave (a bus
        outside its voltage band, a branch above its rating): a reachable
        state nobody wants to sit in. LOW_VOLTAGE, HIGH_VOLTAGE, CURRENT.
    PHYSICAL : a limit of the equipment itself, which nothing can leave: the
        converged solution is NOT physically realizable, the control it assumes
        cannot happen. LOW_Q, HIGH_Q, HIGH_P (= HVDC_P_SATURATION), LOW_P,
        LOW_VOLTAGE_REMOTE_CONTROL, HIGH_VOLTAGE_REMOTE_CONTROL,
        ACTIVE_POWER_UNBALANCED.
    SOLVER : not a limit at all, what the solver did. NOT_SIMULATED, DIVERGENCE,
        BATCH_UNSUPPORTED, UNREALISTIC_STATE, OUTER_LOOP_FAILED, SOLVER_FAILED.
    CONTROL : a control or automaton the solution did not apply: the state is
        reachable, just not the one an outer loop would settle in.
        LOW_VOLTAGE_AT_MIN_Q, HIGH_VOLTAGE_AT_MAX_Q, LOW_VOLTAGE_SVC_STANDBY,
        HIGH_VOLTAGE_SVC_STANDBY, HVDC_AC_EMULATION_RELEASE, SLACK_MISMATCH,
        PHASE_CONTROL_P, PHASE_LIMITER_CURRENT, TRANSFORMER_VOLTAGE_DEADBAND,
        SHUNT_VOLTAGE_CONTROL.
    """
    OPERATIONAL = 0
    PHYSICAL = 1
    SOLVER = 2
    CONTROL = 3


def violation_category(violation_type: int) -> ViolationCategory:
    """The :class:`ViolationCategory` of a :class:`LimitViolationType`."""
    t = LimitViolationType(int(violation_type))
    if t in (LimitViolationType.LOW_VOLTAGE, LimitViolationType.HIGH_VOLTAGE,
             LimitViolationType.CURRENT):
        return ViolationCategory.OPERATIONAL
    if t in (LimitViolationType.LOW_Q, LimitViolationType.HIGH_Q,
             LimitViolationType.HVDC_P_SATURATION, LimitViolationType.LOW_P,
             LimitViolationType.LOW_VOLTAGE_REMOTE_CONTROL,
             LimitViolationType.HIGH_VOLTAGE_REMOTE_CONTROL,
             LimitViolationType.ACTIVE_POWER_UNBALANCED):
        return ViolationCategory.PHYSICAL
    if t in (LimitViolationType.LOW_VOLTAGE_AT_MIN_Q,
             LimitViolationType.HIGH_VOLTAGE_AT_MAX_Q,
             LimitViolationType.LOW_VOLTAGE_SVC_STANDBY,
             LimitViolationType.HIGH_VOLTAGE_SVC_STANDBY,
             LimitViolationType.HVDC_AC_EMULATION_RELEASE,
             LimitViolationType.SLACK_MISMATCH,
             LimitViolationType.PHASE_CONTROL_P,
             LimitViolationType.PHASE_LIMITER_CURRENT,
             LimitViolationType.TRANSFORMER_VOLTAGE_DEADBAND,
             LimitViolationType.SHUNT_VOLTAGE_CONTROL):
        return ViolationCategory.CONTROL
    return ViolationCategory.SOLVER


@dataclass(frozen=True)
class LimitViolation:
    """Mirrors lightsim2grid's ls2g::LimitViolation field-for-field.

    element_id : grid-model bus id (solver numbering, see the module docstring
        of contingency_analysis/gpu_facade.py for the numbering caveat) for BUS;
        LOCAL (own-type, 0-based) id for LINE/TRAFO -- i.e. de-concatenated
        from gpusim2grid's lines-then-trafos branch numbering, NOT the same
        as the branch_ids_per_ctg index. -1 for GRID (NOT_SIMULATED /
        DIVERGENCE; whole-system, no specific element).
    side : 0 for BUS/GRID; 1 or 2 for LINE/TRAFO (1 = origin/"or"
        terminal, matching limit_a1_ka/or_amps; 2 = extremity/"ex" terminal,
        matching limit_a2_ka/ex_amps).
    value / limit : kV for LOW_VOLTAGE/HIGH_VOLTAGE, kA for CURRENT; for
        GRID (NOT_SIMULATED / DIVERGENCE), gpusim2grid populates
        residual/tol (lightsim2grid's own convention leaves these NaN/unused
        for GRID).

    The two PHYSICAL checks add (see :class:`ViolationCategory`):

    LOW_Q / HIGH_Q (``compute_physical_violations``) : element_type BUS,
        element_id the SOLVER bus id (unlike lightsim2grid, which reports the
        grid-model id -- gpusim2grid's own voltage records use solver
        numbering, and so does its V array), side 0, value the reactive
        power the machines holding that bus had to produce (MVAr), limit
        their SUMMED capability (MVAr).
    HVDC_P_SATURATION (``compute_physical_violations``) : element_type HVDC,
        element_id the grid hvdc id, side 1 (would saturate 1->2: the flow
        leaving bus 1 exceeds pmax_1to2) or 2 (2->1), value that flow (MW),
        limit pmax (MW).
    HVDC_AC_EMULATION_RELEASE (``compute_physical_violations``) : element_type
        HVDC, a line frozen at its AC-emulation limit whose droop asks for less:
        side its frozen direction, value that flow (MW), limit pmax (MW).
    LOW_P / HIGH_P on a GENERATOR / STORAGE (``compute_physical_violations``) :
        element_id the container id of that family, side 0, value the
        machine's converged active power -- its target plus its share of the
        distributed slack (MW, GENERATOR convention for both families), limit
        its min_p_mw / max_p_mw.
    """
    element_type: ViolationElementType
    element_id: int
    side: int
    violation_type: LimitViolationType
    value: float
    limit: float

    @property
    def category(self) -> ViolationCategory:
        """:class:`ViolationCategory` of this violation (derived from its type)."""
        return violation_category(self.violation_type)


def _rows_from_flat(
    count: Iterable[int | np.integer], stride: int, make: Callable[[int], LimitViolation]
) -> list[list[LimitViolation]]:
    """Split a flat per-row record buffer into one list per row: row r owns
    slots [r*stride, r*stride + count[r]); a negative count (the row was
    never simulated) and a zero one (simulated, nothing to report -- or not
    converged: upstream reports an EMPTY entry there, never a sentinel) both
    give an empty list."""
    out: list[list[LimitViolation]] = []
    for r, c in enumerate(count):
        cnt = int(c)
        base = r * stride
        out.append([make(base + i) for i in range(max(cnt, 0))])
    return out


def bus_q_violations_from_result(res: BusQViolationsResult) -> list[list[LimitViolation]]:
    """list[list[LimitViolation]] from a ``BusQViolationsResult`` (the raw
    output of ``get_bus_q_violations[_n]()`` on a batch session)."""
    bus_id, vtype, value, limit = res.bus_id, res.type, res.value, res.limit
    return _rows_from_flat(res.count, res.stride, lambda i: LimitViolation(
        ViolationElementType.BUS, int(bus_id[i]), 0, LimitViolationType(int(vtype[i])),
        float(value[i]), float(limit[i])))


def hvdc_p_violations_from_result(res: HvdcPViolationsResult) -> list[list[LimitViolation]]:
    """list[list[LimitViolation]] from an ``HvdcPViolationsResult`` (the raw
    output of ``get_hvdc_p_violations[_n]()`` on a batch session)."""
    hvdc_id, side, vtype, value, limit = res.hvdc_id, res.side, res.type, res.value, res.limit
    return _rows_from_flat(res.count, res.stride, lambda i: LimitViolation(
        ViolationElementType.HVDC, int(hvdc_id[i]), int(side[i]),
        LimitViolationType(int(vtype[i])), float(value[i]), float(limit[i])))


def gen_p_violations_from_result(res: GenPViolationsResult) -> list[list[LimitViolation]]:
    """list[list[LimitViolation]] from a ``GenPViolationsResult`` (the raw
    output of ``get_gen_p_violations[_n]()`` on a batch session)."""
    etype, eid, vtype, value, limit = res.element_type, res.element_id, res.type, res.value, res.limit
    return _rows_from_flat(res.count, res.stride, lambda i: LimitViolation(
        ViolationElementType(int(etype[i])), int(eid[i]), 0, LimitViolationType(int(vtype[i])),
        float(value[i]), float(limit[i])))


def gen_pv_release_violations_from_result(
    res: GenPvReleaseViolationsResult,
) -> list[list[LimitViolation]]:
    """list[list[LimitViolation]] from a ``GenPvReleaseViolationsResult`` (the
    raw output of ``get_gen_pv_release_violations[_n]()`` on a batch session):
    the PQ -> PV release of the flagged generators and SVCs, the switch on of
    the flagged standby SVCs and the generators holding a remote bus from an
    unrealistic voltage, routed through the same plan -- ``el_type``
    says which element ``gen_id`` names (an HVDC one: the hvdc line of a frozen VSC
    station, ``side`` the station's end)."""
    gen_id, el_type, vtype, value, limit = res.gen_id, res.el_type, res.type, res.value, res.limit
    side = res.side
    return _rows_from_flat(res.count, res.stride, lambda i: LimitViolation(
        ViolationElementType(int(el_type[i])), int(gen_id[i]), int(side[i]),
        LimitViolationType(int(vtype[i])), float(value[i]), float(limit[i])))


def compute_violations_n(
    V: ComplexArray,
    bus_vn_kv: FloatArray,
    bus_vmin_kv: FloatArray | None,
    bus_vmax_kv: FloatArray | None,
    branch_from: IntArray,
    branch_to: IntArray,
    yff_eff: ComplexArray,
    yft_eff: ComplexArray,
    ytf_eff: ComplexArray,
    ytt_eff: ComplexArray,
    branch_limit_a1_ka: FloatArray | None,
    branch_limit_a2_ka: FloatArray | None,
    sn_mva: float,
    n_lines: int,
    residual: float | None = None,
    tol: float | None = None,
    rel_tol: float = 1e-9,
) -> list[LimitViolation]:
    """Pre-contingency ("n") limit-violation check: a single voltage vector,
    not a batch, so this is pure numpy -- no GPU, no memory/transfer concern.

    Reuses gpusim2grid.acpf_nr.compute_branch_flows_cpu (the same Amps-based
    formula the GPU kernel mirrors) and divides by 1000 for kA, matching the
    fused kernel's unit convention (see check_limit_violations_kernel).

    Parameters
    ----------
    V : (n_bus,) complex
        Converged bus voltages (solver numbering), e.g. grid.get_V_solver().
    bus_vn_kv, bus_vmin_kv, bus_vmax_kv : (n_bus,) float or None
        Nominal / limit voltages in kV. None (or all-NaN limits) disables the
        bus-voltage check.
    branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff, sn_mva
        Same arguments as compute_branch_flows_cpu (lines-then-trafos order).
    branch_limit_a1_ka, branch_limit_a2_ka : (n_branches,) float or None
        Per-side current limits in kA. None (or all-NaN) disables the
        current check.
    n_lines : int
        Splits the lines-then-trafos branch ordering for element_type/
        element_id de-concatenation.
    residual, tol : float or None
        If both given and isnan(residual) or residual > tol, a single GRID/
        DIVERGENCE entry is returned and no other check is run (V is assumed
        unreliable), mirroring the fused kernel's behavior for the batch
        case. There is no NOT_SIMULATED equivalent here -- unlike the batch
        (contingency) case, the pre-contingency "n" power flow this helper
        checks is always actually run, never pre-check-dropped.
    rel_tol : float
        Relative margin a value must clear past its limit to be reported
        (``violation_rel_tol``, the kernel's and lightsim2grid's rule):
        ``v < vmin * (1 - rel_tol)``, ``v > vmax * (1 + rel_tol)``,
        ``ka > limit * (1 + rel_tol)``.

    Returns
    -------
    list[LimitViolation]
    """
    from gpusim2grid.acpf_nr import compute_branch_flows_cpu

    out: list[LimitViolation] = []

    if residual is not None and tol is not None and (np.isnan(residual) or residual > tol):
        out.append(LimitViolation(ViolationElementType.GRID, -1, 0,
                                   LimitViolationType.DIVERGENCE,
                                   float(residual), float(tol)))
        return out

    if bus_vmin_kv is not None and bus_vmax_kv is not None:
        vm_kv = np.abs(V) * bus_vn_kv
        with np.errstate(invalid="ignore"):
            low = ~np.isnan(bus_vmin_kv) & (vm_kv < bus_vmin_kv * (1. - rel_tol))
            high = ~np.isnan(bus_vmax_kv) & (vm_kv > bus_vmax_kv * (1. + rel_tol))
        for b in np.nonzero(low)[0]:
            out.append(LimitViolation(ViolationElementType.BUS, int(b), 0,
                                       LimitViolationType.LOW_VOLTAGE,
                                       float(vm_kv[b]), float(bus_vmin_kv[b])))
        for b in np.nonzero(high)[0]:
            out.append(LimitViolation(ViolationElementType.BUS, int(b), 0,
                                       LimitViolationType.HIGH_VOLTAGE,
                                       float(vm_kv[b]), float(bus_vmax_kv[b])))

    if branch_limit_a1_ka is not None and branch_limit_a2_ka is not None:
        or_amps, ex_amps = compute_branch_flows_cpu(
            V, branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff, bus_vn_kv, sn_mva)
        or_ka, ex_ka = or_amps * 1e-3, ex_amps * 1e-3
        for br in range(len(branch_from)):
            etype = ViolationElementType.LINE if br < n_lines else ViolationElementType.TRAFO
            eid = br if br < n_lines else br - n_lines
            lim1, lim2 = branch_limit_a1_ka[br], branch_limit_a2_ka[br]
            if not np.isnan(lim1) and or_ka[br] > lim1 * (1. + rel_tol):
                out.append(LimitViolation(etype, eid, 1, LimitViolationType.CURRENT,
                                           float(or_ka[br]), float(lim1)))
            if not np.isnan(lim2) and ex_ka[br] > lim2 * (1. + rel_tol):
                out.append(LimitViolation(etype, eid, 2, LimitViolationType.CURRENT,
                                           float(ex_ka[br]), float(lim2)))

    return out


#: the compiled session of an engine carrying :class:`LimitViolationsEngineMixin`
_LvSession = TypeVar("_LvSession", "ContingencyAnalysisSession", "ScenarioSweepSession")


class LimitViolationsEngineMixin(Generic[_LvSession]):
    """``compute_limit_violations`` settings of the engines
    (``_ContingencyAnalysisSolver``, ``_ScenarioSweepSolver``), written once:
    ``self._s`` is the C++ session. A "row" is a contingency or a scenario.
    Generic in that session's type (``LimitViolationsEngineMixin[ScenarioSweepSession]``)."""

    _s: _LvSession

    @property
    def violation_tol(self) -> float:
        """float: residual tolerance for the DIVERGENCE check, independent of
        tol_base. Takes effect on the next run()."""
        return self._s.violation_tol

    @violation_tol.setter
    def violation_tol(self, value: float) -> None:
        self._s.violation_tol = float(value)

    @property
    def violation_rel_tol(self) -> float:
        """float: relative margin a value must clear past its limit to be
        reported by compute_limit_violations (lightsim2grid's
        ``violation_rel_tol``, default ``1e-9``): CURRENT when
        ``ka > limit * (1 + tol)``, HIGH_VOLTAGE when ``v > vmax * (1 + tol)``,
        LOW_VOLTAGE when ``v < vmin * (1 - tol)``. A value on its limit up to
        rounding -- a bus a regulator holds exactly at its vmax -- is then not
        reported, whichever side of the limit the last bit of the solve put it
        on. ``0`` gives the bare strict comparisons. In [0, 1[; takes effect on
        the next run(). (An FP32 build cannot resolve 1e-9: there, a value
        needs a tolerance of ~1e-6 to be absorbed.)"""
        return self._s.violation_rel_tol

    @violation_rel_tol.setter
    def violation_rel_tol(self, value: float) -> None:
        value = float(value)
        if not (0. <= value < 1.):
            raise ValueError(f"violation_rel_tol must be in [0, 1[ (got {value}).")
        self._s.violation_rel_tol = value

    @property
    def violation_capacity(self) -> int:
        """int: violation records kept per row AND per violation type (K): the
        K most severe CURRENT, LOW_VOLTAGE and HIGH_VOLTAGE ones, ranked by
        ``|value / limit - 1|`` (so a LOW_VOLTAGE ranks by how far below its
        limit it fell). Bounds the compact output at n_rows * 3 * K regardless
        of grid size. Takes effect on the next run(); default 16."""
        return self._s.violation_capacity

    @violation_capacity.setter
    def violation_capacity(self, value: int) -> None:
        value = int(value)
        if value < 1:
            raise ValueError(f"violation_capacity must be >= 1, got {value}")
        self._s.violation_capacity = value


#: the engine of a facade carrying :class:`LimitViolationsFacadeMixin`
_LvEngine = TypeVar("_LvEngine", bound="LimitViolationsEngineMixin[Any]")


class LimitViolationsFacadeMixin(Generic[_LvEngine]):
    """``compute_limit_violations`` settings of the ``*GPU`` facades
    (``ContingencyAnalysisGPU``, ``ScenarioSweepGPU``), written once:
    ``self._inner`` is the engine. Generic in the engine's type
    (``LimitViolationsFacadeMixin[_ScenarioSweepSolver]``)."""

    _inner: _LvEngine

    @property
    def violation_rel_tol(self) -> float:
        """float: relative margin a value must clear past its limit to be
        reported by :attr:`compute_limit_violations` -- lightsim2grid's
        ``violation_rel_tol``, same default (``1e-9``) and semantics:
        CURRENT when ``ka > limit * (1 + tol)``, HIGH_VOLTAGE when
        ``v > vmax * (1 + tol)``, LOW_VOLTAGE when ``v < vmin * (1 - tol)``.
        It keeps a value that sits ON its limit by construction (a bus a
        regulator holds exactly at its vmax) from being reported or not
        depending on the last bit of the solve -- which made the GPU, the
        lightsim2grid batch and its one-off solve disagree. ``0`` gives the
        bare strict comparisons. Also applies to :meth:`get_violations_n`.
        In [0, 1[; takes effect on the next compute(). An FP32 build cannot
        resolve 1e-9 (use ~1e-6 there)."""
        return self._inner.violation_rel_tol

    @violation_rel_tol.setter
    def violation_rel_tol(self, value: float) -> None:
        self._inner.violation_rel_tol = value

    # Without these two, an assignment on the facade made a plain attribute the session
    # never saw.
    @property
    def violation_tol(self) -> float:
        """float: residual above which a row is reported as one GRID / DIVERGENCE record
        (its V is not checked). Takes effect on the next compute()."""
        return self._inner.violation_tol

    @violation_tol.setter
    def violation_tol(self, value: float) -> None:
        self._inner.violation_tol = value

    @property
    def violation_capacity(self) -> int:
        """int (>= 1): violation records kept per row AND per violation type, the most
        severe first (see :meth:`get_violations_truncated`; the totals of
        :meth:`get_violation_counts` stay exact). Takes effect on the next compute();
        default 16."""
        return self._inner.violation_capacity

    @violation_capacity.setter
    def violation_capacity(self, value: int) -> None:
        self._inner.violation_capacity = value
