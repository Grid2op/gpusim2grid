# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""``compute_physical_violations`` -- the opt-in post-solve PHYSICAL checks, as
the three batch engines and their ``*GPU`` facades expose them (one mixin
each, so the API is written once). Same names and contract as lightsim2grid's:
one flag for the whole category, every record of ``get_physical_violations()``
has ``category == ViolationCategory.PHYSICAL`` -- the converged solution
assumes a control the equipment cannot hold -- or ``CONTROL`` for the releases
(a frozen machine, an idle standby SVC, a saturated hvdc droop an outer loop
would put back), and the next physical limit needs no new flag.

Today the category holds five checks, all detection-only (no bus is switched
PV -> PQ or back, no line is saturated, no machine is taken out of the slack,
no row is re-solved):

- per-bus reactive capability (``LOW_Q`` / ``HIGH_Q`` on a ``BUS``): the
  condition PowSyBl OpenLoadFlow's ``ReactiveLimits`` outer loop acts on;
- the PQ -> PV release of the generators a caller flagged as pinned at a
  reactive limit (``LOW_VOLTAGE_AT_MIN_Q`` / ``HIGH_VOLTAGE_AT_MAX_Q`` on a
  ``GENERATOR``, lightsim2grid's ``GenPvReleaseCheck``, PR #216): the other
  direction of the same loop -- a machine absorbing (producing) all it can
  while the bus it would regulate is still below (above) its target would
  regulate again. Only generators flagged with lightsim2grid's
  ``LSGrid.set_gen_can_be_pv`` are candidates (``init_from_pypowsybl``'s
  ``can_be_pv``); value / limit in kV, compared with
  ``physical_violation_tol_vm_pu``. The same for the SVCs an outer loop froze
  at a reactive limit (``LSGrid.set_svc_can_be_pv``), reported on the ``SVC``;
- the switch on of the idle SVCs a caller flagged as carrying a standby
  automaton (``LOW_VOLTAGE_SVC_STANDBY`` / ``HIGH_VOLTAGE_SVC_STANDBY`` on an
  ``SVC``, lightsim2grid's ``SvcStandbyCheck``): OpenLoadFlow's
  ``MonitoringVoltageOuterLoop`` switches such an SVC to voltage control once
  the bus it regulates leaves the automaton's thresholds. Only SVCs flagged
  with lightsim2grid's ``LSGrid.set_svc_standby`` are candidates (what
  ``bake_outer_loops`` returns, handed to ``init_from_pypowsybl``'s
  ``can_be_pv``); routed through the release plan (two entries per SVC, see
  ``GenPvReleasePlanData``), value / limit in kV, compared with
  ``physical_violation_tol_vm_pu``;
- the own bus of the generators holding a remote bus, when the grid carries a
  realistic range (``LOW_VOLTAGE_REMOTE_CONTROL`` / ``HIGH_VOLTAGE_REMOTE_CONTROL``
  on a ``GENERATOR``, lightsim2grid's ``RemoteVoltageControlCheck``, range set
  with ``LSGrid.set_remote_voltage_control_vm_range``): OpenLoadFlow's robust
  remote voltage control switches such a controller to PQ. Routed through the
  release plan too (one entry per bound), value / limit in kV;
- droop hvdc P-saturation (``HVDC_P_SATURATION`` on an ``HVDC``):
  OpenLoadFlow's ``HvdcAcEmulationLimits`` outer loop;
- per-machine active power of the distributed slack (``LOW_P`` / ``HIGH_P``
  on a ``GENERATOR`` or a ``STORAGE`` unit, lightsim2grid's ``GenPCheck``):
  the slack is solved inside the Jacobian by participation factors that know
  nothing about limits, so a participating machine's converged active power
  (its target plus its share of the imbalance) can leave its
  ``[min_p_mw, max_p_mw]`` -- what OpenLoadFlow's ``DistributedSlack`` outer
  loop re-shares. Generators and storage units are checked TOGETHER (the share
  of a machine is a fraction of the raw participation of its whole bus, both
  families included); a storage unit's value / limit are in the GENERATOR
  convention, like its limits themselves.

The work happens on the device, fused into each chunk
(``check_bus_q_violations_kernel`` / ``check_gen_pv_release_violations_kernel``
/ ``check_hvdc_p_violations_kernel`` / ``check_gen_p_violations_kernel``), and
the records are kept apart from ``get_violations()`` (operational limits)
exactly as lightsim2grid keeps them. Lives under ``contingency_analysis/``
next to ``_limit_violations`` for the same historical reason; it is
workload-agnostic.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, Generic, TypeVar, cast

import numpy as np

from ._limit_violations import (
    LimitViolation,
    bus_q_violations_from_result,
    gen_p_violations_from_result,
    gen_pv_release_violations_from_result,
    hvdc_p_violations_from_result,
)

if TYPE_CHECKING:
    from .._gpusim2grid import (
        BusQPlanData,
        ContingencyAnalysisSession,
        GenPPlanData,
        GenPvReleasePlanData,
        InjectionSweepSession,
        ScenarioSweepSession,
    )
    from .._typing import ArrayLike, BoolArray, FloatArray, LSGrid, NDArray

__all__ = ["PhysicalChecksEngineMixin", "PhysicalChecksFacadeMixin"]


def _i32(a: ArrayLike) -> NDArray[np.int32]:
    return np.ascontiguousarray(a, dtype=np.int32)


def _f64(a: ArrayLike) -> NDArray[np.float64]:
    return np.ascontiguousarray(a, dtype=np.float64)


def _merge_rows(*per_check: list[list[LimitViolation]]) -> list[list[LimitViolation]]:
    """One PHYSICAL list per row: the checks' records concatenated in a fixed
    order (bus reactive capability first, then the PQ -> PV release -- right
    after it, like lightsim2grid --, then hvdc saturation, then the slack
    machines' active power)."""
    empty: list[LimitViolation] = []
    return [sum(rows, empty) for rows in zip(*per_check, strict=False)]


#: the compiled session of an engine carrying :class:`PhysicalChecksEngineMixin`
_PhysSession = TypeVar("_PhysSession", "ContingencyAnalysisSession", "InjectionSweepSession",
                       "ScenarioSweepSession")


class PhysicalChecksEngineMixin(Generic[_PhysSession]):
    """For the engine classes (``_ContingencyAnalysisSolver`` & co): expects
    ``self._s`` to be the compiled session, whose ``physical_checks`` is the
    live ``PhysicalChecksConfig``. Generic in that session's type
    (``PhysicalChecksEngineMixin[ScenarioSweepSession]``)."""

    _s: _PhysSession

    @property
    def compute_physical_violations(self) -> bool:
        """bool: report, per converged row, the PHYSICAL violations -- the buses
        whose voltage-holding machines (regulating generators and storage
        units, hvdc converter stations, voltage-mode SVCs) had to produce more (or less) reactive
        power than the SUM of what they own (``LOW_Q`` / ``HIGH_Q``; per bus,
        not per machine), the linear-regime droop hvdc lines whose flow
        exceeds pmax in the direction it flows (``HVDC_P_SATURATION``), and
        the generators / storage units carrying the distributed slack whose
        converged active power left their [min_p, max_p] (``LOW_P`` /
        ``HIGH_P``). Same contract as lightsim2grid's flag of the same name:
        every record has ``category == PHYSICAL`` (``CONTROL`` for the
        releases). Detection only, nothing is
        enforced. Needs :meth:`set_bus_q_capability` (the facades do it from
        the grid); :meth:`set_gen_p_capability` is optional. Default False;
        changing it drops the previous report; takes effect on the next
        run()."""
        return self._s.physical_checks.compute_physical_violations

    @compute_physical_violations.setter
    def compute_physical_violations(self, value: bool) -> None:
        self._s.physical_checks.compute_physical_violations = bool(value)

    @property
    def physical_violation_tol_mva(self) -> float:
        """float: slack (MVA) on every comparison -- MVAr for the reactive check
        (a violation needs ``q_bus < sum(min_q) - tol`` or ``q_bus > sum(max_q)
        + tol``), MW for the hvdc one (``p_flow > pmax + tol``) and for the
        slack machines' (``p < min_p - tol`` / ``p > max_p + tol``). Default 1e-4
        (lightsim2grid's); finite and >= 0, any change drops the previous
        report."""
        return self._s.physical_checks.physical_violation_tol_mva

    @physical_violation_tol_mva.setter
    def physical_violation_tol_mva(self, value: float) -> None:
        self._s.physical_checks.physical_violation_tol_mva = float(value)

    @property
    def physical_violation_tol_vm_pu(self) -> float:
        """float: slack (pu) on the one comparison made on a voltage -- the PQ ->
        PV release check reports a flagged machine whose regulated voltage is
        below (at min_q) or above (at max_q) its target by more than this
        (lightsim2grid's property of the same name). Default 1e-4; finite and
        >= 0, any change drops the previous report."""
        return self._s.physical_checks.physical_violation_tol_vm_pu

    @physical_violation_tol_vm_pu.setter
    def physical_violation_tol_vm_pu(self, value: float) -> None:
        self._s.physical_checks.physical_violation_tol_vm_pu = float(value)

    @property
    def physical_violation_capacity(self) -> int:
        """int: records kept per row, per check AND per violation type -- the
        most severe ones, by ``|value - limit|`` (MVAr / MW), most severe
        first (bounds each compact output at n_rows * n_types * capacity; a
        row where a type had more is flagged by
        :meth:`get_physical_violations_truncated`). LOW_P and HIGH_P each rank
        generators and storage units together. Default 16."""
        return self._s.physical_checks.physical_violation_capacity

    @physical_violation_capacity.setter
    def physical_violation_capacity(self, value: int) -> None:
        self._s.physical_checks.physical_violation_capacity = int(value)

    @property
    def has_bus_q_capability(self) -> bool:
        """bool: whether :meth:`set_bus_q_capability` was called."""
        return self._s.physical_checks.has_bus_q_capability

    @property
    def has_gen_p_capability(self) -> bool:
        """bool: whether :meth:`set_gen_p_capability` was called."""
        return self._s.physical_checks.has_gen_p_capability

    @property
    def has_gen_pv_release_capability(self) -> bool:
        """bool: whether :meth:`set_gen_pv_release_capability` was called."""
        return self._s.physical_checks.has_gen_pv_release_capability

    def set_gen_pv_release_capability(self, plan: GenPvReleasePlanData | Sequence[ArrayLike]) -> None:
        """Hand in the machines of the PQ -> PV release check -- a
        ``GenPvReleasePlanData`` (as returned by
        ``_gpusim2grid._extract_gen_pv_release_plan_from_lsgrid``, i.e.
        lightsim2grid's own ``build_gen_pv_release_plan``; the facades'
        ``set_gen_pv_release_capability_from_grid()`` does that call) or, in
        array mode, the tuple of its constructor arguments ``(gen_id,
        reg_bus_solver, gen_bus_solver, at_min, target_vm_pu, vn_kv[,
        el_type[, standby[, side]]])``: one entry per PQ generator pinned at a reactive limit, the
        SOLVER bus it would regulate and its own, 1 when it sits at min_q (0: at
        max_q), the grid's target (pu) and the regulated bus' nominal kV; the
        optional ``el_type`` (5 GENERATOR / 7 SVC / 4 HVDC, all generators when
        absent) also routes the SVCs and the VSC stations frozen at a limit (one
        entry each, the release test; a station's hvdc line id in ``gen_id`` and
        its end in the optional ``side``) and, with the optional ``standby`` (1
        for such an entry), the idle
        standby SVCs, two entries each (the low threshold with at_min 1, the
        high one with at_min 0); with ``standby`` 2 on a GENERATOR entry, a
        generator holding a remote bus (``LSGrid.set_remote_voltage_control_vm_range``):
        its OWN bus as ``reg_bus_solver``, the remote one as ``gen_bus_solver``, one
        entry per realistic bound, reported as ``LOW_VOLTAGE_REMOTE_CONTROL`` /
        ``HIGH_VOLTAGE_REMOTE_CONTROL``. OPTIONAL: left unset, nothing is flagged and
        nothing is reported. Validated against n_bus; drops any previous
        report.

        On the two sweep engines, the per-row targets that complete it go
        through ``set_gen_pv_release_targets`` (the facades fill them from
        ``set_gen_v``)."""
        from .._gpusim2grid import GenPvReleasePlanData
        if not isinstance(plan, GenPvReleasePlanData):
            gen_id, reg_bus, gen_bus, at_min, target_vm_pu, vn_kv, *optional = plan
            i32, f64 = _i32, _f64
            no_entry: list[int] = []
            el_type: ArrayLike = optional[0] if len(optional) > 0 else no_entry
            standby: ArrayLike = optional[1] if len(optional) > 1 else no_entry
            side: ArrayLike = optional[2] if len(optional) > 2 else no_entry
            plan = GenPvReleasePlanData(i32(gen_id), i32(reg_bus), i32(gen_bus), i32(at_min),
                                        f64(target_vm_pu), f64(vn_kv), i32(el_type), i32(standby),
                                        i32(side))
        self._s.set_gen_pv_release_capability(plan)

    def set_gen_p_capability(self, plan: GenPPlanData | Sequence[Any]) -> None:
        """Hand in the routing of the distributed-slack active-power check:
        which generators and storage units take a share of the slack and what
        each may produce -- a ``GenPPlanData`` (as returned by
        ``_gpusim2grid._extract_gen_p_plan_from_lsgrid``, i.e. lightsim2grid's
        own ``build_gen_p_plan``; the facades' ``set_gen_p_capability_from_
        grid()`` does that call) or, in array mode, the tuple of its
        constructor arguments ``(el_type, el_id, bus_solver, slack_weight,
        min_p_mw, max_p_mw, target_p_mw, part_el_type, part_el_id,
        part_bus_solver, part_weight, sn_mva)``: the first seven describe the
        machines that can be reported (``el_type`` 5 = GENERATOR / 6 =
        STORAGE, ``el_id`` the container id -- for a generator the column of a
        generator-contingency mask --, solver bus, RAW participation factor,
        limits with NaN = none, base set-point; MW in the GENERATOR
        convention), the next four EVERY machine taking a share, limits or
        not. OPTIONAL, unlike the reactive plan: left unset, nothing has a
        limit and nothing is reported (lightsim2grid skips a limit-less
        machine the same way). Validated against n_bus; drops any previous
        report.

        On the two sweep engines, the per-row generator set-points that
        complete it go through ``set_gen_p_targets`` (the facades fill them
        from ``set_injections_from_elements``' ``gen_p``)."""
        from .._gpusim2grid import GenPPlanData
        if not isinstance(plan, GenPPlanData):
            (el_type, el_id, bus_solver, slack_weight, min_p, max_p, target_p,
             part_el_type, part_el_id, part_bus_solver, part_weight, sn_mva) = plan
            i32, f64 = _i32, _f64
            plan = GenPPlanData(i32(el_type), i32(el_id), i32(bus_solver), f64(slack_weight),
                                f64(min_p), f64(max_p), f64(target_p),
                                i32(part_el_type), i32(part_el_id), i32(part_bus_solver),
                                f64(part_weight), float(sn_mva))
        self._s.set_gen_p_capability(plan)

    def set_bus_q_capability(self, plan: BusQPlanData | Sequence[Any]) -> None:
        """Hand in the routing of the reactive-capability check: which buses a
        machine holds, and what each can produce -- a ``BusQPlanData`` (as
        returned by ``_gpusim2grid._extract_bus_q_plan_from_lsgrid``, i.e.
        lightsim2grid's own ``build_bus_q_plan``; the facades' ``set_bus_q_
        capability_from_grid()`` does that call) or, in array mode, the tuple
        of its constructor arguments ``(bus_solver, qmin_fixed_mvar,
        qmax_fixed_mvar, n_fixed, bmin_sum_pu, bmax_sum_pu, gen_start, gen_id,
        gen_qmin_mvar, gen_qmax_mvar, sn_mva)`` -- solver bus numbering, MVAr
        for generators / storage units / hvdc stations (a storage unit counts in
        ``qmin_fixed_mvar`` / ``qmax_fixed_mvar`` and ``n_fixed``, like a station),
        pu susceptance for SVCs, generators as
        a per-bus CSR of container ids (the columns of a generator-contingency
        mask). An empty plan (no bus) is accepted. Validated against n_bus;
        drops any previous report."""
        from .._gpusim2grid import BusQPlanData
        if not isinstance(plan, BusQPlanData):
            (bus_solver, qmin_fixed, qmax_fixed, n_fixed, bmin_sum, bmax_sum,
             gen_start, gen_id, gen_qmin, gen_qmax, sn_mva) = plan
            i32, f64 = _i32, _f64
            plan = BusQPlanData(i32(bus_solver), f64(qmin_fixed), f64(qmax_fixed),
                                i32(n_fixed), f64(bmin_sum), f64(bmax_sum),
                                i32(gen_start), i32(gen_id), f64(gen_qmin), f64(gen_qmax),
                                float(sn_mva))
        self._s.set_bus_q_capability(plan)

    def get_physical_violations(self) -> list[list[LimitViolation]]:
        """list[list[LimitViolation]]: one entry per row (caller's row order),
        every record of category PHYSICAL -- the reactive-capability records
        first (element_type BUS, element_id the SOLVER bus id, violation_type
        LOW_Q / HIGH_Q, value the reactive power the machines holding that bus
        had to produce in MVAr, limit their summed capability), then the PQ ->
        PV release ones (element_type GENERATOR, element_id the generator id,
        LOW_VOLTAGE_AT_MIN_Q / HIGH_VOLTAGE_AT_MAX_Q, value the voltage of the
        bus the flagged machine would regulate and limit its target, kV; also
        element_type SVC, element_id the svc id, for an SVC flagged as frozen at
        a reactive limit) and the standby SVC ones (element_type SVC, element_id the svc id,
        LOW_VOLTAGE_SVC_STANDBY / HIGH_VOLTAGE_SVC_STANDBY, value the voltage of
        the bus the flagged idle SVC regulates and limit the automaton's
        threshold, kV), then
        the hvdc ones (element_type HVDC, element_id the grid hvdc id, side 1 = would
        saturate 1->2 / 2 = 2->1, value the flow leaving that AC bus in MW,
        limit pmax), then the slack machines' active power (element_type
        GENERATOR / STORAGE, element_id the container id, LOW_P / HIGH_P,
        value the machine's converged active power -- its target plus its share
        of the slack -- and limit its min_p / max_p, MW, generator convention
        for both families). Within each check the records come type after
        type (LOW_Q then HIGH_Q; LOW_P then HIGH_P), each type holding its (at
        most physical_violation_capacity) largest ``|value - limit|``, most
        severe first. A row that was never simulated (compacted out) or
        did not converge has an EMPTY entry, not a sentinel -- ask
        ``converged()`` / ``get_disconnected()`` to tell that apart from
        "converged, no violation" (lightsim2grid parity). Requires run() with
        compute_physical_violations=True."""
        return _merge_rows(bus_q_violations_from_result(self._s.get_bus_q_violations()),
                           gen_pv_release_violations_from_result(
                               self._s.get_gen_pv_release_violations()),
                           hvdc_p_violations_from_result(self._s.get_hvdc_p_violations()),
                           gen_p_violations_from_result(self._s.get_gen_p_violations()))

    def get_physical_violations_n(self) -> list[LimitViolation]:
        """list[LimitViolation]: the same for the base ("n") case every row is
        solved from (empty when the base solve did not converge)."""
        return _merge_rows(bus_q_violations_from_result(self._s.get_bus_q_violations_n()),
                           gen_pv_release_violations_from_result(
                               self._s.get_gen_pv_release_violations_n()),
                           hvdc_p_violations_from_result(self._s.get_hvdc_p_violations_n()),
                           gen_p_violations_from_result(self._s.get_gen_p_violations_n()))[0]

    def get_physical_violations_truncated(self) -> BoolArray:
        """(n_rows,) bool ndarray: True where one of the checks found more than
        physical_violation_capacity violations of one type on that row (only
        the most severe were kept)."""
        bq = np.asarray(self._s.get_bus_q_violations().truncated).astype(bool)
        hp = np.asarray(self._s.get_hvdc_p_violations().truncated).astype(bool)
        gp = np.asarray(self._s.get_gen_p_violations().truncated).astype(bool)
        gr = np.asarray(self._s.get_gen_pv_release_violations().truncated).astype(bool)
        return bq | hp | gp | gr


#: the engine of a facade carrying :class:`PhysicalChecksFacadeMixin`
_PhysEngine = TypeVar("_PhysEngine", bound="PhysicalChecksEngineMixin[Any]")


class PhysicalChecksFacadeMixin(Generic[_PhysEngine]):
    """For the ``*GPU`` facades: expects ``self._inner`` (an engine carrying
    :class:`PhysicalChecksEngineMixin`) and ``self._grid`` (the lightsim2grid
    grid, or None in explicit-array mode). Generic in the engine's type
    (``PhysicalChecksFacadeMixin[_ScenarioSweepSolver]``)."""

    _inner: _PhysEngine
    _grid: LSGrid | None
    #: the grid the release plan was read off (None: set by hand)
    _gen_pv_release_from_grid: LSGrid | None
    #: whether the active-power plan is the grid's (``set_gen_slack_weights`` reads it again)
    _gen_p_plan_from_grid: bool

    def _apply_physical_checks_kwargs(self, compute_physical_violations: bool) -> None:
        """Constructor tail: apply the opt-in flag (which pulls the bus
        capability and slack active-power plans off the grid when there is
        one)."""
        if compute_physical_violations:
            self.compute_physical_violations = True

    def _push_gen_p_targets(self) -> None:
        """Sweep facades only: hand the session the per-row generator
        set-points of the active-power plan, taken from the last
        ``set_injections_from_elements`` (``self._gen_p_rows``, ``(n_rows,
        n_gen)`` MW; None after a per-bus ``set_injections``, which leaves the
        base set-points). One column per entry of the plan in its order: a
        GENERATOR entry gets its own column of ``gen_p``, a STORAGE entry NaN
        (no batch varies a storage unit's injection: the grid's own). Called
        from both sides -- injections set, plan (re)set -- so the two may come
        in either order."""
        session: ContingencyAnalysisSession | InjectionSweepSession | ScenarioSweepSession = self._inner._s
        if not hasattr(session, "set_gen_p_targets"):
            return   # ContingencyAnalysisGPU: every row has the base injections
        sess = cast("InjectionSweepSession | ScenarioSweepSession", session)
        plan = sess.physical_checks.gen_p_plan
        gen_p: FloatArray | None = getattr(self, "_gen_p_rows", None)
        if gen_p is None or plan.n_entries == 0:
            sess.set_gen_p_targets(np.zeros((0, 0), dtype=np.float64))
            return
        el_type = np.asarray(plan.el_type, dtype=int)
        el_id = np.asarray(plan.el_id, dtype=int)
        is_gen = el_type == 5   # ViolationElementType.GENERATOR
        targets = np.full((gen_p.shape[0], plan.n_entries), np.nan, dtype=np.float64)
        targets[:, is_gen] = gen_p[:, el_id[is_gen]]
        sess.set_gen_p_targets(np.ascontiguousarray(targets))

    def _push_gen_pv_release_targets(self) -> None:
        """Sweep facades only: hand the session the per-row targets of the
        release plan's machines, taken from the last ``set_gen_v``
        (``self._gen_v``, ``(n_rows, n_gen)`` pu, NaN = the grid's own; None
        when never set). One column per entry of the plan in its order: the
        target a flagged PQ machine would hold if released, as lightsim2grid
        reads it off ``modify_gen_v``; NaN for a standby SVC entry (no row
        moves its thresholds). Called from both sides -- gen_v set, plan
        (re)set -- so the two may come in either order."""
        session: ContingencyAnalysisSession | InjectionSweepSession | ScenarioSweepSession = self._inner._s
        if not hasattr(session, "set_gen_pv_release_targets"):
            return   # ContingencyAnalysisGPU: every row has the grid's targets
        sess = cast("InjectionSweepSession | ScenarioSweepSession", session)
        plan = sess.physical_checks.gen_pv_release_plan
        gen_v: FloatArray | None = getattr(self, "_gen_v", None)
        if gen_v is None or plan.n_entries == 0:
            sess.set_gen_pv_release_targets(np.zeros((0, 0), dtype=np.float64))
            return
        gen_id = np.asarray(plan.gen_id, dtype=int)
        el_type = np.asarray(plan.el_type, dtype=int)
        is_gen = (el_type == 5) if el_type.size else np.ones(plan.n_entries, dtype=bool)
        targets = np.full((gen_v.shape[0], plan.n_entries), np.nan, dtype=np.float64)
        targets[:, is_gen] = gen_v[:, gen_id[is_gen]]
        sess.set_gen_pv_release_targets(np.ascontiguousarray(targets))

    def set_gen_pv_release_capability_from_grid(self, grid: LSGrid | None = None) -> None:
        """Build the machines of the PQ -> PV release check off the
        lightsim2grid grid (the one this object was built from, unless
        ``grid`` is given) with lightsim2grid's OWN
        ``build_gen_pv_release_plan`` -- the PQ generators flagged with
        ``LSGrid.set_gen_can_be_pv``, pinned at the nearer of their reactive
        limits, followed by
        the SVCs flagged as frozen at a limit with ``LSGrid.set_svc_can_be_pv``
        (the same ``build_gen_pv_release_plan``) and the idle standby SVCs
        flagged with ``LSGrid.set_svc_standby`` (lightsim2grid's own
        ``build_svc_standby_plan``, when the lightsim2grid built against has it) -- and hand
        it to the session. Needs the compiled bridge, built against a lightsim2grid that has
        ``can_be_pv`` (PR #216). Done automatically
        when ``compute_physical_violations`` is turned on and no plan was set
        yet; call it again if the flags changed on the grid. In explicit-array mode use
        :meth:`set_gen_pv_release_capability` instead (or nothing: an unset
        plan means nothing is flagged)."""
        from .. import _gpusim2grid as _cpp
        grid = self._grid if grid is None else grid
        if grid is None:
            raise RuntimeError(
                "set_gen_pv_release_capability_from_grid() requires a lightsim2grid grid "
                "(this session was built from an explicit-array tuple); use "
                "set_gen_pv_release_capability(...) with the plan arrays instead.")
        if not getattr(_cpp, "have_ls2g_gen_pv_release", False):
            raise RuntimeError(
                "set_gen_pv_release_capability_from_grid() needs gpusim2grid compiled with the "
                "lightsim2grid bridge, against a lightsim2grid that has can_be_pv (PR #216); "
                "use set_gen_pv_release_capability(...) with the plan arrays.")
        self._inner.set_gen_pv_release_capability(
            _cpp._extract_gen_pv_release_plan_from_lsgrid(
                grid, self._inner._s.n_bus, float(self._inner.physical_violation_tol_mva)))
        self._gen_pv_release_from_grid = grid
        self._push_gen_pv_release_targets()

    def set_gen_pv_release_capability(self, plan: GenPvReleasePlanData | Sequence[ArrayLike]) -> None:
        """Explicit-array mode counterpart of
        :meth:`set_gen_pv_release_capability_from_grid` -- see the engine's
        ``set_gen_pv_release_capability`` for the arrays."""
        self._inner.set_gen_pv_release_capability(plan)
        self._gen_pv_release_from_grid = None
        self._push_gen_pv_release_targets()

    @property
    def has_gen_pv_release_capability(self) -> bool:
        """bool: whether the release plan is set."""
        return self._inner.has_gen_pv_release_capability

    def set_gen_p_capability_from_grid(self, grid: LSGrid | None = None) -> None:
        """Build the routing of the distributed-slack active-power check off the
        lightsim2grid grid (the one this object was built from, unless ``grid``
        is given) with lightsim2grid's OWN ``build_gen_p_plan`` -- the
        generators and storage units taking a share of the slack, those of
        them given active limits (``set_gen_p_limits`` /
        ``set_storage_p_limits``, IIDM's own ``min_p`` / ``max_p``) being the
        ones that can be reported -- and hand it to the session. Needs the
        compiled bridge. Done automatically when ``compute_physical_violations``
        is turned on and no plan was set yet; call it again if the limits
        changed on the grid. In explicit-array mode use
        :meth:`set_gen_p_capability` instead (or nothing: an unset plan means
        no machine has a limit)."""
        # the units a scenario sweep's rows give slack weights of their own (set_gen_slack_weights)
        # are in the plan too, whatever their own weight
        row_weighted: Callable[[], tuple[Iterable[int], Iterable[int]]] = getattr(
            self, "_row_weighted_unit_ids", lambda: ([], []))
        gen_rw, sto_rw = row_weighted()
        self._inner.set_gen_p_capability(self._gen_p_plan_off_grid(grid, gen_rw, sto_rw))
        # the grid's: a scenario sweep's set_gen_slack_weights reads it again (an explicit one
        # it leaves alone)
        self._gen_p_plan_from_grid = True
        self._push_gen_p_targets()

    def _gen_p_plan_off_grid(self, grid: LSGrid | None, gen_rw: Iterable[int],
                             sto_rw: Iterable[int]) -> GenPPlanData:
        """The plan :meth:`set_gen_p_capability_from_grid` hands the session, with `gen_rw` /
        `sto_rw` the row-weighted units -- built only, nothing set."""
        from .. import _gpusim2grid as _cpp
        grid = self._grid if grid is None else grid
        if grid is None:
            raise RuntimeError(
                "set_gen_p_capability_from_grid() requires a lightsim2grid grid "
                "(this session was built from an explicit-array tuple); use "
                "set_gen_p_capability(...) with the plan arrays instead.")
        if not getattr(_cpp, "have_ls2g_bridge", False):
            raise RuntimeError(
                "set_gen_p_capability_from_grid() needs gpusim2grid compiled with the "
                "lightsim2grid bridge (the plan is built by lightsim2grid's own "
                "build_gen_p_plan); use set_gen_p_capability(...) with the plan arrays.")
        return _cpp._extract_gen_p_plan_from_lsgrid(grid, self._inner._s.n_bus, list(gen_rw), list(sto_rw))

    def set_gen_p_capability(self, plan: GenPPlanData | Sequence[Any]) -> None:
        """Explicit-array mode counterpart of :meth:`set_gen_p_capability_from_grid`
        -- see the engine's ``set_gen_p_capability`` for the arrays."""
        self._inner.set_gen_p_capability(plan)
        self._gen_p_plan_from_grid = False
        self._push_gen_p_targets()

    @property
    def has_gen_p_capability(self) -> bool:
        """bool: whether the slack active-power plan is set."""
        return self._inner.has_gen_p_capability

    def set_bus_q_capability_from_grid(self, grid: LSGrid | None = None) -> None:
        """Build the routing of the reactive-capability check off the
        lightsim2grid grid (the one this object was built from, unless ``grid``
        is given) with lightsim2grid's OWN ``build_bus_q_plan`` -- which buses a
        voltage-regulating generator, storage unit, hvdc converter station or
        voltage-mode SVC holds, and what each can produce -- and hand it to the session. Needs
        the compiled bridge (any solved LSGrid will do, independently of
        ``use_bridge``). Done automatically when ``compute_physical_violations``
        is turned on and no plan was set yet; call it again if the generators'
        reactive limits changed on the grid. In explicit-array mode use
        :meth:`set_bus_q_capability` instead."""
        from .. import _gpusim2grid as _cpp
        grid = self._grid if grid is None else grid
        if grid is None:
            raise RuntimeError(
                "set_bus_q_capability_from_grid() requires a lightsim2grid grid "
                "(this session was built from an explicit-array tuple); use "
                "set_bus_q_capability(...) with the plan arrays instead.")
        if not getattr(_cpp, "have_ls2g_bridge", False):
            raise RuntimeError(
                "set_bus_q_capability_from_grid() needs gpusim2grid compiled with the "
                "lightsim2grid bridge (the plan is built by lightsim2grid's own "
                "build_bus_q_plan); use set_bus_q_capability(...) with the plan arrays.")
        self._inner.set_bus_q_capability(
            _cpp._extract_bus_q_plan_from_lsgrid(grid, self._inner._s.n_bus))

    def set_bus_q_capability(self, plan: BusQPlanData | Sequence[Any]) -> None:
        """Explicit-array mode counterpart of :meth:`set_bus_q_capability_from_grid`
        -- see the engine's ``set_bus_q_capability`` for the arrays."""
        self._inner.set_bus_q_capability(plan)

    @property
    def compute_physical_violations(self) -> bool:
        """bool: the PHYSICAL checks -- per-bus reactive capability (LOW_Q /
        HIGH_Q), droop hvdc P-saturation (HVDC_P_SATURATION) and the slack
        machines' active power (LOW_P / HIGH_P on a GENERATOR / STORAGE), see
        ``get_physical_violations()``; lightsim2grid's flag of the same name.
        Turning it on pulls the bus capability and active-power plans off the
        grid if none was set yet. Default False; takes effect on the next
        compute()."""
        return self._inner.compute_physical_violations

    @compute_physical_violations.setter
    def compute_physical_violations(self, value: bool) -> None:
        from .. import _gpusim2grid as _cpp
        value = bool(value)
        if value and self._grid is not None:
            if not self._inner.has_bus_q_capability:
                self.set_bus_q_capability_from_grid()
            if not self._inner.has_gen_p_capability:
                self.set_gen_p_capability_from_grid()
            if (not self._inner.has_gen_pv_release_capability
                    and getattr(_cpp, "have_ls2g_gen_pv_release", False)):
                self.set_gen_pv_release_capability_from_grid()
        self._inner.compute_physical_violations = value

    @property
    def physical_violation_tol_mva(self) -> float:
        """float: slack (MVA) on every physical comparison; default 1e-4."""
        return self._inner.physical_violation_tol_mva

    @physical_violation_tol_mva.setter
    def physical_violation_tol_mva(self, value: float) -> None:
        self._inner.physical_violation_tol_mva = value

    @property
    def physical_violation_tol_vm_pu(self) -> float:
        """float: slack (pu) on the voltage comparison of the PQ -> PV release
        check; default 1e-4."""
        return self._inner.physical_violation_tol_vm_pu

    @physical_violation_tol_vm_pu.setter
    def physical_violation_tol_vm_pu(self, value: float) -> None:
        self._inner.physical_violation_tol_vm_pu = value

    @property
    def physical_violation_capacity(self) -> int:
        """int: records kept per row and per check; default 16."""
        return self._inner.physical_violation_capacity

    @physical_violation_capacity.setter
    def physical_violation_capacity(self, value: int) -> None:
        self._inner.physical_violation_capacity = value

    @property
    def has_bus_q_capability(self) -> bool:
        """bool: whether the reactive-capability plan is set."""
        return self._inner.has_bus_q_capability

    def get_physical_violations(self) -> list[list[LimitViolation]]:
        """list[list[LimitViolation]]: per row (caller's row order), every
        PHYSICAL violation -- the buses whose machines had to produce more (or
        less) reactive power than the SUM of what they own (LOW_Q / HIGH_Q,
        element_id the SOLVER bus id, MVAr), then the flagged PQ generators
        whose regulated bus sits on the release side of their target
        (LOW_VOLTAGE_AT_MIN_Q / HIGH_VOLTAGE_AT_MAX_Q on a GENERATOR, kV) and
        the flagged idle standby SVCs whose regulated bus left the automaton's
        thresholds (LOW_VOLTAGE_SVC_STANDBY / HIGH_VOLTAGE_SVC_STANDBY on an
        SVC, kV), then the linear-regime droop
        hvdc lines whose flow exceeds pmax (HVDC_P_SATURATION, element_id the
        grid hvdc id, side 1 = would saturate 1->2 / 2 = 2->1, MW), then the
        generators and storage units carrying the distributed slack whose
        converged active power (target + share of the slack) left their
        [min_p, max_p] (LOW_P / HIGH_P on a GENERATOR / STORAGE, element_id
        the container id, MW, generator convention). A never-simulated or
        non-converged row has an EMPTY entry. Kept apart from
        ``get_violations()`` (operational limits). Requires compute() with
        compute_physical_violations=True."""
        return self._inner.get_physical_violations()

    def get_physical_violations_n(self) -> list[LimitViolation]:
        """list[LimitViolation]: the same for the base ("n") case."""
        return self._inner.get_physical_violations_n()

    def get_physical_violations_truncated(self) -> BoolArray:
        """(n_rows,) bool ndarray: rows where a check found more than
        physical_violation_capacity violations."""
        return self._inner.get_physical_violations_truncated()
