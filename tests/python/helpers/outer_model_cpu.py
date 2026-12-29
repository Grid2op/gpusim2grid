# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/outer_loops/test_outer_model_cpu.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

import warnings
from collections.abc import Collection, Iterable
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

import gpusim2grid._gpusim2grid as _cpp
from tests.python.helpers.slack import set_gens_can_join_slack

if TYPE_CHECKING:
    from gpusim2grid._typing import ComplexArray, FloatArray, IntArray, LSGrid, NDArray


OUTER: str = "NROuter_KLU"


MAX_IT: int = 30


TOL_MVA: float = 1e-8


CONVERGED, MAX_ITER, DIVERGED = 0, 1, 2


RESOLVE, DONE = 0, 1


def _case14(q_limit: float = 15., distributed: bool = True, load_scale: float = 1.,
            line_off: int | None = None,
            extra_load: tuple[int, float, float] | None = None, algo: str = OUTER) -> LSGrid:
    """`extra_load`: (bus, p_mw, q_mvar) of one more load, the last one"""
    import pandapower as pp
    import pandapower.networks as pn
    from lightsim2grid.network import init_from_pandapower
    from pandapower.auxiliary import pandapowerNet
    net = cast("pandapowerNet", pn.case14())
    net.gen["min_q_mvar"] = -q_limit
    net.gen["max_q_mvar"] = q_limit
    if extra_load is not None:
        pp.create_load(net, bus=extra_load[0], p_mw=extra_load[1], q_mvar=extra_load[2])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        grid = init_from_pandapower(net)
    nb_gen = len(grid.get_generators())
    grid.set_gen_p_limits(np.zeros(nb_gen), np.full(nb_gen, 300.))
    if distributed:
        set_gens_can_join_slack(grid, [True] * nb_gen, np.full(nb_gen, 300.))
    grid.change_algorithm(algo)
    if load_scale != 1.:
        for load_id, p in enumerate(np.asarray(grid.get_load_target_p())):
            grid.change_p_load(load_id, float(p) * load_scale)
    if line_off is not None:
        grid.deactivate_powerline(line_off)
    return grid


def _newton(Ybus: Any, V: ComplexArray, Sbus: ComplexArray, ref: int, vm_unknown: NDArray[Any], tol: float,
            max_it: int, skip: Collection[int] = ()) -> tuple[ComplexArray, bool, int]:
    """A dense polar Newton: P at every bus but the reference, Q (and a Vm
    unknown) where vm_unknown. Returns (V, converged, iterations); lightsim2grid
    checks the residual before each step, so does this one. The buses in `skip`
    (masked by handle_disconnected_grid) have no equation and keep their V."""
    n = V.shape[0]
    th_idx = np.array([b for b in range(n) if b != ref and b not in skip])
    vm_idx = np.array([b for b in np.flatnonzero(vm_unknown) if b not in skip], dtype=int)
    for it in range(max_it + 1):
        Ibus = Ybus @ V
        mis = V * np.conj(Ibus) - Sbus
        F = np.concatenate([mis.real[th_idx], mis.imag[vm_idx]])
        if np.max(np.abs(F)) < tol:
            return V, True, it
        if it == max_it:
            return V, False, it
        dV = V / np.abs(V)
        dS_dVm = np.diag(V) @ np.conj(Ybus @ np.diag(dV)) + np.diag(np.conj(Ibus)) @ np.diag(dV)
        dS_dVa = 1j * np.diag(V) @ np.conj(np.diag(Ibus) - Ybus @ np.diag(V))
        J = np.block([
            [dS_dVa.real[np.ix_(th_idx, th_idx)], dS_dVm.real[np.ix_(th_idx, vm_idx)]],
            [dS_dVa.imag[np.ix_(vm_idx, th_idx)], dS_dVm.imag[np.ix_(vm_idx, vm_idx)]],
        ])
        dx = np.linalg.solve(J, -F)
        Va = np.angle(V)
        Vm = np.abs(V)
        Va[th_idx] += dx[:th_idx.size]
        Vm[vm_idx] += dx[th_idx.size:]
        V = Vm * np.exp(1j * Va)
    return V, False, max_it


def _ieee300(load_scale: float = 1.) -> LSGrid:
    """pypowsybl's IEEE 300-bus grid with ReactiveLimits alone, as lightsim2grid's
    own test against OpenLoadFlow builds it (every unit regulates its own bus)"""
    pp = pytest.importorskip("pypowsybl")
    import os
    import sys

    import lightsim2grid
    sys.path.insert(0, os.path.join(os.path.dirname(cast(str, lightsim2grid.__file__)), "tests"))
    from _olf_reference import reference_parameters  # pyright: ignore[reportMissingImports]  # lightsim2grid's tests dir, on sys.path at run time
    from lightsim2grid.network.from_pypowsybl import OlfLoadingParameters
    from lightsim2grid.network.from_pypowsybl import init as init_from_pypowsybl
    from lightsim2grid.network.from_pypowsybl._aux_add_slack import _default_distributed_slack
    net = pp.network.create_ieee300()
    if load_scale != 1.:
        loads = net.get_loads()
        net.update_loads(id=loads.index, p0=loads["p0"] * load_scale)
    gen = net.get_generators()
    participants = _default_distributed_slack(net, gen)
    assert participants is not None
    slack_gen = next(iter(participants))
    params = reference_parameters(
        provider={"slackBusSelectionMode": "NAME", "slackBusesIds": gen.loc[slack_gen, "bus_id"],
                  "outerLoopNames": "ReactiveLimits",
                  "newtonRaphsonConvEpsPerEq": "1e-9", "maxNewtonRaphsonIterations": "50"},
        distributed_slack=False, use_reactive_limits=True, read_slack_bus=False)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        grid = init_from_pypowsybl(net, gen_slack_id=slack_gen, sort_index=False, buses_for_sub=False,
                                   keep_half_open_lines=True, fuse_zero_impedance_branches=True,
                                   # lightsim2grid types olf_rules by its default (bool)
                                   olf_rules=OlfLoadingParameters(reactive_limits=True),  # pyright: ignore[reportArgumentType]
                                   olf_parameters=params)
    grid.change_algorithm(OUTER)
    return grid


# --------------------------------------------------------------------------------------
# The full inner system: VoltageControl (lightsim2grid's held-controller formulation)
# and the droop hvdc lines, Jacobian by central differences
# --------------------------------------------------------------------------------------
def _hvdc_recv(p: float, side1: bool, lf1: float, lf2: float, r: float) -> float:
    lf_c, lf_r = (lf1, lf2) if side1 else (lf2, lf1)
    line_in = (1. - lf_c) * p
    return (1. - lf_r) * (line_in - r * line_in * line_in)


def _hvdc_flows(st: int, raw: float, lf1: float, lf2: float, r: float, pmax12: float,
                pmax21: float) -> tuple[float, float]:
    if st == 0:
        if raw >= 0.:
            return raw, -_hvdc_recv(raw, True, lf1, lf2, r)
        return -_hvdc_recv(-raw, False, lf1, lf2, r), -raw
    if st > 0:
        return pmax12, -_hvdc_recv(pmax12, True, lf1, lf2, r)
    return -_hvdc_recv(pmax21, False, lf1, lf2, r), pmax21


class _FullSystem:
    def __init__(self, h: _cpp._OuterModelHarness, Ybus: Any) -> None:
        self.L: dict[str, Any] = h.ledger
        self.Y = Ybus
        n = Ybus.shape[0]
        self.n = n
        self.ref = int(np.asarray(h.slack)[0])
        self.pin_bus = np.asarray(h.pin_bus, dtype=int)
        L = self.L
        self.p_bus = np.flatnonzero(np.asarray(L["p_row_of_bus"]) >= 0)
        self.th_bus = np.flatnonzero(np.asarray(L["theta_col_of_bus"]) >= 0)
        self.vm_col = np.asarray(L["vm_col_of_bus"]) >= 0
        # a distributed-slack Newton (NROuterDist_*): its slack_absorbed unknown, shared on the
        # participant buses by the weights of each solve (controls()["slack_w"])
        self.slack_bus = np.asarray(h.slack_bus, dtype=int)
        self.dist = h.slack_col >= 0
        self.sa = 0.
        self.nc = len(L["vc_bus"])
        self.q_plan = np.zeros(self.nc)
        if len(L["vc_q_held"]) == self.nc:
            self.q_plan = np.asarray(L["vc_q_held"], dtype=float)
        # BranchControl: the transformers whose block follows their shift / ratio, the ones
        # solving for their shift (a column, a row)
        self.nb = len(L["bc_trafo"])
        self.bc_col = np.flatnonzero(np.asarray(L["bc_shift_col"],
                                                dtype=int) >= 0) if self.nb else np.zeros(0, int)
        self.bc_rcol = np.flatnonzero(np.asarray(L["bc_ratio_col"],
                                                 dtype=int) >= 0) if self.nb else np.zeros(0, int)
        yeff = np.asarray(L["bc_yeff0"], dtype=float).reshape(-1, 4, 2) if self.nb else np.zeros((0, 4, 2))
        self.bc_yeff = yeff[:, :, 0] + 1j * yeff[:, :, 1]
        # ShuntControl: the shunt controllers (one susceptance per bus), the ones solving for it
        self.ns = len(L["sc_bus"])
        self.sc_col = np.flatnonzero(np.asarray(L["sc_col"], dtype=int) >= 0) if self.ns else np.zeros(0, int)
        self.sc_b0 = np.asarray(L["sc_b0"], dtype=float) if self.ns else np.zeros(0)
        self.sc_b = self.sc_b0.copy()
        self.sc_b_target = self.sc_b0.copy()
        self.sc_on = np.zeros(self.ns, dtype=bool)
        # the slot's BranchControl state (BranchControl::Entry), set by controls()
        self.bc_a = np.zeros(self.nb)
        self.bc_rho = np.ones(self.nb)
        self.bc_a_target = np.zeros(self.nb)
        self.bc_rho_target = np.ones(self.nb)
        self.bc_on = np.zeros(self.nb, dtype=bool)
        self.bc_ron = np.zeros(self.nb, dtype=bool)
        self.bc_out = np.zeros(self.nb, dtype=bool)
        self.bc_a_tap = np.zeros(self.nb)
        self.bc_rho_tap = np.ones(self.nb)
        self.bc_tap = np.zeros((self.nb, 4), dtype=complex)

    def apply_sc_controls(self, c: dict[str, Any], first: bool) -> None:
        """NROuterInner::apply_controls on ShuntControl: sections, then the controls"""
        if self.ns == 0:
            return
        if first:   # ShuntControl::_reset
            self.sc_b, self.sc_b_target = self.sc_b0.copy(), self.sc_b0.copy()
            self.sc_on[:] = False
        for e in c["sc_set"]:
            self.sc_b[e] = self.sc_b_target[e] = c["sc_b_new"][e]
        for e, req in enumerate(c["sc_ctl"]):
            if req < 0 or e not in self.sc_col:
                continue
            self.sc_on[e] = req == 1
            if req == 0:
                self.sc_b_target[e] = self.sc_b[e]

    def apply_bc_controls(self, c: dict[str, Any], first: bool) -> None:
        """NROuterInner::apply_controls on BranchControl: re-taps, then the controls"""
        if self.nb == 0:
            return
        tap = np.asarray(c["bc_tap"], dtype=float).reshape(-1, 4, 2)
        self.bc_out = np.asarray(c["bc_out"], dtype=bool)
        if first:   # BranchControl::_reset: the grid's taps
            self.bc_a_tap = np.asarray(c["bc_a_tap"], dtype=float).copy()
            self.bc_rho_tap = np.asarray(c["bc_rho_tap"], dtype=float).copy()
            self.bc_tap = tap[:, :, 0] + 1j * tap[:, :, 1]
            self.bc_a, self.bc_rho = self.bc_a_tap.copy(), self.bc_rho_tap.copy()
            self.bc_a_target = self.bc_a.copy()
            self.bc_rho_target = self.bc_rho.copy()
            self.bc_on[:] = False
            self.bc_ron[:] = False
        for e in c["bc_retap"]:
            self.bc_a_tap[e] = c["bc_a_tap"][e]
            self.bc_rho_tap[e] = c["bc_rho_tap"][e]
            self.bc_tap[e] = tap[e, :, 0] + 1j * tap[e, :, 1]
            self.bc_a[e], self.bc_rho[e] = self.bc_a_tap[e], self.bc_rho_tap[e]
            self.bc_a_target[e] = self.bc_a[e]
            self.bc_rho_target[e] = self.bc_rho[e]
        for e, req in enumerate(c["bc_ctl"]):
            if self.bc_out[e] or req < 0:
                continue
            self.bc_on[e] = req == 1
            if req == 0:
                self.bc_a_target[e] = self.bc_a[e]
        for e, req in enumerate(c["bc_rctl"]):
            if self.bc_out[e] or req < 0 or e not in self.bc_rcol:
                continue
            self.bc_ron[e] = req == 1
            if req == 0:
                self.bc_rho_target[e] = self.bc_rho[e]

    def block(self, e: int | np.integer[Any], a: float, rho: float) -> ComplexArray:
        """BranchControl::_block_at"""
        if self.bc_out[e]:
            return np.zeros(4, dtype=complex)
        d = self.L["bc_sign"][e] * (a - self.bc_a_tap[e])
        rot = np.exp(1j * d)
        f = (rho / self.bc_rho_tap[e]) ** self.L["bc_rexp"][e]
        t = self.bc_tap[e]
        return np.array([t[0] * f * f, t[1] * f * rot, t[2] * f * np.conj(rot), t[3]])

    def ybus(self, a: FloatArray, rho: FloatArray | None = None, b: FloatArray | None = None) -> Any:
        """the slot's Ybus at shifts `a`, ratios `rho` and shunt susceptances `b`: the row's (the
        grid's blocks) patched by value"""
        rho = self.bc_rho if rho is None else rho
        b = self.sc_b if b is None else b
        Y = self.Y.astype(complex).copy()
        for e in range(self.ns):
            bus = self.L["sc_bus"][e]
            Y[bus, bus] += 1j * (b[e] - self.sc_b0[e])
        for e in range(self.nb):
            if self.bc_out[e]:
                continue
            b1, b2 = self.L["bc_bus1"][e], self.L["bc_bus2"][e]
            d = self.block(e, a[e], rho[e]) - self.bc_yeff[e]
            Y[b1, b1] += d[0]
            Y[b1, b2] += d[1]
            Y[b2, b1] += d[2]
            Y[b2, b2] += d[3]
        return Y

    def residual(self, V: ComplexArray, q: FloatArray, Sbus: ComplexArray, c: dict[str, Any],
                 vm_bus: IntArray,
                 a: FloatArray | None = None, rho: FloatArray | None = None, b: FloatArray | None = None,
                 sa: float = 0.) -> FloatArray:
        L = self.L
        a = self.bc_a if a is None else a
        rho = self.bc_rho if rho is None else rho
        b = self.sc_b if b is None else b
        Y = self.ybus(a, rho, b) if (self.nb or self.ns) else self.Y
        S = V * np.conj(Y @ V)
        mis = S - Sbus
        if self.dist:   # MultiSlack::adjust_mismatch
            mis[self.slack_bus] += sa * np.asarray(c["slack_w"], dtype=float)
        Va = np.angle(V)
        for e in range(len(L["hvdc_bus1"])):
            b1, b2 = L["hvdc_bus1"][e], L["hvdc_bus2"][e]
            raw = L["hvdc_p0"][e] + L["hvdc_k"][e] * (Va[b1] - Va[b2])
            p1, p2 = _hvdc_flows(c["hvdc_status"][e], raw, L["hvdc_lf1"][e], L["hvdc_lf2"][e],
                                 L["hvdc_r"][e], L["hvdc_pmax12"][e], L["hvdc_pmax21"][e])
            mis[b1] += p1
            mis[b2] += p2
        held_q = np.asarray(c["held_q"], dtype=float)
        plan_held = np.asarray(c["plan_held"], dtype=bool)
        for j in range(self.nc):
            mis[L["vc_bus"][j]] -= 1j * (q[j] - (self.q_plan[j] if plan_held[j] else 0.))
        rows: list[Any] = [mis.real[self.p_bus], mis.imag[vm_bus]]
        held = plan_held | np.isfinite(held_q)
        hq = np.where(np.isfinite(held_q), held_q, self.q_plan)
        for g in range(len(L["vc_reg_bus"])):
            first, cnt = L["vc_grp_start"][g], L["vc_grp_count"][g]
            ref = next((off for off in range(cnt) if not held[first + off]), -1)
            def Q(off: int, first: int = first) -> Any:   # bound now: used in this iteration only
                return q[first + off]

            if ref < 0:
                rows.append([Q(0) - hq[first]])
            else:
                slope = sum(L["vc_slope"][first + off] * Q(off) for off in range(cnt))
                rows.append([abs(V[L["vc_reg_bus"][g]]) + slope - c["v_set"][g]])
            for m in range(1, cnt):
                j = first + m
                if ref < 0 or held[j]:
                    rows.append([Q(m) - hq[j]])
                elif m == ref:
                    rows.append([Q(0) - hq[first]])
                else:
                    rows.append([L["vc_weight"][first + ref] * Q(m) - L["vc_weight"][j] * Q(ref)])
        # BranchControl's shift rows: the shift held, or the regulated side's P on target
        for e in self.bc_col:
            if not self.bc_on[e]:
                rows.append([a[e] - self.bc_a_target[e]])
                continue
            y = self.block(e, a[e], rho[e])
            V1, V2 = V[L["bc_bus1"][e]], V[L["bc_bus2"][e]]
            p = (V1 * np.conj(y[0] * V1 + y[1] * V2)).real if L["bc_side"][e] == 1 else \
                (V2 * np.conj(y[2] * V1 + y[3] * V2)).real
            rows.append([p - L["bc_p_target"][e]])
        # the ratio groups' rows: per member its ratio held, the first one on holds the bus'
        # voltage, any other one on shares the mean ratio
        for g, members in enumerate(L["bc_grp_members"]):
            mean = np.mean([rho[m] for m in members])
            first_on = True
            for m in members:
                if not self.bc_ron[m]:
                    rows.append([rho[m] - self.bc_rho_target[m]])
                elif first_on:
                    first_on = False
                    rows.append([abs(V[L["bc_grp_bus"][g]]) - L["bc_grp_target"][g]])
                else:
                    rows.append([mean - rho[m]])
        # the shunt groups' rows, the same three forms on the susceptances
        for g, members in enumerate(L["sc_grp_members"]):
            mean = np.mean([b[m] for m in members])
            first_on = True
            for m in members:
                if not self.sc_on[m]:
                    rows.append([b[m] - self.sc_b_target[m]])
                elif first_on:
                    first_on = False
                    rows.append([abs(V[L["sc_grp_bus"][g]]) - L["sc_grp_target"][g]])
                else:
                    rows.append([mean - b[m]])
        return np.concatenate([np.asarray(r, dtype=float) for r in rows])

    def solve(self, V: ComplexArray, q: FloatArray, Sbus: ComplexArray, c: dict[str, Any], tol: float,
              max_it: int) -> tuple[ComplexArray, FloatArray, bool, int, NDArray[Any]]:
        vm_unknown = self.vm_col.copy()
        vm_unknown[self.pin_bus[np.asarray(c["pin"], dtype=bool)]] = False
        vm_bus = np.flatnonzero(vm_unknown)
        nt, nv = self.th_bus.size, vm_bus.size

        nq, na, nr, ns = len(q), self.bc_col.size, self.bc_rcol.size, self.sc_col.size

        def unpack(x: FloatArray) -> tuple[ComplexArray, FloatArray, FloatArray, FloatArray,
                                           FloatArray, float]:
            Va, Vm = np.angle(V0).copy(), np.abs(V0).copy()
            Va[self.th_bus] = x[:nt]
            Vm[vm_bus] = x[nt:nt + nv]
            o = nt + nv + nq
            a = self.bc_a.copy()
            a[self.bc_col] = x[o:o + na]
            rho = self.bc_rho.copy()
            rho[self.bc_rcol] = x[o + na:o + na + nr]
            b = self.sc_b.copy()
            b[self.sc_col] = x[o + na + nr:o + na + nr + ns]
            sa = x[-1] if self.dist else 0.
            return Vm * np.exp(1j * Va), x[nt + nv:nt + nv + nq], a, rho, b, sa

        V0 = V.copy()
        x = np.concatenate([np.angle(V)[self.th_bus], np.abs(V)[vm_bus], q, self.bc_a[self.bc_col],
                            self.bc_rho[self.bc_rcol], self.sc_b[self.sc_col],
                            [self.sa] if self.dist else []])
        if self.dist:
            # NRSystem::calibrate_slack_absorbed: the P rows balanced by slack_absorbed first
            Vx, qx, ax, rx, bx, sx = unpack(x)
            F = self.residual(Vx, qx, Sbus, c, vm_bus, ax, rx, bx, sx)
            w = np.asarray(c["slack_w"], dtype=float)
            if abs(w.sum()) > 1e-12:
                x[-1] -= F[:self.p_bus.size].sum() / w.sum()
        for it in range(max_it + 1):
            Vx, qx, ax, rx, bx, sx = unpack(x)
            F = self.residual(Vx, qx, Sbus, c, vm_bus, ax, rx, bx, sx)
            if np.max(np.abs(F)) < tol or it == max_it:
                self.bc_a, self.bc_rho, self.sc_b, self.sa = ax, rx, bx, sx
                return Vx, qx, np.max(np.abs(F)) < tol, it, vm_unknown
            J = np.empty((F.size, x.size))
            for k in range(x.size):
                d = np.zeros(x.size)
                d[k] = 1e-7
                J[:, k] = (self.residual(*unpack(x + d)[:2], Sbus, c, vm_bus, *unpack(x + d)[2:]) -
                           self.residual(*unpack(x - d)[:2], Sbus, c, vm_bus, *unpack(x - d)[2:])) / 2e-7
            x = x - np.linalg.solve(J, F)
        raise AssertionError("unreachable")


def _ls2g_tests_dir() -> str:
    import os
    import sys

    import lightsim2grid
    d = os.path.join(os.path.dirname(cast(str, lightsim2grid.__file__)), "tests")
    if d not in sys.path:
        sys.path.insert(0, d)
    return d


def _case14_hvdc(**kwargs: Any) -> LSGrid:
    _ls2g_tests_dir()
    from _aux_make_hvdc import make_case14_hvdc  # pyright: ignore[reportMissingImports]  # lightsim2grid's tests dir, on sys.path at run time
    params = dict(loss_factor1=0.011, loss_factor2=0.011, droop_enabled=True, p0=10.,
                  droop_mw_per_deg=5., pmax12=15., pmax21=300.)
    params.update(kwargs)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        _, model = make_case14_hvdc(3, 9, **params)
    model.change_algorithm(OUTER)
    return model


def _ieee14_standby_svc(low_pu: float, high_pu: float, b0: float = 0.) -> LSGrid:
    pp = pytest.importorskip("pypowsybl")
    _ls2g_tests_dir()
    from _olf_reference import reference_parameters  # pyright: ignore[reportMissingImports]  # lightsim2grid's tests dir, on sys.path at run time
    from lightsim2grid.network.from_pypowsybl import OlfLoadingParameters
    from lightsim2grid.network.from_pypowsybl import init as init_from_pypowsybl
    net = pp.network.create_ieee14()
    vn = float(net.get_voltage_levels().loc["VL9", "nominal_v"])
    net.create_static_var_compensators(id="SVC9", voltage_level_id="VL9", bus_id="B9",
                                       connectable_bus_id="B9", b_min=-0.5, b_max=0.5,
                                       regulation_mode="VOLTAGE", target_v=vn, target_q=0.,
                                       regulating=True)
    net.create_extensions("standbyAutomaton", id="SVC9", b0=b0, standby=True,
                          low_voltage_threshold=low_pu * vn, high_voltage_threshold=high_pu * vn,
                          low_voltage_setpoint=0.98 * vn, high_voltage_setpoint=1.02 * vn)
    params = reference_parameters(
        provider={"slackBusSelectionMode": "NAME",
                  "slackBusesIds": net.get_generators().loc["B1-G", "bus_id"],
                  "svcVoltageMonitoring": "true",
                  "newtonRaphsonConvEpsPerEq": "1e-12", "maxNewtonRaphsonIterations": "50"},
        distributed_slack=True, use_reactive_limits=True, read_slack_bus=False)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        grid = init_from_pypowsybl(net, gen_slack_id="B1-G", sort_index=False, buses_for_sub=False,
                                   olf_rules=OlfLoadingParameters(reactive_limits=True),  # pyright: ignore[reportArgumentType]  # bool by its default
                                   olf_parameters=params)
    grid.change_algorithm(OUTER)
    return grid


def _ieee14_remote_group(qmax: Iterable[float], regulators: Iterable[str] = ("B6-G", "B8-G"),
                         scale: float = 1.,
                         qmin: Iterable[float] | None = None) -> LSGrid:
    """pypowsybl's IEEE14, the generators `regulators` all holding load bus B9 at
    1.05 pu (one voltage-control group), with reactive limits `qmax` (MVAr, one per
    regulator): ReactiveLimits freezes the group's controllers at their limits"""
    pp = pytest.importorskip("pypowsybl")
    _ls2g_tests_dir()
    from _olf_reference import reference_parameters  # pyright: ignore[reportMissingImports]  # lightsim2grid's tests dir, on sys.path at run time
    from lightsim2grid.network.from_pypowsybl import OlfLoadingParameters
    from lightsim2grid.network.from_pypowsybl import init as init_from_pypowsybl
    net = pp.network.create_ieee14()
    vn9 = float(net.get_voltage_levels().loc["VL9", "nominal_v"])
    ids = list(regulators)
    net.update_generators(id=ids, regulated_element_id=["B9-L"] * len(ids), target_v=[1.05 * vn9] * len(ids))
    qmin = [-q for q in qmax] if qmin is None else list(qmin)
    net.update_generators(id=ids, min_q=qmin, max_q=list(qmax))
    if scale != 1.:
        loads = net.get_loads()
        net.update_loads(id=loads.index, p0=loads["p0"] * scale, q0=loads["q0"] * scale)
    params = reference_parameters(
        provider={"slackBusSelectionMode": "NAME",
                  "slackBusesIds": net.get_generators().loc["B1-G", "bus_id"],
                  "newtonRaphsonConvEpsPerEq": "1e-12", "maxNewtonRaphsonIterations": "50"},
        distributed_slack=True, use_reactive_limits=True, read_slack_bus=False)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        grid = init_from_pypowsybl(net, gen_slack_id="B1-G", sort_index=False, buses_for_sub=False,
                                   olf_rules=OlfLoadingParameters(reactive_limits=True),  # pyright: ignore[reportArgumentType]  # bool by its default
                                   olf_parameters=params)
    grid.change_algorithm(OUTER)
    return grid


# --------------------------------------------------------------------------------------
# PhaseControl: a phase shifter regulating its active power (its shift a Newton unknown,
# then rounded to the closest tap), or limiting its current (one tap at a time); its pi
# block patched by value at every Newton iteration (BranchControl)
# --------------------------------------------------------------------------------------
def _pst_module() -> Any:
    pytest.importorskip("pypowsybl")
    _ls2g_tests_dir()
    import test_phase_control as P  # pyright: ignore[reportMissingImports]  # lightsim2grid's tests dir, on sys.path at run time
    return P


def _pst_grid(mode: str, target: float, load_scale: float = 1., line_off: int | None = None,
              pst_off: bool = False,
              regulating: bool = True) -> LSGrid:
    """lightsim2grid's PhaseControl test grid (IEEE 14, a phase tap changer on T5-6-1, -10 ..
    10 degrees) with its default loops and PhaseControl"""
    P = _pst_module()
    from lightsim2grid.algorithm import DistributedSlack, PhaseControl
    grid = P._grid(P._net(mode, target, regulating=regulating))
    # olf_outer_loops runs DistributedSlack without a participant (#269): a shifter moving the
    # losses by more than its threshold would fail the solve, and this grid is about the shifter
    loops = list(grid.get_outer_loops())
    grid.clear_outer_loops()
    for lp in loops:
        if isinstance(lp, DistributedSlack):
            lp = DistributedSlack(slack_bus_p_max_mismatch_mw=lp.slack_bus_p_max_mismatch_mw,
                                  fail_on_residue=lp.fail_on_residue, p_residue_eps_mw=lp.p_residue_eps_mw,
                                  moved_fraction=lp.moved_fraction)
        grid.add_outer_loop(lp)
    grid.add_outer_loop(PhaseControl())
    grid.change_algorithm(OUTER)
    if load_scale != 1.:
        for load_id, p in enumerate(np.asarray(grid.get_load_target_p())):
            grid.change_p_load(load_id, float(p) * load_scale)
    if line_off is not None:
        grid.deactivate_powerline(line_off)
    if pst_off:
        grid.deactivate_trafo(_pst_id(grid))
    return grid


def _pst_id(grid: LSGrid) -> int:
    return next(i for i, t in enumerate(grid.get_trafos()) if t.name == _pst_module().PST)


def _pst_flow() -> tuple[float, float]:
    """the shifter's flow and current with no control (MW, kA)"""
    grid = _pst_grid("ACTIVE_POWER_CONTROL", 0., regulating=False)
    assert grid.ac_pf(np.full(grid.total_bus(), 1. + 0j), MAX_IT, 1e-10).size > 0
    t = grid.get_trafos()[_pst_id(grid)]
    return t.res_p1_mw, t.res_a1_ka * 1000.


# --------------------------------------------------------------------------------------
# TransformerVoltageControl: a ratio tap changer regulating a bus' voltage (its ratio a
# Newton unknown, then rounded), the low voltage generators frozen meanwhile; lightsim2grid's
# own test grid (IEEE 14, a tap changer on a transformer, 0.9 .. 1.1 in 21 steps)
# --------------------------------------------------------------------------------------
def _tvc_grid(trafo: str, target_kv: float, deadband_kv: float, reactive_limits: bool = False,
              line_off: int | None = None, trafo_off: bool = False, load_scale: float = 1.,
              **loop_kw: Any) -> LSGrid:
    pytest.importorskip("pypowsybl")
    _ls2g_tests_dir()
    import test_transformer_voltage_control as T  # pyright: ignore[reportMissingImports]  # lightsim2grid's tests dir, on sys.path at run time
    from lightsim2grid.algorithm import ReactiveLimits, TransformerVoltageControl
    grid = T._grid(T._net(trafo, target_kv, deadband_kv), reactive_limits=reactive_limits)
    grid.clear_outer_loops()
    if reactive_limits:
        grid.add_outer_loop(ReactiveLimits())
    grid.add_outer_loop(TransformerVoltageControl(**loop_kw))
    grid.change_algorithm(OUTER)
    if load_scale != 1.:
        for load_id, p in enumerate(np.asarray(grid.get_load_target_p())):
            grid.change_p_load(load_id, float(p) * load_scale)
    if line_off is not None:
        grid.deactivate_powerline(line_off)
    if trafo_off:
        grid.deactivate_trafo(next(i for i, t in enumerate(grid.get_trafos()) if t.name == trafo))
    return grid


# --------------------------------------------------------------------------------------
# ShuntVoltageControl: the regulating shunts of a bus one susceptance, a Newton unknown in the
# first solve, then dispatched to sections (largest shunt first); lightsim2grid's own test grid
# (IEEE 14, two linear shunts on a bus, 10 x 0.02 S and 4 x 0.05 S)
# --------------------------------------------------------------------------------------
def _shunt_grid(bus: str, target_kv: float, sections: tuple[int, int] = (3, 1),
                with_trafo_control: bool = False,
                line_off: int | None = None, load_scale: float = 1.) -> LSGrid:
    pytest.importorskip("pypowsybl")
    _ls2g_tests_dir()
    import test_shunt_voltage_control as S  # pyright: ignore[reportMissingImports]  # lightsim2grid's tests dir, on sys.path at run time
    from lightsim2grid.algorithm import ShuntVoltageControl, TransformerVoltageControl
    grid = S._grid(S._net(bus, target_kv, sections, with_trafo_control))
    grid.clear_outer_loops()
    if with_trafo_control:
        grid.add_outer_loop(TransformerVoltageControl())
    grid.add_outer_loop(ShuntVoltageControl())
    grid.change_algorithm(OUTER)
    if load_scale != 1.:
        for load_id, p in enumerate(np.asarray(grid.get_load_target_p())):
            grid.change_p_load(load_id, float(p) * load_scale)
    if line_off is not None:
        grid.deactivate_powerline(line_off)
    return grid


# --------------------------------------------------------------------------------------
# NROuterDist_*: the same loops around a distributed-slack Newton -- its slack_absorbed
# unknown shared on the participants by weights each solve sets, the DistributedSlack loop
# only capping the units that sharing pushes past a limit (parked: weight 0)
# --------------------------------------------------------------------------------------
DIST: str = "NROuterDist_KLU"


CAPPED_GEN, CAPPED_MAX_P = 1, 1.   # case14's generator 1 (bus 2, 0 MW): its share is more


def _case14_dist(capped: bool = True, only_ds: bool = False, fail_on_residue: bool = True,
                 max_p: Iterable[float] | None = None, **kwargs: Any) -> LSGrid:
    """lightsim2grid's test_outer_dist_batch grid: _case14 with one unit that has little room
    above its target, solved by NROuterDist_KLU; `only_ds`: DistributedSlack its only loop;
    `max_p`: the generators'"""
    grid = _case14(algo=DIST, **kwargs)
    nb_gen = len(grid.get_generators())
    p_max = np.full(nb_gen, 300.) if max_p is None else np.asarray(max_p, dtype=float).copy()
    if capped:
        p_max[CAPPED_GEN] = CAPPED_MAX_P
    grid.set_gen_p_limits(np.zeros(nb_gen), p_max)
    if only_ds or not fail_on_residue:
        from lightsim2grid.algorithm import DistributedSlack
        grid.clear_outer_loops()
        grid.add_outer_loop(DistributedSlack(fail_on_residue=fail_on_residue))
    return grid


def _solved(grid: LSGrid) -> LSGrid:
    assert grid.ac_pf(np.full(grid.total_bus(), 1.04 + 0j), MAX_IT, TOL_MVA).size > 0
    return grid
