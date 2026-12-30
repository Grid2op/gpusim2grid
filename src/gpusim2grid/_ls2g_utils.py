# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Helpers bridging lightsim2grid ``GridModel`` / ``LSGrid`` objects to the
plain arrays the gpusim2grid GPU solvers consume.

lightsim2grid owns the physics model and the base-case (N) power flow on the
CPU.  These helpers extract — *without re-parsing pandapower or recomputing
admittances* — the Ybus (CSR), Sbus, pv/pq/slack partition, the converged
voltage, and the π-model branch admittances that gpusim2grid needs.

This is the Python-side extraction path.  It works against any installed
lightsim2grid and keeps gpusim2grid usable on the already-compiled extension
without a C++ rebuild.  A future zero-copy C++ bridge (reaching directly into
the solved ``LSGrid`` object) can replace it transparently behind the same
``from_lightsim2grid`` constructors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypedDict, cast

import numpy as np

from ._typing import ArrayLike, BoolArray, ComplexArray, FloatArray, IntArray, LSGrid, NDArray

if TYPE_CHECKING:
    from pandapower.auxiliary import pandapowerNet
    from scipy.sparse import csc_matrix, csr_matrix

    from .enums import PrecisionLike


def _spmm(a: csr_matrix, b: NDArray[Any]) -> NDArray[Any]:
    """``a @ b``, typed (scipy ships no types: its product reads as Unknown)."""
    return cast("NDArray[Any]", a @ b)


class GridArrays(TypedDict):
    """What :func:`extract_grid_arrays` returns (lightsim2grid's own dtypes)."""

    n_bus: int
    Ybus: csc_matrix
    Sbus: NDArray[np.complex128]
    pv: NDArray[np.int32]
    pq: NDArray[np.int32]
    slack: NDArray[np.int32]
    slack_weights: NDArray[np.float64]
    v_init: NDArray[np.complex128]
    v_converged: NDArray[np.complex128]


#: ``set_branch_data``'s arguments: (branch_from, branch_to, yff_eff, yft_eff, ytf_eff,
#: ytt_eff, bus_vn_kv, sn_mva), see :func:`extract_branch_data`
BranchDataArgs = tuple[IntArray, IntArray, ComplexArray, ComplexArray, ComplexArray,
                       ComplexArray, FloatArray, float]


def _relabel_to_solver(me_to_solver: IntArray, global_ids: ArrayLike) -> IntArray:
    """Relabel grid-MODEL bus ids to AC-solver bus ids.

    ``me_to_solver`` is ``grid.id_me_to_ac_solver()``: empty means identity
    numbering, ``-1`` marks a bus the solver dropped (isolated / Kron-reduced).
    Ids outside the map (already ``-1``, or past its end) are passed through
    unchanged, exactly like ``ls2g_bridge.cpp``'s ``concat_busids_to_solver``.
    """
    ids: IntArray = np.asarray(global_ids)
    if me_to_solver.size == 0:
        return ids   # identity numbering
    out = ids.copy()
    valid = (ids >= 0) & (ids < me_to_solver.shape[0])
    out[valid] = me_to_solver[ids[valid]]
    return out


def _validate_precision(precision: PrecisionLike | None) -> None:  # pyright: ignore[reportUnusedFunction]  # used by scenario_sweep/gpu_facade.py
    """Raise ``ValueError`` if *precision* disagrees with the compiled binary.

    Precision is a compile-time choice in gpusim2grid (FP32 vs FP64).  This
    surfaces a mismatch as a clear, early error instead of silently ignoring
    the request.  ``precision=None`` accepts whatever was compiled.
    """
    if precision is None:
        return
    from . import _gpusim2grid

    name = str(precision).lower()
    if name not in ("fp32", "fp64"):
        raise ValueError(
            f"Unrecognized precision {name!r}. Expected 'fp32' or 'fp64'.")

    is_fp32 = bool(_gpusim2grid.is_fp32)
    if name == "fp32" and not is_fp32:
        raise ValueError(
            "precision='fp32' requested but the extension was compiled FP64. "
            "Rebuild with CUDA_REAL_FLOAT=1, or pass precision='fp64'.")
    if name == "fp64" and is_fp32:
        raise ValueError(
            "precision='fp64' requested but the extension was compiled FP32. "
            "Rebuild without CUDA_REAL_FLOAT, or pass precision='fp32'.")


def _ensure_solved(grid: LSGrid, v_init: NDArray[np.complex128] | None, max_iter: int,
                   tol: float) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Run a CPU AC power flow so Ybus/Sbus/V are populated and consistent.

    Returns ``(v_init, v_converged)``.  ``v_init`` is a DC warm-start;
    ``v_converged`` is the AC solution lightsim2grid produced on the CPU.
    """
    n_bus = grid.get_bus_vn_kv().shape[0]
    if v_init is None:
        v_init_dc = np.ones(n_bus, dtype=complex)
        v_init = grid.dc_pf(v_init_dc, 1, 1e-6)
    if v_init.shape[0] != n_bus:
        raise ValueError(
            f"v_init has {v_init.shape[0]} buses, grid has {n_bus}.")
    v_converged = grid.ac_pf(v_init.copy(), int(max_iter), float(tol))
    if v_converged.shape[0] == 0:
        raise RuntimeError(
            "lightsim2grid CPU AC power flow did not converge; cannot seed the "
            "GPU solver. Check the grid and solver settings.")
    return v_init, v_converged


def extract_grid_arrays(grid: LSGrid, v_init: NDArray[np.complex128] | None = None, max_iter: int = 10,
                        tol: float = 1e-8) -> GridArrays:
    """Extract the AC solver inputs gpusim2grid needs from a solved grid.

    Parameters
    ----------
    grid : lightsim2grid GridModel / LSGrid
        Already configured with a solver (e.g. KLU).
    v_init : complex ndarray, optional
        DC warm-start. Computed via ``grid.dc_pf`` when omitted.
    max_iter, tol : int, float
        Passed to the CPU ``grid.ac_pf`` reference solve.

    Returns
    -------
    dict with keys: ``n_bus``, ``Ybus`` (scipy CSR complex), ``Sbus``
    (complex128), ``pv``, ``pq``, ``slack`` (int32), ``slack_weights``
    (float64, sums to 1), ``v_init`` (DC), ``v_converged`` (AC).
    """
    v_init, v_converged = _ensure_solved(grid, v_init, max_iter, tol)

    Ybus = grid.get_Ybus_solver().copy()
    Sbus = grid.get_Sbus_solver().copy()
    pv = grid.get_pv_solver().copy()
    pq = grid.get_pq_solver().copy()
    slack = grid.get_slack_ids_solver().copy()

    n_bus: int = Ybus.shape[0]
    # the array system fixes the phasor of every slack bus: one without a share -- the angle
    # reference may be any bus, and a unit held at a bound takes none -- is an ordinary bus
    # there, PQ when the solved system has its Q equation. The angles are then those of the
    # first bus with a share, a constant away from the grid's.
    shares = np.asarray(grid.get_slack_weights_solver())[slack] > 0.
    q_row = np.asarray(grid.get_q_row_of_bus())
    if shares.any() and not shares.all() and q_row.shape[0] == n_bus:
        freed, slack = slack[~shares], slack[shares]
        is_pq = np.zeros(n_bus, dtype=bool)
        is_pq[pq] = True
        is_pq[freed] = q_row[freed] >= 0
        is_pv = ~is_pq
        is_pv[slack] = False
        pv, pq = np.flatnonzero(is_pv).astype(np.int32), np.flatnonzero(is_pq).astype(np.int32)
    slack_weights = np.zeros(n_bus, dtype=float)
    slack_weights[slack] = 1.0 / slack.shape[0]

    return {
        "n_bus": n_bus,
        "Ybus": Ybus,
        "Sbus": Sbus,
        "pv": pv,
        "pq": pq,
        "slack": slack,
        "slack_weights": slack_weights,
        "v_init": v_init,
        "v_converged": v_converged,
    }


def extract_branch_data(grid: LSGrid) -> tuple[BranchDataArgs, int, int]:
    """Effective π-model branch admittances for ``set_branch_data``.

    Branches are ordered lines-then-trafos: branch index ``c < n_lines`` is
    line ``c``; ``c >= n_lines`` is trafo ``c - n_lines``.  This matches
    lightsim2grid's ``add_all_n1()`` and gpusim2grid's branch-flow output.

    Values come straight from lightsim2grid (``get_yac_eff_*``); they are never
    recomputed — tap reference side, asymmetric shunts, etc. are error-prone.

    Returns
    -------
    (args, n_lines, n_trafos) where ``args`` is the tuple expected by
    ``set_branch_data``: (branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff,
    bus_vn_kv, sn_mva).
    """
    lines = grid.get_lines()
    trafos = grid.get_trafos()

    # branch_from/branch_to/vn_kv must all be in AC-solver bus numbering (like
    # bus_vmin_kv/bus_vmax_kv in gpu_facade.py's _extract_limits_arrays), but
    # lines.get_bus_id_side_*() and get_bus_vn_kv() both return grid-MODEL
    # numbering -- relabel via id_me_to_ac_solver() (-1 = isolated bus),
    # mirroring ls2g_bridge.cpp's concat_busids_to_solver()/relabel() exactly.
    # Left unrelabeled: branch endpoints index past V's solver-sized length
    # (IndexError in compute_branch_flows_cpu, confirmed on a real
    # ~47k-bus/7270-solver-bus grid) and/or vn_kv mismatches V in size (crash
    # in get_violations_n()) or silently pairs the wrong nominal voltage with
    # the wrong bus -- whenever the grid's model->solver bus map isn't the
    # identity (e.g. isolated buses excluded under KLU/the augmented
    # multi-slack system, or half-open lines).
    # Branch endpoints come in as arbitrary model-bus ids, so relabeling them
    # needs the forward map (model id -> solver id, or -1): id_me_to_ac_solver().
    # The inverse map id_ac_solver_to_me() (used below for vn_kv, where every
    # solver slot needs filling) doesn't help here -- it would have to be
    # inverted back into a forward map first, which is more work, not less.
    me_to_solver = np.asarray(grid.id_me_to_ac_solver())

    branch_from = _relabel_to_solver(me_to_solver, np.concatenate(
        (lines.get_bus_id_side_1(), trafos.get_bus_id_side_1())))
    branch_to = _relabel_to_solver(me_to_solver, np.concatenate(
        (lines.get_bus_id_side_2(), trafos.get_bus_id_side_2())))
    # an open end is -1: lightsim2grid keeps the bus it was on, whose voltage has nothing to do
    # with the branch any more (NaN on a row that masks that bus)
    on = np.array([(el.connected1, el.connected2) for c in (lines, trafos) for el in c],
                  dtype=bool).reshape(-1, 2)
    branch_from[~on[:, 0]] = -1
    branch_to[~on[:, 1]] = -1
    yff_eff = np.concatenate(
        (lines.get_yac_eff_11().copy(), trafos.get_yac_eff_11().copy()))
    yft_eff = np.concatenate(
        (lines.get_yac_eff_12().copy(), trafos.get_yac_eff_12().copy()))
    ytf_eff = np.concatenate(
        (lines.get_yac_eff_21().copy(), trafos.get_yac_eff_21().copy()))
    ytt_eff = np.concatenate(
        (lines.get_yac_eff_22().copy(), trafos.get_yac_eff_22().copy()))
    # Unlike branch endpoints above, every solver slot needs a vn_kv value, so
    # this is a straight gather through the inverse map (solver id -> model
    # id) instead of a scatter through the forward one.
    vn_kv_model = grid.get_bus_vn_kv().copy()
    solver_to_me = np.asarray(grid.id_ac_solver_to_me())
    # empty map: identity numbering
    vn_kv = vn_kv_model if solver_to_me.size == 0 else vn_kv_model[solver_to_me]
    sn_mva = grid.get_sn_mva()
    args: BranchDataArgs = (branch_from, branch_to, yff_eff, yft_eff, ytf_eff, ytt_eff, vn_kv, sn_mva)
    return args, len(lines), len(trafos)


@dataclass(frozen=True)
class InjectionElements:
    """Snapshot letting per-element (load_p, load_q, gen_p) become a per-bus Sbus.

    Built once by :func:`extract_injection_elements` off a solved grid and
    consumed by :func:`build_bus_injections`.  It is a *snapshot*: later
    ``grid.change_p_load(...)`` / topology changes do not propagate, matching
    the GPU session's own Ybus/Sbus snapshot semantics.
    """

    n_load: int
    n_gen: int
    n_bus: int
    sn_mva: float
    # Indices of the elements that actually contribute (status on). Disconnected
    # elements are dropped entirely, like ``TimeSeries::fill_SBus_real``.
    load_sel: IntArray
    gen_sel: IntArray
    # (n_bus, n_selected) 0/1 scipy CSR incidence: element -> its AC-solver bus.
    scatter_load: csr_matrix
    scatter_gen: csr_matrix
    # Everything the three arrays do NOT vary, in MW/MVAr, solver numbering:
    # HVDC converter stations, static gens, storages, REACTIVE_POWER-mode SVCs,
    # and the Q of non-voltage-regulating ("PQ") generators.
    const_mw: ComplexArray
    # (n_gen,) AC-solver bus id of every generator, -1 for a disconnected one
    # (deliberately, not its stale model bus id -- see set_gen_v()'s doc on
    # why a disconnected generator's column must never alias a still-connected
    # one's bus). Used by ScenarioSweepGPU.set_gen_v() / InjectionSweepGPU.set_gen_v().
    gen_bus: IntArray
    # (n_gen,) reactive setpoint (MVAr) and voltage-regulator flag of every
    # generator. A NON-regulating ("PQ") generator's target Q sits inside
    # const_mw; ScenarioSweepGPU.set_contingency_gens needs both to take a
    # disconnected generator's Q back out (a regulating one never had its Q
    # in Sbus -- it is solved for). Mirrors lightsim2grid's SbusPolicy.
    gen_target_q_mvar: FloatArray | None = None
    gen_vreg_on: BoolArray | None = None
    # (n_gen,) AC-solver bus whose magnitude each generator's gen_v set-point
    # regulates -- its regulated_bus_id, so a remote regulator's REMOTE bus --
    # -1 where it regulates none: lightsim2grid's _for_each_vm_writer skips
    # (disconnected, voltage regulation off, treated as off = pseudo-off while
    # turnedoff_gen_pv is False), taken at the base case. The session decides
    # what the set-point drives there: |V| of a Vm-fixed bus, or the v_set of
    # the VoltageControl group regulating that bus. The only mapping
    # set_gen_v() / conflicting_gen_v_rows() / BatchPowerFlow's gen_v may use:
    # gen_bus would let a non-regulating generator's stale target_vm (often
    # 0.0 in real snapshots) clobber, or conflict with, a co-located regulating
    # generator's set-point.
    gen_v_bus: IntArray | None = None
    # (n_load,) AC-solver bus id of every load (-1 for a disconnected one) and
    # the base-case per-element values the snapshot was taken at (MW / MVAr):
    # what gpusim2grid.differentiable.BatchPowerFlow needs to build its own
    # device-side element->bus map and to fill a ``None`` input with the
    # grid's own values. Feeding these bases back through
    # :func:`build_bus_injections` reproduces the base-case Sbus.
    load_bus: IntArray | None = None
    load_p_base: FloatArray | None = None
    load_q_base: FloatArray | None = None
    gen_p_base: FloatArray | None = None


def extract_injection_elements(grid: LSGrid, n_bus: int) -> InjectionElements:
    """Snapshot the load/generator -> solver-bus wiring of a *solved* grid.

    Reproduces the accumulation ``LSGrid::fillSbus_me`` performs -- loads
    subtract ``P + jQ``, generators add ``P`` -- but only for the loads and
    generators, keeping every other contributor in a constant term derived from
    the grid's own ``get_Sbus_solver()``.  Feeding the grid's own base values
    back through :func:`build_bus_injections` therefore reproduces the base-case
    Sbus exactly.

    Parameters
    ----------
    grid : lightsim2grid GridModel / LSGrid, already AC-solved.
    n_bus : int — the AC-solver bus count (``session.n_bus``).

    Raises
    ------
    ValueError
        If the grid has no computed results, if its solver Sbus does not have
        ``n_bus`` entries, or if a *connected* load/generator sits on a bus the
        solver dropped (lightsim2grid throws in the same situation).
    """
    from scipy.sparse import csr_matrix

    loads = grid.get_loads()
    gens = grid.get_generators()
    n_load = len(loads)
    n_gen = len(gens)

    sbus_base = np.asarray(grid.get_Sbus_solver(), dtype=np.complex128)
    if sbus_base.shape[0] != n_bus:
        raise ValueError(
            f"grid.get_Sbus_solver() has {sbus_base.shape[0]} entries but the "
            f"solver has {n_bus} buses.")

    me_to_solver = np.asarray(grid.id_me_to_ac_solver())
    load_status = np.asarray(grid.get_loads_status(), dtype=bool)
    gen_status = np.asarray(grid.get_gen_status(), dtype=bool)
    load_bus = _relabel_to_solver(me_to_solver, np.asarray(loads.get_bus_id()))
    gen_bus = _relabel_to_solver(me_to_solver, np.asarray(gens.get_bus_id()))

    def _check_alive(name: str, status: BoolArray, bus: IntArray) -> None:
        bad = np.flatnonzero(status & ((bus < 0) | (bus >= n_bus)))
        if bad.size:
            raise ValueError(
                f"{name} {bad[:10].tolist()} are connected but sit on a bus the "
                f"AC solver dropped (isolated / Kron-reduced). lightsim2grid "
                f"raises here too -- reconnect them or deactivate them.")

    _check_alive("loads", load_status, load_bus)
    _check_alive("generators", gen_status, gen_bus)

    load_sel = np.flatnonzero(load_status)
    gen_sel = np.flatnonzero(gen_status)

    # Loads are a pure-PQ container, so lightsim2grid's *results* are literally
    # the targets it stamped into Sbus (OneSideContainer_PQ::set_osc_pq_res_p /
    # _res_q), which gives us both P and Q vectorized in one call. Generators
    # are NOT symmetric here: GeneratorContainer::set_p_slack folds the absorbed
    # slack mismatch into a slack gen's res_p, so gen base P must come from the
    # targets instead.
    if n_load and not loads[0].has_res:
        raise ValueError(
            "grid has no computed results: call grid.ac_pf(...) before building "
            "an element-level injection sweep.")
    load_res = grid.get_loads_res_full()
    load_p_base = np.asarray(load_res[0], dtype=np.float64)
    load_q_base = np.asarray(load_res[1], dtype=np.float64)
    gen_p_base = np.asarray(grid.get_gen_target_p(), dtype=np.float64)

    def _scatter(bus: IntArray, sel: IntArray) -> csr_matrix:
        return csr_matrix(
            (np.ones(sel.size), (bus[sel], np.arange(sel.size))),
            shape=(n_bus, sel.size))

    scatter_load = _scatter(load_bus, load_sel)
    scatter_gen = _scatter(gen_bus, gen_sel)

    const_mw = sbus_base * float(grid.get_sn_mva())
    const_mw -= _spmm(scatter_gen, gen_p_base[gen_sel])
    const_mw += _spmm(scatter_load, load_p_base[load_sel]
                      + 1j * load_q_base[load_sel])

    gen_bus_out = np.where(gen_status, gen_bus, -1)
    gen_target_q = np.array([float(g.target_q_mvar) for g in gens], dtype=np.float64)
    gen_vreg_on = np.array([bool(g.voltage_regulator_on) for g in gens], dtype=bool)
    # GeneratorContainer::_treated_as_off: (!turnedoff_gen_pv) && is_pseudo_off
    # (whatever its part in the slack, lightsim2grid 1.4.0)
    pseudo_off = np.array([abs(g.target_p_mw) < _TOL_EQUAL_FLOAT for g in gens], dtype=bool)
    treated_off = pseudo_off & (not bool(grid.get_turnedoff_gen_pv()))
    # the bus a set-point regulates is the generator's REGULATED bus, not its
    # own (lightsim2grid's _for_each_vm_writer: a remote regulator writes the
    # bus it regulates) -- keying it on the own bus silently dropped every
    # remote regulator's set-point
    reg_bus = _relabel_to_solver(
        me_to_solver, np.array([int(g.regulated_bus_id) for g in gens], dtype=np.int64))
    reg_bus = np.where((reg_bus >= 0) & (reg_bus < n_bus), reg_bus, -1)
    gen_v_bus = np.where(gen_status & gen_vreg_on & ~treated_off, reg_bus, -1)

    load_bus_out = np.where(load_status, load_bus, -1)

    return InjectionElements(
        n_load=n_load, n_gen=n_gen, n_bus=int(n_bus),
        sn_mva=float(grid.get_sn_mva()),
        load_sel=load_sel, gen_sel=gen_sel,
        scatter_load=scatter_load, scatter_gen=scatter_gen,
        const_mw=const_mw, gen_bus=gen_bus_out,
        gen_target_q_mvar=gen_target_q, gen_vreg_on=gen_vreg_on,
        gen_v_bus=gen_v_bus,
        load_bus=load_bus_out,
        load_p_base=load_p_base, load_q_base=load_q_base, gen_p_base=gen_p_base)


GEN_V_CONFLICT_TOL: float = 1e-8
# lightsim2grid's BaseConstants::_tol_equal_float (pseudo-off test)
_TOL_EQUAL_FLOAT: float = 1e-7


def gen_v_driven_columns(gen_bus: ArrayLike, is_vm_fixed_bus: ArrayLike,
                         vc_group_of_bus: ArrayLike | None = None) -> BoolArray:
    """``(n_gen,)`` bool: the ``gen_v`` columns a session drives -- a
    generator regulating (``gen_bus`` = ``InjectionElements.gen_v_bus``) a
    Vm-fixed bus, or a bus a VoltageControl group regulates."""
    bus = np.asarray(gen_bus, dtype=np.int64)
    fixed = np.asarray(is_vm_fixed_bus, dtype=bool)
    ok = (bus >= 0) & (bus < fixed.shape[0])
    safe = np.where(ok, bus, 0)
    driven = ok & fixed[safe]
    if vc_group_of_bus is not None and np.size(vc_group_of_bus):
        grp = np.asarray(vc_group_of_bus, dtype=np.int64)
        driven |= ok & (grp[safe] >= 0)
    return driven


def conflicting_gen_v_rows(gen_v: ArrayLike, gen_bus: ArrayLike, is_vm_fixed_bus: ArrayLike,
                           gen_off: ArrayLike | None = None,
                           tol: float = GEN_V_CONFLICT_TOL, vc_group_of_bus: ArrayLike | None = None,
                           vc_pinned_v_set: ArrayLike | None = None) -> BoolArray:
    """Rows of a ``(n_rows, n_gen)`` ``gen_v`` matrix that ask one bus for two
    different voltage magnitudes.

    ``gen_bus`` must be ``InjectionElements.gen_v_bus`` (the bus each
    generator regulates, -1 for none), not ``gen_bus``. Only the entries a
    session would actually apply count (:func:`gen_v_driven_columns`: the
    regulated bus is Vm-fixed, or regulated by a VoltageControl group per
    ``vc_group_of_bus``), not taken out by ``gen_off[row, g]``, with a
    non-NaN value. Two such generators regulating the same bus with
    set-points further apart than ``tol`` (per-unit) make the row infeasible
    -- |V| at a bus is unique -- so the callers report it as NOT SIMULATED
    instead of letting the last column silently win (lightsim2grid's own
    ``set_vm`` behaviour). ``vc_pinned_v_set`` (``(n_groups,)``, NaN for a
    group whose v_set is free) is the set-point a group keeps because one of
    its members has no gen_v column (an SVC, an hvdc converter station): a
    generator asking that bus for anything else conflicts with it too
    (lightsim2grid's ``_row_gen_v_conflicts``).

    Returns a ``(n_rows,)`` bool array, True where the row conflicts.
    """
    gen_v_arr = np.asarray(gen_v, dtype=np.float64)
    gen_bus_arr = np.asarray(gen_bus, dtype=np.int64)
    n_rows, _ = gen_v_arr.shape
    out = np.zeros(n_rows, dtype=bool)
    cols = np.flatnonzero(gen_v_driven_columns(gen_bus_arr, is_vm_fixed_bus, vc_group_of_bus))
    if cols.size == 0:
        return out
    bus = gen_bus_arr[cols]
    vals = gen_v_arr[:, cols]
    active = np.isfinite(vals)
    if gen_off is not None:
        active &= ~np.asarray(gen_off, dtype=bool)[:, cols]

    # a set-point the batch cannot move, per regulated bus
    pinned: dict[int, float] = {}
    if vc_pinned_v_set is not None and vc_group_of_bus is not None:
        grp = np.asarray(vc_group_of_bus, dtype=np.int64)
        vset = np.asarray(vc_pinned_v_set, dtype=np.float64)
        for b in np.unique(bus):
            g = grp[b]
            if g >= 0 and np.isfinite(vset[g]):
                pinned[int(b)] = float(vset[g])

    for b in np.unique(bus):
        sel = bus == b
        if sel.sum() < 2 and int(b) not in pinned:
            continue
        v = np.where(active[:, sel], vals[:, sel], np.nan)
        with np.errstate(invalid="ignore"):
            hi = np.nanmax(v, axis=1)
            lo = np.nanmin(v, axis=1)
        if int(b) in pinned:
            ref = pinned[int(b)]
            hi = np.fmax(hi, ref)
            lo = np.fmin(lo, ref)
        out |= np.nan_to_num(hi - lo, nan=0.0) > tol
    return out


def build_bus_injections(elements: InjectionElements, load_p: ArrayLike, load_q: ArrayLike,
                         gen_p: ArrayLike, gen_off: ArrayLike | None = None,
                         load_off: ArrayLike | None = None) -> tuple[FloatArray, FloatArray]:
    """Assemble per-bus (p_mw, q_mvar) from per-element injection matrices.

    Parameters
    ----------
    elements : InjectionElements — from :func:`extract_injection_elements`.
    load_p, load_q : (n_steps, n_load) float arrays, MW / MVAr.
    gen_p : (n_steps, n_gen) float array, MW.
    gen_off : (n_steps, n_gen) bool array, optional
        ``True`` takes that generator out of that step's injection: its active
        power ``gen_p[step, g]`` leaves Sbus and, for a NON voltage-regulating
        generator, its reactive setpoint (``elements.gen_target_q_mvar``,
        which lives inside ``const_mw``) too. A regulating generator never had
        its Q in Sbus (it is solved for), so nothing else is subtracted for it
        -- dropping its voltage pinning is the solver's job
        (``ScenarioSweepGPU.set_contingency_gens``). Mirrors lightsim2grid's
        ``SbusPolicy::Vary`` generator-contingency correction.
    load_off : (n_steps, n_load) bool array, optional
        ``True`` takes that load out of that step's injection: its active and
        reactive power leave Sbus (lightsim2grid's ``set_contingency_loads``).

    Returns
    -------
    (p_mw, q_mvar), each ``(n_steps, n_bus)`` float64 in AC-solver bus
    numbering — the arrays ``set_injections`` expects.
    """
    def _check(mat: ArrayLike, name: str, n_expected_cols: int) -> FloatArray:
        arr = np.asarray(mat, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(
                f"'{name}' must be 2-D (n_steps, n_elements), got shape "
                f"{arr.shape}.")
        if arr.shape[1] != n_expected_cols:
            raise ValueError(
                f"'{name}' has {arr.shape[1]} columns while the grid counts "
                f"{n_expected_cols} such elements.")
        return arr

    load_p_arr = _check(load_p, "load_p", elements.n_load)
    load_q_arr = _check(load_q, "load_q", elements.n_load)
    gen_p_arr = _check(gen_p, "gen_p", elements.n_gen)

    n_steps = gen_p_arr.shape[0]
    if n_steps == 0:
        raise ValueError("injection matrices must have at least one row (step).")
    for mat, name in ((load_p_arr, "load_p"), (load_q_arr, "load_q")):
        if mat.shape[0] != n_steps:
            raise ValueError(
                f"'{name}' has {mat.shape[0]} rows (time steps) while 'gen_p' "
                f"has {n_steps}. All injection matrices must share the same "
                f"number of rows.")

    if load_off is not None:
        load_off_arr = np.asarray(load_off, dtype=bool)
        if load_off_arr.shape != load_p_arr.shape:
            raise ValueError(
                f"'load_off' has shape {load_off_arr.shape} while 'load_p' has "
                f"{load_p_arr.shape}; both are (n_steps, n_load).")
        load_p_arr = np.where(load_off_arr, 0.0, load_p_arr)
        load_q_arr = np.where(load_off_arr, 0.0, load_q_arr)

    q_off: FloatArray | None = None
    if gen_off is not None:
        gen_off_arr = np.asarray(gen_off, dtype=bool)
        if gen_off_arr.shape != gen_p_arr.shape:
            raise ValueError(
                f"'gen_off' has shape {gen_off_arr.shape} while 'gen_p' has "
                f"{gen_p_arr.shape}; both are (n_steps, n_gen).")
        if elements.gen_target_q_mvar is None or elements.gen_vreg_on is None:
            raise ValueError(
                "this InjectionElements snapshot carries no generator reactive "
                "setpoints; rebuild it with extract_injection_elements().")
        # Same operands as lightsim2grid: take back exactly what the generator
        # pass adds (P), plus the target Q of a non-regulating generator.
        gen_p_arr = np.where(gen_off_arr, 0.0, gen_p_arr)
        q_off = np.where(gen_off_arr & ~elements.gen_vreg_on[None, :],
                         elements.gen_target_q_mvar[None, :], 0.0)

    sbus_mw = np.empty((n_steps, elements.n_bus), dtype=np.complex128)
    sbus_mw[:] = elements.const_mw
    if elements.gen_sel.size:
        sbus_mw += _spmm(elements.scatter_gen, gen_p_arr[:, elements.gen_sel].T).T
        if q_off is not None:
            sbus_mw -= 1j * _spmm(elements.scatter_gen, q_off[:, elements.gen_sel].T).T
    if elements.load_sel.size:
        load_s = (load_p_arr[:, elements.load_sel]
                  + 1j * load_q_arr[:, elements.load_sel])
        sbus_mw -= _spmm(elements.scatter_load, load_s.T).T

    return (np.ascontiguousarray(sbus_mw.real),
            np.ascontiguousarray(sbus_mw.imag))


def grid_from_pandapower(net: pandapowerNet, solver_type: str = "NR_KLU") -> LSGrid:
    """Convert a pandapower network to a configured lightsim2grid grid.

    ``solver_type`` is a registered algorithm name (see the grid's
    ``available_solver_names()``), e.g. ``"NR_KLU"`` or ``"NR_SparseLU"``.
    """
    try:
        # lightsim2grid's Python converter is untyped (its pandapower argument and its result)
        from lightsim2grid.network import (
            init_from_pandapower,  # pyright: ignore[reportUnknownVariableType]
        )
    except ImportError:
        # Older lightsim2grid keeps the converter under .gridmodel.
        from lightsim2grid.gridmodel import (
            init_from_pandapower,  # pyright: ignore[reportUnknownVariableType]
        )

    grid = cast("LSGrid", init_from_pandapower(net))
    try:
        grid.change_algorithm(solver_type)
    except (AttributeError, RuntimeError):
        # Older lightsim2grid: select via SolverType enum on change_solver.
        from lightsim2grid.solver import SolverType

        grid.change_solver(getattr(SolverType, solver_type.replace("NR_", "")))
    return grid
