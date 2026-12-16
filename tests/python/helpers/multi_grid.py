"""Series of related snapshots of one network, for the multi-grid tests.

``ieee14_series()`` builds pypowsybl's IEEE 14 and a few variants of it, the kind of differences
between the snapshots of one day: loads scaled, a line out, a bus split, a generator off, a voltage
set-point moved. Each is loaded with lightsim2grid's ``init_from_pypowsybl`` and solved, so every
snapshot is a solved ``LSGrid`` with its own numbering.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from gpusim2grid._typing import LSGrid

if TYPE_CHECKING:
    from pypowsybl.network.impl.network import Network

#: Newton budget / tolerance of the snapshots' own N solves (inputs, not comparison bounds)
SNAPSHOT_MAX_ITER = 30
SNAPSHOT_TOL = 1e-10


@dataclass(frozen=True)
class Snapshot:
    """One solved snapshot and what differs from the first one."""

    name: str
    grid: LSGrid


def _solved(net: Network, grid_edits: list[Callable[[LSGrid], None]] | None = None,
            algo: str | None = None) -> LSGrid:
    from lightsim2grid.network import init_from_pypowsybl

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = init_from_pypowsybl(net)
    for edit in grid_edits or []:
        edit(grid)
    if algo is not None:
        grid.change_algorithm(algo)
    v0 = np.full(grid.total_bus(), 1.04, dtype=complex)
    v = grid.ac_pf(v0, SNAPSHOT_MAX_ITER, SNAPSHOT_TOL)
    if v.shape[0] == 0:
        raise RuntimeError("a snapshot of the test series did not converge")
    return grid


def _scale_loads(factor: float) -> Callable[[Network], None]:
    def edit(net: Network) -> None:
        loads = net.get_loads()
        net.update_loads(id=loads.index, p0=loads.p0 * factor, q0=loads.q0 * factor)

    return edit


def _line_out(line_id: str) -> Callable[[Network], None]:
    def edit(net: Network) -> None:
        net.update_lines(id=line_id, connected1=False, connected2=False)

    return edit


def _split_vl4(net: Network) -> None:
    """A second bus in VL4 carrying the end of L2-4-1 and VL4's load (a bus split)."""
    net.create_buses(id="B4b", voltage_level_id="VL4")
    net.update_lines(id="L2-4-1", bus_breaker_bus2_id="B4b")
    loads = net.get_loads()
    net.update_loads(id=loads.index[loads.voltage_level_id == "VL4"][0], bus_breaker_bus_id="B4b")


def _gen_off(gen_id: str) -> Callable[[Network], None]:
    def edit(net: Network) -> None:
        net.update_generators(id=gen_id, connected=False)

    return edit


def _gen_v(gen_id: str, factor: float) -> Callable[[Network], None]:
    def edit(net: Network) -> None:
        gens = net.get_generators()
        net.update_generators(id=gen_id, target_v=gens.loc[gen_id, "target_v"] * factor)

    return edit


def _regulate_remotely(gen_names: list[str], vl: str) -> Callable[[LSGrid], None]:
    """The generators ``gen_names`` regulate the first bus of voltage level ``vl`` at the
    first one's set-point: a VoltageControl group, its controllers these generators."""

    def edit(grid: LSGrid) -> None:
        bus = list(grid.get_substation_names()).index(vl)   # local bus 0: grid bus id = substation id
        gens = {g.name: g for g in grid.get_generators()}
        target = gens[gen_names[0]].target_vm_pu
        for name in gen_names:
            grid.set_gen_regulated_bus(gens[name].id, bus)
            grid.change_v_gen(gens[name].id, target)

    return edit


def _tight_q(limit: float) -> Callable[[Network], None]:
    """Every generator within +-``limit`` MVAr: ReactiveLimits switches buses PQ."""
    def edit(net: Network) -> None:
        gens = net.get_generators()
        n = len(gens)
        net.update_generators(id=list(gens.index), min_q=[-limit] * n, max_q=[limit] * n)

    return edit


#: the variants of IEEE 14, in series order (the first is the network as pypowsybl builds it)
IEEE14_VARIANTS: dict[str, list[Callable[[Network], None]]] = {
    "base": [],
    "loads_up": [_scale_loads(1.05)],
    "line_out": [_line_out("L1-5-1")],
    "bus_split": [_split_vl4],
    "gen_off": [_gen_off("B3-G")],
    "loads_down_gen_v": [_scale_loads(0.9), _gen_v("B2-G", 1.01)],
}

#: the voltage-control variants: (edits of the network, edits of the lightsim2grid grid). A group
#: of one remote regulator, the same group with a second controller, and none.
IEEE14_VC_VARIANTS: dict[str, tuple[list[Callable[[Network], None]], list[Callable[[LSGrid], None]]]] = {
    "remote": ([], [_regulate_remotely(["B8-G"], "VL7")]),
    "remote_pair": ([], [_regulate_remotely(["B8-G", "B6-G"], "VL7")]),
    "no_group": ([_scale_loads(1.02)], []),
    "remote_gen_off": ([_gen_off("B3-G")], [_regulate_remotely(["B8-G"], "VL7")]),
}


def ieee14_series(names: list[str] | None = None) -> list[Snapshot]:
    """The IEEE 14 variants ``names`` (default: all, in ``IEEE14_VARIANTS`` order), solved."""
    # its defining module: pypowsybl.network does not re-export it for type checkers
    from pypowsybl.network.impl.network_creation_util import create_ieee14

    out: list[Snapshot] = []
    for name in names if names is not None else list(IEEE14_VARIANTS):
        net = create_ieee14()
        for edit in IEEE14_VARIANTS[name]:
            edit(net)
        out.append(Snapshot(name, _solved(net)))
    return out


def ieee14_vc_series(algo: str | None = None) -> list[Snapshot]:
    """The ``IEEE14_VC_VARIANTS``, solved with lightsim2grid's ``algo`` (None: its default)."""
    from pypowsybl.network.impl.network_creation_util import create_ieee14

    out: list[Snapshot] = []
    for name, (net_edits, grid_edits) in IEEE14_VC_VARIANTS.items():
        net = create_ieee14()
        for edit in net_edits:
            edit(net)
        out.append(Snapshot(name, _solved(net, grid_edits, algo)))
    return out


#: the outer-loop variants: the topology variants with reactive limits the loops hit
IEEE14_OUTER_VARIANTS: list[str] = ["base", "loads_up", "line_out", "bus_split", "gen_off"]
OUTER_Q_LIMIT_MVAR: float = 15.


def ieee14_outer_series(algo: str = "NROuter_KLU") -> list[Snapshot]:
    """``IEEE14_OUTER_VARIANTS`` with every generator within +-``OUTER_Q_LIMIT_MVAR``, solved by
    lightsim2grid's outer loops ``algo``: ReactiveLimits acts in the "n" solves and contingencies."""
    from pypowsybl.network.impl.network_creation_util import create_ieee14

    out: list[Snapshot] = []
    for name in IEEE14_OUTER_VARIANTS:
        net = create_ieee14()
        for edit in [*IEEE14_VARIANTS[name], _tight_q(OUTER_Q_LIMIT_MVAR)]:
            edit(net)
        out.append(Snapshot(name, _solved(net, None, algo)))
    return out


#: the standby automaton's (low, high) thresholds of the held-controller series, in pu
STANDBY_THRESHOLDS: list[tuple[float, float]] = [(0.90, 1.20), (1.03, 1.20), (0.90, 1.00), (1.10, 1.20)]


def ieee14_standby_svc_series() -> list[Snapshot]:
    """pypowsybl's IEEE14 with a standby SVC on B9 (``outer_model_cpu._ieee14_standby_svc``), one
    snapshot per ``STANDBY_THRESHOLDS``, solved by its outer loops: VoltageMonitoring keeps the SVC
    a held controller of its group (at Q = 0) until its thresholds switch it on."""
    from tests.python.helpers.outer_model_cpu import _ieee14_standby_svc

    out: list[Snapshot] = []
    for low, high in STANDBY_THRESHOLDS:
        grid = _ieee14_standby_svc(low, high)
        if grid.ac_pf(np.full(grid.total_bus(), 1.0 + 0j), SNAPSHOT_MAX_ITER, SNAPSHOT_TOL).size == 0:
            raise RuntimeError("a snapshot of the standby-SVC series did not converge")
        out.append(Snapshot(f"standby_{low}_{high}", grid))
    return out


def n1_contingencies(grid: LSGrid) -> list[list[int]]:
    """Every connected branch of ``grid`` alone, in its branch ids (lines then trafos)."""
    lines = [i for i, el in enumerate(grid.get_lines()) if el.connected_global]
    n_lines = len(grid.get_lines())
    trafos = [n_lines + i for i, el in enumerate(grid.get_trafos()) if el.connected_global]
    return [[b] for b in lines + trafos]
