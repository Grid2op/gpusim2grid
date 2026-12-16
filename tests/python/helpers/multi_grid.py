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


def _solved(net: Network) -> LSGrid:
    from lightsim2grid.network import init_from_pypowsybl

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = init_from_pypowsybl(net)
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


#: the variants of IEEE 14, in series order (the first is the network as pypowsybl builds it)
IEEE14_VARIANTS: dict[str, list[Callable[[Network], None]]] = {
    "base": [],
    "loads_up": [_scale_loads(1.05)],
    "line_out": [_line_out("L1-5-1")],
    "bus_split": [_split_vl4],
    "gen_off": [_gen_off("B3-G")],
    "loads_down_gen_v": [_scale_loads(0.9), _gen_v("B2-G", 1.01)],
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
