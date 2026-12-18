# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
multi_grid_day.py -- the N-1 of a day of snapshots in one GPU batch.

A "day" of IEEE 14 snapshots (pypowsybl's network): the loads follow a daily profile, and in the
evening one line is out for maintenance, so that hour's topology differs. Each snapshot is solved
by lightsim2grid, then ``MultiGridContingencyAnalysisGPU`` runs every snapshot's N-1 in one batch:
one Jacobian pattern (the union of the snapshots'), each row on its own snapshot's data and
warm-started from its own N state, the rows of every snapshot sharing the same slots.

Every row is its own snapshot's ``ContingencyAnalysisGPU`` row: the script runs those analyses
one by one and compares (statuses, Newton iterations, voltages).

Run (needs pypowsybl):
    python examples/multi_grid_day.py
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np

from gpusim2grid import ContingencyAnalysisGPU, MultiGridContingencyAnalysisGPU

if TYPE_CHECKING:
    from gpusim2grid._typing import LSGrid

#: the load profile of the day, one factor per snapshot (every 3 hours)
PROFILE: list[float] = [0.80, 0.75, 0.85, 1.00, 1.05, 1.00, 1.10, 0.95]
#: the snapshot with line L1-5-1 out for maintenance
LINE_OUT_AT: int = 6
#: Newton budget of a row and its convergence (pu): what both analyses take
NB_ITER: int = 20
TOL: float = 1e-8


def snapshot(load_factor: float, line_out: bool) -> LSGrid:
    """One solved snapshot: IEEE 14 with its loads scaled, optionally a line out."""
    from lightsim2grid.network import init_from_pypowsybl
    from pypowsybl.network.impl.network_creation_util import create_ieee14

    net = create_ieee14()
    loads = net.get_loads()
    net.update_loads(id=loads.index, p0=loads.p0 * load_factor, q0=loads.q0 * load_factor)
    if line_out:
        net.update_lines(id="L1-5-1", connected1=False, connected2=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = init_from_pypowsybl(net)
    v = grid.ac_pf(np.full(grid.total_bus(), 1.04, dtype=complex), 30, 1e-10)
    if v.shape[0] == 0:
        raise RuntimeError(f"the snapshot at load factor {load_factor} did not converge")
    return grid


def main() -> None:
    grids = [snapshot(f, h == LINE_OUT_AT) for h, f in enumerate(PROFILE)]

    # every snapshot's N-1 (every branch it has in service), in one batch
    mg = MultiGridContingencyAnalysisGPU(grids, batch_size=32, nb_iter=NB_ITER, tol=TOL)
    mg.add_all_n1_contingencies()
    mg.compute()
    print(f"{mg.n_grids} snapshots, {mg.n_rows} contingencies in one batch "
          f"(union Jacobian {mg.dim_J} x {mg.dim_J})")

    for p, grid in enumerate(grids):
        status = mg.get_row_status(p)
        V = mg.get_V(p)                     # (its contingencies, its own solver buses)
        vm = np.abs(V[status == 0])
        print(f"  snapshot {p} (loads x{PROFILE[p]:.2f}{', a line out' if p == LINE_OUT_AT else ''}): "
              f"{len(status)} contingencies, {int((status == 0).sum())} converged, "
              f"|V| in [{np.nanmin(vm):.3f}, {np.nanmax(vm):.3f}] pu")

        # the same rows by this snapshot's own analysis: the same statuses, iterations and V
        ctgs = [[int(b) for b in c[0]] for c in mg.get_contingencies(p)]
        own = ContingencyAnalysisGPU(grid, scheduling="continuous", handle_disconnected_grid=True,
                                     reference_slack="grid", batch_size=32, nb_iter=NB_ITER, tol=TOL)
        own.add_contingencies_by_branch_id(ctgs)
        own.compute()
        assert np.array_equal(status, own.get_row_status())
        assert np.array_equal(mg.get_row_iterations(p), own.get_row_iterations())
        conv = status == 0
        dv = np.nanmax(np.abs(V[conv] - own.V_results.to_numpy().reshape(len(ctgs), -1)[conv]))
        print(f"    = its own ContingencyAnalysisGPU (max |dV| {dv:.1e} pu)")


if __name__ == "__main__":
    main()
