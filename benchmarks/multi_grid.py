"""P snapshots' N-1 in one multi-grid batch vs one ContingencyAnalysisGPU per snapshot.

docs/dev_notes/multi_network_plan.md, step 3 (no outer loops yet: both sides solve the plain
Newton, each grid re-solved from its outer-loop state with ``--algo``). The same contingencies
(every closed line, ``--all_branches`` and transformer), the same settings on both sides; the
rows are checked against each other (statuses, V on every grid's own buses).

    python benchmarks/multi_grid.py claude_data/multi_grid/ptfige_20240520/*.biidm --all_branches
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np

from gpusim2grid import ContingencyAnalysisGPU, _gpusim2grid, warmup
from gpusim2grid._typing import LSGrid
from gpusim2grid.multi_grid import GridUnion

from outer_loops import convergence, load


def _closed(grid: LSGrid, all_branches: bool) -> list[list[int]]:
    out = [i for i, line in enumerate(grid.get_lines()) if line.connected_global]
    if all_branches:
        n_lines = len(grid.get_lines())
        out += [n_lines + i for i, trafo in enumerate(grid.get_trafos()) if trafo.connected_global]
    return [[c] for c in out]


def _grid(path: str, params: Any, nb_iter: int, tol_mva: float, algo: str) -> LSGrid:
    grid, v0 = load(path, params)
    if grid.ac_pf(v0, nb_iter, tol_mva).size == 0:
        raise RuntimeError(f"{path}: the outer 'n' solve did not converge")
    v = np.asarray(grid.get_V(), dtype=complex)   # before the switch: it resets the solver
    grid.change_algorithm(algo)
    if grid.ac_pf(v, nb_iter, tol_mva).size == 0:
        raise RuntimeError(f"{path}: the {algo} 'n' solve did not converge")
    return grid


def main(args: argparse.Namespace) -> None:
    params, nb_iter, tol_mva, _ = convergence(args.conv)
    t0 = time.perf_counter()
    grids = [_grid(p, params, nb_iter, tol_mva, args.algo) for p in args.snapshots]
    print(f"{len(grids)} grids loaded and solved ({args.algo}) in {time.perf_counter() - t0:.1f} s")
    sn = grids[0].get_sn_mva()
    tol = tol_mva / sn
    tol_base = max(tol, 1e-8)
    ctgs = [_closed(g, args.all_branches) for g in grids]
    n_rows = sum(len(c) for c in ctgs)
    ls = _gpusim2grid.LinearSolver
    solver = ls.OwnLu if args.linear_solver == "own_lu" else ls.Cudss
    warmup()

    # ---- one analysis per grid (today's path)
    seq: list[tuple[Any, Any, Any]] = []
    t_build = t_comp = 0.
    rounds = tail = 0
    for g, c in zip(grids, ctgs, strict=True):
        t0 = time.perf_counter()
        ca = ContingencyAnalysisGPU(g, nb_iter=nb_iter, tol=tol, scheduling="continuous",
                                    handle_disconnected_grid=True, reference_slack="grid",
                                    max_iter_base=nb_iter, tol_base=tol_base, ir_n_steps=args.ir_n_steps,
                                    linear_solver=args.linear_solver)
        ca.add_contingencies_by_branch_id(c)
        t_build += time.perf_counter() - t0
        t0 = time.perf_counter()
        ca.compute(batch_size=args.batch_size)
        t_comp += time.perf_counter() - t0
        rounds += ca.timings.n_rounds
        tail += ca.timings.n_tail_rounds
        # V of a sample of rows only: all of them is ~30 GB at 24 snapshots of a 7k-bus grid
        sample = np.arange(0, len(c), args.check_every)
        seq.append((np.asarray(ca.get_row_status()), np.asarray(ca.get_row_iterations()),
                    ca.V_results.to_numpy().reshape(len(c), -1)[sample].copy()))
        del ca
    print(f"one analysis per grid: {n_rows} rows, build {1e3 * t_build:.0f} ms, "
          f"compute {1e3 * t_comp:.0f} ms "
          f"({1e6 * t_comp / n_rows:.1f} us / row), rounds {rounds} (tail {tail})")

    # ---- one multi-grid batch
    t0 = time.perf_counter()
    union = GridUnion.build(grids)
    t_union = time.perf_counter() - t0
    t0 = time.perf_counter()
    session = _gpusim2grid._multi_grid_session(  # pyright: ignore[reportPrivateUsage]
        grids, [m.tolist() for m in union.solver_to_union], [m.tolist() for m in union.branch_to_union],
        union.n_bus, batch_size=args.batch_size, nb_iter=nb_iter, tol=tol, linear_solver=solver,
        ir_n_steps=args.ir_n_steps, max_iter_base=nb_iter, tol_base=tol_base)
    t_session = time.perf_counter() - t0
    t0 = time.perf_counter()
    session.set_contingencies(ctgs)
    t_rows = time.perf_counter() - t0
    t0 = time.perf_counter()
    t = session.run()
    t_run = time.perf_counter() - t0
    print(f"multi-grid batch: union {union.n_bus} buses, dim_J {session.dim_J}; keys {1e3 * t_union:.0f} ms, "
          f"session {1e3 * t_session:.0f} ms (P base states + union), rows {1e3 * t_rows:.0f} ms, "
          f"run {1e3 * t_run:.0f} ms ({1e6 * t_run / n_rows:.1f} us / row), rounds {t.n_rounds} "
          f"(tail {t.n_tail_rounds}), occupancy {t.occupancy:.2f}")

    # ---- the same rows?
    status = np.asarray(session.get_row_status())
    iters = np.asarray(session.get_row_iterations())
    snap = np.asarray(session.row_snapshot())
    n_status = n_iter = 0
    dv = 0.
    for p, (st, it, vo) in enumerate(seq):
        rows = np.flatnonzero(snap == p)
        n_status += int((status[rows] != st).sum())
        n_iter += int((iters[rows] != it).sum())
        picked = rows[np.arange(0, len(rows), args.check_every)].tolist()
        vp = np.asarray(session.get_V_rows(picked)).reshape(len(picked), union.n_bus)
        vp = vp[:, union.solver_to_union[p]]
        # a row's angles are known up to the bus its reference pins
        ok = np.isfinite(vp) & np.isfinite(vo)
        rot = np.where(ok, vo * np.conj(np.where(ok, vp, 0)), 0).sum(axis=1)
        vp = vp * np.exp(1j * np.angle(rot))[:, None]
        both = np.isfinite(vp) & np.isfinite(vo)
        if both.any():
            dv = max(dv, float(np.abs(vp[both] - vo[both]).max()))
    print(f"rows differing: status {n_status}, iterations {n_iter} (all rows); "
          f"max |dV| {dv:.2e} pu (every {args.check_every}th row)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("snapshots", nargs="+", help=".biidm / .xiidm files")
    ap.add_argument("--conv", default="loose", choices=["loose", "tight"])
    ap.add_argument("--algo", default="NR_KLU", help="lightsim2grid algorithm both sides solve")
    ap.add_argument("--all_branches", action="store_true", help="transformers too, not only lines")
    ap.add_argument("--batch_size", type=int, default=2048)
    ap.add_argument("--linear_solver", default="own_lu", choices=["own_lu", "cudss"])
    ap.add_argument("--ir_n_steps", type=int, default=1)
    ap.add_argument("--check_every", type=int, default=50, help="V compared on every n-th row of each grid")
    main(ap.parse_args())
