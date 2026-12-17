"""P snapshots' N-1 in one multi-grid batch vs one ContingencyAnalysisGPU per snapshot.

docs/dev_notes/multi_network_plan.md, steps 3-4: both sides solve the plain Newton (each grid
re-solved from its outer-loop state with ``--algo``) or, ``--outer_loops``, the grids' outer loops
on the device (``--distributed_slack_inner_loop``: ``NROuterDist_KLU``, the slack shared inside each
inner Newton). The same contingencies (every closed line, ``--all_branches`` and transformer; the
first ``--n_contingencies`` of each grid), the same settings on both sides; the rows are checked
against each other (statuses, iterations, V on every grid's own buses).

    python benchmarks/multi_grid.py claude_data/multi_grid/ptfige_20240520/*.biidm --all_branches
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np

from gpusim2grid import ContingencyAnalysisGPU, MultiGridContingencyAnalysisGPU, warmup
from gpusim2grid._typing import LSGrid

from outer_loops import convergence, load


def _closed(grid: LSGrid, all_branches: bool) -> list[list[int]]:
    out = [i for i, line in enumerate(grid.get_lines()) if line.connected_global]
    if all_branches:
        n_lines = len(grid.get_lines())
        out += [n_lines + i for i, trafo in enumerate(grid.get_trafos()) if trafo.connected_global]
    return [[c] for c in out]


def _grid(path: str, params: Any, nb_iter: int, tol_mva: float, algo: str | None,
          outer_algo: str = "NROuter_KLU") -> LSGrid:
    """The grid solved with its outer loops ``outer_algo``, then (``algo``) re-solved by that algorithm."""
    grid, v0 = load(path, params, outer_algo)
    if grid.ac_pf(v0, nb_iter, tol_mva).size == 0:
        raise RuntimeError(f"{path}: the outer 'n' solve did not converge")
    if algo is None:
        return grid
    v = np.asarray(grid.get_V(), dtype=complex)   # before the switch: it resets the solver
    grid.change_algorithm(algo)
    if grid.ac_pf(v, nb_iter, tol_mva).size == 0:
        raise RuntimeError(f"{path}: the {algo} 'n' solve did not converge")
    return grid


#: the run's phases worth comparing (wall ms: Newton, linear solves, schedule, outer loops)
PHASES: list[str] = ["t_spmv", "t_fill_F", "t_fill_J", "t_refactorize", "t_solve", "t_update_V", "t_residual",
                     "t_schedule", "t_sched_res_sync", "t_oc_gather", "t_oc_decide", "t_oc_controls",
                     "t_oc_load", "t_tail_compact"]


def _phases(t: Any) -> dict[str, float]:
    return {k[2:]: float(getattr(t, k).wall_ms) for k in PHASES if hasattr(t, k)}


def _per_grid(args: argparse.Namespace, grids: list[LSGrid], ctgs: list[list[list[int]]], nb_iter: int,
              tol: float, tol_base: float) -> list[tuple[Any, Any, Any, Any]]:
    """One ContingencyAnalysisGPU per grid (today's path): its rows' statuses, iterations, sampled V and
    outer iterations."""
    seq: list[tuple[Any, Any, Any, Any]] = []
    n_rows = sum(len(c) for c in ctgs)
    t_build = t_comp = 0.
    rounds = tail = 0
    phases: dict[str, float] = {}
    for g, c in zip(grids, ctgs, strict=True):
        t0 = time.perf_counter()
        outer: dict[str, Any] = ({"outer_loops": True, "outer_loops_backend": "device",
                                  "init_from_n_powerflow": True} if args.outer_loops else {})
        ca = ContingencyAnalysisGPU(g, nb_iter=nb_iter, tol=tol, scheduling="continuous",
                                    handle_disconnected_grid=True, reference_slack="grid",
                                    max_iter_base=nb_iter, tol_base=tol_base, ir_n_steps=args.ir_n_steps,
                                    linear_solver=args.linear_solver, **outer, batch_size=args.batch_size)
        ca.add_contingencies_by_branch_id(c)
        t_build += time.perf_counter() - t0
        t0 = time.perf_counter()
        ca.compute()
        t_comp += time.perf_counter() - t0
        rounds += ca.timings.n_rounds
        tail += ca.timings.n_tail_rounds
        for k, v in _phases(ca.timings).items():
            phases[k] = phases.get(k, 0.) + v
        # V of a sample of rows only: all of them is ~30 GB at 24 snapshots of a 7k-bus grid
        sample = np.arange(0, len(c), args.check_every)
        # every row has its outer result (no strategy rows)
        n_outer = (np.array([r.nb_outer_iterations for r in ca.get_outer_results() if r is not None])
                   if args.outer_loops
                   else np.zeros(len(c), dtype=int))
        seq.append((np.asarray(ca.get_row_status()), np.asarray(ca.get_row_iterations()),
                    ca.V_results.to_numpy().reshape(len(c), -1)[sample].copy(), n_outer))
        del ca
    print(f"one analysis per grid: {n_rows} rows, build {1e3 * t_build:.0f} ms, "
          f"compute {1e3 * t_comp:.0f} ms "
          f"({1e6 * t_comp / n_rows:.1f} us / row), rounds {rounds} (tail {tail})")
    print("  phases (wall ms): " + ", ".join(f"{k} {v:.0f}" for k, v in phases.items()))
    return seq


def main(args: argparse.Namespace) -> None:
    params, nb_iter, tol_mva, _ = convergence(args.conv)
    t0 = time.perf_counter()
    algo = None if args.outer_loops else args.algo
    outer_algo = "NROuterDist_KLU" if args.distributed_slack_inner_loop else "NROuter_KLU"
    grids = [_grid(p, params, nb_iter, tol_mva, algo, outer_algo) for p in args.snapshots]
    how = algo or f"outer loops, {outer_algo}"
    print(f"{len(grids)} grids loaded and solved ({how}) in {time.perf_counter() - t0:.1f} s")
    sn = grids[0].get_sn_mva()
    tol = tol_mva / sn
    tol_base = max(tol, 1e-8)
    ctgs = [_closed(g, args.all_branches)[:args.n_contingencies] for g in grids]
    n_rows = sum(len(c) for c in ctgs)
    warmup()

    seq = [] if args.skip_per_grid else _per_grid(args, grids, ctgs, nb_iter, tol, tol_base)

    if args.skip_multi:
        return
    # ---- one multi-grid batch
    t0 = time.perf_counter()
    mg = MultiGridContingencyAnalysisGPU(grids, batch_size=args.batch_size, nb_iter=nb_iter, tol=tol,
                                         linear_solver=args.linear_solver, ir_n_steps=args.ir_n_steps,
                                         max_iter_base=nb_iter, tol_base=tol_base,
                                         outer_loops=args.outer_loops)
    t_build_m = time.perf_counter() - t0
    t0 = time.perf_counter()
    mg.add_contingencies_by_branch_id(ctgs)
    t_rows = time.perf_counter() - t0
    t0 = time.perf_counter()
    t = mg.compute()
    t_run = time.perf_counter() - t0
    union = mg.union
    print(f"multi-grid batch: union {union.n_bus} buses, dim_J {mg.dim_J}; build {1e3 * t_build_m:.0f} ms "
          f"(keys, P base states, union), rows {1e3 * t_rows:.0f} ms, "
          f"compute {1e3 * t_run:.0f} ms ({1e6 * t_run / n_rows:.1f} us / row), rounds {t.n_rounds} "
          f"(tail {t.n_tail_rounds}), occupancy {t.occupancy:.2f}")
    print("  phases (wall ms): " + ", ".join(f"{k} {v:.0f}" for k, v in _phases(t).items()))
    print("  build (wall ms): " + ", ".join(f"{k} {v:.0f}" for k, v in mg.build_timings.items()))
    t0 = time.perf_counter()
    rho = np.concatenate([mg.get_max_loading(p)[0] for p in range(mg.n_grids)])
    print(f"  get_max_loading (every row, reduced on the device): {1e3 * (time.perf_counter() - t0):.0f} ms, "
          f"{int(np.isfinite(rho).sum())} rows with a limited branch")

    if args.skip_per_grid:
        return
    # ---- the same rows?
    status = mg.get_row_status()
    iters = mg.get_row_iterations()
    snap = mg.row_snapshot
    n_outer_m = (np.array([r.nb_outer_iterations for r in mg.get_outer_results()]) if args.outer_loops
                 else np.zeros(n_rows, dtype=int))
    n_status = n_iter = n_out = 0
    dv = 0.
    for p, (st, it, vo, no) in enumerate(seq):
        rows = np.flatnonzero(snap == p)
        n_status += int((status[rows] != st).sum())
        n_iter += int((iters[rows] != it).sum())
        n_out += int((n_outer_m[rows] != no).sum())
        vp = mg.get_V(p, rows=np.arange(0, len(rows), args.check_every))
        # a row's angles are known up to the bus its reference pins
        ok = np.isfinite(vp) & np.isfinite(vo)
        rot = np.where(ok, vo * np.conj(np.where(ok, vp, 0)), 0).sum(axis=1)
        vp = vp * np.exp(1j * np.angle(rot))[:, None]
        conv = st[np.arange(0, len(rows), args.check_every)] == 0   # converged rows (as the tests)
        both = np.isfinite(vp) & np.isfinite(vo) & conv[:, None]
        if both.any():
            dv = max(dv, float(np.abs(vp[both] - vo[both]).max()))
    print(f"statuses {dict(zip(*np.unique(status, return_counts=True), strict=False))}, "
          f"outer iterations mean {n_outer_m.mean():.2f}")
    print(f"rows differing: status {n_status}, iterations {n_iter}, outer iterations {n_out} (all rows); "
          f"max |dV| {dv:.2e} pu (every {args.check_every}th row)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("snapshots", nargs="+", help=".biidm / .xiidm files")
    ap.add_argument("--conv", default="loose", choices=["loose", "tight"])
    ap.add_argument("--algo", default="NR_KLU", help="lightsim2grid algorithm both sides solve")
    ap.add_argument("--all_branches", action="store_true", help="transformers too, not only lines")
    ap.add_argument("--outer_loops", action="store_true",
                    help="the grids' outer loops on the device on both sides (--algo ignored)")
    ap.add_argument("--distributed_slack_inner_loop", action="store_true",
                    help="with --outer_loops: NROuterDist_KLU, the slack shared inside each inner Newton")
    ap.add_argument("--n_contingencies", type=int, default=None,
                    help="the first n contingencies of each grid (default: all)")
    ap.add_argument("--skip_per_grid", action="store_true",
                    help="the multi-grid batch only (no comparison)")
    ap.add_argument("--skip_multi", action="store_true",
                    help="the per-grid analyses only (no comparison)")
    ap.add_argument("--batch_size", type=int, default=2048)
    ap.add_argument("--linear_solver", default="own_lu", choices=["own_lu", "cudss"])
    ap.add_argument("--ir_n_steps", type=int, default=1)
    ap.add_argument("--check_every", type=int, default=50, help="V compared on every n-th row of each grid")
    main(ap.parse_args())
