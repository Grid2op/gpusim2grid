# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The low-rank first steps of own_lu_top (GPUSIM2GRID_OWN_LU_LOWRANK=1): where they must not change a
result."""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np
import pytest

import gpusim2grid._gpusim2grid as _cpp
from tests.python.helpers.common import parity_tol, requires_gpu

if TYPE_CHECKING:
    from gpusim2grid import ContingencyAnalysisGPU, InjectionSweepGPU
    from gpusim2grid._typing import FloatArray, LSGrid, NDArray
    from gpusim2grid.enums import StrategyLike

pytestmark = [
    requires_gpu,
    pytest.mark.skipif(bool(_cpp.is_fp32), reason="the low-rank first steps are FP64 only"),
]

LOWRANK: str = "GPUSIM2GRID_OWN_LU_LOWRANK"
CONV_TOL: float = 1e-8   # an input of these tests: the residual (pu) under which a row counts as solved
N_ROWS: int = 96


@pytest.fixture(autouse=True)
def own_lu_top(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("", "_K", "_KF", "_MIN", "_MAX_MB"):
        monkeypatch.delenv(LOWRANK + name, raising=False)
    monkeypatch.delenv("GPUSIM2GRID_OWN_LU_IR", raising=False)
    monkeypatch.setenv("GPUSIM2GRID_OWN_LU_TOP", "1")


def _grid(case: str) -> LSGrid:
    import pandapower.networks as pn
    from lightsim2grid.network import init_from_pandapower
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = init_from_pandapower(getattr(pn, case)())
    n = grid.get_bus_vn_kv().shape[0]
    assert grid.ac_pf(np.ones(n, dtype=complex), 30, 1e-10).shape[0] > 0
    return grid


@pytest.fixture(scope="module")
def case118() -> LSGrid:
    return _grid("case118")


# =============================================================================
# A bad row among the three the reference right-hand side is built from
# =============================================================================
def _one_load_rows(grid: LSGrid, bad_rows: Iterable[int] = (),
                   value: float = np.nan) -> tuple[FloatArray, FloatArray]:
    """(P, Q) of a sweep moving one load, a different value per row: the reference's three rows all differ
    there."""
    S, sn = grid.get_Sbus_solver(), grid.get_sn_mva()
    bus = int(np.flatnonzero(S.real < 0)[3])
    P, Q = (np.tile(x * sn, (N_ROWS, 1)) for x in (S.real, S.imag))
    P[:, bus] *= np.linspace(0.9, 1.1, N_ROWS)
    for r in bad_rows:
        P[r, bus] = value
    return P, Q


def _sweep(grid: LSGrid) -> InjectionSweepGPU:
    from gpusim2grid import InjectionSweepGPU
    return InjectionSweepGPU(grid, precision="fp64", nb_iter=6, linear_solver="own_lu")


def _run(sweep: InjectionSweepGPU, grid: LSGrid, P: FloatArray,
         Q: FloatArray) -> tuple[NDArray[Any], NDArray[Any]]:
    sweep.set_injections(P, Q, grid.get_sn_mva())
    sweep.batch_size = N_ROWS
    sweep.compute()
    return np.asarray(sweep.last_residuals()).copy(), sweep.V_results.to_numpy().reshape(N_ROWS, -1).copy()


def _check_healthy_rows(run: tuple[NDArray[Any], NDArray[Any]], ref: tuple[NDArray[Any], NDArray[Any]],
                        bad_rows: Iterable[int]) -> None:
    ok = np.ones(N_ROWS, dtype=bool)
    ok[list(bad_rows)] = False
    assert (ref[0][ok] < CONV_TOL).all()
    assert (run[0][ok] < CONV_TOL).all(), f"{(run[0][ok] < CONV_TOL).sum()} of {ok.sum()} healthy rows solved"
    np.testing.assert_allclose(run[1][ok], ref[1][ok], rtol=0, atol=parity_tol("state"))


@pytest.mark.parametrize("bad_rows",
                         [(0,), (N_ROWS // 2,), (N_ROWS - 1,), (0, N_ROWS // 2),
                          (0, N_ROWS // 2, N_ROWS - 1)],
                         ids=lambda r: "-".join(map(str, r)))
@pytest.mark.parametrize("value", [np.nan, np.inf, -1e20], ids=["nan", "inf", "1e20"])
def test_a_bad_row_leaves_the_others_alone(case118, monkeypatch, value, bad_rows):
    """The reference right-hand side comes from the first, middle and last rows. A bad value in one of them (a
    missing
    set-point, an absurd one) must fail its own row only -- it was spread to every row when the middle one had
    it --
    and the next run of the same sweep, on good data, must solve every row."""
    if value == -1e20 and len(bad_rows) > 1:
        pytest.skip("two rows with the same finite value are that reference, as they should be")
    monkeypatch.delenv(LOWRANK, raising=False)
    plain = _sweep(case118)
    ref_bad, ref_good = (_run(plain, case118, *_one_load_rows(case118, b, value)) for b in (bad_rows, ()))
    monkeypatch.setenv(LOWRANK, "1")
    sweep = _sweep(case118)
    _check_healthy_rows(_run(sweep, case118, *_one_load_rows(case118, bad_rows, value)), ref_bad, bad_rows)
    _check_healthy_rows(_run(sweep, case118, *_one_load_rows(case118)), ref_good, ())


def test_the_columns_mode_comes_back_after_a_refused_reference(case118, monkeypatch):
    """Two bad rows of the three leave no usable reference right-hand side: it is refused, and taken at a
    later solve."""
    monkeypatch.setenv(LOWRANK, "1")
    sweep = _sweep(case118)

    def by_columns(bad_rows: Iterable[int]) -> tuple[float, float]:
        _run(sweep, case118, *_one_load_rows(case118, bad_rows))
        diag = sweep.diagnostic_data()     # this run's counts
        assert diag.get("forward/low_rank", "candidates", 0) > 0, str(diag)   # the low-rank path was taken
        return (diag["forward/low_rank", "candidates solved by columns"],
                diag["forward/low_rank", "solves without a finite reference right-hand side"])

    by_cols, refused = by_columns((0, N_ROWS // 2))
    assert by_cols == 0 and refused > 0
    by_cols, refused = by_columns(())
    assert by_cols == N_ROWS and refused == 0


# =============================================================================
# The strategies
# =============================================================================
def _n1(grid: LSGrid, strategy: StrategyLike, refactor_period: int = 1, batch_size: int = 64,
        **kw: Any) -> NDArray[Any]:
    """The N-1 of a grid, a fixed number of iterations: V of every row."""
    from gpusim2grid import ContingencyAnalysisGPU
    n_br = len(grid.get_lines()) + len(grid.get_trafos())
    ca = ContingencyAnalysisGPU(grid, precision="fp64", nb_iter=3, linear_solver="own_lu", **kw,
                                batch_size=batch_size)
    ca.strategy = strategy
    ca._inner.refactor_period = refactor_period
    ca.add_contingencies_by_branch_id([[i] for i in range(n_br)])
    ca.compute()
    return ca.V_results.to_numpy().reshape(n_br, -1).copy()


def test_refactor_every_n_is_refused(case118, monkeypatch):
    """'direct_refactor_every_n' fills J at every iteration and factorizes it every N: the low-rank solve
    would mix the
    new J with the factorized one's data (V off by 1e-3 pu here), so it is refused, on every facade."""
    from gpusim2grid import InjectionSweepGPU, ScenarioSweepGPU
    monkeypatch.setenv(LOWRANK, "1")
    with pytest.raises(ValueError, match="direct_refactor_every_n"):
        _n1(case118, "direct_refactor_every_n", 2)
    S, sn = case118.get_Sbus_solver(), case118.get_sn_mva()
    for cls in (InjectionSweepGPU, ScenarioSweepGPU):
        sweep = cls(case118, precision="fp64", nb_iter=3, linear_solver="own_lu", batch_size=4)
        sweep.strategy = "direct_refactor_every_n"
        sweep.set_injections(np.tile(S.real * sn, (4, 1)), np.tile(S.imag * sn, (4, 1)), sn)
        with pytest.raises(ValueError, match="direct_refactor_every_n"):
            sweep.compute()


@pytest.mark.parametrize("env", [{LOWRANK: None}, {LOWRANK: "0"}, {LOWRANK: "1",
                                                                   "GPUSIM2GRID_OWN_LU_TOP": "0"}],
                         ids=["unset", "off", "without_top"])
def test_refactor_every_n_without_the_low_rank_path(case118, monkeypatch, env):
    """The refusal is for the low-rank path alone (which needs own_lu_top)."""
    for k, v in env.items():
        monkeypatch.delenv(k, raising=False) if v is None else monkeypatch.setenv(k, v)
    assert np.isfinite(_n1(case118, "direct_refactor_every_n", 2)).any()


def test_refactor_every_n_on_cudss_ignores_the_low_rank_path(case118, monkeypatch):
    from gpusim2grid import InjectionSweepGPU
    monkeypatch.setenv(LOWRANK, "1")
    S, sn = case118.get_Sbus_solver(), case118.get_sn_mva()
    sweep = InjectionSweepGPU(case118, precision="fp64", nb_iter=6, batch_size=4)
    sweep.strategy = "direct_refactor_every_n"
    sweep.set_injections(np.tile(S.real * sn, (4, 1)), np.tile(S.imag * sn, (4, 1)), sn)
    sweep.compute()
    assert (np.asarray(sweep.last_residuals()) < CONV_TOL).all()


# =============================================================================
# Large batches
# =============================================================================
@pytest.mark.parametrize("n_rows", [65535, 66000])
def test_more_rows_than_a_launch_dimension(monkeypatch, n_rows):
    """CUDA caps a launch's y and z dimensions at 65535: a larger batch of small systems failed with "invalid
    configuration argument" (rows compared one launch row per matrix)."""
    from gpusim2grid import InjectionSweepGPU
    monkeypatch.setenv(LOWRANK, "1")
    grid = _grid("case14")
    S, sn = grid.get_Sbus_solver(), grid.get_sn_mva()
    scale = np.linspace(0.95, 1.05, n_rows)[:, None]
    sweep = InjectionSweepGPU(grid, precision="fp64", nb_iter=5, linear_solver="own_lu", batch_size=n_rows)
    sweep.set_injections(S.real * sn * scale, S.imag * sn * scale, sn)
    sweep.compute()
    assert (np.asarray(sweep.last_residuals()) < CONV_TOL).all()


# =============================================================================
# Iterative refinement
# =============================================================================
@pytest.mark.parametrize("kf", [None, "0"], ids=["by_columns", "solved"])
@pytest.mark.parametrize("ir_env", [None, "all"], ids=["clamped", "all"])
def test_refine_all_refines_the_low_rank_rows(case118, monkeypatch, ir_env, kf):
    """GPUSIM2GRID_OWN_LU_IR=all refines every matrix, the low-rank ones too (they were left out); by default
    only a
    matrix with a weak pivot, so none of case118's. Seen on an N-1 whose every row takes the low-rank path,
    one Newton
    iteration: a refinement step moves V by rounding, and leaves no bit changed where nothing is refined."""
    monkeypatch.setenv(LOWRANK, "1")
    monkeypatch.setenv(LOWRANK + "_MIN", "1")
    if kf is not None:
        monkeypatch.setenv(LOWRANK + "_KF", kf)
    if ir_env is not None:
        monkeypatch.setenv("GPUSIM2GRID_OWN_LU_IR", ir_env)
    V = {ir: _n1_one_iteration(case118, ir) for ir in (0, 1, 2)}
    ok = np.isfinite(V[0])
    assert ok.any()
    for ir in (1, 2):
        np.testing.assert_allclose(V[ir][ok], V[0][ok], rtol=0, atol=parity_tol("state"))
        moved = (V[ir] != V[0]) & ok
        if ir_env is None:
            assert not moved.any()
        else:
            # most rows, not all: a correction of a few last bits may leave a row as it was
            assert moved.any(axis=1).sum() > 0.9 * ok.any(axis=1).sum()


@overload
def _n1_one_iteration(grid: LSGrid, ir_n_steps: int,
                      with_session: Literal[False] = False) -> NDArray[Any]: ...


@overload
def _n1_one_iteration(grid: LSGrid, ir_n_steps: int,
                      with_session: Literal[True]) -> tuple[NDArray[Any], ContingencyAnalysisGPU]: ...


def _n1_one_iteration(grid: LSGrid, ir_n_steps: int,
                      with_session: bool = False) -> NDArray[Any] | tuple[NDArray[Any],
                                                                          ContingencyAnalysisGPU]:
    from gpusim2grid import ContingencyAnalysisGPU
    n_br = len(grid.get_lines()) + len(grid.get_trafos())
    ca = ContingencyAnalysisGPU(grid, precision="fp64", nb_iter=1, linear_solver="own_lu",
                                ir_n_steps=ir_n_steps, batch_size=n_br)
    ca.add_contingencies_by_branch_id([[i] for i in range(n_br)])
    ca.compute()
    V = ca.V_results.to_numpy().reshape(n_br, -1).copy()
    return (V, ca) if with_session else V


def test_refine_all_with_low_rank_and_factorized_rows(case118, monkeypatch):
    """Both kinds of rows in one batch (a row moving more rows of J than GPUSIM2GRID_OWN_LU_LOWRANK_K is
    factorized):
    refined together, each one's solution stays its own."""
    monkeypatch.setenv("GPUSIM2GRID_OWN_LU_IR", "all")
    V = {}
    for name in ("off", "on"):
        if name == "on":
            monkeypatch.setenv(LOWRANK, "1")
            monkeypatch.setenv(LOWRANK + "_K", "3")
            monkeypatch.setenv(LOWRANK + "_MIN", "1")
        V[name], ca = _n1_one_iteration(case118, 2, with_session=True)
    diag = ca.diagnostic_data()
    n_cand = diag["forward/low_rank", "candidates"]
    assert 0 < n_cand < V["on"].shape[0], str(diag)
    ok = np.isfinite(V["off"])
    np.testing.assert_array_equal(np.isfinite(V["on"]), ok)
    np.testing.assert_allclose(V["on"][ok], V["off"][ok], rtol=0, atol=parity_tol("state"))


# =============================================================================
# The tables of the path, built only where it is on
# =============================================================================
def test_the_tables_are_built_only_when_the_path_is_on(case118, monkeypatch):
    """The low-rank path's index tables (host time, device memory kept per Jacobian pattern) were built for
    every
    own_lu_top solver. They are now when the path is on, also on a pattern already kept without them."""
    import gpusim2grid
    count = _cpp._own_lu_top_low_rank_templates
    gpusim2grid.clear_solver_cache()
    _n1_one_iteration(case118, 0)                         # off
    assert count() == 0
    monkeypatch.setenv(LOWRANK, "1")
    monkeypatch.setenv(LOWRANK + "_MAX_MB", "0")          # on, but the reference's inverse is over its budget
    _n1_one_iteration(case118, 0)
    assert count() == 0
    monkeypatch.delenv(LOWRANK + "_MAX_MB")
    V = _n1_one_iteration(case118, 0)                     # on, the pattern is already kept
    assert count() == 1
    monkeypatch.delenv(LOWRANK)
    V_off = _n1_one_iteration(case118, 0)                 # off again, on a pattern that has the tables
    ok = np.isfinite(V_off)
    np.testing.assert_allclose(V[ok], V_off[ok], rtol=0, atol=parity_tol("state"))
    gpusim2grid.clear_solver_cache()
    assert count() == 0
    monkeypatch.setenv(LOWRANK, "1")
    np.testing.assert_allclose(_n1_one_iteration(case118, 0)[ok], V_off[ok], rtol=0, atol=parity_tol("state"))
    assert count() == 1                                   # on from the start


# =============================================================================
# The same results as with every matrix factorized
# =============================================================================
def _same_V(V: NDArray[Any], ref: NDArray[Any]) -> None:
    ok = np.isfinite(ref)
    assert ok.any()
    np.testing.assert_array_equal(np.isfinite(V), ok)
    np.testing.assert_allclose(V[ok], ref[ok], rtol=0, atol=parity_tol("state"))


@pytest.mark.parametrize("batch_size", [64, 186], ids=["several_chunks", "one_chunk"])
@pytest.mark.parametrize("strategy", ["direct_refactor_every", "direct_iter0_only",
                                      "direct_base_case_factors"])
def test_every_accepted_strategy(case118, monkeypatch, strategy, batch_size):
    """The strategies whose J at the solve is the one that was factorized: the same V, at a fixed number of
    iterations
    (so before convergence hides a wrong step)."""
    ref = _n1(case118, strategy, batch_size=batch_size)
    monkeypatch.setenv(LOWRANK, "1")
    monkeypatch.setenv(LOWRANK + "_MIN", "1")
    _same_V(_n1(case118, strategy, batch_size=batch_size), ref)


def test_new_injections_on_a_reused_driver(case118, monkeypatch):
    """The references are taken at the first run: later ones on other injections must not use them wrongly."""
    P, Q = _one_load_rows(case118)
    inputs = [(P, Q), (P * 1.05, Q * 0.95), (P, Q)]
    plain = _sweep(case118)
    refs = [_run(plain, case118, *pq) for pq in inputs]
    monkeypatch.setenv(LOWRANK, "1")
    monkeypatch.setenv(LOWRANK + "_MIN", "1")
    sweep = _sweep(case118)
    for pq, ref in zip(inputs, refs, strict=False):
        _check_healthy_rows(_run(sweep, case118, *pq), ref, ())


@pytest.mark.parametrize("tail", [False, True], ids=["no_tail", "tail"])
@pytest.mark.parametrize("batch_size", [8, 60])
def test_continuous_schedule(case118, monkeypatch, tail, batch_size):
    """Slots refilled while others go on (both kinds of rows in a factorization), and the tail's active
    prefix."""
    from gpusim2grid import ContingencyAnalysisGPU
    n_br = len(case118.get_lines()) + len(case118.get_trafos())
    out = {}
    for name in ("off", "on"):
        if name == "on":
            monkeypatch.setenv(LOWRANK, "1")
            monkeypatch.setenv(LOWRANK + "_MIN", "1")
        ca = ContingencyAnalysisGPU(case118, precision="fp64", nb_iter=10, scheduling="continuous",
                                    handle_disconnected_grid=True, linear_solver="own_lu",
                                    batch_size=batch_size)
        ca.own_lu_tail = {"enabled": tail}
        ca.add_contingencies_by_branch_id([[i] for i in range(n_br)])
        ca.compute()
        out[name] = (np.asarray(ca.get_row_status()).copy(), np.asarray(ca.get_row_iterations()).copy(),
                     ca.V_results.to_numpy().reshape(n_br, -1).copy())
    np.testing.assert_array_equal(out["on"][0], out["off"][0])
    np.testing.assert_array_equal(out["on"][1], out["off"][1])
    _same_V(out["on"][2], out["off"][2])
