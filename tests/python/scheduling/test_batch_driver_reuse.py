# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Driver persistence of the contingency-analysis and injection-sweep
sessions, and their pinned result downloads.

``compute()`` keeps the batch driver (allocations, cuDSS ANALYSIS,
factorization state) while nothing that shapes it changes: a repeated call
pays no new ANALYSIS, and every reused run must give what a freshly built
session on the same inputs gives. ``V_results`` / residuals / flows come
back through a pinned, chunked staging buffer and must equal the device
buffers exactly.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from tests.python.helpers.common import requires_gpu

if TYPE_CHECKING:
    from gpusim2grid import ContingencyAnalysisGPU, InjectionSweepGPU, ScenarioSweepGPU
    from gpusim2grid._gpusim2grid import (
        ContingencyAnalysisSession,
        InjectionSweepSession,
        ScenarioSweepSession,
    )
    from gpusim2grid._typing import ArrayLike, ComplexArray, FloatArray, LSGrid, NDArray

    Facade = ContingencyAnalysisGPU | InjectionSweepGPU | ScenarioSweepGPU
    Session = ContingencyAnalysisSession | InjectionSweepSession | ScenarioSweepSession

pytestmark = requires_gpu

torch = pytest.importorskip("torch")


def _elements(grid: LSGrid) -> tuple[FloatArray, FloatArray, FloatArray]:
    load_p = np.asarray([ld.target_p_mw for ld in grid.get_loads()])
    load_q = np.asarray([ld.target_q_mvar for ld in grid.get_loads()])
    gen_p = np.asarray([g.target_p_mw for g in grid.get_generators()])
    return load_p, load_q, gen_p


def _injections(grid: LSGrid, factors: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
    load_p, load_q, gen_p = _elements(grid)
    f = np.asarray(factors, dtype=float)[:, None]
    return load_p[None] * f, load_q[None] * f, gen_p[None] * f


def _session(facade: Facade) -> Session:
    return facade.solver._s


def _device_V(facade: Facade) -> NDArray[Any]:
    return torch.from_dlpack(_session(facade).v_results_dlpack()).cpu().numpy().ravel()


def _assert_same(a: ArrayLike, b: ArrayLike, atol: float) -> None:
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    m = np.isfinite(a)
    np.testing.assert_allclose(a[m], b[m], rtol=0, atol=atol)


# ---------------------------------------------------------------------------
# Contingency analysis
# ---------------------------------------------------------------------------

def _ca(grid: LSGrid, branches: Iterable[int], **kw: Any) -> ContingencyAnalysisGPU:
    from gpusim2grid import ContingencyAnalysisGPU
    ca = ContingencyAnalysisGPU(grid, **kw)
    ca.add_contingencies_by_branch_id([[b] for b in branches])
    return ca


def test_ca_repeated_compute_reuses_the_driver(ieee14_base_case, solver_atol):
    grid = ieee14_base_case["grid"]
    ca = _ca(grid, range(10))
    ca.compute()
    V1 = ca.V_results.to_numpy()
    assert _session(ca).driver_build_counter == 1
    assert ca.timings.t_analysis_ms > 0

    ca.compute()
    V2 = ca.V_results.to_numpy()
    assert _session(ca).driver_build_counter == 1      # no new driver
    assert ca.timings.t_analysis_ms == 0.0              # no new ANALYSIS
    assert ca.timings.t_alloc_ms >= 0.0
    _assert_same(V2, V1, 1e-3 * solver_atol)
    _assert_same(V2, _ca_V(grid, range(10)), 1e-3 * solver_atol)   # = a fresh session


def _ca_V(grid: LSGrid, branches: Iterable[int], **kw: Any) -> ComplexArray:
    ca = _ca(grid, branches, **kw)
    ca.compute()
    return ca.V_results.to_numpy()


def test_ca_rebuilds_when_shape_changes(ieee14_base_case, solver_atol):
    grid = ieee14_base_case["grid"]
    ca = _ca(grid, range(10))
    ca.batch_size = 512
    ca.compute()
    ca.batch_size = 4
    ca.compute()                            # new chunking
    assert _session(ca).driver_build_counter == 2
    ca.add_contingencies_by_branch_id([[b] for b in range(3, 15)])   # new list
    ca.compute()
    assert _session(ca).driver_build_counter == 3
    assert ca.timings.t_analysis_ms > 0
    _assert_same(ca.V_results.to_numpy(), _ca_V(grid, range(3, 15)), 1e-3 * solver_atol)

    # same-size list, other branches: still a new source, so a new driver
    ca.add_contingencies_by_branch_id([[b] for b in range(4, 16)])
    ca.compute()
    assert _session(ca).driver_build_counter == 4
    _assert_same(ca.V_results.to_numpy(), _ca_V(grid, range(4, 16)), 1e-3 * solver_atol)


def test_ca_nb_iter_change_keeps_the_driver(ieee14_base_case, solver_atol):
    grid = ieee14_base_case["grid"]
    ca = _ca(grid, range(10), nb_iter=2)
    ca.compute()
    ca.solver.nb_iter = 5
    ca.compute()
    assert _session(ca).driver_build_counter == 1
    _assert_same(ca.V_results.to_numpy(), _ca_V(grid, range(10), nb_iter=5), 1e-3 * solver_atol)


@pytest.mark.parametrize("linear_solver", ["cudss", "own_lu"])
def test_ca_continuous_reuses_the_driver(ieee14_base_case, solver_atol, linear_solver):
    """The continuous schedule keeps its driver and source too: every N-1
    (islanding ones masked), 3 slots and a tail of 1-slot groups, run three
    times -- each run what a fresh session gives, iteration counts included."""
    grid = ieee14_base_case["grid"]
    n_br = len(grid.get_lines()) + len(grid.get_trafos())
    kw = dict(scheduling="continuous", handle_disconnected_grid=True, linear_solver=linear_solver)

    def make() -> ContingencyAnalysisGPU:
        ca = _ca(grid, range(n_br), **kw)
        ca.cudss_tail = {"nb_groups": 2, "group_size": 1}
        return ca

    ref = make()
    ref.batch_size = 3
    ref.compute()
    V_ref, it_ref = ref.V_results.to_numpy(), np.asarray(ref.get_row_iterations())
    ca = make()
    for _ in range(3):
        ca.batch_size = 3
        ca.compute()
        _assert_same(ca.V_results.to_numpy(), V_ref, 1e-3 * solver_atol)
        np.testing.assert_array_equal(np.asarray(ca.get_row_iterations()), it_ref)
    assert _session(ca).driver_build_counter == 1
    assert ca.timings.t_analysis_ms == 0.0
    assert ca.timings.n_tail_rounds > 0
    assert ca.timings.n_disconnected == ref.timings.n_disconnected


def test_ca_hot_run_keeps_disconnected_rows(ieee14_base_case):
    """The per-row islanding flags describe the live source: a hot run must
    report the same disconnected rows (it skips the connectivity pass)."""
    grid = ieee14_base_case["grid"]
    n_br = len(grid.get_lines()) + len(grid.get_trafos())
    ca = _ca(grid, range(n_br))
    ca.compute()
    n_disc, res1 = ca.timings.n_disconnected, ca.last_residuals()
    assert n_disc > 0, "ieee14 should have at least one islanding single outage"
    ca.compute()
    assert _session(ca).driver_build_counter == 1
    assert ca.timings.n_disconnected == n_disc
    np.testing.assert_array_equal(np.isnan(ca.last_residuals()), np.isnan(res1))


def test_ca_downloads_are_exact(ieee14_base_case):
    grid = ieee14_base_case["grid"]
    ca = _ca(grid, range(10))
    ca.compute()
    np.testing.assert_array_equal(ca.V_results.to_numpy(), _device_V(ca))
    ca.compute_flows()
    ref = _ca(grid, range(10))
    ref.compute()
    ref.compute_flows()
    # two sessions: equal to rounding only (batched GPU reductions)
    np.testing.assert_allclose(ca.or_amps.to_numpy(), ref.or_amps.to_numpy(), rtol=1e-9)
    np.testing.assert_allclose(ca.ex_amps.to_numpy(), ref.ex_amps.to_numpy(), rtol=1e-9)


# ---------------------------------------------------------------------------
# Injection sweep
# ---------------------------------------------------------------------------

def _is(grid: LSGrid, factors: ArrayLike, **kw: Any) -> InjectionSweepGPU:
    from gpusim2grid import InjectionSweepGPU
    sw = InjectionSweepGPU(grid, **kw)
    sw.set_injections_from_elements(*_injections(grid, factors))
    return sw


def _is_V(grid: LSGrid, factors: ArrayLike, gen_v: FloatArray | None = None, **kw: Any) -> ComplexArray:
    sw = _is(grid, factors, **kw)
    if gen_v is not None:
        sw.set_gen_v(gen_v)
    sw.compute()
    return sw.V_results.to_numpy()


F1 = np.linspace(0.95, 1.05, 7)
F2 = np.linspace(1.04, 0.96, 7)


def test_is_repeated_compute_reuses_the_driver(ieee14_base_case, solver_atol):
    grid = ieee14_base_case["grid"]
    sw = _is(grid, F1)
    sw.compute()
    V1 = sw.V_results.to_numpy()
    sw.compute()
    assert _session(sw).driver_build_counter == 1
    assert sw.timings.t_analysis_ms == 0.0
    _assert_same(sw.V_results.to_numpy(), V1, 1e-3 * solver_atol)


def test_is_new_injections_same_count_keep_the_driver(ieee14_base_case, solver_atol):
    """The common loop: new injections every call, same scenario count."""
    grid = ieee14_base_case["grid"]
    sw = _is(grid, F1)
    sw.compute()
    sw.set_injections_from_elements(*_injections(grid, F2))
    sw.compute()
    assert _session(sw).driver_build_counter == 1
    assert sw.timings.t_analysis_ms == 0.0
    V = sw.V_results.to_numpy()
    _assert_same(V, _is_V(grid, F2), 1e-3 * solver_atol)
    assert np.abs(V - _is_V(grid, F1)).max() > 1e3 * solver_atol   # really moved


def test_is_new_gen_v_keeps_the_driver(ieee14_base_case, solver_atol):
    grid = ieee14_base_case["grid"]
    n_gen = len(grid.get_generators())
    gen_v = np.full((len(F1), n_gen), np.nan)
    gen_v[:, 0] = np.linspace(1.0, 1.06, len(F1))
    sw = _is(grid, F1)
    sw.compute()
    sw.set_gen_v(gen_v)
    sw.compute()
    assert _session(sw).driver_build_counter == 1
    _assert_same(sw.V_results.to_numpy(), _is_V(grid, F1, gen_v=gen_v), 1e-3 * solver_atol)


@pytest.mark.parametrize("linear_solver", ["cudss", "own_lu"])
def test_is_continuous_reuses_the_driver(ieee14_base_case, solver_atol, linear_solver):
    """The continuous schedule keeps its driver too: 3 slots for 7 rows (refills)
    and a tail of 1-slot groups (compaction, own LU's active prefix), run again
    as is, with new injections and with new gen_v -- each run what a fresh
    session gives, iteration counts included."""
    grid = ieee14_base_case["grid"]
    n_gen = len(grid.get_generators())
    gen_v = np.full((len(F1), n_gen), np.nan)
    gen_v[:, 0] = np.linspace(1.0, 1.06, len(F1))
    kw = dict(scheduling="continuous", linear_solver=linear_solver)

    def make(factors: ArrayLike) -> InjectionSweepGPU:
        sw = _is(grid, factors, **kw)
        sw.cudss_tail = {"nb_groups": 2, "group_size": 1}
        return sw

    def fresh(factors: ArrayLike, gv: FloatArray | None) -> tuple[ComplexArray, NDArray[Any]]:
        sw = make(factors)
        if gv is not None:
            sw.set_gen_v(gv)
        sw.batch_size = 3
        sw.compute()
        return sw.V_results.to_numpy(), np.asarray(_session(sw).get_row_iterations())

    sw = make(F1)
    for factors, gv in ((F1, None), (F1, None), (F2, None), (F2, gen_v), (F1, gen_v)):
        sw.set_injections_from_elements(*_injections(grid, factors))
        if gv is not None:
            sw.set_gen_v(gv)
        sw.batch_size = 3
        sw.compute()
        V_ref, it_ref = fresh(factors, gv)
        _assert_same(sw.V_results.to_numpy(), V_ref, 1e-3 * solver_atol)
        np.testing.assert_array_equal(np.asarray(_session(sw).get_row_iterations()), it_ref)
    assert _session(sw).driver_build_counter == 1
    assert sw.timings.t_analysis_ms == 0.0
    assert sw.timings.n_tail_rounds > 0   # the tail ran on the reused driver


def test_is_hot_gen_v_moves_voltage_control_columns(solver_atol):
    """A hot run's new gen_v may drive other VoltageControl groups than the
    last one (or none): the live source must re-derive its group columns,
    not only re-upload the values, or a remote set-point is dropped / a
    stale one kept."""
    from gpusim2grid._gpusim2grid import have_ls2g_bridge
    if not have_ls2g_bridge:
        pytest.skip("VoltageControl needs the lightsim2grid C++ bridge")
    from tests.python.helpers.gen_v_regulated_bus import GEN_REMOTE, _remote_case14
    grid, _ = _remote_case14()
    n_gen = len(grid.get_generators())
    F = np.linspace(0.98, 1.02, 3)
    remote = np.full((len(F), n_gen), np.nan)
    remote[:, GEN_REMOTE] = [1.03, 1.045, 1.055]
    local = np.full((len(F), n_gen), np.nan)
    local[:, 0] = 1.02
    sw = _is(grid, F, nb_iter=20)
    for gen_v in (local, remote, local):
        sw.set_gen_v(gen_v)
        sw.compute()
        _assert_same(sw.V_results.to_numpy(), _is_V(grid, F, gen_v=gen_v, nb_iter=20),
                     1e-3 * solver_atol)
    assert _session(sw).driver_build_counter == 1


def test_is_hot_gen_v_drives_remote_regulators(solver_atol):
    """gen_v columns that drive a VoltageControl group (a remote regulator), brought
    in, changed or dropped on a reused driver: the group set-points follow them, as
    on a fresh session. The live source used to keep the group map of its first
    build: a hot run ignored a remote column it did not have then, and applied the
    old map to a new set of columns."""
    from gpusim2grid import InjectionSweepGPU
    from gpusim2grid._gpusim2grid import have_ls2g_bridge
    if not have_ls2g_bridge:
        pytest.skip("VoltageControl needs the lightsim2grid C++ bridge")
    from tests.python.helpers.gen_v_regulated_bus import GEN_REMOTE, NB_ITER, REG_BUS, TOL, _remote_case14
    model, V0 = _remote_case14()
    sn = model.get_sn_mva()
    S = np.asarray(model.get_Sbus_solver())
    n, n_bus, n_gen = 2, S.shape[0], len(model.get_generators())
    p, q = np.tile(S.real * sn, (n, 1)), np.tile(S.imag * sn, (n, 1))
    reg = int(np.asarray(model.id_me_to_ac_solver())[REG_BUS])
    base_reg = abs(np.asarray(V0)[REG_BUS])      # the group's own set-point
    LOCAL = 0                                   # gen 0 holds its own (PV) bus
    local_bus = int(np.asarray(model.id_me_to_ac_solver())[model.get_generators()[LOCAL].bus_id])
    remote_v, local_v = np.array([1.03, 1.055]), np.array([1.03, 1.05])
    remote_v2 = np.array([1.04, 1.02])
    atol = 10 * solver_atol

    def gv(remote: FloatArray | None = None, local: bool = False) -> FloatArray:
        g = np.full((n, n_gen), np.nan)
        if remote is not None:
            g[:, GEN_REMOTE] = remote
        if local:
            g[:, LOCAL] = local_v
        return g

    def build(gen_v: FloatArray | None = None) -> InjectionSweepGPU:
        sw = InjectionSweepGPU(model, nb_iter=NB_ITER, tol_base=TOL, batch_size=4)
        sw.set_injections(p, q, sn)
        if gen_v is not None:
            sw.set_gen_v(gen_v)
        sw.compute()
        return sw

    def V(sw: InjectionSweepGPU) -> ComplexArray:
        return sw.solver.V_results.to_numpy().reshape(n, n_bus)

    def hot(sw: InjectionSweepGPU, gen_v: FloatArray) -> ComplexArray:
        sw.set_gen_v(gen_v)
        sw.batch_size = 4
        sw.compute()
        assert _session(sw).driver_build_counter == 1   # the reused driver is what is tested
        _assert_same(V(sw), V(build(gen_v)), solver_atol)
        return V(sw)

    assert not np.any(np.isclose(remote_v, base_reg, atol=1e-3))   # a move to see
    assert not np.any(np.isclose(remote_v2, remote_v, atol=1e-3))

    # the first build had no gen_v at all: the remote column brought in
    sw = build()
    Vh = hot(sw, gv(remote_v))
    np.testing.assert_allclose(np.abs(Vh[:, reg]), remote_v, atol=atol)

    # the first build had the remote column only: more columns, the remote one
    # changed, then dropped (the group goes back to its own set-point)
    sw = build(gv(remote_v))
    Vh = hot(sw, gv(remote_v, local=True))
    np.testing.assert_allclose(np.abs(Vh[:, reg]), remote_v, atol=atol)
    np.testing.assert_allclose(np.abs(Vh[:, local_bus]), local_v, atol=atol)
    Vh = hot(sw, gv(remote_v2, local=True))
    np.testing.assert_allclose(np.abs(Vh[:, reg]), remote_v2, atol=atol)
    Vh = hot(sw, gv(local=True))
    np.testing.assert_allclose(np.abs(Vh[:, reg]), base_reg, atol=atol)
    np.testing.assert_allclose(np.abs(Vh[:, local_bus]), local_v, atol=atol)


def test_is_row_count_change_rebuilds(ieee14_base_case, solver_atol):
    grid = ieee14_base_case["grid"]
    sw = _is(grid, F1)
    sw.compute()
    F3 = np.linspace(0.98, 1.02, 11)
    sw.set_injections_from_elements(*_injections(grid, F3))
    sw.compute()
    assert _session(sw).driver_build_counter == 2
    _assert_same(sw.V_results.to_numpy(), _is_V(grid, F3), 1e-3 * solver_atol)


def test_is_downloads_are_exact(ieee14_base_case):
    grid = ieee14_base_case["grid"]
    sw = _is(grid, F1)
    sw.compute()
    np.testing.assert_array_equal(sw.V_results.to_numpy(), _device_V(sw))


def test_download_spans_several_staging_chunks():
    """> 2 MB of voltages: several chunks through both staging halves."""
    import warnings

    import pandapower.networks as pn
    from lightsim2grid.lightsim2grid_cpp import AlgorithmType
    from lightsim2grid.network import init_from_pandapower

    from gpusim2grid import InjectionSweepGPU
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = init_from_pandapower(pn.case1354pegase())
    grid.change_algorithm(AlgorithmType.NR_KLU)
    n = grid.get_bus_vn_kv().shape[0]
    assert grid.ac_pf(grid.dc_pf(np.ones(n, dtype=complex), 1, 1e-6), 30, 1e-8).shape[0] == n
    sw = InjectionSweepGPU(grid)
    f = np.linspace(0.99, 1.01, 300)
    sw.set_injections_from_elements(*_injections(grid, f))
    sw.compute()
    V = sw.V_results.to_numpy()
    assert V.nbytes > 3 * (2 << 20)
    np.testing.assert_array_equal(V, _device_V(sw))
