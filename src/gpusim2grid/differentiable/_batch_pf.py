# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
BatchPowerFlow — batched, differentiable AC power flow for PyTorch, driven
by the same per-element inputs as lightsim2grid's ``ScenarioSweep``.

    pf = BatchPowerFlow.from_lsgrid(grid, nb_iter=6)
    V  = pf(load_p=..., load_q=..., gen_p=..., gen_v=...,
            line_status=..., trafo_status=..., gen_status=...)   # complex (n_scen, n_bus)

Every input is a ``(n_scenarios, n_elements)`` tensor (or ``None`` = the
grid's own base-case value in every row); row ``i`` is one independent
scenario: its own injections, its own voltage set-points and its own set of
disconnected branches and generators (``line_status`` / ``trafo_status`` /
``gen_status`` are boolean masks with **True = connected**, grid2op's
convention; a row trips the elements whose mask is False). The whole batch
is solved in ONE GPU pass by a :class:`gpusim2grid.ScenarioSweepGPU` session
that this object keeps alive, so consecutive calls with the same number of
rows reuse everything: no cuDSS analysis, no first factorization, no
re-upload of the grid, only the new rows move to the device (see
``ScenarioSweepGPU.driver_build_counter``).

Differentiable inputs: ``load_p``, ``load_q``, ``gen_p`` (through Sbus) and
``gen_v`` (through the seeded voltage magnitude). ``line_status`` /
``trafo_status`` / ``gen_status`` are discrete and carry no gradient.

A row asking one bus for two different magnitudes -- two connected
generators on that bus, both with a non-NaN ``gen_v``, set-points further
apart than ``gen_v_conflict_tol`` -- is infeasible (|V| at a bus is unique)
and comes back NOT SIMULATED like an islanded row: NaN voltage, zero
gradient, ``get_disconnected()`` = 1 (``ScenarioSweepGPU`` reports the same
through ``set_skipped_rows``; lightsim2grid's own ``set_vm`` would silently
let the last column win). Co-located generators with the *same* set-point
are fine and both report the bus gradient.

Generator contingencies (``gen_status``) are lightsim2grid's
``ScenarioSweep.set_contingency_gens`` (see ``ScenarioSweepGPU``): a
disconnected generator's P leaves Sbus (and the target Q of a non
voltage-regulating one), the distributed slack is re-weighted without it,
and when the LAST generator locally regulating a bus is off that bus turns
PV->PQ for that row only. Structurally, every bus that can flip in some row
gets a reserved Vm column + Q equation (the session rebuilds its base state
whenever that set changes: one cuDSS analysis, a cold driver); rows where
such a bus is still PV identity-pin its Q row. For the gradient this means:
the ``gen_p`` / ``gen_v`` of a disconnected generator get 0 (its ``gen_v``
is passed to the session as NaN, "keep the base voltage", so it can never
clobber a still-connected co-located generator's set-point either); on a
row where a bus is released, ``load_q`` at that bus has a gradient and the
``gen_v`` of any generator there has none (the set-point is only an NR start
value); on a row where a reserved bus is still PV, the batched adjoint drops
the frozen Q equation's component of λ (``zero_identity_rows_kernel``) so it
is neither reported as a Q gradient nor contracted into the neighbours'
``gen_v`` gradients -- with that, λ restricted to the live equations is
exactly the bare system's.

Call-to-call state: a call without ``line_status``/``trafo_status`` (or
without ``gen_status``) after one that had them explicitly resets the
session's topology (an all-empty trip list per row; a warm source rebuild)
or generator mask (an all-False mask, which also releases the reserved
structure: a cold rebuild). So the same inputs always give the same answer
whatever the previous call was -- verified in
``tests/python/differentiable/test_batch_power_flow.py``.

Adjoint math (batched)
----------------------
Each row ``s`` solves ``G(x_s; Sbus_s, Vm_s) = 0`` -- Newton-Raphson on the
augmented system lightsim2grid poses (see ``_power_flow_op.py``) -- and
returns ``V_s`` (a function of the unknowns ``x_s`` and, at Vm-fixed buses,
of the set-point directly). With the code Jacobian ``J_s = dS_calc/dx``
(positive diagonal, see ``_power_flow_op.py`` for the sign discussion):

    x̄_s   = projection of ḡV_s onto the theta / Vm unknowns
            (theta_col_of_bus / vm_col_of_bus maps, same formulas as the
            single-system op, vectorised over rows)
    λ_s    = J_sᵀ⁻¹ x̄_s                    (batched cuDSS solve of the
                                            explicitly transposed system)
    Sbus̄_s = +λ_s  gathered by p_row_of_bus / q_row_of_bus (real / imag)

then autograd maps Sbus̄ back to ``load_p`` / ``load_q`` / ``gen_p`` through
the (affine, natively differentiable) element→bus assembly done in torch.

For ``gen_v``: a Vm-fixed bus ``k`` keeps ``|V_k| = gen_v`` throughout the
solve, so ``V_k = gen_v · e^{jθ_k*}`` with ``θ_k*`` (and every other unknown)
depending on ``gen_v`` through ``G``. Hence

    ḡ(gen_v)_k = Re( e^{-jθ_k} · ḡV_k )            (direct term, Python side)
               - λ_s · ∂S_calc/∂Vm_k               (indirect term,
                                                     gen_v_adjoint_kernel)

where ``∂S_calc/∂Vm_k`` is the dS/dVm column ``fill_J`` never stores for a
Vm-fixed bus, evaluated on the row's own patched Ybus. The minus sign is the
implicit-function sign: ``dx/dVm_k = -J⁻¹ ∂S_calc/∂Vm_k``.

A generator regulating a bus a VoltageControl group holds (a remote
regulator: ``regulated_bus_id`` differs from its own bus) does not fix any
``|V|``: its set-point is the group's ``v_set`` in the bordered equation
``F_v = |V_reg| + Σ s·Q_c − v_set = 0``. ``∂F_v/∂v_set = −1``, the same sign an
injection has in its P/Q row, so its gradient is ``λ`` at that group's
voltage row (0 on a row where ``handle_disconnected_grid`` stranded every
controller of the group: its row then no longer contains ``v_set``; 0 for a
group holding an SVC or an
hvdc station, whose set-point no batch moves).

Tied set-points: generators regulating the same bus must agree on a row (a
bus has one magnitude, a group one ``v_set``; rows that don't are NOT
SIMULATED), so only the derivative ALONG the tie exists. It is split equally
between the columns that actually apply on that row (non-NaN, not taken out by
``gen_status``) -- they sum to it, as ``lightsim2grid``'s ``get_gen_v_share``.

Only generators whose ``gen_v`` reaches the solve get a non-zero gradient
(``InjectionElements.gen_v_bus``: connected, voltage regulation on, not
treated as off, keyed on the REGULATED bus); a non-regulating generator
co-located with a regulating one gets 0 and never conflicts; a NaN entry (=
"keep the base-case set-point") gets 0.

``redistribute_slack`` (lightsim2grid PR #216, ``ScenarioSweepGPU``'s option
of the same name): what a row loses -- the generators ``gen_status`` takes out,
the island ``handle_disconnected_grid`` masks, and the imbalance its own
``load_p`` / ``gen_p`` create against the grid's set-points -- is shared on the remaining
slack units BEFORE the solve, OpenLoadFlow-style (clamped to ``[min_p,
max_p]``, a clamped unit leaving that row's slack). Here the pre-pass runs in
the forward itself, so that its correction is part of the autograd graph: the
lost power and the units' set-points are torch expressions of ``load_p`` /
``gen_p``, the OLF loop runs on the host to decide which units end up clamped,
and the correction is rebuilt in torch with that set fixed -- exact values
from the host, and the exact derivative of the (piecewise-linear) pre-pass: a
free unit moves by ``w_k / W_free · (lost − Σ_clamped ΔP_j)``, a unit clamped
to a bound sits there whatever its set-point. With the clamped set fixed, the
free units absorb what was lost in proportion to their weights -- what the
Newton slack, which has the same free units and weights, would do anyway -- so
the lost power itself (a disconnected generator's ``gen_p``, a masked island's
injections) has a zero local derivative, and a clamped unit's own ``gen_p``
moves nothing at all (with a constant correction it would move the state as
any participant does). The derivative is one-sided where a small change would
make a unit reach or leave a bound.

Row bookkeeping: the session works in *active-slot* order (rows the
connectivity pre-check drops are compacted out); all of that stays in C++
(``solve_JT_batch_dlpack`` takes and returns ORIGINAL row order). Dropped rows
are NaN in ``V`` and get a zero gradient; callers mask them out of the loss.

Lazy Jᵀ: nothing adjoint-related is built until the first ``backward()``,
which creates the transposed pattern + J→Jᵀ position map, the buffers and a
second cuDSS batch context (one ANALYSIS + one FACTORIZATION). Every later
backward only permutes the values, REFACTORIZES (once per new forward) and
SOLVES.

Jacobian lifetime: by default backward reads the converged Jacobians (and,
for ``gen_v``, the patched Ybus values) straight from the session's chunk
buffers, which the *next* forward overwrites. A ``run_counter`` guard turns a
forward→forward→backward(first) pattern into a clear error; pass
``snapshot_jacobian=True`` to clone those buffers in every forward instead
(one D2D copy of ``capacity x nnz_J`` reals and ``capacity x nnz_Y``
complex, kept until backward). A snapshot still needs the session's *batch
source* of its own forward (the active-slot map, the identity-row masks, the
pinned rows all live there and are read at backward time): another forward
in between may change the injections / ``gen_v`` (hot path) but not the
topology or generator mask (``source_build_counter`` guard).

Outer loops: ``from_lsgrid(outer_loops=True)`` runs the grid's own outer loops on every
row (a grid solved with lightsim2grid's ``NROuter_*`` / ``NROuterDist_*``; continuous
scheduling), and the gradient is lightsim2grid's through them: the one of each row's
LAST inner solve, every decision of its loops held -- a bus they switched PQ stays PQ, a
controller they hold stays held, a tap stays where they left it, a unit the distributed
slack parked stays at its bound. When a row leaves its slot, the per-slot state its last
Jacobian was built with is kept on the device (the pins, held controllers, hvdc regimes,
slack weights, the transformer / shunt control state and the blocks it stamped in Ybus),
and the backward puts it back before refilling J. What J does not say comes from the
session's per-row outer results: a switched-PQ bus' generators and a group that lost its
set-point get no ``gen_v`` gradient; a generator the distributed slack holds at a bound
gets no ``gen_p`` gradient (one already beyond its bound keeps its own); a generator
frozen at a limit of its capability curve adds that slope (its reactive output follows its
target P). ``compute_flows`` uses the taps the loops settled on. It is the derivative of
the whole run wherever a small enough change flips no decision. With ``NROuter_*`` and
``DistributedSlack``, the loop moves the targets between Newton solves: the gradient is
then the single-slack one of the last solve (every change of the balance on the reference
bus), as lightsim2grid's; ``NROuterDist_*`` carries the distributed slack in J, and its
gradient with it. With ``redistribute_slack``, what a row loses (measured here in torch, as
above) is handed to its DistributedSlack loop, which shares it before the row's first solve
(lightsim2grid's batch does the same), and the gradient takes that share as a constant.
Around a distributed-slack Newton that is exact: the units that stay free take it by the
Newton's own weights, so it moves nothing the slack would not; a unit the share puts at a
bound is parked there and gets no ``gen_p`` gradient, as one the Newton's share parks. With
``NROuter_*`` it is the single-slack convention above.

Scheduling: ``scheduling="continuous"`` (``from_lsgrid``) solves the rows in
``batch_size`` slots (default ``n_scen``), each row leaving as soon as its
residual is below ``tol`` (``nb_iter`` is then each row's budget; see
``ScenarioSweepGPU``). Rows leave at different rounds, so no buffer ever
holds every row's Jacobian, and none is kept: the backward rebuilds them,
``batch_size`` rows at a time, from the converged ``V`` and the session's
batch source (a row's Jacobian depends on nothing else -- its patched Ybus,
its slack weights and its masked / pinned rows all come from the source),
then solves Jᵀ chunk by chunk. Nothing is copied in the forward and nothing
but ``V`` is kept until the backward, whatever ``n_scen``; the extra cost is
one reload + Jacobian fill per ``batch_size`` rows in each backward. With
``snapshot_jacobian=True`` the snapshot is just ``V``, but any forward may change
the batch source the backward reads (a hot one too: the slack weights follow
the injections), so a backward must come before the next forward in both modes (and
``torch.autograd.gradcheck``, which runs several forwards first, cannot be used: check with
central differences).
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Any, Literal, TypedDict, cast

import numpy as np
import torch
from torch import Tensor

from .. import _gpusim2grid as _cpp
from .._ls2g_utils import GEN_V_CONFLICT_TOL, extract_branch_data, gen_v_driven_columns
from .._outer_loops import OuterLoopsBackend
from .._typing import ArrayLike, BoolArray, IntArray, LSGrid, NDArray
from ..scenario_sweep.gpu_facade import ScenarioSweepGPU
from ._flows import compute_flows as _compute_flows_torch

if TYPE_CHECKING:
    from typing_extensions import CapsuleType

    from .._gpusim2grid import BatchTimings, MatchingAlg, PivotEpsilonAlg, ReorderingAlg
    from .._options import (
        CudssTailArg,
        DiagnosticsArg,
        DiagnosticsReport,
        OptionsReport,
        OwnLuOptionsArg,
        OwnLuTailArg,
    )
    from .._typing import IntLike
    from ..contingency_analysis._scheduling import SchedulingArg
    from ..enums import (
        LinearSolverKindLike,
        MatchingAlgorithmLike,
        OuterLoopsBackendLike,
        PivotEpsilonAlgorithmLike,
        PrecisionLike,
        ReorderingAlgorithmLike,
        StrategyLike,
    )
    from ..scenario_sweep import _ScenarioSweepSolver

#: what a forward input may be: a tensor, or anything ``np.asarray`` takes
_Input = Tensor | ArrayLike
#: the taps the outer loops settled on in one forward: (n_scen, rows, branch columns,
#: (k, 4) complex blocks yff / yft / ytf / ytt), see ``compute_flows``
_MovedTaps = tuple[int, Tensor, Tensor, Tensor]
_TapsKey = tuple[int, tuple[int, ...]]
_TapsTable = dict[_TapsKey, "tuple[weakref.ref[Tensor], _MovedTaps | None]"]


class _SlackUnits(TypedDict):
    """The ``redistribute_slack`` participants (lightsim2grid's SlackRedistributionData)."""

    n: int
    is_gen: Tensor
    el_id: Tensor
    bus: Tensor
    weight: Tensor
    target: Tensor
    weight_np: NDArray[np.float64]
    min_np: NDArray[np.float64]
    max_np: NDArray[np.float64]
    gen_in_grid: Tensor
    shunt: Tensor
    base_p_mw: float


def _drop_outer_taps(table: _TapsTable, key: _TapsKey, ref: weakref.ref[Tensor]) -> None:
    """weakref.finalize of a forward output: forget its taps (unless a newer output took the key)"""
    entry = table.get(key)
    if entry is not None and entry[0] is ref:
        del table[key]


__all__ = ["BatchPowerFlow"]


class BatchPowerFlow:
    """Batched differentiable AC power flow (see the module docstring).

    Build it with :meth:`from_lsgrid`; call it like a function (or use
    :meth:`forward`).
    """

    _sweep: ScenarioSweepGPU
    _solver: _ScenarioSweepSolver
    snapshot_jacobian: bool
    batch_size: int | None
    gen_v_conflict_tol: float
    _dev: torch.device
    _rdtype: torch.dtype
    _cdtype: torch.dtype
    sn_mva: float
    n_bus: int
    n_load: int
    n_gen: int
    n_line: int
    n_trafo: int
    n_branch: int
    n_shunt: int
    _const_re: Tensor
    _const_im: Tensor
    _gen_sel: Tensor
    _gen_bus_sel: Tensor
    _load_sel: Tensor
    _load_bus_sel: Tensor
    _gen_bus_all: Tensor
    _gen_v_bus_all: Tensor
    _gen_v_bus_np: NDArray[np.int32]
    _is_vm_fixed: Tensor
    _vc_group_np: NDArray[np.int64]
    _vc_group: Tensor
    _vc_v_row: Tensor
    _vc_pinned_np: NDArray[np.float64]
    _vc_pinned: Tensor
    _gen_q_off: Tensor | None
    _load_p_base: Tensor
    _load_q_base: Tensor
    _gen_p_base: Tensor
    _branch_from: Tensor
    _branch_to: Tensor
    _yff: Tensor
    _yft: Tensor
    _ytf: Tensor
    _ytt: Tensor
    _bus_vn_kv: Tensor
    _redistribute_slack: bool
    _rd: _SlackUnits | None
    _rd_masks: tuple[Tensor, Tensor, Tensor | None] | None
    _pending_ext_sat: list[list[int]] | Literal["clear"] | None
    _ext_sat_in_session: bool
    _pending_ext_lost: list[float] | Literal["clear"] | None
    _ext_lost_in_session: bool
    _last_n_scen: int | None
    _last_cap: int | None
    _topology_mask: Tensor | None
    _topology_in_session: bool
    _topology_rows: int | None
    _pending_topology: list[list[int]] | None
    _pending_topology_mask: Tensor | None
    _gen_v_in_session: bool
    _gen_off_mask: Tensor | None
    _shunt_off_mask: Tensor | None
    _shunt_off_in_session: bool
    _shunt_off_rows: int | None
    _pending_shunt_off: BoolArray | None
    _pending_shunt_off_mask: Tensor | None
    _load_off_mask: Tensor | None
    _load_off_in_session: bool
    _load_off_rows: int | None
    _pending_load_off: BoolArray | None
    _pending_load_off_mask: Tensor | None
    _gen_off_in_session: bool
    _gen_off_rows: int | None
    _pending_gen_off: BoolArray | None
    _pending_gen_off_mask: Tensor | None
    _released: Tensor | None
    _outer_taps: _TapsTable
    _skip_in_session: bool
    _pending_skip: BoolArray | Literal["clear"] | None
    _driven: Tensor
    _shared_cols: Tensor | None
    _shared_bus: Tensor        # set when _shared_cols is not None
    _pinned_ref: Tensor        # set when _shared_cols is not None

    def __init__(self, sweep: ScenarioSweepGPU, *, snapshot_jacobian: bool = False,
                 gen_v_conflict_tol: float = GEN_V_CONFLICT_TOL, batch_size: int | None = None) -> None:
        if sweep._elements is None:
            raise ValueError(
                "BatchPowerFlow needs a ScenarioSweepGPU built from a lightsim2grid "
                "grid (explicit-array/tuple mode has no loads/generators to map).")
        self._sweep = sweep
        self._solver = sweep.solver                 # _ScenarioSweepSolver
        self._solver.fixed_batch_capacity = True    # chunked: always one chunk (adjoint)
        self.snapshot_jacobian = bool(snapshot_jacobian)
        self.batch_size = batch_size
        self.gen_v_conflict_tol = float(gen_v_conflict_tol)

        self._dev = torch.device("cuda", _device_index(sweep))
        self._rdtype = torch.float32 if bool(_cpp.is_fp32) else torch.float64
        self._cdtype = torch.complex64 if bool(_cpp.is_fp32) else torch.complex128

        el = sweep._elements
        dev, rdt = self._dev, self._rdtype
        # a lightsim2grid snapshot (extract_injection_elements) fills every optional field
        load_bus = cast("IntArray", el.load_bus)
        gen_v_bus = cast("IntArray", el.gen_v_bus)
        sn = float(el.sn_mva)
        self.sn_mva = sn
        self.n_bus = int(el.n_bus)
        self.n_load = int(el.n_load)
        self.n_gen = int(el.n_gen)
        grid = cast("LSGrid", sweep._grid)   # a grid, as the elements are
        self.n_line = len(grid.get_lines())
        self.n_trafo = len(grid.get_trafos())
        self.n_branch = self.n_line + self.n_trafo
        self.n_shunt = len(grid.get_shunts())

        # Element -> bus assembly (mirrors _ls2g_utils.build_bus_injections):
        # Sbus_pu = const + Σ gen_p/sn − Σ (load_p + j load_q)/sn.
        self._const_re = torch.as_tensor(np.ascontiguousarray(el.const_mw.real) / sn, dtype=rdt, device=dev)
        self._const_im = torch.as_tensor(np.ascontiguousarray(el.const_mw.imag) / sn, dtype=rdt, device=dev)
        self._gen_sel = torch.as_tensor(np.asarray(el.gen_sel, dtype=np.int64), device=dev)
        self._gen_bus_sel = torch.as_tensor(np.asarray(el.gen_bus[el.gen_sel], dtype=np.int64), device=dev)
        self._load_sel = torch.as_tensor(np.asarray(el.load_sel, dtype=np.int64), device=dev)
        self._load_bus_sel = torch.as_tensor(np.asarray(load_bus[el.load_sel], dtype=np.int64), device=dev)
        self._gen_bus_all = torch.as_tensor(np.asarray(el.gen_bus, dtype=np.int64), device=dev)
        # bus each gen_v set-point writes (-1: none; see InjectionElements.gen_v_bus)
        self._gen_v_bus_all = torch.as_tensor(np.asarray(gen_v_bus, dtype=np.int64), device=dev)
        self._gen_v_bus_np = np.ascontiguousarray(gen_v_bus, dtype=np.int32)
        self._is_vm_fixed = torch.as_tensor(self._solver.is_vm_fixed_bus, device=dev)
        # VoltageControl: group regulating each bus (-1: none), each group's
        # bordered voltage row, and the groups whose v_set is pinned by a member
        # without a gen_v column (SVC / hvdc station)
        self._vc_group_np = np.asarray(self._solver.vc_group_of_bus, dtype=np.int64)
        self._vc_group = torch.as_tensor(self._vc_group_np, device=dev)
        self._vc_v_row = torch.as_tensor(np.asarray(self._solver.vc_v_row_of_group, dtype=np.int64),
                                         device=dev)
        self._vc_pinned_np = np.asarray(self._solver.vc_pinned_v_set, dtype=np.float64)
        self._vc_pinned = torch.as_tensor(np.isfinite(self._vc_pinned_np), device=dev)
        # Generator contingencies (build_bus_injections' gen_off correction):
        # the target Q of a NON-regulating generator sits inside const_mw and
        # leaves with it. Older snapshots (no reactive data) cannot do this.
        if el.gen_target_q_mvar is not None and el.gen_vreg_on is not None:
            q_off = np.where(np.asarray(el.gen_vreg_on, dtype=bool), 0.0,
                             np.asarray(el.gen_target_q_mvar, dtype=np.float64))
            self._gen_q_off = torch.as_tensor(q_off, dtype=rdt, device=dev)
        else:
            self._gen_q_off = None

        # Base-case per-element values: what a ``None`` input means.
        self._load_p_base = torch.tensor(np.array(el.load_p_base), dtype=rdt, device=dev)
        self._load_q_base = torch.tensor(np.array(el.load_q_base), dtype=rdt, device=dev)
        self._gen_p_base = torch.tensor(np.array(el.gen_p_base), dtype=rdt, device=dev)

        # Branch data for compute_flows() (lines-then-trafos, solver numbering).
        (b_from, b_to, yff, yft, ytf, ytt, vn_kv, _sn), _, _ = extract_branch_data(grid)
        self._branch_from = torch.as_tensor(np.asarray(b_from, dtype=np.int64), device=dev)
        self._branch_to = torch.as_tensor(np.asarray(b_to, dtype=np.int64), device=dev)
        self._yff = torch.as_tensor(np.asarray(yff), dtype=self._cdtype, device=dev)
        self._yft = torch.as_tensor(np.asarray(yft), dtype=self._cdtype, device=dev)
        self._ytf = torch.as_tensor(np.asarray(ytf), dtype=self._cdtype, device=dev)
        self._ytt = torch.as_tensor(np.asarray(ytt), dtype=self._cdtype, device=dev)
        self._bus_vn_kv = torch.as_tensor(np.asarray(vn_kv), dtype=rdt, device=dev)

        # redistribute_slack (see the module docstring): off until asked for.
        self._redistribute_slack = False
        self._rd = None                 # the slack participants, as tensors
        self._rd_masks = None           # (masked, dropped, topology mask they were built from)
        self._pending_ext_sat = None    # per-row saturated units for the session, or "clear"
        self._ext_sat_in_session = False
        self._pending_ext_lost = None   # outer loops: per-row lost MW for the session, or "clear"
        self._ext_lost_in_session = False

        # Call-to-call state.
        self._last_n_scen = None
        self._last_cap = None
        # The *_mask attributes describe what the session actually holds: they
        # are only updated by the op once the session accepted the pending
        # value, so a call that raises in between cannot leave them claiming
        # a topology / generator mask the session never received.
        self._topology_mask = None      # (n_scen, n_branch) bool, True = tripped
        self._topology_in_session = False
        self._topology_rows = None      # row count of the trip list the session holds
        self._pending_topology = None   # ragged list to hand to the session on the next run
        self._pending_topology_mask = None  # _topology_mask once _pending_topology is set
        self._gen_v_in_session = False
        self._gen_off_mask = None       # (n_scen, n_gen) bool, True = disconnected
        # the shunt mask, same contract as the generator one
        self._shunt_off_mask = None
        self._shunt_off_in_session = False
        self._shunt_off_rows = None
        self._pending_shunt_off = None
        self._pending_shunt_off_mask = None
        # ... and the load mask, which only the outer loops' row view reads
        self._load_off_mask = None
        self._load_off_in_session = False
        self._load_off_rows = None
        self._pending_load_off = None
        self._pending_load_off_mask = None
        self._gen_off_in_session = False
        self._gen_off_rows = None       # row count of the mask the session holds
        self._pending_gen_off = None    # mask to hand to the session on the next run
        self._pending_gen_off_mask = None   # _gen_off_mask once _pending_gen_off is set
        self._released = None           # (n_scen, n_bus) bool of the last run, or None
        # outer loops: the taps each live forward output's rows settled on, keyed by that V
        # (see _register_outer_taps)
        self._outer_taps = {}
        self._skip_in_session = False
        self._pending_skip = None       # (n_scen,) bool ndarray, or "clear"
        # Columns the session drives (their regulated bus is Vm-fixed, or held by
        # a VoltageControl group), and among them the ones that can conflict:
        # sharing their regulated bus with another driven column, or regulating
        # a bus whose group set-point is pinned.
        gb = np.asarray(gen_v_bus, dtype=np.int64)
        driven = gen_v_driven_columns(gb, self._solver.is_vm_fixed_bus, self._vc_group_np)
        self._driven = torch.as_tensor(driven, device=dev)
        _, inv, cnt = np.unique(gb[driven], return_inverse=True, return_counts=True)
        shared = np.zeros(driven.size, dtype=bool)
        shared[np.flatnonzero(driven)[cnt[inv] > 1]] = True
        ref = np.full(self.n_bus, np.nan)
        grp_of_col = np.where(driven, self._vc_group_np[np.clip(gb, 0, None)], -1)
        if self._vc_pinned_np.size:
            pinned_col = (grp_of_col >= 0) & np.isfinite(
                self._vc_pinned_np[np.clip(grp_of_col, 0, None)])
            shared |= pinned_col
            ref[gb[pinned_col]] = self._vc_pinned_np[grp_of_col[pinned_col]]
        cols = np.flatnonzero(shared)
        self._shared_cols = torch.as_tensor(cols, device=dev) if cols.size else None
        if self._shared_cols is not None:
            self._shared_bus = torch.as_tensor(gb[cols], device=dev)
            self._pinned_ref = torch.as_tensor(ref, dtype=rdt, device=dev)

    # ------------------------------------------------------------------ build
    @classmethod
    def from_lsgrid(cls, grid: LSGrid, *, nb_iter: int = 4, handle_disconnected_grid: bool = False,
                    strategy: StrategyLike = "direct_refactor_every", snapshot_jacobian: bool = False,
                    device: int | str | None = None,
                    reordering_alg: ReorderingAlgorithmLike | ReorderingAlg | None = None,
                    matching_alg: MatchingAlgorithmLike | MatchingAlg | None = None,
                    pivot_epsilon_alg: PivotEpsilonAlgorithmLike | PivotEpsilonAlg | None = None,
                    ir_n_steps: IntLike = 0, linear_solver: LinearSolverKindLike | None = None,
                    linear_solver_options: OwnLuOptionsArg = None, diagnostics: DiagnosticsArg = None,
                    cudss_tail: CudssTailArg = None, own_lu_tail: OwnLuTailArg = None,
                    use_distributed_slack: bool = True, scaling_max_voltage_change: bool | None = None,
                    max_dVa: float | None = None, max_dVm: float | None = None,
                    init_from_n_powerflow: bool = True, max_iter_base: int = 10, tol_base: float = 1e-8,
                    precision: PrecisionLike | None = None, gen_v_conflict_tol: float = GEN_V_CONFLICT_TOL,
                    redistribute_slack: bool = False, scheduling: SchedulingArg | None = None,
                    batch_size: int | None = None, nb_iter_per_round: int = 1, tol: float | None = None,
                    outer_loops: bool = False, keep_outer_trace: bool = False,
                    outer_loops_backend: OuterLoopsBackendLike = OuterLoopsBackend.HOST) -> BatchPowerFlow:
        """Build from a *solved* lightsim2grid grid (``grid.ac_pf`` done).

        The keyword arguments are :class:`gpusim2grid.ScenarioSweepGPU`'s
        (same meaning), plus ``strategy`` (linear-solve strategy string),
        ``snapshot_jacobian``, ``gen_v_conflict_tol`` and ``batch_size`` (see
        the module docstring). ``nb_iter`` is the
        fixed Newton-Raphson iteration count per row (chunked), or each row's
        budget (``scheduling="continuous"``: a row stops at ``tol``): raise it
        (and lower ``tol_base``) when gradients must be accurate -- the adjoint
        is exact only at a converged solution. ``scheduling`` (``None``):
        ``"chunked"``, or ``"continuous"`` with ``outer_loops``.

        ``outer_loops=True`` runs the grid's own outer loops on every row (a grid
        solved with lightsim2grid's ``NROuter_*`` or ``NROuterDist_*``, see
        :class:`ScenarioSweepGPU`), and the gradient is lightsim2grid's through
        them: the one of each row's last inner solve, every decision of its loops
        held (see the module docstring), ``redistribute_slack`` included.
        ``outer_loops_backend`` (:class:`~gpusim2grid.OuterLoopsBackend` or its string) is
        :class:`ScenarioSweepGPU`'s.
        """
        sweep = ScenarioSweepGPU(
            grid, init_from_n_powerflow=init_from_n_powerflow, precision=precision,
            nb_iter=nb_iter, max_iter_base=max_iter_base, tol_base=tol_base,
            device=device, handle_disconnected_grid=handle_disconnected_grid,
            reordering_alg=reordering_alg, matching_alg=matching_alg,
            pivot_epsilon_alg=pivot_epsilon_alg, ir_n_steps=ir_n_steps,
            linear_solver=linear_solver,
            linear_solver_options=linear_solver_options, diagnostics=diagnostics,
            cudss_tail=cudss_tail, own_lu_tail=own_lu_tail,
            scaling_max_voltage_change=scaling_max_voltage_change,
            max_dVa=max_dVa, max_dVm=max_dVm,
            use_distributed_slack=use_distributed_slack,
            # a row's angles must not depend on the other rows' topologies
            reference_slack="grid",
            scheduling=scheduling, nb_iter_per_round=nb_iter_per_round, tol=tol,
            outer_loops=outer_loops, keep_outer_trace=keep_outer_trace,
            outer_loops_backend=outer_loops_backend)
        sweep.strategy = strategy
        pf = cls(sweep, snapshot_jacobian=snapshot_jacobian,
                 gen_v_conflict_tol=gen_v_conflict_tol, batch_size=batch_size)
        pf.redistribute_slack = redistribute_slack
        return pf

    # ------------------------------------------------------ redistribute_slack
    @property
    def redistribute_slack(self) -> bool:
        """bool: run lightsim2grid's ``redistribute_slack`` pre-pass in every
        forward, differentiably (see the module docstring). Needs the
        distributed slack and the grid's ``set_gen_p_limits`` /
        ``set_storage_p_limits`` to clamp anything (turning it on reads them
        off the grid). Default False."""
        return self._redistribute_slack

    @redistribute_slack.setter
    def redistribute_slack(self, value: bool) -> None:
        if bool(value) != value:
            raise ValueError("The `redistribute_slack` attribute must be a boolean.")
        value = bool(value)
        if value:
            grid = self._sweep._grid
            data = _cpp._extract_slack_redistribution_data_from_lsgrid(grid, self.n_bus)
            if not self._sweep.outer_loops:
                self._solver._s.set_slack_redistribution_data(data)
            dev, rdt = self._dev, self._rdtype
            kind = np.asarray(data.kind, dtype=np.int64)
            self._rd = {
                "n": int(data.n_units),
                "is_gen": torch.as_tensor(kind == 5, device=dev),
                "el_id": torch.as_tensor(np.asarray(data.el_id, dtype=np.int64), device=dev),
                "bus": torch.as_tensor(np.asarray(data.bus_solver, dtype=np.int64), device=dev),
                "weight": torch.as_tensor(np.asarray(data.weight), dtype=rdt, device=dev),
                "target": torch.as_tensor(np.asarray(data.target_p_mw), dtype=rdt, device=dev),
                "weight_np": np.ascontiguousarray(data.weight, dtype=np.float64),
                "min_np": np.ascontiguousarray(data.min_p_mw, dtype=np.float64),
                "max_np": np.ascontiguousarray(data.max_p_mw, dtype=np.float64),
                "gen_in_grid": torch.as_tensor(np.asarray(data.gen_bus_solver) >= 0, device=dev),
                "shunt": torch.as_tensor(np.asarray(data.shunt_p_mw), dtype=rdt, device=dev),
                "base_p_mw": float(data.base_p_mw),
            }
        elif self._ext_sat_in_session:
            self._pending_ext_sat = "clear"
        elif self._ext_lost_in_session:
            self._pending_ext_lost = "clear"
        self._redistribute_slack = value

    # --------------------------------------------------------------- forward
    def __call__(self, *args: Any, **kwargs: Any) -> Tensor:
        return self.forward(*args, **kwargs)

    def forward(self, load_p: _Input | None = None, load_q: _Input | None = None,
                gen_p: _Input | None = None, gen_v: _Input | None = None,
                line_status: _Input | None = None, trafo_status: _Input | None = None,
                gen_status: _Input | None = None, shunt_status: _Input | None = None,
                load_status: _Input | None = None) -> Tensor:
        """Solve one scenario per row; returns complex ``V`` ``(n_scen, n_bus)``
        on the GPU (per-unit, AC-solver bus numbering; NaN rows = scenarios the
        connectivity pre-check dropped).

        load_p, load_q : (n_scen, n_load) MW / MVAr        (differentiable)
        gen_p          : (n_scen, n_gen)  MW               (differentiable)
        gen_v          : (n_scen, n_gen)  vm_pu            (differentiable; NaN
                         = keep the base-case voltage for that (row, gen))
        line_status    : (n_scen, n_line)  bool, True = connected
        trafo_status   : (n_scen, n_trafo) bool, True = connected
        gen_status     : (n_scen, n_gen)   bool, True = connected (generator
                         contingencies, see the module docstring; needs the
                         lightsim2grid bridge, and only generators regulating
                         their own bus may be disconnected)
        shunt_status   : (n_scen, n_shunt) bool, True = connected (a disconnected
                         shunt leaves the row's admittance matrix)
        load_status    : (n_scen, n_load)  bool, True = connected (a disconnected
                         load leaves the row's injection: its load_p / load_q
                         gradient there is 0)
        ``None`` = the grid's base-case value in every row. At least one
        input must be given (it fixes n_scen).
        """
        n_scen = self._infer_n_scen(load_p, load_q, gen_p, gen_v,
                                    line_status, trafo_status, gen_status,
                                    shunt_status, load_status)
        load_p_t = self._as_input(load_p, self.n_load, self._load_p_base, n_scen, "load_p")
        load_q_t = self._as_input(load_q, self.n_load, self._load_q_base, n_scen, "load_q")
        gen_p_t = self._as_input(gen_p, self.n_gen, self._gen_p_base, n_scen, "gen_p")
        gen_v_t = None if gen_v is None else self._as_input(gen_v, self.n_gen, None, n_scen, "gen_v")

        self._apply_topology(line_status, trafo_status, n_scen)
        self._apply_shunt_status(shunt_status, n_scen)
        gen_off = self._apply_gen_status(gen_status, n_scen)
        load_off = self._apply_load_status(load_status, n_scen)
        if load_off is not None:
            # a disconnected load draws nothing in its row (and so carries no gradient there)
            load_p_t = torch.where(load_off, torch.zeros_like(load_p_t), load_p_t)
            load_q_t = torch.where(load_off, torch.zeros_like(load_q_t), load_q_t)
        gen_p_in = gen_p_t   # a disconnected generator's set-point is what the others make up

        # Chunked: capacity == n_scen, one chunk whatever rows get islanded (the
        # adjoint reads its Jacobians). Continuous: batch_size slots (default
        # n_scen); the adjoint rebuilds the Jacobians batch_size rows at a time.
        # Set only when the wanted capacity changes (n_scen, the schedule or
        # batch_size), so a direct write to the session's batch_size stands.
        cap = n_scen
        if self.batch_size is not None and self._sweep.scheduling == "continuous":
            cap = int(self.batch_size)
        if cap != self._last_cap:
            self._solver.batch_size = cap
            self._last_cap = cap
        self._last_n_scen = n_scen

        # Element -> bus, in plain (differentiable) torch.
        inv_sn = 1.0 / self.sn_mva
        # per-unit bus injections P, Q
        p_pu = self._const_re.unsqueeze(0).expand(n_scen, -1).clone()
        q_pu = self._const_im.unsqueeze(0).expand(n_scen, -1).clone()
        if gen_off is not None:
            # Same operands as build_bus_injections(gen_off=...): the P a
            # disconnected generator would have added is not added, the target
            # Q of a non-regulating one is taken back out of the constant term,
            # and its gen_v set-point is dropped (NaN = keep the base voltage).
            gen_p_t = torch.where(gen_off, torch.zeros_like(gen_p_t), gen_p_t)
            if self._gen_sel.numel():
                gen_q_off = cast(Tensor, self._gen_q_off)   # set: _apply_gen_status checked it
                q_off = torch.where(gen_off, gen_q_off.unsqueeze(0).expand(n_scen, -1),
                                    torch.zeros_like(gen_p_t))
                q_pu = q_pu.index_add(1, self._gen_bus_sel, -q_off[:, self._gen_sel] * inv_sn)
            if gen_v_t is not None:
                gen_v_t = torch.where(gen_off, torch.full_like(gen_v_t, float("nan")), gen_v_t)
        self._apply_gen_v_conflicts(gen_v_t, n_scen)
        if self._gen_sel.numel():
            p_pu = p_pu.index_add(1, self._gen_bus_sel, gen_p_t[:, self._gen_sel] * inv_sn)
        if self._load_sel.numel():
            p_pu = p_pu.index_add(1, self._load_bus_sel, -load_p_t[:, self._load_sel] * inv_sn)
            q_pu = q_pu.index_add(1, self._load_bus_sel, -load_q_t[:, self._load_sel] * inv_sn)
        if self._redistribute_slack:
            p_pu = self._slack_prepass(p_pu, gen_p_in, gen_off, n_scen)

        # with the outer loops, gen_p also enters through what they hold (a unit the
        # distributed slack parks, a capability curve a frozen unit follows): the op's
        # backward adds those terms to its gradient
        gen_p_aux = gen_p_in if self._sweep.outer_loops else None
        return _BatchPowerFlowOp.apply(p_pu, q_pu, gen_v_t, gen_p_aux, self)

    def _row_masks(self, n_scen: int) -> tuple[Tensor, Tensor]:
        """(n_scen, n_bus) bool: the buses each row's topology masks (none
        without handle_disconnected_grid), and (n_scen,) bool: the rows it
        drops. Cached until the topology changes.

        Runs before the op hands the pending topology to the session, so it
        reads the topology this call will solve -- the queued one, else the
        one the session holds -- and keys the cache on that very tensor (a
        call that raised before the session took a queued topology cannot
        leave its masks behind)."""
        topo = (self._pending_topology_mask if self._pending_topology is not None
                else self._topology_mask)
        if (self._rd_masks is not None and self._rd_masks[2] is topo
                and self._rd_masks[0].shape[0] == n_scen):
            return self._rd_masks[0], self._rd_masks[1]
        masked = torch.zeros(n_scen, self.n_bus, dtype=torch.bool, device=self._dev)
        dropped = torch.zeros(n_scen, dtype=torch.bool, device=self._dev)
        if topo is not None:
            nz = topo.nonzero().cpu().numpy()
            ragged: list[list[int]] = [[] for _ in range(n_scen)]
            for r, c in nz:
                ragged[int(r)].append(int(c))
            disc, buses = self._solver._s.preview_row_masks(ragged)
            dropped = torch.as_tensor(np.asarray(disc, dtype=bool), device=self._dev)
            rows = [r for r, b in enumerate(buses) for _ in b]
            cols = [x for b in buses for x in b]
            if cols:
                masked[torch.as_tensor(rows, device=self._dev),
                       torch.as_tensor(cols, device=self._dev)] = True
        self._rd_masks = (masked, dropped, topo)
        return masked, dropped

    def _slack_prepass(self, p_pu: Tensor, gen_p_in: Tensor, gen_off: Tensor | None,
                       n_scen: int) -> Tensor:
        """lightsim2grid's redistribute_slack pre-pass, differentiable (see the
        module docstring): returns P (``p_pu``) with each row's correction added, and
        queues the units it saturated for the session's row weights."""
        rd = cast(_SlackUnits, self._rd)   # read by the redistribute_slack setter
        sn = self.sn_mva
        masked, dropped = self._row_masks(n_scen)
        Mf = masked.to(p_pu.dtype)
        # what each row loses: its island's net injection (minus the shunts the
        # AC Sbus does not carry), the generators it disconnects and what its
        # injections take out of the balance of the grid's set-points (P left
        # the disconnected generators out: put back, the line above counts them)
        lost = (p_pu * Mf).sum(1) * sn - Mf @ rd["shunt"]
        off: Tensor | None = None
        if gen_off is not None:
            off = gen_off & rd["gen_in_grid"].unsqueeze(0)
            lost = lost + (gen_p_in * off.to(p_pu.dtype)).sum(1)
        if np.isfinite(rd["base_p_mw"]):
            lost = lost + rd["base_p_mw"] - p_pu.sum(1) * sn
            if off is not None:
                lost = lost - (gen_p_in * off.to(p_pu.dtype)).sum(1)
        lost = torch.where(dropped, torch.zeros_like(lost), lost)
        if self._sweep.outer_loops:
            # the rows' DistributedSlack loop shares it before their first solve; for the
            # gradient that share is a constant (see the module docstring)
            lost_np = lost.detach().cpu().numpy().astype(np.float64)
            lost_np[~(np.abs(lost_np) > 1e-6)] = np.nan
            self._pending_ext_lost = lost_np.tolist()
            return p_pu
        if rd["n"] == 0:
            self._queue_ext_sat([[] for _ in range(n_scen)])
            return p_pu

        # the units that stay, at their row set-point (generator convention)
        is_gen = rd["is_gen"].unsqueeze(0)
        el = rd["el_id"].clamp(max=max(self.n_gen - 1, 0))
        target = rd["target"].unsqueeze(0).expand(n_scen, -1)
        inj = torch.where(is_gen, gen_p_in[:, el], target) if self.n_gen > 0 else target
        pool = (rd["weight"] > 1e-7).unsqueeze(0) & ~masked[:, rd["bus"]]
        if gen_off is not None:
            pool = pool & ~(is_gen & gen_off[:, el])

        new_np, clamped_np, sat_np, _ = _cpp._slack_distribute_rows(
            np.ascontiguousarray(inj.detach().cpu().numpy(), dtype=np.float64),
            np.ascontiguousarray(pool.cpu().numpy(), dtype=np.int32),
            rd["weight_np"], rd["min_np"], rd["max_np"],
            np.ascontiguousarray(lost.detach().cpu().numpy(), dtype=np.float64))
        new = torch.as_tensor(new_np, dtype=p_pu.dtype, device=self._dev)
        clamped = torch.as_tensor(clamped_np, device=self._dev).bool() & pool
        # the exact values of the host loop, the derivative of the linear map
        # the loop is for this clamped set
        kept_old = clamped & (new == inj.detach())
        dp_clamped = torch.where(clamped & ~kept_old, new - inj, torch.zeros_like(inj))
        free = pool & ~clamped
        w = rd["weight"].unsqueeze(0).expand(n_scen, -1)
        w_free = (w * free.to(p_pu.dtype)).sum(1, keepdim=True)
        rest = (lost - dp_clamped.sum(1)).unsqueeze(1)
        w_free_safe = torch.where(w_free > 0, w_free, torch.ones_like(w_free))
        dp_free = torch.where(free & (w_free > 0), w * rest / w_free_safe, torch.zeros_like(inj))
        shares = (lost.detach().abs() > 1e-6).unsqueeze(1)
        dp_lin = torch.where(shares & pool, dp_clamped + dp_free, torch.zeros_like(inj))
        dp_host = torch.where(pool, new - inj.detach(), torch.zeros_like(inj))
        dp = dp_host + (dp_lin - dp_lin.detach())
        p_pu = p_pu.index_add(1, rd["bus"], dp / sn)

        sat: list[list[int]] = [np.flatnonzero(row).tolist() for row in np.asarray(sat_np, dtype=bool)]
        self._queue_ext_sat(sat)
        return p_pu

    def _queue_ext_sat(self, sat: list[list[int]]) -> None:
        self._pending_ext_sat = sat

    # --------------------------------------------------------------- results
    def get_disconnected(self) -> IntArray:
        """(n_scen,) int: 1 where the last call dropped the row (NaN)."""
        return self._sweep.get_disconnected()

    @property
    def reserved_switchable_buses(self) -> IntArray:
        """(k,) int ndarray: AC-solver buses currently owning a reserved Vm
        column + Q equation for ``gen_status`` (empty without generator
        contingencies) -- see ``ScenarioSweepGPU.reserved_switchable_buses``."""
        return self._sweep.reserved_switchable_buses

    def last_residuals(self) -> NDArray[np.floating[Any]]:
        """(n_scen,) float: ``‖F‖∞`` of each row after the last call."""
        return self._solver.residuals.to_numpy()

    def converged(self, tol: float = 1e-6) -> BoolArray:
        """(n_scen,) bool: residual <= tol after the last call."""
        return self.last_residuals() <= tol

    @property
    def timings(self) -> BatchTimings:
        """:class:`BatchTimings` of the last call (+ cumulative adjoint counters)."""
        return self._solver.timings

    def effective_options(self) -> OptionsReport:
        """:class:`gpusim2grid.OptionsReport` of the last forward (see
        :meth:`gpusim2grid.ScenarioSweepGPU.effective_options`)."""
        return self._solver.effective_options()

    def diagnostic_data(self) -> DiagnosticsReport:
        """:class:`gpusim2grid.DiagnosticsReport` of the last forward (and of the backward
        passes before it; see :meth:`gpusim2grid.ScenarioSweepGPU.diagnostic_data`)."""
        return self._solver.diagnostic_data()

    @property
    def sweep(self) -> ScenarioSweepGPU:
        """The underlying :class:`gpusim2grid.ScenarioSweepGPU` (escape hatch)."""
        return self._sweep

    @property
    def device(self) -> torch.device:
        return self._dev

    def compute_flows(self, V: Tensor, taps_from: Tensor | None = None) -> dict[str, Tensor]:
        """Branch flows (``p_or_mw``, ``q_or_mvar``, ``p_ex_mw``, ``q_ex_mvar``,
        ``i_or_a``, ``i_ex_a``) of shape ``(n_scen, n_branch)`` from ``V``
        ``(n_scen, n_bus)``; pure torch, differentiable. Branches a row tripped
        are NOT zeroed here (mask them with the status inputs if needed).

        With ``outer_loops=True`` the transformers the loops moved are at the taps
        each row settled on *in the forward that returned V* (any live forward,
        not only the latest), which is found from ``V`` itself: the tensor that
        forward returned, or a view of it as a whole (``detach()``). A tensor no
        forward returned (a clone, a computed one) names its forward through
        ``taps_from`` (the tensor that forward returned); without it, it is
        refused rather than given another forward's taps."""
        yff, yft, ytf, ytt = self._yff, self._yft, self._ytf, self._ytt
        moved: _MovedTaps | None = None
        if self._sweep.outer_loops:
            src = V if taps_from is None else taps_from
            found, moved = self._outer_taps_of(src)
            if not found:
                raise ValueError(
                    "compute_flows: with outer_loops=True the flows depend on the taps the "
                    "loops settled on in the forward that produced V, and "
                    + ("V" if taps_from is None else "taps_from")
                    + " is not a (live) tensor a forward of this BatchPowerFlow returned; "
                    "pass that forward's output as taps_from")
            if moved is not None and (V.dim() != 2 or V.shape[0] != moved[0]):
                raise ValueError(
                    f"compute_flows: V has shape {tuple(V.shape)}, its forward {moved[0]} rows")
        if moved is not None:
            # the transformers the outer loops left off the grid's taps, at the row's final
            # taps (as lightsim2grid's compute_flows, get_outer_trafo_admittances)
            n_scen, rows, cols, blocks = moved
            ys = [y.unsqueeze(0).expand(n_scen, -1).clone() for y in (yff, yft, ytf, ytt)]
            for k, y in enumerate(ys):
                y[rows, cols] = blocks[:, k]
            yff, yft, ytf, ytt = ys
        return _compute_flows_torch(V, yff, yft, ytf, ytt,
                                    self._branch_from, self._branch_to,
                                    self._bus_vn_kv, self.sn_mva)

    # --------------------------------------------------------------- helpers
    def _register_outer_taps(self, V: Tensor, moved: _MovedTaps | None) -> None:
        """Remember the taps (or None: none moved) the forward returning V settled on, for
        as long as V lives: keyed by V's data pointer and shape, so that a view of V as a
        whole finds them and a slice or another tensor does not"""
        key = (V.data_ptr(), tuple(V.shape))
        ref = weakref.ref(V)
        self._outer_taps[key] = (ref, moved)
        weakref.finalize(V, _drop_outer_taps, self._outer_taps, key, ref)

    def _outer_taps_of(self, V: object) -> tuple[bool, _MovedTaps | None]:
        """(found, taps) of the live forward output V is (a view of)"""
        if not isinstance(V, Tensor):
            return False, None
        entry = self._outer_taps.get((V.data_ptr(), tuple(V.shape)))
        if entry is None or entry[0]() is None:
            return False, None
        return True, entry[1]

    def _infer_n_scen(self, *inputs: _Input | None) -> int:
        n: int | None = None
        for x in inputs:
            if x is None:
                continue
            shape = tuple(cast(Any, x).shape) if hasattr(x, "shape") else np.shape(x)
            if len(shape) != 2:
                raise ValueError(
                    f"every input must be 2-D (n_scenarios, n_elements); got shape {shape}")
            if n is None:
                n = int(shape[0])
            elif int(shape[0]) != n:
                raise ValueError(
                    f"all inputs must share the same number of rows; got {n} and {shape[0]}")
        if n is None:
            raise ValueError(
                "BatchPowerFlow needs at least one input (load_p, load_q, gen_p, gen_v, "
                "line_status, trafo_status, gen_status, shunt_status or load_status) to know "
                "the number of scenarios")
        if n <= 0:
            raise ValueError("the number of scenarios must be > 0")
        return n

    def _as_input(self, x: _Input | None, n_cols: int, base: Tensor | None, n_scen: int,
                  name: str) -> Tensor:
        if x is None:   # (only called with base None for an input that is given)
            return cast(Tensor, base).unsqueeze(0).expand(n_scen, n_cols)
        if isinstance(x, Tensor):
            t = x.to(device=self._dev, dtype=self._rdtype)
        else:
            t = torch.as_tensor(np.asarray(x), dtype=self._rdtype, device=self._dev)
        if t.shape != (n_scen, n_cols):
            raise ValueError(
                f"'{name}' must have shape ({n_scen}, {n_cols}), got {tuple(t.shape)}")
        return t

    def _as_status(self, x: _Input | None, n_cols: int, n_scen: int, name: str) -> Tensor:
        if x is None:
            return torch.ones(n_scen, n_cols, dtype=torch.bool, device=self._dev)
        if isinstance(x, Tensor):
            t = x.to(device=self._dev, dtype=torch.bool)
        else:
            t = torch.as_tensor(np.asarray(x, dtype=bool), device=self._dev)
        if t.shape != (n_scen, n_cols):
            raise ValueError(
                f"'{name}' must have shape ({n_scen}, {n_cols}), got {tuple(t.shape)}")
        return t

    def _apply_topology(self, line_status: _Input | None, trafo_status: _Input | None,
                        n_scen: int) -> None:
        """Decide what the session's topology must be for this call; the
        ragged list (if any) is handed over by the op AFTER the injections
        (the session checks the row counts against them)."""
        self._pending_topology = None
        self._pending_topology_mask = None
        if line_status is None and trafo_status is None:
            # No trips wanted. Only touch the session if it still holds trips
            # or its row count is stale.
            if self._topology_mask is not None or (
                    self._topology_in_session and n_scen != self._topology_rows):
                self._pending_topology = [[] for _ in range(n_scen)]
            return

        tripped = torch.cat([
            ~self._as_status(line_status, self.n_line, n_scen, "line_status"),
            ~self._as_status(trafo_status, self.n_trafo, n_scen, "trafo_status")], dim=1)
        prev = self._topology_mask
        if prev is not None and prev.shape == tripped.shape and torch.equal(prev, tripped):
            return   # unchanged: the session keeps its topology (hot path)

        # Dense mask -> ragged list of tripped branch ids (lines-then-trafos).
        nz = tripped.nonzero()
        if nz.numel():
            rows = nz[:, 0].cpu().numpy()
            cols = nz[:, 1].cpu().numpy()
            counts = np.bincount(rows, minlength=n_scen)
            splits = np.split(cols, np.cumsum(counts)[:-1])
            ragged: list[list[int]] = [c.tolist() for c in splits]
        else:
            ragged = [[] for _ in range(n_scen)]
        self._pending_topology = ragged
        self._pending_topology_mask = tripped.clone()

    def _apply_gen_v_conflicts(self, gen_v: Tensor | None, n_scen: int) -> None:
        """Rows asking one bus for two different |V| (see the module docstring)
        are handed to the session as skipped rows; the session mask is cleared
        again once no row conflicts. Same pending pattern as the topology."""
        self._pending_skip = None
        bad: BoolArray | None = None
        if gen_v is not None and self._shared_cols is not None:
            v = gen_v.detach()[:, self._shared_cols]
            finite = torch.isfinite(v)
            big, small = torch.finfo(v.dtype).max, -torch.finfo(v.dtype).max
            hi = torch.full((n_scen, self.n_bus), small, dtype=v.dtype, device=v.device)
            lo = torch.full((n_scen, self.n_bus), big, dtype=v.dtype, device=v.device)
            idx = self._shared_bus.unsqueeze(0).expand(n_scen, -1)
            hi = hi.scatter_reduce(1, idx, torch.where(finite, v, torch.full_like(v, small)),
                                   reduce="amax")
            lo = lo.scatter_reduce(1, idx, torch.where(finite, v, torch.full_like(v, big)),
                                   reduce="amin")
            both = (hi > small) & (lo < big)
            # a pinned group set-point takes part as one more (fixed) value
            ref = self._pinned_ref.unsqueeze(0).expand(n_scen, -1)
            has_ref = torch.isfinite(ref) & both
            hi = torch.where(has_ref, torch.maximum(hi, ref), hi)
            lo = torch.where(has_ref, torch.minimum(lo, ref), lo)
            conflict = both & ((hi - lo) > self.gen_v_conflict_tol)
            rows = conflict.any(dim=1)
            if bool(rows.any()):
                bad = rows.cpu().numpy()
        if bad is not None:
            self._pending_skip = bad
        elif self._skip_in_session:
            self._pending_skip = "clear"

    def _apply_shunt_status(self, shunt_status: _Input | None, n_scen: int) -> None:
        """Same contract as _apply_gen_status for the shunt mask (an admittance:
        handed to the session, which edits the rows' Ybus)."""
        self._pending_shunt_off = None
        self._pending_shunt_off_mask = None
        if shunt_status is None:
            if self._shunt_off_mask is not None or (
                    self._shunt_off_in_session and n_scen != self._shunt_off_rows):
                self._pending_shunt_off = np.zeros((n_scen, self.n_shunt), dtype=bool)
            return
        shunt_off = ~self._as_status(shunt_status, self.n_shunt, n_scen, "shunt_status")
        prev = self._shunt_off_mask
        if prev is None or prev.shape != shunt_off.shape or not torch.equal(prev, shunt_off):
            self._pending_shunt_off = np.ascontiguousarray(shunt_off.cpu().numpy(), dtype=bool)
            self._pending_shunt_off_mask = shunt_off.clone()

    def _apply_load_status(self, load_status: _Input | None, n_scen: int) -> Tensor | None:
        """Returns the (n_scen, n_load) bool "disconnected" mask to apply to the
        injections (None without load_status). With the outer loops the session
        gets it too, same contract as _apply_gen_status: their row view must see
        the load disconnected (ScenarioSweepGPU.set_contingency_loads does the
        same); without them nothing but the injections reads it."""
        self._pending_load_off = None
        self._pending_load_off_mask = None
        outer = self._sweep.outer_loops
        if load_status is None:
            if outer and (self._load_off_mask is not None or (
                    self._load_off_in_session and n_scen != self._load_off_rows)):
                self._pending_load_off = np.zeros((n_scen, self.n_load), dtype=bool)
            return None
        load_off = ~self._as_status(load_status, self.n_load, n_scen, "load_status")
        if outer:
            prev = self._load_off_mask
            if prev is None or prev.shape != load_off.shape or not torch.equal(prev, load_off):
                self._pending_load_off = np.ascontiguousarray(load_off.cpu().numpy(), dtype=bool)
                self._pending_load_off_mask = load_off.clone()
        return load_off

    def _apply_gen_status(self, gen_status: _Input | None, n_scen: int) -> Tensor | None:
        """Same contract as _apply_topology for the generator mask. Returns the
        (n_scen, n_gen) bool "disconnected" mask to apply to the injections
        (None when no generator is off), and queues the session mask when it
        must change: a call without gen_status after one with it hands an
        all-False mask over (bit-identical to no mask for the session, which
        also drops the reserved structure it no longer needs)."""
        self._pending_gen_off = None
        self._pending_gen_off_mask = None
        if gen_status is None:
            if self._gen_off_mask is not None or (
                    self._gen_off_in_session and n_scen != self._gen_off_rows):
                self._pending_gen_off = np.zeros((n_scen, self.n_gen), dtype=bool)
            return None

        gen_off = ~self._as_status(gen_status, self.n_gen, n_scen, "gen_status")
        if self._gen_q_off is None:
            raise RuntimeError(
                "gen_status needs the generators' reactive set-points; rebuild the "
                "ScenarioSweepGPU from a lightsim2grid grid with the current "
                "extract_injection_elements().")
        prev = self._gen_off_mask
        if prev is None or prev.shape != gen_off.shape or not torch.equal(prev, gen_off):
            self._pending_gen_off = np.ascontiguousarray(gen_off.cpu().numpy(), dtype=bool)
            self._pending_gen_off_mask = gen_off.clone()
        return gen_off if bool(gen_off.any()) else None


def _device_index(sweep: ScenarioSweepGPU) -> int:
    """CUDA ordinal the session lives on (the facade normalises ``device``)."""
    try:
        return int(torch.from_dlpack(sweep.solver.v_base_dlpack()).device.index)
    except Exception:   # pragma: no cover - defensive
        return 0


class _BatchPowerFlowOp(torch.autograd.Function):
    """(P, Q) per-unit bus injections (+ optional gen_v) -> V, with the
    batched adjoint backward. Not public: :class:`BatchPowerFlow` builds
    (P, Q) from the element inputs so autograd gets their gradients for free."""

    @staticmethod
    def forward(ctx: Any, P: Tensor, Q: Tensor, gen_v: Tensor | None, gen_p: Tensor | None,
                pf: BatchPowerFlow) -> Tensor:
        solver = pf._solver
        dev = pf._dev
        stream = torch.cuda.current_stream(dev).cuda_stream

        S = torch.complex(P, Q).contiguous()
        # torch types __dlpack__ loosely
        solver.set_injections_dlpack(cast("CapsuleType", S.__dlpack__()), stream)
        if gen_p is not None:
            # the outer loops start each row's units from its own set-points (DistributedSlack,
            # ReactiveLimits' capability curves)
            solver._s.set_gen_p_rows(np.ascontiguousarray(gen_p.detach().cpu().numpy(), dtype=np.float64))
        if pf._pending_topology is not None:
            pf._sweep.set_topology(pf._pending_topology)
            pf._topology_mask = pf._pending_topology_mask
            pf._topology_rows = len(pf._pending_topology)
            pf._topology_in_session = True
            pf._pending_topology = None
            pf._pending_topology_mask = None
        if pf._pending_shunt_off is not None:
            # after the topology: the session rebuilds the rows' patches from both
            pf._sweep.set_contingency_shunts(pf._pending_shunt_off)
            pf._shunt_off_mask = pf._pending_shunt_off_mask
            pf._shunt_off_rows = int(pf._pending_shunt_off.shape[0])
            pf._shunt_off_in_session = True
            pf._pending_shunt_off = None
            pf._pending_shunt_off_mask = None
        if pf._pending_load_off is not None:
            # After the injections (the session checks the row count against them), and to
            # the session itself: the injections above already left the loads out, and the
            # facade's own mask is for its set_injections_from_elements inputs.
            solver._s.set_contingency_loads(pf._pending_load_off)
            pf._load_off_mask = pf._pending_load_off_mask
            pf._load_off_rows = int(pf._pending_load_off.shape[0])
            pf._load_off_in_session = True
            pf._pending_load_off = None
            pf._pending_load_off_mask = None
        if pf._pending_skip is not None:
            if isinstance(pf._pending_skip, str):
                solver.clear_skipped_rows()
                pf._skip_in_session = False
            else:
                solver.set_skipped_rows(pf._pending_skip)
                pf._skip_in_session = True
            pf._pending_skip = None
        if pf._pending_gen_off is not None:
            # After the injections: the session checks the row counts against
            # them. The facade validates the mask (and would re-assemble Sbus
            # only for set_injections_from_elements inputs, which this path
            # never uses -- the injections above already carry the correction).
            pf._sweep.set_contingency_gens(pf._pending_gen_off)
            pf._gen_off_mask = pf._pending_gen_off_mask
            pf._gen_off_rows = int(pf._pending_gen_off.shape[0])
            pf._gen_off_in_session = True
            pf._pending_gen_off = None
            pf._pending_gen_off_mask = None
        if gen_v is not None:
            gen_v_cap = cast("CapsuleType", gen_v.detach().contiguous().__dlpack__())
            solver.set_gen_v_dlpack(gen_v_cap, pf._gen_v_bus_np, stream)
            pf._gen_v_in_session = True
        elif pf._gen_v_in_session:
            solver.clear_gen_v()
            pf._gen_v_in_session = False

        if pf._pending_ext_sat is not None:
            # after the injections (the session checks the row count against them)
            if isinstance(pf._pending_ext_sat, str):
                solver._s.clear_external_slack_saturation()
                pf._ext_sat_in_session = False
            else:
                solver._s.set_external_slack_saturation(pf._pending_ext_sat)
                pf._ext_sat_in_session = True
            pf._pending_ext_sat = None
        if pf._pending_ext_lost is not None:
            if isinstance(pf._pending_ext_lost, str):
                solver._s.clear_external_lost_p()
                pf._ext_lost_in_session = False
            else:
                solver._s.set_external_lost_p(pf._pending_ext_lost)
                pf._ext_lost_in_session = True
            pf._pending_ext_lost = None

        want_gen_v = gen_v is not None and ctx.needs_input_grad[2]
        needs_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or want_gen_v
        solver.keep_final_jacobian = bool(needs_grad)
        solver.run()

        V = torch.from_dlpack(solver.v_results_dlpack()).clone()

        # Rows where a generator contingency released a bus (PV->PQ): its
        # gen_v is only an NR start value there -> zero gradient.
        pf._released = None
        if pf._gen_off_in_session and want_gen_v:
            rel = solver.get_row_pv_to_pq()
            if any(rel):
                m = torch.zeros(V.shape, dtype=torch.bool, device=dev)
                for r, buses in enumerate(rel):
                    if buses:
                        m[r, torch.as_tensor(buses, device=dev)] = True
                pf._released = m

        # Rows where handle_disconnected_grid stranded a VoltageControl group:
        # its voltage row became Q_c == 0 and no longer holds v_set.
        ctx.stranded = None
        if want_gen_v and pf._vc_v_row.numel():
            st = solver.get_row_stranded_vc_groups()
            if any(st):
                m = torch.zeros(V.shape[0], pf._vc_v_row.numel(), dtype=torch.bool, device=dev)
                for r, groups in enumerate(st):
                    if groups:
                        m[r, torch.as_tensor(groups, device=dev)] = True
                ctx.stranded = m

        # The outer loops: the taps they settled on (compute_flows), and what each row's
        # last inner solve held (lightsim2grid's AdjointSolveInfo), read off the session
        if pf._sweep.outer_loops:
            moved: _MovedTaps | None = None
            rows, trafos, blocks = solver._s.get_outer_trafo_blocks()
            if len(rows):
                moved = (
                    V.shape[0], torch.as_tensor(np.asarray(rows, dtype=np.int64), device=dev),
                    torch.as_tensor(pf.n_line + np.asarray(trafos, dtype=np.int64), device=dev),
                    torch.as_tensor(np.asarray(blocks).reshape(-1, 4), dtype=pf._cdtype, device=dev))
            pf._register_outer_taps(V, moved)
        ctx.outer = None
        if pf._sweep.outer_loops and needs_grad:
            res = pf._sweep.get_outer_results()
            n_grp = pf._vc_v_row.numel()
            pq = torch.zeros(V.shape, dtype=torch.bool, device=dev)
            lost = torch.zeros(V.shape[0], n_grp, dtype=torch.bool, device=dev)
            # gathered on the host, uploaded once each (not one copy and scatter per row)
            pq_r: list[int] = []
            pq_b: list[int] = []
            lost_r: list[int] = []
            lost_g: list[int] = []
            fix_r: list[int] = []
            fix_g: list[int] = []
            sl_r: list[int] = []
            sl_g: list[int] = []
            sl_row: list[int] = []
            sl_c: list[float] = []
            for r, rr in enumerate(res):
                b = rr.pq_buses
                if b:
                    pq_r.extend([r] * len(b))
                    pq_b.extend(b)
                gl = rr.vset_lost_groups
                if gl and n_grp:
                    lost_r.extend([r] * len(gl))
                    lost_g.extend(gl)
                gf = rr.gen_p_fixed
                if gf:
                    fix_r.extend([r] * len(gf))
                    fix_g.extend(gf)
                for g, row, c in rr.gen_p_slope:
                    sl_r.append(r)
                    sl_g.append(g)
                    sl_row.append(row)
                    sl_c.append(c)

            def _idx(x: list[int]) -> Tensor:
                return torch.as_tensor(np.asarray(x, dtype=np.int64), device=dev)
            if pq_r:
                pq[_idx(pq_r), _idx(pq_b)] = True
            if lost_r:
                lost[_idx(lost_r), _idx(lost_g)] = True
            fixed = (_idx(fix_r), _idx(fix_g)) if fix_r else None
            slopes = ((_idx(sl_r), _idx(sl_g), _idx(sl_row),
                       torch.as_tensor(np.asarray(sl_c, dtype=np.float64), dtype=pf._rdtype, device=dev))
                      if sl_r else None)
            ctx.outer = (pq, lost, fixed, slopes)

        ctx.pf = pf
        ctx.run_id = solver.run_counter
        ctx.source_id = solver.source_build_counter
        ctx.released = pf._released
        ctx.want_gen_v = bool(want_gen_v)
        ctx.J = ctx.Y = None
        # A continuous run keeps no Jacobian anywhere: the backward rebuilds it
        # from V (saved below) and this run's batch source, so its snapshot is V.
        ctx.continuous = pf._sweep.scheduling == "continuous"
        ctx.snapshot = bool(needs_grad and pf.snapshot_jacobian)
        if ctx.snapshot and not ctx.continuous:
            ctx.J = torch.from_dlpack(solver.j_values_dlpack()).clone()
            if want_gen_v:
                ctx.Y = torch.from_dlpack(solver.ybus_values_dlpack()).clone()
        ctx.save_for_backward(V, gen_v)
        return V

    @staticmethod
    def backward(  # pyright: ignore[reportIncompatibleMethodOverride]  # one output: one gradient
            ctx: Any, grad_V: Tensor) -> tuple[Tensor | None, ...]:
        pf = ctx.pf
        solver = pf._solver
        V, gen_v = ctx.saved_tensors
        dev = V.device
        rdtype = pf._rdtype
        n_scen, n_bus = V.shape

        if not ctx.snapshot and solver.run_counter != ctx.run_id:
            raise RuntimeError(
                "BatchPowerFlow.backward: another forward() ran after the one this "
                "gradient belongs to, overwriting its Jacobians on the GPU. Call "
                "backward() before the next forward(), or build the model with "
                "snapshot_jacobian=True to keep a copy per forward.")
        if ctx.snapshot and ctx.continuous and solver.run_counter != ctx.run_id:
            raise RuntimeError(
                "BatchPowerFlow.backward: another forward() ran after the one this "
                "gradient belongs to. With scheduling='continuous' the backward rebuilds "
                "the Jacobians from the session's batch source, which any forward may "
                "change (slack weights, masks, topology): call backward() before the "
                "next forward().")
        if ctx.snapshot and solver.source_build_counter != ctx.source_id:
            raise RuntimeError(
                "BatchPowerFlow.backward: another forward() with a different "
                "topology, generator mask or number of rows ran after the one this "
                "gradient belongs to; the Jacobian snapshot no longer matches the "
                "session's batch structure. Call backward() before such a forward().")

        theta_col = torch.as_tensor(solver.theta_col_of_bus, device=dev)
        vm_col = torch.as_tensor(solver.vm_col_of_bus, device=dev)
        p_row = torch.as_tensor(solver.p_row_of_bus, device=dev)
        q_row = torch.as_tensor(solver.q_row_of_bus, device=dev)
        dim_J = int(solver.dim_J)

        # Cotangent projection (same formulas as _power_flow_op.py, per row).
        # NaN buses (islanded rows / masked components) carry no cotangent.
        valid = torch.isfinite(V.real) & torch.isfinite(V.imag)
        gV = torch.where(valid, grad_V, torch.zeros_like(grad_V))
        Vs = torch.where(valid, V, torch.ones_like(V))
        Vn = Vs / Vs.abs()
        proj_th = (Vs.conj() * gV).imag.to(rdtype)
        proj_vm = (Vn.conj() * gV).real.to(rdtype)

        xbar = torch.zeros(n_scen, dim_J, dtype=rdtype, device=dev)
        th_mask = theta_col >= 0
        vm_mask = vm_col >= 0
        xbar[:, theta_col[th_mask]] = proj_th[:, th_mask]
        xbar[:, vm_col[vm_mask]] = proj_vm[:, vm_mask]
        xbar = xbar.contiguous()

        stream = torch.cuda.current_stream(dev).cuda_stream
        j_cap = y_cap = v_cap = None
        if ctx.J is not None:
            j_cap = ctx.J.__dlpack__()
            if ctx.Y is not None:
                y_cap = ctx.Y.__dlpack__()
        if ctx.snapshot:
            # (alias mode: the session's own results are this V -- run_counter
            # guard -- and a second backward then reuses the Jᵀ factors)
            v_cap = V.detach().contiguous().__dlpack__()
        lam_cap, gvm_cap = solver.solve_JT_batch_dlpack(
            xbar.__dlpack__(), j_cap, y_cap, v_cap, ctx.want_gen_v, stream)
        lam = torch.from_dlpack(lam_cap).clone()

        # Sbus gradient: +λ (see _power_flow_op.py on the sign).
        grad_P = torch.zeros(n_scen, n_bus, dtype=rdtype, device=dev)
        grad_Q = torch.zeros(n_scen, n_bus, dtype=rdtype, device=dev)
        p_mask = p_row >= 0
        q_mask = q_row >= 0
        grad_P[:, p_mask] = lam[:, p_row[p_mask]]
        grad_Q[:, q_mask] = lam[:, q_row[q_mask]]

        grad_gen_v = None
        if ctx.want_gen_v:
            gvm = torch.from_dlpack(gvm_cap).clone()          # indirect term (sign included)
            g_bus = proj_vm + gvm                              # + direct term
            gen_bus = pf._gen_v_bus_all
            safe_bus = gen_bus.clamp(min=0)
            g = torch.where(pf._is_vm_fixed[safe_bus].unsqueeze(0), g_bus[:, safe_bus],
                            torch.zeros_like(g_bus[:, safe_bus]))
            if pf._vc_v_row.numel():
                # a set-point driving a VoltageControl group: lambda at its
                # voltage row (dF_v/dv_set = -1, the injection sign)
                g_grp = lam[:, pf._vc_v_row]
                if ctx.stranded is not None:
                    g_grp = torch.where(ctx.stranded, torch.zeros_like(g_grp), g_grp)
                g_grp = torch.where(pf._vc_pinned.unsqueeze(0), torch.zeros_like(g_grp), g_grp)
                grp = pf._vc_group[safe_bus]
                is_vc = grp >= 0
                g = torch.where(is_vc.unsqueeze(0), g_grp[:, grp.clamp(min=0)], g)
            if ctx.released is not None:
                rel = ctx.released[:, safe_bus]
                g = torch.where(rel, torch.zeros_like(g), g)
            if ctx.outer is not None:
                # what the loops left: a bus they switched PQ fixes no |V| any more, a group
                # every controller of which they hold lost its set-point
                pq, lost, _, _ = ctx.outer
                g = torch.where(pq[:, safe_bus], torch.zeros_like(g), g)
                if lost.shape[1]:
                    grp = pf._vc_group[safe_bus]
                    lost_col = (grp >= 0).unsqueeze(0) & lost[:, grp.clamp(min=0)]
                    g = torch.where(lost_col, torch.zeros_like(g), g)
            # tied set-points: the one derivative that exists is split between
            # the columns that actually applied on that row
            applied = pf._driven.unsqueeze(0) & ~torch.isnan(gen_v)
            count = torch.zeros(n_scen, n_bus, dtype=rdtype, device=dev).scatter_add_(
                1, safe_bus.unsqueeze(0).expand(n_scen, -1), applied.to(rdtype))
            share = 1.0 / count.gather(1, safe_bus.unsqueeze(0).expand(n_scen, -1)).clamp(min=1.0)
            grad_gen_v = torch.where(applied, g * share, torch.zeros_like(g))

        # gen_p beyond its bus injection (lightsim2grid's gen_p_indirect_grad): a unit the
        # distributed slack holds at a bound moves nothing, the reactive output of a unit
        # frozen at a limit of its capability curve follows its target P
        grad_gen_p = None
        if ctx.outer is not None and ctx.needs_input_grad[3]:
            _, _, fixed, slopes = ctx.outer
            grad_gen_p = torch.zeros(n_scen, pf.n_gen, dtype=rdtype, device=dev)
            inv_sn = 1.0 / pf.sn_mva
            # on the device in one go each (repeated (row, gen) pairs add up)
            if fixed is not None:
                r_t, g_t = fixed
                bus = pf._gen_bus_all[g_t]
                pr = torch.where(bus >= 0, p_row[bus.clamp(min=0)], torch.full_like(bus, -1))
                ok = pr >= 0
                r_t, g_t, pr = r_t[ok], g_t[ok], pr[ok]
                grad_gen_p.index_put_((r_t, g_t), -lam[r_t, pr].to(rdtype) * inv_sn, accumulate=True)
            if slopes is not None:
                r_t, g_t, row_t, c_t = slopes
                grad_gen_p.index_put_((r_t, g_t), lam[r_t, row_t].to(rdtype) * c_t, accumulate=True)

        return grad_P, grad_Q, grad_gen_v, grad_gen_p, None
