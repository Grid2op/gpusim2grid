# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Strategy rows of ``ContingencyAnalysisGPU`` (docs/dev_notes/topology_actions_plan.md, step A).

A strategy is a contingency followed by one or several ``gpusim2grid.actions.Action``. Its row
trips the union of what the contingency and the actions disconnect (an element tripped twice is
tripped once), so it is solved as one more contingency row of the session. What a row needs and
the batch cannot do yet is reported per row (``""`` = runs), never raised for the batch:

- a load, a generator, a static generator, a shunt or a storage unit the grid holds disconnected
  put back on a bus (a branch open at one end or both can be closed);
- the moves of ``_MOVE_UNSUPPORTED`` / ``_gen_move_unsupported``;
- a change of what the outer loops or the physical checks hold (``HeldElements``);
- moves leaving the angle reference's bus empty.

An element its contingency trips stays out whatever the actions do with it.

``RowMap`` maps the rows the session solved back to the rows the caller sees (contingencies,
then strategies), the others NaN."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import enum
import gc
from collections.abc import Callable, Collection, Generator, Iterable, Sequence
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import numpy as np

from ..actions import DISCONNECTED, OTHER_END, VALUE_FIELDS, Action, ElementRef, current_buses

if TYPE_CHECKING:
    from lightsim2grid.lightsim2grid_cpp import LineInfo, LSGrid, TrafoContainer, TrafoInfo

    from .._typing import BoolArray, IntArray, NDArray


class StrategyCondition(str, enum.Enum):  # noqa: UP042  # enum.StrEnum is 3.11+, the package supports 3.10
    """When a contingency's strategies run (pypowsybl's operator strategy conditions), checked
    on the device as the contingency finishes."""

    #: every strategy of the contingency (pypowsybl's TrueCondition)
    TRUE = "TRUE"
    #: only when the contingency violates a limit (pypowsybl's AnyViolationCondition), the limit
    #: checks on (``compute_limit_violations``) at ``violation_threshold``
    ANY_VIOLATION = "ANY_VIOLATION"

    @property
    def code(self) -> int:
        """The session's code (``ContingencyAnalysisSession.set_streaming``)."""
        return 0 if self is StrategyCondition.TRUE else 1


class ResultRows(str, enum.Enum):  # noqa: UP042  # enum.StrEnum is 3.11+, the package supports 3.10
    """Which rows a result query covers (``ContingencyAnalysisGPU.get_violations`` ...); an
    array of row indices picks single rows."""

    #: every row: the contingencies, then the strategies
    ALL = "ALL"
    #: the contingency rows (the N-1 results)
    CONTINGENCIES = "CONTINGENCIES"
    #: the strategy rows
    STRATEGIES = "STRATEGIES"


#: a StrategyCondition, or its string
StrategyConditionLike = StrategyCondition | Literal["TRUE", "ANY_VIOLATION"]
#: a ResultRows, or its string
ResultRowsLike = ResultRows | Literal["ALL", "CONTINGENCIES", "STRATEGIES"]

__all__ = [
    "BranchY",
    "CompiledAction",
    "HeldElements",
    "RowBranch",
    "RowMap",
    "ResultRows",
    "ResultRowsLike",
    "Strategy",
    "StrategyCondition",
    "StrategyConditionLike",
    "StrategyRow",
    "TrafoScratch",
    "compile_action",
    "gc_paused",
    "held_elements",
    "strategy_row",
]

#: one contingency row of the session: the ten lists of ``ContingencyAnalysisGPU.add_contingencies``
#: (branch, shunt, load, gen, branch side 1, branch side 2, sgen, storage, svc, hvdc ids)
CtgElements = tuple[list[int], ...]
#: one strategy: (contingency index, action indices)
Strategy = tuple[int, tuple[int, ...]]

#: a branch's pi-model admittance, lightsim2grid's ``yac_eff_11, _12, _21, _22``
BranchY = tuple[complex, complex, complex, complex]
#: a branch as one row has it: its admittance and its (from, to) solver buses there
RowBranch = tuple[BranchY, int, int]
#: one Ybus value change: (row, col, re, im) in solver numbering, subtracted (as a trip's)
Triplet = tuple[int, int, float, float]

T = TypeVar("T")

_SLOT: dict[str, int] = {"shunt_bus": 1, "load_bus": 2, "gen_bus": 3, "sgen_bus": 6, "storage_bus": 7}


@dataclasses.dataclass(frozen=True)
class BranchBlocks:
    """A branch's admittance as the grid stamps it now (``stamped``) and with both its ends closed
    (``closed``, the raw ``yac_*``, on purpose: the effective ones are 0, or Kron-reduced onto the
    closed end, while an end is open)."""

    stamped: BranchY
    closed: BranchY

    def with_ends(self, now: tuple[int, int], ends: tuple[int, int]) -> BranchY:
        """The admittance with these (from, to) ends, -1 for an open one, ``now`` being the grid's:
        the stamped one if the same ends are open there, else the closed one, Kron-reduced onto the
        end left."""
        closed1, closed2 = ends[0] >= 0, ends[1] >= 0
        if (closed1, closed2) == (now[0] >= 0, now[1] >= 0):
            return self.stamped
        y11, y12, y21, y22 = self.closed
        if closed1 and closed2:
            return self.closed
        if closed1:
            return (y11 - y12 * y21 / y22 if y22 != 0 else y11, 0j, 0j, 0j)
        if closed2:
            return (0j, 0j, 0j, y22 - y21 * y12 / y11 if y11 != 0 else y22)
        return (0j, 0j, 0j, 0j)


@dataclasses.dataclass(frozen=True)
class BranchValue:
    """A branch an action gives another ratio or angle: its admittance now and after."""

    base: BranchBlocks
    new: BranchBlocks


@dataclasses.dataclass(frozen=True)
class CompiledAction:
    """An action read against the grid's current state.

    ``trips``: what it disconnects, as the ten contingency lists (one-end openings in the side
    lists); ``placed``: the element ends it puts on a bus (also on the bus they are on: that
    is a no-op, but not on an element its contingency trips); ``values``: the branches whose
    admittance it changes (lines then transformers numbering); ``unsupported``: why a row with it
    cannot run yet (``""``: it can)."""

    trips: CtgElements
    placed: frozenset[ElementRef]
    values: dict[int, BranchValue] = dataclasses.field(default_factory=dict[int, "BranchValue"])
    #: element ends it moves to another bus, and the open branch ends it closes: {end: global bus}
    moves: dict[ElementRef, int] = dataclasses.field(default_factory=dict[ElementRef, int])
    #: the injection (pu, generator convention) of every load / static generator it moves
    injection: dict[ElementRef, complex] = dataclasses.field(default_factory=dict[ElementRef, complex])
    #: the Ybus diagonal admittance (pu) of every shunt it moves
    shunt_y: dict[int, complex] = dataclasses.field(default_factory=dict[int, complex])
    #: the voltage set-point (pu) of every voltage-regulating generator it moves
    gen_vm: dict[int, float] = dataclasses.field(default_factory=dict[int, float])
    unsupported: str = ""
    #: what it asks for, element by element, also where the grid already has it (nothing to do then):
    #: two actions of a strategy may not disagree on it
    asked: dict[ElementRef, float] = dataclasses.field(default_factory=dict[ElementRef, float])


def _empty() -> list[list[int]]:
    return [[] for _ in range(10)]


class TrafoScratch:
    """One copy of a grid on which the transformer admittances of many actions are computed
    (``compile_action``): the copy is made on first use, and before each action the
    transformers an earlier one changed are put back at the grid's ratio and shift, so the values
    are those of a fresh copy per action (a copy of a large grid takes ~1 s)."""

    def __init__(self, grid: LSGrid) -> None:
        self._grid: LSGrid = grid
        self._copy: LSGrid | None = None
        self._changed: set[int] = set()

    def trafos_after(self, action: Action) -> TrafoContainer:
        """The copy's transformers once ``action``'s ratios and shifts are applied (the others
        at the grid's values)."""
        if self._copy is None:
            self._copy = copy.deepcopy(self._grid)
        base = self._grid.get_trafos()
        for el in sorted(self._changed):
            self._copy.change_ratio_trafo(el, float(base[el].ratio))
            self._copy.change_shift_trafo(el, float(base[el].shift_rad))
        for el, ratio in action.trafo_ratio.items():
            self._copy.change_ratio_trafo(int(el), float(ratio))
        for el, deg in action.trafo_shift_deg.items():
            self._copy.change_shift_trafo_deg(int(el), float(deg))
        self._changed = {int(el) for el in action.trafo_ratio} | {int(el) for el in action.trafo_shift_deg}
        return self._copy.get_trafos()


def compile_action(
    grid: LSGrid,
    action: Action,
    n_lines: int,
    current: dict[ElementRef, int] | None = None,
    scratch: TrafoScratch | None = None,
    outer_loops: bool = False,
) -> CompiledAction:
    """``action`` against ``grid`` (its current buses and transformer values). ``current``: the
    grid's ``current_buses``, read once for many actions (it walks every element end);
    ``scratch``: a ``TrafoScratch`` of ``grid`` shared by many actions (else a copy per action
    that changes a transformer value); ``outer_loops``: whether the rows run the outer loops."""
    if current is None:
        current = current_buses(grid)
    trips = _empty()
    placed: set[ElementRef] = set()
    moves: dict[ElementRef, int] = {}
    injection: dict[ElementRef, complex] = {}
    shunt_y: dict[int, complex] = {}
    why = ""
    for name, el, bus in action.bus_items():
        now = current[(name, el)]
        if bus == DISCONNECTED:
            if now == DISCONNECTED:
                continue
            if name in ("line_bus1", "line_bus2", "trafo_bus1", "trafo_bus2"):
                branch = el + (n_lines if name.startswith("trafo") else 0)
                trips[4 if name.endswith("1") else 5].append(branch)
            else:
                trips[_SLOT[name]].append(el)
        else:
            placed.add((name, el))
            if bus == now:
                continue
            if now == DISCONNECTED:
                no = _close_unsupported(grid, name, el, int(bus), current, outer_loops)
                if no:
                    why = why or f"{name}[{el}] is disconnected now: {no}"
                else:
                    moves[(name, el)] = int(bus)
            elif name in _MOVE_UNSUPPORTED:
                why = why or f"{name}[{el}]: {_MOVE_UNSUPPORTED[name]}"
            else:
                moves[(name, el)] = int(bus)
    sn_mva: float = float(grid.get_sn_mva())
    gen_vm: dict[int, float] = {}
    for (name, el), _ in moves.items():
        if name == "gen_bus":
            gen = grid.get_generators()[el]
            why = why or _gen_move_unsupported(grid, el)
            if gen.voltage_regulator_on:
                # its reactive output is free where it regulates: only its active power moves
                injection[(name, el)] = complex(gen.target_p_mw, 0.0) / sn_mva
                gen_vm[el] = float(gen.target_vm_pu)
            else:
                injection[(name, el)] = complex(gen.target_p_mw, gen.target_q_mvar) / sn_mva
        elif name == "load_bus":
            ld = grid.get_loads()[el]
            injection[(name, el)] = -complex(ld.target_p_mw, ld.target_q_mvar) / sn_mva
        elif name == "sgen_bus":
            sg = grid.get_static_generators()[el]
            injection[(name, el)] = complex(sg.target_p_mw, sg.target_q_mvar) / sn_mva
        elif name == "shunt_bus":
            shunt_y[el] = _shunt_admittance(grid, el)
    values: dict[int, BranchValue] = {}
    trafos = grid.get_trafos()
    changed: set[int] = {el for el, r in action.trafo_ratio.items() if r != trafos[el].ratio}
    changed |= {
        el
        for el, deg in action.trafo_shift_deg.items()
        if not np.isclose(np.deg2rad(deg), trafos[el].shift_rad, rtol=0.0, atol=1e-15)
    }
    if changed:
        # lightsim2grid's own admittance after the change (on a copy: the grid is left as it is)
        new_trafos = (scratch if scratch is not None else TrafoScratch(grid)).trafos_after(action)
        for el in sorted(changed):
            values[n_lines + el] = BranchValue(_blocks(trafos[el]), _blocks(new_trafos[el]))
    asked: dict[ElementRef, float] = {(name, el): bus for name, el, bus in action.bus_items()}
    asked.update({(name, el): v for name in VALUE_FIELDS for el, v in getattr(action, name).items()})
    lists: CtgElements = tuple(sorted(set(t)) for t in trips)
    return CompiledAction(lists, frozenset(placed), values, moves, injection, shunt_y, gen_vm, why,
                          asked)


#: element kinds whose moves the first version leaves out (reported per row)
_MOVE_UNSUPPORTED: dict[str, str] = {
    "storage_bus": "storage unit moves are not supported yet",
}


def _close_unsupported(
    grid: LSGrid, name: str, el: int, bus: int, current: dict[ElementRef, int], outer_loops: bool
) -> str:
    """Why the disconnected element end ``name[el]`` cannot be put on the global bus ``bus`` ("" when
    it can): only branch ends are, onto a substation the solved grid has a bus of (a new busbar
    there starts from that bus' voltage and has its nominal voltage)."""
    if name not in OTHER_END:
        return "reconnecting a load, a generator, a shunt or a storage unit is not supported yet"
    me_to_solver = np.asarray(grid.id_me_to_ac_solver(), dtype=np.int64)
    if _solver_bus_near(bus, grid.get_n_sub(), me_to_solver) < 0:
        return "its substation has no bus in the solved grid"
    other = current[(OTHER_END[name], el)]
    if other != DISCONNECTED and me_to_solver[other] < 0:
        return "its other end is on a bus out of the solved grid"
    if me_to_solver[bus] < 0 and bus in current.values():
        return f"bus {bus} holds elements but is out of the solved grid"
    if outer_loops and name.startswith("trafo"):
        # the loops' plan of the regulated transformers is the grid's own: an open one is not in it
        trafo = grid.get_trafos()[el]
        if trafo.phase_regulating or trafo.ratio_regulating:
            return "closing a transformer whose tap changer regulates is not supported with the outer loops"
    return ""


def _solver_bus_near(bus: int, n_sub: int, me_to_solver: IntArray) -> int:
    """The solver bus of the first busbar of ``bus``'s substation the solved grid has, -1 if none."""
    at: IntArray = me_to_solver[bus % n_sub :: n_sub]
    live: IntArray = at[at >= 0]
    return int(live[0]) if live.size else -1


def _gen_move_unsupported(grid: LSGrid, el: int) -> str:
    """Why generator ``el`` cannot move to another bus ("" when it can): the slack, a slack
    participant, a regulator of a remote bus (lightsim2grid's ScenarioSweep refuses them too; it
    also refuses a member of a voltage-control group, which moves here)."""
    gens = grid.get_generators()
    gen = gens[el]
    name = f"gen_bus[{el}]"
    if gen.is_slack:
        return f"{name}: the slack generator cannot move"
    if gen.can_join_slack:
        return f"{name}: a generator taking part in the slack cannot move"
    if not gen.voltage_regulator_on:
        return ""
    if gen.regulated_bus_id != gen.bus_id:
        return f"{name}: a generator regulating a remote bus cannot move"
    # one of a voltage-control group (other machines regulating its bus) leaves the group and
    # holds its new bus alone: the session drops it from the group on that row
    return ""


def _shunt_admittance(grid: LSGrid, shunt: int) -> complex:
    """The shunt's Ybus diagonal admittance (pu), what lightsim2grid stamps for it
    (``ShuntContainer::_fillYbus``): ``(target_p_mw - j target_q_mvar) / sn_mva``, the targets
    of its sections in service. Read off the shunt, no copy of the grid nor power flow (pinned
    against lightsim2grid's Ybus with and without the shunt in test_topo_bus_moves.py)."""
    sh = grid.get_shunts()[shunt]
    return complex(float(sh.target_p_mw), -float(sh.target_q_mvar)) / float(grid.get_sn_mva())


@contextlib.contextmanager
def gc_paused() -> Generator[None, None, None]:
    """Python's cyclic garbage collector off for the block (back as it was after it). Building a
    batch's rows allocates millions of small objects that all stay alive until the session takes
    them: every collection pass would walk them again (a fifth of the setup of 36k strategy rows)."""
    was_on: bool = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_on:
            gc.enable()


def _blocks(branch: LineInfo | TrafoInfo) -> BranchBlocks:
    return BranchBlocks(
        (complex(branch.yac_eff_11), complex(branch.yac_eff_12),
         complex(branch.yac_eff_21), complex(branch.yac_eff_22)),
        (complex(branch.yac_11), complex(branch.yac_12), complex(branch.yac_21), complex(branch.yac_22)))


def _ctg_ends(ctg: Sequence[Collection[int]], n_lines: int) -> set[ElementRef]:
    """The element ends a contingency row takes out (``ctg``: the ten contingency lists)."""
    out: set[ElementRef] = set()

    def branch_ends(b: int, sides: tuple[str, ...]) -> None:
        kind = "line" if b < n_lines else "trafo"
        el = b if b < n_lines else b - n_lines
        for s in sides:
            out.add((f"{kind}_bus{s}", el))

    for b in ctg[0]:
        branch_ends(b, ("1", "2"))
    for b in ctg[4]:
        branch_ends(b, ("1",))
    for b in ctg[5]:
        branch_ends(b, ("2",))
    for name, slot in _SLOT.items():
        out |= {(name, el) for el in ctg[slot]}
    return out


@dataclasses.dataclass(frozen=True)
class UnionPlan:
    """The spare buses and union Ybus entries the moves of a batch need (solver numbering: the
    n base solver buses, then the spares). Empty: today's base pattern."""

    n_solver: int
    spare_global: list[int]
    parents: list[int]
    entries: list[tuple[int, int]]
    #: global bus -> solver bus, spares included
    solver_of_global: dict[int, int]

    @property
    def n_spare(self) -> int:
        return len(self.spare_global)

    def is_empty(self) -> bool:
        return not self.spare_global and not self.entries


def plan_union(
    grid: LSGrid,
    compiled: Sequence[CompiledAction],
    combos: Iterable[tuple[int, ...]],
    n_lines: int,
    branch_from: IntArray,
    branch_to: IntArray,
) -> UnionPlan:
    """Spare buses (moved-to buses no base solver bus is) and the union entries of every action
    combination a strategy uses (the moved stamps of each branch, a moved injection's diagonal).

    The pattern is built ONCE, over every strategy registered on the analysis, before the first
    run: phase 1, phase 2 and every chunk of either solve on it (a row whose actions move nothing
    carries zeros at the extra entries), and it is rebuilt only when the actions / strategies
    change. The prototype (gpu-security-analysis) builds a smaller union per block of strategies
    instead: less fill per row, one pattern per block. If building it upfront ever shows (many
    actions, a large grid), it could be streamed while the GPU works on the first rows -- but
    rows already on the device were analysed on the pattern known when they were loaded, so that
    needs a join of patterns (a pattern that only grows, and a new analysis when it does), not
    just a background thread."""
    me_to_solver = np.asarray(grid.id_me_to_ac_solver(), dtype=np.int64)
    n_solver: int = int(grid.get_Ybus_solver().shape[0])
    current = current_buses(grid)
    branch_from, branch_to = _live_ends(current, n_lines, branch_from, branch_to)
    solver_of_global: dict[int, int] = {}
    spare_global: list[int] = []
    parents: list[int] = []
    for a in compiled:
        for ref, g in a.moves.items():
            if g in solver_of_global or me_to_solver[g] >= 0:
                continue
            solver_of_global[g] = n_solver + len(spare_global)
            spare_global.append(g)
            # the bus it leaves; a closed end leaves none: a live busbar of the same substation
            now = current[ref]
            parents.append(int(me_to_solver[now]) if now >= 0
                           else _solver_bus_near(g, grid.get_n_sub(), me_to_solver))

    def solver(g: int) -> int:
        return solver_of_global[g] if g in solver_of_global else int(me_to_solver[g])

    entries: set[tuple[int, int]] = {(s, s) for s in solver_of_global.values()}
    for combo in combos:
        moves: dict[ElementRef, int] = {}
        for k in combo:
            moves.update(compiled[k].moves)
        for f, t in _moved_branch_ends(moves, n_lines, branch_from, branch_to, solver).values():
            ends = [x for x in (f, t) if x >= 0]
            entries |= {(i, j) for i in ends for j in ends}
        for (name, _), g in moves.items():
            if not name.startswith(("line", "trafo")):
                entries.add((solver(g), solver(g)))
    if not spare_global:
        # merges only: the entries the base pattern already has are not new
        Y = grid.get_Ybus_solver()
        entries = {(i, j) for i, j in entries if Y[i, j] == 0}
    return UnionPlan(n_solver, spare_global, parents, sorted(entries), {**solver_of_global})


def _live_ends(
    current: dict[ElementRef, int], n_lines: int, branch_from: IntArray, branch_to: IntArray
) -> tuple[IntArray, IntArray]:
    """The (from, to) solver buses of every branch, -1 at an open end, also when the
    arrays still name the bus it was on (a caller's own ``set_branch_data``)."""
    ends: list[IntArray] = []
    for side, buses in (("1", branch_from), ("2", branch_to)):
        out: IntArray = np.array(buses, dtype=np.int64)
        for b in range(len(out)):
            ref = (f"line_bus{side}", b) if b < n_lines else (f"trafo_bus{side}", b - n_lines)
            if current[ref] == DISCONNECTED:
                out[b] = -1
        ends.append(out)
    return ends[0], ends[1]


def _moved_branch_ends(
    moves: dict[ElementRef, int],
    n_lines: int,
    branch_from: IntArray,
    branch_to: IntArray,
    solver: Callable[[int], int],
) -> dict[int, tuple[int, int]]:
    """{branch: (new from, new to)} in solver numbering for every branch an end of which moves or
    closes (-1: an end still open)."""
    out: dict[int, tuple[int, int]] = {}
    for (name, el), g in moves.items():
        if not name.startswith(("line", "trafo")):
            continue
        b = el + (n_lines if name.startswith("trafo") else 0)
        f, t = out.get(b, (int(branch_from[b]), int(branch_to[b])))
        out[b] = (solver(g), t) if name.endswith("1") else (f, solver(g))
    return out


@dataclasses.dataclass(frozen=True)
class TopologyContext:
    """What the rows' moves need of the grid, once per run: the union plan, branch ends and
    admittances (solver numbering), the element ends per solver bus in the base case."""

    plan: UnionPlan
    n_lines: int
    #: -1 at an end open in the base case
    branch_from: IntArray
    branch_to: IntArray
    branch_y: list[BranchBlocks]
    occupancy: IntArray
    me_to_solver: IntArray
    current: dict[ElementRef, int]
    #: solver bus -> the machines holding its voltage in the base case (see _regulators)
    regulators: dict[int, frozenset[ElementRef]] = dataclasses.field(
        default_factory=dict[int, frozenset[ElementRef]])
    #: the solver bus of the angle reference (-1: unknown)
    reference: int = -1

    def solver(self, g: int) -> int:
        return self.plan.solver_of_global[g] if g in self.plan.solver_of_global else int(self.me_to_solver[g])


def topology_context(
    grid: LSGrid, plan: UnionPlan, n_lines: int, branch_from: IntArray, branch_to: IntArray
) -> TopologyContext:
    """The context of a run's rows (``plan``: its union, set on the session)."""
    me_to_solver = np.asarray(grid.id_me_to_ac_solver(), dtype=np.int64)
    occupancy = np.zeros(plan.n_solver + plan.n_spare, dtype=np.int64)
    for _, bus in current_buses(grid).items():
        if bus >= 0 and me_to_solver[bus] >= 0:
            occupancy[me_to_solver[bus]] += 1
    branches: list[LineInfo | TrafoInfo] = [*grid.get_lines(), *grid.get_trafos()]
    current = current_buses(grid)
    branch_from, branch_to = _live_ends(current, n_lines, branch_from, branch_to)
    return TopologyContext(plan, n_lines, branch_from, branch_to, [_blocks(b) for b in branches],
                           occupancy, me_to_solver, current, _regulators(grid, me_to_solver),
                           int(np.asarray(grid.get_slack_ids_solver())[0]))


def _regulators(grid: LSGrid, me_to_solver: IntArray) -> dict[int, frozenset[ElementRef]]:
    """Solver bus -> every machine holding its voltage in the base case, keyed on the bus it
    REGULATES (a remote regulator holds its regulated bus, not its own): the voltage-regulating
    generators (not treated as off), storage units and VSC converter stations, and the SVCs in
    voltage mode -- the controllers the session counts. ``("hvdc_station1" / "2", line id)``
    names a station."""
    regulators: dict[int, set[ElementRef]] = {}

    def add(bus: int, ref: ElementRef) -> None:
        if 0 <= bus < len(me_to_solver) and me_to_solver[bus] >= 0:
            regulators.setdefault(int(me_to_solver[bus]), set()).add(ref)

    # lightsim2grid's GeneratorContainer::_treated_as_off: a pseudo-off generator holds nothing
    turned_off_pv: bool = bool(grid.get_turnedoff_gen_pv())
    for g in grid.get_generators():
        pseudo_off = not g.is_slack and abs(g.slack_weight) < 1e-7 and abs(g.target_p_mw) < 1e-7
        if g.connected and g.voltage_regulator_on and not (pseudo_off and not turned_off_pv):
            add(int(g.regulated_bus_id), ("gen_bus", int(g.id)))
    for s in grid.get_storages():
        if s.connected and s.voltage_regulator_on:
            add(int(s.bus_id), ("storage_bus", int(s.id)))  # a unit holds its own bus only
    for sv in grid.get_svcs():
        if sv.connected and int(sv.regulation_mode) == 1:  # VOLTAGE
            add(int(sv.regulated_bus_id), ("svc", int(sv.id)))
    for h in grid.get_dclines():
        for side, st in (("1", h.station1), ("2", h.station2)):
            if st.connected and st.voltage_regulator_on and int(st.converter_type) == 0:  # VSC
                add(int(st.bus_id), (f"hvdc_station{side}", int(h.id)))
    return {b: frozenset(r) for b, r in regulators.items()}


@dataclasses.dataclass(frozen=True)
class StrategyRow:
    """The session row of a strategy: ``elements`` (the ten contingency lists, ``None`` when it
    cannot run, ``reason`` saying why), ``triplets`` (its Ybus value changes, subtracted) and
    ``blocks`` (the admittance and the solver buses, -1 for an open end, of the branches whose value or
    ends it changes, for their flows)."""

    elements: CtgElements | None
    triplets: list[Triplet] = dataclasses.field(default_factory=list[Triplet])
    blocks: dict[int, RowBranch] = dataclasses.field(default_factory=dict[int, RowBranch])
    reason: str = ""
    #: BASE buses its moves leave with no element: always masked (a spare bus the row does not
    #: use is masked by the session itself, so it is never listed here)
    empty_buses: list[int] = dataclasses.field(default_factory=list[int])
    #: (bus, dS pu) added to the row's Sbus (moved injections)
    sbus: list[tuple[int, complex]] = dataclasses.field(default_factory=list[tuple[int, complex]])
    #: base PV buses its moved generators leave without a regulator (PQ on this row)
    pv_release: list[int] = dataclasses.field(default_factory=list[int])
    #: (bus, |V| pu) its moved generators hold PV
    pv_set: list[tuple[int, float]] = dataclasses.field(default_factory=list[tuple[int, float]])
    #: (generator, solver bus) of every generator it moves (the outer loops see it there)
    gen_bus: list[tuple[int, int]] = dataclasses.field(default_factory=list[tuple[int, int]])
    #: the same for the loads
    load_bus: list[tuple[int, int]] = dataclasses.field(default_factory=list[tuple[int, int]])


@dataclasses.dataclass(frozen=True)
class HeldElements:
    """What the session keeps at the grid's own buses and values, whatever a row does with it: a row
    changing one of them would come back as if it had not, so it is refused (``strategy_row``)."""

    #: transformers and shunts the outer loops re-stamp from the grid's values (BranchControl,
    #: ShuntControl); one the row opens is left alone by its loop
    loop_trafos: frozenset[int] = frozenset()
    loop_shunts: frozenset[int] = frozenset()
    #: the phase shifters of ``loop_trafos`` whose active power PhaseControl leaves alone in the grid,
    #: which their transformer alone holds together: its solve reserved no angle unknown for them, so
    #: a row giving them another path (they regulate there) cannot run
    idle_shifters: frozenset[int] = frozenset()
    #: generators of the physical checks' plans (reactive capability per bus, PQ -> PV release)
    checked_gens: frozenset[int] = frozenset()


def held_elements(grid: LSGrid, outer_loops: bool, physical_checks: bool) -> HeldElements:
    """``HeldElements`` of a solved grid. The loops' are the ones its solve reserved
    (lightsim2grid's ``OuterControlLayout``): a tap changer flagged regulating whose loop is not on the
    grid is a fixed transformer."""
    trafos: set[int] = set()
    shunts: set[int] = set()
    idle: set[int] = set()
    if outer_loops:
        from lightsim2grid.lightsim2grid_cpp import RegulationMode

        layout = grid.get_algo().get_outer_control_layout()
        trafos = {int(b.trafo) for b in layout.branches}
        shunts = {int(sh) for c in layout.shunts for sh in c.shunts}
        infos = grid.get_trafos()
        idle = {int(b.trafo) for b in layout.branches if b.phase and not b.shift_column
                and infos[int(b.trafo)].phase_regulation_mode == RegulationMode.ACTIVE_POWER}
    gens = {int(g.id) for g in grid.get_generators() if g.voltage_regulator_on or g.can_be_pv} \
        if physical_checks else set[int]()
    return HeldElements(frozenset(trafos), frozenset(shunts), frozenset(idle), frozenset(gens))


def _woken_shifter(ends: Collection[tuple[int, tuple[int, int]]], idle: Collection[int], n_lines: int) -> int:
    """The first of the ``idle`` transformers whose two ends another path joins, among the row's
    branches closed at both ends (``(branch, (from, to))``); -1: none."""
    at = dict(ends)
    for tr in sorted(idle):
        if n_lines + tr not in at:
            continue   # the row opens it
        parent: dict[int, int] = {}

        def root(x: int, parent: dict[int, int] = parent) -> int:
            while parent.setdefault(x, x) != x:
                x = parent[x]
            return x

        for b, (f, t) in ends:
            if b != n_lines + tr:
                parent[root(f)] = root(t)
        f, t = at[n_lines + tr]
        if root(f) == root(t):
            return tr
    return -1


def _held_unsupported(
    changed: Collection[int], moves: Collection[ElementRef], held: HeldElements, n_lines: int
) -> str:
    """Why a row changing the block or the ends of the branches ``changed`` (those it opens left out) and
    moving ``moves`` cannot run, because of what the session holds ("" when it can)."""
    for b in sorted(changed):
        if b - n_lines in held.loop_trafos:
            return (f"changes transformer {b - n_lines}, whose tap changer an outer loop regulates from the "
                    "grid's own values and buses: not supported yet")
    for name, el in sorted(moves):
        if name == "shunt_bus" and el in held.loop_shunts:
            return f"moves shunt {el}, whose sections an outer loop regulates at its bus: not supported yet"
        if name == "gen_bus" and el in held.checked_gens:
            return (f"moves generator {el}, which the physical checks (compute_physical_violations) watch at "
                    "its bus: not supported yet")
    return ""


def strategy_row(
    ctg: CtgElements,
    actions: Sequence[CompiledAction],
    n_lines: int,
    branch_from: IntArray,
    branch_to: IntArray,
    topo: TopologyContext | None = None,
    held: HeldElements | None = None,
) -> StrategyRow:
    """The session row of a strategy: its contingency's elements and its actions' trips, and the
    Ybus changes of the branch values its actions set (``branch_from`` / ``branch_to``: solver
    buses of every branch, -1 for a Kron-reduced end; ``held``: what the session cannot see changed)."""
    held = HeldElements() if held is None else held
    for a in actions:
        if a.unsupported:
            return StrategyRow(None, reason=a.unsupported)
    # an element end its contingency trips stays out whatever the actions do with it (the
    # contingency's breakers stay open, as in OpenLoadFlow's security analysis): their moves of
    # it are dropped, the rest of each action applies
    out_ends = _ctg_ends(ctg, n_lines)
    actions = [
        dataclasses.replace(a, moves={ref: g for ref, g in a.moves.items() if ref not in out_ends})
        if a.placed & out_ends else a
        for a in actions
    ]
    why = _contradiction(actions, out_ends)
    if why:
        return StrategyRow(None, reason=why)
    lists = [set(x) for x in ctg]
    for a in actions:
        for k in range(10):
            lists[k] |= set(a.trips[k])
    # opened at both ends one way or another: a trip (as add_contingencies has it)
    both = lists[0] | (lists[4] & lists[5])
    lists[0] = both
    lists[4] -= both
    lists[5] -= both
    # branch values: a branch the row opens at both ends keeps no admittance to change
    values: dict[int, BranchValue] = {}
    for a in actions:
        for b, v in a.values.items():
            if b in lists[0]:
                continue
            if values.setdefault(b, v) != v:
                return StrategyRow(None, reason=f"two of its actions set different values on branch {b} "
                                                "(one action may set its ratio and its angle)")
    # bus moves (step B.2) and closed ends: stamps from the old ends to the new, moved injections,
    # empty buses
    moves: dict[ElementRef, int] = {}
    injection: dict[ElementRef, complex] = {}
    shunt_y: dict[int, complex] = {}
    gen_vm: dict[int, float] = {}
    for a in actions:
        gen_vm.update(a.gen_vm)
        for ref, g in a.moves.items():
            if moves.get(ref, g) != g:
                name, el = ref
                return StrategyRow(None, reason=f"two of its actions move {name}[{el}] to different buses")
            moves[ref] = g
        injection.update(a.injection)
        shunt_y.update(a.shunt_y)
    opened: set[int] = lists[0] | lists[4] | lists[5]
    moved_branches = {el + (n_lines if name.startswith("trafo") else 0)
                      for name, el in moves if name.startswith(("line", "trafo"))}
    why = _held_unsupported((values.keys() | moved_branches) - opened, moves, held, n_lines)
    if why:
        return StrategyRow(None, reason=why)
    if moves and topo is None:
        return StrategyRow(None, reason="bus moves need the union pattern of the batch")
    moved: dict[int, tuple[int, int]] = {}
    if topo is not None:
        moved = _moved_branch_ends(moves, n_lines, topo.branch_from, topo.branch_to, topo.solver)
    # every branch the row changes, its value, its ends or both: its block out of the ends it has once
    # the row's trips are applied, the new one in at its new ends (-1: open)
    triplets: list[Triplet] = []
    blocks: dict[int, RowBranch] = {}
    ends_changed: list[tuple[int, int]] = []  # (old, new) solver bus of every branch end
    for b in sorted(moved.keys() | values.keys()):
        if b in lists[0]:
            continue  # the row trips it: nothing left to change
        base_ends = f, t = int(branch_from[b]), int(branch_to[b])
        f2, t2 = moved.get(b, base_ends)
        open_side: int = 1 if b in lists[4] else 2 if b in lists[5] else 0
        if open_side:
            # opened at one end by the row (its actions or its contingency): the session's one-end trip
            # leaves the block of the ends still closed (append_one_side_trips), changed below. The
            # branch stays one of the row's opened ones (flows, the outer loops' view).
            kind, el = ("line", b) if b < n_lines else ("trafo", b - n_lines)
            if (f"{kind}_bus{open_side}", el) in moves:
                return StrategyRow(
                    None, reason=f"{kind}_bus{open_side}[{el}] is both opened and moved by its actions")
            f, f2 = (-1, -1) if open_side == 1 else (f, f2)
            t, t2 = (-1, -1) if open_side == 2 else (t, t2)
        if (f, t) == (-1, -1) == (f2, t2):
            continue  # its last closed end opened
        if b in values:
            base, new = values[b].base, values[b].new
        else:
            assert topo is not None  # moved: there are moves
            base = new = topo.branch_y[b]
        y_old, y_new = base.with_ends(base_ends, (f, t)), new.with_ends(base_ends, (f2, t2))
        for (i, j), y0, y1 in zip(((f, f), (f, t), (t, f), (t, t)), y_old, y_new, strict=True):
            if i >= 0 and j >= 0:
                d = y0 - y1 if (f, t) == (f2, t2) else y0
                triplets.append((i, j, d.real, d.imag))  # subtracted
        if (f, t) != (f2, t2):
            for (i, j), y1 in zip(((f2, f2), (f2, t2), (t2, f2), (t2, t2)), y_new, strict=True):
                if i >= 0 and j >= 0:
                    triplets.append((i, j, -y1.real, -y1.imag))  # added
        blocks[b] = (y_new, f2, t2)
        ends_changed += [(f, f2), (t, t2)]
    if topo is None or not moves:
        return StrategyRow(tuple(sorted(x) for x in lists), triplets, blocks)
    if held.idle_shifters and moved:
        now = [(b, blocks[b][1:] if b in blocks else (int(branch_from[b]), int(branch_to[b])))
               for b in range(len(branch_from)) if b not in opened]
        tr = _woken_shifter([(b, e) for b, e in now if min(e) >= 0], held.idle_shifters, n_lines)
        if tr >= 0:
            return StrategyRow(None, reason=f"gives another path to the flow of transformer {tr}, whose "
                                            "phase shifter has no active power control in the grid's own "
                                            "topology (it alone connects its two sides there): not "
                                            "supported yet")
    occupancy: IntArray = topo.occupancy.copy()
    sbus: list[tuple[int, complex]] = []
    left: set[int] = set()  # the base buses its moves take an element end off
    for old, new_bus in ends_changed:
        if old == new_bus:
            continue
        if new_bus >= 0:
            occupancy[new_bus] += 1
        if old >= 0:
            occupancy[old] -= 1
            left.add(old)
    for (name, el), g in moves.items():
        if name.startswith(("line", "trafo")):
            continue
        old = int(topo.me_to_solver[topo.current[(name, el)]])
        new = topo.solver(g)
        if name == "shunt_bus":
            y_sh = shunt_y[el]
            triplets += [(old, old, y_sh.real, y_sh.imag), (new, new, -y_sh.real, -y_sh.imag)]
        else:
            s_inj = injection[(name, el)]
            sbus += [(old, -s_inj), (new, s_inj)]
        occupancy[old] -= 1
        occupancy[new] += 1
        left.add(old)
    # the element ends the row takes out (its contingency's and its actions' trips) hold no bus
    # any more: a bus its moves leave with only those is empty too
    for ref in _ctg_ends(tuple(lists), topo.n_lines):
        bus = topo.current.get(ref, DISCONNECTED)
        if ref not in moves and bus >= 0 and topo.me_to_solver[bus] >= 0:
            occupancy[topo.me_to_solver[bus]] -= 1
    # the base buses its moves empty (the spares are masked by the session unless used); a bus
    # its trips alone empty is left to the session, as on its contingency's row
    empty = [b for b in sorted(left) if b < topo.plan.n_solver and occupancy[b] <= 0]
    if topo.reference in empty:
        # every row shares the grid's angle reference (its bus has no angle unknown): no equation
        # would set the row's angles
        return StrategyRow(None, reason=f"leaves nothing on solver bus {topo.reference}, the angle reference "
                                        "(LSGrid.set_angle_ref_bus chooses another): not supported yet")
    pv_release, pv_set, why = _voltage_control_of_moves(moves, gen_vm, lists, topo)
    if why:
        return StrategyRow(None, reason=why)
    gen_bus = sorted((el, topo.solver(g)) for (name, el), g in moves.items() if name == "gen_bus")
    load_bus = sorted((el, topo.solver(g)) for (name, el), g in moves.items() if name == "load_bus")
    return StrategyRow(tuple(sorted(x) for x in lists), triplets, blocks, empty_buses=empty, sbus=sbus,
                       pv_release=pv_release, pv_set=pv_set, gen_bus=gen_bus, load_bus=load_bus)


def _contradiction(actions: Sequence[CompiledAction], out_ends: set[ElementRef]) -> str:
    """Why the actions of one strategy cannot go together ("" when they can): two of them ask for
    different buses or values on one element, "where it is now" included (``Action.combine`` raises on
    the same ones). What the contingency takes out (``out_ends``) stays out, whatever they ask."""
    if len(actions) < 2:
        return ""
    asked: dict[ElementRef, float] = {}
    for a in actions:
        for (name, el), v in a.asked.items():
            if asked.setdefault((name, el), v) == v:
                continue
            ends = {("trafo_bus1", el), ("trafo_bus2", el)} if name in VALUE_FIELDS else {(name, el)}
            if not ends <= out_ends:  # open at one end, a transformer still has its values
                what = "set different values on" if name in VALUE_FIELDS else "ask for different buses of"
                return f"two of its actions {what} {name}[{el}]"
    return ""


def _voltage_control_of_moves(
    moves: dict[ElementRef, int], gen_vm: dict[int, float], lists: list[set[int]], topo: TopologyContext
) -> tuple[list[int], list[tuple[int, float]], str]:
    """The PV buses a row's moved regulating generators leave without a regulator (released),
    the buses they hold PV at their set-point, and why the row cannot run ("" when it can): a
    bus another regulator holds, or two set-points on one bus."""
    moved: dict[int, int] = {
        el: topo.solver(g) for (name, el), g in moves.items() if name == "gen_bus" and el in gen_vm
    }
    if not moved:
        return [], [], ""
    # what the row takes away from a bus: the generators it moves, and the controllers it trips
    gone: set[ElementRef] = {("gen_bus", el) for el in moved} | {("gen_bus", g) for g in lists[3]}
    gone |= {("storage_bus", s) for s in lists[7]} | {("svc", s) for s in lists[8]}
    gone |= {(f"hvdc_station{side}", h) for h in lists[9] for side in ("1", "2")}
    release: list[int] = []
    for el in moved:
        old = int(topo.me_to_solver[topo.current[("gen_bus", el)]])
        if old in topo.regulators and not (topo.regulators[old] - gone):
            release.append(old)
    pv: dict[int, float] = {}
    for el, new in moved.items():
        if topo.regulators.get(new, frozenset()) - gone:
            return [], [], f"gen_bus[{el}] is moved onto a bus another regulator holds"
        if new in pv and pv[new] != gen_vm[el]:
            return [], [], f"two generators moved onto bus {new} hold different set-points"
        pv[new] = gen_vm[el]
    return sorted(set(release)), sorted(pv.items()), ""


@dataclasses.dataclass
class RowMap:
    """The rows the session solved (``session_rows``: their index in the caller's rows) among
    the ``n_out`` rows the caller sees; ``reasons``: why a row did not run (``""`` for the rows
    that ran and the ones not asked for); ``released``: per session row, whether it ran (a
    strategy whose contingency failed the condition did not; None: every one)."""

    n_out: int
    session_rows: IntArray
    reasons: list[str]
    released: BoolArray | None = None

    def session_pos(self, rows: IntArray) -> IntArray:
        """Per caller row, its position among the session rows; -1 for a row that did not run."""
        out: IntArray = np.full(self.n_out, -1, dtype=np.int64)
        pos, run = self._run_rows()
        out[run] = pos
        return out[np.asarray(rows, dtype=np.int64)]

    def _run_rows(self) -> tuple[IntArray, IntArray]:
        """(the session positions that ran, their caller rows)."""
        if self.released is None:
            return np.arange(len(self.session_rows)), self.session_rows
        pos: IntArray = np.flatnonzero(self.released)
        return pos, self.session_rows[pos]

    @property
    def ran(self) -> BoolArray:
        out = np.zeros(self.n_out, dtype=bool)
        out[self._run_rows()[1]] = True
        return out

    def expand(self, values: NDArray[Any], fill: Any) -> NDArray[Any]:
        """``values`` (one per session row) on the caller's rows that ran, ``fill`` elsewhere."""
        values = np.asarray(values)
        out = np.full((self.n_out,) + values.shape[1:], fill, dtype=values.dtype)
        pos, rows = self._run_rows()
        out[rows] = values[pos]
        return out

    def expand_list(self, values: Sequence[T], fill: Callable[[], T]) -> list[T]:
        out: list[T] = [fill() for _ in range(self.n_out)]
        for i, r in zip(*self._run_rows(), strict=False):
            out[int(r)] = values[int(i)]
        return out
