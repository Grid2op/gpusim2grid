# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Strategies over every field of ``Action``, every row checked against lightsim2grid's one-off solve
of its final state (``tests/python/topology_actions/test_topo_action_coverage*.py``).

A grid's state is one dict: the global bus of every element end (-1: open), and the ratio and shift
(degrees) of every transformer, keyed as the fields of ``Action``. ``edits`` lists every change of
one entry; ``draw_rows`` makes strategies of them, each focused on one entry in turn, so that a
field added to ``Action`` is drawn without a change here. ``mismatches`` puts a copy of the grid in
each row's final state with lightsim2grid's own calls (never ``Action.apply_to``) and compares the
voltages, the flows, the violations and the loading."""

from __future__ import annotations

import copy
import dataclasses
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from gpusim2grid import RowStatus
from gpusim2grid.actions import (
    BUS_FIELDS,
    DISCONNECTED,
    OTHER_END,
    VALUE_FIELDS,
    Action,
    ElementRef,
    current_buses,
    element_substations,
)
from tests.python.helpers.topo import MAX_IT, TOL
from tests.python.helpers.topo_branch_ends import _set_ends

if TYPE_CHECKING:
    from lightsim2grid.lightsim2grid_cpp import LSGrid
    from typing_extensions import Unpack

    from gpusim2grid import ContingencyAnalysisGPU, MultiGridContingencyAnalysisGPU
    from gpusim2grid._kwargs import ContingencyAnalysisKwargs as CAKwargs
    from gpusim2grid._typing import BoolArray, ComplexArray, FloatArray, IntArray

#: the global bus of every element end (-1: open), every transformer's ratio and shift (degrees)
State = dict[ElementRef, float]
#: a contingency: the ten lists of ``ContingencyAnalysisGPU.add_contingencies``
Contingency = tuple[list[int], ...]
#: a violation: element type, element id (a bus' is its global id), side, violation type
Record = tuple[str, int, int, str]

#: what an edit does to its entry
OPS: tuple[str, ...] = ("keep", "open", "move", "close", "change")
_INJECTIONS: tuple[str, ...] = tuple(f for f in BUS_FIELDS if f not in OTHER_END)
#: (field, op) the batch refuses today, with a reason: every other one must be run
NOT_PLAYABLE: frozenset[tuple[str, str]] = frozenset(
    {("storage_bus", "move")} | {(f, "close") for f in _INJECTIONS}
)
#: pu: below it a bus is at the other root of its equations, reached too slowly to be compared
COLLAPSED: float = 0.3
#: a value this close (relatively) to its limit may be on either side of it
NEAR_LIMIT: float = 1e-4
#: MVA: closer to its reactive limit than about 0.01, lightsim2grid does not report a bus whatever
#: ``tol_mva`` says, gpusim2grid does (on a plain contingency too: not what these tests are about)
NEAR_LIMIT_MVA: float = 0.05
_SLOT: dict[str, int] = {"shunt_bus": 1, "load_bus": 2, "gen_bus": 3, "sgen_bus": 6, "storage_bus": 7}
_LS2G_NAME: dict[str, str] = {
    "load_bus": "load",
    "gen_bus": "gen",
    "sgen_bus": "sgen",
    "shunt_bus": "shunt",
    "storage_bus": "storage",
}


# ------------------------------------------------------------------------------------------- states
def read_state(grid: LSGrid) -> State:
    """Where ``grid`` has every element end, and its transformers' values."""
    state: State = dict(current_buses(grid))
    for t in grid.get_trafos():
        state[("trafo_ratio", t.id)] = float(t.ratio)
        state[("trafo_shift_deg", t.id)] = float(np.rad2deg(t.shift_rad))
    return state


def write_state(grid: LSGrid, state: State) -> None:
    """Put ``grid`` in ``state`` with lightsim2grid's own calls."""
    for t in grid.get_trafos():
        ratio, shift = state[("trafo_ratio", t.id)], state[("trafo_shift_deg", t.id)]
        if ratio != t.ratio:
            grid.change_ratio_trafo(t.id, ratio)
        if shift != np.rad2deg(t.shift_rad):
            grid.change_shift_trafo_deg(t.id, shift)
    for _ in range(2):  # a change_bus may close the other end of a branch
        now = current_buses(grid)
        for (name, el), was in now.items():
            bus = int(state[(name, el)])
            if was == bus:
                continue
            if name in OTHER_END:
                _set_ends(grid, name.split("_")[0], el, {int(name[-1]): None if bus < 0 else bus})
            elif bus < 0:
                getattr(grid, f"deactivate_{_LS2G_NAME[name]}")(el)
            else:
                getattr(grid, f"reactivate_{_LS2G_NAME[name]}")(el)
                getattr(grid, f"change_bus_{_LS2G_NAME[name]}")(el, bus)
    got = read_state(grid)
    assert all(
        got[k] == state[k] if k[0] in BUS_FIELDS else np.isclose(got[k], state[k], rtol=1e-12) for k in state
    ), "lightsim2grid is not in the state asked"


def branch_of(end: ElementRef, n_lines: int) -> int:
    """The branch id (lines then transformers) of a branch end or a transformer value."""
    return end[1] + (n_lines if end[0].startswith("trafo") else 0)


def slack_bus(grid: LSGrid, state: State) -> int:
    """The bus ``state`` has the first slack generator on (``grid``'s when it is out: the solve keeps
    its reference there)."""
    g = next(g for g in grid.get_generators() if g.is_slack)
    return int(state[("gen_bus", g.id)]) if state[("gen_bus", g.id)] != DISCONNECTED else int(g.bus_id)


def emptied_by_openings(state: State, edited: State, final: State) -> bool:
    """Whether the row leaves a bus of the grid with no element at all, by openings alone: without
    ``handle_disconnected_grid`` it is skipped as islanded, as a contingency's row is."""

    def held(s: State) -> set[int]:
        return {int(b) for (name, _), b in s.items() if name in BUS_FIELDS and b != DISCONNECTED}

    moved_off = {
        int(state[k])
        for k, b in edited.items()
        if k[0] in BUS_FIELDS and DISCONNECTED != final[k] != state[k]
    }
    return bool(held(state) - held(final) - moved_off)


def main_component(state: State, slack: int) -> tuple[set[int], bool]:
    """The buses connected to ``slack``, and whether every bus holding an element is one of them."""
    buses = {int(b) for (name, _), b in state.items() if name in BUS_FIELDS and b != DISCONNECTED}
    near: dict[int, set[int]] = {b: set() for b in buses}
    for (name, el), b in state.items():
        if name in ("line_bus1", "trafo_bus1"):
            other = int(state[(OTHER_END[name], el)])
            if DISCONNECTED not in (b, other):
                near[int(b)].add(other)
                near[other].add(int(b))
    seen, todo = {slack}, [slack]
    while todo:
        for b in near.get(todo.pop(), set()) - seen:
            seen.add(b)
            todo.append(b)
    return seen, buses <= seen


def without_islands(state: State, main: set[int]) -> State:
    """``state`` with every element off the buses ``main`` out."""
    return {k: b if k[0] in VALUE_FIELDS or b in main else float(DISCONNECTED) for k, b in state.items()}


# ---------------------------------------------------------------------------------------- strategies
@dataclasses.dataclass(frozen=True)
class Row:
    """One strategy: its contingency (an index), and the changes its actions ask, all together
    (``edits``) and action by action (``parts``, in the strategy's order)."""

    ctg: int
    edits: State
    parts: tuple[State, ...]

    def actions(self) -> list[Action]:
        return [to_action(p) for p in self.parts]


def to_action(edits: State) -> Action:
    fields: dict[str, dict[int, Any]] = defaultdict(dict)
    for (name, el), v in edits.items():
        fields[name][el] = int(v) if name in BUS_FIELDS else v
    return Action(**fields)


def op_of(ref: ElementRef, now: float, asked: float) -> str:
    """Which of ``OPS`` an edit is."""
    if now == asked:
        return "keep"
    if ref[0] not in BUS_FIELDS:
        return "change"
    return "open" if asked == DISCONNECTED else "close" if now == DISCONNECTED else "move"


def edits(state: State, subs: dict[ElementRef, int], n_sub: int) -> list[tuple[ElementRef, float]]:
    """Every change of one entry of ``state``: opened, put on either busbar (one of them the bus it is
    on), a transformer value changed or set to what it is."""
    out: list[tuple[ElementRef, float]] = []
    for ref, now in state.items():
        if ref[0] in VALUE_FIELDS:
            out += [(ref, now), (ref, now * 1.04 if ref[0] == "trafo_ratio" else now + 4.0)]
        else:
            out += [(ref, b) for b in (DISCONNECTED, subs[ref], subs[ref] + n_sub)]
    return out


def tripped_ends(ctg: Contingency, n_lines: int) -> set[ElementRef]:
    """The element ends a contingency takes out: they stay out whatever the actions ask."""
    out: set[ElementRef] = {(name, el) for name, slot in _SLOT.items() for el in ctg[slot]}
    for slot, sides in ((0, (1, 2)), (4, (1,)), (5, (2,))):
        for b in ctg[slot]:
            kind, el = ("line", b) if b < n_lines else ("trafo", b - n_lines)
            out |= {(f"{kind}_bus{s}", el) for s in sides}
    return out


def draw_contingencies(rng: np.random.Generator, grid: LSGrid, state: State) -> list[Contingency]:
    """One of a branch already open (it changes nothing), then every kind of trip: both ends of a
    branch, one end, each kind of element, a branch with a load. Never a slack generator."""
    n_lines = len(grid.get_lines())
    n_branch = n_lines + len(grid.get_trafos())

    def empty() -> list[list[int]]:
        return [[] for _ in range(10)]

    slack = {g.id for g in grid.get_generators() if g.is_slack}
    out = [empty()]
    out[0][0] = [
        next(
            branch_of(e, n_lines)
            for e, b in state.items()
            if e[0] in ("line_bus1", "trafo_bus1") and b == state[(OTHER_END[e[0]], e[1])] == -1
        )
    ]
    for slot in (0, 0, 4, 4, 5, 5):
        out.append(empty())
        out[-1][slot] = [int(rng.integers(n_branch))]
    for name, slot in _SLOT.items():
        ids = [el for (n, el) in state if n == name and not (name == "gen_bus" and el in slack)]
        if ids:
            out.append(empty())
            out[-1][slot] = [int(rng.choice(ids))]
    out.append(empty())
    out[-1][0], out[-1][2] = [int(rng.integers(n_branch))], [int(rng.integers(len(grid.get_loads())))]
    return [tuple(c) for c in out]


def draw_rows(rng: np.random.Generator, grid: LSGrid, state: State, n_ctg: int, n_rows: int) -> list[Row]:
    """``n_rows`` strategies: the edits of the grid in turn (in a random order), each with what gives
    the bus it moves to a branch, another edit of the same branch and / or one elsewhere; in one or
    two actions, in either order, sometimes overlapping."""
    subs, n_sub = element_substations(grid), grid.get_n_sub()
    n_lines = len(grid.get_lines())
    every = edits(state, subs, n_sub)
    of_branch: dict[int, list[tuple[ElementRef, float]]] = defaultdict(list)
    for e in every:
        if e[0][0] in OTHER_END or e[0][0] in VALUE_FIELDS:
            of_branch[branch_of(e[0], n_lines)].append(e)
    ends_of: dict[int, list[ElementRef]] = defaultdict(list)
    for ref, sub in subs.items():
        if ref[0] in OTHER_END and state[ref] != DISCONNECTED:
            ends_of[sub].append(ref)
    order = rng.permutation(len(every))
    out: list[Row] = []
    for r in range(n_rows):
        focus = every[int(order[r % len(every)])]
        asked: State = dict([focus])
        if (focus[0][0] in OTHER_END or focus[0][0] in VALUE_FIELDS) and rng.random() < 0.5:
            same = of_branch[branch_of(focus[0], n_lines)]
            asked.setdefault(*same[int(rng.integers(len(same)))])
        if rng.random() < 0.4:
            asked.setdefault(*every[int(rng.integers(len(every)))])
        for ref, bus in list(asked.items()):  # the bus it goes to has a branch, most of the time
            if ref[0] in BUS_FIELDS and bus not in (DISCONNECTED, state[ref]) and rng.random() < 0.85:
                ends = ends_of[subs[ref]]
                for k in rng.permutation(len(ends))[: int(rng.integers(1, 3))]:
                    asked.setdefault(ends[int(k)], bus)
        items = list(asked.items())
        parts: list[State] = [asked]
        if len(items) > 1 and rng.random() < 0.5:
            cut = int(rng.integers(1, len(items)))
            shuffled = [items[int(k)] for k in rng.permutation(len(items))]
            parts = [dict(shuffled[:cut]), dict(shuffled[cut - int(rng.random() < 0.3) :])]
        out.append(Row(int(rng.integers(n_ctg)), asked, tuple(parts)))
    return out


def randomised(rng: np.random.Generator, grid: LSGrid) -> LSGrid:
    """A solved copy of ``grid`` with a branch open at both ends, one at side 1, one at side 2, an element of
    each kind out, two transformers off their neutral values, a substation split over its two
    busbars -- connected and solvable."""
    base, subs, n_sub = read_state(grid), element_substations(grid), grid.get_n_sub()
    slack = {g.id for g in grid.get_generators() if g.is_slack}
    branches = [e for e in base if e[0] in ("line_bus1", "trafo_bus1")]
    while True:
        state = dict(base)
        for k, sides in zip(rng.choice(len(branches), 3, replace=False), ("12", "1", "2"), strict=True):
            kind, el = branches[int(k)][0].split("_")[0], branches[int(k)][1]
            state.update({(f"{kind}_bus{s}", el): DISCONNECTED for s in sides})
        for name in _INJECTIONS:
            ids = [el for (n, el) in base if n == name and not (name == "gen_bus" and el in slack)]
            if len(ids) > 1:
                state[(name, int(rng.choice(ids)))] = DISCONNECTED
        for el in rng.choice(len(grid.get_trafos()), 2, replace=False):
            state[("trafo_ratio", int(el))] *= float(rng.uniform(0.96, 1.04))
            state[("trafo_shift_deg", int(el))] += float(rng.uniform(-3.0, 3.0))
        # not the slack's: the angle reference of its two halves has its own test
        sub = int(rng.choice([b for b in range(n_sub) if b != slack_bus(grid, base) % n_sub]))
        here = [e for e, s in subs.items() if s == sub and state[e] != DISCONNECTED]
        for e in here[::2]:
            state[e] = sub + n_sub
        if not main_component(state, slack_bus(grid, state))[1]:
            continue
        out = copy.deepcopy(grid)
        write_state(out, state)
        out.tell_solver_need_reset()
        V = out.ac_pf(np.ones(grid.total_bus(), dtype=complex), MAX_IT, TOL)
        if V.size and np.abs(V).min() > COLLAPSED:
            return out


# ------------------------------------------------------------------------------------------- results
@dataclasses.dataclass(frozen=True)
class Results:
    """What a batch says of one grid's rows, on global bus ids."""

    V: ComplexArray
    status: IntArray
    reasons: list[str]
    or_ka: FloatArray
    ex_ka: FloatArray
    violations: list[dict[Record, float]]
    n_records: list[dict[str, int]]
    rho: FloatArray
    physical: list[dict[Record, float]] | None


def _records(row: Iterable[Any], global_bus: IntArray | None, near: float = 0.0) -> dict[Record, float]:
    """``near``: the records no further than that from their limit are left out."""
    out: dict[Record, float] = {}
    for v in row:
        if abs(float(v.value) - float(v.limit)) < near:
            continue
        kind, el = v.element_type.name, int(v.element_id)
        if kind == "BUS" and global_bus is not None:
            el = int(global_bus[el])
        key = (kind, el, int(v.side), v.violation_type.name)
        assert key not in out, f"{key} twice"
        out[key] = float(v.value)
    return out


def read_results(ca: ContingencyAnalysisGPU, n_ctg: int, total_bus: int) -> Results:
    """The strategies' rows of a ContingencyAnalysisGPU (flows computed here)."""
    ca.compute_flows()
    ids = np.asarray(ca.batch_bus_ids, dtype=np.int64)
    n = len(ca.get_row_status())
    V = np.full((n, total_bus), np.nan + 0j)
    V[:, ids] = ca.V_results.to_numpy().reshape(n, -1)
    counts = ca.get_violation_counts()
    physical = ca.get_physical_violations()[n_ctg:] if ca.compute_physical_violations else None
    return Results(
        V[n_ctg:],
        np.asarray(ca.get_row_status())[n_ctg:],
        ca.get_batch_unsupported_reasons()[n_ctg:],
        ca.or_amps.to_numpy().reshape(n, -1)[n_ctg:] * 1e-3,
        ca.ex_amps.to_numpy().reshape(n, -1)[n_ctg:] * 1e-3,
        [_records(r, ids) for r in ca.get_violations()[n_ctg:]],
        [{k: int(c[r]) for k, c in counts.items()} for r in range(n_ctg, n)],
        np.asarray(ca.get_max_loading()[0])[n_ctg:],
        None if physical is None else [_records(r, ids, NEAR_LIMIT_MVA) for r in physical],
    )


def read_multi_grid_results(
    mg: MultiGridContingencyAnalysisGPU, p: int, n_ctg: int, total_bus: int
) -> Results:
    """Grid ``p``'s strategies' rows of a MultiGridContingencyAnalysisGPU."""
    ids = np.asarray(mg.batch_bus_ids(p), dtype=np.int64)
    n = len(mg.rows_of(p))
    V = np.full((n, total_bus), np.nan + 0j)
    V[:, ids] = np.asarray(mg.get_V(p)).reshape(n, -1)
    counts = mg.get_violation_counts(p)
    or_a, ex_a = mg.get_flows(p)
    return Results(
        V[n_ctg:],
        np.asarray(mg.get_row_status(p))[n_ctg:],
        mg.get_batch_unsupported_reasons(p)[n_ctg:],
        or_a[n_ctg:] * 1e-3,
        ex_a[n_ctg:] * 1e-3,
        [_records(r, ids) for r in mg.get_violations(p)[n_ctg:]],
        [{k: int(c[r]) for k, c in counts.items()} for r in range(n_ctg, n)],
        np.asarray(mg.get_max_loading(p)[0])[n_ctg:],
        None,
    )


# ---------------------------------------------------------------------------------------- comparison
@dataclasses.dataclass
class Report:
    """What ``mismatches`` found: the rows that ran and are wrong (row, what, detail), what was compared
    ((field, op) of the rows checked), what was refused."""

    wrong: list[tuple[int, str, str]] = dataclasses.field(default_factory=list[tuple[int, str, str]])
    checked: set[tuple[str, str]] = dataclasses.field(default_factory=set[tuple[str, str]])
    refused: dict[str, int] = dataclasses.field(default_factory=dict[str, int])
    n_checked: int = 0
    n_islanded: int = 0
    n_collapsed: int = 0
    n_not_solved: int = 0

    def summary(self, rows: Sequence[Row]) -> str:
        """The wrong rows, one line each, the shortest strategies first."""
        lines = [
            f"row {r} {what}: ctg {rows[r].ctg} parts {rows[r].parts}: {detail}"
            for r, what, detail in sorted(self.wrong, key=lambda w: len(rows[w[0]].edits))
        ]
        return f"{len({w[0] for w in self.wrong})} of {self.n_checked} rows wrong\n" + "\n".join(lines[:12])


def filled(V: ComplexArray, n_sub: int) -> ComplexArray:
    """``V`` where a bus has a voltage, its substation's other busbar's elsewhere, else 1."""
    v = np.where(np.isfinite(V), V, 0.0)
    other = np.roll(v, n_sub)  # two busbars
    return np.where(np.abs(v) > 0, v, np.where(np.abs(other) > 0, other, 1.0)).astype(complex)


def solve_rows(
    grid: LSGrid, ctgs: Sequence[Contingency], rows: Sequence[Row], **options: Unpack[CAKwargs]
) -> tuple[ContingencyAnalysisGPU, Results]:
    """The strategies ``rows`` of the contingencies ``ctgs`` on ``grid``, in one batch."""
    from gpusim2grid import ContingencyAnalysisGPU

    settings: CAKwargs = {"nb_iter": MAX_IT, "batch_size": 64, "compute_limit_violations": True, **options}
    ca = ContingencyAnalysisGPU(grid, **settings)
    ca.solver.violation_capacity = ca.solver.physical_violation_capacity = 128
    if any(any(c) for c in ctgs):
        ca.add_contingencies(ctgs)
    else:
        ca.add_contingencies_by_branch_id([[] for _ in ctgs])
    actions: list[Action] = []
    strategies: list[tuple[int, list[int]]] = []
    for row in rows:
        own = row.actions()
        strategies.append((row.ctg, list(range(len(actions), len(actions) + len(own)))))
        actions += own
    ca.set_actions(actions)
    ca.add_strategies(strategies)
    ca.set_limits_from_grid()
    ca.compute()
    return ca, read_results(ca, len(ctgs), grid.total_bus())


def compare(
    grid: LSGrid,
    ctgs: Sequence[Contingency],
    rows: Sequence[Row],
    ca: ContingencyAnalysisGPU,
    res: Results,
    atol: float,
) -> Report:
    """:func:`mismatches` of what :func:`solve_rows` returned."""
    ref = ca.solver._s.reference_bus
    return mismatches(
        grid,
        rows,
        ctgs,
        res,
        atol,
        [filled(np.asarray(grid.get_V()), grid.get_n_sub())] * len(ctgs),
        ca.solver.handle_disconnected_grid,
        int(np.asarray(ca.batch_bus_ids)[ref]) if ref >= 0 else -1,
        tol_mva=ca.physical_violation_tol_mva if ca.compute_physical_violations else None,
        outer=("from_contingency" if ca.strategy_warm_start else "from_scratch") if ca.outer_loops else "",
    )


def _currents_ka(grid: LSGrid) -> tuple[FloatArray, FloatArray]:
    return (
        np.concatenate([grid.get_line_res1()[3], grid.get_trafo_res1()[3]]),
        np.concatenate([grid.get_line_res2()[3], grid.get_trafo_res2()[3]]),
    )


def _limits_ka(grid: LSGrid) -> tuple[FloatArray, FloatArray]:
    els = [*grid.get_lines(), *grid.get_trafos()]
    return np.array([e.limit_a1_ka for e in els], dtype=float), np.array(
        [e.limit_a2_ka for e in els], dtype=float
    )


def final_state(state: State, row: Row, ctg: Contingency, n_lines: int) -> State:
    """What the row solves: the actions on the grid, what the contingency takes out left out."""
    return {**state, **row.edits, **dict.fromkeys(tripped_ends(ctg, n_lines), DISCONNECTED)}


def _outer_solve(
    grid: LSGrid,
    ref: LSGrid,
    after_ctg: State,
    start: ComplexArray,
    resumed: bool,
    row_V: ComplexArray | None,
) -> ComplexArray | None:
    """lightsim2grid's solve of ``ref`` with its loops, from ``start`` or (``resumed``) from where its
    solve of the contingency left them; failing that, from ``row_V``, what the row converged to (the same
    start is not always in both Newtons' basin). None: it does not converge."""
    from tests.python.helpers.topo_outer_warm_start import TOL_MVA

    first = copy.deepcopy(grid)
    if resumed:
        main, _ = main_component(after_ctg, slack_bus(grid, after_ctg))
        write_state(first, without_islands(after_ctg, main))
        first.tell_solver_need_reset()
        V1 = first.ac_pf(np.array(start, dtype=np.complex128), MAX_IT, TOL_MVA)
        resumed = V1.size > 0
        if resumed:
            other = np.roll(V1, grid.get_n_sub())  # a busbar off in the contingency: the other one's V
            start = np.where(np.abs(V1) > 0, V1, np.where(np.abs(other) > 0, other, start))
    again = [] if row_V is None else [np.where(np.isfinite(row_V) & (np.abs(row_V) > 0), row_V, start)]
    for v0 in (start, *again):
        ref.tell_solver_need_reset()
        if resumed:
            ref.set_outer_resume_point(first.get_outer_resume_point())
        V = ref.ac_pf(np.asarray(v0, dtype=np.complex128), MAX_IT, TOL_MVA)
        if V.size:
            return V
    return None


def _record_diff(
    ours: dict[Record, float], ref: dict[Record, float], limit: dict[Record, float], atol: float
) -> str:
    """The records only one side has, but where the value is next to its limit."""
    out = [f"extra {k}={v:.5g}" for k, v in ours.items() if k not in ref and abs(limit[k]) > NEAR_LIMIT]
    out += [f"missing {k}={v:.5g}" for k, v in ref.items() if k not in ours and abs(limit[k]) > NEAR_LIMIT]
    out += [
        f"{k}: {v:.6g} instead of {ref[k]:.6g}"
        for k, v in ours.items()
        if k in ref and abs(v - ref[k]) > atol * max(1.0, abs(ref[k]))
    ]
    return "; ".join(out[:4])


def mismatches(
    grid: LSGrid,
    rows: Sequence[Row],
    ctgs: Sequence[Contingency],
    res: Results,
    atol: float,
    starts: Sequence[ComplexArray],
    masks: bool,
    reference_bus: int = -1,
    tol_mva: float | None = None,
    outer: Literal["", "from_scratch", "from_contingency"] = "",
) -> Report:
    """Every row that ran against lightsim2grid's solve of its final state, started from the row's own
    voltages (it must stay there: some of these networks have several solutions). ``masks``: the batch
    solves the main component (``handle_disconnected_grid``), the reference has the rest out of
    service; else such a row must have no result. ``starts``: by contingency, where a row that did not
    converge started: lightsim2grid must fail from there too. ``reference_bus``: the batch's angle
    reference (global bus): a row leaving it on an island may be skipped. ``outer``: the loops run, the
    reference is lightsim2grid's solve with its own, from ``starts`` or from its solve of the contingency."""
    n_lines, state, rep = len(grid.get_lines()), read_state(grid), Report()
    i_lim = _limits_ka(grid)
    for r, row in enumerate(rows):
        if res.reasons[r]:
            rep.refused[res.reasons[r]] = rep.refused.get(res.reasons[r], 0) + 1
            if np.isfinite(res.V[r]).any():
                rep.wrong.append((r, "refused", "has voltages"))
            continue
        final = final_state(state, row, ctgs[row.ctg], n_lines)
        slack = slack_bus(grid, final)
        main, whole = main_component(final, slack)
        if len(main) == 1:  # the slack unit out with its bus
            rep.n_islanded += 1
            continue
        if not whole or (not masks and emptied_by_openings(state, row.edits, final)):
            if not masks:
                rep.n_islanded += 1
                if np.isfinite(res.V[r]).any():
                    rep.wrong.append((r, "islanded", "has voltages"))
                continue
            n_buses = len({b for k, b in final.items() if k[0] in BUS_FIELDS and b != DISCONNECTED})
            if 2 * len(main) <= n_buses:  # the batch may keep another component
                rep.n_islanded += 1
                continue
        # an element off the main component is out, a branch as a whole
        solved = without_islands(final, main)
        used = sorted(main)
        ref = copy.deepcopy(grid)
        write_state(ref, solved)
        ref.tell_solver_need_reset()
        if res.status[r] == RowStatus.NOT_SIMULATED and reference_bus >= 0 and reference_bus not in main:
            rep.n_islanded += 1
            continue
        if outer:
            V_out = _outer_solve(
                grid,
                ref,
                final_state(state, Row(row.ctg, {}, ()), ctgs[row.ctg], n_lines),
                starts[row.ctg],
                outer == "from_contingency",
                res.V[r] if res.status[r] == RowStatus.CONVERGED else None,
            )
            if (res.status[r] == RowStatus.CONVERGED) != (V_out is not None):
                what, theirs = ("solved", "does not") if V_out is None else ("not solved", "converges")
                rep.wrong.append((r, what, f"status {res.status[r]}, lightsim2grid {theirs}"))
            if V_out is None or res.status[r] != RowStatus.CONVERGED:
                rep.n_not_solved += 1
                continue
        elif res.status[r] != RowStatus.CONVERGED:
            V_ref = ref.ac_pf(np.array(starts[row.ctg], dtype=np.complex128), MAX_IT, TOL)
            if V_ref.size and np.abs(V_ref[used]).min() > COLLAPSED:
                rep.wrong.append((r, "not solved", f"status {res.status[r]}, lightsim2grid converges"))
            rep.n_not_solved += 1
            continue
        if not np.isfinite(res.V[r, used]).all():
            rep.wrong.append((r, "V", f"NaN at buses {[b for b in used if not np.isfinite(res.V[r, b])]}"))
            continue
        out_of_it = np.setdiff1d(np.arange(res.V.shape[1]), used)
        if np.isfinite(res.V[r, out_of_it]).any():
            rep.wrong.append(
                (r, "V", f"voltages off the grid, at {out_of_it[np.isfinite(res.V[r, out_of_it])]}")
            )
        if np.abs(res.V[r, used]).min() < COLLAPSED:
            rep.n_collapsed += 1
            continue
        if outer:
            V_ref = np.asarray(ref.get_V(), dtype=complex)
        else:
            start = np.ones(grid.total_bus(), dtype=complex)
            start[used] = res.V[r, used]
            V_ref = ref.ac_pf(start, MAX_IT, TOL)
        rep.n_checked += 1
        rep.checked |= {(k[0], op_of(k, state[k], v)) for k, v in row.edits.items()}
        if not V_ref.size:
            rep.wrong.append((r, "V", "lightsim2grid diverges from it"))
            continue
        turn = np.exp(1j * (np.angle(V_ref[slack]) - np.angle(res.V[r, slack])))
        gap = np.abs(res.V[r, used] * turn - V_ref[used])
        if gap.max() > atol:
            rep.wrong.append((r, "V", f"off by {gap.max():.2e} pu at bus {used[int(gap.argmax())]}"))
            continue  # the rest follows from V
        # a branch the row opens at one end reads 0 and is not checked, by convention
        ends = [("line", el) for el in range(n_lines)] + [
            ("trafo", el) for el in range(len(grid.get_trafos()))
        ]
        half: BoolArray = np.array(
            [
                sum(final[(f"{k}_bus{s}", el)] == -1 for s in (1, 2)) == 1
                and any(state[(f"{k}_bus{s}", el)] != -1 == final[(f"{k}_bus{s}", el)] for s in (1, 2))
                or b in (*ctgs[row.ctg][4], *ctgs[row.ctg][5])
                for b, (k, el) in enumerate(ends)
            ]
        )
        out = np.array([any(final[(f"{k}_bus{s}", el)] not in (-1, *main) for s in (1, 2)) for k, el in ends])
        i_ref = _currents_ka(ref)
        for side, ours, theirs in ((1, res.or_ka[r], i_ref[0]), (2, res.ex_ka[r], i_ref[1])):
            ok = np.abs(ours - theirs) <= 10 * atol * np.maximum(1.0, theirs)
            ok |= (half & (ours == 0.0)) | (out & (np.isnan(ours) | (ours == 0.0)))
            if not ok.all():
                b = int(np.argmin(ok))
                rep.wrong.append(
                    (r, "flows", f"branch {b} side {side}: {ours[b]:.6g} instead of {theirs[b]:.6g} kA")
                )
        # violations, the branches above left out
        skip = {(k.upper(), el) for (k, el), h, o in zip(ends, half, out, strict=True) if h or o}
        # ACTIVE_POWER_UNBALANCED (every slack unit out): no check of the batch reports it yet (CLAUDE.md)
        ref_list = [
            v
            for v in ref.get_violations()
            if (v.element_type.name, int(v.element_id)) not in skip
            and v.violation_type.name != "ACTIVE_POWER_UNBALANCED"
        ]
        theirs_v = _records(ref_list, None)
        ours_v = {k: v for k, v in res.violations[r].items() if k[:2] not in skip}
        vn, vmin, vmax = (
            np.asarray(a, dtype=float)
            for a in (grid.get_bus_vn_kv(), grid.get_bus_vmin_kv(), grid.get_bus_vmax_kv())
        )
        margin: dict[Record, float] = {}
        for key in {*ours_v, *theirs_v}:
            kind, el, side, what = key
            if kind == "BUS":
                lim = vmin[el] if what == "LOW_VOLTAGE" else vmax[el]
                margin[key] = float(abs(V_ref[el]) * vn[el] / lim - 1.0)
            elif kind in ("LINE", "TRAFO"):
                b = el + (n_lines if kind == "TRAFO" else 0)
                margin[key] = float(i_ref[side - 1][b] / i_lim[side - 1][b] - 1.0)
            else:
                margin[key] = np.inf
        diff = _record_diff(ours_v, theirs_v, margin, 10 * atol)
        if diff:
            rep.wrong.append((r, "violations", diff))
        n_ours = {k: sum(key[3].lower() == k for key in res.violations[r]) for k in res.n_records[r]}
        if n_ours != res.n_records[r]:
            rep.wrong.append((r, "counts", f"{res.n_records[r]}, the records {n_ours}"))
        i_max = [np.where(half | out, 0.0, i_ref[s]) / i_lim[s] for s in (0, 1)]
        i_all = [np.where(out, 0.0, i_ref[s]) / i_lim[s] for s in (0, 1)]
        if all(abs(res.rho[r] - max(x[0].max(), x[1].max())) > 1e3 * atol for x in (i_max, i_all)):
            rep.wrong.append(
                (r, "loading", f"{res.rho[r]:.6g} instead of {max(i_max[0].max(), i_max[1].max()):.6g}")
            )
        if res.physical is not None:
            assert tol_mva is not None
            phys = _records(
                (
                    v
                    for v in ref.get_physical_violations(tol_mva=tol_mva)
                    if v.violation_type.name != "ACTIVE_POWER_UNBALANCED"
                ),
                None,
                NEAR_LIMIT_MVA,
            )
            diff = _record_diff(
                res.physical[r], phys, dict.fromkeys({*res.physical[r], *phys}, np.inf), 1e3 * atol
            )
            if diff:
                rep.wrong.append((r, "physical", diff))
    return rep


# --------------------------------------------------------------------------------------------- grids
def rich_case14(magnetising: bool = True) -> LSGrid:
    """The two-busbar case14 with every kind of element ``Action`` names, at least two of each: static
    generators, storage units, a second shunt (drawing active power too), a second load on bus 3.
    ``magnetising``: its transformers get a magnetising branch (case14's have none: open at one end
    they draw nothing whatever their ratio, and a ratio the row ignores there does not show)."""
    from typing import cast

    import pandapower as pp
    import pandapower.networks as pn

    from tests.python.helpers.topo import _two_busbars

    net = cast("Any", pn.case14())
    if magnetising:  # of the 9999 MVA they are rated at
        net.trafo["i0_percent"], net.trafo["pfe_kw"] = 0.05, 500.0
    pp.create_shunt(net, bus=4, q_mvar=-6.0, p_mw=1.5)
    pp.create_load(net, bus=3, p_mw=6.0, q_mvar=2.0)
    for bus, p, q in ((3, 9.0, 1.5), (10, 4.0, -1.0), (12, 3.0, 0.5)):
        pp.create_sgen(net, bus=bus, p_mw=p, q_mvar=q)
    for bus, p, q in ((4, 5.0, 1.0), (9, -4.0, 0.0)):
        pp.create_storage(net, bus=bus, p_mw=p, max_e_mwh=50.0, q_mvar=q)
    return _two_busbars(net)


def controlled_ieee14(regulated: bool = True) -> LSGrid:
    """pypowsybl's IEEE 14 (two busbars), every tap changer and shunt loop on it: a phase shifter holding
    its active power on T5-6-1, a ratio tap changer on T4-7-1, two shunts on B9, reactive limits;
    solved with lightsim2grid's outer loops. ``regulated``: False: the same grid, no loop on them."""
    import warnings

    import pandas as pd
    import pypowsybl as pp
    from lightsim2grid.algorithm import (
        PhaseControl,
        ReactiveLimits,
        ShuntVoltageControl,
        TransformerVoltageControl,
    )
    from lightsim2grid.network.from_pypowsybl import init as init_from_pypowsybl

    net = pp.network.create_ieee14()  # pyright: ignore[reportPrivateImportUsage]  # not in pypowsybl's __all__
    gens = net.get_generators()
    net.update_generators(id=list(gens.index), min_q=[-25.0] * len(gens), max_q=[30.0] * len(gens))

    def table(columns: str, rows: list[tuple[Any, ...]]) -> pd.DataFrame:
        return pd.DataFrame.from_records(index="id", columns=["id", *columns.split()], data=rows)

    net.create_shunt_compensators(
        table(
            "model_type section_count target_v target_deadband voltage_level_id bus_id connectable_bus_id",
            [
                ("SH-A", "LINEAR", 3, 13.0, 0.0, "VL9", "B9", "B9"),
                ("SH-B", "LINEAR", 1, 13.0, 0.0, "VL9", "B9", "B9"),
            ],
        ),
        table(
            "g_per_section b_per_section max_section_count", [("SH-A", 0.0, 0.02, 10), ("SH-B", 0.0, 0.05, 4)]
        ),
    )
    net.update_shunt_compensators(id=["SH-A", "SH-B"], voltage_regulation_on=[True, True])
    net.create_phase_tap_changers(
        table(
            "target_deadband regulation_mode low_tap tap regulating regulated_side",
            [("T5-6-1", 0.0, "ACTIVE_POWER_CONTROL", -10, 0, False, "ONE")],
        ),
        table(
            "b g r x rho alpha", [("T5-6-1", 0.0, 0.0, 0.0, 0.5 * a, 1.0, float(a)) for a in range(-10, 11)]
        ),
    )
    net.update_phase_tap_changers(id="T5-6-1", regulation_value=45.0, regulating=True)
    net.create_ratio_tap_changers(
        table(
            "target_deadband target_v oltc low_tap tap regulating regulated_side",
            [("T4-7-1", 0.1, 12.0, True, 0, 10, False, "TWO")],
        ),
        table("b g r x rho", [("T4-7-1", 0.0, 0.0, 0.0, 0.0, 0.9 + 0.01 * k) for k in range(21)]),
    )
    net.update_ratio_tap_changers(id="T4-7-1", regulating=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        grid = init_from_pypowsybl(
            net, gen_slack_id="B1-G", sort_index=False, buses_for_sub=False, n_busbar_per_sub=2
        )
    grid.clear_outer_loops()
    for loop in (
        ReactiveLimits(),
        *((PhaseControl(), TransformerVoltageControl(), ShuntVoltageControl()) if regulated else ()),
    ):
        grid.add_outer_loop(loop)
    grid.change_algorithm("NROuter_KLU")
    grid.tell_solver_need_reset()
    assert grid.ac_pf(np.ones(grid.total_bus(), dtype=complex), MAX_IT, TOL).size > 0, "base case diverged"
    return grid


def with_limits(grid: LSGrid, factor: float = 0.9) -> LSGrid:
    """Current limits at ``factor`` x a typical current of the voltage level, bus voltages within
    [0.99, 1.04] pu: about half of the elements violate."""
    vn = np.asarray(grid.get_bus_vn_kv(), dtype=float)
    grid.set_bus_voltage_limits(0.99 * vn, 1.04 * vn)
    for els, one, two in (
        (grid.get_lines(), grid.set_line_current_limit_side1, grid.set_line_current_limit_side2),
        (grid.get_trafos(), grid.set_trafo_current_limit_side1, grid.set_trafo_current_limit_side2),
    ):
        i1 = np.array([e.res_a1_ka for e in els], dtype=float)
        i2 = np.array([e.res_a2_ka for e in els], dtype=float)
        floor = max(1e-3, float(np.median(i1)) * 0.5)
        one(factor * np.maximum(i1, floor))
        two(factor * np.maximum(i2, floor))
    return grid
