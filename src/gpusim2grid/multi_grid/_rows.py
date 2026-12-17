# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The rows of each grid of a multi-grid batch, as the session takes them (``MultiGridRowLists``)."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from .. import _gpusim2grid as _cpp

if TYPE_CHECKING:
    from ..contingency_analysis._strategies import BranchY, CtgElements, Triplet

__all__ = ["GridRows", "branch_rows", "element_rows"]

#: the element kinds of a row past its branches, by their index in ``CtgElements``
_KINDS = ((1, "shunts"), (2, "loads"), (3, "gens"), (4, "side1"), (5, "side2"))
_UNSUPPORTED = ((6, "static generators"), (7, "storage units"), (8, "SVCs"), (9, "hvdc lines"))


@dataclasses.dataclass
class GridRows:
    """One grid's rows by column: per row the branches it opens at both ends (``branches``), and
    ``more[k]`` per row its elements of kind ``k`` (the index in ``CtgElements``: 1 shunts, 2 loads,
    3 generators, 4 / 5 branches opened at side 1 / 2, 6-9 static generators, storage units, SVCs,
    hvdc lines) for the kinds some row has. A day of N-1 is branches only: one list per row, not
    ten."""

    branches: list[list[int]]
    more: dict[int, list[list[int]]] = dataclasses.field(default_factory=dict[int, list[list[int]]])

    def __len__(self) -> int:
        return len(self.branches)

    def row(self, i: int) -> CtgElements:
        """Row ``i``'s ten element lists."""
        return (list(self.branches[i]),
                *(list(self.more[k][i]) if k in self.more else [] for k in range(1, 10)))

    def append(self, elements: CtgElements) -> None:
        n = len(self.branches)
        self.branches.append(list(elements[0]))
        for k in range(1, 10):
            ids = list(elements[k]) if k < len(elements) else []
            if ids and k not in self.more:
                self.more[k] = [[] for _ in range(n)]
            if k in self.more:
                self.more[k].append(ids)

    def copy(self) -> GridRows:
        return GridRows(list(self.branches), {k: list(v) for k, v in self.more.items()})

    def opened(self) -> list[list[int]]:
        """Per row, the branches it opens (both ends or one): no current flows there."""
        if 4 not in self.more and 5 not in self.more:
            return self.branches
        s1, s2 = self.more.get(4), self.more.get(5)
        return [b + (s1[r] if s1 else []) + (s2[r] if s2 else []) for r, b in enumerate(self.branches)]

    @classmethod
    def of(cls, rows: Sequence[CtgElements]) -> GridRows:
        out = cls([])
        for r in rows:
            out.append(r)
        return out


def branch_rows(branch_ids: Sequence[Sequence[Sequence[int]]]) -> list[_cpp.MultiGridRowLists]:
    """Per grid, rows that open branches at both ends: ``branch_ids[p][r]`` grid p's own ids."""
    return [element_rows(GridRows([[int(b) for b in r] for r in rows])) for rows in branch_ids]


def element_rows(rows: GridRows | Sequence[CtgElements],
                 triplets: Mapping[int, Sequence[Triplet]] | None = None,
                 blocks: Mapping[int, Mapping[int, BranchY]] | None = None,
                 reasons: Mapping[int, str] | None = None) -> _cpp.MultiGridRowLists:
    """One grid's rows: what each takes out (``GridRows``, or the ten element lists of
    ``add_contingencies`` / ``strategy_row`` per row), and for the rows that have them (by row) its
    Ybus value changes, the new admittance of the branches it changes (``strategy_row``'s
    ``branch_y``) and why it cannot run. Static generators, storage units, SVCs and hvdc lines are
    not supported in a multi-grid batch yet (ValueError)."""
    g = rows if isinstance(rows, GridRows) else GridRows.of(rows)
    for k, name in _UNSUPPORTED:
        if any(g.more.get(k, ())):
            raise ValueError(f"a multi-grid row taking out {name} is not supported yet")
    n = len(g)
    lists = _cpp.MultiGridRowLists()
    lists.branches = g.branches
    for k, name in _KINDS:
        col = g.more.get(k)
        if col is not None and any(col):
            setattr(lists, name, col)
    if triplets:
        lists.triplets = [[(int(i), int(j), float(re), float(im)) for i, j, re, im in triplets.get(r, ())]
                          for r in range(n)]
    if blocks and any(blocks.values()):
        lists.blocks = [[(int(b), complex(y[0]), complex(y[1]), complex(y[2]), complex(y[3]))
                         for b, y in sorted(blocks.get(r, {}).items())] for r in range(n)]
    if reasons and any(reasons.values()):
        lists.reasons = [reasons.get(r, "") for r in range(n)]
    return lists
