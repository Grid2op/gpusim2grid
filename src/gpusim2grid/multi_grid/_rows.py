# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The rows of each grid of a multi-grid batch, as the session takes them (``MultiGridRowLists``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from .. import _gpusim2grid as _cpp

if TYPE_CHECKING:
    from ..contingency_analysis._strategies import CtgElements, Triplet

__all__ = ["branch_rows", "element_rows"]


def branch_rows(branch_ids: Sequence[Sequence[Sequence[int]]]) -> list[_cpp.MultiGridRowLists]:
    """Per grid, rows that open branches at both ends: ``branch_ids[p][r]`` grid p's own ids."""
    out: list[_cpp.MultiGridRowLists] = []
    for rows in branch_ids:
        lists = _cpp.MultiGridRowLists()
        lists.branches = [[int(b) for b in r] for r in rows]
        out.append(lists)
    return out


def element_rows(rows: Sequence[CtgElements], triplets: Sequence[Sequence[Triplet]] | None = None
                 ) -> _cpp.MultiGridRowLists:
    """One grid's rows from the ten element lists of ``add_contingencies`` / ``strategy_row``
    (branches, shunts, loads, generators, side 1, side 2, static generators, storage units, SVCs,
    hvdc lines) and each row's Ybus value changes. The last four kinds are not supported in a
    multi-grid batch yet (ValueError)."""
    for r in rows:
        for k, name in ((6, "static generators"), (7, "storage units"), (8, "SVCs"), (9, "hvdc lines")):
            if len(r) > k and r[k]:
                raise ValueError(f"a multi-grid row taking out {name} is not supported yet")
    lists = _cpp.MultiGridRowLists()
    lists.branches = [list(r[0]) for r in rows]
    for name, k in (("shunts", 1), ("loads", 2), ("gens", 3), ("side1", 4), ("side2", 5)):
        col = [list(r[k]) for r in rows]
        if any(col):
            setattr(lists, name, col)
    if triplets is not None and any(triplets):
        lists.triplets = [[(int(i), int(j), float(re), float(im)) for i, j, re, im in t] for t in triplets]
    return lists
