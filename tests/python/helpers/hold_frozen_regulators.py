# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/outer_loops/test_hold_frozen_regulators.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

LINES: list[tuple[int, int]] = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 4), (2, 5), (2, 6), (2, 7)]


STEP_UP: set[int] = {5, 6, 7, 8}


# (bus, p, vm, q, regulating, min_q, max_q, regulated bus)
GenRow = tuple[int, float, float, float, bool, float, float, int]


GENS: list[GenRow] = [(0, 0., 1.03, 0., True, -500., 500., 0),
        (4, 30., 1.02, 25., False, -20., 25., 1),
        (5, 20., 1.03, 0., True, -40., 40., 2),
        (6, 15., 1.03, -10., False, -10., 30., 2),
        (7, 10., 1.05, 5., False, -5., 5., 2)]


CAN_BE_PV: list[bool] = [False, True, False, True, True]
