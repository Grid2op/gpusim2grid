# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Typing helpers shared by the tests.

    from _typing_helpers import nn
    nn(ca.n_branches)          # an Optional the test expects to be set, narrowed
"""

from __future__ import annotations

from typing import TypeVar

__all__ = ["nn"]

_T = TypeVar("_T")


def nn(x: _T | None) -> _T:
    """``x``, which the test expects to be there (a gradient, a session's branch count, an
    optional field of an element snapshot): fails the test if it is None."""
    assert x is not None
    return x
