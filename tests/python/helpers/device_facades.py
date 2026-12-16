# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/outer_device/test_device_facades.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

import numpy as np

from tests.python.helpers.common import parity_tol

#: a decision's value and limit are read back from its text, printed with std::ostream's default
#: 6 significant digits: they agree to that, not to rounding
TRACE_PRINT_RTOL: float = 1e-5


def _same_decisions(host: list[str], dev: list[str], where: str) -> None:
    """the same decisions: the text (loop, iteration, action, taken, element) exactly, the value
    and limit to rounding (two sessions agree to ~1e-15 only, see CLAUDE.md)"""
    import re

    pat = re.compile(r"^(.*), value=(\S+), limit=(\S+)$")
    assert len(dev) == len(host), f"{where}: {len(dev)} decisions, host {len(host)}\n" + "\n".join(dev)
    for h, d in zip(host, dev, strict=True):
        mh, md = pat.match(h), pat.match(d)
        assert mh is not None and md is not None, (h, d)
        assert md.group(1) == mh.group(1), f"{where}: {d} != {h}"
        for j in (2, 3):
            np.testing.assert_allclose(
                float(md.group(j)),
                float(mh.group(j)),
                rtol=TRACE_PRINT_RTOL,
                atol=parity_tol("state"),
                err_msg=f"{where}: {d} != {h}",
            )
