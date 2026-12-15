# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The own LU's kernels compute in their template type (no GPU needed)."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[3] / "src" / "_cpp"


def _kernels(text: str) -> Iterator[tuple[str, str]]:
    """(name, source) of every __global__ function, comments removed."""
    text = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)
    for m in re.finditer(r"__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s*)?(\w+)\s*\(", text):
        i = text.index("{", m.end())
        depth, j = 1, i + 1
        while depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        yield m.group(1), text[m.start():j]


@pytest.mark.parametrize("path", ["own_lu/batched_lu.cu", "fused_lu/top_lu.cu"])
def test_kernels_never_hardcode_double(path):
    """An FP32 build's kernels must not compute in FP64, 1/64 of the FP32 rate on some GPUs."""
    if not (SRC / path).exists():
        pytest.skip("not a source checkout")
    kernels = dict(_kernels((SRC / path).read_text()))
    assert len(kernels) > 5
    assert [k for k, body in kernels.items() if re.search(r"\bdouble\b", body)] == []
