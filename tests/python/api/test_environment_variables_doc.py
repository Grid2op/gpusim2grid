# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Every environment variable the sources read is listed in
``docs/environment_variables.md`` (a rule of CLAUDE.md that three variables had slipped
past: ``GPUSIM2GRID_COUNT_PIVOTS``, ``GPUSIM2GRID_USE_BLOCKDIAG``,
``GPUSIM2GRID_USE_BATCH_MODE``).

A variable is a ``GPUSIM2GRID_*`` name written as a string literal in the C++/CUDA
sources, the Python package or the build backend -- include guards and macros are not
quoted, so they are not picked up. Reads the files only: no GPU, no extension needed.
"""

from __future__ import annotations

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SOURCE_DIRS = ("src/_cpp", "src/gpusim2grid", "_build_backend")
SOURCE_SUFFIXES = {".cu", ".cuh", ".cpp", ".hpp", ".h", ".py"}
# The GPU CI (Modal) has tests/python alone; the build legs run these on a full checkout.
pytestmark = pytest.mark.skipif(not (ROOT / "src" / "_cpp").is_dir(), reason="needs the source tree")
NAME = re.compile(r"""["'](GPUSIM2GRID_[A-Z0-9_]+)["']""")


def _names_in_sources() -> dict[str, pathlib.Path]:
    names: dict[str, pathlib.Path] = {}
    for d in SOURCE_DIRS:
        for path in (ROOT / d).rglob("*"):
            if path.suffix not in SOURCE_SUFFIXES or "eigen" in path.parts:
                continue
            for name in NAME.findall(path.read_text(errors="replace")):
                names.setdefault(name, path.relative_to(ROOT))
    return names


def _names_in_doc() -> set[str]:
    doc = (ROOT / "docs" / "environment_variables.md").read_text()
    return set(re.findall(r"`(GPUSIM2GRID_[A-Z0-9_]+)`", doc))


def test_sources_read_some_variables():
    """The scan itself works (a wrong path would make the next test pass vacuously)."""
    names = _names_in_sources()
    assert "GPUSIM2GRID_OWN_LU_EPS" in names
    assert "GPUSIM2GRID_SKIP_BUILD_CHECKS" in names


def test_every_variable_read_is_documented():
    missing = {n: str(p) for n, p in _names_in_sources().items() if n not in _names_in_doc()}
    assert not missing, ("read by the sources but not in docs/environment_variables.md: "
                         f"{missing}")
