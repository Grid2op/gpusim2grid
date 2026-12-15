# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The package version is read off ``src/gpusim2grid/__init__.py`` as text: by
scikit-build-core (the regex of pyproject.toml's [tool.scikit-build.metadata.version]) and
by publish.yml's release guard. Both must find it there. No GPU, nothing imported."""

from __future__ import annotations

import re
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[3]
INIT: Path = ROOT / "src" / "gpusim2grid" / "__init__.py"


def _pyproject_version_regex() -> str:
    """The ``regex = '''...'''`` of pyproject.toml's version provider."""
    text = (ROOT / "pyproject.toml").read_text()
    section = text.split("[tool.scikit-build.metadata.version]", 1)[1]
    match = re.search(r"regex\s*=\s*'''(.*?)'''", section, re.DOTALL)
    assert match is not None, "no version regex in [tool.scikit-build.metadata.version]"
    return match.group(1)


def test_scikit_build_finds_the_version():
    match = re.search(_pyproject_version_regex(), INIT.read_text(), re.MULTILINE)
    assert match is not None, f"pyproject.toml's version regex finds no __version__ in {INIT}"


def test_publish_guard_finds_the_version():
    # publish.yml: sed -nE 's/^__version__\s*=\s*"([^"]+)"$/\1/p' src/gpusim2grid/__init__.py
    guard = re.compile(r'^__version__\s*=\s*"([^"]+)"$', re.MULTILINE)
    found = [m.group(1) for m in guard.finditer(INIT.read_text())]
    assert len(found) == 1, f"publish.yml's guard needs exactly one __version__ line, found {found}"
