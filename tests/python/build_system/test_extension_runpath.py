"""The compiled module finds PyPI's CUDA libraries by itself, without its core loaded first.

``_gpusim2grid.so`` NEEDs ``libgpusim2grid_core.so`` and, where the linker keeps every
library it was given (RHEL's: no ``--as-needed`` by default), cuSPARSE / cuDSS / nvJitLink
directly. A DT_RUNPATH only serves the NEEDED of its own file, so the module's must name the
``nvidia/...`` directories the core's names: without them ``import gpusim2grid`` failed on
``libcudss.so.1`` unless a caller loaded the core library first (``ctypes.CDLL``). No GPU:
reads the installed files' dynamic sections with ``readelf``.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("readelf") is None,
    reason="ELF dynamic sections, read with readelf",
)


def _installed_file(pattern: str) -> Path:
    """The first file matching ``pattern`` in the package's directories (an editable
    install lists the source tree and the installed one), without importing the package."""
    spec = importlib.util.find_spec("gpusim2grid")
    if spec is None or spec.submodule_search_locations is None:
        pytest.skip("gpusim2grid is not installed")
    for location in spec.submodule_search_locations:
        found = sorted(Path(location).glob(pattern))
        if found:
            return found[0]
    pytest.skip(f"no {pattern} next to the installed package")


def _dynamic(path: Path) -> tuple[list[str], list[str]]:
    """``(NEEDED, RUNPATH entries)`` of an ELF file."""
    out = subprocess.run(
        ["readelf", "-d", str(path)], capture_output=True, text=True, check=True, env={"LC_ALL": "C"}
    ).stdout
    needed: list[str] = []
    runpath: list[str] = []
    for line in out.splitlines():
        if "[" not in line:
            continue
        value = line[line.index("[") + 1 : line.rindex("]")]
        if "(NEEDED)" in line:
            needed.append(value)
        elif "(RUNPATH)" in line or "(RPATH)" in line:
            runpath.extend(value.split(":"))
    return needed, runpath


def test_module_runpath_reaches_the_cuda_libraries_it_needs() -> None:
    module_needed, module_runpath = _dynamic(_installed_file("_gpusim2grid*.so"))
    _, core_runpath = _dynamic(_installed_file("libgpusim2grid_core.so"))
    nvidia = [entry for entry in core_runpath if "/nvidia/" in entry]
    if not nvidia:
        pytest.skip("this build's core has no rpath to PyPI's CUDA libraries")
    cuda_libs = ("libcudss", "libcusparse", "libnvJitLink")
    cuda_needed = [lib for lib in module_needed if lib.startswith(cuda_libs)]
    missing = [entry for entry in nvidia if entry not in module_runpath]
    assert not (cuda_needed and missing), (
        f"_gpusim2grid NEEDs {cuda_needed} but its RUNPATH {module_runpath} lacks {missing}: "
        "`import gpusim2grid` then fails unless the core library is loaded first"
    )
