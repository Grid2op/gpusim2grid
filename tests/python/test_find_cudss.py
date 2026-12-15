# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Which cuDSS the build takes (src/_cpp/find_cudss.cmake). No GPU, no CUDA: a fake
wheel, a fake tarball install, and a small CMake project."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
FIND_CUDSS = REPO / "src" / "_cpp" / "find_cudss.cmake"

pytestmark = pytest.mark.skipif(
    shutil.which("cmake") is None or not FIND_CUDSS.exists(),
    reason="needs cmake and the source tree")


def _make_packages(site: Path) -> Path:
    """nvidia/cu13 as regular packages: they win over an nvidia package of the environment."""
    root = site / "nvidia" / "cu13"
    root.mkdir(parents=True)
    (site / "nvidia" / "__init__.py").touch()
    (root / "__init__.py").touch()
    return root


def _make_wheel(site: Path) -> Path:
    """PyPI's nvidia-cudss-cu13: headers and libcudss.so.1 under nvidia/cu13, no CMake config."""
    root = _make_packages(site)
    (root / "include").mkdir()
    (root / "lib").mkdir()
    (root / "include" / "cudss.h").write_text(
        "#define CUDSS_VERSION_MAJOR 1\n#define CUDSS_VERSION_MINOR 0\n#define CUDSS_VERSION_PATCH 0\n")
    (root / "lib" / "libcudss.so.1").touch()
    return root


def _make_tarball(prefix: Path) -> Path:
    """NVIDIA's tarball: ships its own CMake config."""
    cfg = prefix / "lib" / "cmake" / "cudss"
    cfg.mkdir(parents=True)
    (cfg / "cudss-config.cmake").write_text("set(cudss_FOUND TRUE)\n")
    return cfg


def _found(tmp_path: Path, site: Path, **env_changes: str) -> Path:
    src = tmp_path / "proj"
    src.mkdir()
    (src / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.15...4.0)\nproject(t LANGUAGES CXX)\n"
        f'set(Python_EXECUTABLE "{sys.executable}")\nset(CMAKE_CUDA_COMPILER_VERSION 13.0.0)\n'
        f'set(GPUSIM2GRID_CUDSS_SHIM "{REPO / "ci" / "cmake" / "cudss"}")\n'
        f'include("{FIND_CUDSS}")\nfile(WRITE "${{CMAKE_BINARY_DIR}}/found.txt" "${{cudss_DIR}}")\n')
    env = {k: v for k, v in os.environ.items()
           if k.lower() not in ("cudss_dir", "cudss_root", "cudss_path", "cudss_wheel_root",
                                "cmake_prefix_path", "cmake_args", "gpusim2grid_cudss_from_pypi")}
    # The machine's own PATH may hold a ~/bin next to a real cuDSS: system directories only.
    tools = {str(Path(shutil.which(t)).parent) for t in ("cmake", "c++", "make") if shutil.which(t)}  # pyright: ignore[reportArgumentType]  # behind the `if`
    env["PATH"] = os.pathsep.join([*env_changes.pop("extra_path", "").split(os.pathsep), *sorted(tools),
                                   "/usr/bin", "/bin"]).lstrip(os.pathsep)
    env["PYTHONPATH"] = str(site)
    env.update(env_changes)
    build = tmp_path / "build"
    res = subprocess.run(["cmake", "-S", str(src), "-B", str(build), "-G", "Unix Makefiles"],
                         capture_output=True, text=True, env=env, check=False)
    assert res.returncode == 0, res.stdout + res.stderr
    return Path((build / "found.txt").read_text())


SHIM = REPO / "ci" / "cmake" / "cudss"


def test_wheel_wins_over_a_stray_cudss_next_to_a_path_directory(tmp_path: Path):
    """~/bin in PATH makes CMake search all of ~, where ~/cudss-1.0.0 may be another CUDA's."""
    site, home = tmp_path / "site", tmp_path / "home"
    _make_wheel(site)
    _make_tarball(home / "cudss-1.0.0")
    (home / "bin").mkdir()
    assert _found(tmp_path, site, extra_path=str(home / "bin")) == SHIM


@pytest.mark.parametrize("var", ["cudss_ROOT", "cudss_DIR"])
def test_a_cudss_the_user_names_wins(tmp_path: Path, var: str):
    site = tmp_path / "site"
    _make_wheel(site)
    cfg = _make_tarball(tmp_path / "mine")
    value = cfg if var == "cudss_DIR" else tmp_path / "mine"
    assert _found(tmp_path, site, **{var: str(value)}) == cfg


def test_cudss_from_pypi_turned_off(tmp_path: Path):
    site, home = tmp_path / "site", tmp_path / "home"
    _make_wheel(site)
    cfg = _make_tarball(home / "cudss-1.0.0")
    (home / "bin").mkdir()
    assert _found(tmp_path, site, extra_path=str(home / "bin"), GPUSIM2GRID_CUDSS_FROM_PYPI="0") == cfg


def test_no_wheel_takes_the_installed_cudss(tmp_path: Path):
    home = tmp_path / "home"
    cfg = _make_tarball(home / "cudss-1.0.0")
    (home / "bin").mkdir()
    _make_packages(tmp_path / "site")  # no cuDSS in it
    assert _found(tmp_path, tmp_path / "site", extra_path=str(home / "bin")) == cfg
