"""Run the GPU test suite on a real GPU, via Modal (https://modal.com).

The build CI (.github/workflows/build.yml) compiles on GPU-less runners, so
every `requires_gpu` test skips there. This script runs that suite on a GPU,
and *only* runs it: nothing is compiled on Modal. It installs the wheel the
build jobs already produced (gpusim2grid, CUDA 13, FP64, sm_75) into a prebuilt
image -- lightsim2grid, the CUDA 13 libraries and cuDSS from PyPI -- and calls
pytest:

    G2G_WHEELS=path/to/wheels modal run ci/modal/gpu_tests.py
    G2G_WHEELS=... modal run ci/modal/gpu_tests.py --pytest-args "-x -k contingency"
    G2G_WHEELS=... modal run ci/modal/gpu_tests.py --tests "tests/python/base_case/test_base_case.py"

G2G_WHEELS is a directory holding the gpusim2grid wheel (the
`gpusim2grid-wheel-cu13-fp64` artifact of a build run). The image below never changes with the code, so Modal
builds it once and every later run goes straight to the tests; the wheels
and tests/python are mounted into the container when it starts.

Configuration (read at image-definition time, baked in with `.env()` so the
module re-imported inside the container sees the same values):

    G2G_CUDA       CUDA major of the wheel, 12 | 13     (default 13)
    G2G_PRECISION  fp64 | fp32, checked against the wheel (default fp64)
    G2G_GPU        Modal GPU type                      (default T4)
    G2G_LS2G_REQ   lightsim2grid requirement, the one the wheel was built
                   against                             (default lightsim2grid>=1.3.1,<1.4;
                   CI's pinned leg: lightsim2grid==1.3.1)
"""

import os
import shlex
import subprocess
import sys
from pathlib import Path

import modal

CUDA = os.environ.get("G2G_CUDA", "13")
PRECISION = os.environ.get("G2G_PRECISION", "fp64")
GPU = os.environ.get("G2G_GPU", "T4")
LS2G_REQ = os.environ.get("G2G_LS2G_REQ", "lightsim2grid>=1.3.1,<1.4")
CUDA_MAJOR = CUDA.split(".")[0]
# Must match the Python the wheels were built with (PYTHON_VERSION in build.yml).
PY = "3.12"

# The CUDA libraries, cuDSS and lightsim2grid all from PyPI (no compiler needed),
# with the requirements of pyproject.toml / the build workflow.
CUDA_REQ = {"12": "cuda-toolkit[cudart,cublas,cusolver,cusparse,nvjitlink]>=12.4,<13",
            "13": "cuda-toolkit[cudart,cublas,cusolver,cusparse,nvjitlink]>=13,<14"}[CUDA_MAJOR]

image = (
    modal.Image.debian_slim(python_version=PY)
    .pip_install(CUDA_REQ, f"nvidia-cudss-cu{CUDA_MAJOR}>=1.0.0.35,<2", LS2G_REQ,
                 "numpy", "scipy", "pytest", "pytest-timeout", "pandapower", "pypowsybl")
    # Enables the DLPack / differentiable tests (importorskip("torch") otherwise).
    .pip_install("torch", index_url="https://download.pytorch.org/whl/"
                 + {"12": "cu126", "13": "cu130"}[CUDA_MAJOR])
    .env({"G2G_CUDA": CUDA, "G2G_PRECISION": PRECISION, "G2G_GPU": GPU,
          "G2G_LS2G_REQ": LS2G_REQ})
)
# Local paths only exist on the machine calling `modal run`: inside the
# container this file is /root/gpu_tests.py, where parents[2] does not exist.
if modal.is_local():
    REPO = Path(__file__).resolve().parents[2]
    WHEELS = os.environ.get("G2G_WHEELS", str(REPO / "ci" / "modal" / "wheels"))
    # Mounted at container start (no copy=True): changing them never rebuilds
    # the image above.
    image = (
        image.add_local_dir(WHEELS, "/wheels")
        .add_local_dir(REPO / "tests" / "python", "/root/tests/python",
                       ignore=["**/__pycache__"])
        # the tests are a package (tests.python...): its root __init__.py too
        .add_local_file(REPO / "tests" / "__init__.py", "/root/tests/__init__.py")
    )

app = modal.App("gpusim2grid-gpu-tests")


@app.function(image=image, gpu=GPU, timeout=20 * 60)
def run_tests(pytest_args: str, tests: str = "tests/python") -> int:
    subprocess.run(["nvidia-smi"], check=True)
    wheels = sorted(str(p) for p in Path("/wheels").glob("*.whl"))
    print("installing", *wheels, sep="\n  ", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *wheels],
                   check=True)

    # The wheels' libraries: <site-packages>/nvidia/cu13/lib for CUDA 13 (cuDSS
    # included), one nvidia/<package>/lib per library for CUDA 12.
    import importlib
    nvidia = list(importlib.import_module("nvidia").__path__)[0]
    libs = sorted(str(p) for p in Path(nvidia).glob("*/lib"))
    env = dict(os.environ,
               LD_LIBRARY_PATH=":".join(libs + [os.environ.get("LD_LIBRARY_PATH", "")]))

    # Refuse a green run where every requires_gpu test just skipped, or a
    # wheel of the wrong precision.
    check = (
        "from tests.python.helpers.common import _cuda_device_count\n"
        "assert _cuda_device_count() > 0, 'no CUDA device visible (driver too old?)'\n"
        "from gpusim2grid import _gpusim2grid as m\n"
        f"assert bool(m.is_fp32) == {PRECISION == 'fp32'}, 'wrong precision'\n"
        "print('gpusim2grid is_fp32 =', m.is_fp32)\n"
        "import lightsim2grid; print('lightsim2grid', lightsim2grid.__version__)\n"
    )
    subprocess.run([sys.executable, "-c", check], cwd="/root", env=env, check=True)

    # --timeout turns a hang into a failure; --durations shows where time goes.
    # `tests`: the files / directories to run, relative to the repository root.
    cmd = [sys.executable, "-m", "pytest", *shlex.split(tests), "-rs",
           "-p", "no:cacheprovider", "--timeout=300", "--durations=25",
           *shlex.split(pytest_args)]
    return subprocess.run(cmd, cwd="/root", env=env).returncode


@app.local_entrypoint()
def main(pytest_args: str = "", tests: str = "tests/python") -> None:
    rc = run_tests.remote(pytest_args, tests)
    if rc != 0:
        sys.exit(rc)
