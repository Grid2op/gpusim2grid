# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

from __future__ import annotations

import contextlib

# no annotation: scikit-build-core (pyproject.toml's version regex) and publish.yml read this line
__version__ = "0.4.0"

# Import lightsim2grid first so liblightsim2grid_core.so is loaded into the
# process: the compiled _gpusim2grid extension links against it (the zero-copy
# bridge), and resolving the soname this way avoids depending on an rpath to
# lightsim2grid's install dir. Harmless if the build has no bridge.
with contextlib.suppress(ImportError):  # pragma: no cover - environment dependent
    import lightsim2grid as _lightsim2grid  # noqa: F401  # pyright: ignore[reportUnusedImport]  # loads its .so

# The CUDA libraries, the driver and lightsim2grid must be the ones the extension
# was built for (_build_checks.py); a clear ImportError rather than a crash later.
from ._build_checks import check_build as _check_build

_check_build()

# everything below loads the extension: after the check, so E402 there is by design
# ruff: noqa: E402
from . import enums
from ._gpusim2grid import clear_solver_cache, warmup
from ._kwargs import (
    AcPfKwargs,
    BatchPowerFlowKwargs,
    ContingencyAnalysisKwargs,
    InjectionSweepKwargs,
    MultiGridContingencyAnalysisKwargs,
    ScenarioSweepKwargs,
)
from ._options import (
    CudssTailOptions,
    Diagnostics,
    DiagnosticsReport,
    OptionsReport,
    OwnLuOptions,
    OwnLuTailOptions,
    get_default_options,
    options,
    reset_default_options,
    set_default_options,
)
from ._outer_loops import OuterLoopsBackend, outer_device_census
from .acpf_nr import AcPfGPU
from .contingency_analysis import (
    ContingencyAnalysisGPU,
    ReactiveLimitsStatus,
    ResultRows,
    RowStatus,
    StrategyCondition,
    optimize_reference_slack,
)
from .enums import (
    LinearSolverKind,
    MatchingAlgorithm,
    PivotEpsilonAlgorithm,
    Precision,
    ReferenceSlack,
    ReorderingAlgorithm,
    Scheduling,
    Strategy,
)
from .injection_sweep import InjectionSweepGPU
from .multi_grid import MultiGridContingencyAnalysisGPU
from .scenario_sweep import ScenarioSweepGPU

__all__ = [
    "ContingencyAnalysisGPU",
    "optimize_reference_slack",
    "ReactiveLimitsStatus",
    "RowStatus",
    "StrategyCondition",
    "ResultRows",
    "InjectionSweepGPU",
    "ScenarioSweepGPU",
    "MultiGridContingencyAnalysisGPU",
    "AcPfGPU",
    "warmup",
    "clear_solver_cache",
    "OuterLoopsBackend",
    "enums",
    "Strategy",
    "Scheduling",
    "LinearSolverKind",
    "ReorderingAlgorithm",
    "MatchingAlgorithm",
    "PivotEpsilonAlgorithm",
    "ReferenceSlack",
    "Precision",
    "outer_device_census",
    "OptionsReport",
    "OwnLuOptions",
    "CudssTailOptions",
    "OwnLuTailOptions",
    "Diagnostics",
    "DiagnosticsReport",
    "set_default_options",
    "get_default_options",
    "reset_default_options",
    "options",
    "get_cmake_dir",
    "AcPfKwargs",
    "ContingencyAnalysisKwargs",
    "InjectionSweepKwargs",
    "ScenarioSweepKwargs",
    "BatchPowerFlowKwargs",
    "MultiGridContingencyAnalysisKwargs",
]


def get_cmake_dir() -> str:
    """Return the CMake config directory of ``gpusim2grid_core``, gpusim2grid's solvers as a
    C++ shared library without Python (imported target ``gpusim2grid::core``)::

        cmake -Dgpusim2grid_core_DIR=$(python -c "import gpusim2grid; print(gpusim2grid.get_cmake_dir())")

    Only installed by a build with the lightsim2grid bridge.
    """
    import os

    from . import _gpusim2grid
    # next to the compiled module (in an editable install, not next to this file)
    return os.path.join(os.path.dirname(os.path.abspath(_gpusim2grid.__file__)),
                        "share", "cmake", "gpusim2grid_core")
