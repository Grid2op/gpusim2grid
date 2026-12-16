# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

from __future__ import annotations

from ._gpusim2grid import is_fp32

try:  # written by CMake at configure time
    from ._build_info import CUDA_ARCHITECTURES as cuda_architectures
    from ._build_info import CUDA_MAJOR as cuda_major
    from ._build_info import (  # written by CMake into the install (types: _build_info.pyi)
        CUDA_VERSION as cuda_version,
    )
    from ._build_info import CUDSS_VERSION as cudss_version
    from ._build_info import LIGHTSIM2GRID_VERSION as lightsim2grid_version
except ImportError:  # a build that predates it
    cuda_version = cuda_major = cuda_architectures = cudss_version = None
    lightsim2grid_version = None

__all__ = ["is_fp32", "cuda_version", "cuda_major", "cuda_architectures", "cudss_version",
           "lightsim2grid_version"]
