# find_package(cudss) for gpusim2grid (included by src/_cpp/CMakeLists.txt; on its
# own so that tests/python/build_system/test_find_cudss.py can run it without CUDA).
# GPUSIM2GRID_CUDSS_SHIM: the directory of ci/cmake/cudss.
#
# NVIDIA's tarball / apt packages ship a CMake config; the pip wheel
# (nvidia-cudss-cuXX) does not, ci/cmake/cudss is a shim for it (picks the wheel
# matching nvcc's CUDA major in the building Python, or CUDSS_WHEEL_ROOT).
#
# The wheel first, unless the user names a cuDSS (cudss_DIR / cudss_ROOT) or sets
# GPUSIM2GRID_CUDSS_FROM_PYPI=0: CMake's own search looks next to every PATH
# directory, so a ~/bin in PATH makes it take a ~/cudss-*, whatever its CUDA major.
set(_g2g_cudss_named FALSE)
foreach(_g2g_v cudss_DIR cudss_ROOT)
    if(${_g2g_v} OR NOT "$ENV{${_g2g_v}}" STREQUAL "")
        set(_g2g_cudss_named TRUE)
    endif()
endforeach()
if(NOT _g2g_cudss_named AND NOT "$ENV{GPUSIM2GRID_CUDSS_FROM_PYPI}" STREQUAL "0")
    find_package(cudss QUIET PATHS "${GPUSIM2GRID_CUDSS_SHIM}" NO_DEFAULT_PATH)
    if(NOT cudss_FOUND)
        # No wheel: cudss_DIR is the shim now, which would stop the next search there.
        unset(cudss_DIR CACHE)
        unset(cudss_DIR)
    endif()
endif()
if(NOT cudss_FOUND)
    find_package(cudss QUIET)
endif()
if(NOT cudss_FOUND)
    find_package(cudss REQUIRED PATHS "${GPUSIM2GRID_CUDSS_SHIM}" NO_DEFAULT_PATH)
endif()
