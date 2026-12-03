// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// fused_lu/top_lu_process.hpp -- what every TopLu of the process shares (CUDA-free, for the bindings)

#ifndef GPUSIM2GRID_FUSED_LU_TOP_LU_PROCESS_HPP
#define GPUSIM2GRID_FUSED_LU_TOP_LU_PROCESS_HPP

#include <cstdlib>
#include <utility>

namespace top_lu {

// Whether an on / off environment variable is on (set, neither empty nor "0")
inline bool env_on(const char* name)
{
    const char* e = std::getenv(name);
    return e != nullptr && *e != '\0' && *e != '0';
}

// What the environment asks the next own LU solver to be: a TopLu, and one with the low-rank first steps (FP64 only)
inline bool top_requested() { return env_on("GPUSIM2GRID_OWN_LU_TOP"); }
inline bool low_rank_requested() { return top_requested() && env_on("GPUSIM2GRID_OWN_LU_LOWRANK"); }

// On the current device: {TopLu lets a kernel start before its predecessor has finished, the compiled
// kernels wait for that predecessor}. The first without the second would read unfinished results.
std::pair<bool, bool> pdl_probe();

// Free the symbolic templates kept per Jacobian pattern (TopLu::init), device memory included. The arrays
// a live solver shares with a template stay alive with that solver.
void clear_template_cache();

// How many of those templates hold the low-rank first steps' tables (test only).
int low_rank_templates();

}  // namespace top_lu

#endif  // GPUSIM2GRID_FUSED_LU_TOP_LU_PROCESS_HPP
