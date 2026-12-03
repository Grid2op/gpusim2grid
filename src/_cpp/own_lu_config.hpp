// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// own_lu_config.hpp -- the options of linear_solver='own_lu' (BatchedLu, own LU
// top and its low-rank first steps), as a session hands them to its batch
// solvers (docs/dev_notes/run_options.md). CUDA-free.
//
// The Python side resolves every field -- OwnLuOptions argument, then process
// default, then GPUSIM2GRID_* variable, then built-in default
// (gpusim2grid/_options.py) -- and hands the complete struct to the session:
// the solvers read no environment variable for these options. The defaults
// below are the built-in ones (test_run_options_report.py checks them against
// the Python registry); they are what a solver built without a session (the
// raw benchmark, a C++ test) uses. Part of BatchDriverConfig: a change builds
// a new driver.

#ifndef OWN_LU_CONFIG_HPP
#define OWN_LU_CONFIG_HPP

#include <cmath>
#include <limits>

struct OwnLuConfig {
    // field                         default   variable it replaces
    int    top                   = 0;       // GPUSIM2GRID_OWN_LU_TOP
    int    top_block             = 0;       // GPUSIM2GRID_TOP_LU_M (0 = as large as shared memory holds)
    int    top_block_large       = 104;     // GPUSIM2GRID_TOP_LU_M_LARGE
    int    top_large_until       = 768;     // GPUSIM2GRID_TOP_LU_NB
    int    top_fuse_until        = 0;       // GPUSIM2GRID_TOP_LU_FUSE_NB
    int    pdl                   = 1;       // GPUSIM2GRID_TOP_LU_PDL
    int    low_rank              = 0;       // GPUSIM2GRID_OWN_LU_LOWRANK
    int    low_rank_max_rows     = 12;      // GPUSIM2GRID_OWN_LU_LOWRANK_K      ([1, 16])
    int    low_rank_max_rhs_rows = 8;       // GPUSIM2GRID_OWN_LU_LOWRANK_KF     ([0, 16])
    int    low_rank_min_matrices = 32;      // GPUSIM2GRID_OWN_LU_LOWRANK_MIN    (>= 1)
    double low_rank_max_mb       = 4096.;   // GPUSIM2GRID_OWN_LU_LOWRANK_MAX_MB
    // NaN: the build's default (own_lu::default_pivot_eps(): 1e-12, 1e-5 in FP32)
    double pivot_eps             = std::numeric_limits<double>::quiet_NaN();   // GPUSIM2GRID_OWN_LU_EPS
    int    refine_all            = 0;       // GPUSIM2GRID_OWN_LU_IR (0 = 'clamped', 1 = 'all')
    int    fuse                  = 1;       // GPUSIM2GRID_OWN_LU_FUSE
    int    plan_cache            = 1;       // GPUSIM2GRID_OWN_LU_PLAN_CACHE

    static bool same(double a, double b) { return (std::isnan(a) && std::isnan(b)) || a == b; }

    bool operator==(const OwnLuConfig& o) const {
        return top == o.top && top_block == o.top_block && top_block_large == o.top_block_large
            && top_large_until == o.top_large_until && top_fuse_until == o.top_fuse_until && pdl == o.pdl
            && low_rank == o.low_rank && low_rank_max_rows == o.low_rank_max_rows
            && low_rank_max_rhs_rows == o.low_rank_max_rhs_rows
            && low_rank_min_matrices == o.low_rank_min_matrices && same(low_rank_max_mb, o.low_rank_max_mb)
            && same(pivot_eps, o.pivot_eps) && refine_all == o.refine_all && fuse == o.fuse
            && plan_cache == o.plan_cache;
    }
    bool operator!=(const OwnLuConfig& o) const { return !(*this == o); }
};

#endif  // OWN_LU_CONFIG_HPP
