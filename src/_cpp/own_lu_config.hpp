// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// own_lu_config.hpp -- the options of linear_solver='own_lu' (BatchedLu, own LU
// top and its low-rank first steps), as a session hands them to its batch
// solvers (docs/dev_notes/run_options.md). CUDA-free.
//
// The Python side fills it from OwnLuOptions (gpusim2grid/_options.py,
// linear_solver_options= on the facades). A field left "not given" (-1 for the
// integers and flags, NaN for the doubles) falls back to its environment
// variable, read by the solver as before; the variable each field stands for
// is named next to it. Part of BatchDriverConfig: a change builds a new driver.

#ifndef OWN_LU_CONFIG_HPP
#define OWN_LU_CONFIG_HPP

#include <cmath>
#include <cstdlib>
#include <limits>

struct OwnLuConfig {
    static constexpr double kUnset = std::numeric_limits<double>::quiet_NaN();

    int    top                   = -1;      // GPUSIM2GRID_OWN_LU_TOP            (0/1)
    int    top_block             = -1;      // GPUSIM2GRID_TOP_LU_M              (>= 0, 0 = shared memory's)
    int    top_block_large       = -1;      // GPUSIM2GRID_TOP_LU_M_LARGE        (>= 0)
    int    top_large_until       = -1;      // GPUSIM2GRID_TOP_LU_NB             (>= 0)
    int    top_fuse_until        = -1;      // GPUSIM2GRID_TOP_LU_FUSE_NB        (>= 0)
    int    pdl                   = -1;      // GPUSIM2GRID_TOP_LU_PDL            (0/1)
    int    low_rank              = -1;      // GPUSIM2GRID_OWN_LU_LOWRANK        (0/1)
    int    low_rank_max_rows     = -1;      // GPUSIM2GRID_OWN_LU_LOWRANK_K      ([1, 16])
    int    low_rank_max_rhs_rows = -1;      // GPUSIM2GRID_OWN_LU_LOWRANK_KF     ([0, 16])
    int    low_rank_min_matrices = -1;      // GPUSIM2GRID_OWN_LU_LOWRANK_MIN    (>= 1)
    double low_rank_max_mb       = kUnset;  // GPUSIM2GRID_OWN_LU_LOWRANK_MAX_MB
    double pivot_eps             = kUnset;  // GPUSIM2GRID_OWN_LU_EPS            (>= 0)
    int    refine_all            = -1;      // GPUSIM2GRID_OWN_LU_IR             (0 = clamped, 1 = all)
    int    fuse                  = -1;      // GPUSIM2GRID_OWN_LU_FUSE           (0/1)
    int    plan_cache            = -1;      // GPUSIM2GRID_OWN_LU_PLAN_CACHE     (0/1)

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

// A field's value: the given one, else its variable (parsed by `parse`), else `dflt`.
namespace own_lu_cfg {
inline int pick(int given, const char* env, int dflt, int (*parse)(const char*))
{
    if (given >= 0) return given;
    const char* e = std::getenv(env);
    return e ? parse(e) : dflt;
}
inline double pick(double given, const char* env, double dflt)
{
    if (!std::isnan(given)) return given;
    const char* e = std::getenv(env);
    return e ? std::atof(e) : dflt;
}
// the three flag tests of the solvers
inline int flag(const char* e) { return (*e != '\0' && *e != '0') ? 1 : 0; }          // off unless set
inline int flag_default_on(const char* e) { return e[0] == '0' ? 0 : 1; }             // on unless '0'
inline int atoi_(const char* e) { return std::atoi(e); }
}  // namespace own_lu_cfg

#endif  // OWN_LU_CONFIG_HPP
