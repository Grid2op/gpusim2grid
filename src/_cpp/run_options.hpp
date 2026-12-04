// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// run_options.hpp -- what a run was asked to use and what its solver applied
// (docs/dev_notes/run_options.md). CUDA-free: included by timing_utils.hpp and
// the bindings.
//
// - OptionRecord: one row of a run's options report. Built by the Python side
//   (gpusim2grid/_options.py: value, origin, applied, note) after each run and
//   stored in that run's BatchTimings::options, so the report travels with the
//   timings (to_dict()["options"]).
// - LinearSolverApplied: what the forward batch solver of the live driver
//   actually does, read back by CudssBatchSolver::applied() -- the "applied"
//   column of the report.

#ifndef RUN_OPTIONS_HPP
#define RUN_OPTIONS_HPP

#include <limits>
#include <string>
#include <vector>

struct OptionRecord {
    std::string name;                     // dotted registry name ("own_lu.top")
    std::string value;                    // the requested value, as text
    std::string origin;                   // "argument" | "process_default" | "env_var" | "default"
    std::string env_name;                 // the variable the option is read from ("" = none)
    std::string applied;                  // what the solver used ("-" = no read-back)
    std::string note;
    std::vector<std::string> overridden;  // lower origins that were set but lost
};

struct LinearSolverApplied {
    bool valid = false;            // false: no driver yet (before the first run)
    std::string solver;            // "cudss" | "cudss_block_diag" | "cudss_non_uniform" | "own_lu"

    // linear_solver = 'own_lu' (meaningless otherwise)
    bool   top        = false;     // own LU top (TopLu) rather than BatchedLu
    double pivot_eps  = std::numeric_limits<double>::quiet_NaN();
    bool   refine_all = false;     // GPUSIM2GRID_OWN_LU_IR=all
    bool   fuse       = false;     // BatchedLu: narrow solve levels fused (top: see top_fuse_until)
    bool   plan_cache = false;

    // own LU top
    int  top_block       = -1;     // the trailing block cap asked (0 = shared memory's)
    int  top_block_large = -1;
    int  top_large_until = -1;
    int  top_fuse_until  = -1;
    bool pdl             = false;

    // own LU top's low-rank first steps
    bool        low_rank_requested    = false;
    bool        low_rank_armed        = false;  // reference allocated, not failed since
    std::string low_rank_reason;                // why it is not armed ("" when armed)
    int         low_rank_max_rows     = -1;
    int         low_rank_max_rhs_rows = -1;
    int         low_rank_min_matrices = -1;
    double      low_rank_max_mb       = std::numeric_limits<double>::quiet_NaN();
    long long   low_rank_factorizations = 0;    // factorizations that compared the matrices
    long long   low_rank_matrices_seen  = 0;    // matrices those factorizations held
    long long   low_rank_matrices_taken = 0;    // of which solved by the low-rank update
};

#endif  // RUN_OPTIONS_HPP
