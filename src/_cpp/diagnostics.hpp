// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// diagnostics.hpp -- what a run measured about itself, as data
// (docs/dev_notes/run_options.md, "Diagnostics as data"). CUDA-free: included by
// timing_utils.hpp, the solvers, the outer-loop models and the bindings.
//
// - DiagnosticsConfig: the diagnostics that cost something (a host sync, a timer per
//   scope, files written), off by default. The Python side resolves every field --
//   Diagnostics argument, then process default, then GPUSIM2GRID_* variable, then the
//   default below (gpusim2grid/_options.py) -- and hands the complete struct to the
//   session: nothing reads these variables in C++. Part of BatchDriverConfig: a change
//   builds a new driver.
// - DiagnosticEntry: one measured value. The solvers and the outer-loop models append
//   theirs when the session collects them after a run (take_diagnostics: the counters
//   and timers are the run's, reset once taken; what describes a solver's structure is
//   given again every run) into BatchTimings::diagnostics (to_dict()["diagnostics"]).
//   What used to be printed on stderr (GPUSIM2GRID_*_STATS, GPUSIM2GRID_OC_PROFILE) is
//   here instead; nothing is printed.

#ifndef DIAGNOSTICS_HPP
#define DIAGNOSTICS_HPP

#include <string>
#include <vector>

struct DiagnosticsConfig {
    // field                default   variable it replaces
    int         count_pivots   = 0;   // GPUSIM2GRID_COUNT_PIVOTS: timings.cudss_npivots_* (a host sync per factorization)
    int         profile        = 0;   // GPUSIM2GRID_OC_PROFILE: wall time of the outer-loop models' parts and of the
                                      //   low-rank path's phases (a stream sync per phase)
    int         low_rank_check = 0;   // GPUSIM2GRID_OWN_LU_LOWRANK_CHECK: every low-rank solve's residual (slow)
    std::string dump_j;               // GPUSIM2GRID_DUMP_J: directory the batch solvers dump J into ("" = none)
    int         dump_j_max     = 8;   // GPUSIM2GRID_DUMP_J_MAX: J values dumped per solver

    bool operator==(const DiagnosticsConfig& o) const {
        return count_pivots == o.count_pivots && profile == o.profile && low_rank_check == o.low_rank_check
            && dump_j == o.dump_j && dump_j_max == o.dump_j_max;
    }
    bool operator!=(const DiagnosticsConfig& o) const { return !(*this == o); }
};

struct DiagnosticEntry {
    std::string source;    // who measured it: "forward/own_lu", "adjoint/top_lu", "forward/low_rank", "outer/host" ...
    std::string name;      // what ("factor launches", "candidates", "phase: inverse", "check ReactiveLimits" ...)
    double      value = 0; // the value, in `unit`
    long long   count = -1;   // calls / occurrences behind a time or a maximum (-1: not applicable)
    std::string unit;      // "ms", "MB", ... ("" = a count or a ratio)
};

inline void add_diag(std::vector<DiagnosticEntry>& out, const std::string& source, const std::string& name,
                     double value, long long count = -1, const char* unit = "")
{
    out.push_back(DiagnosticEntry{source, name, value, count, unit});
}

#endif  // DIAGNOSTICS_HPP
