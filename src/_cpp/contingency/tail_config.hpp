// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#ifndef TAIL_CONFIG_HPP
#define TAIL_CONFIG_HPP

#include <algorithm>
#include <stdexcept>
#include <string>

// =============================================================================
// The tail of a continuous run (BatchPfDriver::_solve_continuous), CUDA-free.
//
// Once the queue is empty, freed slots are no longer refilled: the live rows
// are moved into the first slots (_compact_tail) and every later round runs on
// those slots only -- Newton kernels, SpMV, residual pass, evictions and the
// linear solve. What the linear solve can take decides the slot counts, so
// each linear solver has its own settings (TailConfig holds both, the run uses
// the one of its solver):
//
//   cuDSS   whole groups of group_size matrices: one more cuDSS handle analysed
//           for group_size matrices, cycled over the groups (TailSolve). The
//           batch shrinks to ceil(n_live / group_size) groups once that is at
//           most nb_groups groups. cuDSS 0.8.0's uniform batch costs over an
//           order of magnitude more from 16 matrices on: group_size 15. Default
//           nb_groups: floor((S / 2) / group_size), the tail starts once half
//           the batch is free (default_cudss_tail_nb_groups).
//   own LU  any prefix of the forward's own solver, in one call (own LU top
//           alike). The slot counts are counted from the start:
//           S - f, S - f - k, S - f - 2k, ... while positive, then 1
//           (f = decrease_start_free_slots, k = decrease_step_size); a round
//           runs on the smallest of them that holds the live rows. Default
//           f = k = 1: the batch starts decreasing as soon as a slot is free.
//
// A slot can only stay free once the queue is empty (a freed slot is refilled
// while rows are waiting), so "free slots" needs no queue clause. Only with
// PolicyRefactorEvery (the other policies keep factors across iterations).
// Not part of BatchDriverConfig: a change takes effect on the next run without
// a new driver (the cuDSS tail handle is rebuilt when group_size changes).
// =============================================================================

struct CudssTailConfig {
    int enabled    = 1;
    int group_size = 15;   // >= 1: matrices of the tail's cuDSS handle, and the step
    int nb_groups  = -1;   // >= 0 (0 = never), or -1: default_cudss_tail_nb_groups(S, group_size)
    bool operator==(const CudssTailConfig& o) const
    {
        return enabled == o.enabled && group_size == o.group_size && nb_groups == o.nb_groups;
    }
    bool operator!=(const CudssTailConfig& o) const { return !(*this == o); }
};

struct OwnLuTailConfig {
    int enabled                   = 1;
    int decrease_start_free_slots = 1;   // >= 1: the batch starts decreasing once this many slots are free
    int decrease_step_size        = 1;   // >= 1: then by this many slots at a time
    bool operator==(const OwnLuTailConfig& o) const
    {
        return enabled == o.enabled && decrease_start_free_slots == o.decrease_start_free_slots
               && decrease_step_size == o.decrease_step_size;
    }
    bool operator!=(const OwnLuTailConfig& o) const { return !(*this == o); }
};

struct TailConfig {
    CudssTailConfig cudss;
    OwnLuTailConfig own_lu;
    bool operator==(const TailConfig& o) const { return cudss == o.cudss && own_lu == o.own_lu; }
    bool operator!=(const TailConfig& o) const { return !(*this == o); }
};

// The cuDSS default: the tail starts once half the batch is free, in groups of
// group_size (0 below 2 * group_size slots: no tail).
inline int default_cudss_tail_nb_groups(int n_slots, int group_size)
{
    return group_size >= 1 && n_slots >= 0 ? (n_slots / 2) / group_size : 0;
}

// Throws std::invalid_argument (ValueError in Python) naming the field.
inline void check_tail_config(const TailConfig& c)
{
    if (c.cudss.group_size < 1)
        throw std::invalid_argument("cudss_tail.group_size must be >= 1");
    if (c.cudss.nb_groups < -1)
        throw std::invalid_argument("cudss_tail.nb_groups must be >= 0 (or None: the default)");
    if (c.own_lu.decrease_start_free_slots < 1)
        throw std::invalid_argument("own_lu_tail.decrease_start_free_slots must be >= 1");
    if (c.own_lu.decrease_step_size < 1)
        throw std::invalid_argument("own_lu_tail.decrease_step_size must be >= 1");
}

// What a continuous run of n_slots slots does with its tail, its linear solver
// resolved (make_tail_plan). `reason` says why it is off.
struct TailPlan {
    bool        on        = false;
    bool        prefix    = false;   // own LU: one call on the active prefix; cuDSS: groups
    int         n_slots   = 0;       // S, the batch's slots
    int         first     = 0;       // the largest slot count the tail may run on
    int         step      = 0;       // cuDSS group_size, own LU decrease_step_size
    int         nb_groups = 0;       // cuDSS: resolved (0 for the own LU)
    std::string reason;
};

inline TailPlan make_tail_plan(const TailConfig& c, bool own_lu_prefix, bool refactor_every, int n_slots)
{
    TailPlan p;
    p.prefix  = own_lu_prefix;
    p.n_slots = n_slots;
    if (own_lu_prefix) {
        const OwnLuTailConfig& o = c.own_lu;
        p.step  = o.decrease_step_size;
        p.first = n_slots - o.decrease_start_free_slots;
        if (!o.enabled)                p.reason = "own_lu_tail.enabled is False";
        else if (!refactor_every)      p.reason = "strategy is not 'direct_refactor_every'";
        else if (p.first < 1)          p.reason = "decrease_start_free_slots leaves no slot (batch of "
                                                  + std::to_string(n_slots) + " slots)";
        else                           p.on = true;
        return p;
    }
    const CudssTailConfig& d = c.cudss;
    p.step      = d.group_size;
    p.nb_groups = d.nb_groups < 0 ? default_cudss_tail_nb_groups(n_slots, d.group_size) : d.nb_groups;
    // more groups than the batch holds = whenever the live rows fit in fewer: clamped before the
    // product (a large nb_groups, "no limit", overflowed it into a negative `first`)
    if (d.group_size >= 1 && n_slots >= 0)
        p.nb_groups = std::min(p.nb_groups, n_slots / d.group_size + (n_slots % d.group_size != 0 ? 1 : 0));
    p.first     = p.nb_groups * d.group_size;
    if (!d.enabled)                    p.reason = "cudss_tail.enabled is False";
    else if (!refactor_every)          p.reason = "strategy is not 'direct_refactor_every'";
    else if (d.group_size >= n_slots)  p.reason = "group_size >= the batch's "
                                                  + std::to_string(n_slots) + " slots";
    else if (p.nb_groups < 1)          p.reason = d.nb_groups < 0
                                           ? "nb_groups = floor((" + std::to_string(n_slots) + " slots / 2) / "
                                             + std::to_string(d.group_size) + ") = 0"
                                           : "nb_groups is 0";
    else                               p.on = true;
    return p;
}

// The slot count a round runs on with n_live live rows (>= 1), the queue
// being empty, when the rounds run on n_cur slots now: 0 = unchanged (the
// tail has not started, or the live rows need every slot of n_cur). Only
// shrinks: the live rows only leave.
inline int tail_slots(const TailPlan& p, int n_cur, int n_live)
{
    if (!p.on || n_live <= 0 || n_live > p.first) return 0;
    int target;
    if (p.prefix) {
        // S - f - j k >= n_live, the smallest; 1 once a single row is left
        const int j = (p.first - n_live) / p.step;
        target = n_live == 1 ? 1 : p.first - j * p.step;
    } else {
        target = ((n_live + p.step - 1) / p.step) * p.step;
    }
    return target < n_cur ? target : 0;
}

// What the last run did with its tail (BatchPfDriver::tail_applied(), the run
// options report). valid = false before the first run.
struct TailApplied {
    bool        valid         = false;
    std::string solver;              // "cudss" / "own_lu"
    bool        on            = false;   // the plan allowed a tail
    std::string reason;              // why not (on = false)
    int         n_slots       = 0;   // S
    int         group_size    = 0;   // cuDSS
    int         nb_groups     = 0;   // cuDSS, resolved
    int         decrease_start_free_slots = 0;   // own LU
    int         decrease_step_size        = 0;   // own LU
    int         entered_slots = 0;   // the first slot count it ran on (0: never started)
    int         entered_live  = 0;   // the live rows then
    int         last_slots    = 0;   // the smallest slot count it ran on
    int         rounds        = 0;   // rounds in the tail
};

#endif  // TAIL_CONFIG_HPP
