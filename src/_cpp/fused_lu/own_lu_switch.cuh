// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// =============================================================================
// fused_lu/own_lu_switch.cuh -- own_lu::BatchedLu or top_lu::TopLu behind one interface
// =============================================================================
//
// CudssBatchSolver holds this instead of a BatchedLu when GPUSIM2GRID_HAVE_TOP_LU is
// defined. OwnLuConfig::top at init() picks TopLu (own_lu with its trailing block
// dense in shared memory, top_lu.cuh); otherwise own_lu::BatchedLu, unchanged.
// =============================================================================

#ifndef GPUSIM2GRID_FUSED_LU_OWN_LU_SWITCH_CUH
#define GPUSIM2GRID_FUSED_LU_OWN_LU_SWITCH_CUH

#include <cstdio>
#include <vector>

#include "../own_lu/batched_lu.cuh"
#include "top_lu.cuh"
#include "top_lu_process.hpp"

namespace top_lu {

class OwnLuSwitch {
public:
    // The options init() takes (linear_solver_options, resolved by the Python side)
    void set_config(const OwnLuConfig& c) { cfg_ = c; }
    // The diagnostics asked for (diagnostics.hpp)
    void set_diagnostics(const DiagnosticsConfig& d) { diag_ = d; }

    void init(const own_lu::LuPlan& plan, int batch, cudaStream_t stream, double eps)
    {
        top_on_ = cfg_.top != 0;
        top_.set_config(cfg_);
        own_.set_config(cfg_);
        top_.set_diagnostics(diag_);
        own_.set_diagnostics(diag_);
        n_ent_ = plan.n_ent;
        plan_levels_ = plan.levels;
        if (top_on_) {
            top_.init(plan, batch, stream, eps);
        } else {
            own_.init(plan, batch, stream, eps);
        }
        init_ = true;
    }
    void factorize(const cuda_real_type* values) { top_on_ ? top_.factorize(values) : own_.factorize(values); }
    void solve(const cuda_real_type* b, cuda_real_type* x) { top_on_ ? top_.solve(b, x) : own_.solve(b, x); }
    void refine(const cuda_real_type* values, const int* indptr, const int* indices, const cuda_real_type* b,
                cuda_real_type* x, int steps)
    {
        top_on_ ? top_.refine(values, indptr, indices, b, x, steps) : own_.refine(values, indptr, indices, b, x, steps);
    }
    void set_active(int nb) { top_on_ ? top_.set_active(nb) : own_.set_active(nb); }
    int active() const { return top_on_ ? top_.active() : own_.active(); }
    std::vector<int> clamped_counts() const { return top_on_ ? top_.clamped_counts() : own_.clamped_counts(); }
    int n_ent() const { return n_ent_; }
    bool initialized() const { return init_; }
    void fill_applied(LinearSolverApplied& a) const { top_on_ ? top_.fill_applied(a) : own_.fill_applied(a); }
    // The run's diagnostics, under "<role>/own_lu" or "<role>/top_lu" (+ "<role>/low_rank")
    void take_diagnostics(std::vector<DiagnosticEntry>& out, const std::string& role)
    {
        if (!top_on_) { own_.take_diagnostics(out, role + "/own_lu"); return; }
        const std::string s = role + "/top_lu";
        add_diag(out, s, "trailing block |T|", top_.top_size());
        add_diag(out, s, "trailing block first level", top_.top_level());
        add_diag(out, s, "plan levels", plan_levels_);
        add_diag(out, s, "launches per factorization", top_.launches_factor());
        add_diag(out, s, "launches per solve", top_.launches_solve());
        top_.take_diagnostics(out, role);
    }

private:
    own_lu::BatchedLu own_;
    TopLu top_;
    bool top_on_ = false, init_ = false;
    OwnLuConfig cfg_;
    DiagnosticsConfig diag_;
    int n_ent_ = 0, plan_levels_ = 0;
};

}  // namespace top_lu

#endif  // GPUSIM2GRID_FUSED_LU_OWN_LU_SWITCH_CUH
