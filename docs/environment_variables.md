# Environment variables

None of these is needed for normal use: every option of a run is a constructor argument or an
attribute of the facades. The variables below select what a build compiles, or turn on
diagnostics and check modes. **Default** is the value used when the variable is not set.

`effective_options()` on `ContingencyAnalysisGPU`, `InjectionSweepGPU`, `ScenarioSweepGPU` and
`BatchPowerFlow` reports, for the last run, every runtime variable below that was in effect: its
value, where it came from, what the solver actually applied, and warnings for a `GPUSIM2GRID_*`
variable that is unknown (a typo) or has no effect on that run. The same rows are in that run's
`timings.to_dict()["options"]`. What a run measured about itself (the solvers' launch structure,
the low-rank path's counts, with the diagnostics below the profiles) is `diagnostic_data()` on the
same objects, and `timings.to_dict()["diagnostics"]`. See `docs/dev_notes/run_options.md`.

**How they are read.** The `linear_solver="own_lu"` choices, `GPUSIM2GRID_ASYNC_TIMERS` and the
diagnostics are read by the Python side at every run of a batch facade, so a change between two
runs of one process takes effect; the C++ reads none of them (a solver built without a facade --
the raw benchmark, a C++ test -- takes an `OwnLuConfig` and ignores them). Their values are
checked: a flag takes `1`/`0`, `true`/`false`, `yes`/`no` or `on`/`off` (any case), a number must
be one and within the range given, and anything else makes the run raise a `ValueError` naming
the variable. An empty value counts as not set. The check modes below are still read by the C++
when the solver is built, with the looser rules their Values column gives.

## Build time

Read by `pip install` (the in-tree build backend and CMake), not at runtime. Details in
[Installation](installation.rst).

| Variable | Values | Default | Effect |
|---|---|---|---|
| `GPUSIM2GRID_CUDA` | `12`, `13` | the CUDA major of the `nvcc` that `CUDACXX` / `CUDAToolkit_ROOT` names, else `13` (PyPI's toolkit) | The CUDA major to build for. Any other value, or one contradicting the named `nvcc`, is an error. |
| `GPUSIM2GRID_CUDSS_FROM_PYPI` | `0`, `1` | `1` | `1`: cuDSS from the `nvidia-cudss-cuXX` wheel. `0`: from `cudss_ROOT` / `cudss_DIR`. |
| `CUDA_REAL_FLOAT` | not set, or set (any value, `0` included) | not set | Set: FP32 build. Wins over `CUDA_REAL_DOUBLE` and `-DUSE_FLOAT_PRECISION`. |
| `CUDA_REAL_DOUBLE` | not set, or set (any value) | not set | Set: FP64 build (already the default when neither is set). Query the precision at runtime with `gpusim2grid._gpusim2grid.is_fp32`. |

## At import

| Variable | Values | Default | Effect |
|---|---|---|---|
| `GPUSIM2GRID_SKIP_BUILD_CHECKS` | `0`, `1` | `0` | `1`: skip `import gpusim2grid`'s checks (the loaded cuDSS / cuSPARSE built for another CUDA major, a too old driver, another lightsim2grid version than the build's). |

## Performance

| Variable | Values | Default | Effect |
|---|---|---|---|
| `GPUSIM2GRID_ASYNC_TIMERS` | `0`, `1` | `0` | `0`: every timed phase waits for the GPU (`gpu_ms` measured). `1`: the per-phase timers stop waiting, so the host keeps the GPU fed; their `gpu_ms` reads 0 and `wall_ms` is the host's enqueue time. No result changes. Process-wide (also `set_default_options(async_timers=...)`), read at every run. |

## `linear_solver="own_lu"`

The solver choices below are also fields of `OwnLuOptions`, given as `linear_solver_options=`
on the batch facades (or assigned to that attribute). A given field wins over its variable:

| Variable | `OwnLuOptions` field |
|---|---|
| `GPUSIM2GRID_OWN_LU_TOP` | `top` |
| `GPUSIM2GRID_TOP_LU_M` / `_M_LARGE` / `_NB` / `_FUSE_NB` | `top_block` / `top_block_large` / `top_large_until` / `top_fuse_until` |
| `GPUSIM2GRID_TOP_LU_PDL` | `pdl` |
| `GPUSIM2GRID_OWN_LU_LOWRANK` | `low_rank` |
| `GPUSIM2GRID_OWN_LU_LOWRANK_K` / `_KF` / `_MIN` / `_MAX_MB` | `low_rank_max_rows` / `low_rank_max_rhs_rows` / `low_rank_min_matrices` / `low_rank_max_mb` |
| `GPUSIM2GRID_OWN_LU_EPS` | `pivot_eps` |
| `GPUSIM2GRID_OWN_LU_IR` | `refine` |
| `GPUSIM2GRID_OWN_LU_FUSE` | `fuse` |
| `GPUSIM2GRID_OWN_LU_PLAN_CACHE` | `plan_cache` |

| Variable | Values | Default | Effect |
|---|---|---|---|
| `GPUSIM2GRID_OWN_LU_EPS` | a number `≥ 0` | `1e-12` (FP64 build), `1e-5` (FP32 build) | The relative pivot clamp: a pivot below `x · max\|J\|` is clamped and counted in `cudss_npivots_*`. `0`: no clamp. |
| `GPUSIM2GRID_OWN_LU_FUSE` | `0`, `1` | `1` | `1`: the runs of narrow levels of the triangular solves fused into one kernel each (when the device supports it). `0`: every level its own launch (same bits, more launches). |
| `GPUSIM2GRID_OWN_LU_IR` | `clamped`, `all` | `clamped` | What `ir_n_steps` refines with `linear_solver='own_lu'`: `clamped`, only the matrices whose last factorization clamped a pivot or met one below `1e-10 · max\|J\|` (FP64; `1e-5` in FP32), nothing when none did; `all`, every matrix (the former behaviour; the others' solutions then move by rounding only). |
| `GPUSIM2GRID_OWN_LU_PLAN_CACHE` | `0`, `1` | `1` | `1`: own_lu's symbolic plan (and own_lu_top's trailing blocks) kept process-wide per Jacobian pattern and order, reused by a new session on the same pattern (the last 4; own_lu_top's hold device memory; `gpusim2grid.clear_solver_cache()` frees them). `0`: rebuilt by every driver. |
| `GPUSIM2GRID_OWN_LU_TOP` | `0`, `1` | `0` | Prototype. `1`: `linear_solver='own_lu'` uses `top_lu::TopLu` (`src/_cpp/fused_lu/`, built when present): the last elimination levels factored and solved in shared memory, one block per matrix. `0`: own_lu unchanged. |
| `GPUSIM2GRID_TOP_LU_M` | an integer `≥ 0` | `0` | With `GPUSIM2GRID_OWN_LU_TOP=1`: the largest trailing block (pivots). `0`: as large as one block's shared memory holds. |
| `GPUSIM2GRID_TOP_LU_M_LARGE` | an integer `≥ 0` | `104` | With `GPUSIM2GRID_OWN_LU_TOP=1`: the trailing block used above `GPUSIM2GRID_TOP_LU_NB` active matrices (a large one costs more than the launches it replaces there). |
| `GPUSIM2GRID_TOP_LU_NB` | an integer | `768` | With `GPUSIM2GRID_OWN_LU_TOP=1`: up to this many active matrices the factorization takes the large trailing block, above it the `GPUSIM2GRID_TOP_LU_M_LARGE` one. |
| `GPUSIM2GRID_TOP_LU_FUSE_NB` | an integer | `0` | With `GPUSIM2GRID_OWN_LU_TOP=1`: the runs of narrow solve levels are fused up to this many active matrices (issue #44: one launch per level is faster above), when the device supports it. |
| `GPUSIM2GRID_TOP_LU_PDL` | `0`, `1` | `1` | With `GPUSIM2GRID_OWN_LU_TOP=1`: every launch with programmatic dependent launch (a kernel starts before its predecessor ends and waits in-kernel for its results). Only when the kernels were compiled for sm_90 or later (an older build has no wait): plain launches otherwise. `0`: plain launches, the same results. |
| `GPUSIM2GRID_OWN_LU_LOWRANK` | `0`, `1` | `0` | Prototype, with `GPUSIM2GRID_OWN_LU_TOP=1`, FP64 builds. `1`: a matrix whose rows are those of a reference matrix but for a few of them (a contingency row at its first Newton iteration: the base case's J but for the rows of its tripped branch's buses) is not factorized; its solve is the reference's factorization corrected by the Woodbury identity. The reference is the entrywise majority of three matrices of the solver's first factorization. A matrix that does not fit is factorized as before. Results to rounding. Refused (`ValueError`) with the strategy `direct_refactor_every_n`. See [the note](dev_notes/n1_big_rounds_bandwidth.md). |
| `GPUSIM2GRID_OWN_LU_LOWRANK_K` | an integer in `[1, 16]` | `12` | With `GPUSIM2GRID_OWN_LU_LOWRANK=1`: the most rows a matrix may differ from the reference by. |
| `GPUSIM2GRID_OWN_LU_LOWRANK_KF` | an integer in `[0, 16]` | `8` | With `GPUSIM2GRID_OWN_LU_LOWRANK=1`: up to this many rows of its right-hand side off the reference's, a matrix's solution is the reference's plus a combination of columns of the reference's inverse; above, it is solved on the reference's factors. `0`: always solved. |
| `GPUSIM2GRID_OWN_LU_LOWRANK_MIN` | an integer `≥ 1` | `32` | With `GPUSIM2GRID_OWN_LU_LOWRANK=1`: the fewest matrices of a factorization that must fit for the path to be taken. |
| `GPUSIM2GRID_OWN_LU_LOWRANK_MAX_MB` | a number | `4096` | With `GPUSIM2GRID_OWN_LU_LOWRANK=1`: the path stays off when the reference's inverse (dim J squared values, on the device for the solver's life) would be larger. |

## Outer loops (`outer_loops=True`)

| Variable | Values | Default | Effect |
|---|---|---|---|
| `GPUSIM2GRID_OUTER_DEVICE_CHECK_TEMPLATE` | `0`, `1` | `0` | `1`, check mode, `outer_loops_backend="device"`: every row the device would copy from a template (a plain row, a strategy's point, a masked row, a row sharing a lost power, an empty slot) is also loaded through the host model and compared field by field; a difference throws. Slow: every row goes through the host. |
| `GPUSIM2GRID_OUTER_CHECK_RL_PLAN` | `0`, `1` | `0` | `1`, check mode, both backends: every filtered ReactiveLimits plan and DistributedSlack unit list a row gets is compared with a full rebuild (`build_bus_q_plan` / `collect_units`); a difference throws. |

## Diagnostics

The diagnostics that cost something. Each one is also a field of `Diagnostics`, given as
`diagnostics=` on the batch facades (or assigned to that attribute), or for the whole process
with `gpusim2grid.set_default_options(diagnostics=...)`; a given field wins over its variable.
Nothing is printed: what they measure is in `diagnostic_data()` (and `timings.diagnostics`).
What costs nothing -- the solvers' launch structure, the low-rank path's counts -- is always
measured. A change builds a new driver.

| Variable | `Diagnostics` field | Values | Default | Effect |
|---|---|---|---|---|
| `GPUSIM2GRID_COUNT_PIVOTS` | `count_pivots` | `0`, `1` | `0` | `1`: after every factorization of a batch solver, the pivots it perturbed are counted into `timings.cudss_npivots_total` / `_max` / `_reads` (`-1` when off): cuDSS's `CUDSS_DATA_NPIVOTS`, or with `linear_solver="own_lu"` the pivots it clamped. One host sync per factorization. |
| `GPUSIM2GRID_OC_PROFILE` | `profile` | `0`, `1` | `0` | `1`: wall time and calls of each part of the outer-loop model (`'outer/host'`: host loads of rows, decisions, checks; with `outer_loops_backend="device"` also `'outer/device'`: the parts of a row loaded through the host model and why it was), and of the own LU top's low-rank phases (`'*/low_rank'`, each one waits for the GPU: slower). |
| `GPUSIM2GRID_OWN_LU_LOWRANK_CHECK` | `low_rank_check` | `0`, `1` | `0` | `1`, with the low-rank path on: the worst residual `max\|b - A x\| / max\|b\|` of the factorized and of the low-rank matrices over every solve, and how many are above `1e-8` (one more pass over J per solve). |
| `GPUSIM2GRID_DUMP_J` | `dump_j` | a directory | none (nothing written) | Every batch solver writes its J skeleton, its orderings (the user permutation, and cuDSS's own after ANALYSIS) and the J values of its first factorizations there, as raw little-endian files (`h<k>_*.i32` / `.f64`, `.f32` on an FP32 build, plus `h<k>_meta.txt`). See [the batched LU note](dev_notes/batched_lu_and_constrained_ordering.md). |
| `GPUSIM2GRID_DUMP_J_MAX` | `dump_j_max` | an integer `≥ 0` | `8` | How many factorizations `GPUSIM2GRID_DUMP_J` writes per solver (`0`: skeletons only). |

## Ordering (check mode)

| Variable | Values | Default | Effect |
|---|---|---|---|
| `GPUSIM2GRID_ND_NO_POSTMOVE` | `0`, `1` | `0` | `1`, `reordering_alg="ls2g_constrained_nd"`: cuDSS's own order handed back unchanged. `0`: post-moved by lightsim2grid's ordering constraints. |

## cuDSS batch mode (experimental)

Read when a batch solver is built. Both are refused with `linear_solver="own_lu"` and with `scheduling="continuous"`, and are mutually exclusive. The first solver built in each mode prints it on stderr.

| Variable | Values | Default | Effect |
|---|---|---|---|
| `GPUSIM2GRID_USE_BLOCKDIAG` | unset, or set (anything but empty, `0`, `false`) | unset | Set: a chunk is solved as one block-diagonal matrix (one cuDSS system of `batch` blocks) instead of cuDSS's uniform batch. |
| `GPUSIM2GRID_USE_BATCH_MODE` | unset, or set (anything but empty, `0`, `false`) | unset | Set: cuDSS's non-uniform batch (one system per matrix, each with its own pointers) instead of its uniform batch. |

## Retired

These no longer do anything (the report warns when one is set): what they printed on stderr is
always in `diagnostic_data()`.

| Variable | Now |
|---|---|
| `GPUSIM2GRID_OWN_LU_STATS` | BatchedLu's launch widths: the `'*/own_lu'` entries. |
| `GPUSIM2GRID_TOP_LU_STATS` | own LU top's launches outside the trailing block: the `'*/top_lu'` entries. |
| `GPUSIM2GRID_OWN_LU_LOWRANK_STATS` | the low-rank path's counts: the `'*/low_rank'` entries; its phase times: `Diagnostics(profile=True)`. |
