# Run options: arguments instead of environment variables, and a report of what ran

**Design note, not documentation.** Proposal written on 2026-11-29, on top of PR #48 (the
low-rank first Newton iteration of own LU top). **Implemented** on the same branch, in the
order of the last section (2026-11-29); what changed on the way is marked *Implemented*
below. It is not part of the built documentation (`docs/*.rst`, see `docs/api.rst` "Run
options").

## Why

`docs/environment_variables.md` opens with "none of these is needed for normal use: every
option of a run is a constructor argument or an attribute of the facades". That is no longer
true. The C++ reads **29 runtime environment variables**, and some of them select the fastest
path we have: the PtFige N-1 bench (0.255 s, PR #48) needs `GPUSIM2GRID_OWN_LU_TOP=1` and
`GPUSIM2GRID_OWN_LU_LOWRANK=1` on top of `linear_solver="own_lu"`. #48 alone added seven.

Four problems, in the order a user meets them:

1. **The fast path is hidden.** Nobody finds `OWN_LU_TOP` + `OWN_LU_LOWRANK` from the API or
   its docstrings. They have to be exported again in every shell, notebook and job script.
2. **Some are read only once per process.** `GPUSIM2GRID_ASYNC_TIMERS`
   (`cuda_utils.h`), `GPUSIM2GRID_TOP_LU_PDL` and the first `GPUSIM2GRID_OWN_LU_PLAN_CACHE`
   read (`top_lu.cu`) are `static` locals. Setting `os.environ[...]` from Python after the
   first session changes nothing, and nothing says so.
3. **A result does not record its settings.** A benchmark JSON or a failing run gives no sign
   it ran with `OWN_LU_TOP=1 OWN_LU_LOWRANK=1`. You have to remember what your shell held.
4. **What was asked is not what ran, and nothing says so.** The low-rank path silently stays
   off in an FP32 build, below 3 matrices, when the reference's inverse exceeds
   `LOWRANK_MAX_MB`, or when the reference clamps a pivot. A typo
   (`GPUSIM2GRID_OWN_LU_LOWRNAK=1`) is ignored silently. A malformed number
   (`GPUSIM2GRID_OWN_LU_LOWRANK_K=abc`) is `atoi`'d to 0 and then clamped.

Three variables were not documented at all (`COUNT_PIVOTS`, `USE_BLOCKDIAG`,
`USE_BATCH_MODE`); the first commit of this branch lists them and adds a host test that fails
when a variable read by the sources is missing from the doc.

## Who needs which variable

| Group | Variables | Where they end up |
|---|---|---|
| **Solver choices**: they change speed, sometimes results to rounding | `OWN_LU_TOP`, `OWN_LU_LOWRANK`, `_K`, `_KF`, `_MIN`, `_MAX_MB`, `OWN_LU_EPS`, `OWN_LU_IR`, `OWN_LU_FUSE`, `OWN_LU_PLAN_CACHE`, `TOP_LU_M`, `_M_LARGE`, `_NB`, `_FUSE_NB`, `_PDL` | `OwnLuOptions`, a constructor argument / attribute of the batch facades |
| **Timing mode** (process-wide by nature: every timer of every session) | `ASYNC_TIMERS` | a process-wide option (`set_default_options`), no per-session argument |
| **Diagnostics**: they print or write files | `OWN_LU_STATS`, `TOP_LU_STATS`, `OWN_LU_LOWRANK_STATS`, `_CHECK`, `OC_PROFILE`, `DUMP_J`, `DUMP_J_MAX`, `COUNT_PIVOTS` | data in the timings; the costly ones a `Diagnostics` argument (see "Diagnostics as data", added later in this branch) |
| **Developer check modes / experiments** | `OUTER_DEVICE_CHECK_TEMPLATE`, `OUTER_CHECK_RL_PLAN`, `ND_NO_POSTMOVE`, `USE_BLOCKDIAG`, `USE_BATCH_MODE` | stay environment variables; reported |
| **Build / import** | `GPUSIM2GRID_CUDA`, `GPUSIM2GRID_CUDSS_FROM_PYPI`, `CUDA_REAL_*`, `SKIP_BUILD_CHECKS` | stay environment variables (normal for a pip build); not reported |

Turning the diagnostics into counters on `BatchTimings` (as `cudss_npivots_*` already are)
was first left for later; it was then added to this branch (section "Diagnostics as data").

## The design

### One registry

`gpusim2grid/_options.py` holds one table of every runtime option: its dotted name
(`own_lu.top`, `own_lu.low_rank_max_rows`, `async_timers`, `diag.dump_j`, ...), its
environment variable, its type and parser, its default (the pivot clamp's depends on the
build: `1e-12`, `1e-5` in FP32), its group and its scope (per session, or per process).
Everything else is derived from it: the parsing of the environment, the report, the warnings,
and a host test that checks the table against `docs/environment_variables.md`, and its
defaults against the C++ ones.

### Origins and precedence

Every option of a run has one value and the **origin** of that value:

| Rank | Origin | Set by |
|---|---|---|
| 1 | `"argument"` | the constructor argument or attribute (`linear_solver_options=OwnLuOptions(...)`, `linear_solver=`) |
| 2 | `"process_default"` | `gpusim2grid.set_default_options(...)` / `with gpusim2grid.options(...)` |
| 3 | `"env_var"` | the `GPUSIM2GRID_*` variable |
| 4 | `"default"` | gpusim2grid's built-in value |

- **Code beats the environment**, as OpenMP's `omp_set_num_threads` beats `OMP_NUM_THREADS`:
  the environment is the most hidden source, so it is the weakest of those a user sets.
- **The origin says who set the value, not whether it differs from the default.** An explicit
  `top=False` is `"argument"`, even though `False` is the default. `"default"` means nobody
  touched it.
- **The losers are reported too.** When an argument wins over a set variable, the entry lists
  `overridden: ["env_var GPUSIM2GRID_OWN_LU_TOP=1"]`. Otherwise the variable looks in effect.

### The report (`effective_options()`)

On the three batch facades, their engines and `BatchPowerFlow`:

```python
>>> print(ca.effective_options())
option                       value    origin           applied  note
linear_solver                own_lu   argument         own_lu
own_lu.top                   True     env_var          True     GPUSIM2GRID_OWN_LU_TOP=1
own_lu.low_rank              True     process_default  False    inverse 5.1 GB > low_rank_max_mb 4096
own_lu.low_rank_max_rows     12       default          -        (path off)
own_lu.pivot_eps             1e-12    default          1e-12
async_timers                 False    argument         False    overrides GPUSIM2GRID_ASYNC_TIMERS=1
diag.outer_check_template    True     env_var          -        check mode: slower
warnings:
  GPUSIM2GRID_OWN_LU_LOWRNAK is set but is not a gpusim2grid variable
  GPUSIM2GRID_TOP_LU_M is set but own_lu.top is off: no effect
```

- **A snapshot per run.** Options are mutable and the process defaults can change between two
  `run()` calls, so the report is taken at each run, travels with that run's timings
  (`timings.options`, `timings.to_dict()["options"]`, a list of dicts), and
  `effective_options()` returns the last run's (before any run: what the next run would use,
  with `applied` unknown).
- **Requested and applied side by side.** `value` / `origin` are what was asked; `applied` is
  what the driver's solver actually did, read back from C++ (`CudssBatchSolver` →
  `LinearSolverApplied`, CUDA-free): whether own LU top runs, the pivot clamp and refinement
  used, whether the low-rank path is armed and, when not, why (FP32 build, fewer than 3
  matrices, inverse above its budget, reference clamped a pivot, too many levels), and how many
  matrices took it (the candidate counts are already on the host after the existing sync, so
  this costs nothing). `-` when an option has no read-back (diagnostics, check modes) or the
  path it belongs to did not run.
- **Warnings.** A `GPUSIM2GRID_*` variable set but unknown to the registry (a typo); a set
  variable with no effect on this run (an own LU variable with `linear_solver="cudss"`, a
  low-rank parameter with the path off, a TopLu parameter without `top`). They are listed in
  the report, not raised: a stale variable must not break a run.
- **Malformed values raise** -- where they would be used. `GPUSIM2GRID_OWN_LU_LOWRANK_K=abc`
  is a `ValueError` naming the variable, instead of `atoi`'s 0. A variable an argument or a
  process default overrides is never parsed for the run: a malformed one is listed as
  overridden (`malformed, ignored`) and warned about, not raised.

### `OwnLuOptions`

A dataclass; every field defaults to `None`, meaning "not given here" (the next origin
decides):

| Field | Variable | Default |
|---|---|---|
| `top` | `OWN_LU_TOP` | `False` |
| `top_block` | `TOP_LU_M` | `0` (as large as shared memory holds) |
| `top_block_large` | `TOP_LU_M_LARGE` | `104` |
| `top_large_until` | `TOP_LU_NB` | `768` |
| `top_fuse_until` | `TOP_LU_FUSE_NB` | `0` |
| `pdl` | `TOP_LU_PDL` | `True` |
| `low_rank` | `OWN_LU_LOWRANK` | `False` |
| `low_rank_max_rows` | `OWN_LU_LOWRANK_K` | `12`, in `[1, 16]` |
| `low_rank_max_rhs_rows` | `OWN_LU_LOWRANK_KF` | `8`, in `[0, 16]` |
| `low_rank_min_matrices` | `OWN_LU_LOWRANK_MIN` | `32` |
| `low_rank_max_mb` | `OWN_LU_LOWRANK_MAX_MB` | `4096` |
| `pivot_eps` | `OWN_LU_EPS` | `1e-12` (FP64), `1e-5` (FP32) |
| `refine` | `OWN_LU_IR` | `"clamped"` (or `"all"`) |
| `fuse` | `OWN_LU_FUSE` | `True` |
| `plan_cache` | `OWN_LU_PLAN_CACHE` | `True` |

`linear_solver_options=` on `ContingencyAnalysisGPU`, `InjectionSweepGPU`, `ScenarioSweepGPU`
(and `BatchPowerFlow.from_lsgrid`), mutable like `linear_solver`: the facade resolves it at
every run, so `ca.linear_solver_options.low_rank = False` takes effect on the next one. A dict
is accepted too. `linear_solver`'s constructor default becomes `None` (still `"cudss"` once
resolved), so its origin can be told apart.

On the C++ side it becomes `OwnLuConfig` (CUDA-free header), a member of `BatchDriverConfig`
compared by `operator==`, so a change builds a new driver exactly as a `linear_solver` change
does today. It is handed to `CudssBatchSolver::initialize` (forward, tail and adjoint
solvers alike) and from there to `OwnLuSwitch` / `TopLu` / `BatchedLu`, which stop calling
`getenv` for these options. The plan caches key on the config instead of on
`top_env_string()`.

### Process defaults

```python
gpusim2grid.set_default_options(linear_solver="own_lu",
                                own_lu=OwnLuOptions(top=True, low_rank=True))
with gpusim2grid.options(async_timers=True):     # scoped: restored on exit
    ca.compute()
gpusim2grid.get_default_options()                # what is set, and nothing else
gpusim2grid.reset_default_options()
```

A process default is merged field by field under the arguments (an argument
`OwnLuOptions(low_rank=False)` keeps a process default `top=True`). `async_timers` lives here
only: the timers are process-wide, so a per-session argument would lie. It is pushed to C++
(`set_async_timers`) at each run instead of the current read-once `static`.

*Implemented* -- differences from the proposal:

- The report's warnings travel in the timings as their own list (`timings.options_warnings`,
  `to_dict()["options_warnings"]`), next to the rows.
- The report lists the solver and timing options always, a diagnostic or check mode only when
  something set it.
- A given `OwnLuOptions` field without effect is a warning too, not only a variable.
- Item 2 made the parsing of the resolved variables strict, so a few values change meaning:
  `false` is off (the C++ looked at the first character and found it on), `12abc` and `99`
  raise instead of being `atoi`'d and clamped. An empty value counts as not set.
- The asynchronous timers are a process-wide atomic the engines set before every run; until
  the first set (a solve no engine drives, such as a facade's base case) it is still read
  from the variable once.
- `benchmark_cudss_batch_raw` takes `own_lu_config=`: a solver built without a session reads
  no variable, so the raw benchmark and the C++ tests pass the config.

## Diagnostics as data

Added after the six commits below, in the same branch (2026-11-29). The `*_STATS` variables
and `OC_PROFILE` printed on stderr -- the outer-loop profile only when the model was destroyed,
summed over its whole life --, so a benchmark could not keep what it measured next to its
timings, and a notebook could not read it at all.

**What is measured, where it goes.** A `DiagnosticEntry` is `{source, name, value, count,
unit}` (`src/_cpp/diagnostics.hpp`). After every run the engine calls the session's
`collect_diagnostics()`, which takes the entries of the driver's batch solvers (forward, the
continuous tail's handle, the adjoint: source prefix `forward/`, `tail/`, `adjoint/`) and of
the outer-loop model (`outer/host`, `outer/device`) into `BatchTimings::diagnostics` and
`to_dict()["diagnostics"]`; the facades give it as a `DiagnosticsReport`
(`diagnostic_data()`: `report[source, name]`, `to_dict()`, a table). Taking resets the
counters and timers, so the numbers are the run's (the adjoint's: those of the backward
passes since the previous run); what describes a solver's structure is given again every
run.

| Source | Entries | Cost |
|---|---|---|
| `*/own_lu` | dimension, matrices, levels, LU entries; per phase (factor / forward / backward) its launches, items, launches of <= 8 / 32 / 128 items, split, fusable, fusable runs; launches per solve | none (computed at init) |
| `*/top_lu` | trailing block size and first level, plan levels, launches per factorization / solve; outside the block: launches, items, narrow launches, longest chain per phase | none |
| `*/low_rank` | factorizations and matrices classified, kept by the samples, candidates (and by modified rows), solved on the reference's factors / by columns | none (the classification downloads them anyway) |
| `*/low_rank` `phase: ...` | wall time and calls of each phase | `profile`: a stream sync per phase |
| `*/low_rank` `check: ...` | worst residual of the factorized and of the low-rank lanes, how many above 1e-8 | `low_rank_check`: one more pass over J per solve |
| `outer/host` | wall time and calls of the model's parts, counts of what it did (what `OC_PROFILE` printed) | `profile`: a clock read per scope |
| `outer/device` | rows loaded through the host model, pool widths; with `profile` the parts of those loads and why they went through the host | `profile` for the times |
| `*/dump_j` | J values dumped per solver | `dump_j` (files) |

**What needs a switch.** Only what costs something: `Diagnostics(count_pivots, profile,
low_rank_check, dump_j, dump_j_max)` (`gpusim2grid/_options.py`), resolved like
`OwnLuOptions` -- argument (`diagnostics=` on the facades and `BatchPowerFlow.from_lsgrid`,
mutable, a kept object), process default (`set_default_options(diagnostics=...)`), the
variable (`COUNT_PIVOTS`, `OC_PROFILE`, `OWN_LU_LOWRANK_CHECK`, `DUMP_J`, `DUMP_J_MAX`, now
parsed strictly), default -- into a complete `DiagnosticsConfig` handed to the session
(`diagnostics_config`, part of `BatchDriverConfig`: a change builds a new driver) and from
there to every batch solver and the outer-loop model (`OuterHook::set_diagnostics`). The C++
reads none of these variables any more; `diag.*` rows appear in `effective_options()` with
their origin when set.

**Retired.** `OWN_LU_STATS`, `TOP_LU_STATS` and `OWN_LU_LOWRANK_STATS` do nothing now (their
counts are always measured, the low-rank phase times are `profile`): known variables, the report
warns when one is set and says what replaced it. Nothing is printed on stderr any more, the
"own LU top: trailing block" line every init printed included (its numbers are `*/top_lu`).

## The continuous tail (added 2026-12-02)

`tail_max_groups` / `tail_group_size` meant one thing with cuDSS (a second handle of G
matrices, cycled over at most that many groups) and another with the own LU (the forward
solver's prefix, G only the compaction step), with cuDSS's defaults applied to both and no
sign of whether the tail ran. They are replaced by one option class per linear solver,
`CudssTailOptions(enabled, group_size, nb_groups)` and `OwnLuTailOptions(enabled,
decrease_start_free_slots, decrease_step_size)` (`cudss_tail=` / `own_lu_tail=`), both kept,
the run's solver picking its own. Registry group `tail`: arguments and process defaults, no
variable. Resolved into one `TailConfig` (`contingency/tail_config.hpp`), which is not part of
`BatchDriverConfig` (no new driver). `TailApplied` gives the report its `applied` column:
whether the tail started, on how many slots, or why not.

Defaults: cuDSS groups of 15 once half the batch is free (`nb_groups = floor((slots / 2) / 15)`,
fixed, deterministic: a calibration at run time was rejected, timings are noisy and a run must
not depend on them; `calibrate_tail_cudss()` stays a tool the caller assigns from). Own LU:
from the first free slot, one slot at a time (the slot counts `S - f - j k`, then 1, counted
from the start). The cost of re-compacting every round at step 1 is still to be measured.

## Commit plan

In this order, at least one commit each, each with its tests:

1. *(done)* `docs/environment_variables.md`: the three missing variables, and
   `test_environment_variables_doc.py`.
2. *(done)* this note.
3. *(done)* **The report (item 4).** The registry; `LinearSolverApplied` read back from the driver's
   solver (low-rank state, reason and counters included); `BatchTimings::options` filled per
   run and in `to_dict()`; `effective_options()` and the warnings; `linear_solver` defaulting
   to `None`. Origins at this step: `"argument"` (for `linear_solver` only), `"env_var"`,
   `"default"`. The C++ still reads its variables; the registry parses them with the same
   rules, and `applied` shows any disagreement (for instance a read-once variable changed
   after the first session). Tests: host tests of the parser, warnings and table; GPU tests of
   the applied read-back (low-rank armed, and off in each case we can produce).
4. *(done)* **`OwnLuOptions` (item 1).** The dataclass and `linear_solver_options=` on the facades,
   engines and `BatchPowerFlow`; `OwnLuConfig` in `BatchDriverConfig`, down to the solvers.
   At this step a field left unset still falls back to the C++'s own `getenv`. Origin
   `"argument"`. Tests: an argument changes what is applied, a change rebuilds the driver,
   results equal those of the same setting through the environment.
5. *(done)* **One resolver (item 2).** Python resolves argument > environment > default for every
   solver option and hands the C++ a complete `OwnLuConfig`; the `getenv` calls for these
   options and the three read-once `static`s are removed (`async_timers` through a setter).
   Overridden losers reported, malformed values raise. Tests: changing a variable between two
   runs of one process takes effect; the registry's defaults equal the C++ struct's.
6. *(done)* **Process defaults (item 3).** `set_default_options` / `options()` /
   `get_default_options` / `reset_default_options`, origin `"process_default"`, precedence as
   above. Tests: precedence over every pair of origins, the context manager restores on
   exceptions, field-by-field merge.

## Not in this branch

- Making the good settings automatic (own LU top and low-rank on by default once they are no
  longer prototypes, or a preset such as `presets.large_n1()`).
- The check modes and the cuDSS batch modes as options: they are for developers and stay
  environment variables, but they appear in the report.
