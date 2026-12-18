# Multi-network security analysis: P grids, one pattern, one batch

Status: **implemented** (branch `feat/multi-network`, plan 2026-12-16): steps 0-6 done,
`MultiGridContingencyAnalysisGPU`; what it does not take yet is § 4, the measurements § 7.

## 1. Goal

A security analysis of **P networks at once**: typically the snapshots of one day (every 15 min
/ hour) of the same grid. Each snapshot has its own topology, injections, set-points and its own
contingency list, and its N-1 results are **independent** of the other snapshots'. What is shared is
the work that does not depend on the values: **one Jacobian pattern** (so one cuDSS analysis / one
own-LU plan), one driver (slots, buffers), and above all **one continuous batch**: the rows of every
snapshot fill the same slots, so the GPU stays full and the tail is paid once instead of P times.

Measured in gpu-security-analysis (`docs/streaming_series_ideas.md`, French snapshots): consecutive
snapshots share 99.75-100 % of their buses and branches, but their numbering differs in 15 of 15
pairs; and reusing the analysis alone saves <= 0.2 s of ~4 s per snapshot (~4 %). So the gain must
come from **filling one batch across snapshots**, not from the analysis alone, and the measurement
step (§ 7) must show it.

Not to be confused with `ScenarioSweepGPU`: there every row is a variation of **one** base case.
Here there are **P base cases**, each solved, each the parent of its own contingencies.

## 2. API (sketch, names to settle)

```python
mna = MultiGridContingencyAnalysisGPU(
    grids,                       # Sequence[LSGrid], one per snapshot
    init_from_n_powerflow=True,  # True: each grid is solved, its V is the N state (checked, not moved)
                                 # False: the P N states are solved here, on the GPU, in one batch
    keys=None,                   # how the grids' buses / elements are matched (§ 3.1); default by names
    **kwargs,                    # the ContingencyAnalysisKwargs that apply (nb_iter, tol, linear_solver, ...)
)
mna.add_contingencies_by_branch_id(p, [[b1], [b2, b3], ...])   # per snapshot, in grid p's own branch ids
mna.compute()                                                   # one run, every snapshot
r = mna.network(p)               # snapshot p's results, in grid p's own numbering:
r.V_results                      #   (n_ctg_p, grid p's solver buses), angles on grid p's reference
r.get_row_status(), r.get_violations(), r.or_amps, ...
```

- Every contingency of snapshot p starts from p's N state (warm start), as `init_from_n_powerflow`
  does on one grid ("init from N × P power flows").
- P = 1 must be exactly `ContingencyAnalysisGPU` (same rows, same results to rounding): the first
  test of every step.
- A `MultiGridContingencyAnalysisKwargs` TypedDict comes with it (CLAUDE.md, Typing).

## 3. Design: one union structure, every snapshot keeps its data

### 3.1 Union numbering (keys)

The P grids are matched element by element through a **stable key**, never through position:
lightsim2grid's solver bus ids are a compact numbering of the *connected* buses
(`id_me_to_ac_solver`), so the same physical bus has different ids in two snapshots.

- Elements: their names (`LineInfo.name`, `GenInfo.name`, ...; lightsim2grid has whole-grid getters
  for lines / trafos / substations only, the others through the `*Info` objects).
- Buses have **no name** in lightsim2grid: key = (substation name, local bus index), read off the grid
  bus id (`init_from_pypowsybl`: id = (local - 1) · n_vl + voltage level, the substation names being
  the voltage level ids, `_aux_add_buses.py`). The local index is the bus' position in its voltage
  level in *that* snapshot's bus view, so after a split or a merge the same electrical bus may get
  another index.
- **Matching never decides correctness, only the union's size**: each snapshot's data is placed on
  its own union indices consistently, so a bus matched to the "wrong" union bus only costs fill (more
  union entries), never a wrong result. v1 matches by (substation, local index); a better matching
  (by the elements a bus carries, or the new loader's keys) is an optimisation, measured by the
  union's size.
- `keys=` lets a loader supply its own keys (e.g. powsybl ids from the new fast loader) instead.

The union bus set is every key connected in at least one snapshot; branches and injections the same.

### 3.2 Union ledger (one Jacobian pattern)

Each snapshot's ledger is lightsim2grid's own (`extract_ledger_data`), remapped to union bus keys.
The union ledger indexes every row and column by a key: `P(bus)`, `Q(bus)`, `theta(bus)`, `Vm(bus)`,
the controllers' `q_col`, VoltageControl rows by group, `slack_absorbed`. Its pattern is the union
of the P patterns. For snapshot p, a row / column of the union p does not have is **absent**:
identity row, zero F, by value -- the mechanism `handle_disconnected_grid` and the spare buses
already use. What exists and covers a difference by value:

| difference between snapshots | covered by |
|---|---|
| a bus only in some snapshots (splits, merges, out of service) | spare buses + masks (`extend_ledger_union`, topology actions § 5.2) |
| a bus PV in one, PQ in another | switchable Vm buses + per-row pins (`add_switchable_vm_buses`) |
| other slack participants / weights | union of participants (`slack_participant_buses`), weights per slot (`slack_w_stride`) |
| VoltageControl set-points | `vc_vset_stride` |
| an HVDC line absent / not in droop | `HVDC_STATUS_TRIPPED` per slot |
| a controller absent | reserved controller slots + `SlotVcHold` (pinned at 0) |

What is **new** (`multi_grid::merge_ledgers`, `src/_cpp/multi_grid/union_ledger.{hpp,cpp}`, step 1
done for buses, slack, VoltageControl, HVDC and outer-loop ledgers): a merge of P keyed ledgers into
one. Decisions the implementation settled:

- **Pairs, not rows and columns apart.** The union is numbered by (row key, column key) pairs, each
  grid's diagonal pairs first seen, so a grid's own pivots (row i, column i) stay on the union's
  diagonal: the own LU's static pivots and lightsim2grid's ordering constraints keep naming the
  grid's own pairs (every grid's constraints are kept, deduplicated). `off_diagonal` counts the
  pairs that could not stay; 0 on every series tested, IEEE 14 and the 24 real snapshots.
- **A VoltageControl custom row is keyed by the controller whose Q column is its diagonal** (else by
  its regulated bus): lightsim2grid pairs a group's voltage and sharing rows with its controllers
  in an order that differs between grids (a group of one vs the same group with a second
  controller), and keying by the group's bus put those pairs off the diagonal.
- **Each grid keeps its own feature data** (`UnionLedger::grids[p]`: groups, controllers, hvdc,
  weights, switchable buses, in union indices): the union needs consistent keys only for its size;
  the values come from the slot's own grid (§ 3.3). Group membership may therefore differ freely
  between snapshots; a controller in two groups is no special case.
- **Absent rows / columns** are pinned in pairs, on the diagonal when both are absent. A slot of
  grid p solves J_p (+) I: an absent column's entries in p's own rows multiply a zero step, so no
  value needs zeroing there, and no dS closure of the pattern is needed either (a missing position
  only drops a contribution to a row or column the grid does not have).
- BranchControl / ShuntControl are refused for now (none in the default loops).

Measured on the 24 full hours of 2024-05-20 (outer-loop ledgers, `NROuter_KLU`):

| | per snapshot | union |
|---|---|---|
| solver buses | 7333 … 7408 | 7443 |
| dim J | 14753 … 14918 | 15007 (+0.6 % on 00:00) |
| nnz J | ~101 k | 102 450 (+0.9 %) |
| rows / columns a snapshot lacks (pinned) | 74 … 266 (≤ 1.8 %) | |
| VoltageControl groups | 62 … 80 | |
| ordering constraints | 62 … 80 | 99 distinct |

Keys + merge: 0.33 s for the 24 (the ledgers' extraction included). The snapshots are read from
`.biidm` copies (`claude_data/multi_grid/to_biidm.py`, with an interpreter that has
`pypowsybl_rte` to read the ARC files).

**Angle reference**: v1 requires one reference bus common to every snapshot (a slack participant
in all of them; each ledger is moved onto it with `move_reference`, which gives exactly
lightsim2grid's own ledger for that reference). Results are rotated back to each grid's own
reference on output (a constant per row). No common candidate -> refused in v1.

### 3.3 Per-snapshot data on the device

The base state keeps **one** structure (Ybus / J patterns, scatter maps, cuDSS analysis, orders)
and **P value sets**:

| data | today | multi-network |
|---|---|---|
| Ybus values, Sbus, N-state V | one vector each | `[P × nnz_Y]`, `[P × n_bus]`, `[P × n_bus]` |
| slack weights, v_set, hvdc status | one vector, strided per slot | `[P × ...]`, gathered per slot (existing strides) |
| HVDC droop `p0 k lf1 lf2 r pmax`, VC slopes / sharing weights / held Q | shared, **no stride** | new per-slot stride (kernel arguments) |
| VoltageControl / HVDC *structure* (groups, controllers, rows, J positions) | one set | per-snapshot padded tables `[P × n_max]`, each snapshot's own entries in its own ledger order, a per-slot snapshot index (`d_slot_snap`) in every feature kernel; built from the P base states of step 2 (each already holds its tables on the union pattern) |
| branch admittances `*_eff`, vn, limits (flows, violations) | driver-level, shared | per snapshot, strided (step 4) |
| connectivity (DFS tree, masks, stranded groups) | one base graph | one per snapshot (P DFS trees) |
| `d_J_values_base` | `direct_base_case_factors` | refused |
| a snapshot's absent rows (step 1) | -- | identity rows of the mask stream, every slot of that snapshot |
| J positions only other snapshots' features write | -- | zeroed before each fill (`d_J_unmapped_pos` with zeroing always on): a slot reused across snapshots must not keep another snapshot's feature values |

Step 2 measured (24 real snapshots): every snapshot's residual on the union system equals its
own session's to 7e-12, its absent rows at 0; the 24 base states build in 1.25 s on the union
(1.28 s on their own systems).

### 3.4 Rows, base cases and warm start

A row is `(snapshot p, contingency c of p)`. Its slot gets p's Ybus values (a gather by snapshot:
`launch_gather_groups_to_slots` already does a `[groups × width]` gather), then the contingency's
patch, computed from **p's own** branch blocks; p's Sbus; p's N-state V.

The N states go through the streamed parent / child mechanism of the strategies (A6,
`StreamFeed`, one level deep, which is what is needed): the P **N states are parents**, their
contingencies are children, released when the parent finishes and started from its V
(`set_v_groups`). Solved grids (`init_from_n_powerflow=True`): the parents are settled at
construction with the grid's own V after a residual check (P checks), nothing re-solved -- like
`presolved_v` today. Unsolved grids: the parents are rows of the same batch, solved first.

Reused as is: `RowFeed` / `StreamFeed`, the V-group gather, `SegmentGather`, masks, the tail,
`own_lu` / cuDSS, the result-row machinery (`RowMap`).

### 3.5 Outer loops (`outer_loops=True`, `outer_loops_backend="device"`, in v1)

v1 runs the loops **on the device only** (`docs/outer_loops_on_device.md`: every loop lightsim2grid
runs is there, one block per slot deciding, state in slot-major pools); `"host"` is refused in v1.
Every grid must have been solved with its `NROuter_*` / `NROuterDist_*` algorithm, as today; its
ledger is the union pattern its loops reserved, and those P outer ledgers are what § 3.2 merges
(switchable Vm buses, held controllers, BranchControl / ShuntControl, the DistributedSlack
participants of `NROuterDist_*`). Same requirements as today, by design: `scheduling="continuous"`,
`nb_iter_per_round=1` (checked at construction and every run).

- **v1: P models behind one composite hook (decided 2026-12-16, after steps 1-2).** The device
  model talks to the driver through two boundaries only: the gathered rows of the slots leaving a
  round (`decide`, `export_points`: `d_gather`, the driver's `oc_gather` layout over
  `Layout::watch_bus` and the controllers) and the per-slot control arrays it writes
  (`write_controls`: `ControlTargets`, rows of `Layout` widths) -- plus `load_rows` / `move_slots`
  by slot. So v1 keeps **one unchanged model per snapshot** (built from grid p, resumed from its
  own resume point) behind a `MultiGridOuterHook` implementing both `OuterHook` and
  `DeviceOuterHook`: its `Layout` is the union's (switchable buses and watched buses: the union of
  the snapshots', mapped; controllers, groups, hvdc entries: the largest count, each snapshot in
  its own ledger order -- the per-snapshot tables of § 3.3 index them the same way); each call
  splits the listed slots by snapshot (one partition kernel), translates the gathered rows into
  model p's layout and the controls it writes back into the union's (one kernel each way, index
  maps built at construction), and calls model p on its share. Each snapshot therefore runs
  exactly its own model, by construction (the parity with P separate runs is the test). The
  host backend comes for free through the per-slot `OuterHook` half. Cost: P launches more per
  call -- a few ms per round at P = 24, to be measured; P = 96 may need the native form below.
- **Native form (later, if the composite's launches show):** P sets of device tables translated
  once to union indices, the kernels reading `tables[snapshot_of_slot]`, one set of slot pools.
  `Dev` must then be split into tables and pools (10 kernels, `device_outer_model.cu`).
- **Loads and templates per snapshot.** A row is loaded on the device from a template slot (today:
  the grid's, or its strategy point's first row); here each snapshot has its own template, captured
  from its first row loaded through its host model -- the per-point template mechanism the
  strategies already use. Masked rows load on the device as today (template + masks). The host
  model is only called for templates, rows the device cannot describe, and the end-of-row exports
  (`export_points`, results): those exchanges go through the snapshot's index translation.
- Per snapshot on the device: the grid's taps and shunt susceptances a slot is reset to on load
  (`bc_restore_kernel`, `sc_restore_kernel` and the tables' pi blocks read one grid's values today).
- Outputs as today per row (`RowStatus` incl. `OuterFailed` / `OuterUnstable` / `Unrealistic`,
  `get_outer_results()` with `phase_tap` / `ratio_tap` / `shunt_sections` in grid p's ids).
- The census (`outer_device_census`) runs per snapshot; one unsupported feature in any snapshot
  refuses the whole batch at construction, as today.

### 3.6 Step 3 as built (2026-12-16)

- **No new source type**: `ContingencyBatch` gains a multi-grid constructor (rows snapshot by
  snapshot, masks given) and a `multi_grid::SnapshotSlots` part (`multi_grid/snapshot_slots.cuh`)
  gathering each slot's snapshot Ybus values, Sbus row, slack weights, absent-pair pin flags and
  snapshot index; the N-state starts are its V groups. `MultiGridContingencySession`
  (`multi_grid/multi_grid_session.{hpp,cu}`) builds the P base states, the rows and one driver.
- **Connectivity in each grid's own numbering** (`multi_grid_rows.{hpp,cpp}`): on the union, the
  buses a grid lacks are isolated nodes and every row would fall back to a BFS; on its own graph the
  check is exactly a single-grid session's. Rows then go to the union numbering.
- **The driver's base state is grid 0's values on the UNION ledger** (grid 0's absent pairs pinned):
  the residual / Jacobian fills list the base state's equations, and on grid 0's own ledger a slot of
  another grid had its extra rows (a split bus, a bus turned PQ) left at 0 -- found by the parity test.
- **Feature tables** (`AcPfNrState::adopt_snapshot_features`): the driver base's VoltageControl /
  HVDC droop tables become `[P x n_max]`, padded with inert entries (rows / positions -1); eight
  kernels read `slot_snap[b] * n + e` (`NrIterBuffers::d_slot_snap`, nullptr = one grid), and the
  positions fill_J does not overwrite are zeroed before every fill. Held / holding controllers and
  frozen hvdc lines are refused (outer loops, step 4).
- **Stranded groups**: each grid's ledger gets `reserve_stranded_controller_slots` as in the
  contingency analysis' factory, so a row stranding a group recovers it the same way.
- **One angle reference** (`common_reference`, `multi_grid_bridge.cpp`): lightsim2grid picks the
  slack generator per snapshot. With a participant common to every grid's distributed slack, every
  grid moves its reference there (`move_reference`; grid 0's when it is one): the solution is
  unchanged, but which rows strand the reference is that bus' (as `reference_slack="auto"` on one
  grid; a row compares with its grid's analysis on that reference). With one participant per grid
  and none common (the PtFige day), the MultiSlack augmentation is dropped (exact with one
  participant): each slack bus is a hard slack, lacking its P row and theta column -- an absent
  pair of its grid on the union -- and is that grid's reference in its mask config (an own bus
  whose theta column its grid lacks). Several participants and none common: refused.
- Pinned: every row = its own grid's `ContingencyAnalysisGPU` (status, iterations, masks, V to
  `parity_tol("state")`) on the IEEE 14 series with and without VoltageControl, and both mixed in one
  batch of 12 grids (`tests/python/multi_grid/test_multi_batch.py`).

### 3.7 Step 4 as built (2026-12-16)

- **`MultiGridOuterHook`** (`multi_grid/multi_grid_outer_hook.{hpp,cu}`): one unchanged device model per
  grid (`make_device_outer_model`, resumed from its own solve: `init_from_n_powerflow`), behind the
  `OuterHook` + `DeviceOuterHook` the driver talks to. Union `Layout`: the driver ledger's switchable
  buses (every grid's, sorted), the grids' watched / realistic buses mapped and merged, the largest
  controller / group / hvdc counts. Each batched call downloads its slot list (one small sync),
  splits it by the slot's snapshot (`slot_snap_`, kept by `load_rows` / `move_slots`), and:
  `decide` translates the gathered rows into each model's layout (6 watched-bus blocks through its
  map, its controllers = the union row's first ones, slack_absorbed / unrealistic) and merges
  next / status back; `write_controls` lets each model write in its widths and translates into the
  union's rows (pins through its map, 0 elsewhere; held Q / plan-held / v_set / hvdc padded inert;
  the Sbus-correction and |V|-reset blocks with buses mapped, `-1` padding); `export_points` reuses
  `decide`'s translated rows. A free slot loaded with the base case (row -1) is snapshot 0's, as the
  snapshot slots load it.
- **Driver side**: the VoltageControl hold kernels (`vc_hold_fill_J_kernel`, `vc_hold_rows_kernel`)
  read the slot's snapshot tables (`d_vch_*`, `d_vc_weight` padded by `adopt_snapshot_features`,
  `d_vch_rowpos` concatenated with shifted offsets). The unrealistic-voltage candidates are the
  union's: a candidate a grid lacks sits at 1 pu (absent), one it holds PV at its set-point, both
  inside the band, so no per-snapshot mask is needed.
- **Held controllers** (a standby SVC VoltageMonitoring keeps seated at Q = 0, a regulator
  `set_hold_frozen_regulators` holds): their outputs are a `[P x n_ctrl]` table
  (`AcPfNrState::d_vc_qoff`, 0 for a grid holding none), read by snapshot like the other tables;
  a loaded slot starts from its own grid's row (`ContingencyBatch::gather_by_snapshot`).
- **`NROuterDist_*`** (2026-12-17): the union `Layout::slack_bus` is the driver base state's
  slack participants (every grid's, `slack_participant_buses` on the union, its order); each model
  writes its weights over its own participants and `write_controls` scatters them onto the union's
  (`slackmap_`, 0 on another grid's participant: no share), the gathered `slack_absorbed` goes back
  as is. One angle reference (`common_outer_reference`, `multi_grid_bridge.cpp`): lightsim2grid
  picks the slack generator per snapshot (on the PtFige day of 2024-05-20, 08:00 already holds
  its angle elsewhere than 00:00), so the grids' outer ledgers move (`move_reference`) to the reference most grids
  use, when every grid has it among its slack participants (else the lowest union bus every grid
  has there; none: refused); each grid's model keeps its own ledger -- the solution rotates by a
  constant, the loops decide on magnitudes and angle differences. A row stranding the batch's
  reference is not simulated, as a grid's own analysis on that reference. Distributed- and
  single-slack grids are not mixed (refused). Pinned on `ieee14_dist_series` (participants
  differing between grids, the reference's too; units parked in the middle of rows; one grid
  with another slack generator, moved), cuDSS and own LU. A grid's participants are some of the
  driver's (a participant bus it lacks has no P row there): its weights go over the driver's
  table, 0 on the others (`snap_slack_w_`). PtFige day, 200 contingencies per hour, own LU: every
  row its grid's (statuses, Newton / outer iterations; V 2e-12), 1.6 s end to end vs 2.1 s. Full
  N-1 (252,786 rows): 13.9 s end to end vs 17.4 s, every row its grid's but 8, all in the two
  hours whose slack generator is another one (08:00, 09:00), 4 each: the two trips islanding that
  hour's own slack bus (not simulated by its own analysis, converged in the batch) and the two
  islanding the batch's reference (the reverse) -- the reference move below, nothing else.
  Its `oc_controls` (485 ms vs 48 ms per grid) was a timer artifact: the hook downloaded the
  slot list, which waited for the round's Newton kernels (`residual` 486 ms lower by as much).
  The driver now hands it its host list (`DeviceOuterHook::write_controls`' `h_slots`):
  14 ms, `residual` 1.93 s, compute unchanged (13.1 s).
- **Refused in v1**: the host backend, BranchControl / ShuntControl, grids with different unrealistic-voltage bands (other OLF parameters), gradients.
- **Results** (remedial step 4): `violation_threshold` (the session moves the limits it checks and
  writes each grid's configured one back into the records), `get_max_loading` (one block per
  active row reduces |I| / limit on the device from `d_V_results`, the violation kernel's current
  helper, no flow stored: 0.53 s for the full PtFige day's 253k rows; the single-grid analysis
  still stores every row's flows first and could take it), `ResultRows` on the per-grid getters,
  `get_strategy_ran`. The rows are stored by column (`GridRows`: a day of N-1 is one branch list
  per row, not ten): building the full day's rows went 252 ms -> 3.0 s with step 1's element
  rows, 0.43 s since.
- **Bus moves** (remedial step 5): each grid's strategies get the single-grid union plan
  (`plan_union`: spare buses, union entries); its spare buses are keyed like its other buses
  (`GridUnion.build(..., spares)`: a bus one snapshot splits off and another has connected is ONE
  union bus) and appended to its own inputs before the merge (`extract_multi_grid_inputs`:
  Ybus with explicit zeros, V at the parent's, PQ, `extend_ledger_union`; with the outer loops
  switchable, the model's `set_spare_buses`); merged ledgers list them by id
  (`LedgerData::spare_buses`, pinned in the base solve), a row masks those it leaves empty. A change
  of plan rebuilds the union and the session (`_rebuild`, the options kept: `copy_options_from`).
  Rows carry the moves (`SnapshotRowLists`: empty buses, moved injections, block ends, generator
  moves with the outer loops). Found on the way: the outer hook kept each model's layout from
  construction, while a model re-plans its tables when a row moves a generator -- the hook now
  re-derives it after every `set_snapshot_overrides`.
- **Strategy resume points** (remedial step 3): `MultiGridOuterHook::set_row_resume` splits the
  batch's points by snapshot, each model keeping and resuming its own rows (a point is a row of
  the same grid); `export_points` already passed each model its own rows. On IEEE 14 the warm
  start changes 117 of 325 strategy rows (dist series: 224), 10 % (19 %) fewer Newton iterations;
  pinned in `test_multi_strategies.py` against each grid's own analysis.
- Pinned in `tests/python/multi_grid/test_multi_outer.py`: every row = its grid's own
  `ContingencyAnalysisGPU(outer_loops=True, outer_loops_backend="device")` row (status, Newton
  iterations, the loops' status / outer and Newton counts, V on converged rows), on IEEE 14
  topology variants with tight reactive limits (cuDSS, and own LU whose tail moves rows between
  slots), on the remote-regulator series and on a standby-SVC series (held controllers).

## 4. Known limitations (kept up to date: update with every step)

As of step 4 and the facade (2026-12-16; `init_from_n_powerflow`, the run options, the
contingencies by name and the limit violations the night after; `NROuterDist_*` 2026-12-17). "Refused" = a clear error at construction, never a wrong result.

**Refused, could come on the same structure**

| limitation | where | what it would take |
|---|---|---|
| `outer_loops_backend="host"` | binding | the composite hook's per-slot host methods (load / controls / on_solved / move) split by snapshot as its device methods are |
| BranchControl / ShuntControl (PhaseControl, TransformerVoltageControl, ShuntVoltageControl) | `merge_ledgers`, `adopt_snapshot_features`, the hook | the outer ledgers' merge of their rows / columns, the `bc_*` / `sc_*` tables by snapshot, per-snapshot tap / shunt reset |
| grids with different unrealistic-voltage bands (loaded with other OLF parameters) | the hook | the band per snapshot in `oc_unrealistic_kernel` |
| several slack participants per grid, none common to every grid (plain Newton) | `extract_multi_grid_inputs` | dummy rows so each grid keeps its own reference (proposed, also removes the reference move below) |
| outer-loop and plain grids mixed; distributed and single slack mixed | `merge_ledgers` | probably never needed: one day shares one algorithm |
| gradients (`keep_final_jacobian`), per-row targets | the hook | the adjoint store by snapshot |
| physical checks, `redistribute_slack`, `direct_base_case_factors`, array (tuple) mode, `keep_outer_trace` | not exposed | on demand |
| branch flows on the device | `get_flows(p, rows)` computes the rows asked on the host from their V (rows x union branches for every row: ~40 GB for a full day's N-1) | a device kernel over the rows asked, if the host cost shows |
| limit violations: records on BATCH_UNSUPPORTED rows | not exposed | as `ContingencyAnalysisGPU` |
| chunked scheduling, `handle_disconnected_grid=False` | not exposed by the facade (the session takes them, untested) | a test each against `ContingencyAnalysisGPU` |
| `calibrate_tail_cudss` | refused (`NotImplementedError`) | measure on one grid's `ContingencyAnalysisGPU` (the union system is that size) |
| rows taking out static generators, storage units, SVCs, HVDC lines | `element_rows` (ValueError) | their `MoreTrips` per snapshot, as the loads / generators (2026-12-17: branches at one or both ends, shunts, loads, generators are rows of the session, `set_rows`) |
| a generator trip or move without the outer loops | the row (NOT_SIMULATED, `row_reasons`) | the buses it releases reserved per grid on the union ledger (`add_switchable_vm_buses` on each grid's, merged) and per-row slack weights per snapshot |
| one batch keeps every row's V on the device (rows x union buses x 16 B): a full day's N-1 at P = 96 (~1 M rows of a 7k-bus grid, ~120 GB) does not fit | the session's `d_V_results` | run the day in parts (a few hours per batch), or keep only the rows asked (V per row streamed out, as `get_max_loading` already reduces on the device) |
| reruns with the outer loops build a new driver (one ANALYSIS per `compute()`; without them, same settings and rows reuse it) | the session | as `ContingencyAnalysisSession`, which goes cold there too: the outer hook's repeated runs on one driver, tested |

**Accepted, worth knowing**

- **cuDSS is not run-to-run reproducible on a multi-grid batch** (2026-12-17): the same NROuterDist
  batch gave a row 3 or 4 Newton iterations from one run to the next (it sits at the tolerance where
  "already converged, no step" decides); on own LU 8 runs were identical, and each grid's own
  `ContingencyAnalysisGPU` on cuDSS too. `CUDSS_CONFIG_DETERMINISTIC_MODE` is not set (an option
  to measure first); the NROuterDist parity test runs on own LU.
- **Reference move.** With several participants and one common to every grid (a plain Newton, or
  `NROuterDist_*` grids whose slack generators differ), every grid's angle reference moves to it: a
  row's angles then differ from its own grid's reference by that row's constant (|V| and flows
  unchanged), and a row stranding that bus is not simulated where its grid's own analysis would
  be. Dummy rows (above) would remove it.
- **Bus key** = (voltage level, rank of the bus in it): a split shifts the ranks after it, so the
  union grows (a cost, never a result). A key by smallest busbar section would keep it minimal;
  `GridUnion.build(keys=...)` takes one.
- **Results: V, statuses, iterations, residuals, the loops' results, limit violations**
  (`MultiGridContingencyAnalysisGPU`, per grid in its own numbering; `get_V(p, rows)` downloads only
  those rows; `get_flows(p, rows)` the same rows' branch currents).
- **A modest speed-up on a full N-1 of a 7k-bus grid** (section 7, 1.2x end to end): the tail rounds
  go, the work stays. More where a snapshot fills few batches (2000 rows per hour: 1.4x).

## 5. Steps (tests first: each test file red until its step lands)

| step | what | tests (`tests/python/multi_network/`) |
|---|---|---|
| 0 | **Fixture + keys.** A series of related snapshots from one pypowsybl network (IEEE 14 / 118 and a node-breaker case): loads scaled, a line out, a bus split, a generator off (PV -> PQ), another slack weight. `NetworkUnion` (Python): union buses / branches / injections by key, per-snapshot index maps. | `test_union_keys.py` (no GPU): maps round-trip, P = 1 identity, split / merge / out-of-service cases |
| 1 | **Union ledger** (C++, bound for tests): keyed merge of P ledgers on a common reference, absent rows / columns per snapshot. | `test_union_ledger.py` (no GPU): P = 1 and P identical grids = the grid's own ledger (bit-identical), union pattern ⊇ each snapshot's, refusals |
| 2 | **P base states**: one structure, P value sets; P residual checks (solved grids) or one batch solve (unsolved). | `test_multi_base.py`: each N-state V = lightsim2grid's (solved: bit-identical; unsolved: `solver_atol`) |
| 3 | **Source + session + facade**: `MultiGridBatch` (gathers by snapshot, per-snapshot patches and connectivity, new strides), `BatchPfDriver<MultiGridBatch>`, the session, `MultiGridContingencyAnalysisGPU`. | `test_multi_network_ca.py`: every row vs lightsim2grid's `ContingencyAnalysisCPP` of its own grid (`init_from_n_powerflow=True`, `solver_atol`); vs P separate `ContingencyAnalysisGPU` runs (`parity_tol("state")`, statuses / iterations equal); P = 1 = `ContingencyAnalysisGPU` |
| 4 | **Outer loops on the device** (§ 3.5): the outer ledgers' merge (BranchControl / ShuntControl), P host models resumed from their grids, their device tables translated to union indices, the kernels reading their slot's snapshot tables, a template per snapshot, per-snapshot taps / shunts reset. | `test_multi_network_outer.py`: each row vs lightsim2grid's batch on its own grid (`NROuter_KLU`, `init_from_n_powerflow=True`: statuses, outer / Newton iteration counts, decisions, V to `solver_atol`), on grids with the seven loops; vs P separate `ContingencyAnalysisGPU(outer_loops=True, outer_loops_backend="device")` runs (statuses, iterations, decisions identical, V to `parity_tol("state")`); the template check mode (`GPUSIM2GRID_OUTER_DEVICE_CHECK_TEMPLATE=1`) on every snapshot; P = 1 = `ContingencyAnalysisGPU` |
| 5 | **Results in each grid's numbering**: V (rotated to its reference), flows, `compute_limit_violations` with per-snapshot limits. | `test_multi_network_results.py`: violations as key sets vs lightsim2grid per snapshot |
| 6 | **Measure**: one run of P snapshots vs P `ContingencyAnalysisGPU` runs, product settings (own_lu, `ir_n_steps=1`, constrained order, outer loops on), P = 24 / 96, wall time and occupancy; state the limits of the measurement. | benchmark, not a test |

Each step is a commit (or a few), the suite and pyright stay green.

## 6. Risks and open points

- **Union fill.** Every row pays the union pattern: if a day's snapshots differ by many
  substations, the union J may factor slower than each snapshot's own. Step 5 measures it; if it
  shows, banks of snapshots with similar topology (several unions) are the next step, not one union.
- **Ledger merge** (step 1, done, § 3.2): pinned without a GPU by placing each grid's own J (its N
  state's, lightsim2grid's `get_J_solver`) on the union with its absent identity pairs, J_p (+) I
  inside the union pattern, on IEEE 14 series with splits, outages, remote groups and outer loops.
- **Outer loops, table translation** (step 4): every index in the device tables (and in the host
  model's exchanges: templates, exports) must be translated; one missed index silently runs a row on
  another bus. The comparison with P separate runs, row by row, pins it. The kernels' change from one
  `Dev` to per-snapshot tables touches the 10 kernels of `device_outer_model.cu` (4000 lines): the
  tables part and the slot pools part of `Dev` must be split first.
- Bus key (substation, busbar) to confirm on the pypowsybl loader; the new loader may give better keys.
- Memory: P value sets are small next to the batch (`[P × nnz_Y]`, P = 96 on a 7k-bus grid: a few MB).

## 7. Data for the measurement (step 6)

PtFige, 2024-05-20 (the day whose 07:00 snapshot `docs/outer_loops_on_device.md` measured), one
snapshot every 15 minutes: P = 96 (P = 24: the full hours). Source
`/DIA2/ptfiges/PF_STANWAY/2024/05/20/PtFige-20240520-HHMM-enrichi.arc.xz` (5-minute steps, 288 a
day); copied into the git-ignored `claude_data/multi_grid/ptfige_20240520/` (234 MB). The benchmark
takes the directory as an argument; nothing of it is committed.

**Baseline measured (2026-12-16, GPU 1, RTX PRO 6000 Blackwell):** today's path one snapshot after
the other, `ContingencyAnalysisGPU(outer_loops=True, outer_loops_backend="device", linear_solver="own_lu",
ir_n_steps=1)`, batch 2048, warm start from N, `handle_disconnected_grid`, the full N-1 on every closed
line and transformer of the 24 full hours (`benchmarks/outer_loops.py --all_branches`): 252 786
contingencies, **12.7 s of compute** (50 us each) plus 2.7 s of facade builds; of the compute, 9.0 s
Newton rounds and 0.87 s cold session builds (0.57 s cuDSS analysis); **316 of the 618 rounds are
tail rounds** (the batch emptying at the end of each snapshot) -- what one multi-grid batch removes
23 times out of 24.

**Measured with steps 3-4 (2026-12-16, GPU 1, same settings, `benchmarks/multi_grid.py --all_branches
[--outer_loops]`):** every row identical to its grid's own analysis (statuses, Newton and outer
iteration counts; V within 3e-10 pu plain, 3e-12 pu with the outer loops, every 50th row checked).

| 24 hours, 252 786 rows | one analysis per grid | one multi-grid batch |
|---|---|---|
| plain Newton (NR_KLU): build / compute | 2.6-3.3 s / 7.9-8.0 s, 288 rounds (95 tail) | 1.7 s / 7.5 s, 229 rounds (6 tail) |
| outer loops (device): build / compute | 2.9 s / 12.4-12.6 s, 618 rounds (316 tail) | 1.9 s / 12.8 s, 361 rounds (13 tail) |

The tail rounds go, but the time stays: own LU's tail already shrinks each grid's batch to its live
rows, so those rounds cost little, and the work (refactorize 4.5 s, solve 2.9 s, J fill 0.8 s, the
loops' decisions 0.85 s) is the same row-iterations either way. The composite hook costs ~0.2 s
(`oc_controls` 34 -> 187 ms, `oc_decide` 807 -> 858 ms); `residual` grows 1.45 -> 2.46 s (its timer
waits on queued GPU work: not attributed yet). With every branch of a 7k-bus grid each snapshot
already fills five batches; the batch should pay where a snapshot fills few (a short list per grid,
or smaller grids).

**After the fixes of 2026-12-16/17 (GPU 0, same settings, outer loops):** the `residual` excess was
`translate_controls_kernel` (one thread per slot walking every union entry, ~1 ms a launch, waited
for by the residual pass' D->H): one block per slot now. The base states had a cuDSS context and
ANALYSIS each for nothing: base-case-only states now (build 1.8 -> 0.8 s). Rows unchanged (statuses,
Newton and outer iterations on every row; V within 2.6e-12 pu).

| 24 hours, outer loops (device), own LU | one analysis per grid | one multi-grid batch |
|---|---|---|
| full N-1, 252 786 rows: build / compute / total | 2.9 s / 12.6 s / 15.5 s | 0.8 s + 0.25 s rows / 11.8 s / 12.8 s |
| 2000 rows per hour, 48 000 rows: build / compute / total | 0.8 s / 3.9 s / 4.7 s | 0.8 s + 0.05 s rows / 2.5 s / 3.4 s |
| the same 48 000 rows on cuDSS: compute | 21.9 s | 15.0 s |

**P = 96, every 15 minutes (2026-12-18, GPU 0, same settings, outer loops; `claude_data/multi_grid/bench96.sh`):**
2000 rows per snapshot, 192 000 rows. The 96 grids take 580 s to load and solve on the CPU (not counted).

| 96 snapshots, 2000 rows each | one analysis per grid | one multi-grid batch |
|---|---|---|
| own LU: build / compute / total | 3.1 s / 15.6 s / 18.7 s | 3.6 s + 0.4 s rows / 13.3 s / 17.3 s |
| own LU: rounds (tail) | 1407 (1311) | 296 (13) |
| cuDSS: compute | 84.6 s | 62.2 s |

- own LU: every row identical to its grid's own analysis (status, Newton and outer iterations;
  V within 2.4e-12 pu, every 50th row). cuDSS: same statuses, 278 rows with another Newton
  iteration count and V within 2.8e-5 pu -- consistent with cuDSS' run-to-run differences (§ 4),
  not checked further.
- The gain is smaller than at P = 24 (own LU total 1.08x here, 1.4x there): the build grows with
  P (keys and union numbering 1.1 s, grid inputs and ledger merge 1.2 s: host work per grid,
  serial), and the compute gains 1.17x where it gained 1.56x at P = 24 (69.5 vs 52.7 us per row
  in the batch). Not attributed yet.
- The union stays the size of one grid (7445 buses, dim_J 15 013, vs 7443 / 15 007 at P = 24).
- **The full N-1 of the 96 snapshots does not fit in one batch**: ~1.01 M rows, and the device
  keeps every row's V (rows x union buses x 16 B, ~120 GB on a 96 GB GPU). See § 4.
