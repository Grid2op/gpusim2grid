API reference
=============

The high-level Python wrappers are the recommended entry points. The low-level
CUDA bindings (``gpusim2grid._gpusim2grid``) are documented at the bottom and are
only fully rendered when the docs are built on a machine where the compiled
extension is importable.

GPU facades
-----------

These are the top-level entry points exported from the ``gpusim2grid`` package,
and each is the *single* entry point for its workload: their ``grid`` argument
accepts either a solved lightsim2grid grid (seeding the GPU batch from the CPU
base case, zero-copy via the C++ bridge where available) or an explicit
``(Ybus, Vinit, Sbus, slack_ids, slack_weights, pv, pq)`` array tuple for
callers without a lightsim2grid grid.

.. autoclass:: gpusim2grid.ContingencyAnalysisGPU
   :members:

.. autoclass:: gpusim2grid.InjectionSweepGPU
   :members:

.. autoclass:: gpusim2grid.ScenarioSweepGPU
   :members:

.. autoclass:: gpusim2grid.MultiGridContingencyAnalysisGPU
   :members:

.. autoclass:: gpusim2grid.AcPfGPU
   :members:

.. autofunction:: gpusim2grid.optimize_reference_slack

.. autofunction:: gpusim2grid.outer_device_census

Contingency x action screening
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A remedial action is a :class:`gpusim2grid.actions.Action`: per element, the global bus it goes
to in lightsim2grid's own ``change_bus_*`` convention (local bus ``k`` of substation ``s`` is
``s + (k - 1) * n_sub``), ``-1`` for disconnected (on one end of a branch: that end only, the
branch stays energized from the other), and transformer values. ``ContingencyAnalysisGPU``
runs **strategies** -- a contingency followed by actions, its row the contingency's
disconnections plus its actions' -- in the same ``compute()`` as its contingencies. The
security-analysis parameters are constructor arguments: ``strategy_condition`` (pypowsybl's
condition, a :class:`gpusim2grid.StrategyCondition`: ``TRUE`` or ``ANY_VIOLATION``), ``strategy_warm_start`` (default True) and
``violation_threshold``. A contingency releases its strategies into the batch as soon as it
finishes, the condition checked on the device, each strategy starting from its own
contingency's converged state; the schedule is then continuous (``scheduling=None`` picks it).

.. code-block:: python

    from gpusim2grid import ContingencyAnalysisGPU, StrategyCondition
    from gpusim2grid.actions import Action

    ca = ContingencyAnalysisGPU(
        grid,
        linear_solver="own_lu",
        compute_limit_violations=True,
        violation_threshold=0.95,             # limits at 95 % (lightsim2grid's knob)
        strategy_condition=StrategyCondition.ANY_VIOLATION,   # its strategies run if it violates
    )   # each strategy resumes from its own contingency (strategy_warm_start, the default)
    ca.add_contingencies_by_branch_id([[3], [7], [12]])
    ca.set_actions([
        Action(line_bus1={5: -1}, line_bus2={5: -1}),  # open line 5
        Action(load_bus={2: -1}),                      # shed load 2
    ])
    ca.add_strategies([(c, [a]) for c in range(3) for a in range(2)])   # or two index arrays
    ca.compute()
    rho, branch = ca.get_max_loading()   # per row (contingencies, then strategies): max |I| / limit
    ran = ca.get_strategy_ran()          # which strategies were solved

Every per-row result (voltages, residuals, ``get_max_loading``, violations, ``get_row_status``,
``get_row_iterations``, ``get_outer_results``, flows) has one entry per row: the contingencies,
then the strategies (NaN / ``NOT_SIMULATED`` / ``None`` for a strategy that did not run). The
violation queries take a :class:`gpusim2grid.ResultRows` to cover only some rows, e.g. the N-1
results: ``ca.get_violation_counts(ResultRows.CONTINGENCIES)`` (only those records are built).

What an action can do:

- **disconnect** elements, one end of a branch or both;
- **change a transformer's values** (``trafo_ratio`` / ``trafo_shift_deg``): per-row Ybus values,
  the transformer's flows and current violations with the row's admittance;
- **move elements between the buses of a substation** (bus splits and merges): the batch keeps
  spare buses (the empty busbars the moves use) and one union sparsity pattern for the whole
  run, built once from every registered strategy; a moved branch's flows and current checks
  use its new buses. A voltage-regulating generator moved to another bus holds that bus PV at
  its set-point (its former bus turns PQ when nothing else regulates it); one of a
  voltage-control group leaves its group on that row. Moving the closed end of a half-open
  branch moves its admittance, Kron-reduced onto that end, and the open end stays open;
- **close a line or a transformer** the base case holds open, at both ends or at one: name the
  bus of each open end, ``Action(line_bus1={5: b1}, line_bus2={5: b2})`` (an end not named keeps
  its state: a line open at both ends with one end named is energized from that end only);
- with ``outer_loops=True``, all of the above: the loops see each row's buses and machines
  (a moved generator's reactive limits on its new bus).

An element end the strategy's contingency trips stays out whatever its actions do with it
(the contingency's breakers stay open, as in OpenLoadFlow's security analysis); the rest of
the actions apply.

Each strategy starts from its own contingency's converged state (``strategy_warm_start``,
default True; False: from the base case), in the same run: its voltages and, with the outer loops, where its loops ended -- the targets
DistributedSlack moved, the buses ReactiveLimits froze, the SVCs switched on, hvdc regimes,
taps, sections, parked units -- as a solve on the grid with the contingency applied resuming
from it (lightsim2grid's batch row with ``init_from_n_powerflow``); DistributedSlack shares
only what the actions lose beyond the contingency. A contingency that did not converge leaves
its strategies the base start.

Not supported (the row is reported in ``get_batch_unsupported_reasons()`` with NaN results,
never raised for the batch): reconnecting a load, a generator, a shunt or a storage unit
disconnected in the base case, closing a branch onto a substation with no bus in the solved grid
or, with the outer loops, a transformer whose tap changer regulates, moving a storage unit, the slack generator, a generator taking part in the slack or one regulating a
remote bus (as lightsim2grid's ScenarioSweep), two actions of one strategy setting different
buses or values on one element. The full example is ``examples/contingency_x_actions.py``;
the design and its status are in ``docs/dev_notes/topology_actions_plan.md``.

.. autoclass:: gpusim2grid.StrategyCondition
   :members:
   :undoc-members:

.. autoclass:: gpusim2grid.ResultRows
   :members:
   :undoc-members:

.. automodule:: gpusim2grid.actions
   :members: Action, substation_elements

Several snapshots in one batch
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``MultiGridContingencyAnalysisGPU`` runs the contingency analyses of P solved grids -- the
snapshots of one network, e.g. a day's -- in one GPU batch. The grids share one Jacobian pattern
(the union of theirs: one cuDSS analysis / own-LU plan for every snapshot) and the batch's slots,
so the rows of every snapshot fill the same batch and its tail is paid once instead of P times;
each grid keeps its own data. **Every row is its own grid's** ``ContingencyAnalysisGPU`` **row**:
the same status and Newton iterations, the same V to rounding (``reference_slack="grid"`` on
the single-grid side, ``scheduling="continuous"``, ``handle_disconnected_grid=True``: the
settings the batch runs with). Results come back per grid, in that grid's own numbering.

.. code-block:: python

    from gpusim2grid import MultiGridContingencyAnalysisGPU

    mg = MultiGridContingencyAnalysisGPU(grids, batch_size=2048, linear_solver="own_lu",
                                         outer_loops=True, ir_n_steps=1)   # loops on the device
    mg.add_all_n1_contingencies()            # or one list per grid, or the same list by name
    mg.compute()
    V = mg.get_V(p)                          # grid p's rows, its own solver buses
    status = mg.get_row_status(p)
    records = mg.get_violations(p)           # with compute_limit_violations=True

The contingencies are given per grid (:meth:`~gpusim2grid.MultiGridContingencyAnalysisGPU.add_contingencies_by_branch_id`,
each grid's own ids), as one list for every grid by branch name
(:meth:`~gpusim2grid.MultiGridContingencyAnalysisGPU.add_contingencies_by_name`, row ``k`` of every grid
is contingency ``k``: ``get_V_across(k)``) or as each grid's N-1. Remedial actions and strategies
work as on ``ContingencyAnalysisGPU``, one list per grid. With ``outer_loops=True`` the loops run
on the device (``outer_loops_backend="device"``), every row resuming from where its grid's own
solve left them.

What it does not take yet, refused at construction rather than solved differently: the host
outer-loop backend, the tap-changer and shunt outer loops (PhaseControl,
TransformerVoltageControl, ShuntVoltageControl), gradients, the physical checks,
``redistribute_slack``, array (tuple) grids; rows tripping static generators, storage units,
SVCs or HVDC lines. The full list, with what each would take, is § 4 of
``docs/dev_notes/multi_network_plan.md``. The example is ``examples/multi_grid_day.py``.

Batch scheduling
~~~~~~~~~~~~~~~~

The three batch facades (``ContingencyAnalysisGPU``, ``InjectionSweepGPU``,
``ScenarioSweepGPU``) take ``scheduling="chunked"`` (the default) or
``"continuous"``, a mutable setting like ``nb_iter``:

- **chunked**: the rows go through the GPU in ``ceil(n_rows / batch_size)``
  chunks, and every row runs exactly ``nb_iter`` Newton iterations. ``nb_iter``
  must cover the hardest row, and the others pay for it.
- **continuous**: ``batch_size`` slots. Every ``nb_iter_per_round``
  iterations (default 1: a check is cheap next to a refactorization) each
  row is checked, and one that converged
  (``||F||inf < tol``), diverged or used its ``nb_iter`` budget leaves at
  once -- its voltages, residual and violation records written -- and its slot
  is refilled from the queue. A row pays the iterations it needs; it runs a
  multiple of ``nb_iter_per_round``, at least one round.

``tol`` (default 1e-8, 1e-3 in an FP32 build) is per unit, like
``last_residuals()``; lightsim2grid takes its ``tol`` in MVA
(``||F||inf < tol / sn_mva``). Both schedules report each row's outcome:
``get_row_status()`` (:class:`gpusim2grid.RowStatus`: ``CONVERGED``,
``MAX_ITER``, ``DIVERGED``, ``NOT_SIMULATED``) and ``get_row_iterations()``.
The run's ``timings`` add ``n_rounds``, ``occupancy`` (useful row-iterations /
slots x iterations run) and ``t_schedule`` (the scheduler's host work).

The continuous schedule refuses the ``'direct_iter0_only'`` and
``'direct_refactor_every_n'`` strategies and cuDSS's non-uniform batch modes,
and a ``ScenarioSweepGPU`` in that mode rebuilds its batch driver on every
``compute()``. With ``reactive_limits_outer_loop`` the second pass runs with
the analysis' scheduling, and no row is ``LEFT_OUT``. The batched adjoint
(``BatchPowerFlow``) works in both schedules; in the continuous one it keeps no
Jacobian from the forward and rebuilds them in the backward (see below).

.. code-block:: python

    ca = ContingencyAnalysisGPU(grid, nb_iter=8, scheduling="continuous",
                                nb_iter_per_round=1)
    ca.add_contingencies_by_branch_id([[i] for i in range(n_branches)])
    ca.compute()
    ca.get_row_status()        # RowStatus per contingency
    ca.get_row_iterations()    # Newton iterations each one ran
    ca.timings.occupancy

.. autoclass:: gpusim2grid.RowStatus
   :members:

.. _outer-loops:

Run options
~~~~~~~~~~~

The linear solver's options are arguments: ``linear_solver_options=OwnLuOptions(...)`` (or a
dict) on the batch facades and ``BatchPowerFlow.from_lsgrid``, mutable as an attribute, read at
every run. A field left None falls back to the process default, then to its ``GPUSIM2GRID_*``
variable, then to the built-in default (``docs/environment_variables.md`` maps the variables
to the fields). ``effective_options()`` reports, for the last run, each option's value, its
origin (``argument`` / ``process_default`` / ``env_var`` / ``default``: who set it), what the
solver actually applied, and warnings for unknown or ineffective ``GPUSIM2GRID_*`` variables;
the same rows are in that run's ``timings.to_dict()["options"]``.

.. code-block:: python

    import gpusim2grid
    from gpusim2grid import ContingencyAnalysisGPU, OwnLuOptions

    ca = ContingencyAnalysisGPU(grid, batch_size=4096, linear_solver="own_lu",
                                linear_solver_options=OwnLuOptions(top=True, low_rank=True))
    ca.compute()
    print(ca.effective_options())        # e.g. "own_lu.low_rank  True  argument  True  8211 of ..."

    # for every facade of the process (arguments still win), or for one block only
    gpusim2grid.set_default_options(linear_solver="own_lu", linear_solver_options={"top": True})
    with gpusim2grid.options(async_timers=True):
        ca.compute()

.. autoclass:: gpusim2grid.OwnLuOptions

The continuous tail (``scheduling='continuous'``: once the queue is empty, the batch shrinks
to the live rows) has one setting per linear solver, since what the linear solve can take
decides the slot counts: ``cudss_tail=CudssTailOptions(...)`` (whole groups of ``group_size``
slots on a second cuDSS handle; by default groups of 15 once half the batch is free) and
``own_lu_tail=OwnLuTailOptions(...)`` (any count: ``S - f``, ``S - f - k``, ... then 1; by
default from the first free slot, one slot at a time). Both are kept, the run's solver picks
its own; ``None`` or a field left None is the default, a process default is taken too.
``calibrate_tail_cudss()`` measures a cuDSS ``nb_groups`` for a grid on a GPU (never done by a
run). ``effective_options()`` says whether the tail started, on how many slots, or why not.

.. code-block:: python

    ca = ContingencyAnalysisGPU(grid, scheduling="continuous",
                                cudss_tail={"nb_groups": 4},          # 4 groups of 15
                                own_lu_tail={"decrease_step_size": 8})
    ca.cudss_tail.group_size = 10                                     # next run

.. autoclass:: gpusim2grid.CudssTailOptions

.. autoclass:: gpusim2grid.OwnLuTailOptions

.. autoclass:: gpusim2grid.OptionsReport
   :members: to_list, from_timings

.. autofunction:: gpusim2grid.set_default_options

.. autofunction:: gpusim2grid.options

.. autofunction:: gpusim2grid.get_default_options

.. autofunction:: gpusim2grid.reset_default_options

What a run measured about itself is data too: ``diagnostic_data()`` on the same objects (and
``timings.diagnostics`` / ``timings.to_dict()["diagnostics"]``) gives the batch solvers' launch
structure and the own LU top's low-rank counts on every run. What costs something is asked for
with ``diagnostics=Diagnostics(...)`` (or a dict; mutable, a process default too): the pivot
counts, the wall times of the outer-loop models' parts and of the low-rank phases, the
low-rank residual check, a dump of the Jacobians. Nothing is printed.

.. code-block:: python

    ca = ContingencyAnalysisGPU(grid, batch_size=4096, outer_loops=True, diagnostics={"profile": True})
    ca.compute()
    d = ca.diagnostic_data()
    print(d)                                         # one table per source
    d["outer/host", "check ReactiveLimits"]          # ms over the run
    d.to_dict()                                      # {source: {name: value}}

.. autoclass:: gpusim2grid.Diagnostics

.. autoclass:: gpusim2grid.DiagnosticsReport
   :members: get, select, sources, to_dict, to_list, from_timings

Outer loops
~~~~~~~~~~~

With ``outer_loops=True`` the three batch facades run the grid's own outer
loops on every row -- lightsim2grid's ``NROuter_*`` algorithm and its loops:
OpenLoadFlow's defaults (``DistributedSlack``, ``AcHvdcAcEmulationLimits``,
``VoltageMonitoring``, ``ReactiveLimits``) and ``PhaseControl``,
``TransformerVoltageControl``, ``ShuntVoltageControl``, with their parameters
and the driver's (``max_outer_iterations``, the robust mode, the realistic
voltage band). The grid must have been solved with that algorithm; with an
``NROuterDist_*`` one, the inner Newton shares the slack itself and
``DistributedSlack`` only parks the units that sharing pushes past a limit.
Pass ``ir_n_steps=1``: without cuDSS's iterative refinement a hard inner solve
can diverge where lightsim2grid's KLU converges. Each row's inner
Newton solves run on the GPU (the continuous schedule; ``nb_iter`` is the budget
of each), its loops decide on the host after each one, and a row they change is
re-solved in place from its voltages. With ``init_from_n_powerflow=True`` (the
default) every row resumes from where the grid's own solve left its loops (its
voltages, its frozen buses, its switched-on SVCs, its hvdc regimes), as
lightsim2grid's batches with ``init_from_n_powerflow`` do.

``get_row_status()`` then also reports ``OUTER_FAILED`` (a loop failed, e.g. a
slack mismatch it could not share), ``OUTER_UNSTABLE`` (``max_outer_iterations``
reached) and ``UNREALISTIC``, and ``get_outer_results()`` gives lightsim2grid's
per-row ``OuterRowResult`` (``keep_outer_trace=True`` keeps the decision trace).
A row's islanded buses (``handle_disconnected_grid``), its element trips
(generators, static generators, storage units, SVCs, HVDC lines) and its
``set_gen_v`` set-points are seen by its loops as lightsim2grid's batches show
them. With ``redistribute_slack``, the ``DistributedSlack`` loop shares what a
row loses before its first solve. Gradients go through
:class:`~gpusim2grid.differentiable.BatchPowerFlow` (``outer_loops=True``):
the adjoint of each row's last inner solve, its loops' decisions held. Not
supported yet: ``compute_physical_violations``, ``reactive_limits_outer_loop``,
explicit-array (tuple) mode.

.. code-block:: python

    grid.change_algorithm("NROuter_KLU")
    grid.ac_pf(V0, 30, 1e-8)
    ca = ContingencyAnalysisGPU(grid, outer_loops=True, nb_iter=30)
    ca.add_contingencies_by_branch_id([[i] for i in range(n_branches)])
    ca.compute()
    ca.get_outer_results()[0].nb_outer_iterations

.. warning::

   Use an FP64 build with ``outer_loops=True``. The loops decide on the state
   each inner solve converges to, and match lightsim2grid's decisions only if
   those solves stop where its double-precision Newton does: an FP32 build
   cannot reach lightsim2grid's tolerances (at ``1e-6`` MVA the rows of an
   ieee118 contingency analysis all end ``MAX_ITER``), and with a looser
   ``tol`` its loops may decide differently.

Element trips
~~~~~~~~~~~~~

Besides branches, a contingency (``ContingencyAnalysisGPU.add_contingencies``,
lightsim2grid's ten lists) or a scenario-sweep row
(``set_contingency_shunts`` / ``_loads`` / ``_gens`` / ``_sgens`` /
``_storages`` / ``_svcs`` / ``_hvdcs``) can trip shunts, loads, generators,
static generators, storage units, SVCs and HVDC lines, as lightsim2grid's
batches do. An injection leaves the row's Sbus and a susceptance its
admittance matrix; a generator or a storage unit leaves the distributed slack;
a bus turns PQ when the row takes out every machine regulating it; a
controller of a voltage-control group leaves its group, the regulated bus
going free when nobody is left; an HVDC line in AC emulation carries no flow.
A row the batch cannot solve yet is not an error for the batch: it comes back
``NaN`` with a ``BATCH_UNSUPPORTED`` violation and status ``NOT_SIMULATED``,
its reason in ``get_batch_unsupported_reasons()`` (the facades' docstrings list
those cases).

Contingency analysis
--------------------

.. automodule:: gpusim2grid.contingency_analysis
   :members:
   :undoc-members:

Limit violations
~~~~~~~~~~~~~~~~~

:class:`~gpusim2grid.ContingencyAnalysisGPU` supports an opt-in
``compute_limit_violations`` check (in both grid and explicit-array
construction modes), mirroring lightsim2grid's
``ContingencyAnalysis.compute_limit_violations`` flag: every contingency is
checked against per-bus voltage limits (kV) and per-side branch thermal
current limits (kA), configured on the grid via lightsim2grid's
``set_bus_voltage_limits`` / ``set_line_current_limit_side1/2`` /
``set_trafo_current_limit_side1/2``.

Unlike a host-side pass over the fully materialized batch results, the check
runs **fused into each chunk of the GPU solve** — one thread per contingency,
reading the chunk-local voltages that are already resident on device — and
writes only a small, bounded ``(n_contingencies, violation_capacity)`` record
buffer. The full dense ``V_results`` / ``or_amps`` / ``ex_amps`` arrays are
never required just to compute violations, which keeps both device memory use
and the eventual host transfer independent of grid/batch size — the point of
running this on GPU in the first place. A contingency that fails to converge
(``residual > violation_tol``) is folded into the same per-contingency list as
a ``GRID``/``DIVERGENCE`` entry instead of needing a separate convergence
check; one the pre-check dropped before it was ever solved gets a ``GRID``/
``NOT_SIMULATED`` entry instead.

A value is reported only when it is past its limit by more than a relative
margin, ``violation_rel_tol`` (default ``1e-9``, lightsim2grid's name and
rule): ``CURRENT`` when ``ka > limit * (1 + tol)``, ``HIGH_VOLTAGE`` when
``v > vmax * (1 + tol)``, ``LOW_VOLTAGE`` when ``v < vmin * (1 - tol)``. A bus
a regulator holds exactly at its ``vmax`` comes out of the solve a few ulps on
either side of it; without the margin the last bit of rounding would decide
whether it is reported, and the GPU and lightsim2grid would disagree. Set it
to ``0`` for the bare strict comparisons (an FP32 build cannot resolve
``1e-9``; use about ``1e-6`` there):

.. code-block:: python

    ca = ContingencyAnalysisGPU(grid, compute_limit_violations=True)
    ca.violation_rel_tol = 1e-6       # takes effect on the next compute()

Per contingency, branch current is checked **before** bus voltage (thermal
violations are generally a first-order operational concern, voltage a
second-order one), so :meth:`~gpusim2grid.ContingencyAnalysisGPU.get_violations`
reports ``CURRENT`` entries ahead of ``LOW_VOLTAGE`` / ``HIGH_VOLTAGE`` ones
for the same contingency. Since the per-violation *records* are capped at
``violation_capacity``,
:meth:`~gpusim2grid.ContingencyAnalysisGPU.get_violation_counts` additionally
reports the **true, uncapped** count of each of the three types
(``low_voltage`` / ``high_voltage`` / ``current``) per contingency — these
totals keep counting past the cap, so they stay accurate even when
:meth:`~gpusim2grid.ContingencyAnalysisGPU.get_violations_truncated` is
``True`` for a contingency.

See :meth:`~gpusim2grid.ContingencyAnalysisGPU.get_violations`,
:meth:`~gpusim2grid.ContingencyAnalysisGPU.get_violation_counts`,
:meth:`~gpusim2grid.ContingencyAnalysisGPU.converged`, and the pre-contingency
("n" case, computed on the CPU since it is a single voltage vector, not a
batch) :meth:`~gpusim2grid.ContingencyAnalysisGPU.get_violations_n` /
:meth:`~gpusim2grid.ContingencyAnalysisGPU.converged_n`. Example:
:doc:`examples` ("N-1 screen with limit violations").

.. autoclass:: gpusim2grid.contingency_analysis.ViolationElementType
   :members:

.. autoclass:: gpusim2grid.contingency_analysis.LimitViolationType
   :members:

.. autoclass:: gpusim2grid.contingency_analysis.LimitViolation
   :members:

.. autoclass:: gpusim2grid.contingency_analysis.ViolationCategory
   :members:

Physical checks (outer-loop detection)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A further opt-in, post-solve check, ``compute_physical_violations``, is
available on **all three** batch facades (:class:`~gpusim2grid.ContingencyAnalysisGPU`,
:class:`~gpusim2grid.ScenarioSweepGPU`, :class:`~gpusim2grid.InjectionSweepGPU`),
with lightsim2grid's names and contract. Unlike the operational limits above,
its records say that the converged solution is **not a state the grid can
reach at all** — the control it assumes cannot be held by the equipment: every
entry of :meth:`~gpusim2grid.ContingencyAnalysisGPU.get_physical_violations`
has ``category ==`` :attr:`~gpusim2grid.contingency_analysis.ViolationCategory.PHYSICAL`,
or :attr:`~gpusim2grid.contingency_analysis.ViolationCategory.CONTROL` for a release
(a control an outer loop would put back: a frozen machine, an idle standby SVC, a
saturated hvdc droop).
One flag for the whole category, so the next physical limit needs no new one.
Each check is the first pass of a PowSyBl OpenLoadFlow *outer loop*, as a
detection: nothing is switched or re-solved, the row is only reported. They
run fused into each chunk on the device like the operational check, write a
bounded per-row record buffer, and keep their records apart from
``get_violations()``. A row that was never simulated or did not converge has
an **empty** entry (no sentinel), exactly as lightsim2grid reports it.

Today the category holds five checks:

- **Per-bus reactive capability** (lightsim2grid's own): for every bus whose
  voltage is held by a machine (a voltage-regulating generator, an HVDC
  converter station, a voltage-mode SVC), the reactive power those machines
  had to produce is compared with the **sum** of what they own — ``LOW_Q`` /
  ``HIGH_Q`` on the ``BUS``, ``value`` / ``limit`` in MVAr. Per bus, not per
  machine: the split between machines of one bus is a convention, what the
  bus as a whole can produce is not. The routing (which machine holds which
  bus) is built by lightsim2grid itself off the grid, so in grid mode nothing
  else is needed; in explicit-array mode hand it in with
  :meth:`~gpusim2grid.ContingencyAnalysisGPU.set_bus_q_capability`. Note that
  ``element_id`` is the *solver* bus id, like every other gpusim2grid record.
- **PQ → PV release** (lightsim2grid's ``GenPvReleaseCheck``): a generator an
  outer loop left pinned at a reactive limit (flagged with lightsim2grid's
  ``LSGrid.set_gen_can_be_pv``, ``init_from_pypowsybl``'s ``can_be_pv``) whose
  regulated bus is still below (at its minimum Q) or above (at its maximum Q)
  the target it would hold would regulate again —
  ``LOW_VOLTAGE_AT_MIN_Q`` / ``HIGH_VOLTAGE_AT_MAX_Q`` on the ``GENERATOR``,
  ``value`` the regulated voltage and ``limit`` the target, in kV. The same
  for an SVC or a VSC station frozen at a reactive limit
  (``LSGrid.set_svc_can_be_pv``), reported on its own element. In
  explicit-array mode, hand the candidates in with
  :meth:`~gpusim2grid.ContingencyAnalysisGPU.set_gen_pv_release_capability`.
- **SVC standby automaton** (lightsim2grid's ``SvcStandbyCheck``,
  OpenLoadFlow's ``MonitoringVoltageOuterLoop``): an idle SVC flagged as
  carrying a standby automaton (``LSGrid.set_svc_standby``) whose regulated
  bus left the automaton's thresholds would be switched to voltage control —
  ``LOW_VOLTAGE_SVC_STANDBY`` / ``HIGH_VOLTAGE_SVC_STANDBY`` on the ``SVC``,
  ``value`` / ``limit`` in kV.
- **HVDC droop ("AC emulation") P saturation** (OpenLoadFlow's
  ``HvdcAcEmulationLimits``): a droop line in linear regime whose angle-driven
  flow leaves the AC bus above ``pmax`` in the direction it flows —
  ``HVDC_P_SATURATION`` on the ``HVDC`` element, ``side`` 1 (would saturate
  1→2) or 2 (2→1), ``value`` / ``limit`` in MW. A line already saturated is
  pinned at ``pmax`` by construction and is not checked.

- **Active power of the distributed slack** (lightsim2grid's ``GenPCheck``,
  OpenLoadFlow's ``DistributedSlack`` outer loop): the slack is solved inside
  the Jacobian by participation factors that know nothing about limits, so a
  participating generator's or storage unit's converged active power (its
  target plus its share of the imbalance) can leave ``[min_p_mw, max_p_mw]`` —
  ``LOW_P`` / ``HIGH_P`` on the ``GENERATOR`` or ``STORAGE``, ``value`` /
  ``limit`` in MW (generator convention for both families). Generators and
  storage units are checked together, since a machine's share is a fraction of
  its whole bus' participation. In explicit-array mode, hand the limits in with
  :meth:`~gpusim2grid.ContingencyAnalysisGPU.set_gen_p_capability` (unset:
  nothing is checked).

``physical_violation_tol_mva`` (1e-4 by default) is the slack on every
MVAr / MW comparison, ``physical_violation_tol_vm_pu`` on the voltage ones
(the release and standby checks).

.. code-block:: python

    ca = ContingencyAnalysisGPU(grid, compute_physical_violations=True)
    ca.add_contingencies_by_branch_id([[12], [40]])
    ca.compute()
    ca.get_physical_violations()      # list[list[LimitViolation]], one per contingency
    ca.get_physical_violations_n()    # the base ("n") case
    [v for v in ca.get_physical_violations()[0]
     if v.element_type == ViolationElementType.HVDC]   # the hvdc part alone

Injection sweep
---------------

.. automodule:: gpusim2grid.injection_sweep
   :members:
   :undoc-members:

Scenario sweep
--------------

Row-aligned combination of contingency analysis and injection sweep: row
``i``'s (P, Q) profile (:meth:`~gpusim2grid.ScenarioSweepGPU.set_injections` /
:meth:`~gpusim2grid.ScenarioSweepGPU.set_injections_from_elements`) is solved
together with row ``i``'s own set of tripped branches
(:meth:`~gpusim2grid.ScenarioSweepGPU.set_topology`), independently of every
other row. Mirrors lightsim2grid's own ``ScenarioSweep``. Deliberately a
separate class from :class:`~gpusim2grid.InjectionSweepGPU` /
:class:`~gpusim2grid.ContingencyAnalysisGPU` rather than an extension of
either, since the usage pattern (one topology + injection pair per row)
differs from both of theirs (a shared base case with a distinct scenario
set). ``set_topology`` is optional — a row never covered defaults to "no
branches tripped", so :class:`~gpusim2grid.ScenarioSweepGPU` also works as a
plain injection sweep.

Quick start:

.. code-block:: python

    import numpy as np
    from gpusim2grid import ScenarioSweepGPU

    # grid is a solved lightsim2grid grid (grid.ac_pf(...) already called).
    sweep = ScenarioSweepGPU(grid, nb_iter=10)

    # Per-element injections, mirroring lightsim2grid's own TimeSeries API:
    # one row per scenario, one column per load / generator.
    sweep.set_injections_from_elements(load_p, load_q, gen_p)

    # One branch-id list per scenario (lines-then-trafos), row-aligned with
    # the injections above. An empty list means "nothing tripped this row".
    sweep.set_topology([[], [3], [], [3, 40]])

    V_batch = sweep.compute()   # DLPack (n_scenarios, n_bus)
    residuals = sweep.last_residuals()
    disconnected = sweep.get_disconnected()   # which rows were skipped (NaN)

``handle_disconnected_grid`` and ``compute_limit_violations`` are supported
identically to :class:`~gpusim2grid.ContingencyAnalysisGPU` — see the
"Limit violations" section above for the full semantics
(:class:`~gpusim2grid.contingency_analysis.ViolationElementType` /
:class:`~gpusim2grid.contingency_analysis.LimitViolationType` /
:class:`~gpusim2grid.contingency_analysis.LimitViolation` are reused as-is,
not redefined here) and :doc:`examples`
("Largest-component solve of a split grid" / "N-1 screen with limit
violations") for the equivalent ``ContingencyAnalysisGPU`` walkthroughs — the
only difference on :class:`~gpusim2grid.ScenarioSweepGPU` is that each row
also carries its own injection.

.. _scenario-sweep-reuse:

What ``compute()`` reuses across calls
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The GPU batch driver built by the first ``compute()`` is kept alive by the
sweep and reused by later calls. Each ``compute()`` compares the current
settings with the ones the live driver was built with and takes one of three
paths:

* **cold** — no driver yet, or something the driver's shape depends on
  changed: the number of rows, ``batch_size``, ``strategy``,
  ``refactor_period``, a cuDSS choice (``reordering_alg`` /
  ``matching_alg`` / ``pivot_epsilon_alg``), the step-scaling knobs,
  ``handle_disconnected_grid``, ``fixed_batch_capacity``, or the base state
  (``set_contingency_gens`` reserving a different set of buses);
* **warm** — same shape, but ``set_topology`` or ``set_contingency_gens`` was
  called since the last ``compute()``;
* **hot** — same shape and topology; only ``set_injections`` /
  ``set_injections_from_elements`` / ``set_gen_v`` were called (or nothing).

``nb_iter`` is applied to the live driver and never forces a rebuild.

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - Phase
     - cold
     - warm
     - hot
   * - Host: per-unit Sbus build from the MW / MVAr matrices (numpy path
       only; the device path, ``set_injections_dlpack``, skips it)
     - yes, if injections changed
     - yes, if injections changed
     - yes, if injections changed
   * - Host: topology preprocessing — Ybus patch triplets → CSR positions,
       connectivity / masking, flat patch arrays, tripped-branch table,
       per-row PV pins and slack weights (``ScenarioSweepBatch``)
     - yes
     - yes
     - no
   * - Device: allocation of the chunk buffers (V, Ybus values, J values, F,
       dx, Ibus), block-diagonal CSR structure, cuSPARSE SpMV descriptor
     - yes
     - no
     - no
   * - cuDSS context creation + ANALYSIS (symbolic factorization)
     - yes
     - no
     - no
   * - H→D upload of the patch / mask / tripped-branch arrays
     - yes
     - yes
     - no
   * - Sbus rows: one H→D copy (numpy) or D→D copy (torch) into the
       original-order buffer, then a device gather into batch order
     - yes
     - yes
     - yes
   * - ``gen_v`` rows (same copy + gather, Vm-fixed columns only)
     - yes, if set
     - yes, if set
     - only if it changed
   * - Per chunk: tile V and Ybus, apply the row's Ybus patches, reseed
       ``gen_v``, slice Sbus
     - yes
     - yes
     - yes
   * - Newton-Raphson iterations: SpMV, fill F, fill J
     - yes
     - yes
     - yes
   * - cuDSS first FACTORIZATION (iteration 0 of the first chunk)
     - yes
     - no
     - no
   * - cuDSS REFACTORIZATION (every other iteration, per the strategy)
     - yes
     - yes
     - yes
   * - cuDSS SOLVE, voltage update, residuals, result store
     - yes
     - yes
     - yes
   * - Limits (``compute_limit_violations``): branch admittance upload /
       per-row sentinel reset
     - yes / yes
     - no / yes
     - no / yes
   * - Reported one-time timings (``t_analysis_ms``, ``t_alloc_ms``,
       ``t_context_init_ms``; ``t_preprocess_ms``, ``t_source_init_ms``)
     - measured
     - 0 ; measured
     - 0 ; 0
   * - Counters bumped
     - ``driver_build_counter``, ``source_build_counter``
     - ``source_build_counter``
     - —

The result buffer behind ``v_results_dlpack()`` is overwritten in place by a
warm or hot call and freed (reallocated) by a cold one — clone the tensor for
a snapshot either way. With ``scheduling="continuous"`` every call is cold.

For the differentiable layer (:class:`~gpusim2grid.differentiable.BatchPowerFlow`)
the same table applies to its forward, with one addition when gradients are
requested: the batched Jacobian is refilled at the converged voltages after
the iterations (one extra ``fill J``, on every path; chunked schedule only --
a continuous forward does nothing extra: its rows leave at different rounds,
so the backward reloads them ``batch_size`` at a time and refills each one's
Jacobian at its converged voltages, ``timings.t_adjoint_rebuild_J``, before
factorizing Jᵀ chunk by chunk). Its backward has its own
lazily built state: the first ``backward()`` transposes the Jacobian pattern,
builds the J→Jᵀ position map and buffers and runs one cuDSS ANALYSIS + one
FACTORIZATION of Jᵀ; every later backward only permutes the values with a
kernel, REFACTORIZES (once per new forward — a second backward on the same
forward only solves) and SOLVES. A cold forward discards that state, and the
next backward rebuilds it. ``timings.adjoint_n_analysis`` /
``adjoint_n_factorize`` / ``adjoint_n_refactorize`` / ``adjoint_n_solve``
count these over the driver's life.

.. automodule:: gpusim2grid.scenario_sweep
   :members:
   :undoc-members:

Single AC power flow
--------------------

.. automodule:: gpusim2grid.acpf_nr
   :members:
   :undoc-members:

Differentiable power flow (alpha)
---------------------------------

Two entry points, both PyTorch ``autograd`` integrations of the GPU solver
using the adjoint method (the converged Jacobian is transposed and factorized
once, then reused for every backward):

* :class:`~gpusim2grid.differentiable.BatchPowerFlow` -- a **batch** of
  scenarios as one differentiable layer, driven by the same per-element inputs
  as lightsim2grid's ``ScenarioSweep``: ``load_p``, ``load_q``, ``gen_p``,
  ``gen_v`` (all differentiable) and the boolean ``line_status`` /
  ``trafo_status`` masks (``True`` = connected). Built once from a solved
  lightsim2grid grid; consecutive calls with the same number of rows reuse the
  GPU batch driver (no cuDSS analysis, refactorization only), and the
  transposed system is built lazily on the first ``backward()`` — see
  :ref:`scenario-sweep-reuse` for the phase-by-phase table.
* :func:`~gpusim2grid.differentiable.solve_power_flow` /
  :class:`~gpusim2grid.differentiable.PowerFlowFunction` -- a single power flow
  from raw ``Sbus`` tensors.

.. code-block:: python

    from gpusim2grid.differentiable import BatchPowerFlow

    pf = BatchPowerFlow.from_lsgrid(grid, nb_iter=8)          # grid: solved lightsim2grid grid
    V = pf(load_p=load_p, load_q=load_q, gen_p=gen_p,          # (n_scen, n_load / n_gen) MW, MVAr
           gen_v=gen_v,                                        # (n_scen, n_gen) vm_pu, NaN = keep
           line_status=line_status, trafo_status=trafo_status) # bool, True = connected
    loss = ((V.abs() - 1.0) ** 2).sum()
    loss.backward()                                            # d loss / d load_p, ..., d gen_v

Rows whose branch trips island the grid come back as ``NaN`` (mask them out of
the loss); they get a zero gradient. A forward → forward → backward(first)
pattern is refused with a clear error unless the layer was built with
``snapshot_jacobian=True`` (one extra device copy of the Jacobians per forward),
which is also what ``torch.autograd.gradcheck`` needs.

.. automodule:: gpusim2grid.differentiable
   :members:
   :undoc-members:

Utilities
---------

.. automodule:: gpusim2grid.compilation_options
   :members:

.. automodule:: gpusim2grid.utils
   :members:

Low-level CUDA extension
------------------------

.. automodule:: gpusim2grid._gpusim2grid
   :members:
   :undoc-members:
