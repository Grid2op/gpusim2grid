Examples
========

Runnable scripts live in the ``examples/`` directory of the repository. Each
requires a CUDA-capable GPU and an installed build of the package, plus
``lightsim2grid`` / ``pandapower`` for the grid data (``pip install -e ".[test]"``).
Run them from the repository root so the shared ``examples/_common.py`` helper is
importable.

Single AC power flow (IEEE 14-bus)
----------------------------------

End-to-end single AC power flow, compared against the lightsim2grid KLU
reference.

.. literalinclude:: ../examples/ieee14_basic.py
   :language: python

Batched N-1 contingency screen
------------------------------

Screens one contingency per branch on the GPU, reusing a single base-case
factorization, and reports convergence statistics and timing.

.. literalinclude:: ../examples/case6515rte_screen.py
   :language: python

Batched injection sweep
------------------------

Sweeps a load-scaling factor across every bus (same Ybus, varying Sbus),
solving the whole batch on the GPU reusing a single base-case factorization.

.. literalinclude:: ../examples/injection_sweep_scan.py
   :language: python

Row-aligned combined topology + injection sweep
------------------------------------------------

Sweeps a load-scaling factor across every bus, and every 10th scenario ALSO
trips a branch: row `i`'s (P, Q) profile is solved together with row `i`'s
own set of tripped branches, independently of every other row — via the
``ScenarioSweepGPU`` facade, the GPU analogue of lightsim2grid's own
``ScenarioSweep``.

.. literalinclude:: ../examples/scenario_sweep_scan.py
   :language: python

Largest-component solve of a split grid
---------------------------------------

Screens every N-1 and, for the contingency that disconnects an island, solves
the largest connected component (reporting the islanded buses as ``NaN``) instead
of skipping it — via the ``ContingencyAnalysisGPU`` facade and
``handle_disconnected_grid``.

.. literalinclude:: ../examples/handle_disconnected.py
   :language: python

N-1 screen with limit violations
---------------------------------

Configures a bus voltage / branch thermal envelope on the grid, then screens
every N-1 with ``compute_limit_violations=True``: the check runs fused into
each chunk of the GPU solve, writing only a bounded per-contingency record
buffer (never the full dense voltage / current arrays), and folds
non-convergence into the same per-contingency violation list as a
``GRID``/``DIVERGENCE`` (or ``GRID``/``NOT_SIMULATED``, if the pre-check
dropped it before it was ever solved) entry. Mirrors lightsim2grid's own
``ContingencyAnalysis.compute_limit_violations`` flag.

.. literalinclude:: ../examples/limit_violations.py
   :language: python

Augmented solve: distributed slack
----------------------------------

Adds a second weighted slack to the IEEE 14-bus case so the active-power slack
is genuinely shared, then solves the **same augmented Newton-Raphson system
lightsim2grid poses** on the GPU (via the C++ bridge) and matches the CPU
reference. The same path also covers HVDC angle-droop, SVC, and remote
generator voltage control.

.. literalinclude:: ../examples/distributed_slack.py
   :language: python

Differentiable power flow (alpha)
---------------------------------

Differentiates a scalar loss with respect to the bus injections through a single
power flow, using the adjoint method via the PyTorch integration.

.. literalinclude:: ../examples/differentiable_pf.py
   :language: python

Batched differentiable power flow
---------------------------------

A whole batch of scenarios (random load scalings and random N-1 line trips) as
one differentiable PyTorch layer (``BatchPowerFlow``): a few optimisation steps
learn a generator redispatch and voltage set-points that flatten the voltage
profile. The reuse counters printed at each step show the GPU batch driver
being built once, the Jacobians being refactorized (never re-analysed) on
later calls, and the transposed system being built on the first backward only.

.. literalinclude:: ../examples/batch_differentiable_pf.py
   :language: python

Contingency x action screening, in two phases
---------------------------------------------

Solves N-1 contingencies, then -- for the ones violating a current limit only -- every
candidate action (lines opened, loads shed) on the same session, and ranks the actions of each
contingency by the highest loading they leave.

.. literalinclude:: ../examples/contingency_x_actions.py
   :language: python

The N-1 of a day of snapshots in one batch
------------------------------------------

A day of IEEE 14 snapshots (a load profile, one hour with a line out), each solved by
lightsim2grid; ``MultiGridContingencyAnalysisGPU`` runs every snapshot's N-1 in one batch, on the
union of their Jacobian patterns, and the script checks each snapshot's rows against its own
``ContingencyAnalysisGPU``. Needs pypowsybl.

.. literalinclude:: ../examples/multi_grid_day.py
   :language: python
