# Examples

Runnable examples for `gpusim2grid`. Each requires a CUDA-capable NVIDIA GPU and
an installed build of the package, plus `lightsim2grid` / `pandapower` for the
grid data:

```bash
pip install -e ".[test]"   # pulls in lightsim2grid + pandapower
python examples/ieee14_basic.py
```

(Run them from the repository root so the shared `examples/_common.py` helper is
importable.)

| File | What it shows |
|---|---|
| `ieee14_basic.py` | End-to-end single AC power flow on IEEE 14-bus, compared against the lightsim2grid KLU reference. |
| `case6515rte_screen.py` | Batched N-1 contingency screen reusing one base-case factorization; reports convergence stats and timing. Takes optional `<case> <batch_size>` arguments. |
| `injection_sweep_scan.py` | Batched load-scaling sweep (same Ybus, many Sbus) reusing one base-case factorization; reports convergence stats and timing. Takes optional `<case> <batch_size> <scale_lo> <scale_hi>` arguments. |
| `handle_disconnected.py` | Solve the largest connected component of a grid-splitting contingency (islanded buses reported as NaN) instead of skipping it, via the `ContingencyAnalysisGPU` facade. Takes an optional `<case>` argument. |
| `limit_violations.py` | N-1 screen with `compute_limit_violations=True`: fused, on-device per-contingency bus voltage / branch current / divergence check, reported as a bounded per-contingency violation list. Takes an optional `<case>` argument. |
| `contingency_x_actions.py` | Contingency x action screening in two phases: N-1 contingencies, then, for the ones violating a current limit, every candidate `Action` (lines opened, loads shed) on the same session; actions ranked by the max loading they leave. Takes an optional `<case>` argument. |
| `multi_grid_day.py` | The N-1 of a day of IEEE 14 snapshots (a load profile, one hour with a line out) in one `MultiGridContingencyAnalysisGPU` batch, each snapshot's rows checked against its own `ContingencyAnalysisGPU`. Needs pypowsybl. |
| `n1_screen.py` | N-1 screening CLI on a pandapower case or a network file pypowsybl reads (`.biidm`, `.xiidm`): counts, timing, most loaded contingencies, `--out` CSV, `--outer-loops`, `--settings perf\|defaults`, `--trace` (an Nsight Systems trace into `traces/`). |
| `distributed_slack.py` | Augmented solve: distributed slack carried in the Jacobian (via the lightsim2grid C++ bridge), matched against the CPU reference. Same path also covers HVDC droop, SVC, and remote voltage control. Needs a bridge-enabled build. |
| `differentiable_pf.py` | Derivatives through a single power flow (adjoint method) via the PyTorch autograd integration. Requires PyTorch with CUDA. |
| `batch_differentiable_pf.py` | `BatchPowerFlow`: a whole batch of scenarios (load / generator injections, generator set-points, line / trafo statuses) as one differentiable PyTorch layer; a few optimisation steps, with the GPU-reuse counters printed at each call. Requires PyTorch with CUDA. |

`pypowsybl_ca_and_differentiable_pf.ipynb` is a longer, narrated walk-through on a
real RTE snapshot (edit `SNAPSHOT` in its first cell; needs `pypowsybl` and PyTorch
with CUDA; start Jupyter after `source env_compile.sh`): loading an IIDM file and
baking OpenLoadFlow's outer loops into it, a full N-1 contingency analysis with
limit violations, and `BatchPowerFlow` gradients (verified against finite
differences) plus a neural network trained on GPU-generated power flows to predict
branch loadings, whose sensitivities are compared with the exact adjoint ones.

`_common.py` is a shared helper (not a standalone example): it wraps
lightsim2grid/pandapower to produce the plain NumPy/SciPy arrays the solver
consumes.
