"""The ``*Kwargs`` TypedDicts (``gpusim2grid/_kwargs.py``) stay their entry points' parameters.

Two halves: the keys are compared with each signature here (no GPU), and pyright, which
checks this file too, sees each dict unpacked into its constructor in ``_unpacks``, so a value
type the constructor no longer accepts fails CI's type check.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pytest

from gpusim2grid import (
    AcPfGPU,
    AcPfKwargs,
    BatchPowerFlowKwargs,
    ContingencyAnalysisGPU,
    ContingencyAnalysisKwargs,
    InjectionSweepGPU,
    InjectionSweepKwargs,
    MultiGridContingencyAnalysisGPU,
    MultiGridContingencyAnalysisKwargs,
    ScenarioSweepGPU,
    ScenarioSweepKwargs,
)
from gpusim2grid._typing import LSGrid

if TYPE_CHECKING:  # needs torch, an optional extra: imported by its own test only
    from gpusim2grid.differentiable import BatchPowerFlow

CASES: list[tuple[Callable[..., Any], type]] = [
    (AcPfGPU, AcPfKwargs),
    (ContingencyAnalysisGPU, ContingencyAnalysisKwargs),
    (InjectionSweepGPU, InjectionSweepKwargs),
    (ScenarioSweepGPU, ScenarioSweepKwargs),
    (MultiGridContingencyAnalysisGPU, MultiGridContingencyAnalysisKwargs),
]


def _keyword_parameters(entry: Callable[..., Any]) -> set[str]:
    """Every parameter of ``entry`` but ``self`` / ``cls`` and the grid(s)."""
    params = inspect.signature(entry).parameters
    return {name for name in params if name not in ("self", "cls", "grid", "grids")}


@pytest.mark.parametrize(("entry", "kwargs_type"), CASES, ids=lambda c: getattr(c, "__qualname__", str(c)))
def test_kwargs_keys_are_the_parameters(entry: Callable[..., Any], kwargs_type: type) -> None:
    keys = set(kwargs_type.__annotations__)
    params = _keyword_parameters(entry)
    assert keys == params, f"missing: {sorted(params - keys)}, not a parameter: {sorted(keys - params)}"
    assert not getattr(kwargs_type, "__required_keys__", set()), "every key is optional (total=False)"


def test_batch_power_flow_kwargs_keys_are_the_parameters() -> None:
    pytest.importorskip("torch")
    from gpusim2grid.differentiable import BatchPowerFlow

    test_kwargs_keys_are_the_parameters(BatchPowerFlow.from_lsgrid, BatchPowerFlowKwargs)


def _unpacks(
    grid: LSGrid,
    acpf: AcPfKwargs,
    ca: ContingencyAnalysisKwargs,
    inj: InjectionSweepKwargs,
    ss: ScenarioSweepKwargs,
    bpf: BatchPowerFlowKwargs,
    mg: MultiGridContingencyAnalysisKwargs,
) -> None:
    """Never called: pyright checks every key's value type against the constructor's."""
    AcPfGPU(grid, **acpf)
    ContingencyAnalysisGPU(grid, **ca)
    InjectionSweepGPU(grid, **inj)
    ScenarioSweepGPU(grid, **ss)
    BatchPowerFlow.from_lsgrid(grid, **bpf)
    MultiGridContingencyAnalysisGPU([grid], **mg)
