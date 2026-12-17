"""Where the batch facades take their options: the constructor, then a settable attribute;
``compute()`` takes none (scikit-learn's convention)."""
from __future__ import annotations

import inspect

import pytest

from gpusim2grid import ContingencyAnalysisGPU, InjectionSweepGPU, ScenarioSweepGPU
from tests.python.helpers.common import BaseCase, requires_gpu

_Facade = type[ContingencyAnalysisGPU] | type[InjectionSweepGPU] | type[ScenarioSweepGPU]
FACADES: tuple[_Facade, ...] = (ContingencyAnalysisGPU, InjectionSweepGPU, ScenarioSweepGPU)


@pytest.mark.parametrize("cls", FACADES, ids=lambda c: c.__name__)
def test_compute_takes_no_option(cls: _Facade):
    assert list(inspect.signature(cls.compute).parameters) == ["self"]


@requires_gpu
@pytest.mark.parametrize("cls", FACADES, ids=lambda c: c.__name__)
def test_batch_size_reaches_the_session(cls: _Facade, ieee14_base_case: BaseCase):
    """The bridge path (a grid) builds the session through its own factory: the constructor's
    value must get there too, not the factory's former default."""
    grid = ieee14_base_case["grid"]
    obj = cls(grid, batch_size=7, nb_iter=5)
    assert obj.batch_size == 7 and obj._inner._s.batch_size == 7
    assert obj.nb_iter == 5
    obj.batch_size = 3
    obj.nb_iter = 6
    assert obj._inner._s.batch_size == 3 and obj._inner._s.nb_iter == 6
    with pytest.raises(ValueError, match="batch_size"):
        obj.batch_size = 0
    with pytest.raises(ValueError, match="batch_size"):
        cls(grid, batch_size=0)


@requires_gpu
@pytest.mark.parametrize("cls", (ContingencyAnalysisGPU, ScenarioSweepGPU), ids=lambda c: c.__name__)
def test_violation_options_in_the_constructor(cls: type[ContingencyAnalysisGPU] | type[ScenarioSweepGPU],
                                              ieee14_base_case: BaseCase):
    obj = cls(ieee14_base_case["grid"], violation_tol=1e-5, violation_rel_tol=1e-7, violation_capacity=4,
              violation_threshold=0.9)
    assert (obj.violation_tol, obj.violation_rel_tol, obj.violation_capacity) == (1e-5, 1e-7, 4)
    assert obj.violation_threshold == 0.9
    obj.violation_threshold = 1.0
    assert obj.violation_threshold == 1.0
    with pytest.raises(ValueError):
        obj.violation_threshold = 0.
