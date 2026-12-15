# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""``outer_loops=True`` on the batch facades: lightsim2grid's ``NROuter_*`` /
``NROuterDist_*`` outer loops run per row (docs/dev_notes/continuous_batching.md, Part B; the
C++ side is ``outer/``). What the three facades check alike."""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, cast

from . import _gpusim2grid as _cpp
from ._typing import LSGrid

if TYPE_CHECKING:
    from ._gpusim2grid import BatchScheduling
    from .enums import SchedulingLike


def _check_outer_loops_args(  # pyright: ignore[reportUnusedFunction]  # used by the facades
        grid: LSGrid | tuple[Any, ...] | list[Any], use_bridge: bool | None,
        scheduling: SchedulingLike | BatchScheduling, nb_iter_per_round: int, **unsupported: object) -> None:
    """Raise ValueError when the outer loops cannot run with these arguments.
    ``unsupported``: name -> value of each option they do not support yet (a
    truthy value raises).

    ``scheduling="continuous"`` and ``nb_iter_per_round=1`` are requirements by
    design, not missing features (neither is planned to change): a row the loops
    change is re-solved in its own slot while the other slots go on, which a
    chunk (every row the same ``nb_iter`` iterations) cannot do; and each inner
    solve must stop at the iteration lightsim2grid's does, so that the loops
    decide on the same state. The sessions check both again at every run, the
    two being mutable."""
    if isinstance(grid, (tuple, list)):
        raise ValueError("outer_loops=True needs a lightsim2grid grid (its loops), not an array tuple")
    if use_bridge is False or not getattr(_cpp, "have_ls2g_bridge", False):
        raise ValueError("outer_loops=True needs the compiled lightsim2grid bridge")
    if not getattr(_cpp, "have_ls2g_outer_loops", False):
        raise ValueError("outer_loops=True: gpusim2grid was built against a lightsim2grid "
                         "without outer loops (NROuter_*)")
    # the facades take the BatchScheduling enum as well as the string
    from .contingency_analysis._scheduling import resolve_scheduling
    if resolve_scheduling(scheduling) != _cpp.BatchScheduling.Continuous:
        raise ValueError("outer_loops=True runs on scheduling='continuous' only, by design (a row "
                         "the loops change is re-solved in its own slot while the others go on, "
                         "which a chunk cannot do); 'chunked' is not supported and is not planned to be")
    if nb_iter_per_round != 1:
        raise ValueError("outer_loops=True needs nb_iter_per_round=1, by design (each inner solve "
                         "must stop at the iteration lightsim2grid's does, so that the loops decide "
                         "on the same state); other values are not supported and are not planned to be")
    bad = [name for name, value in unsupported.items() if value]
    if bad:
        raise ValueError(f"outer_loops=True does not support {', '.join(bad)} yet")


class OuterLoopsBackend(str, Enum):  # noqa: UP042  # enum.StrEnum is 3.11+, the package supports 3.10
    """``outer_loops_backend``: where the outer loops run (docs/outer_loops_on_device.md). A str
    enum (``enum.StrEnum`` needs Python 3.11): a member equals its string, which the facades
    accept too."""

    HOST = "host"      #: lightsim2grid's loops ported on the host (the default, today's behaviour)
    DEVICE = "device"  #: the loops' decisions in CUDA kernels (``outer_loops=True`` only)

    def __str__(self) -> str:
        return self.value


def _resolve_outer_loops_backend(  # pyright: ignore[reportUnusedFunction]  # used by the facades
        backend: OuterLoopsBackend | Literal["host", "device"], outer_loops: bool) -> OuterLoopsBackend:
    """``outer_loops_backend`` (a member or its string) checked against ``outer_loops`` and the
    build, as the member. A grid the device does not run yet is refused by the session itself
    (``NotImplementedError``, the census of the model it builds, whole batch)."""
    try:
        member = OuterLoopsBackend(backend)
    except ValueError:
        raise ValueError(f"outer_loops_backend must be one of {[b.value for b in OuterLoopsBackend]}, "
                         f"got {backend!r}") from None
    if member is OuterLoopsBackend.DEVICE and not outer_loops:
        raise ValueError("outer_loops_backend='device' needs outer_loops=True")
    if member is OuterLoopsBackend.DEVICE and _cpp.is_fp32:
        raise ValueError("outer_loops_backend='device' needs an FP64 build (the device model works in "
                         "double); this one is FP32. Use outer_loops_backend='host'.")
    return member


def outer_device_census(grid: LSGrid, init_from_n_powerflow: bool = True) -> list[tuple[str, int, bool]]:
    """The features of a solved ``NROuter_*`` grid's outer loops, as ``(name, count,
    supported)``: how many of each the grid has (0: none) and whether
    ``outer_loops_backend='device'`` implements it.

    ``init_from_n_powerflow`` is the facades' argument, with the same default: the rows resume
    from where the grid's own solve left its loops (the ``resumed ...`` features); ``False``
    gives the census of rows started from the grid's default controls."""
    return [cast("tuple[str, int, bool]", tuple(f))
            for f in _cpp._outer_device_census(grid, bool(init_from_n_powerflow))]
