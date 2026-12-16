"""Fixtures of the multi-grid tests: a series of solved snapshots of IEEE 14."""

from __future__ import annotations

import pytest

from tests.python.helpers.multi_grid import Snapshot, ieee14_series


@pytest.fixture(scope="session")
def ieee14_day() -> list[Snapshot]:
    """Every IEEE 14 variant of ``IEEE14_VARIANTS``, solved, in series order."""
    pytest.importorskip("pypowsybl")
    return ieee14_series()
