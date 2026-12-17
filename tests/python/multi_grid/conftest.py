"""Fixtures of the multi-grid tests: a series of solved snapshots of IEEE 14."""

from __future__ import annotations

import pytest

from tests.python.helpers.multi_grid import (
    Snapshot,
    ieee14_dist_series,
    ieee14_outer_series,
    ieee14_series,
    ieee14_standby_svc_series,
    ieee14_vc_series,
)


@pytest.fixture(scope="session")
def ieee14_day() -> list[Snapshot]:
    """Every IEEE 14 variant of ``IEEE14_VARIANTS``, solved, in series order."""
    pytest.importorskip("pypowsybl")
    return ieee14_series()


@pytest.fixture(scope="session")
def ieee14_day_2bb() -> list[Snapshot]:
    """The IEEE 14 variants with two buses per substation (room for bus moves)."""
    pytest.importorskip("pypowsybl")
    return ieee14_series(n_busbar_per_sub=2)


@pytest.fixture(scope="session")
def ieee14_outer_day_2bb() -> list[Snapshot]:
    """The outer-loop variants with two buses per substation (room for bus moves)."""
    pytest.importorskip("pypowsybl")
    return ieee14_outer_series(n_busbar_per_sub=2)


@pytest.fixture(scope="session")
def ieee14_vc_day() -> list[Snapshot]:
    """The voltage-control variants of ``IEEE14_VC_VARIANTS``, solved by lightsim2grid's default Newton."""
    pytest.importorskip("pypowsybl")
    return ieee14_vc_series()


@pytest.fixture(scope="session")
def ieee14_vc_outer_day() -> list[Snapshot]:
    """The voltage-control variants, solved by lightsim2grid's outer loops (NROuter_KLU)."""
    pytest.importorskip("pypowsybl")
    return ieee14_vc_series(algo="NROuter_KLU")


@pytest.fixture(scope="session")
def ieee14_outer_day() -> list[Snapshot]:
    """The topology variants with tight reactive limits, solved by lightsim2grid's outer loops."""
    pytest.importorskip("pypowsybl")
    return ieee14_outer_series()


@pytest.fixture(scope="session")
def ieee14_standby_day() -> list[Snapshot]:
    """A standby SVC held by its outer loops, its thresholds varying over the day."""
    pytest.importorskip("pypowsybl")
    return ieee14_standby_svc_series()


@pytest.fixture(scope="session")
def ieee14_dist_day() -> list[Snapshot]:
    """Distributed-slack grids (NROuterDist_KLU) whose participants and capped units differ."""
    pytest.importorskip("pandapower")
    return ieee14_dist_series()
