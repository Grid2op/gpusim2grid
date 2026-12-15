# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""The helpers of ``tests/python/api/test_timings_consistency.py`` that other tests use.

In a module of their own: a test module never imports another test module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from gpusim2grid._gpusim2grid import BatchTimings


def _check_to_dict(t: BatchTimings) -> None:
    d = t.to_dict()
    assert d["total"] == pytest.approx(t.t_grand_total_ms, abs=1e-9)

    assert d["context_init"]["total"] == pytest.approx(t.t_context_init_ms, abs=1e-9)

    assert d["cpu_preproc"]["total"] == pytest.approx(t.t_cpu_preprocess_ms, abs=1e-9)
    assert d["cpu_preproc"]["preprocess_ms"] == pytest.approx(t.t_preprocess_ms, abs=1e-9)

    assert d["h2d"]["total"] == pytest.approx(t.t_host_to_device_ms, abs=1e-9)
    assert d["h2d"]["alloc_ms"] == pytest.approx(t.t_alloc_ms, abs=1e-9)
    assert d["h2d"]["source_init_ms"] == pytest.approx(t.t_source_init_ms, abs=1e-9)
    assert d["h2d"]["branch_data_upload_ms"] == pytest.approx(t.t_branch_data_upload_ms, abs=1e-9)
    assert d["h2d"]["violation_setup_ms"] == pytest.approx(t.t_violation_setup_ms, abs=1e-9)

    assert d["gpu_compute"]["total"] == pytest.approx(t.t_gpu_compute_ms, abs=1e-9)
    assert d["gpu_compute"]["base_case_solve_only_ms"] == pytest.approx(
        t.t_base_case_solve_only_ms, abs=1e-9)
    assert d["gpu_compute"]["analysis_ms"] == pytest.approx(t.t_analysis_ms, abs=1e-9)
    assert d["gpu_compute"]["spmv"]["wall_ms"] == pytest.approx(t.t_spmv.wall_ms, abs=1e-9)
    assert d["gpu_compute"]["spmv"]["gpu_ms"] == pytest.approx(t.t_spmv.gpu_ms, abs=1e-9)
    assert d["gpu_compute"]["fill_J"]["wall_ms"] == pytest.approx(t.t_fill_J.wall_ms, abs=1e-9)
    assert d["gpu_compute"]["fill_J"]["gpu_ms"] == pytest.approx(t.t_fill_J.gpu_ms, abs=1e-9)

    assert d["d2h"]["total"] == pytest.approx(t.t_device_to_host_ms, abs=1e-9)
    assert d["d2h"]["copy_flows_to_host_ms"] == pytest.approx(t.t_copy_flows_to_host_ms, abs=1e-9)
    assert d["d2h"]["copy_V_to_host_ms"] == pytest.approx(t.t_copy_V_to_host_ms, abs=1e-9)
    assert d["d2h"]["copy_residuals_to_host_ms"] == pytest.approx(
        t.t_copy_residuals_to_host_ms, abs=1e-9)
    assert d["d2h"]["copy_violations_to_host_ms"] == pytest.approx(
        t.t_copy_violations_to_host_ms, abs=1e-9)
