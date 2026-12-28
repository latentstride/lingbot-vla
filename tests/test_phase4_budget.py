from __future__ import annotations

from importlib import import_module
from pathlib import Path

import pytest


@pytest.fixture
def budget(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return import_module("phase4_budget")


def test_reservations_include_attach_and_release_and_combined_cap(budget):
    smoke = budget.reserve("smoke", 2.73, 50, 0, 54)
    formal = budget.reserve("formal", 2.73, 50, budget.cu(smoke, 2.73), 384)
    assert (smoke, formal) == (3240, 23040)
    assert budget.cu(smoke, 2.73) == pytest.approx(2.457)
    assert budget.cu(smoke + formal, 2.73) == pytest.approx(19.929)
    assert budget.cu(budget.reserve("formal", 2.73, 50, 10, 384), 2.73) == pytest.approx(10)
    resumed = budget.reserve("formal", 2.73, 50, 10, 384, stage_spent=9)
    assert budget.cu(resumed, 2.73) == pytest.approx(8.472)
    with pytest.raises(ValueError, match="session reserve"):
        budget.reserve("smoke", 2.73, 50, 2.499, 54)
    with pytest.raises(ValueError, match="reviewed 2.73"):
        budget.reserve("formal", 3, 50, 2, 384)


def test_smoke_forecast_uses_every_cell_full_horizon_and_verified_remainder(budget):
    rows = []
    for cell in budget.CELLS:
        mode, delay = cell.split(":")
        rows.append(
            {
                "mode": mode,
                "delay_ms": int(delay),
                "task_id": 0,
                "init_state_index": 0,
                "status": "smoke_only",
                "max_steps": 220,
                "steps": 100,
                "success": True,
                "episode_pipeline_ms": 40000,
                "episode_wall_ms": 36000,
                "gpu_name": "NVIDIA L4",
                "peak_vram_mb": 15000,
                "infer_ms_list": [190, 210],
                "device_vram_mb_list": [14800, 15000],
                "inference_requests": [
                    {"prefix_horizon": 0 if mode == "rtc_guided" else None, "applied_step": 5}
                ],
            }
        )
    setup = {"sim_restore_seconds": 120, "model_restore_seconds": 600, "load_and_jit_seconds": 300}
    receipt = budget.smoke_cost(rows, setup, {"seconds": 523, "postprocess_seconds": 18})
    assert receipt["formal_180_seconds"] == 21600
    assert receipt["formal_180_cu"] == pytest.approx(16.38)
    assert receipt["guided_replies_applied"] == 4
    assert (
        budget.projected_seconds(receipt, dict.fromkeys(budget.CELLS, 1), sim_restored=True) == 2970
    )
    with pytest.raises(ValueError, match="complete"):
        budget.smoke_cost(rows[:-1], setup, {"seconds": 500, "postprocess_seconds": 18})
