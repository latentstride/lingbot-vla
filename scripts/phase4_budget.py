from __future__ import annotations

import math
from itertools import product

from phase2_budget import cu, finite

REFERENCE_RATE = 2.73
CAP_CU = {"smoke": 2.5, "formal": 20.0}
SESSION_MINUTES = {"smoke": 54, "formal": 384}
ATTACH_SECONDS = 120
RELEASE_SECONDS = 180
SESSION_OVERHEAD_SECONDS = ATTACH_SECONDS + RELEASE_SECONDS
FULL_STEPS = 220
EPISODES_PER_CELL = 15
MARGIN = 1.25
CELLS = tuple(
    f"{mode}:{delay}"
    for mode, delay in product(("sync_chunk", "async_te", "rtc_guided"), (0, 100, 200, 300))
)


def reserve(stage, rate, balance, spent, minutes, *, stage_spent=0):
    if (
        not all(finite(value, positive=True) for value in (rate, balance, minutes))
        or not finite(spent)
        or not finite(stage_spent)
        or rate != REFERENCE_RATE
    ):
        raise ValueError(
            "Enter the reviewed 2.73 CU/h L4 rate, balance, spend and approved minutes"
        )
    stage_seconds = SESSION_MINUTES[stage] * 60
    seconds = min(
        minutes * 60,
        stage_seconds - stage_spent * 3600 / rate,
        min(balance, CAP_CU[stage] - spent) * 3600 / rate,
    )
    if seconds <= SESSION_OVERHEAD_SECONDS:
        raise ValueError("Remaining Phase 4 budget cannot cover the session reserve")
    return seconds


def smoke_cost(rows, setup, timing):
    cells = {}
    guided = 0
    for row in rows:
        cell = f"{row['mode']}:{row['delay_ms']}"
        if (
            cell not in CELLS
            or cell in cells
            or row["task_id"] != 0
            or row["init_state_index"] != 0
            or row["status"] != "smoke_only"
            or row["max_steps"] != FULL_STEPS
            or not 0 < row["steps"] <= FULL_STEPS
            or not finite(row["episode_pipeline_ms"], positive=True)
            or row["gpu_name"] not in ("NVIDIA L4", "L4")
            or not finite(row["peak_vram_mb"], positive=True)
            or row["peak_vram_mb"] >= 24000
            or not row["infer_ms_list"]
            or len(row["infer_ms_list"]) != len(row["device_vram_mb_list"])
        ):
            raise ValueError("Smoke requires one measured hardware episode per frozen cell")
        times = row["infer_ms_list"]
        guided += sum(
            req["prefix_horizon"] is not None and req["applied_step"] is not None
            for req in row["inference_requests"]
        )
        pipeline_seconds = row["episode_pipeline_ms"] / 1000
        cells[cell] = {
            "steps": row["steps"],
            "success": row["success"],
            "episode_seconds": row["episode_wall_ms"] / 1000,
            "pipeline_seconds": pipeline_seconds,
            "full_episode_seconds": pipeline_seconds * FULL_STEPS / row["steps"],
            "peak_vram_mb": row["peak_vram_mb"],
            "inference_count": len(times),
            "inference_mean_ms": sum(times) / len(times),
            "inference_p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1],
        }
    if set(cells) != set(CELLS) or not guided:
        raise ValueError("Smoke matrix must be complete and deliver a guided RTC reply")
    pipeline = sum(cell["pipeline_seconds"] for cell in cells.values())
    receipt = {
        **setup,
        "cells": cells,
        "guided_replies_applied": guided,
        "report_and_storage_seconds": max(
            180, 3 * timing["postprocess_seconds"], timing["seconds"] - pipeline
        ),
    }
    seconds = projected_seconds(receipt, dict.fromkeys(CELLS, EPISODES_PER_CELL))
    return {**receipt, "formal_180_seconds": seconds, "formal_180_cu": cu(seconds, REFERENCE_RATE)}


def projected_seconds(smoke, remaining, *, sim_restored=False):
    if set(remaining) != set(CELLS) or any(
        type(count) is not int or not 0 <= count <= EPISODES_PER_CELL
        for count in remaining.values()
    ):
        raise ValueError("Invalid remaining Phase 4 episode counts")
    setup = 0 if sim_restored else smoke["sim_restore_seconds"]
    if any(remaining.values()):
        setup += smoke["model_restore_seconds"] + smoke["load_and_jit_seconds"]
    work = sum(remaining[cell] * smoke["cells"][cell]["full_episode_seconds"] for cell in CELLS)
    return math.ceil(
        SESSION_OVERHEAD_SECONDS + MARGIN * (setup + work + smoke["report_and_storage_seconds"])
    )
