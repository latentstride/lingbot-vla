from __future__ import annotations

import math

PHASE_CAP_CU = 15.0
ATTACH_RELEASE_SECONDS = 300
FULL_STEPS = 220
TASK_COUNT = 5
MODELS = ("pi05", "lingbot")
MARGIN = 1.25


def finite(value, *, positive=False):
    return (
        type(value) in (float, int)
        and math.isfinite(value)
        and (value > 0 if positive else value >= 0)
    )


def cu(seconds, rate):
    return seconds * rate / 3600


def reserve(settings, earlier_cu):
    rate = settings.get("rate_cu_per_hour")
    paid = settings.get("phase2_meter_used_cu")
    minutes = settings.get("max_minutes")
    if not all(finite(value, positive=True) for value in (rate, minutes)) or not finite(paid):
        raise ValueError("Enter the observed hourly rate, Phase 2 meter spend and approved minutes")
    past = max(paid, earlier_cu)
    max_seconds = min(minutes * 60, (PHASE_CAP_CU - past) * 3600 / rate)
    if max_seconds <= ATTACH_RELEASE_SECONDS:
        raise ValueError("Remaining Phase 2 budget cannot cover runtime teardown reserve")
    return past, rate, max_seconds


def smoke_model_estimate(rows, load_seconds, restore_seconds, peak_load_mb):
    timings = [value for row in rows for value in row["infer_ms_list"]]
    if (
        len(rows) != 2
        or {row["init_state_index"] for row in rows} != {0, 1}
        or any(
            row["task_id"] != 0
            or row["status"] != "smoke_only"
            or row["warmup_steps"] != 10
            or not 0 < row["steps"] <= 30
            or not row["video_relpath"]
            or len(row["infer_ms_list"]) != len(row["device_vram_mb_list"])
            or not row["infer_ms_list"]
            for row in rows
        )
        or not all(finite(value) for value in timings)
    ):
        raise ValueError("Each model must complete both hardware smoke episodes with telemetry")
    peak = max(peak_load_mb, *(row["peak_vram_mb"] for row in rows))
    if not 0 < peak < 24000:
        raise ValueError("Smoke requires sampled VRAM under 24,000 MB on a real L4")
    timings.sort()
    p95 = timings[math.ceil(len(timings) * 0.95) - 1]
    longest = max(row["episode_wall_ms"] / row["steps"] for row in rows)
    # Include headroom for slower tasks, reset, and representative MP4 export on Drive.
    per_episode = max(longest * FULL_STEPS / 1000, p95 * math.ceil(FULL_STEPS / 5) / 1000) + 15
    return {
        "episodes": 2,
        "steps": [row["steps"] for row in rows],
        "mean_inference_ms": sum(timings) / len(timings),
        "p95_inference_ms": p95,
        "peak_vram_mb": peak,
        "load_seconds": load_seconds,
        "restore_seconds": restore_seconds,
        "full_episode_upper_seconds": per_episode,
    }


def projected_seconds(smoke, remaining):
    setup = smoke["sim_restore_seconds"] + sum(
        smoke["models"][model]["load_seconds"] + smoke["models"][model]["restore_seconds"]
        for model in MODELS
        if remaining[model]
    )
    episodes = sum(
        remaining[model] * smoke["models"][model]["full_episode_upper_seconds"] for model in MODELS
    )
    return MARGIN * (setup + episodes) + ATTACH_RELEASE_SECONDS


def choose_states(smoke, remaining_seconds, complete, *, existing=None):
    for count in (existing,) if existing is not None else (5, 3):
        remaining = {model: TASK_COUNT * count - complete.get(model, 0) for model in MODELS}
        if all(value >= 0 for value in remaining.values()):
            estimate = projected_seconds(smoke, remaining)
            if estimate <= remaining_seconds:
                return count, estimate
    raise ValueError("Remaining budget cannot cover the fixed matched evaluation plan")
