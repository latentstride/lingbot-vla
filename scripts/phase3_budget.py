from __future__ import annotations

import math
import time

from phase2_budget import ATTACH_RELEASE_SECONDS, cu, finite

STAGE31 = ("cpu", "baseline_pi05", "baseline_lingbot", "train_smoke")
STAGE32 = ("train_formal", "evaluate_formal")
STAGES = STAGE31 + STAGE32
LIMIT31 = 8.0
LIMIT = 35.0
SMOKE_SESSION_LIMIT = 2.0
FORMAL_STAGE_LIMITS = {"train_formal": 5.0, "evaluate_formal": 7.0}
SESSION_LIMITS = {"train_smoke": SMOKE_SESSION_LIMIT, **FORMAL_STAGE_LIMITS}
RATE_LIMITS = {
    "cpu": 0.10,
    "baseline_pi05": 3.0,
    "baseline_lingbot": 3.0,
    "train_smoke": 13.50,
    "train_formal": 2.73,
    "evaluate_formal": 2.73,
}


def reserve(stage, settings, prior):
    rate, minutes = settings.get("rate"), settings.get("minutes")
    meter = settings.get("phase3_meter_used_cu")
    if (
        stage not in STAGES
        or not all(finite(n, positive=True) for n in (rate, minutes))
        or not finite(meter)
    ):
        raise ValueError(
            "Enter the observed rate, cumulative Phase 3 meter spend, and approved minutes"
        )
    if rate > RATE_LIMITS[stage]:
        raise ValueError("Observed hourly rate exceeds the Phase 3 request")
    spent = max(meter, prior)
    cap = LIMIT31 if stage in STAGE31 else LIMIT
    seconds = min(minutes * 60, (cap - spent) * 3600 / rate)
    if stage in SESSION_LIMITS:
        started = settings.get("session_started_epoch")
        if stage == "train_smoke":
            earlier = settings.get("session_cu_before_training", 0.0)
        else:
            earlier = settings.get("stage_meter_used_cu")
        limit = SESSION_LIMITS[stage]
        if not finite(started, positive=True) or not finite(earlier) or earlier >= limit:
            raise ValueError("Enter the connection request time and earlier spend for this stage")
        elapsed = time.time() - started
        if elapsed < 0:
            raise ValueError("The connection timestamp is in the future")
        seconds = min(seconds, (limit - earlier) * 3600 / rate - elapsed)
    if seconds <= ATTACH_RELEASE_SECONDS:
        raise ValueError("Phase 3 budget cannot cover the compute session and teardown")
    return spent, rate, seconds


def projection(prior, l4, training_rate, setup_seconds, model_receipts, journal_rows):
    if not (
        0 <= prior <= LIMIT31
        and 0 < training_rate <= RATE_LIMITS["train_smoke"]
        and 0 < l4["rate"] <= RATE_LIMITS["baseline_pi05"]
    ):
        raise ValueError("The observed smoke rates and spend are outside the approved ranges")
    hot = {}
    for arm, data in journal_rows.items():
        values = [row["step_seconds"] for row in data[2:]]
        if [row["step"] for row in data] != list(range(11)) or not all(
            finite(value, positive=True) for value in values
        ):
            raise ValueError("Both arms need 10 measured steps for the formal projection")
        hot[arm] = sorted(values)[math.ceil(len(values) * 0.95) - 1]
    l4_seconds = 1.25 * (2 * l4["elapsed_seconds"] + 180) + ATTACH_RELEASE_SECONDS
    estimates = []
    for total in (200, 100, 50):
        train_seconds = setup_seconds
        for arm, receipt in model_receipts.items():
            rows = journal_rows[arm]
            fixed = (
                receipt["verification_seconds"]
                + receipt["load_seconds"]
                + 2 * receipt["reload_seconds"]
                + rows[1]["step_seconds"]
                + rows[0]["validation_seconds"]
            )
            saves = math.ceil(total / 25) * (
                max(receipt["checkpoint_seconds"]) + rows[-1]["validation_seconds"]
            )
            train_seconds += fixed + saves + (total - 10) * hot[arm]
        train_seconds = 1.25 * train_seconds + ATTACH_RELEASE_SECONDS
        total_cu = prior + cu(train_seconds, training_rate) + cu(l4_seconds, l4["rate"])
        estimates.append(
            {
                "optimizer_steps_per_arm": total,
                "training_seconds": train_seconds,
                "l4_seconds": l4_seconds,
                "training_cu": cu(train_seconds, training_rate),
                "l4_cu": cu(l4_seconds, l4["rate"]),
                "phase3_cu": total_cu,
            }
        )
    authorized = [
        item["optimizer_steps_per_arm"] for item in estimates if item["phase3_cu"] <= LIMIT - 1
    ]
    return {
        "hot_step_p95_seconds": hot,
        "estimates": estimates,
        "admissible_optimizer_steps": authorized,
    }
