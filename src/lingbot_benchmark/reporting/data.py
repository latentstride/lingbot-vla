from __future__ import annotations

import json
import re
from dataclasses import dataclass
from itertools import product
from statistics import mean

from ..eval.comparison import p95
from ..eval.realtime_report import summarize_realtime
from ..eval.storage import digest, identity
from ..protocol import DELAYS, MODES, numeric, require
from ..sim.benchmark import INITIAL_STATES, TASKS

PHASE1 = "runs/phase1-libero-spatial-smoke-v1"
PHASE2 = "runs/phase2-libero-spatial-core-v1"
PHASE3 = "runs/phase3"
PHASE4 = "runs/phase4-libero-spatial-realtime-v1"
LEDGER = "manifests/budget_ledger.json"
CONDITIONS = ("clean", "pos_shift", "lighting_color", "distractor")
MODE_LABELS = dict(zip(MODES, ("Sync Chunk", "Async TE", "RTC Guided")))
MODEL_IDS = {"pi05": "pi05-openpi", "lingbot": "lingbot-vla-4b-vladrop-libero"}
MODEL_LABELS = {"pi05": "π0.5", "lingbot": "LingBot-VLA"}
ARMS = {"vlm_lora": "Arm A", "expert_only": "Arm B"}
PENDING = "TBD (pending A100 Stage 3.1C/3.2)"
GIF_TASKS = (4, 2)


class Inputs:
    """Read Drive exports while retaining only project-relative source identities."""

    def __init__(self, root):
        self.root = root
        self.sources = {}

    def bytes(self, path):
        data = (self.root / path).read_bytes()
        self.sources[path] = digest(data)
        return data

    def json(self, path):
        return json.loads(self.bytes(path))

    def jsonl(self, path, *, limit=None):
        return [json.loads(line) for line in self.bytes(path).splitlines()[:limit]]

    def has(self, *paths):
        return all((self.root / path).is_file() for path in paths)


@dataclass(frozen=True)
class Run:
    manifest: dict
    rows: list


def _matrix(rows, expected, key, label, *, partial=False):
    actual = [key(row) for row in rows]
    unique = set(actual)
    require(
        len(unique) == len(actual) and unique <= expected,
        f"Duplicate or unexpected episodes in {label}",
    )
    require(partial or unique == expected, f"Incomplete episode matrix in {label}")
    return unique == expected


def _load_run(inputs, folder, *, smoke=False):
    manifest = inputs.json(f"{folder}/manifest.json")
    rows = inputs.jsonl(f"{folder}/episodes.jsonl")
    config = manifest["config"]
    require(
        manifest["config_digest"] == identity(config)
        and config["smoke"] is smoke
        and manifest["environment"]["device"] in ("L4", "NVIDIA L4"),
        f"Invalid L4 run manifest in {folder}",
    )
    for row in rows:
        require(
            all(
                row[k] == manifest[k]
                for k in ("run_id", "config_digest", "model_id", "ckpt_rev", "git_commit", "dtype")
            )
            and all(row[k] == config[k] for k in ("seed", "control_hz", "max_steps"))
            and row["gpu_name"] in ("L4", "NVIDIA L4")
            and numeric(row["peak_vram_mb"])
            and row["peak_vram_mb"] > 0
            and row["status"] == ("smoke_only" if smoke else "complete")
            and (smoke or type(row["success"]) is bool),
            f"Episode differs from its manifest in {folder}",
        )
    require(len({r["episode_id"] for r in rows}) == len(rows), f"Duplicate episode ID in {folder}")
    return Run(manifest, rows)


def _pairs(run):
    return {
        (row["task_id"], row["init_state_index"]): (
            row["init_state_digest"],
            row["bddl_digest"],
            row["policy_seed"],
        )
        for row in run.rows
    }


def _pair(row):
    return row["task_id"], row["init_state_index"]


def _score(rows):
    successes = sum(row["success"] for row in rows)
    return {"successes": successes, "episodes": len(rows), "success_rate": successes / len(rows)}


def _numbers(values, label):
    require(values and all(numeric(v) and v >= 0 for v in values), f"Invalid {label}")
    return values


def _latency(values):
    return {"samples": len(values), "mean_ms": mean(values), "p95_ms": p95(values)}


def phase1(inputs):
    run = _load_run(inputs, PHASE1, smoke=True)
    _matrix(run.rows, {(0, 0), (0, 1)}, _pair, PHASE1)
    env = run.manifest["environment"]
    require(
        env["render_backend"] == "egl" and env["gl_vendor"].startswith("NVIDIA"),
        "Missing NVIDIA EGL proof",
    )
    records = [
        {
            key: row[key]
            for key in (
                "init_state_index",
                "warmup_steps",
                "steps",
                "termination_reason",
                "episode_wall_ms",
                "peak_vram_mb",
                "success",
            )
        }
        for row in sorted(run.rows, key=_pair)
    ]
    return {"renderer": env["gl_renderer"], "episodes": records}


def phase2(inputs):
    result = {}
    expected = set(product(TASKS, INITIAL_STATES))
    previous = None
    for key, model_id in MODEL_IDS.items():
        run = _load_run(inputs, f"{PHASE2}/{key}")
        _matrix(run.rows, expected, _pair, key)
        require(
            run.manifest["model_id"] == model_id
            and all(row["mode"] == "sync_chunk" and row["delay_ms"] == 0 for row in run.rows),
            f"Unexpected Phase 2 policy or control mode for {key}",
        )
        if previous is not None:
            require(
                _pairs(run) == _pairs(previous)
                and run.manifest["config"] == previous.manifest["config"],
                "Phase 2 policies used different task states or configuration",
            )
        previous = run
        fields = ("infer_ms_list", "preprocessing_ms_list", "postprocessing_ms_list", "rtt_ms_list")
        for row in run.rows:
            require(
                len({len(row[field]) for field in fields}) == 1,
                f"Timing samples do not align for {key}",
            )
        # In this committed aggregate the first request is the cold sample for each policy.
        hot = {
            field: _numbers([v for row in run.rows for v in row[field]][1:], f"{key} hot {field}")
            for field in fields
        }
        (horizon,) = {row["native_chunk_len"] for row in run.rows}
        result[key] = {
            "model_id": model_id,
            "dtype": run.manifest["dtype"],
            "chunk_len": horizon,
            "overall": _score(run.rows),
            "tasks": {
                str(task): _score([row for row in run.rows if row["task_id"] == task])
                for task in TASKS
            },
            "hot_inference": _latency(hot["infer_ms_list"]),
            "hot_preprocessing_mean_ms": mean(hot["preprocessing_ms_list"]),
            "hot_postprocessing_mean_ms": mean(hot["postprocessing_ms_list"]),
            "hot_rtt_mean_ms": mean(hot["rtt_ms_list"]),
            "peak_vram_mb": max(row["peak_vram_mb"] for row in run.rows),
        }
    return result


def _ood_suite(inputs, label, *, partial=False):
    suite = {}
    expected = set(product(TASKS, INITIAL_STATES))
    folders = {condition: f"{PHASE3}/{label}/{condition}" for condition in CONDITIONS}
    paths = (
        f"{folder}/{name}"
        for folder in folders.values()
        for name in ("manifest.json", "episodes.jsonl")
    )
    if partial and not inputs.has(*paths):
        return None
    for condition, folder in folders.items():
        run = _load_run(inputs, folder)
        if not _matrix(run.rows, expected, _pair, folder, partial=partial):
            return None
        require(
            run.manifest["model_id"] == MODEL_IDS["pi05"]
            and run.manifest["environment"]["ood_condition"] == condition
            and all(row["mode"] == "sync_chunk" and row["delay_ms"] == 0 for row in run.rows),
            f"Wrong controller, policy or OOD condition in {folder}",
        )
        suite[condition] = run
    first = suite["clean"]
    require(
        all(
            _pairs(run) == _pairs(first)
            and run.manifest["ckpt_rev"] == first.manifest["ckpt_rev"]
            and run.manifest["config"] == first.manifest["config"]
            and run.manifest["environment"]["ood_plan_digest"]
            == first.manifest["environment"]["ood_plan_digest"]
            for run in suite.values()
        ),
        f"Unmatched official state, perturbation plan or checkpoint in {label}",
    )
    return suite


def _paired_delta(reference, changed):
    before, after = (
        {_pair(row): row["success"] for row in run.rows} for run in (reference, changed)
    )
    gains = sum(not before[key] and after[key] for key in before)
    losses = sum(before[key] and not after[key] for key in before)
    return {
        "delta_pp": 100 * (gains - losses) / len(before),
        "paired_gains": gains,
        "paired_losses": losses,
    }


def _curve(inputs, arm, steps):
    rows = inputs.jsonl(f"checkpoints/phase3/{arm}/steps.jsonl", limit=steps + 1)
    if len(rows) < steps + 1:
        return None
    require(
        [r["step"] for r in rows] == list(range(steps + 1)), f"Non-contiguous journal for {arm}"
    )
    training = [{"step": r["step"], "loss": r["loss"]} for r in rows[1:]]
    validation = [
        {"step": r["step"], "loss": r["validation_loss"]} for r in rows if "validation_loss" in r
    ]
    require(
        validation and validation[0]["step"] == 0 and validation[-1]["step"] == steps,
        f"Missing measured validation endpoints for {arm}",
    )
    _numbers([r["loss"] for r in training + validation], f"{arm} loss")
    items = {
        (r["validation_episode"], r["validation_frame"]) for r in rows if "validation_loss" in r
    }
    require(len(items) == 1, f"Held-out item changed within {arm}")
    return {"train": training, "validation": validation}, items.pop()


def _training(inputs, base):
    if not inputs.has(*(f"checkpoints/phase3/{arm}/steps.jsonl" for arm in ARMS)):
        return None
    for level, path in (("formal", "training_formal.json"), ("smoke", "stage31_gate.json")):
        receipt_path = f"reports/phase3/{path}"
        if not inputs.has(receipt_path):
            continue
        receipt = inputs.json(receipt_path)
        steps = receipt["steps"]
        require(
            type(steps) is int
            and steps > 0
            and "A100" in receipt["gpu"]
            and set(receipt["arms"]) == set(ARMS),
            "Expected a completed A100 training receipt for both arms",
        )
        for arm, stats in receipt["arms"].items():
            require(
                stats["steps"] == steps
                and stats["arm"] == arm
                and stats["checkpoint_reloaded"] is True
                and stats["run"]["arm"] == arm
                and stats["run"]["base"] == base
                and stats["run"]["revision"] == receipt["revision"],
                f"Training receipt does not match the base policy or checkpoint for {arm}",
            )
        require(
            len({stats["run"]["data"] for stats in receipt["arms"].values()}) == 1,
            "Training arms used different data plans",
        )
        curves = {arm: _curve(inputs, arm, steps) for arm in ARMS}
        if all(curves.values()):
            require(
                len({item[1] for item in curves.values()}) == 1,
                "Training arms used different held-out items",
            )
            return {
                "level": level,
                "optimizer_steps": steps,
                "git_commit": receipt["revision"],
                "arms": {arm: item[0] for arm, item in curves.items()},
            }
    return None


def _after_training(inputs, baseline, training):
    if training is None or training["level"] != "formal":
        return None
    suites = {arm: _ood_suite(inputs, arm, partial=True) for arm in ARMS}
    if any(suite is None for suite in suites.values()):
        return None
    base = baseline["clean"].manifest["ckpt_rev"]
    results = {}
    for arm, suite in suites.items():
        step = training["optimizer_steps"]
        marker = f"checkpoints/phase3/{arm}/{step}/complete.json"
        if not inputs.has(marker):
            return None
        receipt = inputs.json(marker)
        params = receipt["files"]["params.npz"]["sha256"]
        require(
            re.fullmatch(r"[0-9a-f]{64}", params)
            and receipt["step"] == step
            and receipt["run"]["arm"] == arm
            and receipt["run"]["base"] == base
            and receipt["run"]["revision"] == training["git_commit"],
            f"Invalid formal checkpoint marker for {arm}",
        )
        results[arm] = {}
        for condition, run in suite.items():
            reference = baseline[condition]
            require(
                _pairs(run) == _pairs(reference)
                and run.manifest["config"] == reference.manifest["config"]
                and run.manifest["ckpt_rev"] == f"{base}:{arm}:{params}"
                and run.manifest["git_commit"] == training["git_commit"]
                and run.manifest["environment"]["ood_plan_digest"]
                == reference.manifest["environment"]["ood_plan_digest"],
                f"Post-training observations or checkpoint do not match for {arm}/{condition}",
            )
            results[arm][condition] = {**_score(run.rows), **_paired_delta(reference, run)}
    return results


def phase3(inputs):
    baseline = _ood_suite(inputs, "baseline_pi05")
    base = baseline["clean"].manifest["ckpt_rev"]
    result = {
        condition: {**_score(run.rows), **_paired_delta(baseline["clean"], run)}
        for condition, run in baseline.items()
    }
    training = _training(inputs, base)
    evaluation = _after_training(inputs, baseline, training)
    return {
        "baseline": result,
        "training": training,
        "evaluation": evaluation,
        "status": PENDING if evaluation is None else "complete",
    }


def phase4(inputs):
    run = _load_run(inputs, PHASE4)
    cfg = run.manifest["config"]
    require(
        cfg["task_ids"] == list(TASKS)
        and cfg["init_states"] == list(INITIAL_STATES[:3])
        and cfg["modes"] == list(MODES)
        and cfg["delays_ms"] == list(DELAYS)
        and cfg["control_hz"] == 20
        and cfg["seed"] == 7
        and cfg["max_steps"] == 220
        and run.manifest["model_id"] == MODEL_IDS["pi05"],
        "Phase 4 log does not match the frozen realtime matrix",
    )
    cells = summarize_realtime(run.manifest, run.rows)
    horizons = {row["native_chunk_len"] for row in run.rows}
    delay_ticks = {str(row["delay_ms"]): row["delay_steps"] for row in run.rows}
    require(
        horizons == {10}
        and all(
            row["delay_steps"] * 1000 == row["delay_ms"] * cfg["control_hz"] for row in run.rows
        ),
        "Invalid Phase 4 horizon or delay ticks",
    )
    inference = {"ordinary": [], "guided": []}
    for row in run.rows:
        require(
            len(row["infer_ms_list"]) == len(row["inference_requests"]),
            "Inference samples do not align in Phase 4",
        )
        for timing, request in zip(row["infer_ms_list"], row["inference_requests"]):
            inference["guided" if request["prefix_horizon"] is not None else "ordinary"].append(
                timing
            )
    return {
        "overall": _score(run.rows),
        "by_mode": {mode: _score([r for r in run.rows if r["mode"] == mode]) for mode in MODES},
        "peak_vram_mb": max(row["peak_vram_mb"] for row in run.rows),
        "inference": {key: _latency(values) for key, values in inference.items()},
        "chunk_len": 10,
        "control_hz": cfg["control_hz"],
        "delay_ticks": delay_ticks,
        "cells": cells,
    }


def budget(inputs):
    events = inputs.json(LEDGER)["events"]
    latest = {row["event"]: row for row in events}
    fields = [
        ("phase1_cu", "l4_acceptance_reconciled", "phase_1_cumulative_used_cu"),
        ("phase2_cu", "phase_2_stage_2_2_formal_reconciled", "phase_2_cumulative_displayed_cu"),
        (
            "phase2_formal_cu",
            "phase_2_stage_2_2_formal_reconciled",
            "stage_2_2_cumulative_displayed_cu",
        ),
        ("phase3_baseline_cu", "phase3_stage31_baseline_pi05", "stage_displayed_cu"),
        ("phase4_smoke_cu", "phase4_stage41_l4_smoke", "stage_displayed_cu"),
        ("phase4_formal_cu", "phase4_stage42_l4_formal", "stage_displayed_cu"),
        ("phase4_cu", "phase4_stage42_l4_formal", "phase_4_combined_displayed_cu"),
    ]
    result = {key: latest[event][field] for key, event, field in fields}
    phase3_events = [
        r["stage_displayed_cu"]
        for r in events
        if r["event"].startswith("phase3_") and "stage_displayed_cu" in r
    ]
    _numbers([*result.values(), *phase3_events], "reconciled CU")
    result["phase3_recorded_cu"] = round(sum(phase3_events), 2)
    require(
        round(result["phase4_formal_cu"] + result["phase4_smoke_cu"], 2) == result["phase4_cu"],
        "Phase 4 ledger totals disagree",
    )
    return result


def gather(inputs):
    return {
        "schema_version": 1,
        "phase1": phase1(inputs),
        "phase2": phase2(inputs),
        "phase3": phase3(inputs),
        "phase4": phase4(inputs),
        "budget": budget(inputs),
    }
