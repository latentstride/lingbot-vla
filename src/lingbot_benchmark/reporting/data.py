from __future__ import annotations

import json
import re
from dataclasses import dataclass
from itertools import product
from math import isclose
from statistics import mean

from ..eval.comparison import p95
from ..eval.realtime_report import summarize_realtime
from ..eval.storage import digest, identity
from ..phase3.data import TRAIN_TASKS
from ..phase3.report import mcnemar_exact
from ..protocol import DELAYS, MODES, numeric, require
from ..sim.benchmark import INITIAL_STATES, TASKS

PHASE1 = "runs/phase1-libero-spatial-smoke-v1"
PHASE2 = "runs/phase2-libero-spatial-core-v1"
PHASE3 = "runs/phase3"
PHASE4 = "runs/phase4-libero-spatial-realtime-v1"
LEDGER = "manifests/budget_ledger.json"
TRAINING = "reports/phase3/training_formal.json"
COMPARISON = "reports/phase3/comparison.json"
TRAINING_DATA = "datasets/training/phase3-libero-spatial/dataset_ready.json"
TRAIN_EVENT = "phase3_stage32_l4_train"
EVAL_EVENT = "phase3_stage32_l4_evaluate"
CONDITIONS = ("clean", "pos_shift", "lighting_color", "distractor")
MODE_LABELS = dict(zip(MODES, ("Sync Chunk", "Async TE", "RTC Guided")))
MODEL_IDS = {"pi05": "pi05-openpi", "lingbot": "lingbot-vla-4b-vladrop-libero"}
MODEL_LABELS = {"pi05": "π0.5", "lingbot": "LingBot-VLA"}
ARMS = {"vlm_lora": "Arm A", "expert_only": "Arm B"}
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

    def jsonl(self, path):
        return [json.loads(line) for line in self.bytes(path).splitlines()]


@dataclass(frozen=True)
class Run:
    manifest: dict
    rows: list


def _matrix(rows, expected, key, label):
    actual = [key(row) for row in rows]
    unique = set(actual)
    require(
        len(unique) == len(actual) and unique <= expected,
        f"Duplicate or unexpected episodes in {label}",
    )
    require(unique == expected, f"Incomplete episode matrix in {label}")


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


def _ood_suite(inputs, label, journals):
    suite = {}
    expected = set(product(TASKS, INITIAL_STATES))
    for condition in CONDITIONS:
        folder = f"{PHASE3}/{label}/{condition}"
        run = _load_run(inputs, folder)
        _matrix(run.rows, expected, _pair, folder)
        require(
            run.manifest["model_id"] == MODEL_IDS["pi05"]
            and run.manifest["environment"]["ood_condition"] == condition
            and all(row["mode"] == "sync_chunk" and row["delay_ms"] == 0 for row in run.rows),
            f"Wrong controller, policy or OOD condition in {folder}",
        )
        require(
            journals[condition]
            == {
                "checkpoint": run.manifest["ckpt_rev"],
                "episodes": len(run.rows),
                "sha256": inputs.sources[f"{folder}/episodes.jsonl"],
            },
            f"Journal differs from the accepted comparison for {label}/{condition}",
        )
        suite[condition] = run
    return suite


def _paired_delta(reference, changed, recorded):
    require(_pairs(reference) == _pairs(changed), "Unmatched official states or policy seeds")
    before, after = (
        {_pair(row): row["success"] for row in run.rows} for run in (reference, changed)
    )
    gains = sum(not before[key] and after[key] for key in before)
    losses = sum(before[key] and not after[key] for key in before)
    exact = mcnemar_exact(gains, losses)
    delta = 100 * (gains - losses) / len(before)
    require(
        recorded
        == {
            "episodes": len(before),
            "original_successes": sum(before.values()),
            "changed_successes": sum(after.values()),
            "discordant_gains": gains,
            "discordant_losses": losses,
            "delta_percentage_points": delta,
            "paired_exact_p": exact,
        },
        "Paired results differ from the accepted comparison",
    )
    return {
        "delta_pp": delta,
        "paired_gains": gains,
        "paired_losses": losses,
        "paired_exact_p": exact,
    }


def _training_split(inputs):
    receipt = inputs.json(TRAINING_DATA)
    plan = {key: value for key, value in receipt.items() if key != "verified_files"}
    train, validation = (plan[k] for k in ("train", "validation"))
    require(
        len({row["episode"] for row in train + validation}) == len(train) + len(validation)
        and {row["task"] for row in train}
        == {row["task"] for row in validation}
        == set(TRAIN_TASKS),
        "Invalid Phase 3 demonstration split",
    )
    return plan, {
        "train_demonstrations": len(train),
        "validation_demonstrations": len(validation),
        "training_task_ids": sorted(set(range(len(TASKS) + len(TRAIN_TASKS))) - set(TASKS)),
        "evaluation_task_ids": list(TASKS),
        "initial_states": list(INITIAL_STATES),
    }


def _training_arm(inputs, arm, stats, accepted, steps, split):
    folder = f"checkpoints/phase3/{arm}"
    journal = f"{folder}/steps.jsonl"
    marker = f"{folder}/{steps}/complete.json"
    rows = inputs.jsonl(journal)
    checkpoint = inputs.json(marker)
    evidence = accepted["verification"]
    params = checkpoint["files"]["params.npz"]["sha256"]
    require(
        accepted["training"] == stats
        and accepted["loss_curve"] == rows
        and evidence["journal_sha256"] == inputs.sources[journal]
        and evidence["checkpoints"][str(steps)]["receipt_sha256"] == inputs.sources[marker]
        and evidence["checkpoints"][str(steps)]["verified_on_write"] == checkpoint["files"]
        and checkpoint["run"] == stats["run"]
        and checkpoint["step"] == steps
        and re.fullmatch(r"[0-9a-f]{64}", params),
        f"Training or final checkpoint differs from the accepted comparison for {arm}",
    )
    require(
        [r["step"] for r in rows] == list(range(steps + 1)), f"Non-contiguous journal for {arm}"
    )
    training = [{"step": r["step"], "loss": r["loss"]} for r in rows[1:]]
    val_rows = [r for r in rows if "validation_loss" in r]
    validation = [{"step": r["step"], "loss": r["validation_loss"]} for r in val_rows]
    sample = (evidence["validation_episode"], evidence["validation_frame"])
    train_ids = {r["episode"] for r in split["train"]}
    val_lengths = {r["episode"]: r["length"] for r in split["validation"]}
    require(
        {0, *range(stats["resumed_from"], steps + 1)} <= {r["step"] for r in validation}
        and {(r["validation_episode"], r["validation_frame"]) for r in val_rows} == {sample}
        and 0 <= sample[1] < val_lengths.get(sample[0], 0)
        and all(r["episode"] in train_ids for r in rows[1:]),
        f"Invalid fixed validation sample or training split membership for {arm}",
    )
    _numbers([r["loss"] for r in training + validation], f"{arm} loss")
    durations = _numbers(
        [r["step_seconds"] for r in rows[1:] if not r["process_first_step"]],
        f"{arm} warm step timing",
    )
    latency = mean(durations), p95(durations)
    peak_vram = max(stats["peak_vram_mb"], *(r["vram_mb"] for r in rows[1:]))
    require(
        isclose(latency[0], accepted["hot_mean_step_seconds"], rel_tol=1e-12)
        and latency[1] == accepted["hot_p95_step_seconds"]
        and peak_vram == accepted["peak_observed_vram_mb"],
        f"Training telemetry differs from the accepted comparison for {arm}",
    )
    start, end = validation[0]["loss"], validation[-1]["loss"]
    base = stats["run"]["base"]
    return (
        {
            "train": training,
            "validation": validation,
            "validation_reduction": (start - end) / start,
            "trainable_parameters": sum(
                stats["parameter_counts"][key]
                for key in ("action_head", "action_expert", "vlm_lora")
            ),
            "peak_vram_mb": peak_vram,
            "hot_mean_step_seconds": latency[0],
            "hot_p95_step_seconds": latency[1],
        },
        sample,
        f"{base}:{arm}:{params}",
    )


def _training(inputs, comparison, base):
    receipt = inputs.json(TRAINING)
    steps = receipt["steps"]
    require(
        receipt == comparison["training_controller"]
        and receipt["gpu"] == "NVIDIA L4"
        and steps == comparison["optimizer_steps"] == 200
        and set(receipt["arms"]) == set(ARMS),
        "Expected the accepted 200-step NVIDIA L4 training receipt for both arms",
    )
    split, split_summary = _training_split(inputs)
    arms, checkpoints = {}, {}
    samples = set()
    for arm, stats in receipt["arms"].items():
        require(
            stats["steps"] == steps
            and stats["arm"] == arm
            and stats["gpu"] == receipt["gpu"]
            and stats["checkpoint_reloaded"] is True
            and stats["run"]["arm"] == arm
            and stats["run"]["base"] == base
            and stats["run"]["data"] == identity(split)
            and stats["run"]["revision"] == receipt["checkpoint_revision"],
            f"Training receipt does not match the base, data or checkpoint for {arm}",
        )
        arms[arm], sample, checkpoints[arm] = _training_arm(
            inputs, arm, stats, comparison[arm], steps, split
        )
        samples.add(sample)
    require(len(samples) == 1, "Training arms used different held-out items")
    episode, frame = samples.pop()
    return {
        "optimizer_steps": steps,
        "git_commit": receipt["revision"],
        "checkpoint_revision": receipt["checkpoint_revision"],
        "gpu": receipt["gpu"],
        "gpu_capacity_mb": receipt["capacity_mb"],
        "rate_cu_per_hour": receipt["rate_cu_per_hour"],
        "split": split_summary,
        "validation_sample": {"episode": episode, "frame": frame},
        "arms": arms,
    }, checkpoints


def phase3(inputs):
    comparison = inputs.json(COMPARISON)
    labels = ("baseline_pi05", *ARMS)
    suites = {
        label: _ood_suite(inputs, label, comparison["evaluation_journals"][label])
        for label in labels
    }
    baseline = suites["baseline_pi05"]
    reference = baseline["clean"].manifest
    training, checkpoints = _training(inputs, comparison, reference["ckpt_rev"])
    scores, pooled = {}, {}
    for label, suite in suites.items():
        scores[label] = {}
        for condition, run in suite.items():
            manifest = run.manifest
            require(
                manifest["config"] == reference["config"]
                and manifest["ckpt_rev"] == checkpoints.get(label, reference["ckpt_rev"])
                and (label == "baseline_pi05" or manifest["git_commit"] == training["git_commit"])
                and all(
                    manifest["environment"][key] == reference["environment"][key]
                    for key in (
                        "ood_plan_digest",
                        "libero_rev",
                        "norm_stats_digest",
                        "camera_rotation_degrees",
                    )
                ),
                f"Evaluation protocol or checkpoint differs for {label}/{condition}",
            )
            score = _score(run.rows)
            if label in ARMS:
                score.update(
                    _paired_delta(
                        baseline[condition],
                        run,
                        comparison["baseline_comparison"][label][condition],
                    )
                )
            if condition != "clean":
                score["change_from_clean"] = _paired_delta(
                    suite["clean"], run, comparison["drop_from_clean"][label][condition]
                )
            scores[label][condition] = score
        pooled[label] = {
            "clean": _score(suite["clean"].rows),
            "pooled_ood": _score(
                [row for condition in CONDITIONS[1:] for row in suite[condition].rows]
            ),
        }
        for key, field in (("clean", "clean_id"), ("pooled_ood", "pooled_ood")):
            actual = pooled[label][key]
            accepted = comparison["id_ood_success_rates"][label][field]
            require(
                all(actual[k] == accepted[k] for k in ("successes", "episodes"))
                and actual["success_rate"] == accepted["rate"],
                f"Clean or pooled OOD results differ for {label}",
            )
    return {
        "baseline": scores["baseline_pi05"],
        "training": training,
        "evaluation": {arm: scores[arm] for arm in ARMS},
        "arm_a_vs_b": {
            condition: _paired_delta(
                suites["expert_only"][condition],
                suites["vlm_lora"][condition],
                comparison["arm_a_vs_b"][condition],
            )
            for condition in CONDITIONS
        },
        "summary": pooled,
        "status": "complete",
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
    ledger = inputs.json(LEDGER)
    events = ledger["events"]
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
        ("phase3_formal_train_cu", TRAIN_EVENT, "stage_cumulative_displayed_cu"),
        ("phase3_formal_eval_cu", EVAL_EVENT, "stage_displayed_cu"),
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
    closing = latest[EVAL_EVENT]
    require(
        events[-1] == closing
        and closing["status"] == latest[TRAIN_EVENT]["status"] == "completed"
        and closing["active_sessions"] == 0
        and closing["comparison_sha256"]["comparison.json"] == inputs.sources[COMPARISON]
        and closing["training_formal_sha256"]
        == latest[TRAIN_EVENT]["training_formal_sha256"]
        == inputs.sources[TRAINING],
        "Final zero-session ledger or Phase 3 report digests disagree",
    )
    start, end, limit = _numbers(
        [
            ledger["baseline_balance_cu"],
            closing["available_cu"],
            ledger["phase_1_to_4_planned_max_cu"],
        ],
        "project balances or planned limit",
    )
    total = round(start - end, 2)
    recorded = sum(
        result[key] for key in ("phase1_cu", "phase2_cu", "phase3_recorded_cu", "phase4_cu")
    )
    require(0 <= round(total - recorded, 2) and total <= limit, "Invalid project ledger totals")
    result.update(
        planned_limit_cu=limit,
        displayed_total_cu=total,
        unattributed_cu=round(total - recorded, 2),
    )
    return result


def gather(inputs):
    return {
        "schema_version": 2,
        "phase1": phase1(inputs),
        "phase2": phase2(inputs),
        "phase3": phase3(inputs),
        "phase4": phase4(inputs),
        "budget": budget(inputs),
    }
