from __future__ import annotations

import json
from collections import defaultdict
from itertools import product
from math import fsum
from os.path import relpath
from statistics import mean

from ..protocol import DELAYS, MODES, require
from .comparison import load_run, p95
from .storage import atomic_write, json_bytes


def _mean(values):
    values = [value for value in values if value is not None]
    return mean(values) if values else None


def cell_metrics(rows):
    successes = [row for row in rows if row["success"]]
    ages = [age for row in rows for age in row["observation_age_ms_list"]]
    inference = [sample for row in rows for sample in row["infer_ms_list"]]
    peaks = [row["peak_vram_mb"] for row in rows if row["peak_vram_mb"] is not None]
    return {
        "episodes": len(rows),
        "successes": len(successes),
        "success_rate": len(successes) / len(rows),
        "mean_completion_steps": _mean(row["steps"] for row in successes),
        "mean_episode_steps": mean(row["steps"] for row in rows),
        "mean_sim_time_s": mean(row["sim_time_s"] for row in rows),
        "total_sim_time_s": fsum(row["sim_time_s"] for row in rows),
        "mean_tcp_jerk_rms_m_s3": _mean(row["jerk_rms_m_s3"] for row in rows),
        "mean_control_delta_rms": _mean(row["control_delta_rms"] for row in rows),
        "mean_hold_steps": mean(row["hold_steps"] for row in rows),
        "total_hold_steps": sum(row["hold_steps"] for row in rows),
        "mean_missed_deadlines": mean(row["missed_deadlines"] for row in rows),
        "total_missed_deadlines": sum(row["missed_deadlines"] for row in rows),
        "mean_observation_age_ms": _mean(ages),
        "p95_observation_age_ms": p95(ages) if ages else None,
        "mean_inference_ms": _mean(inference),
        "p95_inference_ms": p95(inference) if inference else None,
        "peak_vram_mb": max(peaks) if peaks else None,
    }


def summarize_realtime(manifest, records):
    config = manifest["config"]
    expected = set(product(config["task_ids"], config["init_states"], MODES, DELAYS))
    cells = defaultdict(list)
    starts = defaultdict(set)
    observed = set()
    for row in records:
        pair = (row["task_id"], row["init_state_index"])
        cell = (row["mode"], row["delay_ms"])
        observed.add(pair + cell)
        cells[cell].append(row)
        starts[pair].add((row["init_state_digest"], row["bddl_digest"], row["policy_seed"]))
        require(
            type(row["success"]) is bool
            and row["control_hz"] == config["control_hz"]
            and row["seed"] == config["seed"]
            and row["max_steps"] == config["max_steps"]
            and row["ckpt_rev"] == manifest["ckpt_rev"]
            and row["model_id"] == manifest["model_id"]
            and row["git_commit"] == manifest["git_commit"],
            "Phase 4 episode differs from the verified run settings",
        )
    require(
        expected == observed and len(records) == len(expected),
        "Incomplete or duplicate Phase 4 matrix",
    )
    require(
        all(len(values) == 1 for values in starts.values()), "Phase 4 initial conditions differ"
    )
    return [
        {"mode": mode, "delay_ms": delay, **cell_metrics(cells[mode, delay])}
        for mode, delay in product(MODES, DELAYS)
    ]


def realtime_report(root, output):
    manifest, rows = load_run(root)
    cells = summarize_realtime(manifest, rows)
    comparison_path = root / "comparisons.json"
    videos = json.loads(comparison_path.read_text()) if comparison_path.is_file() else []
    result = {
        "schema_version": 1,
        "run_id": manifest["run_id"],
        "git_commit": manifest["git_commit"],
        "model_id": manifest["model_id"],
        "ckpt_rev": manifest["ckpt_rev"],
        "dtype": manifest["dtype"],
        "config": manifest["config"],
        "cells": cells,
        "comparisons": [
            {**video, "path": relpath(root / video["path"], output.parent)} for video in videos
        ],
    }

    def fmt(value, precision=2):
        return "—" if value is None else f"{value:.{precision}f}"

    lines = [
        "# Phase 4 · LIBERO-Spatial real-time control",
        "",
        f"Model `{manifest['model_id']}`, checkpoint `{manifest['ckpt_rev']}`, {manifest['dtype']}.",
        f"Git revision `{manifest['git_commit']}`. Evaluated {len(rows)} matched episodes.",
        "Completion steps average successful episodes. Simulated time includes hold ticks.",
        "Observation age averages action ticks with a policy proposal.",
        "",
        "| Mode | Delay (ms) | Success | Completion steps | Episode steps | Mean / total sim (s) | TCP jerk (m/s³) | OSC delta RMS | Holds/ep. | Missed/ep. | Age (ms) | Inference mean / P95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in cells:
        lines.append(
            f"| {row['mode']} | {row['delay_ms']} | {row['success_rate']:.1%} "
            f"({row['successes']}/{row['episodes']}) | {fmt(row['mean_completion_steps'])} | "
            f"{fmt(row['mean_episode_steps'])} | {fmt(row['mean_sim_time_s'])} / "
            f"{fmt(row['total_sim_time_s'])} | {fmt(row['mean_tcp_jerk_rms_m_s3'])} | "
            f"{fmt(row['mean_control_delta_rms'], 4)} | {fmt(row['mean_hold_steps'])} | "
            f"{fmt(row['mean_missed_deadlines'])} | {fmt(row['mean_observation_age_ms'])} | "
            f"{fmt(row['mean_inference_ms'])} / {fmt(row['p95_inference_ms'])} |"
        )
    for video in result["comparisons"]:
        lines.extend(
            (
                "",
                f"[Task {video['task_id']}, init {video['init_state_index']}, "
                f"{video['delay_ms']} ms MP4]({video['path']})",
            )
        )
    atomic_write(output.with_suffix(".json"), json_bytes(result))
    atomic_write(output.with_suffix(".md"), ("\n".join(lines) + "\n").encode())
    return result
