from __future__ import annotations

import json
import math
from statistics import mean

from ..protocol import numeric, require
from ..sim.benchmark import INITIAL_STATES, TASKS
from .storage import EpisodeStore, atomic_write, json_bytes


def p95(values):
    require(values and all(numeric(x) and x >= 0 for x in values), "Missing latency samples")
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def load_run(root):
    manifest = json.loads((root / "manifest.json").read_text())
    records = [json.loads(line) for line in (root / "episodes.jsonl").read_text().splitlines()]
    store = EpisodeStore(root, manifest)
    require(
        len({r["episode_id"] for r in records}) == len(records)
        and all(store.load(r["episode_id"]) == r for r in records),
        "Invalid or duplicate benchmark episode",
    )
    return manifest, records


def summarize(manifest, records):
    def metrics(rows):
        times = [value for row in rows for value in row["infer_ms_list"]]
        percentile = p95(times)
        return {
            "episodes": len(rows),
            "successes": sum(row["success"] is True for row in rows),
            "success_rate": mean(row["success"] for row in rows),
            "mean_steps": mean(row["steps"] for row in rows),
            "inference_samples": len(times),
            "mean_inference_ms": mean(times),
            "p95_inference_ms": percentile,
            "peak_vram_mb": max(row["peak_vram_mb"] for row in rows),
        }

    config, environment = manifest["config"], manifest["environment"]
    states = config["init_states"]
    expected = {(task, init) for task in TASKS for init in states}
    observed = {(r["task_id"], r["init_state_index"]) for r in records}
    require(
        config["task_ids"] == list(TASKS)
        and states in (list(INITIAL_STATES), list(INITIAL_STATES[:3]))
        and len(records) == len(expected)
        and expected == observed
        and all(r["status"] == "complete" and type(r["success"]) is bool for r in records)
        and all(
            r["gpu_name"] in ("L4", "NVIDIA L4") and numeric(r["peak_vram_mb"]) for r in records
        )
        and all(r["video_relpath"] for r in records if r["init_state_index"] == 0),
        "Comparison requires a complete matched Phase 2 hardware evaluation",
    )
    chunk_lengths = {row["native_chunk_len"] for row in records}
    require(len(chunk_lengths) == 1, "Native chunk length changed within the benchmark")
    return {
        "model_id": manifest["model_id"],
        "checkpoint": environment["checkpoint"],
        "ckpt_rev": manifest["ckpt_rev"],
        "provenance": environment["provenance"],
        "dtype": manifest["dtype"],
        "chunk_len": chunk_lengths.pop(),
        "replan_steps": config["replan_steps"],
        "control_hz": config["control_hz"],
        "git_commit": manifest["git_commit"],
        "overall": metrics(records),
        "tasks": [
            {
                "task_id": task,
                **metrics([r for r in records if r["task_id"] == task]),
                "video_relpath": next(
                    row["video_relpath"]
                    for row in records
                    if row["task_id"] == task and row["init_state_index"] == 0
                ),
            }
            for task in TASKS
        ],
    }


def comparison(pi05_root, lingbot_root, report_base):
    pi_manifest, pi_rows = load_run(pi05_root)
    ling_manifest, ling_rows = load_run(lingbot_root)
    require(
        (pi_manifest["model_id"], ling_manifest["model_id"])
        == ("pi05-openpi", "lingbot-vla-4b-vladrop-libero")
        and pi_manifest["config"] == ling_manifest["config"]
        and pi_manifest["git_commit"] == ling_manifest["git_commit"]
        and {
            (row["task_id"], row["init_state_index"], row["init_state_digest"], row["bddl_digest"])
            for row in pi_rows
        }
        == {
            (row["task_id"], row["init_state_index"], row["init_state_digest"], row["bddl_digest"])
            for row in ling_rows
        },
        "The two models used different benchmark inputs or source revisions",
    )
    models = [summarize(pi_manifest, pi_rows), summarize(ling_manifest, ling_rows)]
    config = pi_manifest["config"]
    result = {"schema_version": 1, "config": config, "p95_method": "nearest rank", "models": models}
    markdown = [
        "# Phase 2 · LIBERO-Spatial model comparison",
        "",
        f"Task IDs {config['task_ids']}, initial states {config['init_states']}, seed {config['seed']}.",
        "Control frequency is simulator frequency. Latency covers synchronized model inference.",
        "Peak VRAM is sampled whole-device memory in decimal MB.",
        "",
        "| Model | Precision | Native chunk | Replan | Hz | Success | Mean steps | Mean / P95 ms | Peak MB | Git commit |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in models:
        row = item["overall"]
        markdown.append(
            f"| {item['model_id']} | {item['dtype']} | {item['chunk_len']} | {item['replan_steps']} | "
            f"{item['control_hz']} | {row['success_rate']:.1%} ({row['successes']}/{row['episodes']}) | "
            f"{row['mean_steps']:.2f} | {row['mean_inference_ms']:.2f} / {row['p95_inference_ms']:.2f} | "
            f"{row['peak_vram_mb']:.2f} | `{item['git_commit']}` |"
        )
    for item, root in zip(models, (pi05_root, lingbot_root)):
        from os.path import relpath

        markdown.extend(
            [
                "",
                f"## {item['model_id']}",
                "",
                f"{item['provenance']}. Weights `{item['checkpoint']}` at `{item['ckpt_rev']}`.",
                "",
                "| Task | Success | Mean steps | Mean / P95 ms | Peak MB | Video |",
                "|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in item["tasks"]:
            link = relpath(root / row["video_relpath"], report_base.parent)
            markdown.append(
                f"| {row['task_id']} | {row['success_rate']:.1%} ({row['successes']}/{row['episodes']}) | "
                f"{row['mean_steps']:.2f} | {row['mean_inference_ms']:.2f} / {row['p95_inference_ms']:.2f} | "
                f"{row['peak_vram_mb']:.2f} | [init 0]({link}) |"
            )
    atomic_write(report_base.with_suffix(".json"), json_bytes(result))
    atomic_write(report_base.with_suffix(".md"), ("\n".join(markdown) + "\n").encode())
    return result
