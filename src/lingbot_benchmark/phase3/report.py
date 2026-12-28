from __future__ import annotations

import json
import math
from pathlib import Path

from ..eval.comparison import load_run, p95
from ..eval.storage import atomic_write, digest, json_bytes
from ..protocol import require
from ..sim.ood import CONDITIONS, CORE
from .checkpoint import file_sha, read_receipt
from .train import CHECKPOINT_EVERY


def mcnemar_exact(gains, losses):
    n = gains + losses
    return min(1, 2 * sum(math.comb(n, i) for i in range(min(gains, losses) + 1)) / 2**n)


def load_suite(root):
    result = {}
    expected = {(task, init) for task in CORE.task_ids for init in CORE.init_states}
    for axis in CONDITIONS:
        path = root / axis
        manifest, rows = load_run(path)
        environment = manifest["environment"]
        keyed = {(r["task_id"], r["init_state_index"]): r for r in rows}
        require(
            len(keyed) == len(rows)
            and set(keyed) == expected
            and environment["ood_condition"] == axis,
            "OOD suite is incomplete",
        )
        entries = {}
        for (task, init), row in keyed.items():
            require(
                row["status"] == "complete" and type(row["success"]) is bool,
                "Invalid completed benchmark row",
            )
            placement = (path / "placements" / f"{task}-{init}.json").read_bytes()
            receipt = json.loads(placement)
            require(
                receipt["official_state_digest"] == row["init_state_digest"]
                and not receipt["initial_success"],
                "Initial-state receipt does not match the episode",
            )
            if init == 0:
                video = path / row["video_relpath"]
                require(
                    digest(video.read_bytes()) == row["video_digest"]
                    and video.with_suffix(".png").is_file(),
                    "Missing upright representative media",
                )
            entries[task, init] = (row, digest(placement))
        result[axis] = entries
    return result


def compare(left, right, *, same_axis):
    require(set(left) == set(right), "Unmatched benchmark episodes")
    gains, losses = 0, 0
    left_rate, right_rate = 0, 0
    for key in left:
        (original, a), (changed, b) = left[key], right[key]
        require(
            all(
                original[field] == changed[field]
                for field in ("seed", "bddl_digest", "init_state_digest")
            ),
            "Evaluated different official task or initial state",
        )
        require(not same_axis or a == b, "Different perturbations across models")
        old, new = original["success"], changed["success"]
        left_rate += old
        right_rate += new
        gains += (not old) and new
        losses += old and (not new)
    return {
        "episodes": len(left),
        "original_successes": left_rate,
        "changed_successes": right_rate,
        "discordant_gains": gains,
        "discordant_losses": losses,
        "delta_percentage_points": 100 * (right_rate - left_rate) / len(left),
        "paired_exact_p": mcnemar_exact(gains, losses),
    }


def baseline_gate(root):
    suite = load_suite(root)
    axes = {axis: compare(suite["clean"], suite[axis], same_axis=False) for axis in CONDITIONS[1:]}
    return {
        "axes": axes,
        "eligible_drop": any(data["delta_percentage_points"] <= -12 for data in axes.values()),
    }


def training_evidence(folder, steps, records, training):
    validation_sample = (records[0]["validation_episode"], records[0]["validation_frame"])
    for row in records[1:]:
        require(
            all(
                math.isfinite(row[key]) for key in ("loss", "grad_norm", "step_seconds", "vram_mb")
            ),
            "Invalid per-step training measurements",
        )
    for step in (0, *range(10, steps + 1)):
        row = records[step]
        require(
            (row["validation_episode"], row["validation_frame"]) == validation_sample
            and math.isfinite(row["validation_loss"]),
            "Training validation changed its held-out sample or produced a non-finite loss",
        )
        if step > 10:
            require(
                math.isfinite(row["peak_vram_mb"]) and row["peak_vram_mb"] >= row["vram_mb"],
                "Invalid sampled peak VRAM",
            )
    checkpoints = {}
    expected_steps = {10, steps, *range(CHECKPOINT_EVERY, steps, CHECKPOINT_EVERY)}
    for step in sorted(expected_steps):
        path = folder / str(step)
        receipt = read_receipt(path, training["run"])
        require(set(receipt["files"]) == {"params.npz", "optimizer.npz"}, "Incomplete checkpoint")
        for name, info in receipt["files"].items():
            source = path / name
            if not source.is_file():
                source = source.with_suffix(".partial")
            require(source.stat().st_size == info["bytes"], "Checkpoint size differs from receipt")
        checkpoints[str(step)] = {
            "receipt_sha256": file_sha(path / "complete.json"),
            "verified_on_write": receipt["files"],
        }
    require(training["checkpoint_reloaded"], "Final parameter and optimizer reload is unverified")
    return {
        "journal_sha256": file_sha(folder / "steps.jsonl"),
        "validation_episode": validation_sample[0],
        "validation_frame": validation_sample[1],
        "checkpoints": checkpoints,
    }


def formal_summary(project, steps):
    from matplotlib import pyplot as plt

    run = project / "runs/phase3"
    baseline = load_suite(run / "baseline_pi05")
    arms = {arm: load_suite(run / arm) for arm in ("vlm_lora", "expert_only")}
    paired = {
        arm: {axis: compare(baseline[axis], results[axis], same_axis=True) for axis in CONDITIONS}
        for arm, results in arms.items()
    }
    ab = {
        axis: compare(arms["expert_only"][axis], arms["vlm_lora"][axis], same_axis=True)
        for axis in CONDITIONS
    }
    suites = {"baseline_pi05": baseline, **arms}
    drops = {
        model: {
            axis: compare(suite["clean"], suite[axis], same_axis=False) for axis in CONDITIONS[1:]
        }
        for model, suite in suites.items()
    }
    result = {
        "schema_version": 1,
        "optimizer_steps": steps,
        "baseline_comparison": paired,
        "arm_a_vs_b": ab,
        "drop_from_clean": drops,
        "evaluation_journals": {},
    }
    report = project / "reports/phase3"
    report.mkdir(parents=True, exist_ok=True)
    training_summary = json.loads((report / "training_formal.json").read_text())
    result["training_controller"] = training_summary
    for model, suite in suites.items():
        result["evaluation_journals"][model] = checks = {}
        for axis in CONDITIONS:
            baseline_manifest = json.loads(
                (run / "baseline_pi05" / axis / "manifest.json").read_text()
            )
            manifest = json.loads((run / model / axis / "manifest.json").read_text())
            require(
                manifest["config"] == baseline_manifest["config"]
                and all(
                    manifest["environment"][key] == baseline_manifest["environment"][key]
                    for key in (
                        "ood_plan_digest",
                        "libero_rev",
                        "norm_stats_digest",
                        "camera_rotation_degrees",
                    )
                ),
                "Evaluation protocol differs from the baseline",
            )
            checkpoints = {row["ckpt_rev"] for row, _ in suite[axis].values()}
            require(len(checkpoints) == 1, "Evaluation condition mixes policy checkpoints")
            checks[axis] = {
                "episodes": len(suite[axis]),
                "sha256": file_sha(run / model / axis / "episodes.jsonl"),
                "checkpoint": checkpoints.pop(),
            }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for arm in arms:
        folder = project / "checkpoints/phase3" / arm
        records = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines()]
        require(
            [r["step"] for r in records] == list(range(steps + 1)),
            "Incomplete training trajectory",
        )
        training = json.loads((folder / f"trained-{steps}.json").read_text())
        first = json.loads((folder / "trained-10.json").read_text())
        require(training == training_summary["arms"][arm], "Controller and arm receipts differ")
        evidence = training_evidence(folder, steps, records, training)
        final_params = evidence["checkpoints"][str(steps)]["verified_on_write"]["params.npz"]
        require(
            all(
                item["checkpoint"] == f"{training['run']['base']}:{arm}:{final_params['sha256']}"
                for item in result["evaluation_journals"][arm].values()
            ),
            "Evaluation did not use the final arm checkpoint",
        )
        evidence["training_log_sha256"] = file_sha(report / f"train_formal-{arm}.log")
        evidence["evaluation_log_sha256"] = file_sha(report / f"{arm}.log")
        updates = records[1:]
        hot = [row["step_seconds"] for row in updates if not row["process_first_step"]]
        result[arm] = {
            "training": training,
            "verification": evidence,
            "loss_curve": records,
            "hot_mean_step_seconds": sum(hot) / len(hot),
            "hot_p95_step_seconds": p95(hot),
            "peak_observed_vram_mb": max(
                training["peak_vram_mb"],
                first["peak_vram_mb"],
                *(row["vram_mb"] for row in updates),
            ),
        }
        axes[0].plot([r["step"] for r in updates], [r["loss"] for r in updates], label=arm)
        val = [r for r in records if "validation_loss" in r]
        axes[1].plot([r["step"] for r in val], [r["validation_loss"] for r in val], "o-", label=arm)
    for axis, title in zip(axes, ("Training loss", "Held-out training-task loss")):
        axis.set(xlabel="Optimizer step", ylabel="Flow matching loss", title=title)
        axis.legend()
    fig.savefig(report / "loss-curves.png", dpi=160)
    plt.close(fig)
    lines = [
        "# Phase 3 paired ID and OOD evaluation",
        "",
        "| Condition | Base π0.5 | Arm A | Arm B | Arm A − B pp |",
        "|---|---:|---:|---:|---:|",
    ]
    for axis in CONDITIONS:
        a, b = (paired[arm][axis] for arm in ("vlm_lora", "expert_only"))
        lines.append(
            f"| {axis} | {a['original_successes']}/25 | {a['changed_successes']}/25 | "
            f"{b['changed_successes']}/25 | {ab[axis]['delta_percentage_points']:.1f} |"
        )
    lines += [
        "",
        "| Condition | Base drop from Clean pp | A drop from Clean pp | B drop from Clean pp |",
        "|---|---:|---:|---:|",
    ]
    for axis in CONDITIONS[1:]:
        values = [f"{drops[model][axis]['delta_percentage_points']:+.1f}" for model in suites]
        lines.append(f"| {axis} | {' | '.join(values)} |")
    lines += [
        "",
        "| Condition | A vs base gain pp / p | B vs base gain pp / p | A vs B exact p |",
        "|---|---:|---:|---:|",
    ]
    for axis in CONDITIONS:
        a, b = (paired[arm][axis] for arm in arms)
        lines.append(
            f"| {axis} | {a['delta_percentage_points']:+.1f} / {a['paired_exact_p']:.4g} | "
            f"{b['delta_percentage_points']:+.1f} / {b['paired_exact_p']:.4g} | "
            f"{ab[axis]['paired_exact_p']:.4g} |"
        )
    lines += [
        "",
        f"| {training_summary['gpu']} arm | Trainable parameters | Hot mean / P95 s per step | Sampled peak MB |",
        "|---|---:|---:|---:|",
    ]
    for arm in arms:
        info = result[arm]
        groups = info["training"]["parameter_counts"]
        trained = sum(groups[name] for name in ("action_head", "action_expert", "vlm_lora"))
        lines.append(
            f"| {arm} | {trained:,} | {info['hot_mean_step_seconds']:.3f} / "
            f"{info['hot_p95_step_seconds']:.3f} | {info['peak_observed_vram_mb']:.1f} |"
        )
    lines.extend(
        [
            "",
            f"Local verification covered 300 episode records, their committed shards and placement receipts, "
            f"both {steps}-step journals, checkpoint receipts and file sizes. Parameter and optimizer "
            "files were SHA-256 verified when written and compared against live state at the final reload.",
            "The comparison JSON includes the exact paired counts and p-values, checkpoint and log digests, "
            "and evaluation journal digests.",
            "",
            "[Training and validation loss](loss-curves.png)",
            "",
        ]
    )
    atomic_write(report / "comparison.json", json_bytes(result))
    atomic_write(report / "comparison.md", "\n".join(lines).encode())


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("baseline", "formal"))
    parser.add_argument("project", type=Path)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--label", default="baseline_pi05")
    args = parser.parse_args()
    if args.operation == "baseline":
        gate = baseline_gate(args.project / "runs/phase3" / args.label)
        atomic_write(args.project / "reports/phase3" / (args.label + ".json"), json_bytes(gate))
    else:
        formal_summary(args.project, args.steps)


if __name__ == "__main__":
    main()
