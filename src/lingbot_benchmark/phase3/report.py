from __future__ import annotations

import json
import math
from pathlib import Path

from ..eval.comparison import load_run, p95
from ..eval.storage import atomic_write, digest, json_bytes
from ..protocol import require
from ..sim.ood import CONDITIONS, CORE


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
    n = gains + losses
    exact = min(1, 2 * sum(math.comb(n, i) for i in range(min(gains, losses) + 1)) / 2**n)
    return {
        "episodes": len(left),
        "original_successes": left_rate,
        "changed_successes": right_rate,
        "discordant_gains": gains,
        "discordant_losses": losses,
        "delta_percentage_points": 100 * (right_rate - left_rate) / len(left),
        "paired_exact_p": exact,
    }


def baseline_gate(root):
    suite = load_suite(root)
    axes = {axis: compare(suite["clean"], suite[axis], same_axis=False) for axis in CONDITIONS[1:]}
    return {
        "axes": axes,
        "eligible_drop": any(data["delta_percentage_points"] <= -12 for data in axes.values()),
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
    result = {
        "schema_version": 1,
        "optimizer_steps": steps,
        "baseline_comparison": paired,
        "arm_a_vs_b": ab,
    }
    report = project / "reports/phase3"
    report.mkdir(parents=True, exist_ok=True)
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
        updates = records[1:]
        hot = [row["step_seconds"] for row in updates if not row["process_first_step"]]
        result[arm] = {
            "training": training,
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
        "| A100 arm | Trainable parameters | Hot mean / P95 s per step | Sampled peak MB |",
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
    lines.extend(["", "[Training and validation loss](loss-curves.png)", ""])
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
