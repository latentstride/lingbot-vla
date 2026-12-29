from __future__ import annotations

import json
import math
import runpy
import shutil
import subprocess
from io import BytesIO
from itertools import product
from pathlib import Path
from statistics import mean

import pytest
from PIL import Image, PngImagePlugin

from lingbot_benchmark.eval.storage import digest, identity
from lingbot_benchmark.phase3.data import TRAIN_TASKS
from lingbot_benchmark.protocol import DELAYS, MODES
from lingbot_benchmark.reporting import figures
from lingbot_benchmark.reporting.data import (
    ARMS,
    COMPARISON,
    CONDITIONS,
    EVAL_EVENT,
    GIF_TASKS,
    LEDGER,
    MODEL_IDS,
    PHASE1,
    PHASE2,
    PHASE3,
    PHASE4,
    TRAIN_EVENT,
    TRAINING,
    TRAINING_DATA,
    Inputs,
    gather,
)
from lingbot_benchmark.reporting.markdown import END, START
from lingbot_benchmark.reporting.media import GIF_LIMIT, check_gif, export_gif
from lingbot_benchmark.reporting.pipeline import ASSETS, SUMMARY, generate
from lingbot_benchmark.sim.benchmark import INITIAL_STATES, TASKS

REPO = Path(__file__).resolve().parents[1]
BASE = "fixture-pi05-checkpoint"
PARAMS = {"vlm_lora": "a" * 64, "expert_only": "b" * 64}


def _json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")


def _jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _run(root, folder, kind, *, model="pi05", condition=None, arm=None):
    """Synthetic fixture only. Reproduce the field names and matrix of the real journals."""
    tasks, starts = (0,), (0, 1)
    modes, delays, max_steps, ckpt = ("sync_chunk",), (0,), 30, BASE
    if kind != "smoke":
        tasks, starts, max_steps = TASKS, INITIAL_STATES, 220
    if kind == "realtime":
        modes, delays, starts = MODES, DELAYS, INITIAL_STATES[:3]
    if arm:
        ckpt = f"{BASE}:{arm}:{PARAMS[arm]}"
    config = {
        "control_hz": 20,
        "seed": 7,
        "task_ids": tasks,
        "init_states": starts,
        "modes": modes,
        "delays_ms": delays,
        "max_steps": max_steps,
        "smoke": kind == "smoke",
    }
    fields = {
        "run_id": identity(folder),
        "config_digest": identity(config),
        "git_commit": "synthetic-test-revision",
        "model_id": MODEL_IDS[model],
        "ckpt_rev": ckpt,
        "dtype": "bfloat16",
    }
    revision = {
        **fields,
        "environment": {
            "device": "NVIDIA L4",
            "render_backend": "egl",
            "gl_vendor": "NVIDIA fixture",
            "gl_renderer": "test renderer",
            "ood_condition": condition,
            "ood_plan_digest": "fixture-plan",
            "libero_rev": "fixture-libero",
            "norm_stats_digest": "fixture-norm-stats",
            "camera_rotation_degrees": 180,
        },
        "config": config,
    }
    rows = []
    for task, init, mode, delay in product(tasks, starts, modes, delays):
        has_goal = init < 4 if model == "lingbot" else True
        if arm == "expert_only":
            has_goal = init < 3 if condition == "pos_shift" else init < 4
        elif condition == "pos_shift" and arm is None:
            has_goal = init < 4
        if kind == "realtime":
            has_goal = delay < 300 or init < MODES.index(mode)
        steps = max_steps if kind == "smoke" or not has_goal else 80 + task + init + delay // 10
        ms = 23 + task + DELAYS.index(delay)
        rows.append(
            {
                **fields,
                "episode_id": identity([folder, task, init, mode, delay]),
                "task_id": task,
                "init_state_index": init,
                "init_state_digest": identity([task, init]),
                "bddl_digest": identity(task),
                "policy_seed": task + init,
                "gpu_name": "NVIDIA L4",
                "mode": mode,
                "delay_ms": delay,
                "delay_steps": delay // 50,
                "control_hz": 20,
                "max_steps": max_steps,
                "seed": 7,
                "steps": steps,
                "warmup_steps": 10,
                "episode_wall_ms": float(steps * 10),
                "sim_time_s": steps / 20,
                "status": "smoke_only" if kind == "smoke" else "complete",
                "success": None if kind == "smoke" else has_goal,
                "termination_reason": "smoke_limit",
                "native_chunk_len": 10 if model == "pi05" else 50,
                "peak_vram_mb": 3456.0 + init + task,
                "infer_ms_list": [9000 if not rows else ms, ms + 3],
                "preprocessing_ms_list": [ms / 2, ms / 3],
                "postprocessing_ms_list": [1, 2],
                "rtt_ms_list": [10000 if not rows else ms * 2, ms * 3],
                "inference_requests": [
                    {"prefix_horizon": None},
                    {"prefix_horizon": 4 if mode == "rtc_guided" else None},
                ],
                "jerk_rms_m_s3": 5.0 + delay / 50 + init,
                "control_delta_rms": 0.13 + task / 100,
                "hold_steps": delay // 50 + init,
                "missed_deadlines": delay // 300,
                "observation_age_ms_list": [0, delay],
            }
        )
    _json(root / folder / "manifest.json", revision)
    _jsonl(root / folder / "episodes.jsonl", rows)


def _animated_bytes(*, comment=None):
    out = BytesIO()
    first = Image.new("RGB", (16, 16), "red")
    second = Image.new("RGB", (16, 16), "blue")
    first.save(
        out, "GIF", save_all=True, append_images=[second], loop=0, duration=100, comment=comment
    )
    return out.getvalue()


@pytest.fixture
def logs(tmp_path):
    root = tmp_path / "synthetic"
    repo = tmp_path / "repo"
    _run(root, PHASE1, "smoke")
    for model in MODEL_IDS:
        _run(root, f"{PHASE2}/{model}", "nominal", model=model)
    for condition in CONDITIONS:
        _run(root, f"{PHASE3}/baseline_pi05/{condition}", "nominal", condition=condition)
    _run(root, PHASE4, "realtime")
    comparisons = []
    (root / PHASE4 / "comparisons").mkdir()
    for task in GIF_TASKS:
        path = f"comparisons/task-{task}-init-0-delay-200ms.mp4"
        movie = f"synthetic input to mocked video encoder {task}".encode()
        (root / PHASE4 / path).write_bytes(movie)
        comparisons.append(
            {
                "task_id": task,
                "init_state_index": 0,
                "delay_ms": 200,
                "path": path,
                "sha256": digest(movie),
            }
        )
    _json(root / PHASE4 / "comparisons.json", comparisons)
    _formal_files(root)
    training_sha = digest((root / TRAINING).read_bytes())
    _json(
        root / LEDGER,
        {
            "baseline_balance_cu": 10,
            "phase_1_to_4_planned_max_cu": 9,
            "events": [
                {"event": "l4_acceptance_reconciled", "phase_1_cumulative_used_cu": 0.1},
                {
                    "event": "phase_2_stage_2_2_formal_reconciled",
                    "phase_2_cumulative_displayed_cu": 0.2,
                    "stage_2_2_cumulative_displayed_cu": 0.15,
                },
                {"event": "phase3_stage31_baseline_pi05", "stage_displayed_cu": 0.3},
                {"event": "phase3_stage31_a100_availability_probe", "stage_displayed_cu": 0.02},
                {"event": "phase4_stage41_l4_smoke", "stage_displayed_cu": 0.1},
                {
                    "event": "phase4_stage42_l4_formal",
                    "stage_displayed_cu": 0.4,
                    "phase_4_combined_displayed_cu": 0.5,
                },
                {
                    "event": TRAIN_EVENT,
                    "status": "completed",
                    "stage_displayed_cu": 0.4,
                    "stage_cumulative_displayed_cu": 0.4,
                    "training_formal_sha256": training_sha,
                },
                {
                    "event": EVAL_EVENT,
                    "status": "completed",
                    "stage_displayed_cu": 0.5,
                    "training_formal_sha256": training_sha,
                    "comparison_sha256": {
                        "comparison.json": digest((root / COMPARISON).read_bytes())
                    },
                    "active_sessions": 0,
                    "available_cu": 7.8,
                },
            ],
        },
    )
    repo.mkdir()
    (repo / "README.md").write_text(f"# Synthetic fixture\n\n{START}\n{END}\n", encoding="utf-8")
    return root, repo


def _fake_gifs(source, destination, _):
    assert source.read_bytes().startswith(b"synthetic input")
    destination.write_bytes(_animated_bytes())


def _formal_files(root):
    steps = 200
    plan = {
        "train": [{"episode": e, "task": task, "length": 20} for e, task in enumerate(TRAIN_TASKS)],
        "validation": [
            {"episode": e + 10, "task": task, "length": 20} for e, task in enumerate(TRAIN_TASKS)
        ],
    }
    _json(root / TRAINING_DATA, {**plan, "verified_files": {}})
    training = {
        "gpu": "NVIDIA L4",
        "capacity_mb": 24000,
        "rate_cu_per_hour": 2.73,
        "steps": steps,
        "arms": {},
        "revision": "synthetic-test-revision",
        "checkpoint_revision": "synthetic-training-resume-revision",
    }
    result = {"optimizer_steps": steps, "training_controller": training}
    for index, arm in enumerate(ARMS):
        folder = root / f"checkpoints/phase3/{arm}"
        metadata = {
            "arm": arm,
            "base": BASE,
            "revision": training["checkpoint_revision"],
            "data": identity(plan),
        }
        stats = training["arms"][arm] = {
            "arm": arm,
            "steps": steps,
            "checkpoint_reloaded": True,
            "run": metadata,
            "gpu": "NVIDIA L4",
            "resumed_from": 10,
            "peak_vram_mb": 12001,
            "parameter_counts": {
                "action_expert": 8,
                "action_head": 2,
                "vlm_lora": 10 * (index == 0),
            },
        }
        rows = []
        for i in range(steps + 1):
            row = {"step": i}
            if i:
                row.update(
                    loss=(5 + index) / (i + 1),
                    episode=0,
                    step_seconds=1.25,
                    process_first_step=i in (1, 11),
                    vram_mb=12000,
                )
            if i == 0 or i >= 10:
                row.update(
                    validation_loss=(3 + index) / (i + 1), validation_episode=10, validation_frame=9
                )
            rows.append(row)
        journal = folder / "steps.jsonl"
        marker = folder / f"{steps}/complete.json"
        files = {"params.npz": {"sha256": PARAMS[arm]}}
        _jsonl(journal, rows)
        _json(marker, {"step": steps, "files": files, "run": metadata})
        result[arm] = {
            "training": stats,
            "loss_curve": rows,
            "hot_mean_step_seconds": 1.25,
            "hot_p95_step_seconds": 1.25,
            "peak_observed_vram_mb": 12001,
            "verification": {
                "journal_sha256": digest(journal.read_bytes()),
                "checkpoints": {
                    str(steps): {
                        "receipt_sha256": digest(marker.read_bytes()),
                        "verified_on_write": files,
                    }
                },
                "validation_episode": 10,
                "validation_frame": 9,
            },
        }
    _json(root / TRAINING, training)
    for arm, condition in product(ARMS, CONDITIONS):
        _run(root, f"{PHASE3}/{arm}/{condition}", "nominal", condition=condition, arm=arm)
    journals = result["evaluation_journals"] = {}
    outcomes = {}
    for model in ("baseline_pi05", *ARMS):
        journals[model], outcomes[model] = {}, {}
        for condition in CONDITIONS:
            journal = root / PHASE3 / model / condition / "episodes.jsonl"
            records = _read_jsonl(journal)
            journals[model][condition] = {
                "checkpoint": records[0]["ckpt_rev"],
                "episodes": len(records),
                "sha256": digest(journal.read_bytes()),
            }
            outcomes[model][condition] = [record["success"] for record in records]

    def paired(before, after):
        gains = sum(not x and y for x, y in zip(before, after))
        losses = sum(x and not y for x, y in zip(before, after))
        p = 1 if not gains and not losses else min(1, 2 / 2 ** (gains + losses))
        return {
            "episodes": len(before),
            "original_successes": sum(before),
            "changed_successes": sum(after),
            "discordant_gains": gains,
            "discordant_losses": losses,
            "delta_percentage_points": 100 * (sum(after) - sum(before)) / len(before),
            "paired_exact_p": p,
        }

    result["baseline_comparison"] = {
        arm: {c: paired(outcomes["baseline_pi05"][c], outcomes[arm][c]) for c in CONDITIONS}
        for arm in ARMS
    }
    result["arm_a_vs_b"] = {
        c: paired(outcomes["expert_only"][c], outcomes["vlm_lora"][c]) for c in CONDITIONS
    }
    result["drop_from_clean"] = {
        model: {c: paired(scores["clean"], scores[c]) for c in CONDITIONS[1:]}
        for model, scores in outcomes.items()
    }
    result["id_ood_success_rates"] = {
        model: {
            name: {"successes": sum(rows), "episodes": len(rows), "rate": sum(rows) / len(rows)}
            for name, rows in (
                ("clean_id", scores["clean"]),
                ("pooled_ood", [outcome for c in CONDITIONS[1:] for outcome in scores[c]]),
            )
        }
        for model, scores in outcomes.items()
    }
    _json(root / COMPARISON, result)


def test_final_output_uses_verified_formal_evidence(logs, monkeypatch):
    root, repo = logs
    assets = repo / ASSETS
    monkeypatch.setattr("lingbot_benchmark.reporting.pipeline.export_gif", _fake_gifs)
    measured = generate(root, repo)
    metrics = json.loads((assets / SUMMARY).read_bytes())
    assert metrics == measured
    assert {"active_sessions", "start_balance_cu", "final_balance_cu"}.isdisjoint(metrics["budget"])
    assert metrics["phase3"]["status"] == "complete"
    phase3 = metrics["phase3"]
    assert phase3["training"]["gpu"] == "NVIDIA L4"
    assert phase3["training"]["arms"]["vlm_lora"]["train"][-1] == {"step": 200, "loss": 5 / 201}
    assert phase3["evaluation"]["vlm_lora"]["pos_shift"]["delta_pp"] == 20
    assert phase3["evaluation"]["expert_only"]["pos_shift"]["delta_pp"] == -20
    assert phase3["summary"]["expert_only"]["pooled_ood"]["successes"] == 55
    assert phase3["arm_a_vs_b"]["pos_shift"]["paired_exact_p"] == 2 / 1024
    readme = (repo / "README.md").read_text(encoding="utf-8")
    assert (
        "| pos_shift | 20/25 (80.0%) | 25/25 (100.0%) · +20.0 pp | 15/25 (60.0%) · -20.0 pp |"
        in readme
    )
    for stem, title in (
        ("phase2-models", "Hot inference latency"),
        ("phase3-ood", "ID and pooled OOD"),
        ("phase4-realtime", "H=10, d=6"),
        ("phase3-loss-curves", "Fixed held-out loss"),
    ):
        assert title in (assets / f"{stem}.svg").read_text(encoding="utf-8")
        with Image.open(assets / f"{stem}.png") as figure:
            assert figure.width == 2160 and figure.height > 900
            figure.verify()
    for name, sha256 in metrics["sources"].items():
        assert not Path(name).is_absolute() and sha256 == digest((root / name).read_bytes())
    for name, sha256 in metrics["assets"].items():
        assert sha256 == digest((assets / name).read_bytes())
    assert generate(root, repo, check=True) == metrics
    assert {path.relative_to(repo) for path in repo.rglob("*") if path.is_file()} == {
        Path("README.md"),
        ASSETS / SUMMARY,
        *(ASSETS / name for name in metrics["assets"]),
    }

    document = repo / "README.md"
    document.write_text(readme.replace("25/25 (100.0%)", "26/25 (104.0%)", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="README.md differs"):
        generate(root, repo, check=True)
    document.write_text(readme, encoding="utf-8")
    summary = assets / SUMMARY
    contents = summary.read_bytes()
    summary.write_bytes(contents.replace(b'"successes": 25', b'"successes": 26', 1))
    with pytest.raises(ValueError, match="Metrics JSON differs"):
        generate(root, repo, check=True)
    summary.write_bytes(contents)
    figure = assets / "phase3-ood.svg"
    figure.write_bytes(figure.read_bytes() + b"<!-- altered export -->")
    with pytest.raises(ValueError, match="Generated asset digest differs"):
        generate(root, repo, check=True)


def test_formal_report_rejects_missing_or_tampered_evidence(logs):
    root, repo = logs
    journal = root / PHASE3 / "vlm_lora" / "pos_shift" / "episodes.jsonl"
    journal.write_bytes(journal.read_bytes().rstrip() + b" \n")
    with pytest.raises(ValueError, match="Journal differs from the accepted comparison"):
        generate(root, repo)
    journal.unlink()
    with pytest.raises(FileNotFoundError, match="episodes.jsonl"):
        generate(root, repo)
    assert not (repo / ASSETS).exists()


def test_reducer_and_chart_values_use_the_source_rows(logs):
    root, _ = logs
    metrics = gather(Inputs(root))
    for key in MODEL_IDS:
        rows = _read_jsonl(root / f"{PHASE2}/{key}/episodes.jsonl")
        model = metrics["phase2"][key]
        hot = [value for row in rows for value in row["infer_ms_list"]][1:]
        assert model["hot_inference"] == {
            "samples": len(hot),
            "mean_ms": sum(hot) / len(hot),
            "p95_ms": sorted(hot)[math.ceil(0.95 * len(hot)) - 1],
        }
        assert model["peak_vram_mb"] == max(r["peak_vram_mb"] for r in rows)
        assert model["overall"]["successes"] == sum(r["success"] for r in rows)
        for task in TASKS:
            assert model["tasks"][str(task)]["successes"] == sum(
                r["success"] for r in rows if r["task_id"] == task
            )
    assert metrics["phase1"]["episodes"][0]["steps"] == 30
    assert metrics["phase1"]["episodes"][0]["success"] is None
    assert metrics["budget"]["phase3_recorded_cu"] == 1.22
    assert metrics["budget"]["displayed_total_cu"] == 2.2
    assert metrics["budget"]["unattributed_cu"] == 0.18
    assert metrics["budget"]["phase4_cu"] == 0.50
    assert metrics["phase3"]["baseline"]["pos_shift"]["change_from_clean"]["paired_losses"] == 5

    episodes = _read_jsonl(root / PHASE4 / "episodes.jsonl")
    actual = {(r["mode"], r["delay_ms"]): r for r in metrics["phase4"]["cells"]}
    for mode, delay in product(MODES, DELAYS):
        rows = [r for r in episodes if (r["mode"], r["delay_ms"]) == (mode, delay)]
        cell = actual[mode, delay]
        successful = [r["steps"] for r in rows if r["success"]]
        assert cell["success_rate"] == len(successful) / len(rows)
        assert cell["mean_completion_steps"] == (mean(successful) if successful else None)
        assert cell["mean_tcp_jerk_rms_m_s3"] == mean(r["jerk_rms_m_s3"] for r in rows)
        assert cell["mean_hold_steps"] == mean(r["hold_steps"] for r in rows)
        assert cell["total_sim_time_s"] == pytest.approx(
            sum(r["steps"] for r in rows) / 20, abs=1e-12, rel=0
        )
        assert cell["total_missed_deadlines"] == sum(r["missed_deadlines"] for r in rows)
    figure = figures.phase4_figure(metrics["phase4"])
    for axis, field in zip(
        figure.axes,
        (
            "success_rate",
            "mean_tcp_jerk_rms_m_s3",
            "mean_completion_steps",
            "mean_hold_steps",
        ),
    ):
        for line, mode in zip(axis.get_lines()[1:], MODES):
            assert list(line.get_xdata()) == list(DELAYS)
            for delay, y in zip(DELAYS, line.get_ydata()):
                expected = actual[mode, delay][field]
                assert math.isnan(y) if expected is None else y == expected


def test_duplicate_matches_and_corrupt_video_are_rejected(logs):
    root, repo = logs
    path = root / PHASE4 / "episodes.jsonl"
    original = path.read_bytes()
    path.write_bytes(original + original.splitlines(keepends=True)[0])
    with pytest.raises(ValueError, match="Duplicate episode ID"):
        gather(Inputs(root))
    path.write_bytes(original)
    (root / PHASE4 / "comparisons/task-4-init-0-delay-200ms.mp4").write_bytes(b"corrupt fixture")
    with pytest.raises(ValueError, match="Comparison video digest mismatch"):
        generate(root, repo)
    assert not (repo / ASSETS).exists()


def test_index_guard_limits_public_binary_exceptions():
    scan = runpy.run_path(str(REPO / "scripts/check_staged.py"))["scan"]
    png = BytesIO()
    rgb = Image.new("RGB", (10, 10))
    rgb.save(png, "PNG")
    image = png.getvalue()
    chart = "docs/assets/phase2-models.png"
    clip = "docs/assets/task-4-init-0-delay-200ms.gif"
    assert scan(chart, image) == []
    assert scan("docs/assets/another.png", image)
    assert scan(chart, image + b"trailing payload")
    assert scan(clip, _animated_bytes()) == []
    assert scan(clip, _animated_bytes(comment=b"arbitrary comment"))
    assert scan("local_notes/private.md", b"notes") == ["forbidden credential or artifact path"]
    info = PngImagePlugin.PngInfo()
    info.add_text("comment", "arbitrary comment")
    png = BytesIO()
    rgb.save(png, "PNG", pnginfo=info)
    assert scan(chart, png.getvalue())


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="External FFmpeg executable is unavailable"
)
def test_ffmpeg_gif_preserves_animation_and_loop(tmp_path):
    source = tmp_path / "toy.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=duration=1:size=192x76:rate=20",
            "-threads",
            "1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        check=True,
        timeout=30,
    )
    path = tmp_path / "task-2-init-0-delay-200ms.gif"
    export_gif(source, path, "ffmpeg")
    check_gif(path)
    assert path.stat().st_size < GIF_LIMIT
    with Image.open(path) as clip:
        assert clip.n_frames == 12 and clip.size == (720, 285)
        durations = []
        for frame in range(clip.n_frames):
            clip.seek(frame)
            durations.append(clip.info["duration"])
        assert 980 <= sum(durations) <= 1020
    scan = runpy.run_path(str(REPO / "scripts/check_staged.py"))["scan"]
    assert scan("docs/assets/" + path.name, path.read_bytes()) == []
