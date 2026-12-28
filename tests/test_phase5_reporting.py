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
from lingbot_benchmark.protocol import DELAYS, MODES
from lingbot_benchmark.reporting import figures
from lingbot_benchmark.reporting.data import (
    ARMS,
    CONDITIONS,
    GIF_TASKS,
    LEDGER,
    MODEL_IDS,
    PENDING,
    PHASE1,
    PHASE2,
    PHASE3,
    PHASE4,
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
    _json(
        root / LEDGER,
        {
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
            ]
        },
    )
    (repo / "docs").mkdir(parents=True)
    for path in (repo / "README.md",):
        path.write_text(f"# Synthetic fixture\n\n{START}\n{END}\n", encoding="utf-8")
    return root, repo


def _fake_gifs(source, destination, _):
    assert source.read_bytes().startswith(b"synthetic input")
    destination.write_bytes(_animated_bytes())


def _training_files(root, steps, filename):
    arms = {}
    for index, arm in enumerate(ARMS):
        folder = root / f"checkpoints/phase3/{arm}"
        metadata = {
            "arm": arm,
            "base": BASE,
            "revision": "synthetic-test-revision",
            "data": "fixture-split",
        }
        arms[arm] = {"arm": arm, "steps": steps, "checkpoint_reloaded": True, "run": metadata}
        rows = []
        for i in range(steps + 1):
            row = {"step": i}
            if i:
                row["loss"] = (5 + index) / (i + 1)
            if i in (0, 10, 25, steps):
                row.update(
                    validation_loss=(3 + index) / (i + 1), validation_episode=7, validation_frame=9
                )
            rows.append(row)
        _jsonl(folder / "steps.jsonl", rows)
        _json(
            folder / f"{steps}/complete.json",
            {"step": steps, "files": {"params.npz": {"sha256": PARAMS[arm]}}, "run": metadata},
        )
    _json(
        root / "reports/phase3" / filename,
        {
            "gpu": "NVIDIA A100 fixture",
            "steps": steps,
            "arms": arms,
            "revision": "synthetic-test-revision",
        },
    )


def test_managed_output_rehydrates_from_pending_to_measured(logs, monkeypatch):
    root, repo = logs
    assets = repo / ASSETS
    monkeypatch.setattr("lingbot_benchmark.reporting.pipeline.export_gif", _fake_gifs)
    pending = generate(root, repo)
    assert pending["phase3"]["status"] == PENDING
    assert pending["phase3"]["training"] is pending["phase3"]["evaluation"] is None
    assert PENDING in (assets / "phase3-ood.svg").read_text()
    assert not (assets / "phase3-loss.svg").exists()
    assert not (assets / "phase3-id-ood.svg").exists()
    assert generate(root, repo, check=True) == pending
    for name, sha256 in pending["sources"].items():
        assert not Path(name).is_absolute() and sha256 == digest((root / name).read_bytes())

    _training_files(root, 10, "stage31_gate.json")
    smoke = gather(Inputs(root))["phase3"]
    assert smoke["status"] == PENDING and smoke["evaluation"] is None
    assert smoke["training"]["level"] == "smoke" and smoke["training"]["optimizer_steps"] == 10

    _training_files(root, 50, "training_formal.json")
    for arm, condition in product(ARMS, CONDITIONS):
        _run(root, f"{PHASE3}/{arm}/{condition}", "nominal", condition=condition, arm=arm)
    measured = generate(root, repo)
    metrics = json.loads((assets / SUMMARY).read_bytes())
    assert metrics == measured
    assert metrics["phase3"]["status"] == "complete"
    assert metrics["phase3"]["training"]["arms"]["vlm_lora"]["train"][-1] == {
        "step": 50,
        "loss": 5 / 51,
    }
    evaluation = metrics["phase3"]["evaluation"]
    assert evaluation["vlm_lora"]["pos_shift"]["delta_pp"] == 20
    assert evaluation["expert_only"]["pos_shift"]["delta_pp"] == -20
    readme = (repo / "README.md").read_text(encoding="utf-8")
    assert PENDING not in readme
    assert "| pos_shift | 20/25 (80.0%) | -20.0 | 25/25 (100.0%) | 15/25 (60.0%) |" in readme
    for stem, title in (
        ("phase2-models", "Hot inference latency"),
        ("phase3-ood", "Change from clean"),
        ("phase4-realtime", "H=10, d=6"),
        ("phase3-loss", "Fixed held-out loss"),
        ("phase3-id-ood", "Before and after fine-tuning"),
    ):
        assert title in (assets / f"{stem}.svg").read_text(encoding="utf-8")
        with Image.open(assets / f"{stem}.png") as figure:
            assert figure.width == 2160 and figure.height > 900
            figure.verify()
    generate(root, repo, check=True)
    document = repo / "README.md"
    document.write_text(readme.replace("25/25 (100.0%)", "26/25 (104.0%)", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="README.md differs"):
        generate(root, repo, check=True)
    document.write_text(readme, encoding="utf-8")
    summary = assets / SUMMARY
    summary.write_bytes(summary.read_bytes().replace(b'"successes": 25', b'"successes": 26', 1))
    with pytest.raises(ValueError, match="Metrics JSON differs"):
        generate(root, repo, check=True)
    for arm in ARMS:
        (root / f"checkpoints/phase3/{arm}/steps.jsonl").unlink()
    generate(root, repo)
    assert PENDING in document.read_text(encoding="utf-8")
    assert not (assets / "phase3-loss.png").exists() and not (assets / "phase3-id-ood.png").exists()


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
    assert metrics["budget"]["phase3_recorded_cu"] == 0.32
    assert metrics["budget"]["phase4_cu"] == 0.50
    assert metrics["phase3"]["baseline"]["pos_shift"]["paired_losses"] == 5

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
