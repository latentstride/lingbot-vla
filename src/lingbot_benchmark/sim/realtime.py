from __future__ import annotations

import json
import tempfile
import time
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import replace
from itertools import product
from pathlib import Path

from ..config import EvalConfig
from ..eval.episode import episode_key
from ..eval.realtime import TE_ALPHA, run_realtime_episode
from ..eval.realtime_report import realtime_report
from ..eval.storage import EpisodeStore, atomic_write, identity, json_bytes
from ..policies.rtc import DENOISE_STEPS, GRADIENT_NORM_CAP, GUIDANCE_CAP, GUIDANCE_WEIGHT
from ..protocol import DELAYS, MODES, require
from .benchmark import TASKS, validate_cameras
from .gpu import DeviceMemory
from .libero import LiberoBackend
from .realtime_video import compose_comparison
from .video import VideoFrames

VIDEO_DELAYS = (200, 300)
PEAK_LIMIT_MB = 24000


def realtime_config(path, *, smoke):
    config = EvalConfig.load(path)
    require(
        config
        == EvalConfig(
            task_ids=TASKS,
            init_states=(0, 1, 2),
            minimum_states=3,
            warmup_steps=10,
            max_steps=220,
            replan_steps=5,
            modes=MODES,
            delays_ms=DELAYS,
            smoke=False,
        ),
        "Use the frozen spatial_realtime.yaml matrix",
    )
    if smoke:
        return replace(config, task_ids=(0,), init_states=(0,), minimum_states=1, smoke=True)
    return config


def _episode_plan(config, manifest):
    return {
        (task, init, mode, delay): episode_key(manifest, task, init, config.seed, mode, delay)
        for task, init, delay, mode in product(
            config.task_ids, config.init_states, config.delays_ms, config.modes
        )
    }


def remaining_cells(root, config, revision, ckpt_rev):
    count = len(config.task_ids) * len(config.init_states)
    remaining = {f"{mode}:{delay}": count for mode, delay in product(MODES, DELAYS)}
    path = root / "manifest.json"
    if path.is_file():
        manifest = json.loads(path.read_text())
        require(
            manifest["git_commit"] == revision
            and manifest["ckpt_rev"] == ckpt_rev
            and manifest["config_digest"] == identity(vars(config)),
            "Existing Phase 4 run differs from the reviewed configuration",
        )
        store = EpisodeStore(root, manifest)
        for (_, _, mode, delay), episode_id in _episode_plan(config, manifest).items():
            if store.load(episode_id) is not None:
                remaining[f"{mode}:{delay}"] -= 1
    return remaining


def _make_comparisons(root, records, smoke, font):
    groups = defaultdict(list)
    for row in records:
        if row["init_state_index"] == 0 and row["delay_ms"] in VIDEO_DELAYS:
            key = (row["task_id"], row["init_state_index"], row["delay_ms"])
            require(row["video_relpath"] is not None, "Missing representative source video")
            groups[key].append(row)

    def rank(key):
        rows = groups[key]
        steps = [row["steps"] for row in rows]
        holds = [row["hold_steps"] for row in rows]
        jerk = [row["jerk_rms_m_s3"] or 0 for row in rows]
        return (
            len({row["success"] for row in rows}),
            max(steps) - min(steps),
            max(holds) - min(holds),
            max(jerk) - min(jerk),
            key[2],
            -key[0],
        )

    choices = [(0, 0, 300)] if smoke else sorted(groups, key=rank, reverse=True)
    videos = []
    selected_tasks = set()
    for task, init, delay in choices:
        if task in selected_tasks:
            continue
        path = f"comparisons/task-{task}-init-{init}-delay-{delay}ms.mp4"
        checksum = compose_comparison(root, groups[task, init, delay], root / path, font=font)
        videos.append(
            {
                "task_id": task,
                "init_state_index": init,
                "delay_ms": delay,
                "path": path,
                "sha256": checksum,
            }
        )
        selected_tasks.add(task)
        if len(videos) == 3:
            break
    require(len(videos) == (1 if smoke else 3), "Incomplete Phase 4 comparison set")
    atomic_write(root / "comparisons.json", json_bytes(videos))


def finalize_realtime(root, report, config, *, font=None):
    """Rebuild the index, comparisons and report from completed episode shards."""
    manifest = json.loads((root / "manifest.json").read_text())
    require(manifest["config_digest"] == identity(vars(config)), "Phase 4 config changed")
    plan = _episode_plan(config, manifest)
    records = EpisodeStore(root, manifest).aggregate(plan.values())
    require(len(records) == len(plan), "Phase 4 matrix is incomplete")
    _make_comparisons(root, records, config.smoke, font)
    return realtime_report(root, report)


def run_realtime_matrix(
    client,
    config,
    output,
    report,
    environment,
    revision,
    *,
    backend_factory=LiberoBackend.load,
    memory_factory=DeviceMemory,
    check_deadline=None,
    font=None,
):
    caps = client.describe()
    require(caps.chunk_len == 10 and caps.rtc_dim is not None, "Phase 4 requires H=10 with RTC")
    environment = {
        **environment,
        "rtc_space_id": caps.rtc_space_id,
        "control_clock": "simulated-ticks",
        "te_alpha": TE_ALPHA,
        "rtc": {
            "denoise_steps": DENOISE_STEPS,
            "guidance_weight": GUIDANCE_WEIGHT,
            "guidance_cap": GUIDANCE_CAP,
            "gradient_norm_cap": GRADIENT_NORM_CAP,
        },
    }
    manifest = {
        "schema_version": 1,
        "model_id": caps.model_id,
        "ckpt_rev": caps.ckpt_rev,
        "dtype": caps.dtype,
        "git_commit": revision,
        "config": vars(config),
        "config_digest": identity(vars(config)),
        "environment": environment,
        "env_manifest_digest": identity(environment),
    }
    manifest["run_id"] = identity(manifest)
    store = EpisodeStore(output, manifest)
    plan = _episode_plan(config, manifest)
    pending = [key for key, episode_id in plan.items() if store.load(episode_id) is None]
    start = time.monotonic()
    try:
        if pending:
            backend = backend_factory(config)
            for task, init, mode, delay in pending:
                if check_deadline is not None:
                    check_deadline()
                before_episode = time.monotonic()
                video = VideoFrames() if init == 0 and delay in VIDEO_DELAYS else None
                with memory_factory() if memory_factory else nullcontext() as memory:
                    with backend.open(task, init) as plant:
                        row = run_realtime_episode(
                            client,
                            caps,
                            config,
                            manifest,
                            task,
                            init,
                            mode,
                            delay,
                            plant,
                            record_frame=video.append if video else None,
                            check_deadline=check_deadline,
                            check_observation=validate_cameras if config.smoke else None,
                        )
                    if memory is not None:
                        memory.finish()
                        require(
                            len(row["device_vram_mb_list"]) == len(row["infer_ms_list"]),
                            "Policy GPU telemetry is incomplete",
                        )
                        peak = max([memory.peak_mb, *row["device_vram_mb_list"]])
                        require(peak < PEAK_LIMIT_MB, "Phase 4 episode exceeded 24,000 MB VRAM")
                        row.update(
                            gpu_name=memory.name,
                            base_vram_mb=memory.base_mb,
                            peak_vram_mb=peak,
                            peak_vram_source="nvidia-smi: sampled whole-device memory in decimal MB",
                        )
                raw_video = None
                if video is not None:
                    with tempfile.TemporaryDirectory(prefix="phase4-source-") as directory:
                        clip = Path(directory) / "agentview.mp4"
                        video.encode(clip)
                        raw_video = clip.read_bytes()
                row["episode_pipeline_ms"] = (time.monotonic() - before_episode) * 1000
                store.save(row, video=raw_video)
    finally:
        records = store.aggregate(plan.values())
    require(len(records) == len(plan), "Phase 4 matrix is incomplete")
    postprocess = time.monotonic()
    if check_deadline is not None:
        check_deadline()
    _make_comparisons(output, records, config.smoke, font)
    realtime_report(output, report)
    result = {
        "episodes": len(records),
        "new": len(pending),
        "seconds": time.monotonic() - start,
        "postprocess_seconds": time.monotonic() - postprocess,
    }
    atomic_write(output / "timing.json", json_bytes(result))
    return result
