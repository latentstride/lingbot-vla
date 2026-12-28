from __future__ import annotations

import tempfile
import time
from dataclasses import replace
from pathlib import Path

from ..config import EvalConfig
from ..eval.episode import episode_key, run_sync_episode
from ..eval.storage import EpisodeStore, atomic_write, identity, json_bytes
from ..protocol import require
from .gpu import DeviceMemory
from .libero import LiberoBackend
from .video import VideoFrames, check_frame, extract_png

TASKS = (0, 2, 4, 6, 8)
INITIAL_STATES = (0, 1, 2, 3, 4)


def benchmark_config(path, *, smoke, states=5):
    config = EvalConfig.load(path)
    expected = EvalConfig(
        task_ids=(0,) if smoke else TASKS,
        init_states=(0, 1) if smoke else INITIAL_STATES,
        minimum_states=2 if smoke else 3,
        warmup_steps=10,
        max_steps=220,
        replan_steps=5,
        smoke=smoke,
    )
    require(config == expected, "Unexpected Phase 2 evaluation configuration")
    require(states in (3, 5), "Use the first five or the first three initial states")
    return config if smoke else replace(config, init_states=INITIAL_STATES[:states])


def requested_episodes(config, manifest):
    return {
        (task, init): episode_key(manifest, task, init, config.seed, "sync_chunk", 0)
        for task in config.task_ids
        for init in config.init_states
    }


def validate_cameras(observation):
    check_frame(observation.front)
    check_frame(observation.wrist)


def run_benchmark(
    client,
    config,
    output,
    environment,
    revision,
    *,
    backend_factory=LiberoBackend.load,
    memory_factory=DeviceMemory,
    video_factory=VideoFrames,
    preview_factory=extract_png,
    check_deadline=None,
):
    caps = client.describe()
    require(config.replan_steps <= caps.chunk_len, "Replan interval exceeds native action horizon")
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
    plan = requested_episodes(config, manifest)
    pending = [(task, init) for (task, init), key in plan.items() if store.load(key) is None]
    start = time.monotonic()
    if pending:
        backend = backend_factory(config)
        for task, init in pending:
            if check_deadline is not None:
                check_deadline()
            video = video_factory() if config.smoke or init == 0 else None
            with memory_factory() as memory, backend.open(task, init) as plant:
                record = run_sync_episode(
                    client,
                    caps,
                    config,
                    manifest,
                    task,
                    init,
                    0,
                    plant,
                    record_frame=video.append if video else None,
                    collect_policy_measurements=True,
                    check_deadline=check_deadline,
                    check_observation=validate_cameras
                    if config.smoke or "ood_condition" in environment
                    else None,
                )
                memory.finish()
            record.update(
                gpu_name=memory.name,
                base_vram_mb=memory.base_mb,
                peak_vram_mb=max(memory.peak_mb, *record["device_vram_mb_list"]),
                peak_vram_source="nvidia-smi: sampled whole-device memory in decimal MB",
            )
            if video is None:
                store.save(record)
            else:
                with tempfile.TemporaryDirectory() as directory:
                    clip = Path(directory) / "agentview.mp4"
                    video_digest = video.encode(clip)
                    preview = preview_factory(clip, clip.with_suffix(".png"))
                    destination = output / "videos" / f"{record['episode_id']}.png"
                    atomic_write(destination, preview)
                    saved = store.save(record, video=clip.read_bytes())
                    require(saved["video_digest"] == video_digest, "Saved MP4 digest mismatch")
            # Keep the verified index usable even if a later episode exceeds the session budget.
            store.aggregate(plan.values())
    records = store.aggregate(plan.values())
    require(len(records) == len(plan), "Phase 2 episode set is incomplete")
    require(
        all(
            r["video_relpath"] and (output / r["video_relpath"]).with_suffix(".png").is_file()
            for r in records
            if config.smoke or r["init_state_index"] == 0
        ),
        "Representative media is incomplete",
    )
    result = {"episodes": len(records), "new": len(pending), "seconds": time.monotonic() - start}
    atomic_write(output / "timing.json", json_bytes(result))
    return result
