from __future__ import annotations

import platform
import subprocess
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

from ..config import EvalConfig
from ..eval.episode import episode_key, run_sync_episode
from ..eval.storage import EpisodeStore, atomic_write, digest, identity, json_bytes
from ..policies.random_policy import RandomPolicy
from ..protocol import require
from ..transport import PolicyClient, serve
from .gpu import DeviceMemory, egl_identity, l4_sample
from .libero import LiberoBackend, configure_egl
from .video import VideoFrames, extract_png


def validate_smoke(config):
    require(
        config.smoke
        and config.suite == "libero_spatial"
        and config.task_order_index == 0
        and config.modes == ("sync_chunk",)
        and config.delays_ms == (0,)
        and config.task_ids == (0,)
        and config.init_states in ((0,), (0, 1))
        and config.warmup_steps == 10
        and config.control_hz == 20
        and config.max_steps == 30
        and config.replan_steps == 5,
        "Use the Phase 1 LIBERO Spatial smoke configuration",
    )


def environment_manifest(gpu_name, libero_rev, lock_digest):
    configure_egl()
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "device": gpu_name,
        "libero_rev": libero_rev,
        "environment_lock_digest": lock_digest,
        "mujoco": version("mujoco"),
        "robosuite": version("robosuite"),
        "numpy": version("numpy"),
        "torch": version("torch"),
        "render_backend": "egl",
        **egl_identity(),
    }


def run_smoke(
    config,
    output,
    git_commit,
    environment,
    *,
    backend_factory=LiberoBackend.load,
    memory_factory=DeviceMemory,
    video_factory=VideoFrames,
    preview_factory=extract_png,
):
    validate_smoke(config)
    start = time.monotonic()
    policy = RandomPolicy()
    caps = policy.describe()
    manifest = {
        "schema_version": 1,
        "model_id": caps.model_id,
        "ckpt_rev": caps.ckpt_rev,
        "dtype": caps.dtype,
        "git_commit": git_commit,
        "config": vars(config),
        "config_digest": identity(vars(config)),
        "environment": environment,
        "env_manifest_digest": identity(environment),
    }
    manifest["run_id"] = identity(manifest)
    store = EpisodeStore(output, manifest)
    episode_ids = {
        index: episode_key(manifest, 0, index, config.seed, "sync_chunk", 0)
        for index in config.init_states
    }
    pending = [index for index, key in episode_ids.items() if store.load(key) is None]
    if pending:
        backend = backend_factory(config)
        # EGL initialization and video export can outlast the server's idle timeout.
        with serve(policy) as port, PolicyClient(port, keep_alive=False) as client:
            for index in pending:
                video = video_factory()
                with memory_factory() as memory, backend.open(0, index) as plant:
                    record = run_sync_episode(
                        client,
                        caps,
                        config,
                        manifest,
                        0,
                        index,
                        0,
                        plant,
                        record_frame=video.append,
                    )
                    memory.finish()
                record.update(
                    gpu_name=memory.name,
                    base_vram_mb=memory.base_mb,
                    peak_vram_mb=memory.peak_mb,
                    peak_vram_source="nvidia-smi:sampled device memory (MB)",
                )
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "agentview.mp4"
                    video_hash = video.encode(path)
                    preview = preview_factory(path, path.with_suffix(".png"))
                    preview_path = output / "videos" / f"{record['episode_id']}.png"
                    atomic_write(preview_path, preview)
                    require(preview_path.read_bytes() == preview, "Saved inspection PNG mismatch")
                    saved = store.save(record, video=path.read_bytes())
                    require(saved["video_digest"] == video_hash, "Saved video digest mismatch")
    records = store.aggregate(episode_ids.values())
    require(len(records) == len(episode_ids), "Smoke output is incomplete")
    previews = []
    for record in records:
        video_path = output / record["video_relpath"]
        preview_path = video_path.with_suffix(".png")
        if not preview_path.is_file():
            with tempfile.TemporaryDirectory() as directory:
                preview = preview_factory(video_path, Path(directory) / "frame.png")
                atomic_write(preview_path, preview)
        previews.append(
            {
                "file": str(preview_path.relative_to(output)),
                "sha256": digest(preview_path.read_bytes()),
            }
        )
    timing = {
        "episodes": len(records),
        "new": len(pending),
        "steps": [record["steps"] for record in records],
        "inspection_pngs": previews,
        "elapsed_seconds": time.monotonic() - start,
    }
    atomic_write(output / "smoke_timing.json", json_bytes(timing))
    return timing


def run_libero_cli(args, git_commit):
    config = EvalConfig.load(args.config)
    validate_smoke(config)
    try:
        gpu_name, _ = l4_sample()
        timing = run_smoke(
            config,
            args.output,
            git_commit,
            environment_manifest(gpu_name, args.libero_rev, args.env_lock_digest),
        )
    except (OSError, subprocess.SubprocessError, ImportError) as error:
        raise ValueError(f"LIBERO smoke startup or encoding failed: {error}") from error
    print(f"LIBERO smoke: {timing['episodes']} episodes, {timing['steps']} controlled steps")
    print(f"Simulator and export: {timing['elapsed_seconds']:.3f} s")
