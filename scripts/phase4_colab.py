from __future__ import annotations

import argparse
import fcntl
import json
import re
import shutil
import signal
import subprocess
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from phase1_colab import (
    LIBERO_REV,
    VM_BUNDLE,
    command,
    device_inventory,
    file_hash,
    system_preflight,
)
from phase2_cache import (
    isolated_env,
    left,
    restore_assets,
    restore_runtime,
    runtime_python,
    runtime_root,
    stamp,
)
from phase2_colab import (
    await_release,
    gpu_clients,
    gpu_memory,
    policy_process,
    records,
    sim_runtime,
)
from phase4_budget import (
    CELLS,
    EPISODES_PER_CELL,
    REFERENCE_RATE,
    SESSION_OVERHEAD_SECONDS,
    cu,
    projected_seconds,
    reserve,
    smoke_cost,
)

SMOKE = "phase4-libero-spatial-smoke-v1"
FORMAL = "phase4-libero-spatial-realtime-v1"
MODULE = "lingbot_benchmark.phase4_cli"
SIM_PYTHON = VM_BUNDLE / "venv" / "bin" / "python"


@contextmanager
def session_budget(project, settings, stage):
    journal = project / "manifests" / "phase4-sessions"
    journal.mkdir(parents=True, exist_ok=True)
    history = [json.loads(path.read_text()) for path in journal.glob("*.json")]
    earlier = sum(row["accounted_cu"] for row in history)
    spent = max(settings["phase4_meter_used_cu"], earlier)
    other_stage = sum(row["accounted_cu"] for row in history if row["stage"] != stage)
    seconds = reserve(
        stage,
        settings["rate_cu_per_hour"],
        settings["balance_cu"],
        spent,
        settings["max_minutes"],
        stage_spent=spent - other_stage,
    )
    started = settings["session_started_monotonic"]
    deadline = started + seconds - SESSION_OVERHEAD_SECONDS
    left(deadline)
    receipt = {
        "stage": stage,
        "revision": settings["revision"],
        "guarded_prior_cu": spent,
        "reserved_seconds": seconds,
        "accounted_cu": cu(seconds, REFERENCE_RATE),
        "rate_cu_per_hour": REFERENCE_RATE,
        "status": "reserved",
    }
    path = journal / f"{stage}-{uuid.uuid4().hex}.json"
    stamp(path, receipt)
    try:
        yield deadline
        receipt["status"] = "completed"
    finally:
        elapsed = time.monotonic() - started
        receipt["elapsed_work_seconds"] = elapsed
        receipt["accounted_cu"] = cu(elapsed + SESSION_OVERHEAD_SECONDS, REFERENCE_RATE)
        if receipt["status"] == "reserved":
            receipt["status"] = "interrupted"
        stamp(path, receipt)


def read_smoke_gate(project, settings):
    path = project / "runs" / SMOKE / "smoke_gate.json"
    expected = settings["approved_smoke_sha256"]
    if not re.fullmatch("[a-f0-9]{64}", expected) or file_hash(path) != expected:
        raise ValueError("Formal approval must identify the verified Smoke receipt SHA-256")
    smoke = json.loads(path.read_text())
    if (
        smoke["revision"] != settings["revision"]
        or smoke["episodes"] != 12
        or smoke["equivalence"]["bitwise_equal"] is not True
        or smoke["equivalence"]["guided_finite_and_changed"] is not True
    ):
        raise ValueError(
            "Smoke receipt does not match the approved Phase 4 revision and RTC checks"
        )
    source = path.parent
    if (
        file_hash(source / "episodes.jsonl") != smoke["episode_jsonl_sha256"]
        or file_hash(source / smoke["preview"]["path"]) != smoke["preview"]["sha256"]
    ):
        raise ValueError("Reviewed Smoke JSONL or video changed")
    return smoke


def _admit(smoke, counts, deadline, *, sim_restored=False):
    seconds = projected_seconds(smoke, counts, sim_restored=sim_restored)
    if seconds - SESSION_OVERHEAD_SECONDS > left(deadline):
        raise ValueError(
            f"The frozen Phase 4 matrix needs {seconds}s ({cu(seconds, REFERENCE_RATE):.4f} CU)"
        )
    return seconds


def _run_policy(repo, project, run, report, work, sim_env, lock_digest, log, deadline, *, smoke):
    cache_start = time.monotonic()
    cache = restore_runtime(repo, project, "pi05", work, deadline)
    restore_assets(repo, project, "pi05", deadline)
    model_restore = time.monotonic() - cache_start
    root = runtime_root("pi05")
    ready = work / "pi05-rtc.json"
    baseline = gpu_memory()
    if gpu_clients():
        raise ValueError("A GPU process is already active")
    policy_env = dict(
        isolated_env(),
        PYTHONPATH=str(repo / "src"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OPENPI_DATA_HOME=str(root / "processor"),
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        CUDA_VISIBLE_DEVICES="0",
        JAX_PLATFORMS="cuda",
    )
    server = [
        runtime_python("pi05"),
        "-u",
        "-m",
        MODULE,
        "policy",
        "--repo",
        repo,
        "--weights",
        root / "weights",
        "--ready",
        ready,
    ]
    try:
        with policy_process(server, log, policy_env) as proc:
            load_started = time.monotonic()
            peak = baseline
            while not ready.is_file():
                left(deadline)
                if proc.poll() is not None:
                    raise RuntimeError(f"OpenPI RTC startup failed. See {log.name}")
                peak = max(peak, gpu_memory())
                if peak >= 24000:
                    raise ValueError("OpenPI RTC startup exceeded 24,000 MB VRAM")
                time.sleep(0.4)
            load_time = time.monotonic() - load_started
            peak = max(peak, gpu_memory())
            if peak >= 24000:
                raise ValueError("OpenPI RTC startup exceeded 24,000 MB VRAM")
            ready_info = json.loads(ready.read_text())
            sim = [
                SIM_PYTHON,
                "-u",
                "-m",
                MODULE,
                "benchmark",
                "--repo",
                repo,
                "--ready",
                ready,
                "--libero-source",
                VM_BUNDLE / "libero",
                "--libero-config",
                work / "libero-config",
                "--datasets",
                project / "datasets/libero",
                "--output",
                run,
                "--report",
                report,
                "--libero-rev",
                LIBERO_REV,
                "--env-lock-digest",
                lock_digest,
                "--deadline",
                str(deadline),
            ]
            if smoke:
                sim.append("--smoke")
            with log.open("ab") as stream:
                command(
                    sim,
                    env=sim_env,
                    timeout=left(deadline),
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
    finally:
        released = await_release(baseline)
    return {
        "model_restore_seconds": model_restore,
        "load_and_jit_seconds": load_time,
        "peak_startup_vram_mb": peak,
        "vram_before_mb": baseline,
        "vram_after_release_mb": released,
        "runtime_archive_sha256": cache["sha256"],
        "equivalence": ready_info["equivalence"],
    }


def run_l4(repo, project, settings, deadline, *, smoke):
    if device_inventory() not in (["NVIDIA L4"], ["L4"]) or gpu_clients():
        raise ValueError("Use an idle, fresh single-L4 runtime")
    run = project / "runs" / (SMOKE if smoke else FORMAL)
    report = project / "reports" / ("phase4-rtc-smoke" if smoke else "phase4-rtc")
    gate = None if smoke else read_smoke_gate(project, settings)
    if gate and not (run / "manifest.json").is_file():
        _admit(gate, dict.fromkeys(CELLS, EPISODES_PER_CELL), deadline)
    log = project / "reports/phase4-logs" / ("smoke-pi05.log" if smoke else "formal-pi05.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="phase4-colab-") as directory:
        work = Path(directory)
        sim_env, lock_digest, sim_seconds = sim_runtime(repo, project, work, deadline)
        if gate:
            counts = json.loads(
                command(
                    [SIM_PYTHON, "-m", MODULE, "remaining", "--repo", repo, "--output", run],
                    env=sim_env,
                    timeout=left(deadline),
                    capture_output=True,
                    text=True,
                ).stdout
            )
            seconds = _admit(gate, counts, deadline, sim_restored=True)
            stamp(
                project / "manifests/phase4-formal-plan.json",
                {
                    "revision": settings["revision"],
                    "approved_smoke_sha256": settings["approved_smoke_sha256"],
                    "remaining_cells": counts,
                    "projected_remaining_seconds": seconds,
                    "projected_remaining_cu": cu(seconds, REFERENCE_RATE),
                },
            )
            if not any(counts.values()):
                command(
                    [
                        SIM_PYTHON,
                        "-m",
                        MODULE,
                        "finalize",
                        "--repo",
                        repo,
                        "--run",
                        run,
                        "--output",
                        report,
                    ],
                    env=sim_env,
                    timeout=left(deadline),
                )
                return
        setup = _run_policy(
            repo, project, run, report, work, sim_env, lock_digest, log, deadline, smoke=smoke
        )
    if smoke:
        episode_path = run / "episodes.jsonl"
        rows = records(episode_path)
        (preview,) = json.loads((run / "comparisons.json").read_text())
        if file_hash(run / preview["path"]) != preview["sha256"]:
            raise ValueError("Smoke comparison MP4 did not verify")
        timing = json.loads((run / "timing.json").read_text())
        receipt = smoke_cost(rows, {**setup, "sim_restore_seconds": sim_seconds}, timing)
        receipt.update(
            schema_version=1,
            revision=settings["revision"],
            gpu="NVIDIA L4",
            episodes=len(rows),
            preview=preview,
            episode_jsonl_sha256=file_hash(episode_path),
        )
        path = run / "smoke_gate.json"
        stamp(path, receipt)
        print(json.dumps(receipt, indent=2), flush=True)
        print(f"Smoke receipt SHA-256 for separate formal approval: {file_hash(path)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run separately approved Phase 4 L4 sessions")
    parser.add_argument("stage", choices=("smoke", "formal"))
    for name in ("repo", "project", "settings"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()

    def terminate(_signal, _frame):
        raise TimeoutError("Phase 4 reached the outer notebook deadline")

    settings = json.loads(args.settings.read_text())
    if settings.get("approved") is not True or settings.get("stage") != args.stage:
        raise ValueError("Phase 4 stage is disabled without its separate approval")
    revision = command(
        ["git", "-C", args.repo, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
    ).stdout.strip()
    if revision != settings["revision"]:
        raise ValueError("Checkout differs from the reviewed Phase 4 revision")
    signal.signal(signal.SIGTERM, terminate)
    with (Path(tempfile.gettempdir()) / "lingbot-phase4.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with session_budget(args.project, settings, args.stage) as deadline:
            system_preflight(args.project)
            if shutil.which("fc-match") is None:
                raise RuntimeError("Phase 4 MP4 captions require a system font and fc-match")
            run_l4(args.repo, args.project, settings, deadline, smoke=args.stage == "smoke")


if __name__ == "__main__":
    main()
