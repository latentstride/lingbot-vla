from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from phase1_colab import (
    LIBERO_REV,
    VM_BUNDLE,
    cache_paths,
    command,
    device_inventory,
    file_hash,
    verified_cache,
)
from phase1_colab import system_preflight as system_checks
from phase2_budget import (
    ATTACH_RELEASE_SECONDS,
    MODELS,
    choose_states,
    cu,
    projected_seconds,
    reserve,
    smoke_model_estimate,
)
from phase2_cache import (
    VLADROP_PATH,
    cache_assets,
    install_runtime,
    isolated_env,
    left,
    restore_assets,
    restore_runtime,
    runtime_python,
    runtime_root,
    stamp,
)

SMOKE = "phase2-libero-spatial-smoke-v1"
CORE = "phase2-libero-spatial-core-v1"
EXPORT = "cache/phase2/review/lingbotvla_cli.yaml"
MODULE = "lingbot_benchmark.phase2_cli"


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def review(settings, project):
    path = project / EXPORT
    sha256 = settings.get("lingbot_export_sha256")
    evidence = settings.get("lingbot_license_evidence")
    if (
        not isinstance(sha256, str)
        or not re.fullmatch("[a-f0-9]{64}", sha256)
        or not isinstance(evidence, str)
        or not evidence.strip()
        or not path.is_file()
        or file_hash(path) != sha256
    ):
        raise ValueError(
            "LingBot requires reviewed community weights terms and the resolved export YAML"
        )
    receipt = json.loads(path.with_suffix(".provenance.json").read_text())
    if (
        receipt["synthesized"] is not True
        or receipt["yaml_sha256"] != sha256
        or receipt["vladrop_revision"] != "782d3e567c74fa90492588c1ad49351bde61cb7a"
        or receipt["hf_revision"] != "8ca0504246acacd250ed5dcf1f6bab407505e6d2"
    ):
        raise ValueError("LingBot export provenance does not match the approved pinned synthesis")
    return path


@contextmanager
def session_budget(project, settings, stage):
    journal = project / "manifests" / "phase2-sessions"
    journal.mkdir(parents=True, exist_ok=True)
    estimates = [json.loads(path.read_text())["accounted_cu"] for path in journal.glob("*.json")]
    spent, rate, seconds = reserve(settings, sum(estimates), stage=stage)
    start = time.monotonic()
    filename = journal / f"{stage}-{uuid.uuid4().hex}.json"
    receipt = {
        "stage": stage,
        "revision": settings["revision"],
        "rate_cu_per_hour": rate,
        "meter_phase2_used_cu": settings["phase2_meter_used_cu"],
        "guarded_prior_cu": spent,
        "reserved_runtime_seconds": seconds,
        "accounted_cu": cu(seconds, rate),
        "status": "reserved",
    }
    stamp(filename, receipt)
    try:
        yield start + seconds - ATTACH_RELEASE_SECONDS, seconds
        receipt["status"] = "completed"
    finally:
        receipt["elapsed_work_seconds"] = time.monotonic() - start
        receipt["accounted_cu"] = cu(receipt["elapsed_work_seconds"] + ATTACH_RELEASE_SECONDS, rate)
        if receipt["status"] == "reserved":
            receipt["status"] = "interrupted"
        stamp(filename, receipt)


def cache_cpu(repo, project, resolved, cfg, deadline):
    if device_inventory():
        raise ValueError("Dependency and asset caching requires a standard CPU runtime")
    drive_free = shutil.disk_usage(project).free
    local_free = shutil.disk_usage("/content").free
    verified_drive = cfg.get("drive_free_gb", 0)
    if type(verified_drive) not in (int, float) or not 60 <= verified_drive < float("inf"):
        raise ValueError("Verify at least 60 GB free in the signed-in Drive quota panel")
    print(
        f"Pre-download capacity: Drive quota free {verified_drive:.1f} GB; mounted Drive free "
        f"{drive_free / 1e9:.1f} GB; VM local free {local_free / 1e9:.1f} GB."
    )
    if drive_free < 60_000_000_000 or local_free < 60_000_000_000:
        raise OSError(
            f"Need 60 GB free for staging; Drive reports {drive_free} and local VM {local_free} bytes"
        )
    # Only the approved CPU stage installs anything. Simulator artifacts are read-only here.
    _, archive, marker = cache_paths(repo, project)
    if not archive.is_file() or not marker.is_file():
        raise FileNotFoundError("The accepted Phase 1 simulator cache is missing")
    metadata = verified_cache(archive, marker)
    print(f"Verified existing Phase 1 simulator cache ({metadata['bytes']:,} bytes).")
    command(
        [sys.executable, "-m", "pip", "install", "uv==0.12.17", "google-crc32c==1.9.1"],
        timeout=min(left(deadline), 180),
    )
    uv = shutil.which("uv")
    if uv is None:
        raise OSError("The approved CPU stage could not locate uv")
    for model in MODELS:
        print(f"{model}: preparing isolated CPU environment")
        install_runtime(repo, project, model, uv, deadline)
        print(f"{model}: caching pinned model assets")
        cache_assets(repo, project, model, deadline)
    # Inspect the reviewed resolved export against the pinned cached HF config before L4.
    work_probe = (
        "from pathlib import Path; from sys import argv; "
        "from lingbot_benchmark.policies.phase2 import export_config; "
        "export_config(Path(argv[1]), Path(argv[2]))"
    )
    env = dict(isolated_env(), PYTHONPATH=str(repo / "src"))
    command(
        [
            uv,
            "run",
            "--no-project",
            "--with",
            "PyYAML==6.0.2",
            "--with",
            "msgpack==1.1.1",
            "--python",
            sys.executable,
            "python",
            "-c",
            work_probe,
            resolved,
            project / "cache/weights/phase2/lingbot",
        ],
        env=env,
        timeout=min(30, left(deadline)),
    )
    stamp(
        project / "cache/phase2/cpu_ready.json",
        {
            "revision": cfg["revision"],
            "export_sha256": cfg["lingbot_export_sha256"],
            "license_evidence": cfg["lingbot_license_evidence"],
        },
    )


def gpu_memory():
    result = command(
        ["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout.strip()
    name, used = result.rsplit(",", 1)
    if name.strip() not in ("L4", "NVIDIA L4"):
        raise ValueError("Phase 2 requires exactly one NVIDIA L4")
    return int(used) * 1.048576


def gpu_clients():
    return (
        command(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        .stdout.strip()
        .splitlines()
    )


def await_release(baseline):
    end = time.monotonic() + 30
    while time.monotonic() < end:
        if not gpu_clients() and gpu_memory() <= baseline + 32:
            return gpu_memory()
        time.sleep(0.5)
    raise RuntimeError("GPU memory did not return to baseline after stopping the model server")


@contextmanager
def policy_process(args, log, env):
    with log.open("ab") as stream:
        process = subprocess.Popen(
            [str(arg) for arg in args], env=env, stdout=stream, stderr=stream
        )
        try:
            yield process
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def sim_runtime(repo, project, work, deadline):
    _, archive, marker = cache_paths(repo, project)
    if VM_BUNDLE.exists():
        raise RuntimeError("Start the approved benchmark on a fresh L4 runtime")
    start = time.monotonic()
    command(
        [sys.executable, repo / "scripts" / "phase1_colab.py", "_restore", archive, marker, work],
        timeout=left(deadline),
    )
    icd = work / "10_nvidia.json"
    stamp(icd, {"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}})
    env = dict(
        isolated_env(),
        MUJOCO_GL="egl",
        MUJOCO_EGL_DEVICE_ID="0",
        PYOPENGL_PLATFORM="egl",
        __EGL_VENDOR_LIBRARY_FILENAMES=str(icd),
        LIBERO_CONFIG_PATH=str(work / "libero-config"),
        PYTHONPATH=os.pathsep.join((str(repo / "src"), str(VM_BUNDLE / "libero"))),
    )
    lock_digest = json.loads(marker.read_text())["lock_digest"]
    return env, lock_digest, time.monotonic() - start


def run_model(repo, project, model, context, deadline, *, smoke, states):
    work, export, baseline, env, lock_digest = context
    restore_start = time.monotonic()
    runtime = restore_runtime(repo, project, model, work, deadline)
    restore_assets(repo, project, model, deadline)
    restored = time.monotonic() - restore_start
    root = runtime_root(model)
    ready = work / f"{model}.json"
    output = project / "runs" / (SMOKE if smoke else CORE) / model
    logs = project / "reports" / "phase2-logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"{'smoke' if smoke else 'core'}-{model}.log"
    if gpu_clients():
        raise RuntimeError("Another GPU policy process is already active")
    policy_env = dict(
        isolated_env(),
        PYTHONPATH=os.pathsep.join((str(repo / "src"), str(root / VLADROP_PATH))),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OPENPI_DATA_HOME=str(root / "processor"),
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        CUDA_VISIBLE_DEVICES="0",
    )
    if model == "pi05":
        policy_env["JAX_PLATFORMS"] = "cuda"
    server = [
        runtime_python(model),
        "-u",
        "-m",
        MODULE,
        "policy",
        "--model",
        model,
        "--repo",
        repo,
        "--weights",
        root / "weights",
        "--processor",
        root / "processor",
        "--vladrop",
        root / VLADROP_PATH,
        "--ready",
        ready,
        "--export-config",
        export,
    ]
    try:
        with policy_process(server, log, policy_env) as proc:
            load_started = time.monotonic()
            peak = baseline
            while not ready.is_file():
                if proc.poll() is not None:
                    raise RuntimeError(f"{model} exited during strict load; see {log.name}")
                if min(left(deadline), 600 - (time.monotonic() - load_started)) < 1:
                    raise TimeoutError(f"{model} startup timed out")
                peak = max(peak, gpu_memory())
                time.sleep(0.4)
            loaded = time.monotonic() - load_started
            peak = max(peak, gpu_memory())
            if peak >= 24000:
                raise ValueError("Policy strict-load VRAM exceeded the 24,000 MB smoke limit")
            sim = [
                VM_BUNDLE / "venv/bin/python",
                "-u",
                "-m",
                MODULE,
                "benchmark",
                "--model",
                model,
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
                output,
                "--libero-rev",
                LIBERO_REV,
                "--env-lock-digest",
                lock_digest,
                "--states",
                str(states),
                "--deadline",
                str(deadline),
            ]
            if smoke:
                sim.append("--smoke")
            with log.open("ab") as stream:
                command(
                    sim, env=env, timeout=left(deadline), stdout=stream, stderr=subprocess.STDOUT
                )
    finally:
        released = await_release(baseline)
    result = {
        "strict_load": True,
        "cache_hit": True,
        "runtime_archive_sha256": runtime["sha256"],
        "peak_load_mb": peak,
        "vram_before_load_mb": baseline,
        "vram_after_release_mb": released,
    }
    if smoke:
        result.update(
            smoke_model_estimate(records(output / "episodes.jsonl"), loaded, restored, peak)
        )
        result["strict_load_details"] = json.loads(ready.read_text())["strict_load_details"]
    else:
        result.update({"load_seconds": loaded, "restore_seconds": restored})
    stamp(output / "model_session.json", result)
    return result


def completed_episodes(root, models, init_count, settings):
    result = {}
    for model in models:
        path = root / model / "episodes.jsonl"
        if not path.is_file():
            continue
        manifest = json.loads((root / model / "manifest.json").read_text())
        if (
            manifest["git_commit"] != settings["revision"]
            or manifest["config"]["init_states"] != list(range(init_count))
            or model == "lingbot"
            and manifest["environment"]["export_config_digest"] != settings["lingbot_export_sha256"]
        ):
            raise ValueError("Stored formal episodes disagree with the current approval")
        rows = records(path)
        selected = set()
        for row in rows:
            task, init = row["task_id"], row["init_state_index"]
            episode = row["episode_id"]
            if not re.fullmatch("[a-f0-9]{64}", episode):
                raise ValueError("Invalid formal episode ID")
            shard = root / model / "episodes" / episode[:2] / episode
            marker = json.loads((shard / "complete.json").read_text())
            document = shard / "episode.jsonl"
            if (
                file_hash(document) != marker["digest"]
                or document.stat().st_size != marker["size"]
                or json.loads(document.read_text()) != row
                or row["status"] != "complete"
                or task not in (0, 2, 4, 6, 8)
                or not 0 <= init < init_count
                or (task, init) in selected
            ):
                raise ValueError("Invalid formal episode resume receipt")
            if init == 0:
                clip = root / model / "videos" / f"{episode}.mp4"
                if file_hash(clip) != row["video_digest"] or not clip.with_suffix(".png").is_file():
                    raise ValueError("Invalid representative resume media")
            selected.add((task, init))
        result[model] = len(selected)
    return result


def admit_formal(project, settings, max_seconds):
    gate = project / "runs" / SMOKE / "smoke_gate.json"
    if not gate.is_file() or file_hash(gate) != settings.get("approved_smoke_sha256"):
        raise ValueError("Formal evaluation needs separate approval of the exact smoke receipt")
    smoke = json.loads(gate.read_text())
    if (
        smoke["revision"] != settings["revision"]
        or smoke["export_sha256"] != settings["lingbot_export_sha256"]
        or set(smoke["models"]) != set(MODELS)
    ):
        raise ValueError("Smoke receipt belongs to a different code or weight configuration")
    root = project / "runs" / CORE
    plan = root / "plan.json"
    existing = None
    if plan.exists():
        prior = json.loads(plan.read_text())
        if prior["revision"] != settings["revision"] or prior["smoke_gate_sha256"] != file_hash(
            gate
        ):
            raise ValueError("This directory already belongs to a different formal plan")
        existing = prior["init_states"]
    complete = completed_episodes(root, MODELS, existing or 5, settings)
    states, estimate = choose_states(smoke, max_seconds, complete, existing=existing)
    if existing is None:
        stamp(
            plan,
            {
                "init_states": states,
                "revision": settings["revision"],
                "smoke_gate_sha256": file_hash(gate),
                "projected_seconds": estimate,
                "projected_cu": cu(estimate, settings["rate_cu_per_hour"]),
            },
        )
    print(
        f"Formal plan: {states * 5} matched episodes per model; {estimate / 60:.1f} projected minutes"
    )
    return root, states, complete


def run_l4(repo, project, export, settings, deadline, max_seconds, *, smoke):
    if [name.strip() for name in device_inventory()] not in (
        ["NVIDIA L4"],
        ["L4"],
    ) or gpu_clients():
        raise ValueError("Start a fresh, otherwise idle, single-L4 runtime")
    cpu_ready = json.loads((project / "cache/phase2/cpu_ready.json").read_text())
    if cpu_ready != {
        "revision": settings["revision"],
        "export_sha256": settings["lingbot_export_sha256"],
        "license_evidence": settings["lingbot_license_evidence"],
    }:
        raise ValueError("CPU pre-download and export review receipt does not match this run")
    if smoke:
        root, states, complete = project / "runs" / SMOKE, 5, {}
    else:
        root, states, complete = admit_formal(
            project, settings, min(max_seconds, left(deadline) + ATTACH_RELEASE_SECONDS)
        )
    baseline = gpu_memory()
    with tempfile.TemporaryDirectory(prefix="phase2-colab-") as directory:
        work = Path(directory)
        reviewed = work / "lingbotvla_cli.yaml"
        shutil.copyfile(export, reviewed)
        if file_hash(reviewed) != settings["lingbot_export_sha256"]:
            raise ValueError("Reviewed LingBot export changed during the Drive copy")
        env, lock_digest, sim_seconds = sim_runtime(repo, project, work, deadline)
        context = (work, reviewed, baseline, env, lock_digest)
        models = {}
        for model in MODELS:
            if smoke or complete.get(model, 0) < states * 5:
                models[model] = run_model(
                    repo, project, model, context, deadline, smoke=smoke, states=states
                )
                if smoke and model == "pi05" and not models[model]["successes"]:
                    rows = records(root / model / "episodes.jsonl")
                    if any(
                        row["clipped_actions"] > row["steps"] / 2
                        or max(
                            sum(
                                (x - y) ** 2 for x, y in zip(pos, row["trajectory"]["eef_pos_m"][0])
                            )
                            for pos in row["trajectory"]["eef_pos_m"]
                        )
                        < 0.0001
                        for row in rows
                    ):
                        raise RuntimeError(
                            "OpenPI scored 0/2 with abnormal motion; inspect videos before another model"
                        )
        if smoke:
            gate = {
                "schema_version": 1,
                "revision": settings["revision"],
                "export_sha256": settings["lingbot_export_sha256"],
                "gpu": "NVIDIA L4",
                "sim_restore_seconds": sim_seconds,
                "models": models,
            }
            for episodes in (25, 15):
                estimate = projected_seconds(gate, {model: episodes for model in MODELS})
                gate[f"formal_{episodes}x2_seconds"] = estimate
                gate[f"formal_{episodes}x2_cu_at_smoke_rate"] = cu(
                    estimate, settings["rate_cu_per_hour"]
                )
            path = root / "smoke_gate.json"
            stamp(path, gate)
            print(json.dumps(gate, indent=2))
            print(f"Smoke SHA-256 for separate formal approval: {file_hash(path)}")
        else:
            command(
                [
                    VM_BUNDLE / "venv/bin/python",
                    "-m",
                    MODULE,
                    "summary",
                    "--pi05",
                    root / "pi05",
                    "--lingbot",
                    root / "lingbot",
                    "--output",
                    project / "reports/phase2-benchmark",
                ],
                env=env,
                timeout=left(deadline),
            )


def main():
    parser = argparse.ArgumentParser(description="Approved, budgeted Colab Phase 2 stages")
    parser.add_argument("stage", choices=("cpu", "smoke", "formal"))
    parser.add_argument("repo", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("settings", type=Path)
    args = parser.parse_args()

    def terminate(_signal, _frame):
        raise TimeoutError("Phase 2 controller terminated at the outer runtime deadline")

    signal.signal(signal.SIGTERM, terminate)
    cfg = json.loads(args.settings.read_text())
    if cfg.get("approved") is not True or cfg.get("stage") != args.stage:
        raise ValueError("This Colab stage is not approved")
    revision = command(
        ["git", "-C", args.repo, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
    ).stdout.strip()
    if revision != cfg["revision"]:
        raise ValueError("Checkout differs from approved Phase 2 revision")
    system_checks(args.project)
    resolved = review(cfg, args.project)
    with Path("/content/lingbot-phase2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with session_budget(args.project, cfg, args.stage) as (deadline, seconds):
            if args.stage == "cpu":
                cache_cpu(args.repo, args.project, resolved, cfg, deadline)
            else:
                run_l4(
                    args.repo,
                    args.project,
                    resolved,
                    cfg,
                    deadline,
                    seconds,
                    smoke=args.stage == "smoke",
                )


if __name__ == "__main__":
    main()
