from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

LIBERO_REV = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
LIBERO_REPO = "https://github.com/Lifelong-Robot-Learning/LIBERO.git"
PYTHON = "3.8.20"
VM_BUNDLE = Path("/content/lingbot-phase1-runtime")
PROJECT = "lingbot-vla-benchmark"
RUN_FOLDER = "phase1-libero-spatial-smoke-v1"
CPU_INDEX = "https://download.pytorch.org/whl/cpu"
PLANNED_MINUTES = 15
SESSION_CEILING_MINUTES = 20
ATTACH_AND_RELEASE_MINUTES = 3
SMOKE_CU_CAP = 3


def command(args, **kwargs):
    return subprocess.run([str(arg) for arg in args], check=True, **kwargs)


def file_hash(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def cache_paths(repo, project):
    lock = repo / "envs" / "sim" / "requirements-linux-py38.lock"
    key = hashlib.sha256(f"{PYTHON}:{LIBERO_REV}:{file_hash(lock)}".encode()).hexdigest()[:16]
    cache = project / "cache" / "wheelhouse" / f"phase1-linux-x86_64-{key}"
    return lock, cache / "runtime.tar.gz", cache / "runtime.json"


def device_inventory():
    executable = shutil.which("nvidia-smi")
    if not executable:
        return []
    result = subprocess.run(
        [executable, "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    return result.stdout.strip().splitlines() if result.returncode == 0 else []


def system_preflight(project):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("The cached runtime targets Linux x86_64")
    marker = json.loads((project / "manifests" / "storage_schema.json").read_text())
    if marker != {"project": PROJECT, "schema_version": 1}:
        raise RuntimeError("Use the initialized project Drive root")
    for executable in ("ffmpeg", "ffprobe"):
        if not shutil.which(executable):
            raise RuntimeError(f"Missing system executable: {executable}")
    encoders = command(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True)
    if "libx264" not in encoders.stdout:
        raise RuntimeError("FFmpeg lacks the libx264 encoder")


def verified_cache(archive, marker):
    metadata = json.loads(marker.read_text())
    if (
        metadata["bytes"] != archive.stat().st_size
        or metadata["archive_digest"] != file_hash(archive)
        or metadata["libero_rev"] != LIBERO_REV
        or metadata["python"] != PYTHON
        or metadata["bundle_root"] != str(VM_BUNDLE)
    ):
        raise RuntimeError("Phase 1 runtime archive failed verification")
    return metadata


def cpu_preflight(repo, project):
    system_preflight(project)
    if device_inventory():
        raise RuntimeError("Run dependency preparation in a CPU runtime")
    source_lock, archive, marker = cache_paths(repo, project)
    if marker.exists():
        metadata = verified_cache(archive, marker)
        print(f"Verified existing CPU runtime cache ({metadata['bytes']} bytes)")
        return metadata

    uv = shutil.which("uv")
    if uv is None:
        command([sys.executable, "-m", "pip", "install", "uv"], timeout=180)
        uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv unavailable on PATH after CPU setup")

    VM_BUNDLE.mkdir()
    source = VM_BUNDLE / "libero"
    try:
        command(["git", "init", "-q", source], timeout=20)
        command(
            ["git", "-C", source, "fetch", "--depth", "1", LIBERO_REPO, LIBERO_REV], timeout=360
        )
        command(["git", "-C", source, "checkout", "--detach", "FETCH_HEAD"], timeout=120)
        revision = command(
            ["git", "-C", source, "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        if revision != LIBERO_REV:
            raise RuntimeError("Unexpected LIBERO checkout")
        shutil.rmtree(source / ".git")
        for directory in ("assets", "bddl_files", "init_files"):
            if not (source / "libero" / "libero" / directory).is_dir():
                raise RuntimeError(f"Missing LIBERO {directory}")
        sample = next(
            (source / "libero" / "libero" / "init_files" / "libero_spatial").glob("*.pruned_init"),
            None,
        )
        if sample is None or sample.stat().st_size < 512:
            raise RuntimeError("LIBERO initial-state files are missing or Git LFS pointers")
        runtime_env = dict(os.environ, UV_PYTHON_INSTALL_DIR=str(VM_BUNDLE / "python"))
        command([uv, "python", "install", "--no-bin", PYTHON], env=runtime_env, timeout=240)
        python = command(
            [uv, "python", "find", "--managed-python", PYTHON],
            env=runtime_env,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if VM_BUNDLE not in Path(python).resolve().parents:
            raise RuntimeError("Standalone Python was installed outside the bundle")
        venv = VM_BUNDLE / "venv"
        lock = VM_BUNDLE / "sim-lock.txt"
        runner = venv / "bin" / "python"
        command([uv, "venv", "--python", python, venv], timeout=30)
        shutil.copyfile(source_lock, lock)
        command(
            [
                uv,
                "pip",
                "sync",
                "--python",
                runner,
                "--require-hashes",
                "--extra-index-url",
                CPU_INDEX,
                "--index-strategy",
                "unsafe-best-match",
                lock,
            ],
            timeout=600,
        )
        command([uv, "pip", "check", "--python", runner], timeout=60)
        command(
            [runner, "-c", "import mujoco, torch; assert torch.version.cuda is None"], timeout=90
        )
        with tempfile.TemporaryDirectory() as config_dir:
            cpu_env = dict(
                os.environ,
                LIBERO_CONFIG_PATH=config_dir,
                PYTHONPATH=os.pathsep.join((str(repo / "src"), str(source))),
            )
            command(
                [
                    runner,
                    "-c",
                    "from pathlib import Path; from sys import argv; "
                    "from lingbot_benchmark.sim.libero import write_libero_config; "
                    "write_libero_config(*map(Path, argv[1:])); "
                    "from libero.libero import benchmark; "
                    "from libero.libero.envs import OffScreenRenderEnv; "
                    "assert callable(OffScreenRenderEnv); "
                    "suite = benchmark.get_benchmark_dict()['libero_spatial'](task_order_index=0); "
                    "assert len(suite.get_task_init_states(0)) >= 2",
                    source,
                    config_dir,
                    project / "datasets" / "libero",
                ],
                env=cpu_env,
                timeout=90,
            )

        with tempfile.TemporaryDirectory(dir=VM_BUNDLE.parent) as temporary:
            local = Path(temporary) / archive.name
            with tarfile.open(local, "w:gz", compresslevel=1) as bundle:
                bundle.add(VM_BUNDLE, arcname=VM_BUNDLE.name)
            metadata = {
                "archive_digest": file_hash(local),
                "bytes": local.stat().st_size,
                "libero_rev": revision,
                "lock_digest": file_hash(lock),
                "python": PYTHON,
                "bundle_root": str(VM_BUNDLE),
            }
            archive.parent.mkdir(parents=True, exist_ok=True)
            partial = archive.with_suffix(".partial")
            try:
                shutil.copyfile(local, partial)
                if file_hash(partial) != metadata["archive_digest"]:
                    raise RuntimeError("Runtime cache upload checksum mismatch")
                partial.replace(archive)
                marker.write_text(json.dumps(metadata, sort_keys=True) + "\n")
            finally:
                partial.unlink(missing_ok=True)
    finally:
        shutil.rmtree(VM_BUNDLE)
    print(f"CPU runtime cached and verified ({metadata['bytes']} bytes)")
    return metadata


def session_minutes(rate, spent):
    if (
        isinstance(rate, bool)
        or not isinstance(rate, (int, float))
        or not math.isfinite(rate)
        or rate <= 0
        or not math.isfinite(spent)
        or not 0 <= spent < SMOKE_CU_CAP
    ):
        raise ValueError("Enter a confirmed positive CU/hour rate and the Phase 1 CU already used")
    limit = min(SESSION_CEILING_MINUTES, (SMOKE_CU_CAP - spent) * 60 / rate)
    if limit < PLANNED_MINUTES:
        raise ValueError("Budget cannot cover the planned 15-minute session")
    return limit


def gpu_smoke(repo, project, rate, spent=0.0):
    limit_seconds = session_minutes(rate, spent) * 60
    started = time.monotonic()
    deadline = started + limit_seconds - ATTACH_AND_RELEASE_MINUTES * 60

    def seconds_left():
        remaining = deadline - time.monotonic()
        if remaining < 1:
            raise TimeoutError("Phase 1 rental time cap reached")
        return remaining

    system_preflight(project)
    if [name.strip() for name in device_inventory()] not in (["NVIDIA L4"], ["L4"]):
        raise RuntimeError("Connect one approved L4 for this cell")
    _, archive, marker = cache_paths(repo, project)
    output = project / "runs" / RUN_FOLDER
    work = Path(tempfile.mkdtemp(prefix="lingbot-phase1-"))
    # A child process performs Drive restore and verification so blocked I/O cannot
    # consume the control cell's release reserve.
    metadata = json.loads(marker.read_text())
    if VM_BUNDLE.exists():
        raise RuntimeError("Use a fresh L4 runtime for this cached environment")
    try:
        command(
            [sys.executable, __file__, "_restore", archive, marker, work],
            timeout=seconds_left(),
        )
        # Colab can have the NVIDIA driver without a GLVND vendor registration.
        nvidia_icd = work / "10_nvidia.json"
        nvidia_icd.write_text(
            json.dumps(
                {"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}
            )
        )
        runtime_env = dict(
            os.environ,
            MUJOCO_GL="egl",
            MUJOCO_EGL_DEVICE_ID="0",
            PYOPENGL_PLATFORM="egl",
            __EGL_VENDOR_LIBRARY_FILENAMES=str(nvidia_icd),
            PYTHONPATH=os.pathsep.join((str(repo / "src"), str(VM_BUNDLE / "libero"))),
            LIBERO_CONFIG_PATH=str(work / "libero-config"),
        )
        runner = VM_BUNDLE / "venv" / "bin" / "python"
        command(
            [
                runner,
                "-c",
                "from pathlib import Path; from sys import argv; "
                "from lingbot_benchmark.sim.libero import write_libero_config; "
                "write_libero_config(*map(Path, argv[1:]))",
                VM_BUNDLE / "libero",
                work / "libero-config",
                project / "datasets" / "libero",
            ],
            env=runtime_env,
            timeout=seconds_left(),
        )
        command(
            [
                runner,
                "-m",
                "lingbot_benchmark.cli",
                "libero-smoke",
                "--config",
                repo / "configs" / "eval" / "spatial_smoke.yaml",
                "--output",
                output,
                "--libero-rev",
                LIBERO_REV,
                "--env-lock-digest",
                metadata["lock_digest"],
            ],
            cwd=repo,
            env=runtime_env,
            timeout=seconds_left(),
        )
        timing_file = output / "smoke_timing.json"
        seconds_left()
        elapsed = time.monotonic() - started
        summary = dict(
            json.loads(timing_file.read_text()),
            measured_session_seconds=elapsed,
            cu_estimate=elapsed * rate / 3600,
            confirmed_rate_cu_per_hour=rate,
            prior_phase_cu=spent,
            session_ceiling_minutes=limit_seconds / 60,
            attach_release_reserve_minutes=ATTACH_AND_RELEASE_MINUTES,
            cu_with_attach_release_reserve=(elapsed + ATTACH_AND_RELEASE_MINUTES * 60)
            * rate
            / 3600,
        )
        receipt = output / "session_budget.json"
        receipt.write_text(json.dumps(summary, indent=2) + "\n")
        if json.loads(receipt.read_text()) != summary:
            raise OSError("Phase 1 budget receipt failed read-back verification")
        print(json.dumps(summary, indent=2))
        return summary
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _restore(archive, marker, work):
    local = work / archive.name
    shutil.copyfile(archive, local)
    metadata = verified_cache(local, marker)
    before = Path.cwd()
    os.chdir(VM_BUNDLE.parent)
    try:
        # The input is a checksum-verified archive generated by this CPU preflight.
        command(["tar", "-xzf", local, "--no-same-owner"], timeout=540)
    finally:
        os.chdir(before)
    if file_hash(VM_BUNDLE / "sim-lock.txt") != metadata["lock_digest"]:
        raise RuntimeError("Restored environment lock mismatch")
    local.unlink()


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "_restore":
        _restore(*map(Path, sys.argv[2:]))
    elif len(sys.argv) == 6 and sys.argv[1] == "_gpu":
        gpu_smoke(Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]))
    else:
        raise SystemExit("Use the Phase 1 notebook to run CPU preflight or the approved smoke.")
