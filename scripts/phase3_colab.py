from __future__ import annotations

import argparse
import fcntl
import json
import os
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
    cache_paths,
    command,
    device_inventory,
    file_hash,
    system_preflight,
)
from phase2_budget import finite
from phase2_cache import (
    VLADROP_PATH,
    isolated_env,
    left,
    restore_assets,
    restore_runtime,
    runtime_python,
    runtime_root,
    stamp,
)
from phase2_colab import await_release, gpu_clients, gpu_memory, policy_process, sim_runtime
from phase3_budget import ATTACH_RELEASE_SECONDS, STAGES, projection, reserve

ARMS = ("vlm_lora", "expert_only")
AXES = ("clean", "pos_shift", "lighting_color", "distractor")
EXPORT = "cache/phase2/review/lingbotvla_cli.yaml"
DATA = "datasets/training/phase3-libero-spatial"
CHECKPOINTS = "checkpoints/phase3"
REPORTS = "reports/phase3"
MODEL_MODULE = "lingbot_benchmark.phase2_cli"
RUNS = "runs/phase3"
BASE_ID = "gcs-assets-sha256:b05062d6ce5445b25c6b069b70b6e6b376edb6f0e59830f2006eee40d487d917"
# The hardware-only smoke revision reuses these reviewed Stage 3.1A/B artifacts.
REVIEWED_CPU = "8fa10e87ab2aeaa9b31615e3ecf66a98e45ab2bd1791a0569f6d89acdd29b170"
REVIEWED_BASELINE = "f312a079295c83d6e3a0866e93f5c51c025aff86e462e63bf65a2ade680ef19e"
REVIEWED_SMOKE_REVISION = "ad2d37dd057cd9c7bfe09aa71e1ae9cce1610b15"


def read(path):
    return json.loads(path.read_text())


@contextmanager
def budget(project, settings, stage):
    root = project / "manifests/phase3-sessions"
    root.mkdir(parents=True, exist_ok=True)
    prior, rate, seconds = reserve(
        stage, settings, sum(read(path)["accounted_cu"] for path in root.glob("*.json"))
    )
    path = root / f"{stage}-{uuid.uuid4().hex}.json"
    receipt = {
        "stage": stage,
        "revision": settings["revision"],
        "prior_cu": prior,
        "rate": rate,
        "reserved_seconds": seconds,
        "accounted_cu": seconds * rate / 3600,
        "status": "reserved",
    }
    stamp(path, receipt)
    start = time.monotonic()
    try:
        yield start + seconds - ATTACH_RELEASE_SECONDS, receipt
        receipt["status"] = "completed"
    finally:
        elapsed = time.monotonic() - start
        if receipt["status"] == "reserved":
            receipt["status"] = "interrupted"
        receipt.update(
            elapsed_seconds=elapsed, accounted_cu=(elapsed + ATTACH_RELEASE_SECONDS) * rate / 3600
        )
        stamp(path, receipt)


def environment(repo, model):
    root = runtime_root(model)
    return dict(
        isolated_env(),
        PYTHONPATH=os.pathsep.join((str(repo / "src"), str(root / VLADROP_PATH))),
        OPENPI_DATA_HOME=str(root / "processor"),
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="0",
        JAX_PLATFORMS="cuda",
        WANDB_MODE="disabled",
    )


def run_cpu(repo, project, work, deadline):
    if device_inventory():
        raise ValueError("Data preparation requires a CPU runtime")
    if min(shutil.disk_usage(project).free, shutil.disk_usage(work).free) < 30_000_000_000:
        raise OSError("CPU data staging requires 30 GB available on Drive and the VM")
    _, archive, marker = cache_paths(repo, project)
    if not marker.is_file() or file_hash(archive) != read(marker)["archive_digest"]:
        raise ValueError("Existing Phase 1 archive failed verification")
    model = "pi05"
    runtime = restore_runtime(repo, project, model, work, deadline)
    # Model weights stay in the verified Phase 2 cache during CPU data preparation.
    manifest = read(project / "cache/weights/phase2/pi05/verified.json")
    if manifest["manifest_sha256"] != file_hash(repo / "configs/models/pi05_assets.json"):
        raise ValueError("Phase 2 weight receipt differs from the approved assets")
    env = environment(repo, model)
    env.update(HF_HUB_OFFLINE="0", JAX_PLATFORMS="cpu")
    code = (
        "from sys import argv; from pathlib import Path; from time import monotonic; "
        "from lingbot_benchmark.phase3.data import download_data, checked_plan; "
        "end=float(argv[2]); folder=Path(argv[1]); "
        "from lingbot_benchmark.protocol import require; "
        "check=lambda: require(monotonic() < end, 'Dataset deadline reached'); "
        "download_data(folder, check); checked_plan(folder, check)"
    )
    command(
        [runtime_python(model), "-u", "-c", code, project / DATA, deadline],
        env=env,
        timeout=left(deadline),
    )
    stamp(
        project / REPORTS / "cpu.json",
        {
            "revision": revision(repo),
            "sim_sha256": read(marker)["archive_digest"],
            "dataset_receipt_sha256": file_hash(project / DATA / "dataset_ready.json"),
            "pi05_runtime_sha256": runtime["sha256"],
        },
    )


def revision(repo):
    return command(
        ["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
    ).stdout.strip()


def require_cpu(repo, project):
    path = project / REPORTS / "cpu.json"
    receipt = read(path)
    if (receipt["revision"] != revision(repo) and file_hash(path) != REVIEWED_CPU) or receipt[
        "dataset_receipt_sha256"
    ] != file_hash(project / DATA / "dataset_ready.json"):
        raise ValueError("Approved Phase 3 CPU receipt is missing or changed")


def wait_for_policy(proc, ready, deadline):
    startup = min(deadline, time.monotonic() + 600)
    while not ready.is_file():
        if proc.poll() is not None:
            raise RuntimeError("Policy failed to load; inspect the Phase 3 policy log")
        if time.monotonic() >= startup:
            raise TimeoutError("Phase 3 policy startup exceeded the available time")
        time.sleep(0.4)


def eval_policy(repo, project, work, deadline, context, label, model, trained=None):
    env, lock, baseline = context
    root = runtime_root(model)
    ready = work / f"{label}-ready.json"
    args = [
        runtime_python(model),
        "-u",
        "-m",
        MODEL_MODULE,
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
    ]
    if model == "lingbot":
        receipt = read(project / "cache/phase2/cpu_ready.json")
        approved = project / EXPORT
        if file_hash(approved) != receipt["export_sha256"]:
            raise ValueError("Reviewed LingBot export changed")
        args.extend(["--export-config", approved])
    if trained is not None:
        args.extend(["--peft-dir", trained, "--peft-deadline", deadline])
    log = project / REPORTS / f"{label}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        with policy_process(args, log, environment(repo, model)) as proc:
            wait_for_policy(proc, ready, deadline)
            checkpoint = read(ready)["capabilities"]["ckpt_rev"]
            for axis in AXES:
                output = project / RUNS / label / axis
                with log.open("ab") as stream:
                    command(
                        [
                            VM_BUNDLE / "venv/bin/python",
                            "-u",
                            "-m",
                            MODEL_MODULE,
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
                            lock,
                            "--deadline",
                            deadline,
                            "--states",
                            5,
                            "--expected-checkpoint",
                            checkpoint,
                            "--ood-plan",
                            repo / "configs/eval/spatial_ood.yaml",
                            "--ood-condition",
                            axis,
                        ],
                        env=env,
                        timeout=left(deadline),
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                    )
    finally:
        released = await_release(baseline)
    stamp(
        project / REPORTS / f"{label}-gpu.json",
        {
            "vram_base_mb": baseline,
            "vram_after_mb": released,
            "checkpoint": checkpoint,
            "compute_processes_after": 0,
        },
    )


def l4_eval(repo, project, work, deadline, stage, receipt, steps):
    baseline = gpu_memory()
    if baseline > 32 or gpu_clients():
        raise ValueError("Use a fresh single L4 for evaluation")
    model = "lingbot" if stage == "baseline_lingbot" else "pi05"
    started = time.monotonic()
    env, lock, _ = sim_runtime(repo, project, work, deadline)
    restore_runtime(repo, project, model, work, deadline)
    restore_assets(repo, project, model, deadline)
    context = env, lock, baseline
    if stage == "evaluate_formal":
        training = read(project / REPORTS / "training_formal.json")
        for arm in ARMS:
            checkpoint = project / CHECKPOINTS / arm / str(steps)
            complete = read(checkpoint / "complete.json")
            arm_run = complete["run"]
            if (
                complete["step"] != steps
                or arm_run["arm"] != arm
                or arm_run != training["arms"][arm]["run"]
            ):
                raise ValueError("Formal evaluation checkpoint does not match the approved arm")
            eval_policy(repo, project, work, deadline, context, arm, model, checkpoint)
    else:
        eval_policy(repo, project, work, deadline, context, stage, model)
        command(
            [
                runtime_python(model),
                "-m",
                "lingbot_benchmark.phase3.report",
                "baseline",
                project,
                "--label",
                stage,
            ],
            env=environment(repo, model),
            timeout=left(deadline),
        )
        summary = project / REPORTS / f"{stage}.json"
        data = read(summary)
        data.update(
            rate=receipt["rate"],
            elapsed_seconds=time.monotonic() - started,
            revision=revision(repo),
        )
        stamp(summary, data)


def training_inventory(*, allow_l4):
    lines = (
        command(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        .stdout.strip()
        .splitlines()
    )
    if len(lines) != 1:
        raise ValueError("Training needs exactly one visible GPU")
    name, total, used = [part.strip() for part in lines[0].split(",")]
    capacity = int(total)
    a100 = "A100" in name and 39000 <= capacity <= 85000
    l4 = allow_l4 and name in ("NVIDIA L4", "L4") and 22000 <= capacity <= 25000
    if not (a100 or l4):
        raise ValueError(f"Unapproved training GPU: {name}, {capacity} MiB")
    return name, capacity * 1.048576, int(used) * 1.048576


def smoke_metrics(journals):
    metrics = {}
    samples = set()
    for arm, rows in journals.items():
        if [row["step"] for row in rows] != list(range(11)):
            raise ValueError("Both smoke arms require step 0 and 10 optimizer records")
        for row in (rows[0], rows[-1]):
            samples.add((row["validation_episode"], row["validation_frame"]))
            if not finite(row["validation_loss"]):
                raise ValueError("The fixed held-out loss must be finite")
        for row in rows[1:]:
            if not all(finite(row[key]) for key in ("loss", "grad_norm", "step_seconds")):
                raise ValueError("Smoke loss, gradient norm and step time must be finite")
        metrics[arm] = {
            "validation_episode": rows[0]["validation_episode"],
            "validation_frame": rows[0]["validation_frame"],
            "validation_loss_step_0": rows[0]["validation_loss"],
            "validation_loss_step_10": rows[-1]["validation_loss"],
            "cold_step_seconds": rows[1]["step_seconds"],
            "hot_mean_step_seconds": sum(row["step_seconds"] for row in rows[2:]) / 9,
        }
    if len(samples) != 1:
        raise ValueError("Smoke arms must validate on the same fixed held-out sample")
    return metrics


def train_arms(repo, project, work, deadline, stage, settings, receipt, steps, run_revision):
    drive_free = 110_000_000_000 if stage == "train_formal" else 30_000_000_000
    if (
        shutil.disk_usage(project).free < drive_free
        or shutil.disk_usage(work).free < 64_000_000_000
    ):
        raise OSError("Insufficient space for optimizer and parameter checkpoint staging")
    smoke = stage == "train_smoke"
    name, capacity, baseline = training_inventory(allow_l4=True)
    if not smoke and name not in ("NVIDIA L4", "L4"):
        raise ValueError("Formal training requires the approved single L4")
    if name in ("NVIDIA L4", "L4") and receipt["rate"] > 2.73:
        raise ValueError("The observed L4 training rate exceeds 2.73 CU/h")
    if baseline > 32 or gpu_clients():
        raise ValueError("Training requires a fresh single GPU")
    baseline_path = project / REPORTS / "baseline_pi05.json"
    l4 = read(baseline_path)
    if not l4["eligible_drop"] or (
        l4["revision"] != revision(repo) and file_hash(baseline_path) != REVIEWED_BASELINE
    ):
        raise ValueError("Obtain the reviewed OOD baseline drop before training")
    if stage == "train_formal":
        gate = read(project / REPORTS / "stage31_gate.json")
        minimum = 1.15 * max(row["peak_vram_mb"] for row in gate["arms"].values())
        if capacity < minimum:
            raise ValueError("This GPU lacks the measured smoke headroom")
    print(f"Training GPU: {name}, {capacity:.2f} MB, {receipt['rate']:.2f} CU/h", flush=True)
    setup_start = time.monotonic()
    restore_runtime(repo, project, "pi05", work, deadline)
    restore_assets(repo, project, "pi05", deadline)
    setup_seconds = time.monotonic() - setup_start
    root = project / CHECKPOINTS
    report = project / REPORTS
    memory = {}
    for arm in ARMS:
        with (report / f"{stage}-{arm}.log").open("ab") as stream:
            command(
                [
                    runtime_python("pi05"),
                    "-u",
                    "-m",
                    "lingbot_benchmark.phase3.train",
                    "--arm",
                    arm,
                    "--steps",
                    steps,
                    "--base",
                    runtime_root("pi05") / "weights",
                    "--dataset",
                    project / DATA,
                    "--output",
                    root,
                    "--revision",
                    run_revision,
                    "--base-identity",
                    BASE_ID,
                    "--deadline",
                    deadline,
                    "--gpu",
                    name,
                ],
                env=environment(repo, "pi05"),
                timeout=left(deadline),
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        end = min(deadline, time.monotonic() + 30)
        while gpu_clients() or training_inventory(allow_l4=True)[2] > baseline + 32:
            if time.monotonic() >= end:
                raise RuntimeError("GPU did not return to its process/memory baseline")
            time.sleep(0.5)
        memory[arm] = training_inventory(allow_l4=True)[2]
    arms = {arm: read(root / arm / f"trained-{steps}.json") for arm in ARMS}
    result = {
        "revision": revision(repo),
        "checkpoint_revision": run_revision,
        "steps": steps,
        "arms": arms,
        "gpu": name,
        "capacity_mb": capacity,
        "rate_cu_per_hour": receipt["rate"],
        "release_mb": memory,
        "training_setup_seconds": setup_seconds,
    }
    if stage == "train_smoke":
        journals = {
            arm: [
                json.loads(line) for line in (root / arm / "steps.jsonl").read_text().splitlines()
            ]
            for arm in ARMS
        }
        guarded = (
            max(settings["phase3_meter_used_cu"], receipt["prior_cu"])
            + receipt["reserved_seconds"] * receipt["rate"] / 3600
        )
        result.update(projection(guarded, l4, receipt["rate"], setup_seconds, arms, journals))
        result.update(
            smoke_metrics=smoke_metrics(journals),
            dataset_sha256=file_hash(project / DATA / "dataset_ready.json"),
            ood_sha256=file_hash(repo / "configs/eval/spatial_ood.yaml"),
            baseline_sha256=file_hash(baseline_path),
        )
    marker = report / ("stage31_gate.json" if stage == "train_smoke" else "training_formal.json")
    stamp(marker, result)
    print(f"Phase 3 receipt SHA-256: {file_hash(marker)}")


def formal_admission(repo, project, settings, stage, receipt):
    gate_path = project / REPORTS / "stage31_gate.json"
    if not gate_path.is_file() or file_hash(gate_path) != settings.get("stage31_sha256"):
        raise ValueError("Stage 3.2 requires separate approval of the exact Stage 3.1 receipt")
    gate = read(gate_path)
    steps = settings.get("formal_steps")
    if (
        gate["revision"] not in (revision(repo), REVIEWED_SMOKE_REVISION)
        or steps not in gate["admissible_optimizer_steps"]
        or gate["dataset_sha256"] != file_hash(project / DATA / "dataset_ready.json")
        or gate["ood_sha256"] != file_hash(repo / "configs/eval/spatial_ood.yaml")
        or gate["baseline_sha256"] != file_hash(project / REPORTS / "baseline_pi05.json")
    ):
        raise ValueError("The approved formal matrix, data, or steps changed")
    estimate = next(item for item in gate["estimates"] if item["optimizer_steps_per_arm"] == steps)
    if stage == "train_formal":
        seconds = estimate.get("training_seconds", estimate.get("a100_seconds"))
    else:
        seconds = estimate["l4_seconds"]
    if stage == "train_formal":
        by_arm = {}
        for arm in ARMS:
            checkpoints = project / CHECKPOINTS / arm
            smoke_run = gate["arms"][arm]["run"]
            if (
                smoke_run["revision"] != gate["revision"]
                or smoke_run["arm"] != arm
                or read(checkpoints / "trained-10.json") != gate["arms"][arm]
                or read(checkpoints / "10/complete.json")["run"] != smoke_run
            ):
                raise ValueError("Checkpoint ancestry differs from the approved smoke run")
            completed = [int(path.parent.name) for path in checkpoints.glob("*/complete.json")]
            by_arm[arm] = max(completed, default=0)
            if not 10 <= by_arm[arm] <= steps:
                raise ValueError(
                    "Resume requires the approved smoke checkpoint and optimizer horizon"
                )
        reclaimed = sum(
            max(0, by_arm[arm] - 10) * gate["hot_step_p95_seconds"][arm] for arm in ARMS
        )
        seconds -= 1.25 * reclaimed
    else:
        prior = read(project / REPORTS / "training_formal.json")
        if (
            prior["steps"] != steps
            or prior["revision"] != revision(repo)
            or prior["checkpoint_revision"] != gate["revision"]
            or any(
                prior["arms"][arm]["run"] != gate["arms"][arm]["run"]
                or not prior["arms"][arm]["checkpoint_reloaded"]
                for arm in ARMS
            )
        ):
            raise ValueError("Formal arms have not both completed the approved training")
    adjusted = seconds * settings["rate"] / 3600
    if receipt["reserved_seconds"] < seconds or adjusted + receipt["prior_cu"] > 35:
        raise ValueError(
            "Current live rate and remaining budget cannot support the approved formal stage"
        )
    return steps, gate["revision"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    for name in ("repo", "project", "settings"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cfg = read(args.settings)
    if (
        cfg.get("approval") is not True
        or cfg.get("stage") != args.stage
        or cfg["revision"] != revision(args.repo)
    ):
        raise ValueError("Stage approval and published checkout are required")

    def stop(_signal, _frame):
        raise TimeoutError("Phase 3 outer runtime deadline reached")

    signal.signal(signal.SIGTERM, stop)
    system_preflight(args.project)
    with Path("/content/lingbot-phase3.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with budget(args.project, cfg, args.stage) as (deadline, receipt):
            if args.stage != "cpu":
                require_cpu(args.repo, args.project)
            steps, run_revision = (
                formal_admission(args.repo, args.project, cfg, args.stage, receipt)
                if args.stage.endswith("formal")
                else (10, cfg["revision"])
            )
            with tempfile.TemporaryDirectory(prefix="phase3-") as work:
                if args.stage == "cpu":
                    run_cpu(args.repo, args.project, Path(work), deadline)
                elif args.stage.startswith("train"):
                    train_arms(
                        args.repo,
                        args.project,
                        Path(work),
                        deadline,
                        args.stage,
                        cfg,
                        receipt,
                        steps,
                        run_revision,
                    )
                else:
                    l4_eval(
                        args.repo, args.project, Path(work), deadline, args.stage, receipt, steps
                    )


if __name__ == "__main__":
    main()
