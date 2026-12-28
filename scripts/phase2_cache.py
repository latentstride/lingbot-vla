from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from urllib.parse import quote

from phase1_colab import command, file_hash

PYTHONS = {"pi05": "3.11.12", "lingbot": "3.12.3"}
SOURCES = {
    "pi05": (
        "https://github.com/Physical-Intelligence/openpi.git",
        "215abfb217dbac7d5f1273282331b9b1866c0479",
    ),
    "lingbot": (
        "https://github.com/s1ghhh/VLADrop.git",
        "782d3e567c74fa90492588c1ad49351bde61cb7a",
    ),
}
LEROBOT = "0cf864870cf29f4738d3ade893e6fd13fbd7cdb5"
VLADROP_PATH = Path("source/models/lingbot-vla/lingbot-vla")


def left(deadline):
    remaining = deadline - time.monotonic()
    if remaining < 1:
        raise TimeoutError("Phase 2 budget deadline reached")
    return remaining


def stamp(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    temporary.replace(path)


def runtime_root(model):
    return Path("/content") / f"lingbot-phase2-{model}"


def runtime_python(model):
    return runtime_root(model) / f".venv-{model}" / "bin" / "python"


def isolated_env():
    env = dict(os.environ)
    for key in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME", "UV_PROJECT_ENVIRONMENT"):
        env.pop(key, None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYNPUT_BACKEND"] = "dummy"
    return env


def checkout(url, revision, destination, deadline):
    command(["git", "init", "-q", destination], timeout=left(deadline))
    command(
        ["git", "-C", destination, "fetch", "--depth", "1", url, revision],
        timeout=min(180, left(deadline)),
        env=dict(isolated_env(), GIT_LFS_SKIP_SMUDGE="1"),
    )
    command(
        ["git", "-C", destination, "checkout", "--detach", "FETCH_HEAD"], timeout=left(deadline)
    )
    current = command(
        ["git", "-C", destination, "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=left(deadline),
    ).stdout.strip()
    if current != revision:
        raise ValueError("Model source revision mismatch")


def runtime_paths(repo, project, model):
    lock = (
        repo
        / "envs"
        / model
        / ("requirements-linux-py312.lock" if model == "lingbot" else "requirements.in")
    )
    source_rev = SOURCES[model][1]
    expected = {
        "platform": "Linux x86_64",
        "model": model,
        "code_rev": source_rev,
        "python": PYTHONS[model],
        "dependency_manifest_sha256": file_hash(lock),
        "bundle_root": str(runtime_root(model)),
    }
    if model == "lingbot":
        expected["flash_attention_manifest_sha256"] = file_hash(
            lock.with_name("flash-attention.json")
        )
    root = project / "cache" / "wheelhouse" / "phase2" / f"{model}-{source_rev[:7]}"
    return lock, expected, root / "runtime.tar.gz", root / "runtime.json"


def runtime_marker(expected, archive, marker):
    data = json.loads(marker.read_text())
    if any(
        data.get(key) != value for key, value in expected.items()
    ) or archive.stat().st_size != data.get("bytes"):
        raise ValueError(f"Incompatible Phase 2 cache at {marker.parent}")
    return data


def copy_verified(source, destination, expected, deadline):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    digest = hashlib.sha256()
    size = 0
    try:
        with source.open("rb") as incoming, temporary.open("wb") as outgoing:
            for block in iter(lambda: incoming.read(8 * 1024 * 1024), b""):
                left(deadline)
                size += len(block)
                digest.update(block)
                outgoing.write(block)
        if size != expected["bytes"] or digest.hexdigest() != expected["sha256"]:
            raise ValueError(f"Cache copy failed integrity check for {source.name}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def install_runtime(repo, project, model, uv, deadline):
    lock, expected, archive, marker = runtime_paths(repo, project, model)
    if marker.exists():
        cached = runtime_marker(expected, archive, marker)
        if file_hash(archive) != cached["sha256"]:
            raise ValueError(f"Cannot reuse corrupt Phase 2 environment: {archive.name}")
        return
    root = runtime_root(model)
    root.mkdir()
    source = root / "source"
    runner = runtime_python(model)
    env = dict(
        isolated_env(),
        UV_PYTHON_INSTALL_DIR=str(root / "python"),
        UV_PROJECT_ENVIRONMENT=str(runner.parent.parent),
        UV_LINK_MODE="copy",
        UV_CACHE_DIR=str(root / "uv-cache"),
        GIT_LFS_SKIP_SMUDGE="1",
    )
    scratch = root.with_suffix(".tar.gz")
    try:
        checkout(*SOURCES[model], source, deadline)
        command(
            [uv, "python", "install", "--no-bin", PYTHONS[model]], env=env, timeout=left(deadline)
        )
        python = command(
            [uv, "python", "find", "--managed-python", PYTHONS[model]],
            env=env,
            capture_output=True,
            text=True,
            timeout=left(deadline),
        ).stdout.strip()
        if root not in Path(python).resolve().parents:
            raise RuntimeError("Model Python was installed outside the portable runtime bundle")
        if model == "pi05":
            command(
                [uv, "sync", "--locked", "--no-dev", "--python", python],
                env=env,
                cwd=source,
                timeout=left(deadline),
            )
            probe = "import jax, msgpack, yaml; from openpi.training.config import get_config; assert get_config('pi05_libero').model.action_horizon == 10"
            env["JAX_PLATFORMS"] = "cpu"
        else:
            command(
                [uv, "venv", "--python", python, runner.parent.parent],
                env=env,
                timeout=left(deadline),
            )
            source_line = f"lerobot @ git+https://github.com/huggingface/lerobot.git@{LEROBOT}"
            lines = lock.read_text().splitlines()
            if lines.count(source_line) != 1:
                raise ValueError("LeRobot source pin does not match the resolved runtime lock")
            wheel_lock = root / "wheel-lock.txt"
            wheel_lock.write_text("\n".join(line for line in lines if line != source_line) + "\n")
            command(
                [
                    uv,
                    "pip",
                    "sync",
                    "--python",
                    runner,
                    "--require-hashes",
                    "--extra-index-url",
                    "https://download.pytorch.org/whl/cu128",
                    "--index-strategy",
                    "unsafe-best-match",
                    wheel_lock,
                ],
                env=env,
                timeout=left(deadline),
            )
            lerobot = root / "lerobot"
            checkout("https://github.com/huggingface/lerobot.git", LEROBOT, lerobot, deadline)
            command(
                [
                    uv,
                    "pip",
                    "install",
                    "--python",
                    runner,
                    "--no-deps",
                    "--no-build-isolation",
                    lerobot,
                ],
                env=env,
                timeout=left(deadline),
            )
            flash = json.loads(lock.with_name("flash-attention.json").read_text())
            wheel = root / flash["filename"]
            command(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--retry",
                    "3",
                    "--silent",
                    "--show-error",
                    "--output",
                    wheel,
                    flash["url"],
                ],
                timeout=left(deadline),
            )
            if wheel.stat().st_size != flash["bytes"] or file_hash(wheel) != flash["sha256"]:
                raise ValueError("FlashAttention Linux wheel integrity check failed")
            command(
                [uv, "pip", "install", "--python", runner, "--no-deps", wheel],
                env=env,
                timeout=left(deadline),
            )
            wheel.unlink()
            env["PYTHONPATH"] = str(root / VLADROP_PATH)
            probe = (
                "import torch, flash_attn, msgpack, yaml; "
                "from lerobot.configs.policies import PreTrainedConfig; "
                "from deploy.lingbot_robotwin_policy import LingBotVlaInferencePolicy; "
                "assert torch.version.cuda == '12.8' and torch._C._GLIBCXX_USE_CXX11_ABI"
            )
        command([uv, "pip", "check", "--python", runner], env=env, timeout=left(deadline))
        command([runner, "-c", probe], env=env, timeout=min(120, left(deadline)))
        shutil.rmtree(root / "uv-cache", ignore_errors=True)
        command(["tar", "-czf", scratch, "-C", root.parent, root.name], timeout=left(deadline))
        summary = {**expected, "bytes": scratch.stat().st_size, "sha256": file_hash(scratch)}
        copy_verified(scratch, archive, summary, deadline)
        if file_hash(archive) != summary["sha256"]:
            raise ValueError("Uploaded Phase 2 environment has the wrong SHA-256")
        stamp(marker, summary)
    finally:
        scratch.unlink(missing_ok=True)
        shutil.rmtree(root)


def restore_runtime(repo, project, model, work, deadline):
    _, expected, archive, marker = runtime_paths(repo, project, model)
    data = runtime_marker(expected, archive, marker)
    local = work / f"{model}-runtime.tar.gz"
    copy_verified(archive, local, data, deadline)
    try:
        command(
            ["tar", "-xzf", local, "--no-same-owner", "-C", runtime_root(model).parent],
            timeout=left(deadline),
        )
    finally:
        local.unlink(missing_ok=True)
    return data


def upstream_url(entry):
    path = quote(entry["object"], safe="/")
    if entry["service"] == "gcs":
        return f"https://storage.googleapis.com/{entry['bucket']}/{path}?generation={entry['generation']}"
    return f"https://huggingface.co/{entry['repo']}/resolve/{entry['revision']}/{path}"


def verify_asset(path, entry, deadline):
    method = entry["method"]
    if method == "crc32c":
        from google_crc32c import Checksum

        upstream = Checksum()
    elif method == "git-blob":
        upstream = hashlib.sha1(f"blob {entry['bytes']}\0".encode())
    else:
        upstream = hashlib.new(method)
    sha256 = hashlib.sha256()
    size = 0
    with path.open("rb") as asset:
        for block in iter(lambda: asset.read(8 * 1024 * 1024), b""):
            left(deadline)
            size += len(block)
            upstream.update(block)
            sha256.update(block)
    upstream_digest = (
        base64.b64encode(upstream.digest()).decode()
        if method in ("crc32c", "md5")
        else upstream.hexdigest()
    )
    if size != entry["bytes"] or upstream_digest != entry["checksum"]:
        raise ValueError(f"Upstream checksum or size mismatch: {entry['path']}")
    return {"bytes": size, "sha256": sha256.hexdigest()}


def asset_paths(repo, project, model):
    manifest = repo / "configs" / "models" / f"{model}_assets.json"
    marker = project / "cache" / "weights" / "phase2" / model / "verified.json"
    entries = json.loads(manifest.read_text())["assets"]
    return entries, file_hash(manifest), marker


def asset_destination(project, model, item):
    kind, relative = item["path"].split("/", 1)
    category = {"weights": "weights", "processor": "processors"}[kind]
    return project / "cache" / category / "phase2" / model / relative


def cached_asset_path(path):
    # Drive may expose the previous name after a large upload is renamed in the cloud.
    previous = path.with_suffix(path.suffix + ".partial")
    if not path.is_file() and previous.is_file():
        print(f"Validating Drive rename alias for {path.name}")
        return previous
    return path


def cache_assets(repo, project, model, deadline):
    entries, manifest_digest, marker = asset_paths(repo, project, model)
    cached = json.loads(marker.read_text()) if marker.is_file() else {}
    cached_files = cached["files"] if cached.get("manifest_sha256") == manifest_digest else {}
    verified = {}
    for entry in entries:
        destination = asset_destination(project, model, entry)
        receipt = cached_files.get(entry["path"])
        source = cached_asset_path(destination) if receipt else destination
        if source.is_file():
            values = verify_asset(source, entry, deadline)
            if source != destination and values != receipt:
                raise ValueError(
                    f"Drive rename alias does not match the verified receipt: {source}"
                )
            verified[entry["path"]] = values
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        print(f"{model}: download and verify {entry['path']} ({entry['bytes']:,} bytes)")
        temporary = destination.with_suffix(destination.suffix + ".partial")
        # Download locally first so resumed HTTP transfers never expose incomplete Drive files.
        local = Path("/content") / f"lingbot-phase2-download-{model}"
        command(
            [
                "curl",
                "--fail",
                "--location",
                "--retry",
                "3",
                "--retry-all-errors",
                "--connect-timeout",
                "20",
                "--silent",
                "--show-error",
                "--output",
                local,
                upstream_url(entry),
            ],
            timeout=left(deadline),
        )
        try:
            values = verify_asset(local, entry, deadline)
            copy_verified(local, temporary, values, deadline)
            if file_hash(temporary) != values["sha256"]:
                raise ValueError("Uploaded model asset has the wrong SHA-256")
            temporary.replace(destination)
            verified[entry["path"]] = values
        finally:
            local.unlink(missing_ok=True)
            temporary.unlink(missing_ok=True)
    stamp(marker, {"manifest_sha256": manifest_digest, "files": verified})


def restore_assets(repo, project, model, deadline):
    entries, expected, marker = asset_paths(repo, project, model)
    verified = json.loads(marker.read_text())
    if verified["manifest_sha256"] != expected or set(verified["files"]) != {
        item["path"] for item in entries
    }:
        raise ValueError("Cache receipt belongs to a different asset manifest")
    root = runtime_root(model)
    for entry in entries:
        receipt = verified["files"][entry["path"]]
        if receipt["bytes"] != entry["bytes"]:
            raise ValueError("Cached asset size disagrees with upstream metadata")
        source = cached_asset_path(asset_destination(project, model, entry))
        copy_verified(source, root / entry["path"], receipt, deadline)
