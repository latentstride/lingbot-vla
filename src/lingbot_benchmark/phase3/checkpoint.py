from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from ..eval.storage import atomic_write, json_bytes
from ..protocol import require


def file_sha(path, deadline=lambda: None):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            deadline()
            digest.update(block)
    return digest.hexdigest()


def put(source, dest, deadline):
    dest.parent.mkdir(parents=True, exist_ok=True)
    info = {"bytes": source.stat().st_size, "sha256": file_sha(source, deadline)}
    partial = dest.with_suffix(".partial")
    try:
        with source.open("rb") as incoming, partial.open("wb") as outgoing:
            for block in iter(lambda: incoming.read(8 * 1024 * 1024), b""):
                deadline()
                outgoing.write(block)
        verify(partial, info, deadline)
        partial.replace(dest)
    finally:
        partial.unlink(missing_ok=True)
    return info


def verify(path, info, deadline):
    require(
        path.is_file()
        and path.stat().st_size == info["bytes"]
        and file_sha(path, deadline) == info["sha256"],
        f"Invalid checkpoint file: {path.name}",
    )


def completed_steps(root):
    return sorted(
        int(path.parent.name)
        for path in root.glob("*/complete.json")
        if path.parent.name.isdecimal()
    )


def read_receipt(path, run):
    receipt = json.loads((path / "complete.json").read_text())
    require(
        receipt["run"] == run and receipt["step"] == int(path.name),
        "Checkpoint belongs to another run",
    )
    return receipt


def save_step(root, step, run, parameters, optimizer, deadline):
    import numpy as np

    folder = root / str(step)
    require(not (folder / "complete.json").exists(), "Checkpoint has already been committed")
    with tempfile.TemporaryDirectory() as working:
        staging = Path(working)
        np.savez(
            staging / "params.npz", **{"/".join(k): np.asarray(v) for k, v in parameters.items()}
        )
        np.savez(staging / "optimizer.npz", *(np.asarray(v) for v in optimizer))
        files = {
            name: put(staging / name, folder / name, deadline)
            for name in ("params.npz", "optimizer.npz")
        }
    receipt = {"step": step, "run": run, "files": files}
    atomic_write(folder / "complete.json", json_bytes(receipt))
    return receipt


def load_step(folder, receipt, deadline, *, optimizer=True):
    import numpy as np

    files = receipt["files"]
    names = ("params.npz", "optimizer.npz") if optimizer else ("params.npz",)
    with tempfile.TemporaryDirectory() as working:
        restored = []
        for name in names:
            source = folder / name
            alias = source.with_suffix(".partial")
            if not source.is_file() and alias.is_file():
                source = alias
            local = Path(working) / name
            with source.open("rb") as incoming, local.open("wb") as outgoing:
                for block in iter(lambda: incoming.read(8 * 1024 * 1024), b""):
                    deadline()
                    outgoing.write(block)
            verify(local, files[name], deadline)
            with np.load(local, allow_pickle=False) as data:
                if name == "params.npz":
                    restored.append({tuple(k.split("/")): data[k] for k in data.files})
                else:
                    restored.append([data[f"arr_{i}"] for i in range(len(data.files))])
    return restored


def reopen_journal(path, step):
    if path.exists():
        written = []
        for line in path.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n"):
                break
            entry = json.loads(line)
            if entry["step"] <= step:
                written.append(entry)
        require(
            [entry["step"] for entry in written] == list(range(1, step + 1)),
            "Checkpoint needs a complete committed training journal",
        )
        atomic_write(path, b"".join(json_bytes(row) for row in written))
    else:
        require(step == 0, "Checkpoint exists without its training journal")
