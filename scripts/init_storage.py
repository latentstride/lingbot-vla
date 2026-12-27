from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

MARKER = {"schema_version": 1, "project": "lingbot-vla-benchmark"}
DIRECTORIES = (
    "manifests",
    "cache/wheelhouse",
    "cache/weights",
    "cache/processors",
    "cache/compile",
    "datasets/libero",
    "datasets/training",
    "datasets/ood",
    "checkpoints",
    "runs",
    "videos",
    "reports",
)


def initialize(root):
    root = Path(root)
    marker = root / "manifests" / "storage_schema.json"
    if (
        root.is_symlink()
        or marker.parent.is_symlink()
        or marker.is_symlink()
        or root.exists()
        and not root.is_dir()
    ):
        raise ValueError("Storage root or marker path is not a regular project directory")
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf-8")) != MARKER:
            raise ValueError("Storage project marker is incompatible")
    elif root.exists() and any(root.iterdir()):
        raise ValueError("Existing nonempty directory has no project marker")
    for directory in DIRECTORIES:
        path = root
        for part in Path(directory).parts:
            path = path / part
            if path.is_symlink() or path.exists() and not path.is_dir():
                raise ValueError(f"Invalid project directory: {directory}")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=root) as probe:
        probe.write(b"lingbot")
        probe.flush()
        os.fsync(probe.fileno())
        probe.seek(0)
        if probe.read() != b"lingbot":
            raise OSError("Project storage failed the write/read check")
    # Establish project ownership before creating the rest of the directory tree so that
    # an interrupted setup can be resumed.
    marker.parent.mkdir(exist_ok=True)
    if not marker.exists():
        with marker.open("x", encoding="utf-8") as stream:
            json.dump(MARKER, stream)
    for directory in DIRECTORIES:
        (root / directory).mkdir(parents=True, exist_ok=True)
    return root


def main():
    parser = argparse.ArgumentParser(description="Initialize an isolated project storage root")
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(initialize(args.root))


if __name__ == "__main__":
    main()
