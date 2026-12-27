from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from ..protocol import require

HEX_DIGEST = re.compile(r"[a-f0-9]{64}")


def json_bytes(value):
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identity(value):
    return digest(json_bytes(value))


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class EpisodeStore:
    """One writer per run, with each episode committed by a verified marker."""

    def __init__(self, root, manifest):
        self.root = root
        self.manifest = manifest
        self.config_digest = manifest["config_digest"]
        self.run_id = manifest["run_id"]
        manifest_path = root / "manifest.json"
        expected = json_bytes(manifest)
        if manifest_path.exists():
            require(manifest_path.read_bytes() == expected, "Output belongs to another run")
        else:
            require(not root.exists() or not any(root.iterdir()), "Output directory is not empty")
            self._write_checked(manifest_path, expected)

    def _directory(self, episode_id):
        require(
            isinstance(episode_id, str) and HEX_DIGEST.fullmatch(episode_id), "Invalid episode ID"
        )
        return self.root / "episodes" / episode_id[:2] / episode_id

    def _matches(self, episode_id, record):
        return (
            isinstance(record, dict)
            and record.get("episode_id") == episode_id
            and record.get("run_id") == self.run_id
            and record.get("config_digest") == self.config_digest
            and record.get("status") in ("complete", "smoke_only")
        )

    @staticmethod
    def _write_checked(path, data):
        atomic_write(path, data)
        require(path.read_bytes() == data, "Storage read-back mismatch")

    def load(self, episode_id):
        directory = self._directory(episode_id)
        try:
            marker = json.loads((directory / "complete.json").read_bytes())
            content = (directory / "episode.jsonl").read_bytes()
            if marker["size"] != len(content) or marker["digest"] != digest(content):
                return None
            record = json.loads(content)
            if not self._matches(episode_id, record):
                return None
            relpath, expected = record.get("video_relpath"), record.get("video_digest")
            if relpath is not None:
                if relpath != f"videos/{episode_id}.mp4":
                    return None
                if digest((self.root / relpath).read_bytes()) != expected:
                    return None
            return record
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            return None

    def save(self, record, *, video=None):
        episode_id = record["episode_id"]
        require(self._matches(episode_id, record), "Record is not a completed episode in this run")
        existing = self.load(episode_id)
        if existing is not None:
            return existing
        directory = self._directory(episode_id)
        marker = directory / "complete.json"
        marker.unlink(missing_ok=True)
        record = dict(record, video_relpath=None, video_digest=None)
        if video is not None:
            destination = f"videos/{episode_id}.mp4"
            self._write_checked(self.root / destination, video)
            record.update(video_relpath=destination, video_digest=digest(video))
        content = json_bytes(record)
        self._write_checked(directory / "episode.jsonl", content)
        self._write_checked(marker, json_bytes({"size": len(content), "digest": digest(content)}))
        require(self.load(episode_id) == record, "Episode commit did not verify")
        return record

    def save_error(self, record):
        require(
            record.get("status") == "error"
            and record.get("run_id") == self.run_id
            and record.get("config_digest") == self.config_digest,
            "Invalid error record",
        )
        episode_id = record["episode_id"]
        self._directory(episode_id)
        self._write_checked(self.root / "logs" / f"{episode_id}.jsonl", json_bytes(record))

    def aggregate(self, episode_ids):
        records = []
        for episode_id in dict.fromkeys(episode_ids):
            record = self.load(episode_id)
            if record is not None:
                records.append(record)
        self._write_checked(self.root / "episodes.jsonl", b"".join(map(json_bytes, records)))
        return records
