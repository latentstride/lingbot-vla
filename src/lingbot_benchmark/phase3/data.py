from __future__ import annotations

import hashlib
import io
import json
import random
from functools import lru_cache

from ..eval.storage import atomic_write, identity, json_bytes
from ..protocol import require

REPOSITORY = "physical-intelligence/libero"
REVISION = "a4336d589d589045d1c56423ffdf3b88a0e19b1f"
SPLIT_SEED = 31017
TRAIN_TASKS = (32, 33, 35, 37, 39)
HELD_OUT_TASKS = (30, 31, 34, 36, 38)
META = ("meta/info.json", "meta/tasks.jsonl", "meta/episodes.jsonl")


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def plan_split(meta):
    info = json.loads((meta / "info.json").read_text())
    require(
        info["codebase_version"] == "v2.0" and info["fps"] == 10,
        "Unexpected pinned LIBERO recording format",
    )
    mapping = {row["task"]: row["task_index"] for row in read_lines(meta / "tasks.jsonl")}
    by_task = {task: [] for task in TRAIN_TASKS}
    ids = set()
    for row in read_lines(meta / "episodes.jsonl"):
        episode = row["episode_index"]
        require(episode not in ids and len(row["tasks"]) == 1, "Invalid demonstration index")
        ids.add(episode)
        (instruction,) = row["tasks"]
        task = mapping[instruction]
        if task in by_task:
            relative = info["data_path"].format(
                episode_chunk=episode // info["chunks_size"], episode_index=episode
            )
            by_task[task].append(
                {
                    "episode": episode,
                    "task": task,
                    "instruction": instruction,
                    "length": row["length"],
                    "path": relative,
                }
            )
    split = {"train": [], "validation": []}
    for task, rows in by_task.items():
        ordered = sorted(rows, key=lambda row: identity([SPLIT_SEED, task, row["episode"]]))
        require(len(ordered) >= 30, "Insufficient demonstrations for fixed episode-level split")
        split["train"].extend(ordered[:24])
        split["validation"].extend(ordered[24:30])
    return {
        "dataset": REPOSITORY,
        "revision": REVISION,
        "seed": SPLIT_SEED,
        "recording_hz": 10,
        **split,
    }


def download_data(root, deadline):
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    root.mkdir(parents=True, exist_ok=True)

    def items(paths):
        result = api.get_paths_info(REPOSITORY, paths, repo_type="dataset", revision=REVISION)
        require(
            {entry.path for entry in result} == set(paths), "Pinned dataset manifest is incomplete"
        )
        return result

    def fetch(entry):
        path = root / entry.path
        lfs = entry.lfs
        expected = lfs.sha256 if lfs else entry.blob_id
        method = "sha256" if lfs else "sha1"
        if not path.is_file():
            deadline()
            hf_hub_download(
                REPOSITORY,
                entry.path,
                repo_type="dataset",
                revision=REVISION,
                local_dir=root,
                etag_timeout=15,
            )
        digest = hashlib.new(method)
        if not lfs:
            digest.update(f"blob {entry.size}\0".encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                deadline()
                digest.update(block)
        require(
            path.stat().st_size == entry.size and digest.hexdigest() == expected,
            f"Demonstration checksum mismatch: {entry.path}",
        )
        return {"bytes": entry.size, "method": method, "hash": expected}

    proofs = {entry.path: fetch(entry) for entry in items(META)}
    plan = plan_split(root / "meta")
    paths = [row["path"] for key in ("train", "validation") for row in plan[key]]
    proofs.update({entry.path: fetch(entry) for entry in items(paths)})
    atomic_write(root / "dataset_ready.json", json_bytes({**plan, "verified_files": proofs}))


def checked_plan(root, deadline=lambda: None):
    ready = json.loads((root / "dataset_ready.json").read_text())
    proof = ready.pop("verified_files")
    expected = plan_split(root / "meta")
    require(ready == expected, "Training split differs from the pinned dataset")
    selected = ready["train"] + ready["validation"]
    require(
        set(proof) == set(META) | {row["path"] for row in selected}, "Incomplete dataset receipt"
    )
    require(
        len({row["episode"] for row in selected}) == len(selected), "Episode leakage across splits"
    )
    for relative, source in proof.items():
        hashed = hashlib.new(source["method"])
        if source["method"] == "sha1":
            hashed.update(f"blob {source['bytes']}\0".encode())
        path = root / relative
        deadline()
        require(path.stat().st_size == source["bytes"], f"Changed demonstration bytes: {relative}")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                deadline()
                hashed.update(block)
        require(hashed.hexdigest() == source["hash"], f"Changed demonstration content: {relative}")
    return ready


@lru_cache(maxsize=2)
def read_episode(path):
    from pyarrow import parquet

    return parquet.read_table(
        path, columns=["image", "wrist_image", "state", "actions"]
    ).to_pydict()


def sample_image(cell, dx, dy):
    import numpy as np
    from PIL import Image

    with Image.open(io.BytesIO(cell["bytes"])) as asset:
        pixels = np.asarray(asset.convert("RGB"))
    require(pixels.shape == (256, 256, 3), "Unexpected public demonstration image")
    if dx == 0 and dy == 0:
        return pixels
    padded = np.pad(pixels, ((4, 4), (4, 4), (0, 0)), mode="edge")
    return padded[4 + dy : 260 + dy, 4 + dx : 260 + dx, :]


def batch(root, rows, step, seed, transform, *, training):
    import jax
    import numpy as np
    from openpi.models.model import Observation

    rng = random.Random(int(identity([seed, step, training])[:15], 16))
    example = rng.choice(rows)
    table = read_episode(root / example["path"])
    require(len(table["state"]) == example["length"], "Episode length differs from its receipt")
    index = rng.randrange(example["length"])
    last = example["length"] - 1
    dx, dy = (rng.randint(-4, 4), rng.randint(-4, 4)) if training else (0, 0)
    features = {
        "image": sample_image(table["image"][index], dx, dy),
        "wrist_image": sample_image(table["wrist_image"][index], dx, dy),
        "state": np.asarray(table["state"][index], dtype=np.float32),
        "actions": np.asarray(
            [table["actions"][min(i, last)] for i in range(index, index + 10)], dtype=np.float32
        ),
        "prompt": example["instruction"],
    }
    require(
        features["state"].shape == (8,) and features["actions"].shape == (10, 7),
        "Unexpected dynamic state or action shape",
    )
    features = jax.tree.map(lambda value: np.asarray(value)[None], transform(features))
    return (Observation.from_dict(features), features["actions"]), example["episode"], index
