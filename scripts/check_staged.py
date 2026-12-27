from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import PurePosixPath

MAX_BYTES = 5 * 1024 * 1024
FORBIDDEN_SUFFIXES = {
    ".safetensors",
    ".ckpt",
    ".pt",
    ".pth",
    ".bin",
    ".onnx",
    ".gguf",
    ".h5",
    ".hdf5",
    ".parquet",
    ".arrow",
    ".npz",
    ".npy",
    ".pruned_init",
    ".mp4",
    ".mov",
    ".avi",
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".tar",
    ".zip",
    ".gz",
}
LOCAL_ROOTS = {"data", "artifacts", "runs", "checkpoints", "outputs"}
SECRET_PATTERNS = (
    re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"),
    re.compile(
        r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
        r"hf_[A-Za-z0-9]{20,}|sk-(?:proj-)?[A-Za-z0-9_-]{20,}|AIza[A-Za-z0-9_-]{35}|"
        r"AKIA[A-Z0-9]{16}|xox[baprs]-[A-Za-z0-9-]{15,})\b"
    ),
    re.compile(
        r"""(?im)(?:token|api_key|client_secret|private_key|password)["']?\s*[:=]\s*["']"""
        r"""(?!<|example|placeholder|your_|replace)[A-Za-z0-9/+_-]{12,}["']"""
    ),
    re.compile(r"https?://[^/\s:@]+:[^/\s@]+@"),
)
LOCAL_PATH = re.compile(
    r"""(?i)(?<![A-Za-z0-9/])(?:/(?:Users|home|private/var/folders|opt/anaconda3)/[^\s'"|)]+|"""
    r"""[A-Z]:[\\/](?:Users|Documents and Settings)[\\/][^\s'"|)]+)"""
)


def git(*args):
    return subprocess.check_output(["git", *args])


def scan(path, blob):
    parsed = PurePosixPath(path)
    name = parsed.name.lower()
    result = []
    if (
        parsed.suffix.lower() in FORBIDDEN_SUFFIXES
        or parsed.parts[0] in LOCAL_ROOTS
        or any(part.startswith(".venv") for part in parsed.parts)
        or name.startswith(("credentials", "service-account", "service_account"))
        or (name.startswith(".env") and name != ".env.example")
        or ".ipynb_checkpoints" in parsed.parts
    ):
        result.append("forbidden credential or artifact path")
    if len(blob) > MAX_BYTES:
        return result + ["blob exceeds 5 MiB"]
    if LOCAL_PATH.search(path):
        result.append("machine-local absolute path")
    try:
        source = blob.decode("utf-8")
    except UnicodeDecodeError:
        return result + ["binary blob requires review"]
    if source.startswith("version https://git-lfs.github.com/spec/v1"):
        result.append("Git LFS pointer")
    if any(pattern.search(source) for pattern in SECRET_PATTERNS):
        result.append("possible committed credential")
    if LOCAL_PATH.search(source):
        result.append("machine-local absolute path")
    if parsed.suffix == ".ipynb":
        try:
            notebook = json.loads(source)
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code" and (
                    cell["outputs"] != [] or cell["execution_count"] is not None
                ):
                    result.append("notebook has cell output or execution count")
                    break
            metadata = notebook.get("metadata", {})
            if {"widgets", "authorship_tag"} & set(metadata) or metadata.get("colab", {}).get(
                "authorship_tag"
            ):
                result.append("notebook has execution or account metadata")
        except (ValueError, TypeError, KeyError, AttributeError):
            result.append("invalid notebook")
    return result


def main():
    parser = argparse.ArgumentParser(description="Scan Git index blobs before publication")
    parser.add_argument("--all-tracked", action="store_true")
    args = parser.parse_args()
    paths = (
        git("ls-files", "-z")
        if args.all_tracked
        else git("diff", "--cached", "--name-only", "--diff-filter=ACMRT", "-z")
    )
    failures = 0
    files = list(dict.fromkeys(path.decode("utf-8") for path in paths.split(b"\0") if path))
    for path in files:
        oid = git("rev-parse", "--verify", f":{path}").strip().decode("ascii")
        size = int(git("cat-file", "-s", oid))
        if size > MAX_BYTES:
            findings = ["blob exceeds 5 MiB"]
        else:
            findings = scan(path, git("cat-file", "blob", oid))
        for finding in findings:
            print(f"{path}: {finding}")
        failures += bool(findings)
    print(f"Git index scan: {len(files)} file(s), {failures} failure(s)")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
