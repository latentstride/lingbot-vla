from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
import zlib
from pathlib import PurePosixPath

MAX_BYTES = 5 * 1024 * 1024
PHASE5_PNG = {
    "phase2-models.png",
    "phase3-ood.png",
    "phase3-loss-curves.png",
    "phase4-realtime.png",
}
PHASE5_GIF = {"task-2-init-0-delay-200ms.gif", "task-4-init-0-delay-200ms.gif"}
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
LOCAL_ROOTS = {"data", "artifacts", "runs", "checkpoints", "outputs", "local_notes"}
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
EMAIL = re.compile(r"(?<![\w./])\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)


def git(*args):
    return subprocess.check_output(["git", *args])


def clean_png(blob):
    """Accept bounded RGB(A) plots with no text, profile, or appended payload."""
    if not blob.startswith(b"\x89PNG\r\n\x1a\n"):
        return False
    offset, chunks = 8, []
    while len(blob) - offset >= 12:
        size, kind = struct.unpack_from(">I4s", blob, offset)
        stop = offset + 8 + size
        if stop + 4 > len(blob) or kind not in (b"IHDR", b"pHYs", b"IDAT", b"IEND"):
            return False
        (crc,) = struct.unpack_from(">I", blob, stop)
        if zlib.crc32(blob[offset + 4 : stop]) != crc:
            return False
        chunks.append(kind)
        if kind == b"IHDR":
            if size != 13:
                return False
            width, height, depth, color, compress, filter_mode, interlace = struct.unpack_from(
                ">IIBBBBB", blob, offset + 8
            )
            if not (
                0 < width <= 4096
                and 0 < height <= 4096
                and depth == 8
                and color in (2, 6)
                and (compress, filter_mode, interlace) == (0, 0, 0)
            ):
                return False
        if kind == b"pHYs" and size != 9:
            return False
        if kind == b"IEND":
            order = b"".join(chunks)
            return (
                size == 0
                and stop + 4 == len(blob)
                and bool(re.fullmatch(rb"IHDR(?:pHYs)?(?:IDAT)+IEND", order))
            )
        offset = stop + 4
    return False


def _gif_subblocks(blob, offset):
    while offset < len(blob):
        size = blob[offset]
        if size == 0:
            return offset + 1
        offset += 1 + size
    return len(blob)


def clean_gif(blob):
    """Accept image blocks, frame timing and infinite-loop metadata only."""
    if not blob.startswith(b"GIF89a") or len(blob) < 14:
        return False
    width, height, packed = struct.unpack_from("<HHB", blob, 6)
    if not (0 < width <= 768 and 0 < height <= 304):
        return False
    offset = 13 + (3 << ((packed & 7) + 1) if packed & 128 else 0)
    loop = b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00"
    if blob[offset : offset + len(loop)] != loop:
        return False
    offset += len(loop)
    frames = 0
    while offset < len(blob):
        if blob[offset] == 0x3B:
            return offset + 1 == len(blob) and frames > 1
        if (
            blob[offset : offset + 3] == b"\x21\xf9\x04"
            and blob[offset + 7 : offset + 8] == b"\x00"
        ):
            offset += 8
            continue
        if blob[offset] != 0x2C or offset + 10 >= len(blob):
            return False
        x, y, w, h, packed = struct.unpack_from("<HHHHB", blob, offset + 1)
        if not (0 < w <= width - x and 0 < h <= height - y):
            return False
        offset += 10 + (3 << ((packed & 7) + 1) if packed & 128 else 0)
        if offset >= len(blob) or not 2 <= blob[offset] <= 8:
            return False
        offset = _gif_subblocks(blob, offset + 1)
        frames += 1
    return False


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
    if parsed.parent == PurePosixPath("docs/assets"):
        if parsed.name in PHASE5_PNG:
            return result if clean_png(blob) else result + ["invalid Phase 5 figure PNG"]
        if parsed.name in PHASE5_GIF:
            valid = len(blob) < 3 * 1024 * 1024 and clean_gif(blob)
            return result if valid else result + ["invalid or oversized Phase 5 demo GIF"]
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
    if any(
        not address.lower().endswith("@users.noreply.github.com")
        for address in EMAIL.findall(source)
    ):
        result.append("email address outside GitHub noreply domain")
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
