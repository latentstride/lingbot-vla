from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from ..eval.storage import HEX_DIGEST, atomic_write, digest
from ..protocol import DELAYS, MODES, require, uint
from .video import FPS, FRAME_SHAPE, probe_video

LABELS = ("Sync Chunk", "Async TE", "RTC Guided")
HEADER = 48
COMPARISON_SHAPE = (FRAME_SHAPE[0] + HEADER, FRAME_SHAPE[1] * len(MODES), FRAME_SHAPE[2])


def caption_font():
    tool = shutil.which("fc-match")
    require(tool is not None, "FFmpeg captions require a font file or fc-match")
    result = subprocess.run(
        [tool, "-f", "%{file}\n", "sans-serif"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    paths = result.stdout.splitlines()
    require(paths and Path(paths[0]).is_file(), "No system font found for comparison captions")
    return Path(paths[0])


def _panel(index, label, row, frames):
    final_step = row["steps"]
    extra = frames - (final_step + 1)
    mode = f"{label}  |  {row['delay_ms']} ms"
    status = "SUCCESS" if row["success"] else "FAILED"
    terminal_color = "0x9aedb2" if row["success"] else "0xffa8a8"
    style = "drawtext=fontfile=captions.ttf:fontsize=15:fontcolor=white"
    return (
        f"[{index}:v]setpts=PTS-STARTPTS,tpad=stop={extra}:stop_mode=clone,"
        f"pad=iw:ih+{HEADER}:0:{HEADER}:color=0x13263b,"
        f"{style}:text='{mode}':x=9:y=5,"
        f"{style}:text='Step %{{n}}':x=9:y=26:enable='lt(n,{final_step})',"
        f"{style}:text='Step {final_step}':x=9:y=26:enable='gte(n,{final_step})',"
        f"{style}:text='RUNNING':x=w-tw-9:y=26:enable='lt(n,{final_step})',"
        f"drawtext=fontfile=captions.ttf:fontsize=15:fontcolor={terminal_color}:"
        f"text='{status}':x=w-tw-9:y=26:enable='gte(n,{final_step})'[p{index}]"
    )


def compose_comparison(root, records, destination, *, font=None):
    """Stack three upright source videos on their common simulation clock."""
    rows = {row["mode"]: row for row in records}
    require(len(records) == len(rows) == 3 and set(rows) == set(MODES), "Need one video per mode")
    matched = (
        "run_id",
        "task_id",
        "init_state_index",
        "init_state_digest",
        "bddl_digest",
        "seed",
        "policy_seed",
        "delay_ms",
        "model_id",
        "ckpt_rev",
        "control_hz",
    )
    require(
        len({tuple(row[key] for key in matched) for row in records}) == 1
        and all(
            row["control_hz"] == FPS
            and type(row["success"]) is bool
            and uint(row["steps"])
            and uint(row["delay_ms"])
            and row["delay_ms"] in DELAYS
            for row in records
        ),
        "Comparison requires the same model, task, initial state, seeds and delay",
    )
    frames = max(row["steps"] for row in records) + 1
    command = ["ffmpeg", "-nostdin", "-v", "error", "-filter_complex_threads", "1"]
    filters = []
    for index, (mode, label) in enumerate(zip(MODES, LABELS)):
        row = rows[mode]
        require(
            HEX_DIGEST.fullmatch(row["episode_id"])
            and row["video_relpath"] == f"videos/{row['episode_id']}.mp4",
            "Missing source video",
        )
        source = root / row["video_relpath"]
        require(digest(source.read_bytes()) == row["video_digest"], "Source MP4 checksum mismatch")
        command.extend(("-threads", "1", "-i", str(source.resolve())))
        filters.append(_panel(index, label, row, frames))
    filters.append("[p0][p1][p2]hstack=inputs=3:shortest=1[comparison]")
    font = caption_font() if font is None else font
    with tempfile.TemporaryDirectory(prefix="phase4-video-") as directory:
        work = Path(directory)
        shutil.copyfile(font, work / "captions.ttf")
        clip = work / "comparison.mp4"
        result = subprocess.run(
            [
                *command,
                "-filter_complex",
                ";".join(filters),
                "-map",
                "[comparison]",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-threads",
                "1",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(clip),
            ],
            cwd=work,
            capture_output=True,
            text=True,
            timeout=90,
        )
        require(not result.returncode, f"Comparison encoding failed: {result.stderr.strip()}")
        checksum = probe_video(clip, frames, shape=COMPARISON_SHAPE)
        atomic_write(destination, clip.read_bytes())
    return checksum
