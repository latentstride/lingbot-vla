from __future__ import annotations

import subprocess

from PIL import Image

from ..eval.storage import digest
from ..protocol import require
from .data import GIF_TASKS, PHASE4

GIF_LIMIT = 3 * 1024**2


def load_clips(inputs):
    """Read only the reviewed Phase 4 comparison videos selected for the README."""
    comparisons = inputs.json(f"{PHASE4}/comparisons.json")
    clips = []
    for task in GIF_TASKS:
        filename = f"task-{task}-init-0-delay-200ms"
        match = [
            item
            for item in comparisons
            if (item["task_id"], item["init_state_index"], item["delay_ms"]) == (task, 0, 200)
        ]
        path = f"comparisons/{filename}.mp4"
        require(
            len(match) == 1 and match[0]["path"] == path, f"Missing reviewed video for task {task}"
        )
        source = f"{PHASE4}/{path}"
        video = inputs.bytes(source)
        require(
            digest(video) == match[0]["sha256"], f"Comparison video digest mismatch for task {task}"
        )
        clips.append(
            ({"task_id": task, "delay_ms": 200, "source": source, "gif": f"{filename}.gif"}, video)
        )
    return clips


def check_gif(path):
    require(0 < path.stat().st_size < GIF_LIMIT, f"{path.name} must be under 3 MiB")
    with Image.open(path) as animation:
        require(
            animation.format == "GIF"
            and animation.n_frames > 1
            and animation.info.get("loop") == 0,
            f"{path.name} must be an animated GIF with an infinite loop",
        )


def export_gif(source, destination, ffmpeg):
    """Preserve the full clip and its timing with a palette derived from its frames."""
    for width, fps, colors in ((720, 12, 192), (660, 10, 160), (624, 8, 144)):
        filters = (
            f"[0:v]fps={fps},scale={width}:-1:flags=lanczos,split[frames][colors];"
            f"[colors]palettegen=max_colors={colors}:stats_mode=diff[palette];"
            "[frames][palette]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle"
        )
        subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source),
                "-an",
                "-filter_complex_threads",
                "1",
                "-filter_complex",
                filters,
                "-map_metadata",
                "-1",
                "-loop",
                "0",
                str(destination),
            ],
            check=True,
            timeout=90,
        )
        if destination.stat().st_size < GIF_LIMIT:
            check_gif(destination)
            return
    raise ValueError(f"Could not encode {destination.name} under 3 MiB")
