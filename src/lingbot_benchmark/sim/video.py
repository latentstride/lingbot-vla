from __future__ import annotations

import json
import subprocess

from ..eval.storage import digest
from ..observations import rotate_rgb_180
from ..protocol import Array, require

FPS = 20
FRAME_SHAPE = (256, 256, 3)


def check_frame(frame, shape=FRAME_SHAPE):
    require(frame.dtype == "u8" and frame.shape == shape, f"Expected RGB video frame {shape}")
    samples = frame.data
    require(
        max(samples) >= 16 and max(samples) - min(samples) >= 8,
        "LIBERO frame is black, all-zero, or flat",
    )


def probe_video(path, frame_count, *, reference=None, shape=FRAME_SHAPE):
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,r_frame_rate,width,height,nb_read_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    streams = json.loads(result.stdout)["streams"]
    require(
        len(streams) == 1
        and streams[0].get("codec_name") == "h264"
        and streams[0].get("pix_fmt") == "yuv420p"
        and streams[0].get("r_frame_rate") == "20/1"
        and streams[0].get("width") == shape[1]
        and streams[0].get("height") == shape[0]
        and streams[0].get("nb_read_frames") == str(frame_count),
        "Unexpected MP4 stream",
    )
    decoded = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    check_frame(Array("u8", shape, decoded.stdout), shape)
    if reference is not None:
        error = sum(abs(a - b) for a, b in zip(decoded.stdout, reference)) / len(reference)
        require(error <= 12, "Decoded MP4 frame does not match the upright source")
    return digest(path.read_bytes())


def extract_png(path, destination):
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-c:v",
            "png",
            "-threads",
            "1",
            "-update",
            "1",
            str(destination),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    data = destination.read_bytes()
    require(data.startswith(bytes.fromhex("89504e470d0a1a0a")), "Invalid MP4 inspection PNG")
    return data


class VideoFrames:
    """Collect only the post-reset, fixed agentview camera for a short smoke episode."""

    def __init__(self):
        self.frames = []

    def append(self, raw_frame):
        check_frame(raw_frame)
        self.frames.append(rotate_rgb_180(raw_frame).data)

    def encode(self, path):
        require(bool(self.frames), "No frames to encode")
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "256x256",
                "-framerate",
                str(FPS),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-threads",
                "1",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ],
            input=b"".join(self.frames),
            check=True,
            capture_output=True,
            timeout=30,
        )
        return probe_video(path, len(self.frames), reference=self.frames[0])
