from __future__ import annotations

import json
import math
import os
import runpy
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from lingbot_benchmark import cli
from lingbot_benchmark.config import EvalConfig
from lingbot_benchmark.eval.storage import digest
from lingbot_benchmark.sim import libero, smoke, video
from lingbot_benchmark.sim.gpu import DeviceMemory, egl_identity

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs/eval/spatial_smoke.yaml"


class Pixels:
    shape = (256, 256, 3)
    dtype = "uint8"

    def __init__(self, rgb):
        self.rgb = rgb

    def tobytes(self, order):
        assert order == "C"
        return bytes(self.rgb) * (256 * 256)


class FakeLibero:
    def __init__(self):
        self.calls = []
        self.actions = []
        self.closed = False

    def frame(self):
        return {
            "agentview_image": Pixels((150, 30, 10)),
            "robot0_eye_in_hand_image": Pixels((20, 90, 170)),
            "robot0_eef_pos": (len(self.actions) / 100, 0, 0),
            "robot0_eef_quat": (0, 0, math.sqrt(0.5), math.sqrt(0.5)),
            "robot0_gripper_qpos": (0.03, -0.03),
        }

    def seed(self, seed):
        self.calls.append(("seed", seed))

    def reset(self):
        self.calls.append("reset")

    def set_init_state(self, state):
        self.calls.append(("init", state.tolist()))
        return self.frame()

    def step(self, action):
        self.actions.append(action)
        return self.frame(), 0, False, {}

    def check_success(self):
        return False

    def close(self):
        self.closed = True


def fake_backend(tmp_path, config):
    files = {"bddl_files": tmp_path / "bddl", "init_states": tmp_path / "init"}
    for directory, name in zip(files.values(), ("task.bddl", "task.pruned_init")):
        (directory / "libero_spatial").mkdir(parents=True, exist_ok=True)
        (directory / "libero_spatial" / name).write_text(name)
    task = SimpleNamespace(
        problem_folder="libero_spatial",
        bddl_file="task.bddl",
        init_states_file="task.pruned_init",
        language="place the bowl",
    )
    states = [SimpleNamespace(tolist=lambda: [0]), SimpleNamespace(tolist=lambda: [1])]
    suite = SimpleNamespace(get_task=lambda _: task, get_task_init_states=lambda _: states)
    opened = []

    def factory(**kwargs):
        env = FakeLibero()
        opened.append((env, kwargs))
        return env

    return libero.LiberoBackend(suite, factory, files.__getitem__, config), opened


def test_libero_environment_config_reset_and_cleanup(tmp_path, monkeypatch):
    for name in ("mujoco", "robosuite", "OpenGL"):
        monkeypatch.delitem(libero.sys.modules, name, raising=False)
    for key in libero.EGL_ENV:
        monkeypatch.delenv(key, raising=False)
    libero.configure_egl()
    assert {key: os.environ[key] for key in libero.EGL_ENV} == libero.EGL_ENV
    backend, opened = fake_backend(tmp_path, EvalConfig.load(CONFIG))
    with backend.open(0, 1) as plant:
        observation = plant.reset()
        assert observation.front.data[:3] == bytes((150, 30, 10))
        assert observation.wrist.data[:3] == bytes((20, 90, 170))
        assert observation.state8.shape == (8,)
        env, args = opened[0]
        assert env.calls == [("seed", 7), "reset", ("init", [1])]
        assert env.actions == [list(libero.NOOP)] * 10
        assert args["camera_names"] == list(libero.CAMERAS)
        assert args["controller"] == "OSC_POSE" and args["control_freq"] == 20
        env.check_success = lambda: True
        _, done, success = plant.step((2, 0, 0, 0, 0, 0, -1))
        assert success and not done
        assert env.actions[-1] == [1, 0, 0, 0, 0, 0, -1]
    assert env.closed
    with pytest.raises(ValueError, match="out of range"):
        backend.open(0, 2)


def test_noninteractive_bootstrap_and_early_validation(tmp_path):
    checkout = tmp_path / "checkout with 空格"
    for name in ("assets", "init_files", "bddl_files"):
        (checkout / "libero" / "libero" / name).mkdir(parents=True)
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    path = libero.write_libero_config(checkout, tmp_path / "config", datasets)
    assert yaml.safe_load(path.read_text())["datasets"] == str(datasets)
    with pytest.raises(ValueError, match="Missing LIBERO"):
        libero.write_libero_config(checkout, tmp_path / "config", tmp_path / "missing")
    with pytest.raises(ValueError, match="Spatial smoke"):
        smoke.validate_smoke(replace(EvalConfig.load(CONFIG), init_states=(0, 2)))


def test_video_rejects_black_flat_and_bad_shape(tmp_path):
    writer = video.VideoFrames()
    for rgb in ((0, 0, 0), (3, 6, 8), (40, 40, 40)):
        with pytest.raises(ValueError, match="black"):
            writer.append(libero.camera_buffer(Pixels(rgb)))
    with pytest.raises(ValueError, match="No frames"):
        writer.encode(tmp_path / "agentview.mp4")
    with pytest.raises(ValueError):
        writer.append(libero.Array("u8", (1, 1, 3), b"abc"))


def test_video_codec_and_readback(tmp_path, monkeypatch):
    commands = []
    raw = bytes((12, 100, 213)) * (256 * 128) + bytes((180, 20, 60)) * (256 * 128)
    upright = raw[len(raw) // 2 :] + raw[: len(raw) // 2]
    decoded_rgb = upright

    def run(args, **kwargs):
        commands.append(args)
        if "-count_frames" in args:
            stream = {
                "codec_name": "h264",
                "pix_fmt": "yuv420p",
                "r_frame_rate": "20/1",
                "width": 256,
                "height": 256,
                "nb_read_frames": "1",
            }
            return SimpleNamespace(stdout=json.dumps({"streams": [stream]}))
        if "-movflags" in args:
            assert kwargs["input"] == upright and "20" in args and "libx264" in args
            Path(args[-1]).write_bytes(b"test MP4 bytes")
            return None
        return SimpleNamespace(stdout=decoded_rgb)

    monkeypatch.setattr(video.subprocess, "run", run)
    writer = video.VideoFrames()
    writer.append(libero.Array("u8", (256, 256, 3), raw))
    assert writer.encode(tmp_path / "agentview.mp4") == digest(b"test MP4 bytes")
    assert [args[0] for args in commands] == ["ffmpeg", "ffprobe", "ffmpeg"]
    decoded_rgb = raw
    with pytest.raises(ValueError, match="upright"):
        video.probe_video(tmp_path / "agentview.mp4", 1, reference=upright)


def test_cli_smoke_real_protocol_with_fake_sim_and_video(tmp_path, monkeypatch, schema_validator):
    backend, opened = fake_backend(tmp_path, EvalConfig.load(CONFIG))
    root = tmp_path / "Drive project — 测试"
    monkeypatch.setattr(smoke, "l4_sample", lambda: ("NVIDIA L4", 100.0))
    environment = {"python": "3.8", "system": "Linux", "machine": "x86_64", "device": "NVIDIA L4"}
    monkeypatch.setattr(smoke, "environment_manifest", lambda *args: environment)

    class FakeVideo(video.VideoFrames):
        def encode(self, path):
            assert len(self.frames) == 31
            path.write_bytes(b"fake video")
            return digest(path.read_bytes())

    original = smoke.run_smoke

    def fake_run(*args):
        values = iter((100.0, 180.0))

        def memory():
            return DeviceMemory(lambda: ("NVIDIA L4", next(values, 180.0)))

        return original(
            *args,
            backend_factory=lambda _: backend,
            memory_factory=memory,
            video_factory=FakeVideo,
            preview_factory=lambda *_: b"mock png",
        )

    monkeypatch.setattr(smoke, "run_smoke", fake_run)
    args = [
        "libero-smoke",
        "--config",
        str(CONFIG),
        "--output",
        str(root),
        "--libero-rev",
        "pinned",
        "--env-lock-digest",
        "test",
    ]
    assert cli.main(args) == 0
    rows = [json.loads(line) for line in (root / "episodes.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    for row in rows:
        schema_validator("episode").validate(row)
        assert (row["steps"], row["warmup_steps"]) == (30, 10)
        assert row["gpu_name"] == "NVIDIA L4"
        assert row["peak_vram_mb"] >= row["base_vram_mb"]
        assert row["termination_reason"] == "smoke_limit"
        assert row["video_digest"] == digest((root / row["video_relpath"]).read_bytes())
    assert all(env.closed for env, _ in opened)
    assert len(opened) == 2
    assert cli.main(args) == 0
    assert len(opened) == 2
    timing = json.loads((root / "smoke_timing.json").read_text())
    assert timing["new"] == 0
    assert len(timing["inspection_pngs"]) == 2
    for entry in timing["inspection_pngs"]:
        assert digest((root / entry["file"]).read_bytes()) == entry["sha256"]


def test_offline_budget_and_notebook_clean():
    script = runpy.run_path(str(REPO / "scripts" / "phase1_colab.py"))
    assert script["session_minutes"](6, 0) == 20
    assert script["session_minutes"](6, 1.5) == 15
    for rate, spent in ((None, 0), (13, 0), (6, 1.51), (6, 3)):
        with pytest.raises(ValueError):
            script["session_minutes"](rate, spent)
    notebook = json.loads((REPO / "notebooks/01_phase1_libero_smoke.ipynb").read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert not cell["outputs"] and cell["execution_count"] is None
            compile("".join(cell["source"]), cell["id"], "exec")


def test_gpu_sample_requires_l4(monkeypatch):
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="Tesla T4, 75\n")
    )
    from lingbot_benchmark.sim.gpu import l4_sample

    with pytest.raises(ValueError, match="L4"):
        l4_sample()


@pytest.mark.parametrize(
    "vendor, renderer",
    [
        (b"NVIDIA Corporation", b"NVIDIA L4/PCIe/SSE2"),
        (b"Mesa", b"llvmpipe"),
    ],
)
def test_egl_identity_requires_nvidia(monkeypatch, vendor, renderer):
    calls = []
    context = SimpleNamespace(
        make_current=lambda: calls.append("current"),
        free=lambda: calls.append("free"),
    )
    gl = SimpleNamespace(
        GL_VENDOR=1, GL_RENDERER=2, glGetString={1: vendor, 2: renderer}.__getitem__
    )
    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(GLContext=lambda *_: context))
    monkeypatch.setitem(sys.modules, "OpenGL.GL", gl)
    if vendor == b"Mesa":
        with pytest.raises(ValueError, match="Expected NVIDIA EGL"):
            egl_identity()
    else:
        assert egl_identity() == {"gl_vendor": vendor.decode(), "gl_renderer": renderer.decode()}
    assert calls == ["current", "free"]
