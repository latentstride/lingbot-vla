from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..eval.storage import digest, identity
from ..observations import libero_action, make_state8
from ..protocol import Array, require, uint

CAMERAS = ("agentview", "robot0_eye_in_hand")
NOOP = (0.0,) * 6 + (-1.0,)
EGL_ENV = {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"}


def configure_egl():
    if any(name in sys.modules for name in ("mujoco", "robosuite", "OpenGL")):
        require(
            all(os.getenv(key) == value for key, value in EGL_ENV.items()),
            "Configure EGL before importing MuJoCo, robosuite, or OpenGL",
        )
    os.environ.update(EGL_ENV)


@dataclass(frozen=True)
class Observation:
    front: Array
    wrist: Array
    position: tuple
    quaternion: tuple
    gripper: tuple

    @property
    def state8(self):
        return make_state8(self.position, self.quaternion, self.gripper)


def camera_buffer(frame):
    require(
        tuple(frame.shape) == (256, 256, 3) and str(frame.dtype) == "uint8",
        "Expected raw LIBERO 256×256 RGB uint8 view",
    )
    return Array("u8", (256, 256, 3), frame.tobytes(order="C"))


def read_observation(raw):
    return Observation(
        *(camera_buffer(raw[f"{camera}_image"]) for camera in CAMERAS),
        tuple(float(x) for x in raw["robot0_eef_pos"]),
        tuple(float(x) for x in raw["robot0_eef_quat"]),
        tuple(float(x) for x in raw["robot0_gripper_qpos"]),
    )


class LiberoEpisode:
    def __init__(self, env, init_state, instruction, bddl_digest, init_state_digest, config):
        self.env = env
        self.init_state = init_state
        self.instruction = instruction
        self.bddl_digest = bddl_digest
        self.init_state_digest = init_state_digest
        self.config = config
        self.warmup_steps = config.warmup_steps
        self.reset_hook = None

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.env.close()

    def reset(self):
        self.env.seed(self.config.seed)
        self.env.reset()
        raw = self.env.set_init_state(self.init_state)
        for _ in range(self.config.warmup_steps):
            raw, _, done, _ = self.env.step(list(NOOP))
            require(not done, "LIBERO terminated during initialization")
        if self.reset_hook is not None:
            raw = self.reset_hook(self.env, raw)
        return read_observation(raw)

    def step(self, action):
        raw, _, done, _ = self.env.step(list(libero_action(action)))
        return read_observation(raw), bool(done), bool(self.env.check_success())


class LiberoBackend:
    def __init__(self, suite, env_factory, resolve_path, config):
        self.suite = suite
        self.env_factory = env_factory
        self.resolve_path = resolve_path
        self.config = config

    @classmethod
    def load(cls, config):
        configure_egl()
        config_location = os.getenv("LIBERO_CONFIG_PATH")
        require(
            config_location and (Path(config_location) / "config.yaml").is_file(),
            "Create a noninteractive LIBERO config before loading the backend",
        )
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        suite = benchmark.get_benchmark_dict()[config.suite](
            task_order_index=config.task_order_index
        )
        return cls(suite, OffScreenRenderEnv, get_libero_path, config)

    def open(self, task_id, state_index):
        task = self.suite.get_task(task_id)
        bddl = Path(self.resolve_path("bddl_files")) / task.problem_folder / task.bddl_file
        states_path = (
            Path(self.resolve_path("init_states")) / task.problem_folder / task.init_states_file
        )
        bddl_hash, states_hash = digest(bddl.read_bytes()), digest(states_path.read_bytes())
        states = self.suite.get_task_init_states(task_id)
        require(uint(state_index) and state_index < len(states), "Initial state is out of range")
        state = states[state_index]
        state_hash = identity([states_hash, state_index, state.tolist()])
        env = self.env_factory(
            bddl_file_name=str(bddl),
            robots=["Panda"],
            controller="OSC_POSE",
            camera_names=list(CAMERAS),
            camera_heights=256,
            camera_widths=256,
            camera_depths=False,
            control_freq=self.config.control_hz,
            horizon=self.config.warmup_steps + self.config.max_steps + 1,
        )
        return LiberoEpisode(env, state, task.language, bddl_hash, state_hash, self.config)


def write_libero_config(checkout, config_dir, datasets):
    """Prevent LIBERO's first-import interactive prompt using a VM-local config."""
    source = checkout / "libero" / "libero"
    paths = {
        "benchmark_root": source,
        "bddl_files": source / "bddl_files",
        "init_states": source / "init_files",
        "assets": source / "assets",
        "datasets": datasets,
    }
    require(all(path.is_dir() for path in paths.values()), "Missing LIBERO assets or datasets root")
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.yaml"
    config_path.write_text(
        yaml.safe_dump({key: str(path.resolve()) for key, path in paths.items()})
    )
    return config_path
