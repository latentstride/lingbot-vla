from __future__ import annotations

import argparse
import json
import platform
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Event

from .cli import git_revision
from .eval.episode import MockPlant
from .eval.realtime_report import realtime_report
from .eval.storage import atomic_write, digest, json_bytes
from .policies.mock import MockPolicy
from .policies.openpi import OpenPiPolicyAdapter
from .policies.phase2 import model_config
from .protocol import Array, require
from .sim.gpu import l4_sample
from .sim.libero import write_libero_config
from .sim.realtime import finalize_realtime, realtime_config, remaining_cells, run_realtime_matrix
from .sim.smoke import environment_manifest
from .transport import PolicyClient, serve

REPO = Path(__file__).resolve().parents[2]


def _config(args):
    return realtime_config(args.repo / "configs/eval/spatial_realtime.yaml", smoke=args.smoke)


def _policy(args):
    l4_sample()
    spec = model_config(args.repo, "pi05")

    def sample_memory():
        return l4_sample()[1]

    adapter = OpenPiPolicyAdapter(spec, args.weights, sample_memory, enable_rtc=True)
    caps = adapter.describe()
    equivalence = adapter.backend.check_zero_guidance(caps.rtc_space_id)
    with serve(adapter) as port:
        atomic_write(
            args.ready,
            json_bytes(
                {
                    "port": port,
                    "capabilities": vars(caps),
                    "strict_load_details": adapter.backend.strict_load_details,
                    "norm_stats_digest": digest(adapter.norm_stats_path.read_bytes()),
                    "equivalence": equivalence,
                }
            ),
        )
        Event().wait()


def _benchmark(args):
    def check_deadline():
        if time.monotonic() >= args.deadline:
            raise TimeoutError("Phase 4 simulation reached the approved session deadline")

    check_deadline()
    spec = model_config(args.repo, "pi05")
    ready = json.loads(args.ready.read_text())
    caps = ready["capabilities"]
    require(
        all(
            caps[key] == spec[key]
            for key in ("model_id", "ckpt_rev", "dtype", "chunk_len", "rtc_dim")
        )
        and ready["equivalence"]["bitwise_equal"] is True
        and ready["equivalence"]["guided_finite_and_changed"] is True,
        "Policy receipt does not match the selected OpenPI RTC checkpoint",
    )
    write_libero_config(args.libero_source, args.libero_config, args.datasets)
    environment = environment_manifest(l4_sample()[0], args.libero_rev, args.env_lock_digest)
    environment.update(
        checkpoint=spec["checkpoint"],
        model_code_rev=spec["code_rev"],
        norm_stats_digest=ready["norm_stats_digest"],
        strict_load_details=ready["strict_load_details"],
        camera_rotation_degrees=180,
    )
    with PolicyClient(ready["port"], keep_alive=False, timeout=300) as client:
        require(vars(client.describe()) == caps, "Policy health identity changed")
        result = run_realtime_matrix(
            client,
            _config(args),
            args.output,
            args.report,
            environment,
            git_revision(),
            check_deadline=check_deadline,
            font=args.font,
        )
    print(json.dumps(result))


class _VideoMockPlant(MockPlant):
    def reset(self):
        obs = super().reset()
        rgb = bytearray(bytes((28, 52, 108)) * (256 * 128) + bytes((45, 102, 64)) * (256 * 128))
        x = min(220, int(self.position[0] * 10000)) + 8
        for y in range(30, 48):
            offset = 3 * (y * 256 + x)
            rgb[offset : offset + 54] = bytes((250, 215, 56)) * 18
        frame = Array("u8", (256, 256, 3), bytes(rgb))
        return replace(obs, front=frame, wrist=frame)


class _MockBackend:
    @contextmanager
    def open(self, task_id, state_index):
        yield _VideoMockPlant(state_index)


def _mock(args):
    args.smoke = True
    env = {
        "device": "cpu",
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
    }
    with serve(MockPolicy()) as port, PolicyClient(port, keep_alive=False) as client:
        timing = run_realtime_matrix(
            client,
            _config(args),
            args.output,
            args.output / "phase4-rtc",
            env,
            git_revision(),
            backend_factory=lambda config: _MockBackend(),
            memory_factory=None,
            font=args.font,
        )
    print(json.dumps(timing))


def _remaining(args):
    spec = model_config(args.repo, "pi05")
    print(json.dumps(remaining_cells(args.output, _config(args), git_revision(), spec["ckpt_rev"])))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Phase 4 simulated-clock policy and benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    policy = commands.add_parser("policy")
    policy.set_defaults(function=_policy)
    for name in ("weights", "ready"):
        policy.add_argument(f"--{name}", type=Path, required=True)
    sim = commands.add_parser("benchmark")
    sim.set_defaults(function=_benchmark)
    for name in ("ready", "libero-source", "libero-config", "datasets", "output", "report"):
        sim.add_argument(f"--{name}", type=Path, required=True)
    for name in ("libero-rev", "env-lock-digest"):
        sim.add_argument(f"--{name}", required=True)
    sim.add_argument("--deadline", type=float, required=True)
    sim.add_argument("--smoke", action="store_true")
    sim.add_argument("--font", type=Path)
    mock = commands.add_parser("mock")
    mock.add_argument("--output", type=Path, required=True)
    mock.add_argument("--font", type=Path)
    mock.set_defaults(function=_mock)
    remaining = commands.add_parser("remaining")
    remaining.add_argument("--output", type=Path, required=True)
    remaining.add_argument("--smoke", action="store_true")
    remaining.set_defaults(function=_remaining)
    finish = commands.add_parser("finalize")
    finish.add_argument("--run", type=Path, required=True)
    finish.add_argument("--output", type=Path, required=True)
    finish.add_argument("--smoke", action="store_true")
    finish.set_defaults(
        function=lambda args: finalize_realtime(args.run, args.output, _config(args))
    )
    for command in (policy, sim, mock, remaining, finish):
        command.add_argument("--repo", type=Path, default=REPO)
    summary = commands.add_parser("summary")
    summary.add_argument("--run", type=Path, required=True)
    summary.add_argument("--output", type=Path, required=True)
    summary.set_defaults(function=lambda args: realtime_report(args.run, args.output))
    args = parser.parse_args(argv)
    args.function(args)


if __name__ == "__main__":
    main()
