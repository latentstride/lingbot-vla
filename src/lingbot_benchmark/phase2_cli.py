from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from threading import Event

from .cli import git_revision
from .eval.comparison import comparison
from .eval.storage import atomic_write, digest, json_bytes
from .policies.phase2 import MODEL_FILES, model_config
from .protocol import require
from .sim.benchmark import benchmark_config, run_benchmark
from .sim.gpu import l4_sample
from .sim.libero import configure_egl
from .sim.smoke import environment_manifest
from .transport import PolicyClient, serve


def policy(args):
    spec = model_config(args.repo, args.model)

    def sample_memory():
        return l4_sample()[1]

    if args.model == "pi05":
        from .policies.openpi import OpenPiPolicyAdapter

        adapter = OpenPiPolicyAdapter(spec, args.weights, sample_memory)
    else:
        from .policies.lingbot import LingBotPolicyAdapter

        require(
            args.export_config is not None, "LingBot requires the reviewed resolved export YAML"
        )
        adapter = LingBotPolicyAdapter(
            spec, args.weights, args.processor, args.export_config, args.vladrop, sample_memory
        )
    with serve(adapter) as port:
        atomic_write(
            args.ready,
            json_bytes(
                {
                    "port": port,
                    "model": args.model,
                    "capabilities": vars(adapter.describe()),
                    "strict_load": True,
                    "strict_load_details": adapter.backend.strict_load_details,
                    "norm_stats_digest": digest(adapter.norm_stats_path.read_bytes()),
                    "export_config_digest": digest(args.export_config.read_bytes())
                    if args.export_config is not None and args.model == "lingbot"
                    else None,
                }
            ),
        )
        Event().wait()


def benchmark(args):
    from .sim.libero import write_libero_config

    require(args.deadline > time.monotonic(), "Phase 2 budget deadline reached")
    spec = model_config(args.repo, args.model)
    ready = json.loads(args.ready.read_text())
    require(
        ready["model"] == args.model
        and ready["strict_load"] is True
        and ready["capabilities"]["ckpt_rev"] == spec["ckpt_rev"],
        "Policy startup receipt does not match the selected checkpoint",
    )
    write_libero_config(args.libero_source, args.libero_config, args.datasets)
    configure_egl()
    environment = environment_manifest(l4_sample()[0], args.libero_rev, args.env_lock_digest)
    environment.update(
        {
            "checkpoint": spec["checkpoint"],
            "model_code_rev": spec["code_rev"],
            "provenance": spec.get(
                "provenance", "Official Physical Intelligence pi05_libero JAX checkpoint"
            ),
            "norm_stats_digest": ready["norm_stats_digest"],
            "export_config_digest": ready["export_config_digest"],
            "strict_load": True,
            "strict_load_details": ready["strict_load_details"],
            "camera_rotation_degrees": 180,
        }
    )
    path = (
        args.repo
        / "configs"
        / "eval"
        / ("spatial_phase2_smoke.yaml" if args.smoke else "spatial_core.yaml")
    )
    config = benchmark_config(path, smoke=args.smoke, states=args.states)

    def check_deadline():
        if time.monotonic() >= args.deadline:
            raise TimeoutError("Phase 2 budget deadline reached between simulator steps")

    with PolicyClient(ready["port"], keep_alive=False, timeout=300) as client:
        require(vars(client.describe()) == ready["capabilities"], "Policy health identity changed")
        run_benchmark(
            client, config, args.output, environment, git_revision(), check_deadline=check_deadline
        )


def main():
    parser = argparse.ArgumentParser(
        description="Isolated Phase 2 model, simulator and reporting entry points"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    server = commands.add_parser("policy")
    server.set_defaults(function=policy)
    for name in ("repo", "weights", "processor", "vladrop", "ready"):
        server.add_argument(f"--{name}", type=Path, required=True)
    server.add_argument("--export-config", type=Path)
    sim = commands.add_parser("benchmark")
    sim.set_defaults(function=benchmark)
    for name in ("repo", "ready", "libero-source", "libero-config", "datasets", "output"):
        sim.add_argument(f"--{name}", type=Path, required=True)
    for name in ("libero-rev", "env-lock-digest"):
        sim.add_argument(f"--{name}", required=True)
    sim.add_argument("--deadline", type=float, required=True)
    sim.add_argument("--states", type=int, default=5)
    sim.add_argument("--smoke", action="store_true")
    for action in (server, sim):
        action.add_argument("--model", choices=MODEL_FILES, required=True)
    report = commands.add_parser("summary")
    for path in ("pi05", "lingbot", "output"):
        report.add_argument(f"--{path}", type=Path, required=True)
    report.set_defaults(function=lambda args: comparison(args.pi05, args.lingbot, args.output))
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
