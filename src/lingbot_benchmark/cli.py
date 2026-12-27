from __future__ import annotations

import argparse
import platform
import subprocess
from pathlib import Path

from .config import EvalConfig
from .eval.episode import episode_key, mock_summary, run_mock_episode
from .eval.storage import EpisodeStore, atomic_write, identity
from .policies.mock import MockPolicy
from .protocol import require
from .transport import PolicyClient, serve


def git_revision():
    repo = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def run_mock(args):
    config = EvalConfig.load(args.config) if args.config else EvalConfig()
    require(config.smoke and config.modes == ("sync_chunk",), "Expected synchronous smoke config")
    policy = MockPolicy()
    caps = policy.describe()
    environment = {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "device": "cpu",
    }
    require(config.replan_steps <= caps.chunk_len, "Replan interval exceeds mock horizon")
    manifest = {
        "schema_version": 1,
        "model_id": caps.model_id,
        "ckpt_rev": caps.ckpt_rev,
        "dtype": caps.dtype,
        "git_commit": git_revision(),
        "config": vars(config),
        "config_digest": identity(vars(config)),
        "environment": environment,
        "env_manifest_digest": identity(environment),
    }
    manifest["run_id"] = identity(manifest)
    store = EpisodeStore(args.output, manifest)
    plan = [
        (task, index, delay)
        for task in config.task_ids
        for index in config.init_states
        for delay in config.delays_ms
    ]
    episode_ids = [
        episode_key(manifest, task, index, config.seed, "sync_chunk", delay)
        for task, index, delay in plan
    ]
    pending = [
        (task, index, delay)
        for (task, index, delay), episode_id in zip(plan, episode_ids)
        if store.load(episode_id) is None
    ]
    if pending:
        with serve(policy) as port, PolicyClient(port) as client:
            require(client.describe() == caps, "Unexpected mock capabilities")
            for task, index, delay in pending:
                store.save(run_mock_episode(client, caps, config, manifest, task, index, delay))
    records = store.aggregate(episode_ids)
    require(len(records) == len(plan), "Episode aggregate is incomplete")
    atomic_write(args.output / "summary.md", mock_summary(records))
    print(
        f"CPU Mock: {len(records)} episodes, {len(pending)} new, "
        f"{len(records) - len(pending)} resumed"
    )
    print(f"JSONL: {args.output / 'episodes.jsonl'}")
    print(f"Summary: {args.output / 'summary.md'}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="lingbot-bench")
    commands = parser.add_subparsers(dest="command", required=True)
    mock = commands.add_parser("mock", help="Run the CPU-only loopback smoke")
    mock.add_argument("--output", type=Path, required=True)
    mock.add_argument("--config", type=Path)
    libero = commands.add_parser("libero-smoke", help="Run the approved LIBERO EGL smoke")
    libero.add_argument("--output", type=Path, required=True)
    libero.add_argument("--config", type=Path, required=True)
    libero.add_argument("--libero-rev", required=True)
    libero.add_argument("--env-lock-digest", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "libero-smoke":
            from .sim.smoke import run_libero_cli

            run_libero_cli(args, git_revision())
        else:
            run_mock(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
