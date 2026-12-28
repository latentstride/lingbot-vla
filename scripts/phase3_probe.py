from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path


def counts():
    from lingbot_benchmark.phase3.peft import ARMS, TRAINABLE_COUNTS, abstract_model, path_counts

    for arm in ARMS:
        _, _, shape = abstract_model(arm)
        values = path_counts(shape)
        count = sum(values[key] for key in ("action_head", "action_expert", "vlm_lora"))
        if count != TRAINABLE_COUNTS[arm]:
            raise ValueError(f"Parameter count changed for {arm}")
        print(json.dumps({"arm": arm, "trainable": count, "groups": values}))


def physics(source, output):
    from lingbot_benchmark.sim.libero import NOOP, write_libero_config
    from lingbot_benchmark.sim.ood import CONDITIONS, CORE, load_ood, perturb

    repo = Path(__file__).resolve().parents[1]
    plan = load_ood(repo / "configs/eval/spatial_ood.yaml")
    os.environ.update(
        MUJOCO_GL="disable", PYNPUT_BACKEND="dummy", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1"
    )
    with tempfile.TemporaryDirectory(prefix="phase3-physics-") as work:
        home = Path(work)
        os.environ["LIBERO_CONFIG_PATH"] = str(home)
        write_libero_config(source, home, home)
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs.env_wrapper import ControlEnv

        suite = benchmark.get_benchmark_dict()[CORE.suite](task_order_index=CORE.task_order_index)
        results = []
        for task_id in CORE.task_ids:
            task = suite.get_task(task_id)
            path = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
            states = suite.get_task_init_states(task_id)
            env = ControlEnv(
                str(path),
                has_renderer=False,
                has_offscreen_renderer=False,
                use_camera_obs=False,
                hard_reset=True,
                control_freq=CORE.control_hz,
            )
            try:
                for init in CORE.init_states:
                    for condition in CONDITIONS:
                        env.seed(CORE.seed)
                        env.reset()
                        env.set_init_state(states[init])
                        for _ in range(CORE.warmup_steps):
                            env.step(list(NOOP))
                        results.append(perturb(env, plan, condition, task_id, init))
            finally:
                env.close()
        output.write_text(json.dumps(results, indent=2) + "\n")
        print(f"Physics-only MuJoCo checks: {len(results)} initial states, output {output}")


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)
    subparsers.add_parser("counts")
    physical = subparsers.add_parser("physics")
    physical.add_argument("libero", type=Path)
    physical.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "counts":
        counts()
    else:
        physics(args.libero, args.output)


if __name__ == "__main__":
    main()
