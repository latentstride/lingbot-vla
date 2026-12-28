from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from ..eval.storage import atomic_write, identity, json_bytes
from ..protocol import require
from ..sim.gpu import DeviceMemory
from .checkpoint import completed_steps, load_step, read_receipt, reopen_journal, save_step
from .data import batch, checked_plan
from .peft import ARMS, TRAINABLE_COUNTS, merge_model, model_config, trainable

SEED = 7
LEARNING_RATE = 0.00001
CHECKPOINT_EVERY = 25


def training_memory(expected_gpu):
    result = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        .strip()
        .splitlines()
    )
    require(len(result) == 1, "Training requires one visible GPU")
    name, used = [value.strip() for value in result[0].split(",")]
    require(name == expected_gpu, "Training GPU differs from the session inventory")
    return name, int(used) * 1.048576


@contextmanager
def tracked_memory(gpu):
    memory = DeviceMemory(lambda: training_memory(gpu))
    try:
        with memory:
            yield memory
    finally:
        if memory.peak_mb is not None:
            print(f"{gpu} sampled peak VRAM: {memory.peak_mb:.2f} MB", flush=True)


def checked_values(expected, restored):
    import numpy as np

    require(len(expected) == len(restored), "Checkpoint leaf count changed")
    for old, value in zip(expected, restored):
        require(
            old.shape == value.shape
            and old.dtype == value.dtype
            and bool(np.isfinite(value).all()),
            "Checkpoint shape, dtype, or value mismatch",
        )


def train(args):
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from flax import nnx
    from flax.traverse_util import flatten_dict
    from openpi import transforms
    from openpi.models import model
    from openpi.training import config

    def deadline():
        if time.monotonic() >= args.deadline:
            raise TimeoutError("Phase 3 training deadline reached")

    started_verify = time.monotonic()
    split = checked_plan(args.dataset, deadline)
    verification_seconds = time.monotonic() - started_verify
    base_model = config.get_config("pi05_libero")
    spec = model_config(args.arm)
    data = base_model.data.create(args.base / "assets", spec)
    convert = transforms.compose(
        [
            *data.repack_transforms.inputs,
            *data.data_transforms.inputs,
            transforms.Normalize(data.norm_stats, use_quantiles=True),
            *data.model_transforms.inputs,
        ]
    )
    run = {
        "arm": args.arm,
        "base": args.base_identity,
        "revision": args.revision,
        "data": identity(split),
        "seed": SEED,
        "precision": "bfloat16_compute_fp32_trainable",
        "learning_rate": LEARNING_RATE,
        "batch_size": 1,
        "remat": "openpi.gemma.Block:nothing_saveable",
    }
    root = args.output / args.arm
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "run.json"
    if manifest.exists():
        require(
            json.loads(manifest.read_text()) == run, "Cannot resume a different training experiment"
        )
    else:
        atomic_write(manifest, json_bytes(run))
    steps = completed_steps(root)
    prior = steps[-1] if steps else 0
    require(prior <= args.steps, "Requested optimizer count precedes the checkpoint")
    journal = root / "steps.jsonl"
    if prior:
        reopen_journal(journal, prior)
    deadline()

    with tracked_memory(args.gpu) as memory:
        started_load = time.monotonic()
        delta = None
        if prior:
            delta, optimizer_leaves = load_step(
                root / str(prior), read_receipt(root / str(prior), run), deadline
            )
            require(
                all(
                    value.dtype == np.float32 and np.isfinite(value).all()
                    for value in delta.values()
                ),
                "Resumed trainable parameters must be finite FP32 values",
            )
        original = model.restore_params(
            args.base / "params", restore_type=np.ndarray, dtype=jnp.bfloat16
        )
        network, counts = merge_model(args.arm, original, delta=delta, training=True)
        del original, delta
        jax.block_until_ready(nnx.state(network))
        load_seconds = time.monotonic() - started_load
        network.train()
        graph, parameters = nnx.split(network)
        del network
        selector = nnx.All(nnx.Param, lambda path, _: trainable(args.arm, path))
        part = parameters.filter(selector)
        freeze_filter = nnx.Not(selector)
        require(
            sum(v.size for v in jax.tree.leaves(part)) == TRAINABLE_COUNTS[args.arm],
            "Runtime NNX trainable parameter count does not match the arm",
        )
        tx = optax.chain(
            optax.clip_by_global_norm(1.0), optax.adamw(LEARNING_RATE, weight_decay=0.0)
        )
        if prior:
            # Derive the optimizer layout without materializing zero moments on the device.
            layout = jax.eval_shape(tx.init, part)
            checked_values(jax.tree.leaves(layout), optimizer_leaves)
            opt_state = jax.tree.unflatten(
                jax.tree.structure(layout), list(map(jnp.asarray, optimizer_leaves))
            )
            del optimizer_leaves
        else:
            opt_state = tx.init(part)
        del part
        require(
            all(v.dtype == jnp.bfloat16 for v in jax.tree.leaves(parameters.filter(freeze_filter))),
            "Frozen parameters must use BF16",
        )

        @jax.jit
        def validation(params, key, observation, action):
            module = nnx.merge(graph, params)
            module.eval()
            return jnp.mean(module.compute_loss(key, observation, action, train=False))

        def step_fn(params, opt, key, observation, action):
            module = nnx.merge(graph, params)

            def loss_fn(module):
                # The batch reader owns augmentation, so OpenPI's color jitter stays off.
                return jnp.mean(module.compute_loss(key, observation, action, train=False))

            loss, grads = nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, selector))(module)
            learnable = nnx.state(module, selector)
            updates, opt = tx.update(grads, opt, learnable)
            nnx.update(module, optax.apply_updates(learnable, updates))
            return nnx.state(module), opt, loss, optax.global_norm(grads)

        step_fn = jax.jit(step_fn, donate_argnums=(0, 1))
        root_rng = jax.random.key(SEED)
        (val_obs, val_action), val_ep, val_frame = batch(
            args.dataset, split["validation"], 0, SEED, convert, training=False
        )

        def held_out(params):
            started = time.monotonic()
            loss = float(validation(params, root_rng, val_obs, val_action))
            require(math.isfinite(loss), "Non-finite held-out loss")
            return {
                "validation_loss": loss,
                "validation_episode": val_ep,
                "validation_frame": val_frame,
                "validation_seconds": time.monotonic() - started,
            }

        def record(log, row):
            log.write(json_bytes(row))
            log.flush()
            os.fsync(log.fileno())

        checkpoint_seconds = []
        with journal.open("ab" if prior else "wb") as log:
            if not prior:
                deadline()
                record(log, {"step": 0, **held_out(parameters)})
            for step in range(prior + 1, args.steps + 1):
                deadline()
                started = time.monotonic()
                (obs, action), episode, frame = batch(
                    args.dataset, split["train"], step, SEED, convert, training=True
                )
                parameters, opt_state, loss, grad_norm = step_fn(
                    parameters, opt_state, jax.random.fold_in(root_rng, step), obs, action
                )
                jax.block_until_ready((parameters, opt_state, loss, grad_norm))
                loss, grad_norm = float(loss), float(grad_norm)
                require(
                    math.isfinite(loss) and math.isfinite(grad_norm), "Non-finite training metric"
                )
                row = {
                    "step": step,
                    "process_first_step": step == prior + 1,
                    "loss": loss,
                    "grad_norm": grad_norm,
                    "step_seconds": time.monotonic() - started,
                    "episode": episode,
                    "frame": frame,
                    "vram_mb": training_memory(args.gpu)[1],
                }
                checkpoint = step % CHECKPOINT_EVERY == 0 or step == args.steps
                if checkpoint or args.steps > 10:
                    row.update(held_out(parameters))
                if args.steps > 10:
                    row["peak_vram_mb"] = max(memory.peak_mb, row["vram_mb"])
                record(log, row)
                if checkpoint:
                    started_save = time.monotonic()
                    save_step(
                        root,
                        step,
                        run,
                        flatten_dict(parameters.filter(selector).to_pure_dict()),
                        jax.tree.leaves(opt_state),
                        deadline,
                    )
                    checkpoint_seconds.append(time.monotonic() - started_save)
        started_reload = time.monotonic()
        final = read_receipt(root / str(args.steps), run)
        params, opt = load_step(root / str(args.steps), final, deadline)
        expected = flatten_dict(parameters.filter(selector).to_pure_dict())
        require(set(params) == set(expected), "Reopened checkpoint changed trainable keys")
        checked_values(list(expected.values()), [params[k] for k in expected])
        checked_values(jax.tree.leaves(opt_state), opt)
        require(
            all(np.array_equal(np.asarray(v), params[k]) for k, v in expected.items())
            and all(
                np.array_equal(np.asarray(a), b) for a, b in zip(jax.tree.leaves(opt_state), opt)
            ),
            "Reopened checkpoint does not reproduce the trained optimizer state",
        )
        memory.finish()
    receipt = {
        "arm": args.arm,
        "steps": args.steps,
        "resumed_from": prior,
        "gpu": memory.name,
        "peak_vram_mb": memory.peak_mb,
        "parameter_counts": counts,
        "checkpoint_reloaded": True,
        "run": run,
        "verification_seconds": verification_seconds,
        "load_seconds": load_seconds,
        "checkpoint_seconds": checkpoint_seconds,
        "reload_seconds": time.monotonic() - started_reload,
    }
    atomic_write(root / f"trained-{args.steps}.json", json_bytes(receipt))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    for name in ("base", "dataset", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("revision", "base-identity"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--gpu", required=True)
    args = parser.parse_args()
    require(args.steps > 0, "Positive optimizer step count required")
    train(args)


if __name__ == "__main__":
    main()
