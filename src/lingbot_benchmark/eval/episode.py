from __future__ import annotations

import time

from ..policies.base import EpisodeContext
from ..protocol import Array, Request, require
from ..sim.libero import Observation
from .metrics import jerk_rms
from .scheduler import ChunkScheduler, delay_delivery
from .storage import identity

CAMERA = Array("u8", (256, 256, 3), b"\x00" * (256 * 256 * 3))
IDENTITY_QUAT = (0.0, 0.0, 0.0, 1.0)


def episode_key(manifest, task_id, state_index, seed, mode, delay):
    return identity(
        [
            manifest["run_id"],
            manifest["config_digest"],
            manifest["model_id"],
            manifest["ckpt_rev"],
            task_id,
            state_index,
            seed,
            mode,
            delay,
        ]
    )


def episode_metadata(manifest, caps, config, plant, task_id, state_index, mode, delay):
    return {
        "schema_version": 1,
        "run_id": manifest["run_id"],
        "episode_id": episode_key(manifest, task_id, state_index, config.seed, mode, delay),
        "config_digest": manifest["config_digest"],
        "git_commit": manifest["git_commit"],
        "env_manifest_digest": manifest["env_manifest_digest"],
        "model_id": caps.model_id,
        "ckpt_rev": caps.ckpt_rev,
        "dtype": caps.dtype,
        "precision_policy": caps.dtype,
        "norm_stats_digest": manifest.get("environment", {}).get("norm_stats_digest"),
        "suite": config.suite,
        "task_id": task_id,
        "task_name": plant.instruction,
        "init_state_index": state_index,
        "init_state_digest": plant.init_state_digest,
        "bddl_digest": plant.bddl_digest,
        "seed": config.seed,
        "policy_seed": int(identity([config.seed, task_id, state_index])[:15], 16),
        "mode": mode,
        "delay_ms": delay,
        "status": "smoke_only" if config.smoke else "complete",
        "warmup_steps": plant.warmup_steps,
        "max_steps": config.max_steps,
        "replan_steps": config.replan_steps,
        "native_chunk_len": caps.chunk_len,
        "control_hz": config.control_hz,
        "peak_vram_mb": None,
        "base_vram_mb": None,
        "peak_vram_source": None,
        "gpu_name": None,
        "video_relpath": None,
        "video_digest": None,
    }


class MockPlant:
    instruction = "mock task"
    bddl_digest = None
    warmup_steps = 0

    def __init__(self, state_index):
        self.goal_x = 0.011 + state_index * 0.001
        self.init_state_digest = identity(["mock", state_index])
        self.position = (0.0, 0.0, 0.0)

    def reset(self):
        return Observation(CAMERA, CAMERA, self.position, IDENTITY_QUAT, (0.0, 0.0))

    def step(self, action):
        self.position = tuple(self.position[axis] + action[axis] * 0.01 for axis in range(3))
        return self.reset(), False, self.position[0] >= self.goal_x


def run_mock_episode(client, caps, config, manifest, task_id, state_index, delay):
    return run_sync_episode(
        client, caps, config, manifest, task_id, state_index, delay, MockPlant(state_index)
    )


def run_sync_episode(
    client,
    caps,
    config,
    manifest,
    task_id,
    state_index,
    delay,
    plant,
    *,
    record_frame=None,
    collect_policy_measurements=False,
    check_deadline=None,
    check_observation=None,
):
    """Run the shared synchronous loop against a synthetic or LIBERO plant."""
    mode = "sync_chunk"
    require(config.modes == (mode,), "Expected synchronous smoke config")
    metadata = episode_metadata(manifest, caps, config, plant, task_id, state_index, mode, delay)
    episode_id, policy_seed = metadata["episode_id"], metadata["policy_seed"]
    client.reset(EpisodeContext(episode_id, policy_seed))
    scheduler = ChunkScheduler(
        episode_id, caps, control_hz=config.control_hz, replan_steps=config.replan_steps
    )
    start = time.monotonic()
    observation = plant.reset()
    if check_observation is not None:
        check_observation(observation)
    if record_frame:
        record_frame(observation.front)
    positions = [list(observation.position)]
    quaternions = [list(observation.quaternion)]
    actions, inference_ms, rtt_ms, age_ms, inference_requests = [], [], [], [], []
    wall_ms = [(time.monotonic() - start) * 1000]
    clipped_actions = 0
    goal, done = False, False
    preprocessing_ms, postprocessing_ms, device_vram_mb = [], [], []
    while scheduler.step < config.max_steps and not (goal or done):
        if check_deadline is not None:
            check_deadline()
        step = scheduler.step
        if scheduler.request_due():
            seq = len(inference_ms)
            request = Request(
                episode_id,
                f"{episode_id}:{seq}",
                seq,
                step,
                policy_seed,
                task_id,
                plant.instruction,
                config.control_hz,
                observation.front,
                observation.wrist,
                observation.state8,
                mode,
                delay,
            )
            sent = time.monotonic()
            response = client.predict(request)
            received = time.monotonic()
            delivery = delay_delivery(response, received, delay)
            if delay:
                time.sleep(max(0.0, delivery.available_time - time.monotonic()))
            ready = time.monotonic()
            require(scheduler.accept(delivery, ready) == "accepted", "Mock chunk was not accepted")
            inference_ms.append(response.inference_time_ms)
            if collect_policy_measurements:
                require(response.device_vram_mb is not None, "Policy GPU telemetry is missing")
                preprocessing_ms.append(response.preprocessing_ms)
                postprocessing_ms.append(response.postprocessing_ms)
                device_vram_mb.append(response.device_vram_mb)
            rtt_ms.append((received - sent) * 1000)
            age_ms.append((ready - sent) * 1000)
            inference_requests.append(
                {
                    "request_seq": seq,
                    "obs_step": step,
                    "received_step": step,
                    "applied_step": step,
                    "injected_delay_actual_ms": (ready - received) * 1000 if delay else 0.0,
                    "prefix_horizon": None,
                    "actual_prefix_steps": None,
                    "dropped_reason": None,
                }
            )
        applied = scheduler.advance()
        require(applied is not None, "Mock scheduler had no action")
        clipped_actions += int(applied.clipped)
        actions.append(list(applied.action))
        observation, done, goal = plant.step(applied.action)
        positions.append(list(observation.position))
        quaternions.append(list(observation.quaternion))
        if record_frame:
            record_frame(observation.front)
        wall_ms.append((time.monotonic() - start) * 1000)
    steps = len(actions)
    jerk, jerk_count = jerk_rms(positions, config.control_hz)
    record = {
        **metadata,
        "success": bool(goal)
        if collect_policy_measurements or goal or done or not config.smoke
        else None,
        "termination_reason": (
            "goal" if goal else "env_done" if done else "smoke_limit" if config.smoke else "timeout"
        ),
        "steps": steps,
        "episode_wall_ms": wall_ms[-1],
        "infer_ms_list": inference_ms,
        "rtt_ms_list": rtt_ms,
        "observation_age_ms_list": age_ms,
        "inference_requests": inference_requests,
        "hold_steps": 0,
        "missed_deadlines": 0,
        "clipped_actions": clipped_actions,
        "trajectory": {
            "sim_time_s": [i / config.control_hz for i in range(steps + 1)],
            "eef_pos_m": positions,
            "eef_quat_xyzw": quaternions,
            "executed_action": actions,
            "wall_time_ms": wall_ms,
            "fallback_mask": [False] * steps,
        },
        "jerk_rms_m_s3": jerk,
        "jerk_stencils": jerk_count,
    }
    if collect_policy_measurements:
        record.update(
            preprocessing_ms_list=preprocessing_ms,
            postprocessing_ms_list=postprocessing_ms,
            device_vram_mb_list=device_vram_mb,
        )
    return record


def mock_summary(records):
    lines = [
        "# CPU Mock summary",
        "",
        "| Task | Episodes | Synthetic goals | Steps |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for task in sorted({record["task_id"] for record in records}):
        rows = [record for record in records if record["task_id"] == task]
        goals = sum(row["success"] is True for row in rows)
        steps = sum(row["steps"] for row in rows)
        lines.append(f"| {task} | {len(rows)} | {goals} | {steps} |")
    return ("\n".join(lines) + "\n").encode()
