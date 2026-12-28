from __future__ import annotations

import time
from dataclasses import dataclass

from ..policies.base import EpisodeContext
from ..policies.rtc import rtc_prefix
from ..protocol import DELAYS, MODES, Request, require, uint
from ..transport import AsyncInference
from .episode import episode_metadata
from .metrics import control_delta_rms, jerk_rms
from .scheduler import apply_proposals

TE_ALPHA = 0.1


@dataclass(frozen=True)
class SimulatedTiming:
    delay_steps: int
    trigger_interval: int
    usable_async_suffix: int


def simulated_timing(mode, delay_ms, control_hz, replan_steps, horizon):
    require(mode in MODES and uint(delay_ms) and delay_ms in DELAYS, "Invalid simulated timing")
    require(control_hz == 20 and 0 < replan_steps <= horizon, "Invalid Phase 4 control horizon")
    d = delay_ms // 50
    require(d < horizon, "Delay makes the full chunk expire")
    s = replan_steps + d if mode == "sync_chunk" else max(replan_steps, d)
    return SimulatedTiming(d, s, horizon - d)


class SimulatedPlan:
    def __init__(self, mode, timing, replan_steps, caps):
        self.mode = mode
        self.timing = timing
        self.replan_steps = replan_steps
        self.caps = caps
        self.history = None
        self.proposals = {}
        self.last_grip = -1.0

    def prefix(self, step):
        if self.mode == "rtc_guided" and self.history is not None:
            return rtc_prefix(self.history, step, self.timing.delay_steps, None, self.caps)
        return None

    def install(self, response, step):
        self.caps.validate_response(response)
        require(
            response.obs_step + self.timing.delay_steps == step,
            "Reply did not arrive at the scheduled simulated tick",
        )
        if self.mode == "rtc_guided":
            require(response.rtc_chunk is not None, "RTC policy did not return native history")
        if self.mode != "async_te":
            self.proposals.clear()
        rows = response.action_chunk.rows()
        if self.mode == "sync_chunk":
            rows = rows[: self.replan_steps]
        else:
            rows = rows[self.timing.delay_steps :]
        for tick, row in enumerate(rows, start=step):
            self.proposals.setdefault(tick, []).append(
                (response.request_seq, response.obs_step, row)
            )
        self.history = response

    def action(self, step):
        applied = apply_proposals(self.proposals.pop(step, None), self.last_grip, TE_ALPHA)
        self.last_grip = applied.action[6]
        return applied


class SimulatedDelivery:
    """One transport future, exposed only at its integer control tick."""

    def __init__(self, worker, delay_steps):
        self.worker = worker
        self.delay_steps = delay_steps
        self.pending = None
        self.requests = []
        self.responses = []
        self.rtt_ms = []

    def submit(self, request):
        require(self.pending is None, "Overlapping simulated inference requests")
        trace = {
            "request_seq": request.request_seq,
            "obs_step": request.obs_step,
            "received_step": None,
            "applied_step": None,
            "injected_delay_actual_ms": None,
            "prefix_horizon": request.rtc.prefix_horizon if request.rtc else None,
            "actual_prefix_steps": 0 if request.rtc else None,
            "dropped_reason": None,
        }
        self.requests.append(trace)
        self.pending = (request, trace, time.monotonic())
        self.worker.submit(request)

    def _collect(self):
        request, trace, sent = self.pending
        response, received = self.worker.collect()
        response.validate_request(request)
        self.responses.append(response)
        self.rtt_ms.append((received - sent) * 1000)
        self.pending = None
        return response, trace

    def deliver(self, step):
        if self.pending is None or step < self.pending[0].obs_step + self.delay_steps:
            return None
        response, trace = self._collect()
        trace.update(
            received_step=step, applied_step=step, injected_delay_actual_ms=50 * self.delay_steps
        )
        return response

    def observe_action(self, applied):
        if self.pending is not None and not applied.fallback:
            _, trace, _ = self.pending
            if trace["actual_prefix_steps"] is not None:
                trace["actual_prefix_steps"] += 1

    def finish(self):
        if self.pending is not None:
            _, trace = self._collect()
            trace["dropped_reason"] = "episode_ended_before_delivery"


def run_realtime_episode(
    client,
    caps,
    config,
    manifest,
    task_id,
    state_index,
    mode,
    delay_ms,
    plant,
    *,
    record_frame=None,
    check_deadline=None,
    check_observation=None,
):
    timing = simulated_timing(
        mode, delay_ms, config.control_hz, config.replan_steps, caps.chunk_len
    )
    metadata = episode_metadata(manifest, caps, config, plant, task_id, state_index, mode, delay_ms)
    episode_id, seed = metadata["episode_id"], metadata["policy_seed"]
    started = time.monotonic()
    client.reset(EpisodeContext(episode_id, seed))
    observation = plant.reset()
    if check_observation is not None:
        check_observation(observation)
    positions, quaternions = [list(observation.position)], [list(observation.quaternion)]
    wall_ms = [(time.monotonic() - started) * 1000]
    actions, holds, misses, ages = [], [], [], []
    plan = SimulatedPlan(mode, timing, config.replan_steps, caps)
    clipped = 0
    done = goal = False
    if record_frame is not None:
        record_frame(observation.front)

    with AsyncInference(client, time.monotonic) as worker:
        delivery = SimulatedDelivery(worker, timing.delay_steps)
        for step in range(config.max_steps):
            if check_deadline is not None:
                check_deadline()
            ready = delivery.deliver(step)
            if ready is not None:
                plan.install(ready, step)
            if step % timing.trigger_interval == 0:
                seq = len(delivery.requests)
                delivery.submit(
                    Request(
                        episode_id,
                        f"{episode_id}:{seq}",
                        seq,
                        step,
                        seed,
                        task_id,
                        plant.instruction,
                        config.control_hz,
                        observation.front,
                        observation.wrist,
                        observation.state8,
                        mode,
                        delay_ms,
                        plan.prefix(step),
                    )
                )
                if timing.delay_steps == 0:
                    plan.install(delivery.deliver(step), step)
            if check_deadline is not None:
                check_deadline()
            applied = plan.action(step)
            delivery.observe_action(applied)
            holds.append(applied.fallback)
            misses.append(applied.fallback and mode != "sync_chunk" and plan.history is not None)
            ages.append(None if applied.fallback else (step - applied.effective_obs_step) * 50)
            clipped += applied.clipped
            actions.append(list(applied.action))
            observation, done, goal = plant.step(applied.action)
            positions.append(list(observation.position))
            quaternions.append(list(observation.quaternion))
            wall_ms.append((time.monotonic() - started) * 1000)
            if record_frame is not None:
                record_frame(observation.front)
            if done or goal:
                break
        delivery.finish()

    steps = len(actions)
    jerk, jerk_count = jerk_rms(positions, config.control_hz)
    return {
        **metadata,
        "success": bool(goal),
        "termination_reason": "goal" if goal else "env_done" if done else "timeout",
        "steps": steps,
        "sim_time_s": steps / config.control_hz,
        "delay_steps": timing.delay_steps,
        "trigger_interval_steps": timing.trigger_interval,
        "usable_async_suffix_steps": timing.usable_async_suffix,
        "episode_wall_ms": (time.monotonic() - started) * 1000,
        "infer_ms_list": [response.inference_time_ms for response in delivery.responses],
        "preprocessing_ms_list": [response.preprocessing_ms for response in delivery.responses],
        "postprocessing_ms_list": [response.postprocessing_ms for response in delivery.responses],
        "device_vram_mb_list": [
            response.device_vram_mb
            for response in delivery.responses
            if response.device_vram_mb is not None
        ],
        "rtt_ms_list": delivery.rtt_ms,
        "observation_age_ms_list": [age for age in ages if age is not None],
        "inference_requests": delivery.requests,
        "hold_steps": sum(holds),
        "missed_deadlines": sum(misses),
        "clipped_actions": clipped,
        "trajectory": {
            "sim_time_s": [tick / config.control_hz for tick in range(steps + 1)],
            "eef_pos_m": positions,
            "eef_quat_xyzw": quaternions,
            "executed_action": actions,
            "wall_time_ms": wall_ms,
            "fallback_mask": holds,
            "missed_deadline_mask": misses,
            "observation_age_ms": ages,
        },
        "jerk_rms_m_s3": jerk,
        "jerk_stencils": jerk_count,
        "control_delta_rms": control_delta_rms(actions),
    }
