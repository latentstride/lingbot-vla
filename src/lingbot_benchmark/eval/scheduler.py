from __future__ import annotations

import math
from dataclasses import dataclass

from ..observations import libero_action
from ..protocol import DELAYS, MODES, Array, RTCPrefix, numeric, require, uint


@dataclass(frozen=True)
class Delivery:
    response: object
    received_time: float
    available_time: float


def delay_delivery(response, received_time, delay_ms):
    require(uint(delay_ms) and delay_ms in DELAYS, "Unsupported delay")
    require(numeric(received_time), "Invalid receipt time")
    return Delivery(response, received_time, received_time + delay_ms / 1000)


def estimated_prefix_steps(delay_ms, control_hz):
    require(
        numeric(delay_ms) and delay_ms >= 0 and numeric(control_hz) and control_hz > 0,
        "Invalid latency or control rate",
    )
    return math.ceil(delay_ms * control_hz / 1000)


def rtc_prefix(response, obs_step, prefix_horizon, guidance_horizon, capabilities):
    capabilities.validate_response(response)
    require(response.rtc_chunk is not None, "Model-space history is required")
    require(
        uint(obs_step) and uint(prefix_horizon) and uint(guidance_horizon), "Invalid RTC parameter"
    )
    offset = obs_step - response.chunk_start_step
    require(0 <= offset < response.chunk_len, "RTC history no longer covers observation")
    rows = response.rtc_chunk.actions.rows()[offset:]
    prefix = RTCPrefix(
        response.request_id,
        obs_step,
        Array.matrix(rows),
        response.rtc_chunk.action_space_id,
        prefix_horizon,
        guidance_horizon,
    )
    require(prefix.guidance_horizon <= capabilities.chunk_len, "RTC exceeds model horizon")
    return prefix


@dataclass(frozen=True)
class AppliedAction:
    action: tuple
    source_sequences: tuple
    fallback: bool = False
    clipped: bool = False


class ChunkScheduler:
    def __init__(
        self,
        episode_id,
        capabilities,
        *,
        mode="sync_chunk",
        control_hz=20,
        replan_steps=5,
        alpha=0.1,
        starvation_limit=5,
    ):
        require(
            mode in MODES and uint(replan_steps) and 0 < replan_steps <= capabilities.chunk_len,
            "Invalid scheduler mode or replan interval",
        )
        require(numeric(control_hz) and control_hz > 0, "Invalid control rate")
        require(
            numeric(alpha) and alpha >= 0 and uint(starvation_limit) and starvation_limit > 0,
            "Invalid scheduler limits",
        )
        require(
            mode != "rtc_guided" or capabilities.rtc_dim is not None,
            "Model has no RTC action space",
        )
        self.episode_id = episode_id
        self.capabilities = capabilities
        self.mode = mode
        self.control_hz = control_hz
        self.replan_steps = replan_steps
        self.alpha = alpha
        self.starvation_limit = starvation_limit
        self.reset(episode_id)

    def reset(self, episode_id):
        self.episode_id = episode_id
        self.step = 0
        self.last_sequence = -1
        self.last_grip = -1.0
        self.holds = 0
        self.plan = {}
        self.history = None

    @property
    def starved(self):
        return self.holds >= self.starvation_limit

    def request_due(self, *, in_flight=False):
        if in_flight or self.starved:
            return False
        if self.mode == "sync_chunk":
            return self.step not in self.plan
        return sum(step >= self.step for step in self.plan) <= self.replan_steps

    def accept(self, delivery, now):
        if now < delivery.available_time:
            return "pending"
        response = delivery.response
        if response.episode_id != self.episode_id or response.request_seq <= self.last_sequence:
            return "stale"
        self.capabilities.validate_response(response)
        if response.chunk_start_step > self.step:
            return "future"
        if self.mode == "rtc_guided":
            require(response.rtc_chunk is not None, "RTC policy omitted model-space history")
        if self.mode == "sync_chunk":
            if response.chunk_start_step != self.step:
                return "stale"
            end = min(response.chunk_len, self.replan_steps)
        else:
            end = response.chunk_len
        offset = self.step - response.chunk_start_step
        self.last_sequence = response.request_seq
        if offset >= end:
            return "expired"
        if self.mode != "async_te":
            self.plan.clear()
        for index, row in enumerate(response.action_chunk.rows()[offset:end], start=self.step):
            self.plan.setdefault(index, []).append((response.request_seq, response.obs_step, row))
        self.history = response
        return "accepted"

    def advance(self):
        proposals = self.plan.get(self.step)
        if not proposals and self.mode == "sync_chunk":
            return None
        self.plan.pop(self.step, None)
        self.step += 1
        if not proposals:
            self.holds += 1
            return AppliedAction((0.0,) * 6 + (self.last_grip,), (), fallback=True)
        self.holds = 0
        if len(proposals) == 1:
            raw = proposals[0][2]
        else:
            newest = max(proposal[1] for proposal in proposals)
            weights = [math.exp(self.alpha * (obs - newest)) for _, obs, _ in proposals]
            arms = tuple(
                sum(weight * proposal[2][axis] for weight, proposal in zip(weights, proposals))
                / sum(weights)
                for axis in range(6)
            )
            votes = sum(
                weight * ((proposal[2][6] > 0) - (proposal[2][6] < 0))
                for weight, proposal in zip(weights, proposals)
            )
            grip = self.last_grip if abs(votes) < 1e-12 else float((votes > 0) - (votes < 0))
            raw = (*arms, grip)
        action = libero_action(raw)
        self.last_grip = action[6]
        return AppliedAction(action, tuple(seq for seq, _, _ in proposals), clipped=raw != action)
