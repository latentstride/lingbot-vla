from __future__ import annotations

from dataclasses import replace

import pytest

from lingbot_benchmark.eval.scheduler import (
    ChunkScheduler,
    delay_delivery,
    estimated_prefix_steps,
    rtc_prefix,
)
from lingbot_benchmark.policies.base import Capabilities
from lingbot_benchmark.protocol import Array, Response, RTCChunk


def response(caps, step=0, seq=0, arm=0, grip=-1):
    rows = [(arm, 0, 0, 0, 0, 0, grip)] * caps.chunk_len
    return Response(
        "ep",
        f"id{seq}",
        caps.model_id,
        caps.ckpt_rev,
        caps.dtype,
        seq,
        step,
        step,
        caps.chunk_len,
        Array.matrix(rows),
        10,
    )


@pytest.fixture
def caps():
    return Capabilities("test", "commit", "bf16", 10, 4, "test:commit:stats")


@pytest.mark.parametrize("delay", (0, 100, 200, 300))
def test_sync_five_steps_and_delay(caps, delay):
    fake_clock = [100.0]
    scheduler = ChunkScheduler("ep", caps)
    assert scheduler.request_due()
    delivery = delay_delivery(response(caps), fake_clock[0], delay)
    if delay:
        fake_clock[0] += (delay - 1) / 1000
        assert scheduler.accept(delivery, fake_clock[0]) == "pending"
        assert scheduler.advance() is None
    fake_clock[0] = 100.0 + delay / 1000
    assert scheduler.accept(delivery, fake_clock[0]) == "accepted"
    for _ in range(5):
        assert not scheduler.request_due()
        assert scheduler.advance().source_sequences == (0,)
    assert scheduler.step == 5 and scheduler.request_due()
    assert scheduler.advance() is None
    assert estimated_prefix_steps(delay, 20) == delay // 50


def test_te_overlap_tie_expires_and_reset(caps):
    scheduler = ChunkScheduler("ep", caps, mode="async_te", alpha=0)
    assert not scheduler.request_due(in_flight=True)
    scheduler.accept(delay_delivery(response(caps, arm=0.2), 0, 0), 0)
    assert scheduler.advance().action[6] == -1
    scheduler.accept(delay_delivery(response(caps, step=1, seq=1, arm=0.6, grip=1), 0, 0), 0)
    action = scheduler.advance()
    assert action.action[0] == pytest.approx(0.4)
    assert action.action[6] == -1
    assert action.source_sequences == (0, 1)
    assert scheduler.accept(delay_delivery(response(caps, seq=0), 0, 0), 0) == "stale"
    while scheduler.step < 11:
        scheduler.advance()
    assert scheduler.accept(delay_delivery(response(caps, seq=2), 0, 0), 0) == "expired"
    assert scheduler.advance().fallback
    scheduler.reset("new")
    assert scheduler.accept(delay_delivery(response(caps), 0, 0), 0) == "stale"
    assert scheduler.advance().source_sequences == ()


def test_rtc_uses_aligned_model_space_history(caps):
    actual = replace(
        response(caps),
        rtc_chunk=RTCChunk(
            Array.matrix([(index, 0, 0, 0) for index in range(10)]), caps.rtc_space_id
        ),
    )
    prefix = rtc_prefix(actual, 3, 5, 7, caps)
    assert prefix.prev_chunk_start_step == 3
    assert prefix.prev_chunk.shape == (7, 4)
    assert prefix.prev_chunk.rows()[0][0] == 3
    for step, hard, soft in ((3, 8, 8), (3, 7, 6), (10, 0, 0), (-1, 0, 0)):
        with pytest.raises(ValueError):
            rtc_prefix(actual, step, hard, soft, caps)
    with pytest.raises(ValueError, match="capabilities"):
        rtc_prefix(
            replace(actual, rtc_chunk=replace(actual.rtc_chunk, action_space_id="bad")),
            3,
            0,
            2,
            caps,
        )

    scheduler = ChunkScheduler("ep", caps, mode="rtc_guided", control_hz=10)
    scheduler.accept(delay_delivery(actual, 0, 0), 0)
    scheduler.advance()
    another = replace(response(caps, step=1, seq=1, arm=0.5), rtc_chunk=actual.rtc_chunk)
    scheduler.advance()
    assert scheduler.accept(delay_delivery(another, 0, 0), 0) == "accepted"
    assert scheduler.advance().source_sequences == (1,)
    assert estimated_prefix_steps(250, 10) == 3


def test_starvation_holds_gripper_and_stops_requests(caps):
    scheduler = ChunkScheduler("ep", caps, mode="async_te", starvation_limit=2)
    assert scheduler.advance().action == (0, 0, 0, 0, 0, 0, -1)
    assert scheduler.advance().fallback
    assert scheduler.starved and not scheduler.request_due()
