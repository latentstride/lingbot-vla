from __future__ import annotations

import random
from time import monotonic

from ..protocol import Array, Response, RTCChunk, require
from .base import Capabilities, PolicyAdapter


class MockPolicy(PolicyAdapter):
    def __init__(self, chunk_len=10, rtc_dim=7):
        self.capabilities = Capabilities(
            "mock", "builtin-v1", "float32", chunk_len, rtc_dim, "mock:builtin-v1:identity"
        )
        self.episode = None

    def describe(self):
        return self.capabilities

    def reset(self, context):
        self.episode = context

    def predict(self, request):
        caps = self.describe()
        caps.validate_request(request)
        require(
            self.episode is not None
            and request.episode_id == self.episode.episode_id
            and request.seed == self.episode.seed,
            "Request belongs to another episode",
        )
        start = monotonic()
        rng = random.Random(f"{request.seed}:{request.request_seq}")
        actions = Array.matrix(
            [(rng.uniform(0.1, 0.25), 0, 0, 0, 0, 0, -1) for _ in range(caps.chunk_len)]
        )
        rtc_chunk = None
        if request.mode == "rtc_guided":
            rtc_values = Array.matrix(
                [(row + (0.0,) * caps.rtc_dim)[: caps.rtc_dim] for row in actions.rows()]
            )
            rtc_chunk = RTCChunk(rtc_values, caps.rtc_space_id)
        return Response(
            request.episode_id,
            request.request_id,
            caps.model_id,
            caps.ckpt_rev,
            caps.dtype,
            request.request_seq,
            request.obs_step,
            request.obs_step,
            caps.chunk_len,
            actions,
            (monotonic() - start) * 1000,
            rtc_chunk=rtc_chunk,
        )
