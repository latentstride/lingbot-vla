from __future__ import annotations

import random
import time

from ..protocol import Array, Response, require
from .base import Capabilities, PolicyAdapter


class RandomPolicy(PolicyAdapter):
    """Seeded small OSC perturbations for testing the simulator loop."""

    def __init__(self):
        self.episode = None
        self.capabilities = Capabilities("libero-random", "builtin-v1", "float32", 10)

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
        start = time.monotonic()
        rng = random.Random(f"{request.seed}:{request.request_seq}")
        actions = Array.matrix(
            [
                tuple(rng.uniform(-0.25, 0.25) for _ in range(6)) + (rng.choice((-1.0, 1.0)),)
                for _ in range(caps.chunk_len)
            ]
        )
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
            (time.monotonic() - start) * 1000,
        )
