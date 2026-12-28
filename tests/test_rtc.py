from __future__ import annotations

import math
from dataclasses import replace

import pytest

from lingbot_benchmark.policies.base import EpisodeContext
from lingbot_benchmark.policies.mock import MockPolicy
from lingbot_benchmark.policies.rtc import (
    GRADIENT_NORM_CAP,
    GUIDANCE_CAP,
    OpenPiRTCSampler,
    conditioning,
    guided_velocity,
    rtc_prefix,
    rtc_weights,
)


def test_paper_mask_and_unavailable_tail():
    weights = rtc_weights(10, 2, 5)
    assert weights[:2] == (1, 1)
    assert weights[2] == pytest.approx(0.75 * math.expm1(0.75) / math.expm1(1))
    assert 1 > weights[2] > weights[3] > weights[4] > 0
    assert weights[5:] == (0,) * 5
    assert rtc_weights(10, 4, 4) == (1,) * 4 + (0,) * 6
    with pytest.raises(ValueError, match="boundaries"):
        rtc_weights(10, 6, 4)


def test_native_prefix_alignment_and_300ms_boundary(request_message):
    policy = MockPolicy(rtc_dim=32)
    request = replace(request_message, mode="rtc_guided", obs_step=3)
    policy.reset(EpisodeContext(request.episode_id, request.seed))
    previous = policy.predict(request)
    prefix = rtc_prefix(previous, 9, 6, None, policy.describe())
    assert prefix.prev_chunk_start_step == 9
    assert prefix.prev_chunk.rows() == previous.rtc_chunk.actions.rows()[6:]
    assert prefix.prefix_horizon == prefix.guidance_horizon == 4
    target, mask = conditioning(prefix, 10, 32)
    assert target[:4] == prefix.prev_chunk.rows()
    assert target[4:] == ((0.0,) * 32,) * 6
    assert mask == (1,) * 4 + (0,) * 6
    for invalid in (2, 13, 30):
        with pytest.raises(ValueError, match="no longer covers"):
            rtc_prefix(previous, invalid, 6, None, policy.describe())


def test_zero_weight_dispatches_standard_sampler_with_prefix_and_noise():
    sampler = OpenPiRTCSampler.__new__(OpenPiRTCSampler)
    result = object()
    calls = []

    def vanilla(rng, obs, *, noise):
        calls.append((rng, obs, noise))
        return result

    sampler.standard_sample = vanilla
    assert sampler(1, 2, object(), guidance_weight=0, noise=3) is result
    assert calls == [(1, 2, 3)]


def test_jax_toy_reverse_time_improves_prefix_without_changing_independent_tail():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    x = jnp.array([[[0.6], [-0.4], [-0.7], [0.2], [0.7], [0.4]]], dtype=jnp.float32)
    target = jnp.ones_like(x)
    weights = jnp.asarray(rtc_weights(6, 2, 4))[None, :, None]

    def v(actions, t):
        return 0.3 * actions + t * 0.1

    def integrate(weight):
        state = x
        for i in range(10):
            t = 1.0 - i / 10
            velocity = (
                v(state, t)
                if weight is None
                else guided_velocity(jax, jnp, v, state, t, target, weights, weight)
            )
            state = state - 0.1 * velocity
        return state

    vanilla = integrate(None)
    disabled = integrate(0)
    guided = integrate(1)
    assert vanilla.tobytes() == disabled.tobytes()
    assert vanilla[:, 4:].tobytes() == guided[:, 4:].tobytes()
    assert float(jnp.linalg.norm((guided - target)[:, :2])) < 0.3 * float(
        jnp.linalg.norm((vanilla - target)[:, :2])
    )


def test_jax_vjp_and_norm_clipping_are_applied_before_euler():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    x = jnp.zeros((1, 2, 1), dtype=jnp.float32)
    target = x.at[0, 0, 0].set(1000)
    weights = jnp.array([[[1.0], [0.0]]])

    def coupled(actions, _t):
        return jnp.flip(actions, axis=1)

    step = jax.jit(lambda value: guided_velocity(jax, jnp, coupled, value, 1.0, target, weights, 1))
    correction = step(x)
    assert float(jnp.linalg.norm(correction)) == pytest.approx(GUIDANCE_CAP * GRADIENT_NORM_CAP)
    assert float(correction[0, 0, 0]) < 0 < float(correction[0, 1, 0])
