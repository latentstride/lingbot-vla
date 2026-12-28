from __future__ import annotations

import math

from ..protocol import Array, RTCPrefix, numeric, require, uint

GUIDANCE_WEIGHT = 1.0
GUIDANCE_CAP = 5.0
GRADIENT_NORM_CAP = 10.0
DENOISE_STEPS = 10


def rtc_prefix(response, obs_step, prefix_horizon, guidance_horizon, capabilities):
    """Align earlier native actions to this observation's absolute control step."""
    capabilities.validate_response(response)
    require(response.rtc_chunk is not None, "Model-space history is required")
    require(uint(obs_step) and uint(prefix_horizon), "Invalid RTC parameter")
    offset = obs_step - response.chunk_start_step
    require(0 <= offset < response.chunk_len, "RTC history no longer covers observation")
    rows = response.rtc_chunk.actions.rows()[offset:]
    if guidance_horizon is None:
        guidance_horizon = len(rows)
        prefix_horizon = min(prefix_horizon, guidance_horizon)
    return RTCPrefix(
        response.request_id,
        obs_step,
        Array.matrix(rows),
        response.rtc_chunk.action_space_id,
        prefix_horizon,
        guidance_horizon,
    )


def rtc_weights(horizon, hard, end):
    """RTC Eq. 5 with an exclusive overlap end and zeros on unavailable rows."""
    require(
        all(uint(x) for x in (horizon, hard, end)) and 0 <= hard <= end <= horizon and horizon > 0,
        "Invalid RTC mask boundaries",
    )
    decay = ((end - index) / (end - hard + 1) for index in range(hard, end))
    soft = tuple(value * math.expm1(value) / math.expm1(1.0) for value in decay)
    return (1.0,) * hard + soft + (0.0,) * (horizon - end)


def conditioning(prefix, horizon, dimension):
    """Pad the wire prefix to a fixed native shape so delay buckets share one JIT."""
    length, width = prefix.prev_chunk.shape
    require(width == dimension and length <= horizon, "RTC history exceeds model shape")
    targets = prefix.prev_chunk.rows() + ((0.0,) * dimension,) * (horizon - length)
    return targets, rtc_weights(horizon, prefix.prefix_horizon, prefix.guidance_horizon)


def guided_velocity(jax, jnp, velocity, x, t, target, weights, guidance_weight):
    """Apply the RTC VJP to OpenPI's t=1 (noise) to t=0 (actions) velocity."""
    if guidance_weight == 0:
        return velocity(x, t)

    def denoised(actions):
        v = velocity(actions, t)
        return actions - t * v, v

    estimate, pullback, v = jax.vjp(denoised, x, has_aux=True)
    gradient = pullback((target - estimate) * weights)[0]
    norm = jnp.linalg.norm(gradient, axis=(-2, -1), keepdims=True)
    gradient = gradient * (GRADIENT_NORM_CAP / jnp.maximum(norm, GRADIENT_NORM_CAP))
    # RTC uses forward time tau=1-t. Cap the coefficient at the noise endpoint.
    inverse_variance = (t**2 + (1 - t) ** 2) / jnp.maximum(t * (1 - t), 1e-8)
    scale = jnp.minimum(GUIDANCE_CAP, guidance_weight * inverse_variance)
    # Subtract the correction because the Euler step in OpenPI is negative.
    return v - scale * gradient


def _sample_guided(network, rng, observation, target, weights, noise, guidance_weight):
    """OpenPI Pi0.sample_actions with RTC between the action expert and Euler update."""
    import jax
    import jax.numpy as jnp
    from openpi.models.model import preprocess_observation
    from openpi.models.pi0 import make_attn_mask

    observation = preprocess_observation(None, observation, train=False)
    batch_size = observation.state.shape[0]
    if noise is None:
        noise = jax.random.normal(rng, (batch_size, network.action_horizon, network.action_dim))
    target = jnp.asarray(target, dtype=noise.dtype)[None, :, :]
    weights = jnp.asarray(weights, dtype=noise.dtype)[None, :, None]

    tokens, prefix_mask, prefix_ar_mask = network.embed_prefix(observation)
    _, kv_cache = network.PaliGemma.llm(
        [tokens, None],
        mask=make_attn_mask(prefix_mask, prefix_ar_mask),
        positions=jnp.cumsum(prefix_mask, axis=1) - 1,
    )

    def velocity(actions, t):
        tokens, suffix_mask, suffix_ar_mask, condition = network.embed_suffix(
            observation, actions, jnp.broadcast_to(t, (batch_size,))
        )
        prefix_attention = jnp.broadcast_to(
            prefix_mask[:, None, :], (batch_size, tokens.shape[1], prefix_mask.shape[1])
        )
        attention = jnp.concatenate(
            (prefix_attention, make_attn_mask(suffix_mask, suffix_ar_mask)), axis=-1
        )
        positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        (_, suffix), _ = network.PaliGemma.llm(
            [None, tokens],
            mask=attention,
            positions=positions,
            kv_cache=kv_cache,
            adarms_cond=[None, condition],
        )
        return network.action_out_proj(suffix[:, -network.action_horizon :])

    dt = -1.0 / DENOISE_STEPS

    def step(carry):
        x, t = carry
        v = guided_velocity(jax, jnp, velocity, x, t, target, weights, guidance_weight)
        return x + dt * v, t + dt

    return jax.lax.while_loop(lambda carry: carry[1] >= -dt / 2, step, (noise, 1.0))[0]


class OpenPiRTCSampler:
    def __init__(self, network, standard_sample):
        import jax
        from flax import nnx

        self.standard_sample = standard_sample
        self.horizon = network.action_horizon
        self.dimension = network.action_dim
        graph, self.params = nnx.split(network)

        def sample(params, rng, observation, target, weights, noise, guidance_weight):
            network = nnx.merge(graph, params)
            return _sample_guided(
                network, rng, observation, target, weights, noise, guidance_weight
            )

        self.sample_guided = jax.jit(sample, static_argnames=("guidance_weight",))

    def __call__(
        self, rng, observation, prefix=None, *, guidance_weight=GUIDANCE_WEIGHT, noise=None
    ):
        require(numeric(guidance_weight) and guidance_weight >= 0, "Invalid RTC guidance weight")
        if prefix is None or guidance_weight == 0 or prefix.guidance_horizon == 0:
            if noise is None:
                return self.standard_sample(rng, observation)
            return self.standard_sample(rng, observation, noise=noise)
        target, weights = conditioning(prefix, self.horizon, self.dimension)
        # Materialize fixed-shape arguments before JIT to keep the prefix out of the graph key.
        import jax.numpy as jnp

        return self.sample_guided(
            self.params,
            rng,
            observation,
            jnp.asarray(target),
            jnp.asarray(weights),
            noise,
            guidance_weight,
        )
