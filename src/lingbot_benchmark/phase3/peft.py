from __future__ import annotations

import math
from dataclasses import replace

from ..eval.storage import identity
from ..protocol import require

ARMS = ("vlm_lora", "expert_only")
TRAINABLE_COUNTS = {"vlm_lora": 457_967_648, "expert_only": 430_098_464}
ACTION_MODULES = {"action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"}
EXPERT_MODULES = {
    "q_einsum_1",
    "kv_einsum_1",
    "attn_vec_einsum_1",
    "mlp_1",
    "pre_attention_norm_1",
    "pre_ffw_norm_1",
    "final_norm_1",
}


def parameter_group(path):
    if path[0] in ACTION_MODULES:
        return "action_head"
    if path[:2] != ("PaliGemma", "llm"):
        return "frozen"
    if set(path[2:]) & EXPERT_MODULES:
        return "action_expert"
    if "_lora_" in path[-1] or path[-1] in {"lora_a", "lora_b"}:
        return "vlm_lora"
    return "frozen"


def trainable(arm, path):
    group = parameter_group(path)
    return group in ("action_head", "action_expert") or (arm == "vlm_lora" and group == "vlm_lora")


def path_counts(flat):
    counts = dict.fromkeys(("action_head", "action_expert", "vlm_lora", "frozen"), 0)
    for path, array in flat.items():
        counts[parameter_group(path)] += math.prod(array.shape)
    return counts


def model_config(arm):
    from openpi.models.pi0_config import Pi0Config

    require(arm in ARMS, "Unknown PEFT arm")
    return replace(
        Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False),
        paligemma_variant="gemma_2b_lora" if arm == "vlm_lora" else "gemma_2b",
    )


def abstract_model(arm):
    import jax
    from flax import nnx
    from flax.traverse_util import flatten_dict

    graph, state = nnx.split(nnx.eval_shape(model_config(arm).create, jax.random.key(7)))
    return graph, state, flatten_dict(state.to_pure_dict())


def merge_model(arm, base, delta=None, *, training=False):
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from flax.traverse_util import flatten_dict, unflatten_dict

    graph, state, shape = abstract_model(arm)
    source = flatten_dict(base)
    expected_source = {p for p in shape if parameter_group(p) != "vlm_lora"}
    require(
        set(source) == expected_source,
        "Base checkpoint keys disagree with the locked pi05_libero shape",
    )
    selected = {p for p in shape if trainable(arm, p)}
    if delta is not None:
        require(
            set(delta) == selected, "PEFT checkpoint differs from the arm's exact trainable set"
        )
    values = {}
    for path, expected in shape.items():
        if delta is not None and path in delta:
            value = jnp.asarray(delta[path], dtype=jnp.float32 if training else jnp.bfloat16)
        elif path in source:
            dtype = jnp.float32 if training and path in selected else jnp.bfloat16
            value = jnp.asarray(source[path], dtype=dtype)
        elif path[-1].endswith("_b"):
            value = jnp.zeros(expected.shape, dtype=jnp.float32)
        else:
            key = jax.random.fold_in(jax.random.key(7), int(identity(path)[:8], 16))
            value = jax.random.normal(key, expected.shape, dtype=jnp.float32) * 0.02
        require(value.shape == expected.shape, "Parameter shape changed at " + "/".join(path))
        values[path] = value
    state.replace_by_pure_dict(unflatten_dict(values))
    return nnx.merge(graph, state), path_counts(shape)
