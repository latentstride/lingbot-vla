from __future__ import annotations

from dataclasses import replace

from ..eval.storage import digest
from ..protocol import Array, RTCChunk, RTCPrefix, require
from .phase2 import LiberoModelAdapter, quantile_bounds
from .rtc import OpenPiRTCSampler


class OpenPiPolicyAdapter(LiberoModelAdapter):
    def __init__(self, spec, checkpoint, sample_memory, *, enable_rtc=False, peft=None):
        self.norm_stats_path = checkpoint / spec["norm_stats"]
        backend = OpenPiBackend(checkpoint, enable_rtc=enable_rtc, peft=peft)
        super().__init__(spec, backend, sample_memory)
        if enable_rtc:
            norm_digest = digest(self.norm_stats_path.read_bytes())
            self.caps = replace(
                self.caps,
                rtc_dim=spec["rtc_dim"],
                rtc_space_id=f"{spec['model_id']}:{spec['ckpt_rev']}:{norm_digest}:normalized-v1",
            )

    def sample_native(self, request, inputs):
        if request.rtc is not None:
            return self.backend.sample(inputs, prefix=request.rtc)
        return super().sample_native(request, inputs)

    def format_actions(self, request, native):
        actions = self.backend.actions(native)
        if request.mode != "rtc_guided":
            return actions, None
        raw = self.backend.np.asarray(native[1][0], dtype="<f4")
        history = Array("f32-le", (self.caps.chunk_len, self.caps.rtc_dim), raw.tobytes())
        return actions, RTCChunk(history, self.caps.rtc_space_id)


class OpenPiBackend:
    def __init__(self, checkpoint, *, enable_rtc=False, peft=None):
        import jax
        import jax.numpy as jnp
        import numpy as np
        from openpi import transforms
        from openpi.models import model
        from openpi.shared import nnx_utils
        from openpi.training import checkpoints, config
        from openpi_client import image_tools

        require(
            len(jax.devices()) == 1 and jax.devices()[0].platform == "gpu", "Expected one JAX GPU"
        )
        train = config.get_config("pi05_libero")
        spec = train.model
        require(
            spec.pi05 and spec.action_horizon == 10 and spec.action_dim == 32,
            "Unexpected OpenPI LIBERO model dimensions",
        )
        if peft is None:
            params = model.restore_params(checkpoint / "params", dtype=jnp.bfloat16)
            network = spec.load(params, remove_extra_params=False)
        else:
            from ..phase3.peft import merge_model

            arm, delta = peft
            params = model.restore_params(
                checkpoint / "params", restore_type=np.ndarray, dtype=jnp.bfloat16
            )
            network, _ = merge_model(arm, params, delta)
        del params
        network.eval()
        self.strict_load_details = {
            "parameter_tree": "orbax",
            "missing_keys": 0,
            "unexpected_keys": 0,
        }
        data = train.data.create(checkpoint / "assets", spec)
        require(
            data.asset_id == "physical-intelligence/libero" and data.use_quantile_norm,
            "Unexpected OpenPI LIBERO normalization",
        )
        stats = checkpoints.load_norm_stats(checkpoint / "assets", data.asset_id)
        for key, dims in (("state", 8), ("actions", 7)):
            entry = stats[key]
            require(len(entry.q01) == len(entry.q99) == dims, "Unexpected OpenPI stats width")
            quantile_bounds(
                {key: {"q01": entry.q01.tolist(), "q99": entry.q99.tolist()}}, key, dims
            )
        self.transform_input = transforms.compose(
            [
                *data.data_transforms.inputs,
                transforms.Normalize(stats, use_quantiles=True),
                *data.model_transforms.inputs,
            ]
        )
        self.transform_output = transforms.compose(
            [
                *data.model_transforms.outputs,
                transforms.Unnormalize(stats, use_quantiles=True),
                *data.data_transforms.outputs,
            ]
        )
        self.observation = model.Observation
        self.sample_actions = nnx_utils.module_jit(network.sample_actions)
        self.rtc_sampler = OpenPiRTCSampler(network, self.sample_actions) if enable_rtc else None
        self.model_spec = spec
        self.jax = jax
        self.np = np
        self.resize = image_tools.resize_with_pad

    def reset(self, seed):
        self.key = self.jax.random.fold_in(self.jax.random.key(seed & 0xFFFFFFFF), seed >> 32)

    def prepare(self, front, wrist, state, prompt):
        def image(buffer):
            rgb = self.np.frombuffer(buffer.data, dtype=self.np.uint8).reshape(buffer.shape)
            return self.resize(rgb, 224, 224)

        inputs = self.transform_input(
            {
                "observation/image": image(front),
                "observation/wrist_image": image(wrist),
                "observation/state": self.np.asarray(state, dtype=self.np.float32),
                "prompt": prompt,
            }
        )
        batch = self.jax.tree.map(lambda x: self.jax.device_put(self.np.asarray(x)[None]), inputs)
        observation = self.observation.from_dict(batch)
        return self.jax.block_until_ready((batch["state"], observation))

    def sample(self, inputs, *, prefix=None):
        self.key, sample_key = self.jax.random.split(self.key)
        state, observation = inputs
        if prefix is None:
            result = self.sample_actions(sample_key, observation)
        else:
            require(self.rtc_sampler is not None, "OpenPI RTC sampler is disabled")
            result = self.rtc_sampler(sample_key, observation, prefix)
        return state, result.block_until_ready()

    def check_zero_guidance(self, space_id):
        """Smoke actual checkpoint sampling with the same PRNG key and observation."""
        require(self.rtc_sampler is not None, "OpenPI RTC sampler is disabled")
        horizon, dims = self.model_spec.action_horizon, self.model_spec.action_dim
        rng = self.jax.random.key(0)
        observation = self.model_spec.fake_obs()
        prefix = RTCPrefix(
            "zero-guidance-probe", 0, Array.matrix([(1.0,) * dims] * 5), space_id, 2, 5
        )
        expected = self.np.asarray(self.sample_actions(rng, observation))
        actual = self.np.asarray(self.rtc_sampler(rng, observation, prefix, guidance_weight=0))
        bitwise_equal = expected.dtype == actual.dtype and expected.tobytes() == actual.tobytes()
        require(
            bitwise_equal and actual.shape == (1, horizon, dims) and self.np.isfinite(actual).all(),
            "OpenPI zero-guidance equivalence failed",
        )
        guided = self.np.asarray(self.rtc_sampler(rng, observation, prefix))
        changed = bool(self.np.isfinite(guided).all() and self.np.any(guided != expected))
        require(changed, "OpenPI guided startup probe failed")
        return {
            "bitwise_equal": bitwise_equal,
            "shape": list(actual.shape),
            "dtype": str(actual.dtype),
            "guided_finite_and_changed": changed,
        }

    def actions(self, outputs):
        state, actions = (self.np.asarray(value[0]) for value in outputs)
        require(actions.shape == (10, 32), "Unexpected raw OpenPI action chunk")
        # OpenPI's LIBERO example sends the native gripper value directly to the sim.
        return self.transform_output({"state": state, "actions": actions})["actions"]
