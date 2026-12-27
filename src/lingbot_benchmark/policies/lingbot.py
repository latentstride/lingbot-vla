from __future__ import annotations

import json
import math

from ..protocol import require
from .phase2 import LiberoModelAdapter, export_config, quantile_bounds, quantile_transform


class LingBotPolicyAdapter(LiberoModelAdapter):
    def __init__(self, spec, checkpoint, processor, export, source, sample_memory):
        self.norm_stats_path = source / spec["norm_stats"]
        backend = LingBotBackend(checkpoint, processor, export, self.norm_stats_path)
        backend.strict_load_details["processor_revision"] = spec["processor_rev"]
        super().__init__(spec, backend, sample_memory)


def libero_lingbot_actions(native, bounds):
    require(len(native) == 50 and all(len(row) == 75 for row in native), "Expected 50×75 output")
    actions = []
    for row in native:
        *motion, grip = quantile_transform(row[:7], bounds, inverse=True)
        grip = float(grip)
        require(math.isfinite(grip), "Non-finite LingBot gripper")
        # The upstream LIBERO runner preserves the sign and binarizes the raw gripper.
        actions.append((*motion, (grip > 0) - (grip < 0)))
    return actions


class LingBotBackend:
    def __init__(self, checkpoint, processor, resolved_export, stats_file):
        import numpy as np
        import torch
        from deploy.lingbot_robotwin_policy import (
            LingBotVlaInferencePolicy,
            load_model_weights,
            merge_qwen_config,
        )
        from lerobot.configs.policies import PreTrainedConfig
        from lingbotvla.data.vla_data.transform import (
            prepare_images,
            prepare_language,
            prepare_state,
        )
        from lingbotvla.models import build_processor
        from PIL import Image
        from transformers import AutoConfig

        require(
            torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "Expected BF16 GPU"
        )
        export = export_config(resolved_export, checkpoint)
        spec = PreTrainedConfig.from_pretrained(str(checkpoint), local_files_only=True)
        for name, value in {**export["model"], **export["train"]}.items():
            setattr(spec, name, getattr(spec, name, value))
        spec.attention_implementation = "eager"
        spec.tokenizer_path = str(processor)
        spec = merge_qwen_config(spec, AutoConfig.from_pretrained(processor, local_files_only=True))
        if export["model"].get("vocab_size"):
            spec.vocab_size = export["model"]["vocab_size"]
        model = LingBotVlaInferencePolicy(spec, tokenizer_path=str(processor))
        index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
        shards = {item.name for item in checkpoint.glob("*.safetensors")}
        require(
            len(shards) == 4 and shards == set(index.values()),
            "Expected four indexed LingBot shards",
        )
        load_model_weights(model, str(checkpoint), strict=True)
        model.feature_transform = None
        model.action_dim = 7
        model.chunk_size = 50
        stats = json.loads(stats_file.read_text())["norm_stats"]
        self.state_bounds = quantile_bounds(stats, "state", 8)
        self.action_bounds = quantile_bounds(stats, "actions", 7)
        self.strict_load_details = {
            "shards": sorted(shards),
            "missing_keys": 0,
            "unexpected_keys": 0,
            "state_q01_q99": self.state_bounds,
            "action_q01_q99": self.action_bounds,
            "image_rotation_degrees": 180,
            "libero_action_shape": (50, 7),
        }
        self.processor = build_processor(str(processor))
        self.network = model.to(dtype=torch.bfloat16, device="cuda").eval()
        self.spec = spec
        self.np, self.torch, self.image = np, torch, Image
        self.prepare_images, self.prepare_language, self.prepare_state = (
            prepare_images,
            prepare_language,
            prepare_state,
        )

    def reset(self, seed):
        self.torch.manual_seed(seed)
        self.network.reset()

    def prepare(self, front, wrist, state, prompt):
        torch = self.torch

        def chw(image):
            rgb = self.image.frombytes("RGB", (image.shape[1], image.shape[0]), image.data)
            resized = rgb.resize((224, 224), self.image.Resampling.LANCZOS)
            return torch.from_numpy(self.np.array(resized)).permute(2, 0, 1)

        obs = {
            "image": {"base_0_rgb": chw(front), "left_wrist_0_rgb": chw(wrist)},
            "state": torch.tensor(
                quantile_transform(state, self.state_bounds), dtype=torch.float32
            ),
            "prompt": [prompt],
        }
        state = self.prepare_state(self.spec, obs)
        tokens, lang_mask = self.prepare_language(self.spec, self.processor.tokenizer, obs)
        images, image_mask, _ = self.prepare_images(self.spec, self.processor.image_processor, obs)
        require(image_mask.tolist() == [True, True, False], "Unexpected LingBot camera masks")
        if images.ndim == 4:
            images, image_mask = images.unsqueeze(0), image_mask.unsqueeze(0)
        result = (
            images.to("cuda", dtype=torch.bfloat16),
            image_mask.to("cuda"),
            tokens.unsqueeze(0).to("cuda"),
            lang_mask.unsqueeze(0).to("cuda"),
            state.unsqueeze(0).to("cuda", dtype=torch.bfloat16),
        )
        torch.cuda.synchronize()
        return result

    def sample(self, inputs):
        with self.torch.inference_mode():
            outputs = self.network.model.sample_actions(*inputs, vlm_causal=self.spec.vlm_causal)
        self.torch.cuda.synchronize()
        return outputs

    def actions(self, native):
        require(tuple(native.shape) == (1, 50, 75), "Unexpected raw LingBot action chunk")
        result = native[0].float().cpu().numpy()
        require(bool(self.np.isfinite(result).all()), "Non-finite raw LingBot action chunk")
        actions = libero_lingbot_actions(result, self.action_bounds)
        motion_max = max(abs(value) for row in actions for value in row[:6])
        require(0 < motion_max <= 4, "LingBot returned idle or anomalously large OSC motion")
        return actions
