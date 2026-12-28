from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import yaml

from ..observations import rotate_rgb_180
from ..protocol import Array, Response, numeric, require
from .base import Capabilities, PolicyAdapter

MODEL_FILES = {"pi05": "pi05_openpi.yaml", "lingbot": "lingbot4b_libero.yaml"}


def model_config(repo, key):
    return yaml.safe_load((repo / "configs" / "models" / MODEL_FILES[key]).read_text())


def quantile_bounds(stats, key, dimensions):
    low, high = (stats[key][name][:dimensions] for name in ("q01", "q99"))
    require(
        len(low) == len(high) == dimensions
        and all(numeric(a) and numeric(b) and a <= b for a, b in zip(low, high)),
        f"Invalid {key} quantile statistics",
    )
    return tuple(low), tuple(high)


def quantile_transform(values, bounds, *, inverse=False):
    low, high = bounds
    require(len(values) == len(low), "Unexpected LIBERO quantile input dimension")
    if inverse:
        return tuple((x + 1) / 2 * (b - a + 1e-6) + a for x, a, b in zip(values, low, high))
    return tuple((x - a) / (b - a + 1e-6) * 2 - 1 for x, a, b in zip(values, low, high))


class LiberoModelAdapter(PolicyAdapter):
    """Backend stages operate on one request at a time in an isolated model process."""

    def __init__(self, config, backend, sample_memory):
        self.caps = Capabilities(
            config["model_id"], config["ckpt_rev"], config["dtype"], config["chunk_len"]
        )
        self.backend = backend
        self.sample_memory = sample_memory

    def describe(self):
        return self.caps

    def reset(self, context):
        self.backend.reset(context.seed)

    def sample_native(self, request, inputs):
        return self.backend.sample(inputs)

    def format_actions(self, request, native):
        return self.backend.actions(native), None

    def predict(self, request):
        start = time.monotonic()
        inputs = self.backend.prepare(
            rotate_rgb_180(request.front),
            rotate_rgb_180(request.wrist),
            struct.unpack("<8f", request.state8.data),
            request.instruction,
        )
        ready = time.monotonic()
        native = self.sample_native(request, inputs)
        sampled = time.monotonic()
        actions, rtc_chunk = self.format_actions(request, native)
        horizon = self.caps.chunk_len
        require(
            len(actions) == horizon and all(len(row) == 7 for row in actions),
            f"Expected complete native {horizon}×7 LIBERO action chunk",
        )
        chunk = Array.floats((horizon, 7), (float(value) for row in actions for value in row))
        finish = time.monotonic()
        return Response(
            request.episode_id,
            request.request_id,
            self.caps.model_id,
            self.caps.ckpt_rev,
            self.caps.dtype,
            request.request_seq,
            request.obs_step,
            request.obs_step,
            horizon,
            chunk,
            (sampled - ready) * 1000,
            (ready - start) * 1000,
            (finish - sampled) * 1000,
            rtc_chunk=rtc_chunk,
            device_vram_mb=self.sample_memory(),
        )


def export_config(path, checkpoint):
    """Validate a reviewed author export config before any weights are loaded."""
    data = yaml.safe_load(Path(path).read_text())
    require(isinstance(data, dict), "Expected the resolved lingbotvla_cli.yaml")
    model, train, dataset = (data.get(section) for section in ("model", "train", "data"))
    require(
        all(isinstance(part, dict) for part in (model, train, dataset)), "Missing export sections"
    )
    require(
        "qwen2" in str(model.get("tokenizer_path", "")).lower()
        and model.get("post_training") is True
        and model.get("adanorm_time") is True
        and model.get("old_adanorm") is True
        and all(
            not section.get(name)
            for section in (model, train)
            for name in (
                "llm_drop_attn_list",
                "llm_drop_mlp_list",
                "drop_attn_list",
                "drop_mlp_list",
                "expert_drop_attn_list",
                "expert_drop_mlp_list",
            )
        )
        and all(
            train.get(key) == value
            for key, value in {
                "action_dim": 7,
                "max_action_dim": 75,
                "max_state_dim": 75,
                "chunk_size": 50,
            }.items()
        )
        and dataset.get("data_name") == "libero"
        and dataset.get("norm_type") == "bounds_99_woclip"
        and dataset.get("img_size", 224) == 224,
        "Export config disagrees with the full LingBot LIBERO checkpoint",
    )
    metadata = json.loads((checkpoint / "config.json").read_text())
    require(
        all(
            metadata.get(name) == train[name]
            for name in ("max_action_dim", "max_state_dim", "chunk_size")
        ),
        "Export dimensions disagree with Hugging Face config.json",
    )
    return data
