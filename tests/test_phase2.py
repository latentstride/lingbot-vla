from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import pytest
import yaml

from lingbot_benchmark.config import EvalConfig
from lingbot_benchmark.eval.comparison import comparison, load_run, p95
from lingbot_benchmark.eval.episode import IDENTITY_QUAT
from lingbot_benchmark.eval.storage import digest
from lingbot_benchmark.policies.lingbot import libero_lingbot_actions
from lingbot_benchmark.policies.openpi import OpenPiBackend
from lingbot_benchmark.policies.phase2 import (
    LiberoModelAdapter,
    export_config,
    model_config,
    quantile_bounds,
    quantile_transform,
)
from lingbot_benchmark.protocol import Array, Response, pack, unpack
from lingbot_benchmark.sim.benchmark import benchmark_config, run_benchmark
from lingbot_benchmark.sim.libero import Observation
from lingbot_benchmark.transport import PolicyClient, serve

REPO = Path(__file__).resolve().parents[1]
RGB = Array("u8", (256, 256, 3), bytes((5, 30, 90)) * (256 * 256 - 1) + bytes((50, 100, 200)))
WRIST = Array("u8", RGB.shape, bytes((10, 120, 13)) * (256 * 256 - 1) + bytes((17, 32, 77)))


class FakeBackend:
    def __init__(self, horizon):
        self.horizon = horizon
        self.seeds = []
        self.states = []

    def reset(self, seed):
        self.seeds.append(seed)

    def prepare(self, front, wrist, state, instruction):
        assert front.data[:3] == RGB.data[-3:] and wrist.data[:3] == WRIST.data[-3:]
        assert front.data[-3:] == RGB.data[:3] and wrist.data[-3:] == WRIST.data[:3]
        assert len(state) == 8 and instruction
        self.states.append(state)
        return state

    def sample(self, prepared):
        assert len(prepared) == 8
        return [[0.1] * 6 + [-1.0]] * self.horizon

    def actions(self, native):
        return native


@pytest.mark.parametrize("key,horizon", [("pi05", 10), ("lingbot", 50)])
def test_phase2_adapter_wire(request_message, key, horizon):
    from lingbot_benchmark.policies.base import EpisodeContext

    backend = FakeBackend(horizon)
    policy = LiberoModelAdapter(model_config(REPO, key), backend, lambda: 12345.0)
    request = replace(request_message, front=RGB, wrist=WRIST, state8=Array.floats((8,), range(8)))
    with serve(policy) as port, PolicyClient(port, keep_alive=False) as client:
        assert client.describe().chunk_len == horizon
        client.reset(EpisodeContext(request.episode_id, request.seed))
        response = client.predict(request)
    assert backend.seeds == [7]
    assert backend.states == [tuple(range(8))]
    assert response.action_chunk.shape == (horizon, 7)
    assert response.action_chunk.rows()[-1][6] == -1
    assert response.device_vram_mb == 12345
    assert (
        min(response.inference_time_ms, response.preprocessing_ms, response.postprocessing_ms) >= 0
    )
    assert unpack(pack(response), Response) == response
    assert unpack(pack(replace(response, device_vram_mb=None)), Response).device_vram_mb is None
    backend.actions = lambda _: [[0] * 7] * (horizon - 1)
    with pytest.raises(ValueError, match="complete native"):
        policy.predict(request)


def test_lingbot_quantile_slices_and_gripper():
    stats = {
        "state": {"q01": [-2.0] * 32, "q99": [2.0] * 32},
        "actions": {"q01": [-0.5] * 6 + [-1.0] + [1.0] * 25, "q99": [0.5] * 6 + [1.0] + [1.0] * 25},
    }
    assert quantile_transform([0.0] * 8, quantile_bounds(stats, "state", 8)) == pytest.approx(
        (0.0,) * 8, abs=1e-6
    )
    native = [[1.0] * 6 + [(-1.0 if i % 2 else 1.0)] + [100] * 68 for i in range(50)]
    actions = libero_lingbot_actions(native, quantile_bounds(stats, "actions", 7))
    assert len(actions) == 50 and all(len(row) == 7 for row in actions)
    assert actions[0] == pytest.approx((0.500001,) * 6 + (1,))
    assert actions[1][-1] == -1
    with pytest.raises(ValueError, match="statistics"):
        quantile_bounds(stats, "state", 100)


def test_openpi_passes_full_native_tensor_to_postprocessing():
    backend = OpenPiBackend.__new__(OpenPiBackend)
    native = SimpleNamespace(shape=(10, 32))
    backend.np = SimpleNamespace(asarray=lambda value: value)

    def unnormalize(payload):
        assert payload == {"state": "normalized-state", "actions": native}
        return {"actions": [[0.25] * 6 + [-0.6]] * 10}

    backend.transform_output = unnormalize
    result = backend.actions((["normalized-state"], [native]))
    assert result[-1] == [0.25] * 6 + [-0.6]
    native.shape = (5, 32)
    with pytest.raises(ValueError, match="raw OpenPI action"):
        backend.actions((["normalized-state"], [native]))


def test_export_contract_requires_resolved_baseline(tmp_path):
    path = tmp_path / "lingbotvla_cli.yaml"
    dimensions = {"max_action_dim": 75, "max_state_dim": 75, "chunk_size": 50}
    (tmp_path / "config.json").write_text(json.dumps(dimensions))
    export = {
        "model": {
            "tokenizer_path": "Qwen2.5-VL",
            "post_training": True,
            "adanorm_time": True,
            "old_adanorm": True,
        },
        "train": {"action_dim": 7, **dimensions},
        "data": {"data_name": "libero", "norm_type": "bounds_99_woclip"},
    }
    path.write_text(yaml.safe_dump(export))
    assert export_config(path, tmp_path) == export
    export["model"]["llm_drop_attn_list"] = [1]
    path.write_text(yaml.safe_dump(export))
    with pytest.raises(ValueError, match="full LingBot"):
        export_config(path, tmp_path)


class Plant:
    instruction = "place a bowl"
    warmup_steps = 10
    bddl_digest = digest(b"fixed test task")

    def __init__(self, index):
        self.init_state_digest = digest(bytes([index]))
        self.succeeds = index % 2 == 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def reset(self):
        return Observation(RGB, WRIST, (0.0, 0.0, 0.0), IDENTITY_QUAT, (0.0, 0.0))

    def step(self, action):
        assert len(action) == 7
        return self.reset(), True, self.succeeds


class Memory:
    name, base_mb, peak_mb = "NVIDIA L4", 10000.0, 13000.0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def finish(self):
        pass


class Video:
    def __init__(self):
        self.frames = 0

    def append(self, frame):
        assert frame == RGB
        self.frames += 1

    def encode(self, path):
        assert self.frames == 2
        path.write_bytes(b"placeholder MP4 fixture")
        return digest(path.read_bytes())


def run_fixture(key, root, config, opened, interrupt=False):
    spec = model_config(REPO, key)
    environment = {
        "python": "3.8",
        "system": "Linux",
        "machine": "x86_64",
        "device": "NVIDIA L4",
        "checkpoint": spec["checkpoint"],
        "provenance": spec.get("provenance", "official"),
        "norm_stats_digest": digest(b"test stats"),
    }

    def open_plant(task, init):
        if interrupt and opened:
            raise TimeoutError("fixture budget interruption")
        opened.append((task, init))
        return Plant(init)

    backend = FakeBackend(spec["chunk_len"])
    with serve(LiberoModelAdapter(spec, backend, lambda: 12400.0)) as port:
        with PolicyClient(port, keep_alive=False) as client:
            return run_benchmark(
                client,
                config,
                root,
                environment,
                "test-revision",
                backend_factory=lambda _: SimpleNamespace(open=open_plant),
                memory_factory=Memory,
                video_factory=Video,
                preview_factory=lambda *_: b"test PNG",
            )


def test_matched_summary_and_resume(tmp_path, schema_validator):
    config = benchmark_config(REPO / "configs/eval/spatial_core.yaml", smoke=False, states=3)
    pi, ling = tmp_path / "pi", tmp_path / "ling"
    opened = []
    with pytest.raises(TimeoutError):
        run_fixture("pi05", pi, config, opened, interrupt=True)
    assert opened == [(0, 0)]
    assert len(load_run(pi)[1]) == 1
    opened.clear()
    assert run_fixture("pi05", pi, config, opened)["new"] == 14
    assert (0, 0) not in opened
    assert run_fixture("pi05", pi, config, [])["new"] == 0
    assert run_fixture("lingbot", ling, config, [])["episodes"] == 15
    report = comparison(pi, ling, tmp_path / "report")
    assert json.loads((tmp_path / "report.json").read_text()) == report
    assert "P95" in (tmp_path / "report.md").read_text()
    assert all(model["overall"]["successes"] == 10 for model in report["models"])
    assert all(model["overall"]["mean_steps"] == 1 for model in report["models"])
    for root in (pi, ling):
        _, rows = load_run(root)
        assert len(list((root / "videos").glob("*.mp4"))) == 5
        for row in rows:
            schema_validator("episode").validate(row)
    assert p95(list(range(1, 21))) == 19


def test_colab_model_source_matches_policy_config(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    cache = import_module("phase2_cache")
    for model, (url, revision) in cache.SOURCES.items():
        spec = model_config(REPO, model)
        assert url == spec["source"] + ".git"
        assert revision == spec["code_rev"]


def test_phase2_drive_previous_name_requires_verified_asset(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    cache = import_module("phase2_cache")
    body = b"trusted model asset"
    sha256 = hashlib.sha256(body).hexdigest()
    entry = {
        "path": "weights/params/blob",
        "bytes": len(body),
        "method": "sha256",
        "checksum": sha256,
    }
    marker = tmp_path / "verified.json"
    cache.stamp(
        marker,
        {
            "manifest_sha256": "pinned",
            "files": {entry["path"]: {"bytes": len(body), "sha256": sha256}},
        },
    )
    monkeypatch.setattr(cache, "asset_paths", lambda *_: ([entry], "pinned", marker))
    runtime = tmp_path / "runtime"
    monkeypatch.setattr(cache, "runtime_root", lambda _: runtime)
    path = cache.asset_destination(tmp_path, "pi05", entry)
    path.parent.mkdir(parents=True)
    previous = path.with_suffix(".partial")
    previous.write_bytes(body)
    deadline = monotonic() + 5

    cache.cache_assets(REPO, tmp_path, "pi05", deadline)
    cache.restore_assets(REPO, tmp_path, "pi05", deadline)
    assert (runtime / entry["path"]).read_bytes() == body
    previous.write_bytes(b"x" * len(body))
    with pytest.raises(ValueError, match="integrity"):
        cache.restore_assets(REPO, tmp_path, "pi05", deadline)
    with pytest.raises(ValueError, match="checksum"):
        cache.cache_assets(REPO, tmp_path, "pi05", deadline)


def test_phase2_budget_and_integrity_guards(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    budget = import_module("phase2_budget")
    cache = import_module("phase2_cache")
    smoke = {
        "sim_restore_seconds": 20,
        "models": {
            key: {"load_seconds": 30, "restore_seconds": 40, "full_episode_upper_seconds": 100}
            for key in budget.MODELS
        },
    }
    assert budget.choose_states(smoke, 7000, {})[0] == 5
    assert budget.choose_states(smoke, 5000, {})[0] == 3
    assert budget.choose_states(smoke, 5000, {"pi05": 15}, existing=5)[0] == 5
    with pytest.raises(ValueError, match="fixed matched"):
        budget.choose_states(smoke, 5000, {}, existing=5)
    previous, rate, seconds = budget.reserve(
        {"rate_cu_per_hour": 2.73, "phase2_meter_used_cu": 2, "max_minutes": 999}, 4
    )
    assert previous == 4 and budget.cu(seconds, rate) == pytest.approx(11)
    _, rate, seconds = budget.reserve(
        {"rate_cu_per_hour": 2.73, "phase2_meter_used_cu": 0.5, "max_minutes": 999},
        1,
        stage="smoke",
    )
    assert budget.cu(seconds, rate) == pytest.approx(2)
    blob = tmp_path / "asset.bin"
    blob.write_bytes(b"some trusted weights")
    import time

    deadline = time.monotonic() + 5
    approved = {
        "bytes": blob.stat().st_size,
        "method": "sha256",
        "checksum": hashlib.sha256(blob.read_bytes()).hexdigest(),
    }
    metadata = cache.verify_asset(blob, approved, deadline)
    target = tmp_path / "cached.bin"
    cache.copy_verified(blob, target, metadata, deadline)
    assert target.read_bytes() == blob.read_bytes()
    blob.write_bytes(b"changed weights only")
    with pytest.raises(ValueError, match="integrity"):
        cache.copy_verified(blob, target, metadata, deadline)


def test_smoke_gate_models_short_run_and_vram(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    budget = import_module("phase2_budget")
    smoke = {
        "status": "smoke_only",
        "task_id": 0,
        "warmup_steps": 10,
        "max_steps": 220,
        "success": False,
        "steps": 30,
        "video_relpath": "videos/sample.mp4",
        "infer_ms_list": [800.0, 900.0],
        "device_vram_mb_list": [19000.0, 19100.0],
        "episode_wall_ms": 10000.0,
        "peak_vram_mb": 20000.0,
    }
    rows = [dict(smoke, init_state_index=index) for index in (0, 1)]
    estimate = budget.smoke_model_estimate(rows, 35, 55, 20100)
    assert estimate["cold_first_inference_ms"] == 800
    assert estimate["hot_p95_inference_ms"] == 900
    assert estimate["peak_vram_mb"] == 20100
    assert estimate["full_episode_upper_seconds"] == pytest.approx(10 / 30 * 220 + 15)
    with pytest.raises(ValueError, match="24,000 MB"):
        budget.smoke_model_estimate(rows, 35, 55, 24000)
    with pytest.raises(ValueError, match="both hardware smoke episodes"):
        budget.smoke_model_estimate(rows[:1], 35, 55, 20100)


def test_phase2_smoke_preserves_phase1_and_runs_full_horizon(monkeypatch):
    config = benchmark_config(REPO / "configs/eval/spatial_phase2_smoke.yaml", smoke=True)
    assert (config.task_ids, config.init_states, config.max_steps, config.replan_steps) == (
        (0,),
        (0, 1),
        220,
        5,
    )
    assert EvalConfig.load(REPO / "configs/eval/spatial_smoke.yaml").max_steps == 30
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    synthesize = import_module("phase2_lingbot_export")
    source = b"class Arguments:\n    chunk_size: int = field(default=50)\n    align: dict = field(default_factory=dict)\n"
    assert synthesize.literal_defaults(source, "Arguments", ("chunk_size", "align")) == {
        "chunk_size": 50,
        "align": {},
    }


def test_phase2_notebook_is_unexecuted_and_approvals_are_off():
    notebook = json.loads((REPO / "notebooks/02_phase2_benchmark.ipynb").read_text())
    codes = {cell["id"]: cell for cell in notebook["cells"] if cell["cell_type"] == "code"}
    assert set(codes) == {"setup", "cpu", "smoke", "formal"}
    for name, cell in codes.items():
        assert cell["execution_count"] is None and not cell["outputs"]
        source = "".join(cell["source"])
        compile(source, name, "exec")
        if name != "setup":
            assert f"{name.upper()}_APPROVED = False" in source
