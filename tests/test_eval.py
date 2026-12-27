from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from lingbot_benchmark.cli import main
from lingbot_benchmark.config import EvalConfig
from lingbot_benchmark.eval.budget import estimate_cu, select_initial_states
from lingbot_benchmark.eval.metrics import jerk_rms
from lingbot_benchmark.eval.storage import EpisodeStore

REPO = Path(__file__).resolve().parents[1]


def read_records(root):
    return [json.loads(line) for line in (root / "episodes.jsonl").read_text().splitlines()]


def test_cli_resume_and_corrupt_shard(tmp_path, capsys, schema_validator):
    output = tmp_path / "lingbot—vla with spaces" / "输出"
    argv = [
        "mock",
        "--output",
        str(output),
        "--config",
        str(REPO / "configs" / "eval" / "spatial_smoke.yaml"),
    ]
    assert main(argv) == 0
    assert "2 new, 0 resumed" in capsys.readouterr().out
    records = read_records(output)
    assert {row["init_state_index"] for row in records} == {0, 1}
    for record in records:
        schema_validator("episode").validate(record)
        assert 5 <= record["steps"] <= 10
        assert record["peak_vram_mb"] is None
        assert len(record["infer_ms_list"]) == 2
        assert len(record["trajectory"]["executed_action"]) == record["steps"]
        assert len(record["trajectory"]["eef_pos_m"]) == record["steps"] + 1
    assert "| 0 | 2 |" in (output / "summary.md").read_text()
    manifest = json.loads((output / "manifest.json").read_bytes())
    schema_validator("run_manifest").validate(manifest)
    assert main(argv) == 0
    assert "0 new, 2 resumed" in capsys.readouterr().out
    assert read_records(output) == records
    broken = records[0]["episode_id"]
    (output / "episodes" / broken[:2] / broken / "episode.jsonl").write_text("corrupt")
    assert main(argv) == 0
    assert "1 new, 1 resumed" in capsys.readouterr().out
    regenerated = read_records(output)
    assert (
        regenerated[0]["trajectory"]["executed_action"]
        == records[0]["trajectory"]["executed_action"]
    )
    assert regenerated[1] == records[1]
    assert len(EpisodeStore(output, manifest).aggregate([broken, broken])) == 1


def test_cubic_physical_jerk_and_short_trace():
    positions = [(2 * (step / 20) ** 3, 3 * (step / 20) ** 2, -step / 20) for step in range(25)]
    jerk, count = jerk_rms(positions, 20)
    assert jerk == pytest.approx(12, abs=1e-9)
    assert count == 22
    assert jerk_rms(positions[:3], 20) == (None, 0)


def test_frozen_configs_and_budget():
    configs = REPO / "configs" / "eval"
    smoke = EvalConfig.load(configs / "spatial_smoke.yaml")
    core = EvalConfig.load(configs / "spatial_core.yaml")
    rt = EvalConfig.load(configs / "spatial_realtime.yaml")
    assert (smoke.task_ids, smoke.init_states) == ((0,), (0, 1))
    assert core.task_ids == rt.task_ids == (0, 2, 4, 6, 8)
    assert len(core.task_ids) * len(core.init_states) == 25
    assert len(rt.task_ids) * len(rt.init_states) * len(rt.delays_ms) * len(rt.modes) == 180
    budget = {"phase": 2, "phase_used": 0, "total_used": 0}
    assert select_initial_states(core, per_episode_cu=0.5, **budget) == (0, 1, 2, 3, 4)
    assert select_initial_states(core, per_episode_cu=0.8, **budget) == (0, 1, 2)
    assert select_initial_states(core, per_episode_cu=0.8, fixed_cu=3, **budget) == (0, 1, 2)
    with pytest.raises(ValueError, match="minimum"):
        select_initial_states(core, per_episode_cu=1.1, **budget)
    with pytest.raises(ValueError, match="minimum"):
        select_initial_states(core, per_episode_cu=0.5, phase=2, phase_used=0, total_used=95)
    with pytest.raises(ValueError, match="confirmed"):
        select_initial_states(core, per_episode_cu=None, **budget)
    assert estimate_cu([(3600, 2)]) == pytest.approx(2.5)
    assert estimate_cu([(10, None)]) is None


def test_shared_python38_syntax():
    for source in (REPO / "src" / "lingbot_benchmark").rglob("*.py"):
        tree = ast.parse(source.read_text(), str(source), feature_version=(3, 8))
        assert any(
            isinstance(node, ast.ImportFrom)
            and node.module == "__future__"
            and any(name.name == "annotations" for name in node.names)
            for node in tree.body
        )
