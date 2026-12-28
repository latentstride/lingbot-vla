from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import sleep

import pytest

from lingbot_benchmark.eval.episode import MockPlant
from lingbot_benchmark.eval.realtime import run_realtime_episode
from lingbot_benchmark.eval.storage import digest, identity
from lingbot_benchmark.phase4_cli import main
from lingbot_benchmark.policies.mock import MockPolicy
from lingbot_benchmark.protocol import DELAYS, MODES
from lingbot_benchmark.sim.realtime import realtime_config, remaining_cells
from lingbot_benchmark.sim.realtime_video import COMPARISON_SHAPE, HEADER
from lingbot_benchmark.sim.video import probe_video
from lingbot_benchmark.transport import PolicyClient, serve

CONFIG = Path(__file__).resolve().parents[1] / "configs/eval/spatial_realtime.yaml"


class FixedStepsPlant(MockPlant):
    def step(self, action):
        observation, _, _ = super().step(action)
        return observation, False, False


class SlowPolicy(MockPolicy):
    def predict(self, request):
        sleep(0.01)
        return super().predict(request)


@pytest.mark.parametrize("mode,delay", product(MODES, DELAYS))
def test_integer_tick_delivery_holds_and_age_under_wall_delay(mode, delay, schema_validator):
    config = replace(realtime_config(CONFIG, smoke=True), max_steps=25)
    manifest = {
        "run_id": identity("test"),
        "config_digest": identity(vars(config)),
        "git_commit": "test",
        "env_manifest_digest": identity({}),
        "model_id": "mock",
        "ckpt_rev": "builtin-v1",
    }
    with serve(SlowPolicy()) as port, PolicyClient(port, keep_alive=False) as client:
        row = run_realtime_episode(
            client, client.describe(), config, manifest, 0, 0, mode, delay, FixedStepsPlant(0)
        )
    schema_validator("episode").validate(row)
    d = delay // 50
    s = 5 + d if mode == "sync_chunk" else max(5, d)
    assert (
        row["delay_steps"],
        row["trigger_interval_steps"],
        row["usable_async_suffix_steps"],
    ) == (d, s, 10 - d)
    assert row["steps"] == 25 and row["sim_time_s"] == 25 / 20
    assert not row["success"] and row["termination_reason"] == "timeout"
    holds = row["trajectory"]["fallback_mask"]
    misses = row["trajectory"]["missed_deadline_mask"]
    ages = row["trajectory"]["observation_age_ms"]
    expected_gaps = [step >= 6 and step % 6 >= 4 for step in range(25)]
    if mode == "sync_chunk":
        assert holds == [step % s < d for step in range(25)]
        assert not any(misses)
    elif d == 6:
        assert misses == expected_gaps
        assert holds == [step < d or gap for step, gap in enumerate(expected_gaps)]
    else:
        assert sum(holds) == d and not any(misses)
    assert row["hold_steps"] == sum(holds) and row["missed_deadlines"] == sum(misses)
    assert all((age is None) == held for age, held in zip(ages, holds))
    assert ages[d] == delay
    if mode == "async_te" and d < 5:
        assert ages[s + d] == pytest.approx(delay + 250 / (1 + math.exp(0.5)))
    if mode == "rtc_guided":
        assert row["inference_requests"][1]["prefix_horizon"] == min(d, 10 - s)
        assert row["inference_requests"][1]["actual_prefix_steps"] == min(d, 10 - s)
    for req in row["inference_requests"]:
        assert req["obs_step"] == req["request_seq"] * s
        expected_step = req["obs_step"] + d
        if expected_step < 25:
            assert req["received_step"] == req["applied_step"] == expected_step
            assert req["injected_delay_actual_ms"] == delay
        else:
            assert req["dropped_reason"] == "episode_ended_before_delivery"
            assert req["applied_step"] is None
    assert all(sample >= 10 for sample in row["rtt_ms_list"])


@pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in ("ffmpeg", "ffprobe", "fc-match")),
    reason="Requires FFmpeg with libx264/drawtext and a system font",
)
def test_mock_matrix_video_and_verified_resume(tmp_path, capsys, schema_validator):
    args = ["mock", "--output", str(tmp_path)]
    main(args)
    assert json.loads(capsys.readouterr().out)["new"] == 12
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    schema_validator("run_manifest").validate(manifest)
    records = [json.loads(line) for line in (tmp_path / "episodes.jsonl").read_text().splitlines()]
    target = [row for row in records if row["delay_ms"] == 300]
    assert {row["mode"] for row in target} == set(MODES)
    assert len({row["init_state_digest"] for row in records}) == 1
    for row in records:
        schema_validator("episode").validate(row)
    frames = 1 + max(row["steps"] for row in target)
    (video,) = json.loads((tmp_path / "comparisons.json").read_text())
    assert (video["task_id"], video["init_state_index"], video["delay_ms"]) == (0, 0, 300)
    path = tmp_path / video["path"]
    assert probe_video(path, frames, shape=COMPARISON_SHAPE) == video["sha256"]
    actual = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(path),
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        check=True,
        capture_output=True,
        timeout=20,
    ).stdout
    height, width, channels = COMPARISON_SHAPE
    stride = width * height * channels
    assert len(actual) == stride * frames

    def pixel(frame, x, y):
        index = frame * stride + (width * y + x) * channels
        return tuple(actual[index : index + channels])

    for panel in range(3):
        start = panel * 256
        assert pixel(0, start + 130, HEADER + 20)[1] > pixel(0, start + 130, HEADER + 20)[2]
        assert pixel(0, start + 130, HEADER + 220)[2] > pixel(0, start + 130, HEADER + 220)[1]
        initial = [pixel(0, x, y) for x in range(start, start + 256) for y in range(HEADER)]
        terminal = [
            pixel(frames - 1, x, y) for x in range(start, start + 256) for y in range(HEADER)
        ]
        assert any(min(rgb) > 200 for rgb in initial)
        assert any(g > 160 and g > r + 20 for r, g, _ in terminal)
    report = json.loads((tmp_path / "phase4-rtc.json").read_text())
    cell = next(
        row for row in report["cells"] if (row["mode"], row["delay_ms"]) == ("async_te", 300)
    )
    assert cell["success_rate"] == 1 and cell["total_missed_deadlines"] == 2
    before = digest((tmp_path / "episodes.jsonl").read_bytes())
    main(args)
    assert json.loads(capsys.readouterr().out)["new"] == 0
    assert digest((tmp_path / "episodes.jsonl").read_bytes()) == before
    episode_id = target[0]["episode_id"]
    (tmp_path / "episodes" / episode_id[:2] / episode_id / "complete.json").unlink()
    remaining = remaining_cells(
        tmp_path, realtime_config(CONFIG, smoke=True), manifest["git_commit"], manifest["ckpt_rev"]
    )
    assert sum(remaining.values()) == remaining[f"{target[0]['mode']}:300"] == 1
    main(args)
    assert json.loads(capsys.readouterr().out)["new"] == 1
