# LingBot-VLA Benchmark

Phase 0 supplies the CPU-only benchmark harness, protocol and test suite.

```sh
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked lingbot-bench mock --output "$(mktemp -d)"
uv run --locked python scripts/check_staged.py
```

The Mock command runs two synthetic episodes through loopback HTTP. It writes
`episodes.jsonl`, per-episode resumable records, and `summary.md` under the output directory.
Pass `--config configs/eval/spatial_smoke.yaml` to override the packaged smoke defaults.

The shared package targets Python 3.8–3.12. Local development uses Python 3.12.
See [protocol](docs/protocol.md), [benchmark design](docs/benchmark.md) and
[upstream sources](docs/upstream_lock.md).

The [Phase 1 smoke](docs/phase1.md) adds the LIBERO EGL runner and the
[Colab launch notebook](notebooks/01_phase1_libero_smoke.ipynb). Prepare its dependency cache
on CPU before an approved L4 session.

The [Phase 2 launch plan](docs/phase2-launch-request.md) compares OpenPI `pi05_libero`
with a community LIBERO post-training checkpoint of the official
`robbyant/lingbot-vla-4b` base. This project's approval covers personal noncommercial
research and portfolio evaluation. Model weights stay in the private project Drive cache.

- OpenPI code is pinned at `215abfb217dbac7d5f1273282331b9b1866c0479` under Apache-2.0.
  The released `pi05_libero` checkpoint uses a generation-pinned GCS inventory, with
  Gemma terms documented by OpenPI. [OpenPI source](https://github.com/Physical-Intelligence/openpi) · [Gemma terms](https://github.com/Physical-Intelligence/openpi/blob/main/LICENSE_GEMMA.txt)
- The LingBot community checkpoint is pinned at `8ca0504246acacd250ed5dcf1f6bab407505e6d2`.
  The official LingBot base uses Apache-2.0. The community release lists no separate weight
  license. The Qwen2.5-VL processor at `66285546d2b821cf421d4f5eb2576359d3770cd3` is
  subject to the Qwen Research License. [LingBot base](https://huggingface.co/robbyant/lingbot-vla-4b#license-agreement) · [Community weights](https://huggingface.co/s1ghhh/VLADrop_LingbotVLA_LIBERO_Baseline/tree/8ca0504246acacd250ed5dcf1f6bab407505e6d2) · [Qwen terms](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/LICENSE)

Phase 4 evaluates three controllers on `pi05_libero` using simulated inference delays. The local
mock exercises all 12 settings and writes a comparison video. It requires FFmpeg with libx264 and
drawtext, FFprobe, and a system font. [Launch request](docs/phase4-launch-request.md)

```sh
uv run --locked python -m lingbot_benchmark.phase4_cli mock --output "$(mktemp -d)"
```
