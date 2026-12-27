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
