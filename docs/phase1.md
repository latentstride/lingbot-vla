# Phase 1 · LIBERO Spatial smoke

The CPU cell prepares a standalone Linux Python 3.8 runtime, installs and checks the hashed simulator
dependency lock, and caches the runtime and pinned LIBERO assets in the project's Drive folder.
The archive includes CPU-only PyTorch for official initial-state tensors. The GPU cell restores
and verifies the cache without installing packages. The Colab launcher selects the NVIDIA EGL
driver for the simulator process. The smoke checks the OpenGL vendor and records the renderer in
the run manifest. CPU cache preparation and the approved L4 run are separate notebook cells.

The approved cell runs task 0, initial-state indices 0 and 1, with ten settling steps and no more
than thirty random-policy actions per episode. The policy uses a seeded CPU RNG and the protocol
returns complete chunks. The runner uses the official predicate to distinguish goal, environment
termination and smoke limit. The smoke is an environment and artifact check. The paired video
output uses the fixed main camera, rotated 180° for upright 20 fps H.264 playback. The two
protocol cameras remain unmodified raw RGB. Checks cover all source frames, stream metadata,
frame count and the decoded first frame against the upright reference. Each MP4 has a decoded
first-frame PNG for inspection. Thirty actions produce 31 frames including the initial view.

Project paths relative to MyDrive:

- `lingbot-vla-benchmark/cache/wheelhouse/phase1-linux-x86_64-<key>/runtime.tar.gz`
  and `runtime.json` hold the verified, versioned environment cache.
- `lingbot-vla-benchmark/runs/phase1-libero-spatial-smoke-v1/` holds
  `manifest.json`, `episodes.jsonl`, `smoke_timing.json`, `session_budget.json`,
  `videos/<episode-id>.mp4`, `videos/<episode-id>.png` and resumable episode shard markers. The videos live beside their
  JSONL records so the store can validate them through a relative path on resume.

Reserve 15 minutes for the first smoke. Plan 3 minutes for attaching, mounting and disconnecting,
7 minutes for copying and verifying the cached environment, 3 minutes for EGL and the two
episodes, 1 minute for encoding and syncing, and 1 minute for contingency. With a confirmed
Colab rate of R CU/hour, the planned estimate is 0.25 × R CU. A hypothetical R=6 costs 1.50 CU
at the plan and 2.00 CU at the 20-minute ceiling. The runtime cap is the smaller of 20 minutes
and 60 × remaining CU / R, including a 3-minute attachment and teardown reserve. Admission
requires at least 15 minutes of available time under that cap. CPU cache preparation is outside
the L4 plan. No live Colab rate or GPU timing is assumed. On the approved L4 run, the notebook
records elapsed time and rate-based CU including a reserve estimate, then releases the runtime.
Actual billed CU is reconciled against the account meter.

The dependency pins follow the OpenPI sample for robosuite and MuJoCo. The current candidate
uses a CPU Torch wheel. The Linux x86_64 / CPython 3.8 lock was resolved locally. Colab CPU installation and real
EGL/MP4 smoke are acceptance gates.
[OpenPI example requirements](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/requirements.txt)
[Colab resource limits](https://research.google.com/colaboratory/faq.html#resource-limits)
