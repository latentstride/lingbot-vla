# Benchmark and storage

The frozen manifests use LIBERO-Spatial task order 0 and seed 7. Smoke uses task 0 with two official
initial-state indices (0 and 1) and 30 controlled steps at most. Core uses tasks 0, 2, 4, 6 and 8
with indices 0 through 4 (25 episodes per model). The budget guard can reduce core to indices
0 through 2 (15 episodes per model) while preserving all five tasks. Realtime evaluates those same
five tasks with indices 0 through 2 per cell, across three schedulers and four delays (180 episodes).
Task prompts, reset assets and authoritative success predicates belong to the pinned LIBERO suite.
The future simulator settles with ten zero-arm, open-gripper steps, then scores up to 220
policy steps at 20 Hz. It records the first positive official predicate as success, distinguishes
terminal failures and timeouts, and excludes smoke and infrastructure errors from scored rollouts.
Mock uses a synthetic plant, skips simulator settling and emits smoke-only records.

Episode JSONL includes policy and checkpoint identity, environment/config provenance, inference
timing, per-step actions and TCP positions with simulated and wall time. `steps=S` requires S
executed actions and S+1 poses including the initial observation. TCP translational jerk is the
RMS of the third finite difference at fixed simulation time, in m/s³. Short traces have null jerk
and a zero stencil count. GPU fields are null for Phase 0. Phase 1+ records hardware and the
sampled peak device memory, including a source label and baseline. Phase 4 reports missed deadlines
and holds alongside wall time and jerk.

A run uses one writer. The run manifest binds config, model and environment. Episode IDs include
task, initial state, seed, mode and delay. The store verifies each shard and any supplied video,
then publishes its completion marker. A corrupt or missing shard is recomputed and an aggregate
can be reconstructed from the verified shard set. The CPU output initializes only an empty
directory or a directory with a matching run manifest. Future Drive publishing verifies files on
read-back before publishing completion. The frame writer and GPU run logic arrive in later phases.

The setup notebook initializes `MyDrive/lingbot-vla-benchmark` in a CPU session. It prompts for
Drive authorization and refuses an existing nonempty unmarked directory. Weight, processor, wheel
and compile caches are separated by revisions or compatible runtime identities. Datasets,
checkpoints, run logs, videos and reports use independent subdirectories. Install venvs and stage
validated archive contents on VM local disk. The simulator, OpenPI and LingBot each get their own
Linux Python environment. Simulator EGL and heavy dependencies remain Phase 1+ smoke gates.

Phase 0 through Phase 5 CU caps are 0, 3, 15, 35, 20 and 0, with a total ceiling of 100.
Before each formal GPU job, plan a billed 1–2 episode × 5–10 step smoke in the target runtime.
Post-training additionally needs a 10 optimizer-step check. Estimate warm episode time using
observed warm inference, simulated steps, rendering and I/O. Add setup, compilation, checkpoint
cost, and budget margin. Multiply rented time by the current confirmed device rate. The estimator
reports unknown CU when a nonzero session lacks a rate. Pass the projected incremental costs and
already spent CU to the budget guard. It admits the complete paired set, the configured minimal
paired set, or fails. Each phase cap includes its smoke.
