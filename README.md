# LingBot-VLA Benchmark

这个项目在 LIBERO-Spatial 闭环里比较视觉–语言–动作（VLA）模型及其控制策略。我们用相同任务和官方初始态测成功率，同时记录真实推理开销、注入延迟下的动作平滑度，以及位置、光照和干扰物变化带来的掉点。

**English abstract.** A reproducible LIBERO-Spatial benchmark with paired initial states, isolated model runtimes, and deterministic latency injection. It measures policy success, GPU inference cost, out-of-distribution robustness, and the control behavior of synchronous chunks, temporal ensembling and RTC. The report generator rebuilds figures and tables from recorded runs.

[实测结果 · Results](#实测结果--results) · [系统架构 · Architecture](#系统架构--architecture) · [本地复现 · Reproduce](#本地复现--reproduce) · [权重与许可 · Weights and terms](#权重与许可--weights-and-terms)

## 系统架构 · Architecture

```mermaid
flowchart LR
    SIM["LIBERO / MuJoCo EGL<br/>Python 3.8"]
    CTRL["Client · fixed simulation clock<br/>Sync Chunk | Async TE | RTC Guided"]
    PROTO["Loopback HTTP / MessagePack<br/>two RGB cameras, state, action chunk"]
    PI["π0.5 / OpenPI JAX<br/>Python 3.11"]
    LB["LingBot-VLA / PyTorch<br/>Python 3.12"]
    DRIVE["Private Drive<br/>verified episode shards and media"]
    REPORT["Local report CLI<br/>figures, tables and GIFs"]

    SIM <-->|"observations and OSC commands"| CTRL
    CTRL <--> PROTO
    PROTO <--> PI
    PROTO <--> LB
    CTRL -->|"rollouts and telemetry"| DRIVE
    DRIVE -->|"mounted log exports"| REPORT
```

模型服务各用独立环境，GPU 评测时同一会话只启动一个策略。客户端按固定模拟步交付动作，真实推理时间单独计量。Phase 3 的评测沿用配对官方初始态，各 OOD 条件只改变一类因素。[协议与控制时序](docs/protocol.md) · [Phase 3 扰动及数据划分](docs/phase3-launch-request.md)

<!-- phase5-results:start -->

## 实测结果 · Results

表格和图表由 Drive 日志重算。输入路径与 SHA-256 随聚合结果保存。[可溯源指标 JSON](docs/assets/phase5-metrics.json)

The measured benchmarks used a single NVIDIA L4 per run. Phase 1 verified the NVIDIA EGL and simulator path. On the matched Phase 2 tasks, π0.5 succeeded on 25/25 (100.0%) and LingBot-VLA on 20/25 (80.0%). Phase 4 measured 149/180 (82.8%) across the three controllers and four delay settings.

### Phase 1 · LIBERO/EGL 连通性

| 初始态 | 稳定步 | 策略步 | 结束原因 | 墙钟耗时（s） | 峰值显存（MB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 10 | 30 | smoke_limit | 13.783 | 575.67 |
| 1 | 10 | 30 | smoke_limit | 3.679 | 575.67 |

随机策略验证控制与渲染链路，使用 `NVIDIA L4/PCIe/SSE2`。数据来自 `runs/phase1-libero-spatial-smoke-v1/episodes.jsonl` 和同目录 `manifest.json`。

### Phase 2 · 双模型配对评测

| 模型 | 精度 | 原生动作块 | 成功率 | 热推理均值 / P95（ms） | 峰值整卡显存（MB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| π0.5 | bfloat16 | 10 | 25/25 (100.0%) | 191.09 / 193.43 | 9,436.14 |
| LingBot-VLA | bfloat16 | 50 | 20/25 (80.0%) | 999.79 / 1033.91 | 9,475.98 |

热推理按模型排除首个冷启动请求，P95 采用最近秩。数据来自 `runs/phase2-libero-spatial-core-v1/{pi05,lingbot}/episodes.jsonl`。

![Phase 2 逐任务成功率、热推理时延和显存](docs/assets/phase2-models.svg)

### Phase 3 · OOD 基线与微调消融

| 条件 / Condition | Base π0.5 | Arm A `vlm_lora` | Arm B `expert_only` |
| --- | ---: | ---: | ---: |
| clean | 25/25 (100.0%) | 24/25 (96.0%) · -4.0 pp | 25/25 (100.0%) · +0.0 pp |
| pos_shift | 22/25 (88.0%) | 19/25 (76.0%) · -12.0 pp | 22/25 (88.0%) · +0.0 pp |
| lighting_color | 25/25 (100.0%) | 25/25 (100.0%) · +0.0 pp | 25/25 (100.0%) · +0.0 pp |
| distractor | 25/25 (100.0%) | 25/25 (100.0%) · +0.0 pp | 25/25 (100.0%) · +0.0 pp |
| Pooled OOD | 72/75 (96.0%) | 69/75 (92.0%) | 72/75 (96.0%) |

300 条评测记录按扰动条件、任务及初始态配对，微调臂的百分点变化均相对底座。Pooled OOD 合并三个扰动条件。Clean 是本次微调的同分布保留检查，官方底座已经过 LIBERO 后训练。

![Phase 3 三种策略的四条件对比及 Clean / Pooled OOD](docs/assets/phase3-ood.svg)

仅用 120 条演示做增量后训练时，冻结 VLM、仅更新动作专家与动作头的 `expert_only` 在未参与微调的任务上与底座取得相同的 Clean 成功率 **100%** 和汇总 OOD 成功率 **96%**。同时开放 rank-16 VLM LoRA 的 `vlm_lora` 固定验证损失略低（0.01291 vs 0.01313），但位置偏移成功率较底座和 Arm B 均低 **12 个百分点**。配对精确 McNemar 检验对底座 / Arm B 的 p 值分别为 **0.25 / 0.375**。该条件只有 25 对，两项比较分别有 3 和 5 对结果不一致，检验力有限。这一结果与小样本后训练中的轻度 VLM 表征漂移相符。实验只测量了损失和闭环表现。

With 120 training demonstrations, freezing the VLM preserved the base policy’s **100% Clean** and **96% pooled OOD** success on tasks held out from this fine-tuning run. Rank-16 VLM LoRA reached a slightly lower fixed validation loss (0.01291 vs 0.01313), while position-shift success fell **12 percentage points** versus both comparators. Exact paired McNemar p-values were **0.25 / 0.375** versus the base and Arm B, respectively. The small number of discordant pairs limits power. The pattern is consistent with mild representation drift. The experiment measured loss and closed-loop success.

两臂各在单卡 **NVIDIA L4 24 GB** （2.73 CU/h）完成 **200** 个优化器步。训练及固定验证取自套件任务 `[1, 3, 5, 7, 9]` 的 120 / 30 条互斥演示。闭环评测使用本次后训练未见的任务 `[0, 2, 4, 6, 8]` 各 5 个官方初始态。固定验证使用一个从演示中留出的训练侧样本。

| 训练臂 / Arm | 可训练参数 / Trainable | 峰值 / Peak (MB) | 热步均值 / P95 (s) | 固定验证损失 / Fixed validation loss |
| --- | ---: | ---: | ---: | ---: |
| Arm A `vlm_lora` | 457,967,648 | 17,448.3 | 0.754 / 0.692 | 0.022605 → 0.012912 (42.9% ↓) |
| Arm B `expert_only` | 430,098,464 | 17,442.0 | 0.662 / 0.652 | 0.022690 → 0.013128 (42.1% ↓) |

![Phase 3 流匹配训练损失与固定验证损失](docs/assets/phase3-loss-curves.svg)

评测与训练分别来自 `runs/phase3/<model>/<condition>/episodes.jsonl` 与 `checkpoints/phase3/<arm>/steps.jsonl`。两者均与正式对比报告校验。

### Phase 4 · 延迟注入与三种控制器

| 控制模式 | 0 ms | 100 ms | 200 ms | 300 ms | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sync Chunk | 15/15 | 14/15 | 10/15 | 6/15 | 45/60 (75.0%) |
| Async TE | 15/15 | 15/15 | 14/15 | 9/15 | 53/60 (88.3%) |
| RTC Guided | 15/15 | 15/15 | 14/15 | 7/15 | 51/60 (85.0%) |

全矩阵成功率 **149/180 (82.8%)**。普通 / RTC 引导采样均值为 **191.47 / 268.59 ms**，峰值显存 **9,494.86 MB**。数据来自 `runs/phase4-libero-spatial-realtime-v1/episodes.jsonl`。

`300 ms` 对应 `d=6`，原生 `H=10` 已低于无间隙刷新所需的 `2d`。完成步数仅对成功轨迹取均值，Hold 和 TCP jerk 使用评测轨迹。

![Phase 4 成功率、TCP jerk、成功完成步数和 Hold](docs/assets/phase4-realtime.svg)

### 同初始态演示 · Matched rollouts

三路从左到右为 Sync Chunk、Async TE、RTC Guided。视频保留模拟时钟，完整 MP4 存在 Drive 的 `comparisons/` 下。

**Task 4 · 200 ms**

![Sync Chunk、Async TE、RTC Guided 三路同态对比](docs/assets/task-4-init-0-delay-200ms.gif)

**Task 2 · 200 ms**

![Sync Chunk、Async TE、RTC Guided 三路同态对比](docs/assets/task-2-init-0-delay-200ms.gif)

### 算力账单 · Compute

| 阶段 | 已入账（CU） | 口径 |
| --- | ---: | ---: |
| Phase 0 / 5 | 0.00 | 本地 CPU 开发与报告 |
| Phase 1 | 0.22 | 累计，含诊断 |
| Phase 2 | 3.13 | 累计，正式评测 1.91 |
| Phase 3 | 9.34 | 含 L4 基线 1.59、正式训练 3.25（含重试）及正式评测 3.46 |
| Phase 4 | 3.05 | Smoke 0.65，正式评测 2.40 |
| 未分摊扣减 / Unattributed | 0.76 | 项目总扣减中未计入各阶段的部分 |
| 项目总扣减 / Total | 16.50 | 含未分摊扣减 |

Phase 0–5 合计 **16.50 CU**，规划上限 **73.00 CU**。

Phases 0–5 used **16.50 CU** against a planned cap of **73.00 CU**.

账面扣减来自 `manifests/budget_ledger.json`。Phase 5 从本机挂载读取日志并生成产物。

<!-- phase5-results:end -->

## 本地复现 · Reproduce

**有已挂载的真实日志。** 安装 [uv](https://docs.astral.sh/uv/) 和 [FFmpeg](https://ffmpeg.org/download.html)，在仓库根目录将 `DRIVE_ROOT` 设为挂载的 `lingbot-vla-benchmark` 项目目录，然后运行同一条生成命令。

```sh
uv run --locked python scripts/generate_phase5_artifacts.py --drive-root "$DRIVE_ROOT"
```

命令读取 Drive 并写入本地 `docs/assets/` 与 README 的实测结果段落。加 `--check` 可复核指标、README 结果以及输入和生成文件的 SHA-256。图表提供 SVG 与 300 dpi PNG，演示 GIF 由校验过的 MP4 转码并循环播放。

Phase 5 使用完整的 Phase 3 正式产物，包括两臂的 `steps.jsonl`、最终 checkpoint 完成回执、全部配对评测日志、`training_formal.json`、`comparison.json` 和算力账本。生成和核验均在本机执行。

Run the same command against the mounted Drive to rebuild the assets and README results locally. Use `--check` to verify the source and asset SHA-256 digests and the generated results.

**仅验证代码与协议。** CPU Mock 使用合成轨迹，可在本地练习实验工作流。

```sh
uv run --locked lingbot-bench mock --output "$(mktemp -d)"
uv run --locked python -m lingbot_benchmark.phase4_cli mock --output "$(mktemp -d)"
uv run --locked --python 3.8 pytest -q
uv run --locked --python 3.12 pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python scripts/check_staged.py --all-tracked
```

Phase 4 视频测试还需要带 libx264、drawtext 的 FFmpeg、FFprobe 与系统字体。已获批的硬件复现实验可按阶段使用仓库的环境锁、配置和 Notebook。[Phase 1 环境核验](docs/phase1.md) · [Phase 2 复现说明](docs/phase2-launch-request.md) · [Phase 3 复现说明](docs/phase3-launch-request.md) · [Phase 4 复现说明](docs/phase4-launch-request.md)

## 权重与许可 · Weights and terms

- **π0.5** 使用官方 OpenPI JAX `pi05_libero` checkpoint。源码固定在 `215abfb217dbac7d5f1273282331b9b1866c0479`，使用 Apache-2.0，发布随附 Gemma 条款。权重的 GCS generation 和摘要已锁定。[源码与 checkpoint](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) · [Gemma 条款](https://github.com/Physical-Intelligence/openpi/blob/main/LICENSE_GEMMA.txt)
- **LingBot-VLA** 本项目评测的是基于官方 `robbyant/lingbot-vla-4b` 的社区 LIBERO 后训练权重，固定修订为 `8ca0504246acacd250ed5dcf1f6bab407505e6d2`。官方底座标注 Apache-2.0，社区发布页未单列权重许可。所用 Qwen2.5-VL processor 的发布附有 Research License Agreement。[官方底座](https://huggingface.co/robbyant/lingbot-vla-4b#license-agreement) · [社区权重](https://huggingface.co/s1ghhh/VLADrop_LingbotVLA_LIBERO_Baseline/tree/8ca0504246acacd250ed5dcf1f6bab407505e6d2) · [Qwen 条款](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/LICENSE)

项目当前以个人非商业研究与作品集评测为范围。权重、原始轨迹和完整 MP4 保留在私人 Drive，公开仓提供配置、摘要、图表和轻量演示。[固定上游与运行核验](docs/upstream_lock.md)
