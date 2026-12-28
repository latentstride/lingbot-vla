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

模型服务各用独立环境，GPU 评测时同一会话只启动一个策略。客户端按固定模拟步交付动作，真实推理时间单独计量。Phase 3 的评测沿用配对官方初始态，各 OOD 条件只改变一类因素。[协议与控制时序](docs/protocol.md) · [Phase 3 扰动及数据划分](https://github.com/latentstride/lingbot-vla/blob/884c6fcef18a157aa39020bd50833a6a052f83eb/docs/phase3-launch-request.md)

<!-- phase5-results:start -->

## 实测结果 · Results

表格和图表由 Drive 日志重算。输入路径与 SHA-256 随聚合结果保存。[可溯源指标 JSON](docs/assets/phase5-metrics.json)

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

| 条件 | π0.5 基线 | 相对 Clean（百分点） | Arm A 微调 | Arm B 微调 |
| --- | ---: | ---: | ---: | ---: |
| clean | 25/25 (100.0%) | +0.0 | TBD (pending A100 Stage 3.1C/3.2) | TBD (pending A100 Stage 3.1C/3.2) |
| pos_shift | 22/25 (88.0%) | -12.0 | TBD (pending A100 Stage 3.1C/3.2) | TBD (pending A100 Stage 3.1C/3.2) |
| lighting_color | 25/25 (100.0%) | +0.0 | TBD (pending A100 Stage 3.1C/3.2) | TBD (pending A100 Stage 3.1C/3.2) |
| distractor | 25/25 (100.0%) | +0.0 | TBD (pending A100 Stage 3.1C/3.2) | TBD (pending A100 Stage 3.1C/3.2) |

基线数据来自 `runs/phase3/baseline_pi05/<condition>/episodes.jsonl`。

![Phase 3 成功率和相对 Clean 掉点](docs/assets/phase3-ood.svg)

**训练与验证损失**　TBD (pending A100 Stage 3.1C/3.2)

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
| Phase 1 | 0.22 | 累计，含诊断 |
| Phase 2 | 3.13 | 累计，正式评测 1.91 |
| Phase 3 | 1.64 | 账本已记，L4 基线 1.59 |
| Phase 4 | 3.05 | Smoke 0.65，正式评测 2.40 |

账面扣减来自 `manifests/budget_ledger.json`。Phase 5 从本机挂载读取日志并生成产物。

<!-- phase5-results:end -->

## 本地复现 · Reproduce

**有已挂载的真实日志。** 安装 [uv](https://docs.astral.sh/uv/) 和 [FFmpeg](https://ffmpeg.org/download.html)，在仓库根目录将 `DRIVE_ROOT` 设为挂载的 `lingbot-vla-benchmark` 项目目录，然后运行同一条生成命令。

```sh
uv run --locked python scripts/generate_phase5_artifacts.py --drive-root "$DRIVE_ROOT"
```

命令读取 Drive 并写入本地 `docs/assets/` 与文档的自动生成段落。加 `--check` 可用同一批源文件逐项复核生成的数值和文档。图表提供 SVG 与 300 dpi PNG，演示 GIF 由校验过的 MP4 转码并循环播放。图内用英文标签，中文说明随报告提供。

Phase 3 的 A100 曲线由两臂 `steps.jsonl` 与已完成的 `stage31_gate.json` 或 `training_formal.json` 触发。微调后对照图还需要两臂的正式 checkpoint 回执与全部配对评测日志。待定状态使用 `TBD (pending A100 Stage 3.1C/3.2)`，即使只完成冒烟也会单独标明。新日志落盘后重跑同一命令会刷新表格、数字和图表。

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

Phase 4 视频测试还需要带 libx264、drawtext 的 FFmpeg、FFprobe 与系统字体。已获批的硬件复现实验可按阶段使用仓库的环境锁、配置和 Notebook。[Phase 1 环境核验](docs/phase1.md) · [Phase 2 复现说明](docs/phase2-launch-request.md) · [Phase 4 复现说明](docs/phase4-launch-request.md)

## 权重与许可 · Weights and terms

- **π0.5** 使用官方 OpenPI JAX `pi05_libero` checkpoint。源码固定在 `215abfb217dbac7d5f1273282331b9b1866c0479`，使用 Apache-2.0，发布随附 Gemma 条款。权重的 GCS generation 和摘要已锁定。[源码与 checkpoint](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) · [Gemma 条款](https://github.com/Physical-Intelligence/openpi/blob/main/LICENSE_GEMMA.txt)
- **LingBot-VLA** 本项目评测的是基于官方 `robbyant/lingbot-vla-4b` 的社区 LIBERO 后训练权重，固定修订为 `8ca0504246acacd250ed5dcf1f6bab407505e6d2`。官方底座标注 Apache-2.0，社区发布页未单列权重许可。所用 Qwen2.5-VL processor 的发布附有 Research License Agreement。[官方底座](https://huggingface.co/robbyant/lingbot-vla-4b#license-agreement) · [社区权重](https://huggingface.co/s1ghhh/VLADrop_LingbotVLA_LIBERO_Baseline/tree/8ca0504246acacd250ed5dcf1f6bab407505e6d2) · [Qwen 条款](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/LICENSE)

项目当前以个人非商业研究与作品集评测为范围。权重、原始轨迹和完整 MP4 保留在私人 Drive，公开仓提供配置、摘要、图表和轻量演示。[固定上游与运行核验](docs/upstream_lock.md)
