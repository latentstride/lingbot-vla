# Phase 4 · 模拟时钟下的实时控制评测

Stage 4.1 使用小样本 smoke 验证三种控制器。Stage 4.2 根据 smoke 回执运行完整配对矩阵。两阶段在 Notebook 中默认关闭。[Phase 4 Notebook](../notebooks/04_phase4_rtc.ipynb)

## 模型与评测矩阵

使用 Phase 2 已验证的 OpenPI `pi05_libero` 官方 checkpoint、JAX BF16、原生 `H=10` 和 32D 归一化模型动作。环境接收 postprocess 后的 7D LIBERO OSC 增量。Phase 2 L4 热推理均值为 **191.09 ms**，本轮分别测量普通与 RTC 采样开销。固定 OpenPI 代码修订 `215abfb217dbac7d5f1273282331b9b1866c0479`，权重及归一化统计沿用 Phase 2 核验缓存。[Phase 2 评测设计](phase2-launch-request.md)

采用 `configs/eval/spatial_realtime.yaml`。正式评测每格包含任务 `[0,2,4,6,8]` 与官方初始态索引 `[0,1,2]` 的全部 15 对，共 `3 × 4 × 15 = 180` 条。Smoke 每格只用 task 0、init 0，共 12 条。两阶段均使用 seed 7、相同的任务与初始态派生策略种子、10 步预热、20 Hz 推进、220 步评分上限和官方 `env.check_success()`。成功或环境终止时立即结束。[冻结配置](../configs/eval/spatial_realtime.yaml)

## 三模式对齐与 300 ms 边界

每个模式采用同一模拟时钟。请求使用第 `k` 步观测，回复固定在第 `k+d` 步执行动作前交付。每步 50 ms，四档延迟分别为 `d=0/2/4/6`。若真实推理在交付点仍未完成，客户端在该边界等待 HTTP 工作线程。真实采样、传输与挂起计入墙钟指标，交付索引始终固定。

| 延迟 | `d` | Sync 触发间隔 `s` | Sync 到达后执行 | TE / RTC 触发间隔 `s` | TE / RTC 可用 `H-d` | RTC 硬引导 | RTC 软引导 | TE / RTC 稳态缺口 |
| ---: | ---: | ---: | --- | ---: | ---: | --- | --- | ---: |
| 0 ms | 0 | 5 | 从第 0 行起执行 5 行 | 5 | 10 | 空 | `[0,5)` | 0 |
| 100 ms | 2 | 7 | 从第 0 行起执行 5 行 | 5 | 8 | `[0,2)` | `[2,5)` | 0 |
| 200 ms | 4 | 9 | 从第 0 行起执行 5 行 | 5 | 6 | `[0,4)` | `[4,5)` | 0 |
| 300 ms | 6 | 11 | 从第 0 行起执行 5 行 | 6 | 4 | `[0,4)` | 空 | 每轮 2 步 |

Sync 每次停住等待，在交付时重新锚定完整 10 行，从前五行执行，再请求下一 chunk。`H-d` 是异步两组以观测为锚点时到达后尚有效的后缀。TE 对同一绝对目标步的候选按观测年龄指数加权，夹爪按加权符号投票。RTC 切出上一原生 chunk 的重叠部分，按论文 VJP 和指数掩码在速度场到 Euler 更新之间引导。硬区长度取 `min(d,H-s)`，尾部 mask 为零，过期历史拒绝。时间系数上限 5，逐样本 VJP L2 裁剪上限 10。零引导直接调用标准采样。[评测协议](protocol.md) · [RTC 论文](https://arxiv.org/html/2506.07339v2)

300 ms 时两异步组只能连续执行 4 步。前一 chunk 在第 6–9 步覆盖动作，后一 chunk 第 6 步触发、第 12 步才交付，故第 10、11 步耗尽，之后按同样节奏重复。RTC 只引导仍存在的四个旧行，软引导区为空。三组统一在无可用动作时令六轴增量归零，并保持上一夹爪命令。所有 hold 都占用评分步。异步首个回复到达后的缺口每步记一次 missed deadline。各模式沿用同一终止规则。

## 两级放行与 CU 申报

两阶段都申请一张 L4，按 **2.73 CU/小时** 计算。每段时长含 120 s 接入与 180 s 写盘释放预留。复核时以 Colab 费率、余额、Phase 4 已付 CU 和已有会话预留共同约束后续可用时长。

| 阶段 | 租用时长上限 | CU 申报 | 覆盖范围 |
| --- | ---: | ---: | --- |
| Stage 4.1 L4 Smoke | 3,240 s（54 分钟） | 2.457 CU | 12 条 Smoke、缓存恢复与加载、真实 checkpoint 等价性和正引导检查、300 ms 三路预览及外推回执 |
| Stage 4.2 正式评测 | 23,040 s（384 分钟） | 17.472 CU | 独立 180 条全矩阵、episode 续跑、三段三路视频、Markdown 与 JSON 报告 |
| **合计** | **26,280 s（438 分钟）** | **19.929 CU** | 距 20.0 CU 上限余 0.071 CU。Smoke 距 2.5 CU 上限余 0.043 CU |

Stage 4.1 暂按缓存恢复 15 分钟、strict load 和两条 JIT 路径预热 12 分钟、12 条评测 15 分钟、聚合与预览 7 分钟、接入与释放 5 分钟分配。启动时对同一观测、相同 PRNG key 的原生 `1×10×32` 输出做逐字节等价校验，再检查正引导输出有限且发生变化。Smoke 记录每条墙钟时间、采样均值及 P95、启动和 episode 峰值显存，并确认闭环至少交付一条带 RTC 前缀的结果。峰值显存闸门为 24,000 MB。正式评测前核验 smoke 回执的 SHA-256、预览和租用消耗。

对格子 `c`，`E_c` 为 Smoke 实测的完整 episode 管线秒数，含初始化、推理、物理步与该格的源视频编码。`n_c` 为该条实走步数。正式评测以 `U_c = 220 × E_c / n_c` 外推一条满步数 episode。`T_setup` 为实测的模拟器恢复、模型缓存恢复与 strict load/JIT 之和。`T_report` 取 `max(180 s, 3 × Smoke 后处理秒数, Smoke 矩阵总耗时 − ΣE_c)`。正式总租用秒数为 `ceil(300 + 1.25 × (T_setup + Σ(15 × U_c) + T_report))`，再按 `秒数 × 2.73 / 3600` 换算 CU。续跑时按校验后的各格剩余数替换 15。初次启动和续跑都要求估算能覆盖固定矩阵并通过当前预算闸门。

参考算例中，若 12 格的 `U_c` 均值为 90 s，`T_setup=1,200 s`、`T_report=180 s`，则正式预计 `22,275 s`（6 小时 11 分 15 秒），即 **16.891875 CU**。此处为算例，正式核准使用 Smoke 写出的实测外推。正式会话遇到截止线时，已校验落盘的 episode 可在同版本重新放行后续跑。

## 产物与本地证据

下列路径均相对于项目 Drive 的 `MyDrive/lingbot-vla-benchmark/`。

| 用途 | 路径 |
| --- | --- |
| Phase 1 模拟器环境 | `cache/wheelhouse/phase1-linux-x86_64-f524537db8ac8cff/{runtime.tar.gz,runtime.json}`。复用归档中的模拟器 `venv` 和 LIBERO 源码 |
| Phase 2 模型环境 | `cache/wheelhouse/phase2/pi05-215abfb/{runtime.tar.gz,runtime.json}`。复用 `.venv-pi05` 和已锁定的 OpenPI 源码 |
| π0.5 权重、统计与 tokenizer | `cache/weights/phase2/pi05/` 内的 16 个 checkpoint 对象及 `verified.json`，以及 `cache/processors/phase2/pi05/big_vision/paligemma_tokenizer.model`。从 Drive 校验恢复 |
| Smoke 评测与审批回执 | `runs/phase4-libero-spatial-smoke-v1/{manifest.json,episodes.jsonl,timing.json,smoke_gate.json}`、`reports/phase4-rtc-smoke.md` 与 `.json` |
| Smoke 预览 | `runs/phase4-libero-spatial-smoke-v1/comparisons/task-0-init-0-delay-300ms.mp4` |
| 正式 episode 与视频 | `runs/phase4-libero-spatial-realtime-v1/{manifest.json,episodes.jsonl,timing.json,episodes/,videos/,comparisons/,comparisons.json}` |
| 正式指标报告 | `reports/phase4-rtc.md` 与 `reports/phase4-rtc.json` |
| 预算与运行日志 | `manifests/phase4-sessions/`、`manifests/phase4-formal-plan.json`、`reports/phase4-logs/` |

每条 JSONL 记录包含 TCP 米制坐标、执行动作、hold 和 missed-deadline 标记、有效观测年龄、TCP 平移 Jerk RMS 和六轴 OSC 增量变化 RMS。汇总输出每格成功率、成功条目平均完成步数、全体平均步数和含等待的模拟总时长，附真实采样时间与峰值显存。正式视频从 init 0 的 200/300 ms 同初始态候选中，按成功差异、步数差、hold 差和 Jerk 差优先选择三个任务。三路按 Sync Chunk、Async TE、RTC Guided 排列，正立 H.264、20 fps，叠加模式、延迟、当前步号及实时成功状态，短路在其结束步定格。

本地可用 `python -m lingbot_benchmark.phase4_cli mock --output "$TMPDIR/phase4-local-run"` 跑通 12 格和 300 ms 三路合成。该命令使用本机 loopback、CPU Mock、FFmpeg、FFprobe 与系统字体。本地 Python 3.8 和 3.12 各通过 67 项测试，CPU Mock 全量 180 条生成了三段通过校验的对比视频。固定 OpenPI 源码的小型 Pi0 在 CPU 上验证了零引导逐字节等价和正引导有限输出。真实 checkpoint 等价性、L4 延迟和显存留待获批 Smoke 实测。
