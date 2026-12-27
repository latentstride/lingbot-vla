# Phase 2 · 双模型配对评测

评测分为 CPU 缓存准备、单卡 L4 双模型 smoke 和正式配对评测。缓存准备和 smoke 合计上限为 3.0 CU。正式评测根据 smoke 回执验证模型加载、显存和时延，并据此估算算力。Notebook 的运行开关默认关闭。

## 权重、修订与许可

| 模型 | 固定来源与修订 | 权重与配置体积 | Processor | 推理精度及原生 chunk |
|---|---|---:|---|---|
| π0.5 | `gs://openpi-assets/checkpoints/pi05_libero`，OpenPI 代码 `215abfb217dbac7d5f127328331b9b1866c0479`，资源清单 SHA-256 `b05062d6ce5445b25c6b069b70b6e6b376edb6f0e59830f2006eee40d487d917` | 12,439,085,481 字节，16 个带 GCS generation 的对象 | PaliGemma tokenizer，generation `1711547605575873`，4,264,023 字节 | BF16 JAX，10×32 原生内部值，返回完整 10×7 |
| LingBot-VLA-4B | 基于官方 4B 基座的社区 LIBERO 后训练权重，`s1ghhh/VLADrop_LingbotVLA_LIBERO_Baseline` 修订 `8ca0504246acacd250ed5dcf1f6bab407505e6d2`，VLADrop 代码 `782d3e567c74fa90492588c1ad49351bde61cb7a` | 16,805,991,932 字节，其中四片 safetensors 共 16,789,930,908 字节 | Qwen2.5-VL-3B-Instruct processor，修订 `66285546d2b821cf421d4f5eb2576359d3770cd3`，11,496,179 字节 | BF16 Torch，50×75 原生内部值，返回完整 50×7 |

权重、配置、processor 合计 **29,260,837,615 字节**，另需缓存两套 CUDA 依赖及可执行环境。CPU 下载时按固定 generation 或 HF 修订验证 CRC32C、MD5、LFS SHA-256 或 Git blob 哈希。Drive 副本另记 SHA-256，L4 恢复时逐文件校验。[OpenPI 公开权重说明](https://github.com/Physical-Intelligence/openpi#pre-trained-checkpoints) · [π0.5 GCS 对象清单](https://storage.googleapis.com/storage/v1/b/openpi-assets/o?prefix=checkpoints%2Fpi05_libero%2F) · [LingBot 社区权重文件](https://huggingface.co/s1ghhh/VLADrop_LingbotVLA_LIBERO_Baseline/tree/8ca0504246acacd250ed5dcf1f6bab407505e6d2)

- OpenPI 仓库使用 Apache-2.0，并随源码提供 Gemma Terms of Use。官方 GCS 的 16 个 checkpoint 对象中未见单独许可文件，申报按 OpenPI 发布说明和随附 Gemma 条款审查。公开仓库只保留固定来源与校验清单。[OpenPI 许可](https://github.com/Physical-Intelligence/openpi/blob/main/LICENSE) · [OpenPI 随附 Gemma 条款](https://github.com/Physical-Intelligence/openpi/blob/main/LICENSE_GEMMA.txt)
- Robbyant 官方基座模型卡列出 Apache-2.0。VLADrop 顶层 MIT 覆盖其新增代码和文档，保留 vendored 代码各自的许可证。固定社区权重发布页未列出权重许可，也未见许可文件，使用前需取得作者授权或核对适用条款。Qwen 固定修订随附 Research License Agreement，许可限定非商业用途。本申报按非商业研究评测审查，缓存留在项目 Drive。[官方基座模型卡](https://huggingface.co/robbyant/lingbot-vla-4b#license-agreement) · [VLADrop 许可范围](https://github.com/s1ghhh/VLADrop/blob/782d3e567c74fa90492588c1ad49351bde61cb7a/README.md#license) · [Qwen 固定修订许可](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/LICENSE)
- LingBot 的 **显式传入方案已核对源码并完成本地测试，发布对应的真实导出 YAML 仍缺失**。上游示例从权重目录上溯读取 `lingbotvla_cli.yaml`，社区发布清单只有 HF `config.json`，仓库中的 baseline 训练模板缺少已展开的 `train.chunk_size` 等字段。启动器接收经核验的配置，校验 SHA-256，再验证完整 50 步、75D 内部维度、7D LIBERO 输出及无剪枝条件。CPU 写出通过凭据后才允许 L4；真实 strict load 与 CUDA 推理留待 smoke。[VLADrop LIBERO 服务入口](https://github.com/s1ghhh/VLADrop/blob/782d3e567c74fa90492588c1ad49351bde61cb7a/models/lingbot-vla/lingbot-vla/deploy/lingbot_libero_policy.py) · [baseline 训练模板](https://github.com/s1ghhh/VLADrop/blob/782d3e567c74fa90492588c1ad49351bde61cb7a/models/lingbot-vla/lingbot-vla/configs/vla/libero_keepall_vlm_baseline_lr5e5.yaml)

## 两级 GPU 闸门与预算

估算使用 Phase 1 记录的标准 CPU 约 0.08 CU/小时和 L4 约 2.73 CU/小时。启动前逐段从 Colab 核实费率、余额和 Phase 2 已入账用量。下列分钟数含连接、Drive 挂载、写入与释放预留，是申报上限。模型推理用时与完整租用时长分开记录。

| 分段 | 分配 | 估算 CU | 覆盖范围 |
|---|---:|---:|---|
| CPU 权重和环境预下载 | 90 分钟 | 0.120 | 两套 Linux 环境、约 29.26 GB 模型文件、Drive 上传与校验。复用 Phase 1 模拟器归档 |
| 单卡 L4 两个模型各 2 条 | 30 分钟 | 1.365 | 缓存恢复，先后 strict load、JAX 编译及 4 条 short episode，记录实测并释放 |
| 单卡 L4 正式 25×2 | 210 分钟 | 9.555 | 假设每条最坏平均用时约 2.9 分钟，含缓存恢复、初始化、代表视频和余量。以 smoke 外推重新审批 |
| **合计** | **330 分钟** | **11.040** | 距 15.000 CU 上限留 3.960 CU |

1. **第一次放行**。审定 LingBot 权重条款和真实导出 YAML。只批准 CPU 预下载和 L4 smoke，按参考费率合计 **1.485 CU**。两个模型依序各运行 task 0 的 init 0、1，使用 `spatial_smoke.yaml`，验证 strict load、两路相机、stats 切片、完整有限动作、采样显存低于 24,000 MB、实测延迟、NVIDIA EGL 和正立视频。两套 policy 进程独立，第二个模型须等第一个进程退出并回到显存基线。显存峰值是整卡采样值，PyTorch/JAX 推理延迟在设备同步后统计。
2. **第二次放行**。正式评测前核验 smoke JSON 的 SHA-256、各模型时延和显存峰值、租用消耗及预算估算。用两个 smoke episode 中较慢的单位步数推及 220 步，再计入每条开销、实测启动与缓存恢复、25% 余量和 5 分钟接入释放预留。先尝试 25×2，超预算时固定降至 15×2。仍超预算则拒绝启动。正式计划写入 Drive，断点续跑使用同一任务矩阵、代码和权重，余量守卫在 episode 内和子进程两层执行。

正式矩阵为 `[0,2,4,6,8] × [0,1,2,3,4]`。缩减时状态序列固定为 `[0,1,2]`。两模型均使用 seed 7、20 Hz 模拟器控制频率、10 稳定步、220 策略步上限、5 步重规划和官方 `env.check_success()`。每个模型每个任务保存 init 0 的正立 256×256 H.264 MP4 和首帧。报告以实际 JSONL 计算总体及逐任务成功率、平均步数、平均和最近秩 P95 推理延迟、实测峰值显存和 Git 版本。20 Hz 指模拟器控制频率。

## Google Drive 产物

以下相对于 `MyDrive/lingbot-vla-benchmark/`。

| 用途 | 路径 |
|---|---|
| 复用 Phase 1 模拟器 | `cache/wheelhouse/phase1-linux-x86_64-f524537db8ac8cff/{runtime.tar.gz,runtime.json}` |
| 独立模型环境 | `cache/wheelhouse/phase2/pi05-215abfb/{runtime.tar.gz,runtime.json}` 和 `cache/wheelhouse/phase2/lingbot-782d3e5/{runtime.tar.gz,runtime.json}` |
| 独立权重及 SHA-256 回执 | `cache/weights/phase2/pi05/` 和 `cache/weights/phase2/lingbot/`，各含 `verified.json` |
| Processor | `cache/processors/phase2/pi05/big_vision/paligemma_tokenizer.model` 和 `cache/processors/phase2/lingbot/` |
| 待审导出配置、CPU 回执 | `cache/phase2/review/lingbotvla_cli.yaml` 和 `cache/phase2/cpu_ready.json` |
| L4 smoke | `runs/phase2-libero-spatial-smoke-v1/{pi05,lingbot}/` 和 `runs/phase2-libero-spatial-smoke-v1/smoke_gate.json` |
| 正式输出 | `runs/phase2-libero-spatial-core-v1/{pi05,lingbot}/` 和 `runs/phase2-libero-spatial-core-v1/plan.json` |
| 运行日志 | `reports/phase2-logs/{smoke,core}-{pi05,lingbot}.log` |
| 会话预算回执 | `manifests/phase2-sessions/` |
| 正式对比报告 | `reports/phase2-benchmark.md` 和 `reports/phase2-benchmark.json` |

每个模型运行目录含 `manifest.json`、`episodes.jsonl`、`timing.json`、`model_session.json`、已校验的 episode 分片和 `videos/`。Notebook 负责 Drive flush/unmount 和运行时释放，随后用会话回执核对项目算力消耗。
