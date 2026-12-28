# Phase 3 · OOD 评测与参数高效微调

Phase 3 先运行配对 OOD 基线，再用小规模训练与 checkpoint 重载验证微调流程。正式续训沿用相同数据划分与评测矩阵。Notebook 的运行开关默认关闭。

## 匹配评测与扰动

基线 π0.5、Arm A、Arm B 各评估 100 条。可选 LingBot 基线使用相同 100 条。四个条件各取任务 `[0,2,4,6,8]` × 官方初始态 `[0,1,2,3,4]`，即每轴 25 条。固定 seed 7、10 步稳定、20 Hz、最多 220 策略步、5 步重规划和官方 `env.check_success()`。每模型每轴每任务的 init 0 导出一组 256×256 H.264 20 fps MP4 和首帧。运行回执记录实际扰动参数、官方状态哈希与是否初始成功。

| 条件 | 固定操作 | 接受检查 |
|---|---|---|
| Clean ID | 官方初始态和默认材质、光照 | 官方初始状态未成功 |
| `pos_shift` | 只沿平面移动目标盘 `plate_1`，位移 8–13 cm，固定种子和最多 64 个备选 | 工作台边界加 2 cm 余量和 9 cm 足迹，目标物无其他接触，台面穿透增量 ≤ 1 mm，初始未成功 |
| `lighting_color` | 台面材质 RGB 乘 `[0.35,0.72,0.90]`，全场漫反射 ×0.62、环境光 ×0.72 | 刚体状态与谓词保持同一口径，验证两相机及视频非黑 |
| `distractor` | 只移动已有非目标物，任务 6 移动 ramekin，其余移动 cookies；位移 14–25 cm | 保留任务中的指称物，复用台面余量和 MuJoCo 非碰撞检查 |

扰动选择固定 eval 种子 31077，与训练随机种子和数据清单独立。坐标只在官方稳定步骤之后修改，随后重新计算接触及更新观测。找不到合法放置时中止该批次，保留日志供复核。本机使用固定 LIBERO 源码及 MuJoCo 3.2.3 对全部 100 个条件初始化做了无渲染物理检查，共 25 个平移和 25 个干扰物放置均通过。Stage 3.1 准入要求四个条件全部落盘，且至少一个 OOD 轴相对同样初始态的 Clean ID 净下降至少 3/25（12 个百分点）。通过物理检查和代表帧复核扰动，并核实 OOD 成功率变化。25 对样本的成功率分辨率为 4 个百分点，报告列匹配初始态上的增益、损失及配对精确检验。Clean 100% 时用它检测遗忘，上升空间来自不同 OOD 轴。报告同时比较每步耗时、热推理开销、损失曲线和峰值显存。

## 微调设计

- 底座为 Phase 2 已核验的 JAX `pi05_libero` 官方 checkpoint，复用其 normalization stats、tokenizer、动作 horizon 10 及 BF16 forward。OpenPI 代码固定为 `215abfb217dbac7d5f1273282331b9b1866c0479`。既有 `get_freeze_filter` 并未显式冻结视觉塔，本实现用精确树路径掩码冻结 `PaliGemma/img` 和所有 VLM 非 LoRA 权重，验证动作专家及四个动作/时间投影的精确路径。两组使用官方 Gemma block 的 `nn.remat(..., policy=nothing_saveable)`，可训练权重与 AdamW 状态用 FP32，模型主要计算和冻结权重用 BF16。Arm A 的 LoRA B 置零，使两组从相同官方功能开始。[OpenPI 固定训练配置](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py) · [Gemma LoRA 与 remat](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/gemma.py)
- 两臂固定 seed 7、batch 1、AdamW 学习率 1e-5、梯度全局范数裁剪 1.0、相同样本与步数。Arm A 使用 VLM attention 和 FFN rank 16 / α16 LoRA 并更新动作专家，Arm B 冻结整个 VLM 并更新同一批动作专家参数。两组都冻结视觉塔。下列计数来自本机 CPU 上固定 OpenPI 版本实际构造的 JAX 抽象参数树，训练入口再次核对。

| 参数组 | Arm A | Arm B |
|---|---:|---:|
| 动作专家，包括 adaRMSNorm | 427,932,672 | 427,932,672 |
| 动作与时间投影 | 2,165,792 | 2,165,792 |
| VLM LoRA | 27,869,184 | 0 |
| **可训练参数合计** | **457,967,648** | **430,098,464** |
| 冻结参数 | 2,923,335,408 | 2,923,335,408 |

训练数据取公开 LeRobot v2.0 的 LIBERO-Spatial 演示，固定 Hugging Face 修订 `a4336d589d589045d1c56423ffdf3b88a0e19b1f`，数据卡声明 CC BY 4.0。只使用 suite task `[1,3,5,7,9]`，即数据全局 task `[32,33,35,37,39]`，评测 tasks 对应 `[30,31,34,36,38]` 完全排除。各训练任务按 episode 哈希固定选取 24 条训练、6 条验证，共 120/30；同一 demonstration 不跨集合。沿用发布的 10 Hz 演示与上游 10 动作窗口，末尾重复最后动作。训练仅加两摄同向 ±4 px 整数平移，边缘填充。关闭 OpenPI 内置图像随机增强，使用同一 flow-matching 损失做梯度更新。训练不做翻转、灯光/颜色增强或物体位置编辑。测试 OOD 代码、参数、种子、状态和 rollout 都不进入训练。官方底座本身已接受 LIBERO 后训练，因此 Clean ID 作为同分布保留检查，不能用来主张底座从未见过评测任务。[固定公开演示数据卡](https://huggingface.co/datasets/physical-intelligence/libero/tree/a4336d589d589045d1c56423ffdf3b88a0e19b1f)

日志按 optimizer step 保存 loss、grad norm、同步 wall time、显存采样和数据定位。每 25 步及会话目标步保存可训练权重与 optimizer 状态，独立校验并落盘完整标记。续训按最后的已校验步恢复，采样由 seed 和步数决定。冒烟结束重新载入并比较权重和 optimizer。初次编译、缓存恢复、校验、checkpoint 保存和重载分别计时。验证损失始终使用同一个固定 held-out batch。正式两臂保留同一 optimizer 配置，从已通过的第 10 步续训到同一终点。

## Stage 3.1 · 仅申请验证，合计 ≤ 8.00 CU

| 部分 | 启动计划 | 上限费率 CU/h | CU 上限 |
|---|---:|---:|---:|
| 标准 CPU 数据与已缓存环境校验 | 60 分钟 | 0.10 | 0.10 |
| 单卡 L4 π0.5 Clean + 三轴基线 100 条 | 50 分钟 | 3.00 | 2.50 |
| 单卡 A100 两臂各 10 步、落盘、重载 | 22 分钟 | 13.50 | 4.95 |
| **默认合并** | | | **7.55** |

历史 CPU 为 0.08 CU/h、L4 为 2.73 CU/h；按此费率，L4 50 分钟为 2.28 CU。Phase 2 π0.5 25 条正式 rollout 含写盘约 7.45 分钟，模型恢复约 5.51 分钟，合计预估 38–50 分钟。LingBot 可选 100 条，参考正式 25 条写盘约 15.83 分钟，预估 70–85 分钟，按 2.73 CU/h 为约 3.19–3.87 CU。**默认不纳入**；仅在单独批准且按已用量重新核算后仍能放进 8 CU 时开启。所有 L4 评测每次只运行一个模型，切换前验证进程消失且显存回归基线。

A100 冒烟准入费率上界为 13.50 CU/h，总硬限仍为 8.00 CU。连接后核对单卡型号、40/80 GB 实际容量与费率，超上限时释放并重新申报。日志保存更新前第 0 步与更新后第 10 步在同一固定 held-out batch 和随机键上的验证损失，以及每步有限 loss/grad、冷编译和热每步时间、显存、checkpoint 保存/重载。40 GB 可行性只能由实测确认。正式运行仍需满足测得峰值加 15% 的显存余量，其费率和共同步数在 Stage 3.2 单独审批。

本次硬件批复允许 Step 3.1C 在单卡 A100 或 24 GB L4 执行，自请求连接起计入 **2.00 CU** 硬限。L4 准入费率为实测 2.73 CU/h，关闭 JAX 显存预分配。若 Arm A 出现 OOM，保留报错和采样峰值后释放 GPU。两臂通过后，按实测训练卡与费率分别外推 50、100、200 步的耗时和 CU。

## Stage 3.2 · 独立放行，Stage 3.1 + 3.2 ≤ 35.00 CU

Stage 3.1 回执固定评测矩阵、数据与代码哈希。按实测保守估计重算，候选终点为两臂同样的 200、100 或 50 步。训练外推纳入热 P95、冷启动、数据校验、缓存恢复、checkpoint 写入和重载。L4 外推使用基线总时间推算两臂各 100 条，并预留 checkpoint 恢复成本。两段均加 25% 余量与 5 分钟接入释放时间，并对余额预留 1 CU。审批时锁定一个终点。若 50 步方案也不够，停止申报并另议。

| 部分 | 申请最大 | 费率上界 CU/h | CU 上限 |
|---|---:|---:|---:|
| A100 两臂正式续训 | 125 分钟 | 10.00 | 20.84 |
| L4 两臂 Clean ID 与三轴 OOD 共 200 条 | 110 分钟 | 3.00 | 5.50 |
| **合并含 Stage 3.1 上限 8.00 CU** | | | **34.34** |

上述为审批封顶，步数和租用时间等实测确认。统一输出按条件和配对任务报告成功率、增益与损失，对比 clean 抗遗忘和 OOD 泛化；训练输出对比 train/validation loss、热 step 秒数和峰值显存。L4 运行和 checkpoint 支持重启，依旧使用原配对矩阵和累计额度。

## Drive 路径

以下均相对于 `MyDrive/lingbot-vla-benchmark/`。

- CPU 数据与校验回执 `datasets/training/phase3-libero-spatial/dataset_ready.json` 和 `reports/phase3/cpu.json`。依赖和基础权重复用 `cache/wheelhouse/phase2/`、`cache/weights/phase2/`、`cache/processors/phase2/` 与 Phase 1 模拟器归档。
- 评测分片、JSONL、扰动参数清单、代表视频 `runs/phase3/{baseline_pi05,baseline_lingbot,vlm_lora,expert_only}/{clean,pos_shift,lighting_color,distractor}/`。
- 训练 checkpoint `checkpoints/phase3/{vlm_lora,expert_only}/<step>/{params.npz,optimizer.npz,complete.json}` 和每臂 `steps.jsonl`。
- 审批与报告 `reports/phase3/{baseline_pi05.json,stage31_gate.json,training_formal.json,comparison.json,comparison.md,loss-curves.png}`，会话守卫回执 `manifests/phase3-sessions/`。

本地复核命令为 `python scripts/phase3_probe.py counts` 和 `python scripts/phase3_probe.py physics <固定 LIBERO checkout> <临时报告路径>`，分别在已安装 OpenPI JAX 依赖和 LIBERO/MuJoCo 依赖的本地解释器执行。Python 3.8 与 3.12 的仓库单元测试涵盖独立划分、固定扰动与无效放置、参数冻结范围、checkpoint 完整性和日志回滚、配对结果、预算守卫和关闭审批的 Notebook。
