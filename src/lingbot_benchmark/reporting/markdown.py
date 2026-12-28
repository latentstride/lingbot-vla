from __future__ import annotations

from ..protocol import DELAYS, MODES, require
from .data import (
    ARMS,
    CONDITIONS,
    LEDGER,
    MODE_LABELS,
    MODEL_LABELS,
    PHASE1,
    PHASE2,
    PHASE3,
    PHASE4,
)

START = "<!-- phase5-results:start -->"
END = "<!-- phase5-results:end -->"


def with_generated_section(document, content):
    require(document.count(START) == document.count(END) == 1, "Expected one Phase 5 results block")
    before, _, tail = document.partition(START)
    _, end, after = tail.partition(END)
    require(bool(end), "Phase 5 markers are out of order")
    return f"{before}{START}\n\n{content.rstrip()}\n\n{END}{after}"


def _count(record):
    return f"{record['successes']}/{record['episodes']}"


def _rate(record):
    return f"{_count(record)} ({record['success_rate']:.1%})"


def _table(headers, rows):
    body = [headers, ("---",) + ("---:",) * (len(headers) - 1), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in body)


def _phase2_table(phase2):
    rows = []
    for key, label in MODEL_LABELS.items():
        model = phase2[key]
        sample = model["hot_inference"]
        rows.append(
            (
                label,
                model["dtype"],
                model["chunk_len"],
                _rate(model["overall"]),
                f"{sample['mean_ms']:.2f} / {sample['p95_ms']:.2f}",
                f"{model['peak_vram_mb']:,.2f}",
            )
        )
    return _table(
        ("模型", "精度", "原生动作块", "成功率", "热推理均值 / P95（ms）", "峰值整卡显存（MB）"),
        rows,
    )


def _phase3_takeaway(phase3):
    training = phase3["training"]
    a, b = (training["arms"][key]["validation"][-1]["loss"] for key in ARMS)
    scores = phase3["summary"]["expert_only"]
    shifted = phase3["evaluation"]["vlm_lora"]["pos_shift"]
    ab = phase3["arm_a_vs_b"]["pos_shift"]
    split = training["split"]
    low_power = f"{shifted['paired_exact_p']:g} / {ab['paired_exact_p']:g}"
    return (
        f"仅用 {split['train_demonstrations']} 条演示做增量后训练时，冻结 VLM、仅更新动作专家与动作头的 "
        f"`expert_only` 在未参与微调的任务上与底座取得相同的 Clean 成功率 "
        f"**{scores['clean']['success_rate']:.0%}** 和汇总 OOD 成功率 "
        f"**{scores['pooled_ood']['success_rate']:.0%}**。"
        f"同时开放 rank-16 VLM LoRA 的 `vlm_lora` 固定验证损失略低（{a:.5f} vs {b:.5f}），"
        f"但位置偏移成功率较底座和 Arm B 均低 **{abs(shifted['delta_pp']):g} 个百分点**。"
        f"配对精确 McNemar 检验对底座 / Arm B 的 p 值分别为 **{low_power}**。"
        f"该条件只有 {phase3['evaluation']['vlm_lora']['pos_shift']['episodes']} 对，"
        f"两项比较分别有 {shifted['paired_gains'] + shifted['paired_losses']} 和 "
        f"{ab['paired_gains'] + ab['paired_losses']} 对结果不一致，检验力有限。"
        "这一结果与小样本后训练中的轻度 VLM 表征漂移相符。实验只测量了损失和闭环表现。"
        "\n\n"
        f"With {split['train_demonstrations']} training demonstrations, freezing the VLM preserved "
        f"the base policy’s **{scores['clean']['success_rate']:.0%} Clean** and "
        f"**{scores['pooled_ood']['success_rate']:.0%} pooled OOD** success on tasks held out "
        f"from this fine-tuning run. Rank-16 VLM LoRA reached a slightly lower fixed validation loss "
        f"({a:.5f} vs {b:.5f}), while position-shift success fell "
        f"**{abs(shifted['delta_pp']):g} percentage points** versus both comparators. "
        f"Exact paired McNemar p-values were **{low_power}** versus the base and Arm B, respectively. "
        "The small number of discordant pairs limits power. The pattern is consistent with mild "
        "representation drift. The experiment measured loss and closed-loop success."
    )


def _phase3_training(phase3):
    training = phase3["training"]
    split = training["split"]
    rows = []
    for key, label in ARMS.items():
        arm = training["arms"][key]
        validation = arm["validation"]
        rows.append(
            (
                f"{label} `{key}`",
                f"{arm['trainable_parameters']:,}",
                f"{arm['peak_vram_mb']:,.1f}",
                f"{arm['hot_mean_step_seconds']:.3f} / {arm['hot_p95_step_seconds']:.3f}",
                f"{validation[0]['loss']:.6f} → {validation[-1]['loss']:.6f} "
                f"({arm['validation_reduction']:.1%} ↓)",
            )
        )
    return "\n\n".join(
        [
            f"两臂各在单卡 **{training['gpu']} {training['gpu_capacity_mb'] / 1000:.0f} GB** "
            f"（{training['rate_cu_per_hour']:.2f} CU/h）完成 **{training['optimizer_steps']}** 个优化器步。"
            f"训练及固定验证取自套件任务 `{split['training_task_ids']}` 的 "
            f"{split['train_demonstrations']} / {split['validation_demonstrations']} 条互斥演示。"
            f"闭环评测使用本次后训练未见的任务 `{split['evaluation_task_ids']}` 各 "
            f"{len(split['initial_states'])} 个官方初始态。固定验证使用一个从演示中留出的训练侧样本。",
            _table(
                (
                    "训练臂 / Arm",
                    "可训练参数 / Trainable",
                    "峰值 / Peak (MB)",
                    "热步均值 / P95 (s)",
                    "固定验证损失 / Fixed validation loss",
                ),
                rows,
            ),
        ]
    )


def _phase3_sections(phase3):
    baseline, evaluation, summary = (phase3[k] for k in ("baseline", "evaluation", "summary"))
    rows = [
        (
            condition,
            _rate(baseline[condition]),
            *(
                f"{_rate(evaluation[arm][condition])} · {evaluation[arm][condition]['delta_pp']:+.1f} pp"
                for arm in ARMS
            ),
        )
        for condition in CONDITIONS
    ]
    rows.append(
        (
            "Pooled OOD",
            _rate(summary["baseline_pi05"]["pooled_ood"]),
            *(_rate(summary[arm]["pooled_ood"]) for arm in ARMS),
        )
    )
    episodes = sum(
        row["episodes"] for suite in (baseline, *evaluation.values()) for row in suite.values()
    )
    return "\n\n".join(
        [
            _table(
                ("条件 / Condition", "Base π0.5", "Arm A `vlm_lora`", "Arm B `expert_only`"), rows
            ),
            f"{episodes} 条评测记录按扰动条件、任务及初始态配对，微调臂的百分点变化均相对底座。"
            "Pooled OOD 合并三个扰动条件。Clean 是本次微调的同分布保留检查，官方底座已经过 LIBERO 后训练。",
            "![Phase 3 三种策略的四条件对比及 Clean / Pooled OOD](docs/assets/phase3-ood.svg)",
            _phase3_takeaway(phase3),
            _phase3_training(phase3),
            "![Phase 3 流匹配训练损失与固定验证损失](docs/assets/phase3-loss-curves.svg)",
            f"评测与训练分别来自 `{PHASE3}/<model>/<condition>/episodes.jsonl` 与 "
            "`checkpoints/phase3/<arm>/steps.jsonl`。两者均与正式对比报告校验。",
        ]
    )


def _phase4_table(phase4):
    cells = {(r["mode"], r["delay_ms"]): r for r in phase4["cells"]}
    rows = [
        (
            MODE_LABELS[mode],
            *[_count(cells[mode, delay]) for delay in DELAYS],
            _rate(phase4["by_mode"][mode]),
        )
        for mode in MODES
    ]
    return _table(("控制模式", *(f"{delay} ms" for delay in DELAYS), "合计"), rows)


def _budget_table(budget):
    return _table(
        ("阶段", "已入账（CU）", "口径"),
        [
            ("Phase 0 / 5", "0.00", "本地 CPU 开发与报告"),
            ("Phase 1", f"{budget['phase1_cu']:.2f}", "累计，含诊断"),
            (
                "Phase 2",
                f"{budget['phase2_cu']:.2f}",
                f"累计，正式评测 {budget['phase2_formal_cu']:.2f}",
            ),
            (
                "Phase 3",
                f"{budget['phase3_recorded_cu']:.2f}",
                f"含 L4 基线 {budget['phase3_baseline_cu']:.2f}、正式训练 {budget['phase3_formal_train_cu']:.2f}"
                f"（含重试）及正式评测 {budget['phase3_formal_eval_cu']:.2f}",
            ),
            (
                "Phase 4",
                f"{budget['phase4_cu']:.2f}",
                f"Smoke {budget['phase4_smoke_cu']:.2f}，正式评测 {budget['phase4_formal_cu']:.2f}",
            ),
            (
                "未分摊扣减 / Unattributed",
                f"{budget['unattributed_cu']:.2f}",
                "项目总扣减中未计入各阶段的部分",
            ),
            ("项目总扣减 / Total", f"{budget['displayed_total_cu']:.2f}", "含未分摊扣减"),
        ],
    )


def _budget_summary(budget):
    return (
        f"Phase 0–5 合计 **{budget['displayed_total_cu']:.2f} CU**，"
        f"规划上限 **{budget['planned_limit_cu']:.2f} CU**。"
        "\n\n"
        f"Phases 0–5 used **{budget['displayed_total_cu']:.2f} CU** against "
        f"a planned cap of **{budget['planned_limit_cu']:.2f} CU**."
    )


def readme_results(metrics):
    p1, p2, p3, p4 = (metrics[k] for k in ("phase1", "phase2", "phase3", "phase4"))
    smoke = [
        (
            r["init_state_index"],
            r["warmup_steps"],
            r["steps"],
            r["termination_reason"],
            f"{r['episode_wall_ms'] / 1000:.3f}",
            f"{r['peak_vram_mb']:.2f}",
        )
        for r in p1["episodes"]
    ]
    ordinary, guided = (p4["inference"][key] for key in ("ordinary", "guided"))
    pi05, lingbot = (p2[key] for key in MODEL_LABELS)
    boundary = DELAYS[-1]
    demos = [
        f"**Task {demo['task_id']} · {demo['delay_ms']} ms**\n\n"
        f"![Sync Chunk、Async TE、RTC Guided 三路同态对比](docs/assets/{demo['gif']})"
        for demo in metrics["demos"]
    ]
    return "\n\n".join(
        [
            "## 实测结果 · Results",
            "表格和图表由 Drive 日志重算。输入路径与 SHA-256 随聚合结果保存。[可溯源指标 JSON](docs/assets/phase5-metrics.json)",
            f"The measured benchmarks used a single NVIDIA L4 per run. Phase 1 verified the NVIDIA "
            f"EGL and simulator path. On the matched Phase 2 tasks, π0.5 succeeded on "
            f"{_rate(pi05['overall'])} and LingBot-VLA on {_rate(lingbot['overall'])}. "
            f"Phase 4 measured {_rate(p4['overall'])} across the three controllers and four delay settings.",
            "### Phase 1 · LIBERO/EGL 连通性",
            _table(
                ("初始态", "稳定步", "策略步", "结束原因", "墙钟耗时（s）", "峰值显存（MB）"), smoke
            ),
            f"随机策略验证控制与渲染链路，使用 `{p1['renderer']}`。数据来自 `{PHASE1}/episodes.jsonl` 和同目录 `manifest.json`。",
            "### Phase 2 · 双模型配对评测",
            _phase2_table(p2),
            f"热推理按模型排除首个冷启动请求，P95 采用最近秩。数据来自 `{PHASE2}/{{pi05,lingbot}}/episodes.jsonl`。",
            "![Phase 2 逐任务成功率、热推理时延和显存](docs/assets/phase2-models.svg)",
            "### Phase 3 · OOD 基线与微调消融",
            _phase3_sections(p3),
            "### Phase 4 · 延迟注入与三种控制器",
            _phase4_table(p4),
            f"全矩阵成功率 **{_rate(p4['overall'])}**。普通 / RTC 引导采样均值为 **{ordinary['mean_ms']:.2f} / {guided['mean_ms']:.2f} ms**，峰值显存 **{p4['peak_vram_mb']:,.2f} MB**。"
            f"数据来自 `{PHASE4}/episodes.jsonl`。",
            f"`{boundary} ms` 对应 `d={p4['delay_ticks'][str(boundary)]}`，原生 `H={p4['chunk_len']}` 已低于无间隙刷新所需的 `2d`。"
            "完成步数仅对成功轨迹取均值，Hold 和 TCP jerk 使用评测轨迹。",
            "![Phase 4 成功率、TCP jerk、成功完成步数和 Hold](docs/assets/phase4-realtime.svg)",
            "### 同初始态演示 · Matched rollouts",
            "三路从左到右为 Sync Chunk、Async TE、RTC Guided。视频保留模拟时钟，完整 MP4 存在 Drive 的 `comparisons/` 下。",
            *demos,
            "### 算力账单 · Compute",
            _budget_table(metrics["budget"]),
            _budget_summary(metrics["budget"]),
            f"账面扣减来自 `{LEDGER}`。Phase 5 从本机挂载读取日志并生成产物。",
        ]
    )
