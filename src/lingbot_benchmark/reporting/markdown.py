from __future__ import annotations

from ..protocol import DELAYS, MODES, require
from .data import (
    ARMS,
    CONDITIONS,
    LEDGER,
    MODE_LABELS,
    MODEL_LABELS,
    PENDING,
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


def _phase3_sections(phase3):
    baseline, training, evaluation = (phase3[k] for k in ("baseline", "training", "evaluation"))
    rows = [
        (
            condition,
            _rate(baseline[condition]),
            f"{baseline[condition]['delta_pp']:+.1f}",
            *[_rate(evaluation[arm][condition]) if evaluation else PENDING for arm in ARMS],
        )
        for condition in CONDITIONS
    ]
    parts = [
        _table(("条件", "π0.5 基线", "相对 Clean（百分点）", "Arm A 微调", "Arm B 微调"), rows),
        f"基线数据来自 `{PHASE3}/baseline_pi05/<condition>/episodes.jsonl`。",
        "![Phase 3 成功率和相对 Clean 掉点](docs/assets/phase3-ood.svg)",
    ]
    if training is None:
        parts.append(f"**训练与验证损失**　{PENDING}")
    else:
        scope = "正式训练" if training["level"] == "formal" else "Stage 3.1C 冒烟"
        parts.append(f"**A100 {scope}**　两臂各完成 {training['optimizer_steps']} 个优化器步。")
        parts.append("![A100 两臂训练损失和固定验证样本损失](docs/assets/phase3-loss.svg)")
        parts.append("训练数据来自 `checkpoints/phase3/<arm>/steps.jsonl` 和对应的 A100 回执。")
    if evaluation is not None:
        parts.append("![Arm A、Arm B 与底座的配对 ID/OOD 成功率](docs/assets/phase3-id-ood.svg)")
        parts.append(f"微调后数据来自 `{PHASE3}/<arm>/<condition>/episodes.jsonl`。")
    return "\n\n".join(parts)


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
            ("Phase 1", f"{budget['phase1_cu']:.2f}", "累计，含诊断"),
            (
                "Phase 2",
                f"{budget['phase2_cu']:.2f}",
                f"累计，正式评测 {budget['phase2_formal_cu']:.2f}",
            ),
            (
                "Phase 3",
                f"{budget['phase3_recorded_cu']:.2f}",
                f"账本已记，L4 基线 {budget['phase3_baseline_cu']:.2f}",
            ),
            (
                "Phase 4",
                f"{budget['phase4_cu']:.2f}",
                f"Smoke {budget['phase4_smoke_cu']:.2f}，正式评测 {budget['phase4_formal_cu']:.2f}",
            ),
        ],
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
            f"账面扣减来自 `{LEDGER}`。Phase 5 从本机挂载读取日志并生成产物。",
        ]
    )
