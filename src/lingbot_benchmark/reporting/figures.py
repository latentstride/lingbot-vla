from __future__ import annotations

import math
from io import StringIO

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter

from ..protocol import DELAYS
from ..sim.benchmark import TASKS
from .data import ARMS, CONDITIONS, MODE_LABELS, MODEL_LABELS, PENDING

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.frameon": False,
    "svg.fonttype": "none",
    "svg.hashsalt": "libero-phase5",
    "savefig.dpi": 300,
}
BLUE = "#2166AC"
PURPLE = "#762A83"
GREEN = "#1B7837"
GREY = "#666666"
RED = "#B2182B"
INK = "#222222"
GRID = "#D9DEE3"
POLICIES = [(BLUE, None), (PURPLE, "//")]
CONTROLLERS = [(GREY, "--", "s", 6), (BLUE, "-", "o", 4), (GREEN, "-.", "^", 6)]
CONDITION_NAMES = ("Clean", "Position shift", "Lighting / color", "Distractor")
FIGURE_NAMES = ("phase2-models", "phase4-realtime", "phase3-ood")
TRAINING_FIGURE = "phase3-loss"
EVALUATION_FIGURE = "phase3-id-ood"


def _figure(title, subtitle, height):
    fig = Figure(figsize=(7.2, height), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.055, 0.946, title, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.055, 0.887, subtitle, fontsize=8, color=GREY, va="top")
    return fig


def _heading(axis, title, *, grid="y"):
    axis.set_title(title, loc="left", pad=8, fontweight="bold", fontsize=9, color=INK)
    axis.set_axisbelow(True)
    axis.grid(axis=grid, color=GRID, linewidth=0.55)
    axis.tick_params(width=0.6, colors=INK)


def _legend(fig, items):
    fig.legend(handles=items, loc="upper left", bbox_to_anchor=(0.052, 0.854), ncol=len(items))


def _bars(axis, positions, values, width, color, hatch):
    return axis.bar(
        positions,
        values,
        width=width,
        color=color if not hatch else "white",
        edgecolor=color,
        linewidth=1,
        hatch=hatch,
        zorder=3,
    )


def phase2_figure(models):
    fig = _figure(
        "Phase 2 | Matched policy benchmark",
        "LIBERO-Spatial on NVIDIA L4   ·   One cold request excluded per policy",
        5,
    )
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 0.92))
    success, latency, vram = (
        fig.add_subplot(grid[0, :]),
        fig.add_subplot(grid[1, 0]),
        fig.add_subplot(grid[1, 1]),
    )
    fig.subplots_adjust(left=0.1, right=0.97, top=0.74, bottom=0.113, hspace=0.67, wspace=0.36)
    legend = []
    groups = range(len(TASKS) + 1)
    for index, (key, label) in enumerate(MODEL_LABELS.items()):
        model = models[key]
        color, hatch = POLICIES[index]
        offset = (index - 0.5) * 0.34
        scores = [model["tasks"][str(task)] for task in TASKS] + [model["overall"]]
        bars = _bars(
            success,
            [g + offset for g in groups],
            [r["success_rate"] for r in scores],
            0.31,
            color,
            hatch,
        )
        success.bar_label(
            bars,
            [f"{r['successes']}/{r['episodes']}" for r in scores],
            padding=2,
            fontsize=7,
            color=INK,
        )
        bars = _bars(
            latency,
            [offset, 1 + offset],
            [model["hot_inference"][k] for k in ("mean_ms", "p95_ms")],
            0.30,
            color,
            hatch,
        )
        latency.bar_label(bars, fmt="%.0f", padding=2, fontsize=7)
        bars = _bars(vram, [index], [model["peak_vram_mb"]], 0.45, color, hatch)
        vram.bar_label(bars, fmt="%.0f", padding=2, fontsize=7)
        legend.append(
            Patch(
                label=label, facecolor=color if not hatch else "white", edgecolor=color, hatch=hatch
            )
        )
    _heading(success, "A   Success by task")
    success.set(
        xticks=list(groups),
        xticklabels=[f"Task {task}" for task in TASKS] + ["Overall"],
        ylim=(0, 1.15),
    )
    success.set_yticks([0, 0.25, 0.5, 0.75, 1])
    success.yaxis.set_major_formatter(PercentFormatter(1))
    _heading(latency, "B   Hot inference latency")
    latency.set(
        xticks=[0, 1],
        xticklabels=["Mean", "P95"],
        ylabel="Sampling time (ms)",
        ylim=(0, latency.get_ylim()[1] * 1.12),
    )
    _heading(vram, "C   Peak device memory")
    vram.set(
        xticks=[0, 1],
        xticklabels=list(MODEL_LABELS.values()),
        ylabel="Sampled device memory (MB)",
        ylim=(0, vram.get_ylim()[1] * 1.12),
    )
    _legend(fig, legend)
    return fig


def phase4_figure(data):
    horizon = data["chunk_len"]
    delay_ms = DELAYS[-1]
    ticks = data["delay_ticks"][str(delay_ms)]
    gap = max(0, ticks - (horizon - ticks))
    fig = _figure(
        "Phase 4 | Control under injected delay",
        f"{data['control_hz']} Hz simulated clock   ·   {delay_ms} ms: H={horizon}, d={ticks}, {gap} uncovered ticks per async refresh",
        5.2,
    )
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=0.11, right=0.968, top=0.75, bottom=0.12, hspace=0.50, wspace=0.37)
    by_cell = {(cell["mode"], cell["delay_ms"]): cell for cell in data["cells"]}
    series = (
        ("A   Task success", "Success rate", "success_rate"),
        ("B   Translational TCP jerk", "Jerk RMS (m/s³)", "mean_tcp_jerk_rms_m_s3"),
        ("C   Successful completion", "Mean control steps", "mean_completion_steps"),
        ("D   Controller holds", "Mean hold ticks", "mean_hold_steps"),
    )
    for axis, (title, units, key) in zip(axes.flat, series):
        _heading(axis, title)
        axis.axvspan(290, 312, color=RED, alpha=0.06, linewidth=0)
        axis.axvline(delay_ms, color=RED, alpha=0.60, linestyle=":", linewidth=0.7)
        for (mode, label), (color, line, marker, size) in zip(MODE_LABELS.items(), CONTROLLERS):
            y = [by_cell[mode, delay][key] for delay in DELAYS]
            axis.plot(
                DELAYS,
                [math.nan if v is None else v for v in y],
                label=label,
                color=color,
                linestyle=line,
                marker=marker,
                markersize=size,
                markerfacecolor=color if marker == "o" else "none",
                linewidth=1.35,
            )
        axis.set(xticks=DELAYS, xlim=(-11, 312), ylabel=units)
        top = axis.get_ylim()[1]
        axis.set_ylim(bottom=-0.03 * top, top=1.04 * top)
        axis.yaxis.set_major_locator(MaxNLocator(5))
        if key == "success_rate":
            axis.set_ylim(0, 1.09)
            axis.set_yticks([0, 0.25, 0.5, 0.75, 1])
            axis.yaxis.set_major_formatter(PercentFormatter(1))
    for axis in axes[-1]:
        axis.set_xlabel("Injected delay (ms)")
    _legend(fig, axes[0, 0].get_lines()[1:])
    return fig


def phase3_baseline_figure(data):
    fig = _figure(
        "Phase 3 | π0.5 robustness baseline",
        "Clean and three matched perturbations   ·   " + data["status"]
        if data["status"] == PENDING
        else "Clean and three matched perturbations",
        3.45,
    )
    left, right = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.184, right=0.955, top=0.75, bottom=0.19, wspace=0.30)
    rows = [data["baseline"][condition] for condition in CONDITIONS]
    y = list(range(len(rows)))
    _heading(left, "A   Success by condition", grid="x")
    bars = left.barh(
        y,
        [row["success_rate"] for row in rows],
        height=0.53,
        color=[BLUE if i == 0 else "#6BAED6" for i in y],
        zorder=2,
    )
    left.bar_label(bars, [f"{r['successes']}/{r['episodes']}" for r in rows], padding=4, fontsize=8)
    left.set(xlim=(0, 1.18), yticks=y, yticklabels=CONDITION_NAMES, xlabel="Success rate")
    left.set_xticks([0, 0.25, 0.5, 0.75, 1])
    left.xaxis.set_major_formatter(PercentFormatter(1))
    left.invert_yaxis()
    _heading(right, "B   Change from clean", grid="x")
    values = [row["delta_pp"] for row in rows]
    right.axvline(0, color=GREY, linewidth=0.8)
    right.hlines(y, 0, values, color=GREY, linewidth=1)
    right.scatter(values, y, c=[RED if value < 0 else BLUE for value in values], s=28, zorder=3)
    for yi, value in zip(y, values):
        label = f"{value:+g}" if value else "0"
        right.annotate(
            label,
            (value, yi),
            xytext=(-5 if value < 0 else 5, 0),
            textcoords="offset points",
            va="center",
            ha="right" if value < 0 else "left",
        )
    bound = max(4, *(abs(v) for v in values))
    right.set(
        xlim=(min(0, *values) - 0.21 * bound, max(0, *values) + 0.30 * bound),
        xlabel="Percentage-point change",
    )
    right.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    return fig


def phase3_loss_figure(training):
    fig = _figure(
        "Phase 3 | A100 flow-matching loss",
        f"Matched {training['level']} checkpoint   ·   {training['optimizer_steps']} optimizer steps per arm",
        3.8,
    )
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.105, right=0.969, top=0.71, bottom=0.19, wspace=0.36)
    styles = [(BLUE, "-", "o"), (PURPLE, "--", "s")]
    for axis, (key, title) in zip(
        axes, (("train", "A   Training loss"), ("validation", "B   Fixed held-out loss"))
    ):
        _heading(axis, title)
        for (arm, label), (color, line, marker) in zip(ARMS.items(), styles):
            points = training["arms"][arm][key]
            axis.plot(
                [r["step"] for r in points],
                [r["loss"] for r in points],
                color=color,
                linestyle=line,
                marker=marker if key == "validation" else None,
            )
        axis.set(xlabel="Optimizer step", ylabel="Flow-matching loss")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    _legend(
        fig,
        [
            Line2D([0], [0], color=color, linestyle=line, marker=marker, label=label)
            for label, (color, line, marker) in zip(ARMS.values(), styles)
        ],
    )
    return fig


def phase3_evaluation_figure(data):
    fig = _figure(
        "Phase 3 | Before and after fine-tuning",
        "Paired Clean ID and three OOD conditions   ·   L4 closed-loop evaluation",
        3.75,
    )
    axis = fig.subplots()
    fig.subplots_adjust(left=0.10, right=0.971, bottom=0.18, top=0.71)
    _heading(axis, "Task success")
    coords = range(len(CONDITIONS))
    conditions = [data["baseline"]] + [data["evaluation"][arm] for arm in ARMS]
    labels = ["Base π0.5", *ARMS.values()]
    legend = []
    for i, (policy, label, color, hatch) in enumerate(
        zip(conditions, labels, [GREY, BLUE, PURPLE], [None, None, "//"])
    ):
        scores = [policy[condition] for condition in CONDITIONS]
        bars = _bars(
            axis,
            [x + (i - 1) * 0.235 for x in coords],
            [r["success_rate"] for r in scores],
            0.21,
            color,
            hatch,
        )
        axis.bar_label(
            bars, [f"{r['successes']}/{r['episodes']}" for r in scores], padding=3, fontsize=7
        )
        legend.append(
            Patch(
                label=label, facecolor=color if not hatch else "white", edgecolor=color, hatch=hatch
            )
        )
    axis.set(xticks=list(coords), xticklabels=CONDITION_NAMES, ylim=(0, 1.13))
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1])
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    _legend(fig, legend)
    return fig


def write_figures(metrics, output):
    jobs = [
        (FIGURE_NAMES[0], phase2_figure, metrics["phase2"]),
        (FIGURE_NAMES[1], phase4_figure, metrics["phase4"]),
        (FIGURE_NAMES[2], phase3_baseline_figure, metrics["phase3"]),
    ]
    phase3 = metrics["phase3"]
    if phase3["training"] is not None:
        jobs.append((TRAINING_FIGURE, phase3_loss_figure, phase3["training"]))
    if phase3["evaluation"] is not None:
        jobs.append((EVALUATION_FIGURE, phase3_evaluation_figure, phase3))
    with mpl.rc_context(STYLE):
        for filename, draw, data in jobs:
            fig = draw(data)
            fig.savefig(output / f"{filename}.png", metadata={"Software": None})
            svg = StringIO()
            fig.savefig(svg, format="svg", metadata={"Date": None, "Creator": None})
            lines = [line.rstrip() for line in svg.getvalue().splitlines()]
            (output / f"{filename}.svg").write_text("\n".join(lines) + "\n", encoding="utf-8")
