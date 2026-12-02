"""
The comparison figures. Every function takes the loaded runs and writes one PNG (or returns False
when there is nothing to draw, e.g. no server metrics in a mock run).

    metric_by_model       one figure per catalog metric: methods on the y-axis, one bar per run/model
    latency_distribution  per-question latency, box plots per method and model (log scale)
    ttft_distribution     per-question mean TTFT, box plots per method and model
    accuracy_vs_latency   the trade-off: one point per (method, model); colour = model
    thoughtcore_heatmaps  scheme x processor heatmaps, one figure per ThoughtCore run

Colours here follow the MODEL (the thing being compared), not the method. The style (fonts, grid,
title band) is reused from experiments/evaluation/plots.py, so every figure in the project looks alike.
"""
from pathlib import Path

import matplotlib

from experiments.evaluation.plots import (
    INK_PRIMARY, INK_SECONDARY, SURFACE, finish, label_of, legend, new_figure, style_axes,
)
from experiments.evaluation.thoughtcore_plots import plot_heatmaps
from services.diagrams.metric_catalog import Metric
from services.diagrams.run_loader import Run, all_methods, get_value

# matplotlib 3.10 renamed boxplot(vert=False) to boxplot(orientation="horizontal")
HORIZONTAL = {"orientation": "horizontal"} if tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 10) else {"vert": False}

# One colour per model (in the order the runs are given). Validated categorical palette slots.
MODEL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6", "#008300", "#e34948"]


def model_color(index: int) -> str:
    return MODEL_COLORS[index % len(MODEL_COLORS)]


def figure_height(n_methods: int, n_runs: int) -> float:
    return max(3.2, 0.22 * n_methods * max(n_runs, 1) + 0.25 * n_methods + 1.6)


# =========================================================
# ONE METRIC, ALL METHODS, ALL MODELS
# =========================================================
def metric_by_model(runs: list[Run], metric: Metric, path: Path) -> bool:
    methods = all_methods(runs)
    values = {(run.label, m): get_value(run.overall(m), metric.key) for run in runs for m in methods}
    methods = [m for m in methods if any(values[(run.label, m)] is not None for run in runs)]   # skip rows with no data at all
    if not methods:
        return False

    fig, ax = new_figure(8.5, figure_height(len(methods), len(runs)))
    style_axes(ax, grid_axis="x")
    height = 0.8 / len(runs)
    for index, run in enumerate(runs):
        positions = [y + (index - (len(runs) - 1) / 2) * height for y in range(len(methods))]
        shown = [(values[(run.label, m)] or 0) * metric.scale for m in methods]
        ax.barh(positions, shown, height=height * 0.9, color=model_color(index), edgecolor=SURFACE, linewidth=1, label=run.label)
        for y, method in zip(positions, methods):
            value = values[(run.label, method)]
            text = "n/a" if value is None else metric.fmt(value * metric.scale)
            ax.annotate(text, ((value or 0) * metric.scale, y), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK_SECONDARY)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([label_of(m) for m in methods])
    ax.invert_yaxis()
    ax.margins(x=0.2)
    legend(ax, loc="lower left", ncols=min(len(runs), 4), bbox_to_anchor=(0, 1.0), borderaxespad=0.3)
    finish(fig, path, metric.title, ("Higher is better." if metric.higher_is_better else "Lower is better.")
           + " One bar per model/run; n/a = not measured in that run.", has_legend=True)
    return True


# =========================================================
# DISTRIBUTIONS (from the per-question records)
# =========================================================
def box_by_model(runs: list[Run], value_of, path: Path, title: str, subtitle: str, xlabel: str, log_scale: bool) -> bool:
    methods = all_methods(runs)
    data = {(run.label, m): [v for v in (value_of(r) for r in run.records if r["method"] == m) if v is not None and v > 0]
            for run in runs for m in methods}
    methods = [m for m in methods if any(data[(run.label, m)] for run in runs)]                 # skip rows with no data at all
    if not methods:
        return False
    fig, ax = new_figure(8.5, figure_height(len(methods), len(runs)))
    style_axes(ax, grid_axis="x")
    height = 0.8 / len(runs)
    for index, run in enumerate(runs):
        color = model_color(index)
        series = [(y + (index - (len(runs) - 1) / 2) * height, data[(run.label, m)]) for y, m in enumerate(methods) if data[(run.label, m)]]
        if not series:
            continue
        box = ax.boxplot([values for _, values in series], positions=[y for y, _ in series], widths=height * 0.8, **HORIZONTAL,
                         patch_artist=True, showfliers=False, medianprops={"color": SURFACE, "linewidth": 1.5},
                         whiskerprops={"color": color}, capprops={"color": color})
        for patch in box["boxes"]:
            patch.set(facecolor=color, edgecolor=color)
        ax.plot([], [], color=color, linewidth=6, label=run.label)
    if log_scale:
        ax.set_xscale("log")
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([label_of(m) for m in methods])
    ax.set_ylim(len(methods) - 0.5, -0.5)
    ax.set_xlabel(xlabel)
    legend(ax, loc="lower left", ncols=min(len(runs), 4), bbox_to_anchor=(0, 1.0), borderaxespad=0.3)
    finish(fig, path, title, subtitle, has_legend=True)
    return True


def latency_distribution(runs: list[Run], path: Path) -> bool:
    return box_by_model(runs, lambda r: r.get("latency"), path, "Latency per question",
                        "Boxes: quartiles; white line: median (outliers hidden).", "Seconds (log scale)", True)


def ttft_distribution(runs: list[Run], path: Path) -> bool:
    return box_by_model(runs, lambda r: (r.get("server") or {}).get("ttft_mean_s"), path, "Time to first token per question",
                        "Mean TTFT of the LLM requests of one question, read from vLLM /metrics.", "Seconds (log scale)", True)


def throughput_distribution(runs: list[Run], path: Path) -> bool:
    return box_by_model(runs, lambda r: (r.get("server") or {}).get("generation_throughput_tok_s"), path,
                        "Generation throughput per question", "Generated tokens / wall-clock seconds of the question.",
                        "Tokens per second", False)


# =========================================================
# TRADE-OFF
# =========================================================
def accuracy_vs_latency(runs: list[Run], path: Path) -> bool:
    fig, ax = new_figure(7.5, 5)
    style_axes(ax, grid_axis="both")
    drawn = False
    for index, run in enumerate(runs):
        points = [(run.overall(m).get("latency_mean_s"), run.overall(m).get("macro_accuracy"), m) for m in run.methods]
        points = [(x, y, m) for x, y, m in points if x and y is not None]
        if not points:
            continue
        drawn = True
        ax.scatter([x for x, _, _ in points], [y for _, y, _ in points], s=60, color=model_color(index),
                   edgecolors=SURFACE, linewidths=1.5, label=run.label, zorder=3)
        for x, y, method in points:
            ax.annotate(label_of(method), (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7, color=INK_PRIMARY)
    if not drawn:
        return False
    ax.set_xscale("log")
    ax.set_xlabel("Mean seconds per question (log scale)")
    ax.set_ylabel("Macro accuracy")
    legend(ax, loc="lower left", ncols=min(len(runs), 4), bbox_to_anchor=(0, 1.0), borderaxespad=0.3)
    finish(fig, path, "Accuracy vs latency, by model", "Up and left is better. Colour = model / run.", has_legend=True)
    return True


def thoughtcore_heatmaps(runs: list[Run], out_dir: Path) -> list[Path]:
    """The scheme x processor heatmaps of every ThoughtCore run, one file per run."""
    written = []
    for run in runs:
        if any("-" in method for method in run.methods):
            safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in run.label)
            path = out_dir / f"thoughtcore_heatmaps_{safe}.png"
            plot_heatmaps(run.metrics, path)
            written.append(path)
    return written
