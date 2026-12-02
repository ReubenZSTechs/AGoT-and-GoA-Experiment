"""
Extra figures for the ThoughtCore experiment (15 methods = 5 schemes x 3 processors).

The generic figures (experiments/evaluation/plots.py) show one bar per method; with 15 methods the
interesting question is the GRID: which scheme, with which processor? So these figures put the
schemes on one axis and the processors on the other:

    thoughtcore_heatmaps.png       4 heatmaps (scheme x processor): macro accuracy, mean latency,
                                   tokens per question, first-try success rate; every cell is labelled
    thoughtcore_accuracy_bars.png  macro accuracy, schemes on the x-axis, one bar per processor (with 95% CI
                                   of the micro accuracy), colours = processor (GoA / MoA / reasoning)
    thoughtcore_by_dataset.png     one small panel per dataset with the same grouped bars
"""
from pathlib import Path

import matplotlib.pyplot as plt

from experiments.evaluation.plots import (
    DATASET_LABELS, INK_PRIMARY, INK_SECONDARY, METHOD_COLORS, PROCESSOR_SHORT, SCHEME_LABELS, SURFACE,
    finish, legend, new_figure, seconds_label, split_method, style_axes,
)

SCHEME_ORDER = ["io", "cot", "sc_cot", "tot", "agot"]
PROCESSOR_ORDER = ["goa", "moa", "reasoning"]


def grid_axes(metrics: dict) -> tuple[list[str], list[str]]:
    """The schemes and processors present in this run, in the standard order."""
    pairs = [split_method(m) for m in metrics["methods"]]
    schemes = [s for s in SCHEME_ORDER if any(p[0] == s for p in pairs)]
    processors = [p for p in PROCESSOR_ORDER if any(q[1] == p for q in pairs)]
    return schemes, processors


def value_of(metrics: dict, scheme: str, processor: str, key: str):
    entry = metrics["overall"].get(f"{scheme}-{processor}")
    return None if entry is None else entry.get(key)


def heatmap(ax, metrics: dict, key: str, title: str, label, higher_is_better: bool) -> None:
    schemes, processors = grid_axes(metrics)
    grid = [[value_of(metrics, s, p, key) for p in processors] for s in schemes]
    numbers = [v for row in grid for v in row if v is not None]
    low, high = (min(numbers), max(numbers)) if numbers else (0, 1)
    cmap = plt.get_cmap("Blues" if higher_is_better else "Oranges")
    shown = [[(v - low) / (high - low) if v is not None and high > low else 0.5 for v in row] for row in grid]
    ax.imshow(shown, cmap=cmap, vmin=-0.15, vmax=1.15, aspect="auto")
    for y, row in enumerate(grid):
        for x, value in enumerate(row):
            text = "n/a" if value is None else label(value)
            ax.text(x, y, text, ha="center", va="center", fontsize=9,
                    color=SURFACE if value is not None and shown[y][x] > 0.6 else INK_PRIMARY)
    ax.set_xticks(range(len(processors)))
    ax.set_xticklabels([PROCESSOR_SHORT[p] for p in processors])
    ax.set_yticks(range(len(schemes)))
    ax.set_yticklabels([SCHEME_LABELS[s] for s in schemes])
    ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title + (" (higher is better)" if higher_is_better else " (lower is better)"),
                 loc="left", fontsize=10, color=INK_PRIMARY)


def plot_heatmaps(metrics: dict, path: Path) -> None:
    schemes, _ = grid_axes(metrics)
    fig, axes = new_figure(14, 0.55 * len(schemes) + 1.8, ncols=4)
    heatmap(axes[0], metrics, "macro_accuracy", "Macro accuracy", lambda v: f"{v:.2f}", True)
    heatmap(axes[1], metrics, "latency_mean_s", "Mean latency", seconds_label, False)
    heatmap(axes[2], metrics, "total_tokens_mean", "Tokens / question", lambda v: f"{v / 1000:,.0f}K" if v >= 1000 else f"{v:.0f}", False)
    heatmap(axes[3], metrics, "first_try_success_rate", "First-try success", lambda v: f"{v:.0%}", True)
    finish(fig, path, "Thought scheme x processor", "Rows: how the thoughts are generated. Columns: how each thought is processed.")


def grouped_bars(ax, metrics: dict, per_dataset: str | None) -> None:
    """Schemes on the x-axis, one bar per processor."""
    schemes, processors = grid_axes(metrics)
    width = 0.8 / max(len(processors), 1)
    style_axes(ax)
    for index, processor in enumerate(processors):
        values, lower, upper = [], [], []
        for scheme in schemes:
            method = f"{scheme}-{processor}"
            if per_dataset:
                entry = (metrics["per_dataset"].get(method) or {}).get(per_dataset) or {}
                accuracy, ci = entry.get("accuracy"), entry.get("accuracy_ci95")
            else:
                entry = metrics["overall"].get(method) or {}
                accuracy, ci = entry.get("macro_accuracy"), None
            accuracy = accuracy or 0.0
            values.append(accuracy)
            lower.append(max(accuracy - ci[0], 0) if ci else 0.0)
            upper.append(max(ci[1] - accuracy, 0) if ci else 0.0)
        positions = [g + (index - (len(processors) - 1) / 2) * width for g in range(len(schemes))]
        ax.bar(positions, values, width=width, color=METHOD_COLORS[processor], edgecolor=SURFACE, linewidth=1.5,
               label=PROCESSOR_SHORT[processor], zorder=2)
        if per_dataset:
            ax.errorbar(positions, values, yerr=[lower, upper], fmt="none", ecolor=INK_SECONDARY, elinewidth=1, capsize=2, zorder=3)
    ax.set_xticks(range(len(schemes)))
    ax.set_xticklabels([SCHEME_LABELS[s] for s in schemes])
    ax.set_ylim(0, 1.05)


def plot_accuracy_bars(metrics: dict, path: Path) -> None:
    fig, ax = new_figure(8, 4.2)
    grouped_bars(ax, metrics, None)
    ax.set_ylabel("Macro accuracy")
    legend(ax, loc="lower left", ncols=3, bbox_to_anchor=(0, 1.0), borderaxespad=0.3)
    finish(fig, path, "Accuracy by thought scheme and processor", "Macro accuracy: every dataset weighs the same.", has_legend=True)


def plot_by_dataset(metrics: dict, path: Path) -> bool:
    datasets = metrics["datasets"]
    if not datasets:
        return False
    columns = min(3, len(datasets))
    rows = (len(datasets) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(4.6 * columns, 3.2 * rows + 0.6), facecolor=SURFACE, squeeze=False)
    for index, dataset in enumerate(datasets):
        ax = axes[index // columns][index % columns]
        grouped_bars(ax, metrics, dataset)
        ax.set_title(DATASET_LABELS.get(dataset, dataset), loc="left", fontsize=10, color=INK_PRIMARY)
        if index == 0:
            legend(ax, loc="lower left", ncols=3, bbox_to_anchor=(0, 1.08), borderaxespad=0.3)
    for index in range(len(datasets), rows * columns):
        axes[index // columns][index % columns].set_visible(False)
    finish(fig, path, "Accuracy by dataset", "Bars: processors. Whiskers: 95% bootstrap CI.", has_legend=True)
    return True


def make_thoughtcore_plots(records: list[dict], metrics: dict, out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, job in [("thoughtcore_heatmaps.png", plot_heatmaps), ("thoughtcore_accuracy_bars.png", plot_accuracy_bars),
                      ("thoughtcore_by_dataset.png", plot_by_dataset)]:
        if job(metrics, out_dir / name) is not False:
            written.append(out_dir / name)
    return written
