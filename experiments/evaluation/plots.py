"""
PNG figures for an experiment run (matplotlib, static).

    accuracy_by_dataset.png    grouped bars + 95% CI, one group per dataset plus the macro average
    latency_by_dataset.png     latency distribution per dataset and method (box plots, log scale)
    accuracy_vs_latency.png    the accuracy / latency trade-off: one point per method (macro accuracy
                               vs mean latency), faint points per dataset
    cost_per_item.png          tokens per item and LLM calls per item (two separate panels, no dual axis)
    stage_latency.png          mean seconds per pipeline stage, one panel per multi-agent method
    reliability.png            success rate vs first-try success rate (no retry, no fallback) per method
    server_metrics.png         vLLM server metrics per method: TTFT, time per output token, generation throughput

ThoughtCore methods are called "<scheme>-<processor>" (e.g. "agot-goa"). They take the colour of their
PROCESSOR and, in scatter plots, a marker per SCHEME. With more than 6 methods the per-dataset figures
(accuracy_by_dataset, latency_by_dataset) are left out: experiments/evaluation/thoughtcore_plots.py draws
scheme x processor views instead.

Colours follow the method (never its rank): GoA = slot 1, MoA = slot 2, reasoning = slot 3 of the
validated categorical palette; the first three slots pass every colour-vision check all-pairs.
The aqua slot sits below 3:1 contrast on the light surface, so summary.md is the table view
that carries every number shown here.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tqdm import tqdm  # noqa: E402

SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

METHOD_COLORS = {"goa": "#2a78d6", "moa": "#eb6834", "reasoning": "#1baf7a"}
FALLBACK_COLORS = ["#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
METHOD_LABELS = {"goa": "Graph-of-Agents", "moa": "Mixture-of-Agents", "reasoning": "Single reasoning agent"}
SCHEME_LABELS = {"io": "IO", "cot": "CoT", "sc_cot": "SC-CoT", "tot": "ToT", "agot": "AGoT"}
PROCESSOR_SHORT = {"goa": "GoA", "moa": "MoA", "reasoning": "Reasoning"}
SCHEME_MARKERS = {"io": "o", "cot": "s", "sc_cot": "D", "tot": "^", "agot": "*"}
MAX_METHODS_PER_DATASET_FIGURE = 6
DATASET_LABELS = {"gpqa": "GPQA", "hotpotqa": "HotpotQA", "morehopqa": "MoreHopQA", "hybridqa": "HybridQA",
                  "game24": "Game of 24", "crosswords": "Crosswords"}


def split_method(method: str) -> tuple[str | None, str]:
    """"agot-goa" -> ("agot", "goa");  "goa" -> (None, "goa")."""
    if "-" in method:
        scheme, processor = method.split("-", 1)
        return scheme, processor
    return None, method


def color_of(method: str, methods: list[str]) -> str:
    processor = split_method(method)[1]
    if processor in METHOD_COLORS:
        return METHOD_COLORS[processor]
    extras = [m for m in methods if m not in METHOD_COLORS]
    return FALLBACK_COLORS[extras.index(method) % len(FALLBACK_COLORS)]


def label_of(method: str) -> str:
    scheme, processor = split_method(method)
    if scheme is not None:
        return f"{SCHEME_LABELS.get(scheme, scheme)} · {PROCESSOR_SHORT.get(processor, processor)}"
    return METHOD_LABELS.get(method, method)


def marker_of(method: str) -> str:
    return SCHEME_MARKERS.get(split_method(method)[0], "o")


def style_axes(ax, grid_axis: str = "y") -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
    ax.grid(axis=grid_axis, color=GRIDLINE, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)


def new_figure(width: float, height: float, ncols: int = 1):
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), facecolor=SURFACE)
    return fig, axes


def finish(fig, path: Path, title: str, subtitle: str = "", has_legend: bool = False) -> None:
    """Title + subtitle in a fixed band at the top (measured in inches, so it works for any figure height)."""
    height = fig.get_figheight()
    fig.text(0.01, 1 - 0.12 / height, title, ha="left", va="top", fontsize=12, fontweight="bold", color=INK_PRIMARY)
    if subtitle:
        fig.text(0.01, 1 - 0.42 / height, subtitle, ha="left", va="top", fontsize=9, color=INK_SECONDARY)
    # tight_layout already makes room for a legend placed above the axes, so it adds only a small gap here
    header_inches = 0.5 + (0.25 * (subtitle.count(chr(10)) + 1) if subtitle else 0.0) + (0.05 if has_legend else 0.0)
    fig.tight_layout(rect=(0, 0, 1, 1 - header_inches / height))
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def seconds_label(value: float) -> str:
    return f"{value:.0f}s" if value >= 10 else f"{value:.1f}s" if value >= 1 else f"{value:.2f}s"


def legend(ax, **kwargs) -> None:
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_SECONDARY, **kwargs)


# =========================================================
# FIGURES
# =========================================================
def plot_accuracy_by_dataset(metrics: dict, path: Path) -> None:
    methods, datasets = metrics["methods"], metrics["datasets"]
    groups = datasets + ["macro"]
    fig, ax = new_figure(max(7.5, 1.3 * len(groups) + 2), 4.2)
    style_axes(ax)
    width = 0.8 / len(methods)
    for index, method in enumerate(methods):
        values, lower, upper = [], [], []
        for group in groups:
            if group == "macro":
                accuracy, ci = metrics["overall"][method]["macro_accuracy"], None
            else:
                entry = metrics["per_dataset"][method].get(group) or {}
                accuracy, ci = entry.get("accuracy"), entry.get("accuracy_ci95")
            accuracy = accuracy or 0.0
            values.append(accuracy)
            lower.append(accuracy - ci[0] if ci else 0.0)
            upper.append(ci[1] - accuracy if ci else 0.0)
        positions = [g + (index - (len(methods) - 1) / 2) * width for g in range(len(groups))]
        ax.bar(positions, values, width=width, color=color_of(method, methods), edgecolor=SURFACE, linewidth=1.5,
               label=label_of(method), zorder=2)
        ax.errorbar(positions, values, yerr=[lower, upper], fmt="none", ecolor=INK_SECONDARY, elinewidth=1, capsize=2, zorder=3)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([DATASET_LABELS.get(g, "Macro average" if g == "macro" else g) for g in groups])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy (primary score)")
    legend(ax, loc="lower left", ncols=len(methods), bbox_to_anchor=(0, 1.0), borderaxespad=0.3)
    finish(fig, path, "Accuracy by dataset", "Mean primary score per item; whiskers show the 95% bootstrap CI.", has_legend=True)


def plot_latency_by_dataset(records: list[dict], metrics: dict, path: Path) -> None:
    methods, datasets = metrics["methods"], metrics["datasets"]
    fig, ax = new_figure(max(7.5, 1.3 * len(datasets) + 2), 4.2)
    style_axes(ax)
    width = 0.8 / len(methods)
    for index, method in enumerate(methods):
        data, positions = [], []
        for group, dataset in enumerate(datasets):
            values = [r["latency"] for r in records if r["method"] == method and r["dataset"] == dataset and r["latency"] > 0]
            if values:
                data.append(values)
                positions.append(group + (index - (len(methods) - 1) / 2) * width)
        if not data:
            continue
        color = color_of(method, methods)
        box = ax.boxplot(data, positions=positions, widths=width * 0.85, patch_artist=True, showfliers=True,
                         medianprops={"color": SURFACE, "linewidth": 1.5},
                         whiskerprops={"color": color, "linewidth": 1}, capprops={"color": color, "linewidth": 1},
                         flierprops={"marker": "o", "markersize": 3, "markerfacecolor": color, "markeredgecolor": SURFACE})
        for patch in box["boxes"]:
            patch.set(facecolor=color, edgecolor=color)
        ax.plot([], [], color=color, linewidth=6, label=label_of(method))
    ax.set_yscale("log")
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels([DATASET_LABELS.get(d, d) for d in datasets])
    ax.set_ylabel("Seconds per question (log scale)")
    legend(ax, loc="lower left", ncols=len(methods), bbox_to_anchor=(0, 1.0), borderaxespad=0.3)
    finish(fig, path, "Latency by dataset", "Wall-clock time to answer one question; boxes show the quartiles, the white line the median.",
           has_legend=True)


def plot_accuracy_vs_latency(metrics: dict, path: Path) -> None:
    methods = metrics["methods"]
    fig, ax = new_figure(6.5, 4.5)
    style_axes(ax, grid_axis="both")
    for method in methods:
        color = color_of(method, methods)
        for dataset, entry in metrics["per_dataset"][method].items():
            if entry.get("latency_mean_s"):
                ax.scatter(entry["latency_mean_s"], entry["accuracy"] or 0, s=28, color=color, alpha=0.35,
                           marker=marker_of(method), edgecolors=SURFACE, linewidths=1, zorder=2)
        overall = metrics["overall"][method]
        if overall.get("latency_mean_s"):
            x, y = overall["latency_mean_s"], overall["macro_accuracy"] or 0
            ax.scatter(x, y, s=90, color=color, marker=marker_of(method), edgecolors=SURFACE, linewidths=2, zorder=3,
                       label=label_of(method))
            ax.annotate(label_of(method), (x, y), xytext=(8, 6), textcoords="offset points", fontsize=9, color=INK_PRIMARY)
    ax.set_xscale("log")
    ax.set_xlabel("Mean seconds per question (log scale)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(-0.02, 1.05)
    legend(ax, loc="lower left", ncols=min(len(methods), 3), bbox_to_anchor=(0, 1.0), borderaxespad=0.3)
    finish(fig, path, "Accuracy vs latency", "Large points: macro accuracy over all datasets. Faint points: one dataset each.\n"
           "Up and left is better.", has_legend=True)


def plot_cost(metrics: dict, path: Path) -> None:
    methods = metrics["methods"]
    fig, (left, right) = new_figure(9, max(3.6, 0.32 * len(methods) + 1.5), ncols=2)
    colors = [color_of(m, methods) for m in methods]
    labels = [label_of(m) for m in methods]
    for ax, key, title in [(left, "total_tokens_mean", "Tokens per question"), (right, "llm_calls_mean", "LLM calls per question")]:
        style_axes(ax, grid_axis="x")
        values = [metrics["overall"][m].get(key) or 0 for m in methods]
        ax.barh(labels, values, color=colors, edgecolor=SURFACE, linewidth=1.5, height=0.55)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=10, color=INK_PRIMARY)
        for y, value in enumerate(values):
            ax.annotate(f"{value:,.0f}" if value >= 10 else f"{value:.1f}", (value, y), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=9, color=INK_SECONDARY)
        ax.margins(x=0.18)
    finish(fig, path, "Cost per question", "Mean over all datasets (prompt + completion tokens).")


def plot_stage_latency(metrics: dict, path: Path) -> bool:
    methods = [m for m in metrics["methods"] if len(metrics["overall"][m].get("stage_latency_mean_s") or {}) > 1]
    if not methods:
        return False
    fig, axes = new_figure(4.6 * len(methods), 3.6, ncols=len(methods))
    axes = axes if len(methods) > 1 else [axes]
    for ax, method in zip(axes, methods):
        style_axes(ax, grid_axis="x")
        stages = metrics["overall"][method]["stage_latency_mean_s"]
        names, values = list(stages), [stages[name] or 0 for name in stages]
        ax.barh(names, values, color=color_of(method, metrics["methods"]), edgecolor=SURFACE, linewidth=1.5, height=0.55)
        ax.invert_yaxis()
        ax.set_title(label_of(method), loc="left", fontsize=10, color=INK_PRIMARY)
        ax.set_xlabel("Mean seconds")
        for y, value in enumerate(values):
            ax.annotate(seconds_label(value), (value, y), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=9, color=INK_SECONDARY)
        ax.margins(x=0.2)
    finish(fig, path, "Where the time goes", "Mean seconds per pipeline stage, in pipeline order.")
    return True


def horizontal_bars(ax, methods: list[str], values: list, title: str, value_format) -> None:
    """One bar per method (colour = method / processor), the value written at the end of the bar."""
    style_axes(ax, grid_axis="x")
    shown = [value or 0 for value in values]
    ax.barh([label_of(m) for m in methods], shown, color=[color_of(m, methods) for m in methods],
            edgecolor=SURFACE, linewidth=1.5, height=0.55)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontsize=10, color=INK_PRIMARY)
    for y, value in enumerate(values):
        ax.annotate("n/a" if value is None else value_format(value), (value or 0, y), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK_SECONDARY)
    ax.margins(x=0.22)


def plot_reliability(metrics: dict, path: Path) -> None:
    methods = metrics["methods"]
    fig, (left, right) = new_figure(9, max(3.6, 0.32 * len(methods) + 1.5), ncols=2)
    for ax, key, title in [(left, "success_rate", "Success rate"), (right, "first_try_success_rate", "First-try success rate")]:
        horizontal_bars(ax, methods, [metrics["overall"][m].get(key) for m in methods], title, lambda v: f"{v:.0%}")
        ax.set_xlim(0, 1.15)
    finish(fig, path, "Reliability", "Success: no crash and a readable answer. First try: success with no retry of any kind\n"
           "(JSON repair, truncation, HTTP, scoring) and no fallback.")


def plot_server_metrics(metrics: dict, path: Path) -> bool:
    methods = [m for m in metrics["methods"] if metrics["overall"][m].get("server")]
    if not methods:
        return False
    server = {m: metrics["overall"][m]["server"] for m in methods}
    fig, axes = new_figure(13, max(3.6, 0.32 * len(methods) + 1.5), ncols=3)
    horizontal_bars(axes[0], methods, [server[m].get("ttft_mean_s") for m in methods], "Time to first token (s)", seconds_label)
    horizontal_bars(axes[1], methods, [None if server[m].get("tpot_mean_s") is None else server[m]["tpot_mean_s"] * 1000
                                       for m in methods], "Time per output token (ms)", lambda v: f"{v:.1f}")
    horizontal_bars(axes[2], methods, [server[m].get("generation_throughput_tok_s") for m in methods],
                    "Generation throughput (tokens/s)", lambda v: f"{v:,.0f}")
    for ax in axes[1:]:
        ax.set_yticklabels([])
    finish(fig, path, "Server metrics (vLLM)", "Averages over every LLM request the method made (read from the vLLM /metrics endpoint).")
    return True


def make_all_plots(records: list[dict], metrics: dict, out_dir: Path, show_progress: bool = False) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    few_methods = len(metrics["methods"]) <= MAX_METHODS_PER_DATASET_FIGURE
    jobs = [
        ("accuracy_by_dataset.png", lambda p: plot_accuracy_by_dataset(metrics, p) if few_methods else False),
        ("latency_by_dataset.png", lambda p: plot_latency_by_dataset(records, metrics, p) if few_methods else False),
        ("accuracy_vs_latency.png", lambda p: plot_accuracy_vs_latency(metrics, p)),
        ("cost_per_item.png", lambda p: plot_cost(metrics, p)),
        ("stage_latency.png", lambda p: plot_stage_latency(metrics, p) if few_methods else False),
        ("reliability.png", lambda p: plot_reliability(metrics, p)),
        ("server_metrics.png", lambda p: plot_server_metrics(metrics, p)),
    ]
    for name, job in tqdm(jobs, desc="Drawing figures", unit="figure", leave=False, disable=not show_progress):
        if job(out_dir / name) is not False:
            written.append(out_dir / name)
    return written
