"""
comparison.md: the numbers behind every figure, as tables (one per metric, methods x models).
"""
from pathlib import Path

from services.diagrams.metric_catalog import METRICS
from services.diagrams.run_loader import Run, all_methods, get_value


def comparison_markdown(runs: list[Run], figures: list[Path]) -> str:
    methods = all_methods(runs)
    lines = ["# Run comparison", "", "| Run label | Experiment | Model checkpoint | Directory |", "|---|---|---|---|"]
    for run in runs:
        model = run.metrics.get("model") or run.config.get("model") or {}
        lines.append(f"| {run.label} | {run.experiment or '-'} | {model.get('checkpoint') or '-'} | {run.path} |")

    for metric in METRICS:
        cells = {(run.label, m): get_value(run.overall(m), metric.key) for run in runs for m in methods}
        if all(value is None for value in cells.values()):
            continue
        lines += ["", f"## {metric.title} ({'higher' if metric.higher_is_better else 'lower'} is better)", "",
                  "| Method | " + " | ".join(run.label for run in runs) + " |", "|---|" + "---|" * len(runs)]
        for method in methods:
            row = ["-" if cells[(run.label, method)] is None else metric.fmt(cells[(run.label, method)] * metric.scale)
                   for run in runs]
            lines.append(f"| {method} | " + " | ".join(row) + " |")

    lines += ["", "## Figures", ""] + [f"- `{path.name}`" for path in figures]
    return "\n".join(lines) + "\n"
