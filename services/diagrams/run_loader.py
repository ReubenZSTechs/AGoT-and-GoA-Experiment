"""
Reading finished runs.

A run directory (written by experiments/evaluation/runner.py) contains:
    config.json          the arguments, the experiment name and the model ({"label", "checkpoint", ...})
    metrics.json         every aggregated metric (experiments/evaluation/metrics.py)
    predictions/*.jsonl  one record per (method, question), used here for distributions (box plots)

Each run becomes a `Run`. Its LABEL is what the figures call it, chosen in this order:
    1. the --labels given on the command line
    2. the --model-label the run was started with (or the checkpoint name vLLM reported)
    3. the run directory's name
If two runs end up with the same label (e.g. one model, two experiments), the directory name is added.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from experiments.evaluation.runner import read_records


@dataclass
class Run:
    label: str
    path: Path
    experiment: str                     # "agenticcore" | "thoughtcore" | "" (older runs)
    config: dict
    metrics: dict
    records: list[dict] = field(default_factory=list)

    @property
    def methods(self) -> list[str]:
        return self.metrics.get("methods", [])

    def overall(self, method: str) -> dict:
        return self.metrics.get("overall", {}).get(method) or {}


def load_run(path: Path, label: Optional[str] = None, with_records: bool = True) -> Run:
    path = Path(path)
    metrics_file, config_file = path / "metrics.json", path / "config.json"
    if not metrics_file.exists():
        raise SystemExit(f"{path} has no metrics.json; build it first with --report-only {path}")
    config = json.loads(config_file.read_text(encoding="utf-8")) if config_file.exists() else {}
    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    model = metrics.get("model") or config.get("model") or {}
    return Run(
        label=label or model.get("label") or path.name,
        path=path,
        experiment=config.get("experiment", ""),
        config=config,
        metrics=metrics,
        records=read_records(path) if with_records else [],
    )


def load_runs(paths: list[str], labels: Optional[list[str]] = None) -> list[Run]:
    if labels and len(labels) != len(paths):
        raise SystemExit(f"--labels needs one label per run ({len(paths)}), got {len(labels)}")
    runs = [load_run(Path(path), labels[i] if labels else None) for i, path in enumerate(paths)]
    counts: dict[str, int] = {}
    for run in runs:
        counts[run.label] = counts.get(run.label, 0) + 1
    for run in runs:
        if counts[run.label] > 1:
            run.label = f"{run.label} ({run.path.name})"
    return runs


def all_methods(runs: list[Run]) -> list[str]:
    """Every method of every run, in first-seen order."""
    methods: list[str] = []
    for run in runs:
        methods += [m for m in run.methods if m not in methods]
    return methods


def get_value(metrics: dict, key: str):
    """Read a dotted key: "server.ttft_mean_s" -> metrics["server"]["ttft_mean_s"] (None when missing)."""
    value = metrics
    for part in key.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value
