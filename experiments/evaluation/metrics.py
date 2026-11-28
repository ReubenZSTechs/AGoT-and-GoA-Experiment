"""
From per-item records to the experiment's metrics.

One record = one method on one example (see experiments/test_run_agenticcore.py):
    {"method", "dataset", "id", "scores": {"score", ...}, "latency", "timings", "usage", "failed", ...}

PRIMARY metrics
    accuracy   mean of scores["score"] (the dataset's primary measure), with a 95% bootstrap CI
    latency    wall-clock seconds per question: mean, median, p95

SECONDARY metrics
    every other score key (f1, letter_acc, solved, parsed, ...), tokens (prompt / completion / total),
    LLM calls, failure rate, accuracy per 1K tokens, mean seconds per pipeline stage,
    GoA graph statistics (pruned agents, agent selection frequency),
    paired comparisons between methods on the same items (difference + CI, win/tie/loss).
"""
import random
import statistics
from collections import Counter, defaultdict

from tqdm import tqdm

BOOTSTRAP_SAMPLES = 2000


def mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = int(position), min(int(position) + 1, len(ordered) - 1)
    return round(ordered[low] + (ordered[high] - ordered[low]) * (position - low), 4)


def bootstrap_ci(values: list[float], seed: int = 0) -> list[float] | None:
    """95% percentile bootstrap interval of the mean."""
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(BOOTSTRAP_SAMPLES))
    return [round(means[int(0.025 * BOOTSTRAP_SAMPLES)], 4), round(means[int(0.975 * BOOTSTRAP_SAMPLES) - 1], 4)]


def summarize(records: list[dict]) -> dict:
    """Metrics for one group of records (e.g. one method on one dataset)."""
    scores = [record["scores"]["score"] for record in records]
    latencies = [record["latency"] for record in records]
    usage = [record.get("usage") or {} for record in records]
    total_tokens = [u.get("total_tokens", 0) for u in usage]

    secondary_keys = sorted({key for record in records for key in record["scores"] if key != "score"})
    accuracy = mean(scores)
    mean_tokens = mean(total_tokens)

    stage_totals = defaultdict(list)
    for record in records:
        for stage, seconds in (record.get("timings") or {}).items():
            stage_totals[stage].append(seconds)

    return {
        "n": len(records),
        "accuracy": accuracy,
        "accuracy_ci95": bootstrap_ci(scores),
        **{key: mean([record["scores"].get(key, 0.0) for record in records]) for key in secondary_keys},
        "latency_mean_s": mean(latencies),
        "latency_median_s": percentile(latencies, 0.5),
        "latency_p95_s": percentile(latencies, 0.95),
        "latency_min_s": min(latencies) if latencies else None,
        "latency_max_s": max(latencies) if latencies else None,
        "prompt_tokens_mean": mean([u.get("prompt_tokens", 0) for u in usage]),
        "completion_tokens_mean": mean([u.get("completion_tokens", 0) for u in usage]),
        "total_tokens_mean": mean_tokens,
        "llm_calls_mean": mean([u.get("calls", 0) for u in usage]),
        "failure_rate": mean([float(record.get("failed", False)) for record in records]),
        "warning_rate": mean([float(bool(record.get("errors"))) for record in records]),
        "accuracy_per_1k_tokens": round(accuracy / (mean_tokens / 1000), 4) if accuracy is not None and mean_tokens else None,
        "stage_latency_mean_s": {stage: mean(values) for stage, values in stage_totals.items()},
    }


def goa_graph_stats(records: list[dict]) -> dict:
    goa = [record for record in records if record["method"] == "goa" and not record.get("failed")]
    if not goa:
        return {}
    selections = Counter(role for record in goa for role in record.get("extras", {}).get("selected_agents", []))
    return {
        "pruned_agents_mean": mean([len(record["extras"].get("pruned_agents", [])) for record in goa]),
        "graph_size_mean": mean([len(record["extras"].get("ranking", [])) for record in goa]),
        "agent_selection_frequency": dict(selections.most_common()),
    }


def paired_comparison(records: list[dict], method_a: str, method_b: str) -> dict | None:
    """Compare two methods on the items both answered: mean(score_a - score_b) with a bootstrap CI."""
    by_key = defaultdict(dict)
    for record in records:
        by_key[(record["dataset"], record["id"])][record["method"]] = record["scores"]["score"]
    pairs = [(scores[method_a], scores[method_b]) for scores in by_key.values() if method_a in scores and method_b in scores]
    if not pairs:
        return None
    differences = [a - b for a, b in pairs]
    return {
        "n": len(pairs),
        "accuracy_difference": mean(differences),
        "difference_ci95": bootstrap_ci(differences),
        "wins": sum(a > b for a, b in pairs),
        "ties": sum(a == b for a, b in pairs),
        "losses": sum(a < b for a, b in pairs),
    }


def compute_metrics(records: list[dict], methods: list[str], datasets: list[str], show_progress: bool = False) -> dict:
    methods = [m for m in methods if any(r["method"] == m for r in records)]
    datasets = [d for d in datasets if any(r["dataset"] == d for r in records)]

    groups = [(m, d) for m in methods for d in datasets if any(r["method"] == m and r["dataset"] == d for r in records)]
    per_dataset = {method: {} for method in methods}
    for method, dataset in tqdm(groups, desc="Computing metrics", unit="group", leave=False, disable=not show_progress):
        per_dataset[method][dataset] = summarize([r for r in records if r["method"] == method and r["dataset"] == dataset])

    overall = {}
    for method in methods:
        method_records = [r for r in records if r["method"] == method]
        summary = summarize(method_records)
        dataset_accuracies = [values["accuracy"] for values in per_dataset[method].values() if values["accuracy"] is not None]
        summary["macro_accuracy"] = mean(dataset_accuracies)     # each dataset weighs the same
        summary["micro_accuracy"] = summary.pop("accuracy")      # each item weighs the same
        overall[method] = summary

    comparisons = {}
    for first, second in [("goa", "moa"), ("goa", "reasoning"), ("moa", "reasoning")]:
        if first in methods and second in methods:
            comparisons[f"{first}_vs_{second}"] = {
                "overall": paired_comparison(records, first, second),
                **{dataset: paired_comparison([r for r in records if r["dataset"] == dataset], first, second) for dataset in datasets},
            }

    return {
        "methods": methods,
        "datasets": datasets,
        "overall": overall,
        "per_dataset": per_dataset,
        "paired_comparisons": comparisons,
        "goa_graph": goa_graph_stats(records),
    }


def summary_markdown(metrics: dict, title: str = "AgenticCore results") -> str:
    """A small human-readable table of the headline numbers."""
    def fmt(value, digits=3):
        return "-" if value is None else f"{value:.{digits}f}"

    lines = [f"# {title}", "", "## Overall", "",
             "| Method | Macro acc. | Micro acc. | Mean latency (s) | p95 latency (s) | Tokens / item | LLM calls / item | Failures |",
             "|---|---|---|---|---|---|---|---|"]
    for method, values in metrics["overall"].items():
        lines.append(f"| {method} | {fmt(values['macro_accuracy'])} | {fmt(values['micro_accuracy'])} | "
                     f"{fmt(values['latency_mean_s'], 1)} | {fmt(values['latency_p95_s'], 1)} | "
                     f"{fmt(values['total_tokens_mean'], 0)} | {fmt(values['llm_calls_mean'], 1)} | {fmt(values['failure_rate'], 2)} |")

    lines += ["", "## Accuracy by dataset (95% CI)", "", "| Dataset | " + " | ".join(metrics["methods"]) + " |",
              "|---|" + "---|" * len(metrics["methods"])]
    for dataset in metrics["datasets"]:
        cells = []
        for method in metrics["methods"]:
            values = metrics["per_dataset"][method].get(dataset)
            if not values:
                cells.append("-")
                continue
            ci = values["accuracy_ci95"]
            cells.append(f"{fmt(values['accuracy'])}" + (f" [{fmt(ci[0], 2)}, {fmt(ci[1], 2)}]" if ci else "") + f" (n={values['n']})")
        lines.append(f"| {dataset} | " + " | ".join(cells) + " |")

    lines += ["", "## Mean latency by dataset (s)", "", "| Dataset | " + " | ".join(metrics["methods"]) + " |",
              "|---|" + "---|" * len(metrics["methods"])]
    for dataset in metrics["datasets"]:
        cells = [fmt((metrics["per_dataset"][m].get(dataset) or {}).get("latency_mean_s"), 1) for m in metrics["methods"]]
        lines.append(f"| {dataset} | " + " | ".join(cells) + " |")

    if metrics["paired_comparisons"]:
        lines += ["", "## Paired comparisons (same items)", "",
                  "| Comparison | Accuracy difference | 95% CI | Wins / ties / losses |", "|---|---|---|---|"]
        for name, comparison in metrics["paired_comparisons"].items():
            overall = comparison["overall"]
            if overall:
                ci = overall["difference_ci95"]
                lines.append(f"| {name.replace('_', ' ')} | {fmt(overall['accuracy_difference'])} | "
                             f"{'-' if not ci else f'[{fmt(ci[0])}, {fmt(ci[1])}]'} | "
                             f"{overall['wins']} / {overall['ties']} / {overall['losses']} |")
    return "\n".join(lines) + "\n"
