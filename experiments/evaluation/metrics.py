"""
From per-item records to the experiment's metrics.

One record = one method on one question (written by experiments/evaluation/runner.py):
    {"method", "dataset", "id", "prediction", "confidence", "scores": {"score", ...}, "latency", "timings",
     "usage": {"calls", "prompt_tokens", "completion_tokens", "retries": {...}, "truncated_calls", ...},
     "errors", "failed", "server": {vLLM metrics of this question} | None, "structure": {...}}

Every metric is defined in docs/metrics.md. In short:

PRIMARY
    accuracy        mean of scores["score"] (the dataset's primary measure), with a 95% bootstrap CI
    latency         wall-clock seconds per question: mean, median, p95

RELIABILITY       did the method work, and did it work the FIRST time?
    success_rate               no crash AND an answer could be read
    first_try_success_rate     success with zero retries of any kind and no fallback warning
    retry_rate, retries_mean   how often / how many extra attempts (json_repair, truncation, http, scoring)
    truncation_rate            share of LLM calls that stopped at max_tokens
    fallback_rate              share of questions where a pipeline step failed and a fallback was used

CALIBRATION       is the reported confidence honest?
    mean_confidence, brier_score, ece (expected calibration error, 10 bins), overconfidence

EFFICIENCY
    tokens and LLM calls per question, accuracy per 1K tokens, accuracy per minute,
    client tokens/second, mean seconds per pipeline stage

SERVER (vLLM /metrics, see pipelines/main/core/observability/vllm_metrics.py)
    TTFT, time per output token, end-to-end, queue, prefill and decode time (request-weighted averages),
    generation / prompt throughput (tokens per second), prefix-cache hit rate

STRUCTURE (ThoughtCore)  mean of every number in record["structure"] (thoughts, processor runs, ...)

COMPARISONS       paired, on the same questions: mean difference + CI, wins/ties/losses, exact McNemar p-value
"""
import math
import random
import statistics
from collections import Counter, defaultdict

from tqdm import tqdm

BOOTSTRAP_SAMPLES = 2000
CALIBRATION_BINS = 10
SERVER_HISTOGRAMS = ("ttft", "tpot", "e2e", "queue", "prefill", "decode")


# =========================================================
# SMALL HELPERS
# =========================================================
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


def ratio(numerator: float, denominator: float, digits: int = 4) -> float | None:
    return round(numerator / denominator, digits) if denominator else None


# =========================================================
# RELIABILITY
# =========================================================
def answer_parsed(record: dict) -> bool:
    """The scorer's "parsed" flag when it has one (GPQA, Game of 24, Crosswords), else: a non-empty answer."""
    scores = record.get("scores") or {}
    if "parsed" in scores:
        return bool(scores["parsed"])
    return bool(str(record.get("prediction") or "").strip())


def retries_of(record: dict) -> dict[str, int]:
    return (record.get("usage") or {}).get("retries") or {}


def succeeded(record: dict) -> bool:
    """The method finished without crashing and gave an answer the scorer could read."""
    return not record.get("failed") and answer_parsed(record)


def first_try_success(record: dict) -> bool:
    """
    Success WITHOUT any retry: no JSON repair, no truncation retry, no HTTP retry, no scoring retry,
    and no fallback warning (no pipeline step failed and was replaced). This is the "task success
    rate without retry".
    """
    return succeeded(record) and sum(retries_of(record).values()) == 0 and not record.get("errors")


def reliability(records: list[dict]) -> dict:
    kinds = sorted({kind for record in records for kind in retries_of(record)})
    calls = sum((record.get("usage") or {}).get("calls", 0) for record in records)
    return {
        "success_rate": mean([float(succeeded(r)) for r in records]),
        "first_try_success_rate": mean([float(first_try_success(r)) for r in records]),
        "answer_parse_rate": mean([float(answer_parsed(r)) for r in records]),
        "retry_rate": mean([float(sum(retries_of(r).values()) > 0) for r in records]),
        "retries_mean": {kind: mean([retries_of(r).get(kind, 0) for r in records]) for kind in kinds},
        "truncation_rate": ratio(sum((r.get("usage") or {}).get("truncated_calls", 0) for r in records), calls),
        "failed_call_rate": ratio(sum((r.get("usage") or {}).get("failed_calls", 0) for r in records), calls),
        "fallback_rate": mean([float(bool(r.get("errors")) and not r.get("failed")) for r in records]),
    }


# =========================================================
# CALIBRATION
# =========================================================
def calibration(records: list[dict]) -> dict:
    """
    Compares the method's confidence (0..1) with its score on the questions where it gave one.

        brier_score     mean of (confidence - score)^2            0 = perfect, lower is better
        ece             split the questions into 10 confidence bins; in each bin compare the mean
                        confidence with the accuracy; ECE = weighted mean of the gaps   (lower is better)
        overconfidence  mean confidence - accuracy               > 0 means the method is too sure
    """
    pairs = [(float(r["confidence"]), r["scores"]["score"]) for r in records
             if not r.get("failed") and isinstance(r.get("confidence"), (int, float))]
    if not pairs:
        return {"mean_confidence": None, "brier_score": None, "ece": None, "overconfidence": None, "n_with_confidence": 0}
    bins = defaultdict(list)
    for confidence, score in pairs:
        bins[min(int(confidence * CALIBRATION_BINS), CALIBRATION_BINS - 1)].append((confidence, score))
    ece = sum(len(items) / len(pairs) * abs(statistics.fmean(c for c, _ in items) - statistics.fmean(s for _, s in items))
              for items in bins.values())
    return {
        "mean_confidence": mean([c for c, _ in pairs]),
        "brier_score": mean([(c - s) ** 2 for c, s in pairs]),
        "ece": round(ece, 4),
        "overconfidence": round(statistics.fmean(c for c, _ in pairs) - statistics.fmean(s for _, s in pairs), 4),
        "n_with_confidence": len(pairs),
    }


# =========================================================
# SERVER (vLLM) METRICS
# =========================================================
def server_summary(records: list[dict]) -> dict | None:
    """
    Averages of the per-question vLLM metrics.

    "<x>_mean_s" is REQUEST-weighted: total seconds of all requests / number of requests, i.e. the
    average over every LLM request the method made (a question with 40 requests counts 40 times).
    "<x>_question_median_s / _p95_s" describe the per-question means instead.
    """
    rows = [r["server"] for r in records if r.get("server")]
    if not rows:
        return None
    summary: dict = {"n_questions": len(rows), "requests_mean": mean([row["requests"] for row in rows if row.get("requests") is not None])}
    for key in SERVER_HISTOGRAMS:
        total = sum(row.get(f"{key}_sum_s") or 0.0 for row in rows)
        count = sum(row.get(f"{key}_count") or 0 for row in rows)
        per_question = [row[f"{key}_mean_s"] for row in rows if row.get(f"{key}_mean_s") is not None]
        summary[f"{key}_mean_s"] = ratio(total, count, 5)
        summary[f"{key}_question_median_s"] = percentile(per_question, 0.5)
        summary[f"{key}_question_p95_s"] = percentile(per_question, 0.95)
    summary["generation_throughput_tok_s"] = mean([row["generation_throughput_tok_s"] for row in rows
                                                   if row.get("generation_throughput_tok_s") is not None])
    summary["prompt_throughput_tok_s"] = mean([row["prompt_throughput_tok_s"] for row in rows
                                               if row.get("prompt_throughput_tok_s") is not None])
    summary["prefix_cache_hit_rate"] = ratio(sum(row.get("prefix_cache_hits") or 0 for row in rows),
                                             sum(row.get("prefix_cache_queries") or 0 for row in rows))
    summary["preemptions_total"] = sum(row.get("preemptions") or 0 for row in rows)
    return summary


# =========================================================
# STRUCTURE (ThoughtCore: thoughts, processor runs, nested graphs, ...)
# =========================================================
def structure_summary(records: list[dict]) -> dict:
    """Mean of every number (or true/false) the pipelines put in record["structure"]."""
    values = defaultdict(list)
    for record in records:
        for key, value in (record.get("structure") or {}).items():
            if isinstance(value, bool):
                values[key].append(float(value))
            elif isinstance(value, (int, float)):
                values[key].append(value)
    return {f"{key}_mean": mean(items) for key, items in sorted(values.items())}


# =========================================================
# ONE GROUP OF RECORDS
# =========================================================
def summarize(records: list[dict]) -> dict:
    """Metrics for one group of records (e.g. one method on one dataset)."""
    scores = [record["scores"]["score"] for record in records]
    latencies = [record["latency"] for record in records]
    usage = [record.get("usage") or {} for record in records]
    total_tokens = [u.get("total_tokens", 0) for u in usage]

    secondary_keys = sorted({key for record in records for key in record["scores"] if key != "score"})
    accuracy = mean(scores)
    mean_tokens = mean(total_tokens)
    mean_latency = mean(latencies)

    stage_totals = defaultdict(list)
    for record in records:
        for stage, seconds in (record.get("timings") or {}).items():
            stage_totals[stage].append(seconds)

    return {
        "n": len(records),
        "accuracy": accuracy,
        "accuracy_ci95": bootstrap_ci(scores),
        **{key: mean([record["scores"].get(key, 0.0) for record in records]) for key in secondary_keys},
        # latency
        "latency_mean_s": mean_latency,
        "latency_median_s": percentile(latencies, 0.5),
        "latency_p95_s": percentile(latencies, 0.95),
        "latency_min_s": min(latencies) if latencies else None,
        "latency_max_s": max(latencies) if latencies else None,
        # cost and efficiency
        "prompt_tokens_mean": mean([u.get("prompt_tokens", 0) for u in usage]),
        "completion_tokens_mean": mean([u.get("completion_tokens", 0) for u in usage]),
        "total_tokens_mean": mean_tokens,
        "llm_calls_mean": mean([u.get("calls", 0) for u in usage]),
        "accuracy_per_1k_tokens": round(accuracy / (mean_tokens / 1000), 4) if accuracy is not None and mean_tokens else None,
        "accuracy_per_minute": round(accuracy / (mean_latency / 60), 4) if accuracy is not None and mean_latency else None,
        "client_tokens_per_second": mean([u.get("completion_tokens", 0) / r["latency"]
                                          for u, r in zip(usage, records) if r["latency"] > 0 and not r.get("failed")]),
        "stage_latency_mean_s": {stage: mean(values) for stage, values in stage_totals.items()},
        # reliability (failure_rate / warning_rate kept for older reports)
        "failure_rate": mean([float(record.get("failed", False)) for record in records]),
        "warning_rate": mean([float(bool(record.get("errors"))) for record in records]),
        **reliability(records),
        "calibration": calibration(records),
        "server": server_summary(records),
        "structure": structure_summary(records),
    }


def goa_graph_stats(records: list[dict]) -> dict:
    goa = [record for record in records if record["method"] == "goa" and not record.get("failed")]
    if not goa:
        return {}
    extras = [record.get("extras") or {} for record in goa]
    selections = Counter(role for extra in extras for role in extra.get("selected_agents") or [])
    return {
        "pruned_agents_mean": mean([len(extra.get("pruned_agents") or []) for extra in extras]),
        "graph_size_mean": mean([len(extra.get("ranking") or []) for extra in extras]),
        "agent_selection_frequency": dict(selections.most_common()),
    }


# =========================================================
# PAIRED COMPARISONS
# =========================================================
def mcnemar_exact_p(wins: int, losses: int) -> float | None:
    """
    Exact two-sided McNemar test on the discordant pairs (= a sign test).

    Only the questions where the two methods DIFFER carry information. If both methods were equally
    good, each of those n questions would be a win with probability 1/2, so the number of wins
    follows Binomial(n, 1/2). The p-value is the chance of a split at least this uneven.
    (For partial scores, e.g. crossword word accuracy, "win" means a strictly higher score.)
    """
    n = wins + losses
    if n == 0:
        return None
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 5)


def paired_comparison(records: list[dict], method_a: str, method_b: str) -> dict | None:
    """Compare two methods on the items both answered: mean(score_a - score_b) with a bootstrap CI."""
    by_key = defaultdict(dict)
    for record in records:
        by_key[(record["dataset"], record["id"])][record["method"]] = record["scores"]["score"]
    pairs = [(scores[method_a], scores[method_b]) for scores in by_key.values() if method_a in scores and method_b in scores]
    if not pairs:
        return None
    differences = [a - b for a, b in pairs]
    wins, losses = sum(a > b for a, b in pairs), sum(a < b for a, b in pairs)
    return {
        "n": len(pairs),
        "accuracy_difference": mean(differences),
        "difference_ci95": bootstrap_ci(differences),
        "wins": wins,
        "ties": sum(a == b for a, b in pairs),
        "losses": losses,
        "mcnemar_p": mcnemar_exact_p(wins, losses),
    }


# =========================================================
# EVERYTHING
# =========================================================
def compute_metrics(records: list[dict], methods: list[str], datasets: list[str],
                    comparisons: list[tuple[str, str]] | None = None, show_progress: bool = False) -> dict:
    methods = [m for m in methods if any(r["method"] == m for r in records)]
    datasets = [d for d in datasets if any(r["dataset"] == d for r in records)]

    groups = [(m, d) for m in methods for d in datasets if any(r["method"] == m and r["dataset"] == d for r in records)]
    per_dataset = {method: {} for method in methods}
    for method, dataset in tqdm(groups, desc="Computing metrics", unit="group", leave=False, disable=not show_progress):
        per_dataset[method][dataset] = summarize([r for r in records if r["method"] == method and r["dataset"] == dataset])

    overall = {}
    for method in methods:
        summary = summarize([r for r in records if r["method"] == method])
        dataset_accuracies = [values["accuracy"] for values in per_dataset[method].values() if values["accuracy"] is not None]
        summary["macro_accuracy"] = mean(dataset_accuracies)     # each dataset weighs the same
        summary["micro_accuracy"] = summary.pop("accuracy")      # each item weighs the same
        overall[method] = summary

    paired = {}
    for first, second in comparisons or []:
        if first in methods and second in methods:
            paired[f"{first}_vs_{second}"] = {
                "overall": paired_comparison(records, first, second),
                **{dataset: paired_comparison([r for r in records if r["dataset"] == dataset], first, second) for dataset in datasets},
            }

    return {
        "methods": methods,
        "datasets": datasets,
        "overall": overall,
        "per_dataset": per_dataset,
        "paired_comparisons": paired,
        "goa_graph": goa_graph_stats(records),
    }


# =========================================================
# summary.md
# =========================================================
def fmt(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(row) + " |" for row in rows]


def summary_markdown(metrics: dict, title: str = "Results") -> str:
    """A human-readable version of the headline numbers (every figure's numbers are in here too)."""
    overall = metrics["overall"]
    lines = [f"# {title}", "", "## Overall", ""]
    lines += table(["Method", "Macro acc.", "Micro acc.", "Mean latency (s)", "p95 latency (s)", "Tokens / item",
                    "LLM calls / item", "Failures"],
                   [[m, fmt(v["macro_accuracy"]), fmt(v["micro_accuracy"]), fmt(v["latency_mean_s"], 1),
                     fmt(v["latency_p95_s"], 1), fmt(v["total_tokens_mean"], 0), fmt(v["llm_calls_mean"], 1),
                     fmt(v["failure_rate"], 2)] for m, v in overall.items()])

    lines += ["", "## Accuracy by dataset (95% CI)", ""]
    rows = []
    for dataset in metrics["datasets"]:
        cells = [dataset]
        for method in metrics["methods"]:
            values = metrics["per_dataset"][method].get(dataset)
            if not values:
                cells.append("-")
                continue
            ci = values["accuracy_ci95"]
            cells.append(f"{fmt(values['accuracy'])}" + (f" [{fmt(ci[0], 2)}, {fmt(ci[1], 2)}]" if ci else "") + f" (n={values['n']})")
        rows.append(cells)
    lines += table(["Dataset"] + metrics["methods"], rows)

    lines += ["", "## Mean latency by dataset (s)", ""]
    lines += table(["Dataset"] + metrics["methods"],
                   [[d] + [fmt((metrics["per_dataset"][m].get(d) or {}).get("latency_mean_s"), 1) for m in metrics["methods"]]
                    for d in metrics["datasets"]])

    lines += ["", "## Reliability and calibration", ""]
    lines += table(["Method", "Success", "First-try success", "Retry rate", "Truncated calls", "Fallbacks",
                    "Mean confidence", "Brier", "ECE"],
                   [[m, fmt(v["success_rate"], 2), fmt(v["first_try_success_rate"], 2), fmt(v["retry_rate"], 2),
                     fmt(v["truncation_rate"], 3), fmt(v["fallback_rate"], 2), fmt(v["calibration"]["mean_confidence"], 2),
                     fmt(v["calibration"]["brier_score"]), fmt(v["calibration"]["ece"])] for m, v in overall.items()])

    if any(v.get("server") for v in overall.values()):
        lines += ["", "## Server metrics (vLLM, averaged over every LLM request)", ""]
        rows = []
        for m, v in overall.items():
            s = v.get("server") or {}
            rows.append([m, fmt(s.get("ttft_mean_s")), fmt(s.get("ttft_question_p95_s")), fmt((s.get("tpot_mean_s") or 0) * 1000
                         if s.get("tpot_mean_s") is not None else None, 1), fmt(s.get("e2e_mean_s"), 2),
                         fmt(s.get("queue_mean_s")), fmt(s.get("generation_throughput_tok_s"), 1),
                         fmt(s.get("prefix_cache_hit_rate"), 2)])
        lines += table(["Method", "TTFT (s)", "TTFT p95 (s, per question)", "Time per output token (ms)", "Request e2e (s)",
                        "Queue (s)", "Generation throughput (tok/s)", "Prefix-cache hit rate"], rows)

    structured = {m: v["structure"] for m, v in overall.items() if v.get("structure")}
    if structured:
        keys = sorted({key for values in structured.values() for key in values})
        lines += ["", "## Thought structure (mean per question)", ""]
        lines += table(["Method"] + [key.removesuffix("_mean") for key in keys],
                       [[m] + [fmt(values.get(key), 2) for key in keys] for m, values in structured.items()])

    if metrics["paired_comparisons"]:
        lines += ["", "## Paired comparisons (same items)", ""]
        rows = []
        for name, comparison in metrics["paired_comparisons"].items():
            result = comparison["overall"]
            if result:
                ci = result["difference_ci95"]
                rows.append([name.replace("_vs_", " vs "), fmt(result["accuracy_difference"]),
                             "-" if not ci else f"[{fmt(ci[0])}, {fmt(ci[1])}]",
                             f"{result['wins']} / {result['ties']} / {result['losses']}", fmt(result["mcnemar_p"], 4)])
        lines += table(["Comparison", "Accuracy difference", "95% CI", "Wins / ties / losses", "McNemar p"], rows)
    return "\n".join(lines) + "\n"
