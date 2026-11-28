"""
AgenticCore experiment: Graph-of-Agents vs Mixture-of-Agents vs a single reasoning agent.

Research question: does GoA's graph-structured collaboration (node sampling, mutual scoring,
directed message passing, graph pooling) beat MoA's layered collaboration and a single
reasoning agent, and at what latency/token cost?

All three methods get exactly the same sampled questions, the same context (the evidence that
comes with each question; no retrieval) and the same answer-format instruction, run on the
same vLLM model, and answer in the same JSON schema. Questions run one at a time, so the
measured latency of one question is never inflated by another.

Usage (from the repository root; start the model first with `docker compose up -d llm`):

    python -m experiments.test_run_agenticcore                                # all methods, all datasets, 50 items each
    python -m experiments.test_run_agenticcore --limit 5 --datasets gpqa hotpotqa
    python -m experiments.test_run_agenticcore --methods goa reasoning --k 3 --threshold 0.05
    python -m experiments.test_run_agenticcore --resume results/agenticcore/<run_id>
    python -m experiments.test_run_agenticcore --report-only results/agenticcore/<run_id>
    python -m experiments.test_run_agenticcore --mock-llm --limit 2           # dry run without the GPU server

Output (results/ is git-ignored; GPQA questions must never be published):

    results/agenticcore/<run_id>/
        config.json               arguments, git commit, served model, sampled ids
        predictions/<method>.jsonl one line per question: prediction, gold, scores, latency, timings, usage, errors
        metrics.json              all metrics (see experiments/evaluation/metrics.py)
        summary.md                headline tables
        figures/*.png             accuracy, latency, trade-off, cost, stage-latency figures
        logs/                     per-call LLM / node logs written by pipelines/main/core/observability
"""
import argparse
import json
import logging
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from tqdm import tqdm

from experiments.evaluation import datasets as benchmark
from experiments.evaluation.metrics import compute_metrics, summary_markdown
from experiments.evaluation.plots import make_all_plots
from experiments.evaluation.scorers import score, zero_scores
from pipelines.AgenticCore.GoA.utils.goa_configs import DEFAULT_K, DEFAULT_POOLING, EDGE_THRESHOLD, POOLING_METHODS
from pipelines.main.core.observability import record_call

REPO_ROOT = Path(__file__).resolve().parents[1]
ALL_METHODS = ["goa", "moa", "reasoning"]


# =========================================================
# RUNNING ONE METHOD ON ONE QUESTION
# =========================================================
def run_method(method: str, example: benchmark.Example, args) -> dict:
    """Call one pipeline. Imports are lazy so --report-only works without the pipeline dependencies."""
    if method == "goa":
        from pipelines.AgenticCore.GoA.GoA_pipeline import run_goa
        return run_goa(example.query, example.context, k=args.k, threshold=args.threshold, pooling=args.pooling)
    if method == "moa":
        from pipelines.AgenticCore.MoA.MoA_pipeline import run_moa
        return run_moa(example.query, example.context, layers=args.moa_layers)
    if method == "reasoning":
        from pipelines.AgenticCore.reasoning.reasoning_pipeline import run_reasoning
        return run_reasoning(example.query, example.context)
    raise KeyError(f"unknown method '{method}'")


def method_extras(method: str, result: dict) -> dict:
    """The few structural facts worth keeping per item (the full result goes in 'trace' with --save-traces)."""
    if method == "goa":
        return {key: result.get(key) for key in ("selected_agents", "ranking", "pruned_agents", "relevance", "edges")}
    if method == "moa":
        return {"proposers": result.get("proposers"), "layers": result.get("layers")}
    return {}


def evaluate_item(method: str, example: benchmark.Example, args) -> dict:
    record = {"method": method, "dataset": example.dataset, "id": example.id, "gold": example.gold}
    start = perf_counter()
    try:
        result = run_method(method, example, args)
        prediction = result["final_answer"].get("final_answer", "")
        record.update({
            "prediction": prediction,
            "confidence": result["final_answer"].get("confidence"),
            "scores": score(example.dataset, prediction, example.gold),
            "latency": result.get("latency", round(perf_counter() - start, 3)),
            "timings": result.get("timings", {}),
            "usage": result.get("usage", {}),
            "errors": result.get("errors", []),
            "failed": False,
            "extras": method_extras(method, result),
        })
        if args.save_traces:
            record["trace"] = result
    except Exception as error:      # a crashed run counts as a wrong answer and is reported
        record.update({
            "prediction": None,
            "confidence": None,
            "scores": zero_scores(example.dataset),
            "latency": round(perf_counter() - start, 3),
            "timings": {},
            "usage": {},
            "errors": [f"{type(error).__name__}: {error}"],
            "failed": True,
            "traceback": traceback.format_exc(limit=5),
            "extras": {},
        })
    return record


# =========================================================
# LOGGING
# =========================================================
class TqdmLoggingHandler(logging.Handler):
    """Print log records through tqdm.write so they do not break the progress bar."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            tqdm.write(self.format(record))
        except Exception:
            self.handleError(record)


def setup_logging(run_dir: Path, show_warnings: bool) -> Path:
    """
    Pipeline warnings (an agent's output was truncated, an agent failed and a fallback was used, ...)
    go to <run>/logs/pipeline.log instead of flooding the console. They are not lost: every
    warning that affected a question is also stored in that question's `errors` in predictions/*.jsonl,
    and the per-question line on the console shows how many there were.
    """
    log_path = run_dir / "logs" / "pipeline.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))

    console_handler = TqdmLoggingHandler()
    console_handler.setLevel(logging.WARNING if show_warnings else logging.ERROR)
    console_handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)
    root.addHandler(file_handler)
    root.addHandler(console_handler)
    for noisy in ("httpx", "httpcore", "openai"):          # one INFO line per HTTP request otherwise
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return log_path


# =========================================================
# RUN DIRECTORY, CONFIG, RESUME
# =========================================================
def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def served_models() -> list[str]:
    from pipelines.AgenticCore.common.agent_utils import get_agent
    from pipelines.AgenticCore.reasoning.reasoning_pipeline import REASONING_AGENT_CONFIG
    return [model.id for model in get_agent(REASONING_AGENT_CONFIG).client.models.list().data]


def read_records(run_dir: Path) -> list[dict]:
    records = []
    for path in sorted((run_dir / "predictions").glob("*.jsonl")):
        with open(path, "r", encoding="utf-8") as file:
            records += [json.loads(line) for line in file if line.strip()]
    return records


def write_report(run_dir: Path, methods: list[str], datasets: list[str], show_progress: bool = True) -> dict:
    records = read_records(run_dir)
    if not records:
        raise SystemExit(f"no predictions found in {run_dir / 'predictions'}")
    metrics = compute_metrics(records, methods, datasets, show_progress=show_progress)
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    (run_dir / "summary.md").write_text(summary_markdown(metrics, f"AgenticCore results — {run_dir.name}"), encoding="utf-8")
    figures = make_all_plots(records, metrics, run_dir / "figures", show_progress=show_progress)
    print(f"\nWrote {run_dir / 'metrics.json'}, {run_dir / 'summary.md'} and {len(figures)} figures in {run_dir / 'figures'}")
    return metrics


def print_overall(metrics: dict) -> None:
    print(f"\n{'method':<12}{'macro acc':>10}{'micro acc':>10}{'mean lat (s)':>14}{'tokens/item':>13}{'calls/item':>12}{'failures':>10}")
    for method, values in metrics["overall"].items():
        def show(value, digits):
            return "-" if value is None else f"{value:.{digits}f}"
        print(f"{method:<12}{show(values['macro_accuracy'], 3):>10}{show(values['micro_accuracy'], 3):>10}"
              f"{show(values['latency_mean_s'], 1):>14}{show(values['total_tokens_mean'], 0):>13}"
              f"{show(values['llm_calls_mean'], 1):>12}{show(values['failure_rate'], 2):>10}")


# =========================================================
# MAIN
# =========================================================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Compare GoA, MoA and a single reasoning agent (accuracy + latency)")
    parser.add_argument("--methods", nargs="+", choices=ALL_METHODS, default=ALL_METHODS)
    parser.add_argument("--datasets", nargs="+", choices=benchmark.ALL_DATASETS, default=benchmark.ALL_DATASETS)
    parser.add_argument("--limit", type=int, default=50, help="questions per dataset (0 = the whole split)")
    parser.add_argument("--seed", type=int, default=42, help="sampling seed (same seed = same questions)")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="GoA: number of agents to select")
    parser.add_argument("--threshold", type=float, default=EDGE_THRESHOLD, help="GoA: edge-sampling pruning threshold")
    parser.add_argument("--pooling", choices=POOLING_METHODS, default=DEFAULT_POOLING, help="GoA: graph pooling")
    parser.add_argument("--moa-layers", type=int, default=None, help="MoA: proposer layers (default: MoA configs/agents.yaml)")
    parser.add_argument("--max-context-chars", type=int, default=benchmark.MAX_CONTEXT_CHARS,
                        help="cap on the context text (only HybridQA normally reaches it)")
    parser.add_argument("--order", choices=["method-major", "item-major"], default="method-major",
                        help="method-major: one method over every question, then the next (default; keeps vLLM's "
                             "prefix cache from carrying one method's context into another's latency)")
    parser.add_argument("--out", default="results/agenticcore", help="parent directory of the run directory")
    parser.add_argument("--run-name", help="name of the run directory (default: UTC timestamp)")
    parser.add_argument("--resume", help="continue an earlier run directory, skipping questions already answered")
    parser.add_argument("--report-only", help="only recompute metrics.json, summary.md and the figures of a run directory")
    parser.add_argument("--save-traces", action="store_true", help="store each pipeline's full result (large)")
    parser.add_argument("--mock-llm", action="store_true", help="fake LLM for a dry run without the vLLM server")
    parser.add_argument("--show-warnings", action="store_true",
                        help="also print pipeline warnings (truncated outputs, agent fallbacks) on the console; "
                             "they always go to <run>/logs/pipeline.log")
    parser.add_argument("--no-progress", action="store_true",
                        help="turn off the tqdm progress bars (e.g. when output goes to a log file)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.report_only:
        run_dir = Path(args.report_only)
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        print_overall(write_report(run_dir, config["args"]["methods"], config["args"]["datasets"], not args.no_progress))
        return 0

    if args.resume:
        run_dir = Path(args.resume)
        saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["args"]
        for key in ("methods", "datasets", "limit", "seed", "k", "threshold", "pooling", "moa_layers", "max_context_chars", "mock_llm"):
            setattr(args, key, saved[key])          # same settings, so the same questions are sampled
    else:
        run_name = args.run_name or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ("_mock" if args.mock_llm else "")
        run_dir = REPO_ROOT / args.out / run_name
    (run_dir / "predictions").mkdir(parents=True, exist_ok=True)

    # Per-call logs of this run go next to its results (and keep dry runs out of the shared logs).
    record_call.CONFIG["DEFAULT_LOG_DIR"] = run_dir / "logs"
    log_path = setup_logging(run_dir, args.show_warnings)

    if args.mock_llm:
        from experiments.evaluation.mock_llm import install_mock_llm
        install_mock_llm()
        model = ["mock"]
    else:
        try:
            model = served_models()
        except Exception as error:
            print(f"The vLLM server is not reachable ({error}).\nStart it with `docker compose up -d llm` "
                  "(see README.md) or use --mock-llm for a dry run.", file=sys.stderr)
            return 1

    limit = None if args.limit == 0 else args.limit
    examples = {}
    for name in tqdm(args.datasets, desc="Loading datasets", unit="dataset", disable=args.no_progress):
        examples[name] = benchmark.load_examples(name, limit, args.seed, args.max_context_chars, show_progress=not args.no_progress)

    if not args.resume:
        config = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "args": vars(args),
            "git_commit": git_commit(),
            "served_models": model,
            "dataset_files": {name: benchmark.DATASET_FILES[name] for name in args.datasets},
            "sampled_ids": {name: [example.id for example in items] for name, items in examples.items()},
        }
        (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    done = {(r["method"], r["dataset"], r["id"]) for r in read_records(run_dir)}
    if args.order == "method-major":
        jobs = [(m, e) for m in args.methods for name in args.datasets for e in examples[name]]
    else:
        jobs = [(m, e) for name in args.datasets for e in examples[name] for m in args.methods]
    jobs = [(m, e) for m, e in jobs if (m, e.dataset, e.id) not in done]

    total = sum(len(items) for items in examples.values()) * len(args.methods)
    print(f"Run directory: {run_dir}\nModel: {', '.join(model)} | {total} method-question pairs, {len(jobs)} to do"
          + (f" ({len(done)} already done)" if done else ""))

    # Running accuracy per method (including questions finished in an earlier, resumed session)
    score_sums, score_counts = defaultdict(float), defaultdict(int)
    for record in read_records(run_dir):
        score_sums[record["method"]] += record["scores"]["score"]
        score_counts[record["method"]] += 1

    progress = tqdm(jobs, desc="Evaluating", unit="question", dynamic_ncols=True, disable=args.no_progress)
    for number, (method, example) in enumerate(progress, start=1):
        progress.set_description(f"{method} | {example.dataset}")
        record = evaluate_item(method, example, args)
        with open(run_dir / "predictions" / f"{method}.jsonl", "a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

        score_sums[method] += record["scores"]["score"]
        score_counts[method] += 1
        progress.set_postfix({m: f"{score_sums[m] / score_counts[m]:.2f}" for m in args.methods if score_counts[m]}, refresh=False)

        status = "FAILED " + record["errors"][0][:80] if record["failed"] else f"score={record['scores']['score']:.2f}"
        warnings = f" warnings={len(record['errors'])}" if record["errors"] and not record["failed"] else ""
        tqdm.write(f"[{number}/{len(jobs)}] {method:<9} {example.dataset:<10} {example.id:<28} {status} "
                   f"latency={record['latency']:.1f}s calls={record['usage'].get('calls', 0)}{warnings}")
    progress.close()
    print(f"Pipeline warnings and details: {log_path}")

    print_overall(write_report(run_dir, args.methods, args.datasets, not args.no_progress))
    return 0


if __name__ == "__main__":
    sys.exit(main())
