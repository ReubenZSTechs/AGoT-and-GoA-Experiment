"""
The benchmark loop shared by both experiments (AgenticCore and ThoughtCore).

An experiment script (experiments/test_run_agenticcore.py, experiments/test_run_thoughtcore.py) only
says WHICH methods exist and HOW to run one method on one question, by filling in an `Experiment`.
Everything else is the same for both and lives here:

    run directory     results/<core>/<run>/{config.json, predictions/, logs/, metrics.json, summary.md, figures/}
    questions         sampled once (seeded shuffle), their ids stored in config.json
    job order         method-major | item-major | block-major  (see build_jobs)
    one question      evaluate_item: run the method, score it, add vLLM server metrics
    progress          a tqdm bar + one line per question with gold and predicted answer
    checkpoint        logs/checkpoint.jsonl (experiments/evaluation/checkpoint.py) -> --resume
    report            metrics.json, summary.md and figures, written at the end (or with --report-only)

Questions run ONE AT A TIME, so the latency and the server metrics of a question are never
mixed up with another question's.
"""
import argparse
import json
import logging
import os
import subprocess
import sys
import traceback
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Callable, Optional

from tqdm import tqdm

from experiments.evaluation import datasets as benchmark
from experiments.evaluation.checkpoint import Checkpoint
from experiments.evaluation.metrics import compute_metrics, summary_markdown
from experiments.evaluation.plots import make_all_plots
from experiments.evaluation.scorers import score, zero_scores
from pipelines.main.core.observability import record_call, vllm_metrics

REPO_ROOT = Path(__file__).resolve().parents[2]
ORDERS = ("method-major", "item-major", "block-major")
PREVIEW_CHARS = 30                       # gold / predicted answers are cut to this length on the console


# =========================================================
# WHAT AN EXPERIMENT SCRIPT PROVIDES
# =========================================================
@dataclass
class Experiment:
    """
    name           "agenticcore" or "thoughtcore" (used in titles)
    title          heading of summary.md
    run_method     run_method(method, example, args) -> pipeline result dict (with "final_answer", "latency", ...)
    method_extras  method_extras(method, result) -> small dict of structural facts kept per question
    comparisons    comparisons(methods) -> [(method_a, method_b), ...] for the paired tests
    resume_keys    argument names restored from config.json on --resume (so the settings stay the same)
    extra_plots    optional extra_plots(records, metrics, out_dir) -> list of written figure paths
    """
    name: str
    title: str
    run_method: Callable
    method_extras: Callable[[str, dict], dict]
    comparisons: Callable[[list[str]], list[tuple[str, str]]]
    resume_keys: tuple[str, ...]
    extra_plots: Optional[Callable] = None
    methods_of: Callable = field(default=lambda args: args.methods)    # which methods the arguments select


# =========================================================
# COMMAND-LINE ARGUMENTS SHARED BY BOTH EXPERIMENTS
# =========================================================
def add_common_arguments(parser: argparse.ArgumentParser, default_limit: int, default_order: str, default_out: str) -> None:
    parser.add_argument("--datasets", nargs="+", choices=benchmark.ALL_DATASETS, default=benchmark.ALL_DATASETS)
    parser.add_argument("--limit", type=int, default=default_limit,
                        help="questions per dataset after a seeded shuffle (0 = every question of the split)")
    parser.add_argument("--seed", type=int, default=42, help="shuffle seed (same seed = same questions, same order)")
    parser.add_argument("--max-context-chars", type=int, default=benchmark.MAX_CONTEXT_CHARS,
                        help="cap on the context text (only HybridQA normally reaches it)")
    parser.add_argument("--order", choices=ORDERS, default=default_order,
                        help="method-major: one method over every question, then the next; item-major: every method on "
                             "a question before the next question; block-major: blocks of one question per dataset, "
                             "every method over the block before the next block")
    parser.add_argument("--out", default=default_out, help="parent directory of the run directory")
    parser.add_argument("--run-name", help="name of the run directory (default: UTC timestamp)")
    parser.add_argument("--model-label", help="name of the served model in reports and in services.diagrams "
                                              "(default: the checkpoint name reported by vLLM)")
    parser.add_argument("--resume", help="continue a run directory ('latest' = the newest run in --out); "
                                         "finished questions are skipped, crashed ones are run again")
    parser.add_argument("--keep-failed", action="store_true", help="with --resume: do not run crashed questions again")
    parser.add_argument("--report-only", help="only recompute metrics.json, summary.md and the figures of a run directory")
    parser.add_argument("--save-traces", action="store_true", help="store each pipeline's full result (large)")
    parser.add_argument("--mock-llm", action="store_true", help="fake LLM for a dry run without the vLLM server")
    parser.add_argument("--show-warnings", action="store_true",
                        help="also print pipeline warnings on the console; they always go to <run>/logs/pipeline.log")
    parser.add_argument("--no-progress", action="store_true", help="turn off the tqdm progress bars")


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
    Pipeline warnings (an output was truncated, an agent failed and a fallback was used, ...) go to
    <run>/logs/pipeline.log instead of flooding the console. Every warning that affected a question is
    also stored in that question's `errors` in predictions/*.jsonl.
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
# RUN DIRECTORY, MODEL, CONFIG
# =========================================================
def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def model_info() -> dict:
    """
    What the vLLM server is serving. The served NAME is always "llm" (docker-compose.yaml), so the
    real checkpoint comes from the `root` field of /v1/models (e.g. /models/models--nvidia--Llama-3.1-8B-Instruct-NVFP4).
    """
    from pipelines.AgenticCore.common.agent_utils import get_agent
    from pipelines.AgenticCore.reasoning.reasoning_pipeline import REASONING_AGENT_CONFIG
    models = get_agent(REASONING_AGENT_CONFIG).client.models.list().data
    first = models[0] if models else None
    return {
        "served_models": [model.id for model in models],
        "checkpoint": getattr(first, "root", None),
        "max_model_len": getattr(first, "max_model_len", None),
    }


def checkpoint_label(checkpoint: str | None) -> str | None:
    """/models/models--nvidia--Llama-3.1-8B-Instruct-NVFP4  ->  nvidia/Llama-3.1-8B-Instruct-NVFP4"""
    if not checkpoint:
        return None
    name = Path(str(checkpoint).rstrip("/")).name
    return name.removeprefix("models--").replace("--", "/")


def latest_run(parent: Path) -> Path:
    runs = [path for path in parent.glob("*") if (path / "config.json").exists()]
    if not runs:
        raise SystemExit(f"--resume latest: no run directory with a config.json in {parent}")
    return max(runs, key=lambda path: (path / "config.json").stat().st_mtime)


def resolve_run_dir(value: str, out: str) -> Path:
    if value == "latest":
        return latest_run(REPO_ROOT / out)
    path = Path(value)
    return path if path.is_absolute() or path.exists() else REPO_ROOT / value


def read_records(run_dir: Path) -> list[dict]:
    """
    Every prediction of a run. When a question was run twice (a crashed question run again after
    --resume), only the LAST record counts.
    """
    latest: dict[tuple, dict] = {}
    for path in sorted((run_dir / "predictions").glob("*.jsonl")):
        with open(path, "r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue                                  # a torn last line after a crash
                latest[(record["method"], record["dataset"], record["id"])] = record
    return list(latest.values())


# =========================================================
# QUESTIONS AND JOBS
# =========================================================
def load_questions(args, saved_ids: dict | None) -> dict[str, list[benchmark.Example]]:
    """New run: seeded shuffle + limit. Resumed run: exactly the ids stored in config.json."""
    examples = {}
    for name in tqdm(args.datasets, desc="Loading datasets", unit="dataset", disable=args.no_progress):
        if saved_ids is not None:
            examples[name] = benchmark.load_examples_by_ids(name, saved_ids[name], args.max_context_chars,
                                                            show_progress=not args.no_progress)
        else:
            limit = None if args.limit == 0 else args.limit
            examples[name] = benchmark.load_examples(name, limit, args.seed, args.max_context_chars,
                                                     show_progress=not args.no_progress)
    return examples


def build_jobs(methods: list[str], examples: dict[str, list], order: str) -> list[tuple[str, benchmark.Example]]:
    """
    The (method, question) pairs, in the order they run.

        method-major  m1 on every question, then m2 on every question, ...
                      Best for latency purity, but a stopped run has only some methods.
        item-major    every method on q1, then every method on q2, ...
        block-major   a block = the i-th question of every dataset; every method over the block, then the next block.
                      A stopped run is balanced over datasets AND methods, and between two methods on the same
                      question the server sees the other questions of the block, which pushes the question out of
                      vLLM's prefix cache (the prefix_cache_hit_rate metric shows how well this worked).
    """
    datasets = list(examples)
    if order == "method-major":
        return [(m, e) for m in methods for d in datasets for e in examples[d]]
    if order == "item-major":
        return [(m, e) for d in datasets for e in examples[d] for m in methods]
    if order == "block-major":
        jobs = []
        longest = max((len(items) for items in examples.values()), default=0)
        for position in range(longest):
            block = [examples[d][position] for d in datasets if position < len(examples[d])]
            jobs += [(m, e) for m in methods for e in block]
        return jobs
    raise ValueError(f"unknown order {order!r}; choose from {ORDERS}")


# =========================================================
# ONE QUESTION
# =========================================================
def evaluate_item(experiment: Experiment, method: str, example: benchmark.Example, args) -> dict:
    """Run one method on one question, score it, and attach the vLLM server metrics of that question."""
    record = {"method": method, "dataset": example.dataset, "id": example.id, "gold": example.gold}
    before = vllm_metrics.snapshot()
    start = perf_counter()
    try:
        result = experiment.run_method(method, example, args)
        prediction = result["final_answer"].get("final_answer", "")
        record.update({
            "scheme": result.get("scheme"),
            "processor": result.get("processor"),
            "prediction": prediction,
            "confidence": result["final_answer"].get("confidence"),
            "scores": score(example.dataset, prediction, example.gold),
            "latency": result.get("latency", round(perf_counter() - start, 3)),
            "timings": result.get("timings", {}),
            "usage": result.get("usage", {}),
            "errors": result.get("errors", []),
            "failed": False,
            "structure": result.get("structure", {}),
            "extras": experiment.method_extras(method, result),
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
            "structure": {},
            "extras": {},
        })
    record["server"] = vllm_metrics.delta(before, vllm_metrics.snapshot(), record["latency"])
    return record


def preview(value, dataset: str = "") -> str:
    """A short, one-line version of an answer for the console."""
    if value is None:
        return "-"
    if dataset == "game24" and isinstance(value, (list, tuple)):
        value = " ".join(str(number) for number in value)              # the four numbers to use
    elif dataset == "crosswords" and isinstance(value, str) and len(value) == 25 and " " not in value:
        value = " ".join(value[row * 5:(row + 1) * 5] for row in range(5))
    text = " ".join(str(value).split())
    return text if len(text) <= PREVIEW_CHARS else text[: PREVIEW_CHARS - 1] + "…"


def total_retries(record: dict) -> int:
    return sum((record.get("usage") or {}).get("retries", {}).values())


def format_progress_line(number: int, total: int, record: dict) -> str:
    """
    [12/270] goa       gpqa       rec123   score=1.00 gold=A pred=A | latency=43.9s calls=34 retries=0 ttft=0.21s
    """
    if record["failed"]:
        status = "FAILED " + record["errors"][0][:80]
    else:
        status = (f"score={record['scores']['score']:.2f} gold={preview(record['gold'], record['dataset'])} "
                  f"pred={preview(record['prediction'])}")
    details = f"latency={record['latency']:.1f}s calls={(record.get('usage') or {}).get('calls', 0)} retries={total_retries(record)}"
    ttft = (record.get("server") or {}).get("ttft_mean_s")
    if ttft is not None:
        details += f" ttft={ttft:.2f}s"
    warnings = len(record["errors"]) if record["errors"] and not record["failed"] else 0
    if warnings:
        details += f" warnings={warnings}"
    return f"[{number}/{total}] {record['method']:<14} {record['dataset']:<10} {record['id'][:24]:<24} {status} | {details}"


# =========================================================
# REPORT
# =========================================================
def write_report(experiment: Experiment, run_dir: Path, methods: list[str], datasets: list[str], show_progress: bool = True) -> dict:
    records = read_records(run_dir)
    if not records:
        raise SystemExit(f"no predictions found in {run_dir / 'predictions'}")
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    metrics = compute_metrics(records, methods, datasets, comparisons=experiment.comparisons(methods), show_progress=show_progress)
    metrics["model"] = config.get("model", {})
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    title = f"{experiment.title} — {run_dir.name}"
    if metrics["model"].get("label"):
        title += f" ({metrics['model']['label']})"
    (run_dir / "summary.md").write_text(summary_markdown(metrics, title), encoding="utf-8")
    figures = make_all_plots(records, metrics, run_dir / "figures", show_progress=show_progress)
    if experiment.extra_plots:
        figures += experiment.extra_plots(records, metrics, run_dir / "figures")
    print(f"\nWrote {run_dir / 'metrics.json'}, {run_dir / 'summary.md'} and {len(figures)} figures in {run_dir / 'figures'}")
    return metrics


def print_overall(metrics: dict) -> None:
    def show(value, digits):
        return "-" if value is None else f"{value:.{digits}f}"

    width = max([14] + [len(m) + 2 for m in metrics["overall"]])
    print(f"\n{'method':<{width}}{'macro acc':>10}{'micro acc':>10}{'first-try':>10}{'mean lat (s)':>14}"
          f"{'tokens/item':>13}{'calls/item':>12}{'TTFT (s)':>10}{'failures':>10}")
    for method, values in metrics["overall"].items():
        print(f"{method:<{width}}{show(values['macro_accuracy'], 3):>10}{show(values['micro_accuracy'], 3):>10}"
              f"{show(values.get('first_try_success_rate'), 2):>10}{show(values['latency_mean_s'], 1):>14}"
              f"{show(values['total_tokens_mean'], 0):>13}{show(values['llm_calls_mean'], 1):>12}"
              f"{show((values.get('server') or {}).get('ttft_mean_s'), 3):>10}{show(values['failure_rate'], 2):>10}")


# =========================================================
# THE WHOLE RUN
# =========================================================
def run_experiment(experiment: Experiment, args) -> int:
    # ---- 1. Only rebuild the report of an earlier run ----
    if args.report_only:
        run_dir = resolve_run_dir(args.report_only, args.out)
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        saved = argparse.Namespace(**config["args"])
        print_overall(write_report(experiment, run_dir, experiment.methods_of(saved), saved.datasets, not args.no_progress))
        return 0

    # ---- 2. New run or resumed run ----
    saved_ids = None
    if args.resume:
        run_dir = resolve_run_dir(args.resume, args.out)
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        for key in experiment.resume_keys:              # same settings and the same questions as before
            if key in config["args"]:
                setattr(args, key, config["args"][key])
        saved_ids = config.get("sampled_ids")
    else:
        run_name = args.run_name or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ("_mock" if args.mock_llm else "")
        run_dir = REPO_ROOT / args.out / run_name
    (run_dir / "predictions").mkdir(parents=True, exist_ok=True)

    # Per-call logs of this run go next to its results (and keep dry runs out of the shared logs).
    record_call.CONFIG["DEFAULT_LOG_DIR"] = run_dir / "logs"
    log_path = setup_logging(run_dir, args.show_warnings)

    # ---- 3. The model server ----
    if args.mock_llm:
        from experiments.evaluation.mock_llm import install_mock_llm
        install_mock_llm()
        if not os.getenv("VLLM_METRICS_URL"):     # no server to read (set it to test the scraping with a fake endpoint)
            vllm_metrics.disable()
        model = {"served_models": ["mock"], "checkpoint": None, "max_model_len": None}
    else:
        try:
            model = model_info()
        except Exception as error:
            print(f"The vLLM server is not reachable ({error}).\nStart it with `docker compose up -d llm` "
                  "(see README.md) or use --mock-llm for a dry run.", file=sys.stderr)
            return 1
        if vllm_metrics.snapshot() is None:
            print(f"Note: vLLM metrics are not readable at {vllm_metrics.metrics_url()}; TTFT/throughput will be empty.")
    model["label"] = args.model_label or checkpoint_label(model.get("checkpoint")) or ("mock" if args.mock_llm else model["served_models"][0])

    # ---- 4. Questions, config.json ----
    examples = load_questions(args, saved_ids)
    if not args.resume:
        config = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "experiment": experiment.name,
            "args": vars(args),
            "git_commit": git_commit(),
            "served_models": model["served_models"],
            "model": model,
            "dataset_files": {name: benchmark.DATASET_FILES[name] for name in args.datasets},
            "sampled_ids": {name: [example.id for example in items] for name, items in examples.items()},
        }
        (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # ---- 5. What still has to run (checkpoint) ----
    methods = experiment.methods_of(args)
    checkpoint = Checkpoint(run_dir)
    skip = checkpoint.to_skip(retry_failed=not args.keep_failed)
    all_jobs = build_jobs(methods, examples, args.order)
    jobs = [(m, e) for m, e in all_jobs if (m, e.dataset, e.id) not in skip]
    retrying = sum((m, e.dataset, e.id) in checkpoint.failed() for m, e in jobs)
    per_dataset = ", ".join(f"{name} {len(items)}" for name, items in examples.items())
    n_questions = sum(len(items) for items in examples.values())
    print(f"Run directory: {run_dir}\nModel: {model['label']} | {n_questions} questions ({per_dataset}) "
          f"x {len(methods)} methods\n    = {len(all_jobs)} method-question pairs, {len(jobs)} to do"
          + (f" ({len(all_jobs) - len(jobs)} already done)" if len(jobs) < len(all_jobs) else "")
          + (f", {retrying} of them crashed before and run again" if retrying else "")
          + f"\nCheckpoint: {checkpoint.path}")

    # Running accuracy per method (including questions finished in an earlier session)
    score_sums, score_counts = defaultdict(float), defaultdict(int)
    for record in read_records(run_dir):
        score_sums[record["method"]] += record["scores"]["score"]
        score_counts[record["method"]] += 1

    # ---- 6. The loop ----
    progress = tqdm(jobs, desc="Evaluating", unit="question", dynamic_ncols=True, disable=args.no_progress)
    try:
        for number, (method, example) in enumerate(progress, start=1):
            progress.set_description(f"{method} | {example.dataset}")
            record = evaluate_item(experiment, method, example, args)
            with open(run_dir / "predictions" / f"{method}.jsonl", "a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            checkpoint.mark(record)                                     # only after the prediction is stored

            score_sums[method] += record["scores"]["score"]
            score_counts[method] += 1
            shown = methods if len(methods) <= 4 else [method]          # 15 ThoughtCore methods do not fit on one line
            progress.set_postfix({m: f"{score_sums[m] / score_counts[m]:.2f}" for m in shown if score_counts[m]}, refresh=False)
            tqdm.write(format_progress_line(number, len(jobs), record))
    except KeyboardInterrupt:
        progress.close()
        script = "experiments.test_run_" + experiment.name
        print(f"\nStopped. Every finished question is saved. Continue with:\n"
              f"    python -m {script} --resume {run_dir}")
        return 130
    progress.close()
    print(f"Pipeline warnings and details: {log_path}")

    print_overall(write_report(experiment, run_dir, methods, args.datasets, not args.no_progress))
    return 0
