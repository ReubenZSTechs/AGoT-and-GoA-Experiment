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
    python -m experiments.test_run_agenticcore --resume results/agenticcore/<run_id>   # or: --resume latest
    python -m experiments.test_run_agenticcore --report-only results/agenticcore/<run_id>
    python -m experiments.test_run_agenticcore --mock-llm --limit 2           # dry run without the GPU server

Output (results/ is git-ignored; GPQA questions must never be published):

    results/agenticcore/<run_id>/
        config.json               arguments, git commit, served model (+ --model-label), sampled ids
        predictions/<method>.jsonl one line per question: prediction, gold, scores, latency, timings, usage
                                  (tokens, calls, retries), vLLM server metrics, errors
        metrics.json              all metrics (see experiments/evaluation/metrics.py and docs/metrics.md)
        summary.md                headline tables
        figures/*.png             accuracy, latency, trade-off, cost, stage-latency, reliability, server figures
        logs/checkpoint.jsonl     one line per finished question -> --resume continues from here
        logs/                     pipeline.log + per-call LLM / node logs written by pipelines/main/core/observability

The loop, checkpointing, progress output and report are shared with ThoughtCore and live in
experiments/evaluation/runner.py; this file only says which methods exist and how to run one.
"""
import argparse
import sys

from experiments.evaluation.runner import Experiment, add_common_arguments, run_experiment
from pipelines.AgenticCore.GoA.utils.goa_configs import DEFAULT_K, DEFAULT_POOLING, EDGE_THRESHOLD, POOLING_METHODS

ALL_METHODS = ["goa", "moa", "reasoning"]

# Settings restored from config.json on --resume, so a resumed run uses the same methods and settings.
RESUME_KEYS = ("methods", "datasets", "limit", "seed", "k", "threshold", "pooling", "moa_layers",
               "max_context_chars", "mock_llm", "order", "model_label")


# =========================================================
# RUNNING ONE METHOD ON ONE QUESTION
# =========================================================
def run_method(method: str, example, args) -> dict:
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


def comparisons(methods: list[str]) -> list[tuple[str, str]]:
    """Every pair of methods, GoA first."""
    return [(a, b) for i, a in enumerate(ALL_METHODS) for b in ALL_METHODS[i + 1:] if a in methods and b in methods]


EXPERIMENT = Experiment(
    name="agenticcore",
    title="AgenticCore results",
    run_method=run_method,
    method_extras=method_extras,
    comparisons=comparisons,
    resume_keys=RESUME_KEYS,
)


# =========================================================
# MAIN
# =========================================================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Compare GoA, MoA and a single reasoning agent (accuracy + latency)")
    parser.add_argument("--methods", nargs="+", choices=ALL_METHODS, default=ALL_METHODS)
    add_common_arguments(parser, default_limit=50, default_order="method-major", default_out="results/agenticcore")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="GoA: number of agents to select")
    parser.add_argument("--threshold", type=float, default=EDGE_THRESHOLD, help="GoA: edge-sampling pruning threshold")
    parser.add_argument("--pooling", choices=POOLING_METHODS, default=DEFAULT_POOLING, help="GoA: graph pooling")
    parser.add_argument("--moa-layers", type=int, default=None, help="MoA: proposer layers (default: MoA configs/agents.yaml)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    return run_experiment(EXPERIMENT, parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
