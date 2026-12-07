"""
ThoughtCore experiment: IO vs CoT vs SC-CoT vs ToT vs AGoT, each with three thought processors.

Research question: does Adaptive Graph of Thoughts (AGoT) beat IO, Chain-of-Thought, Self-Consistent
CoT and Tree of Thoughts, and does the answer depend on HOW each thought is processed?

Every thought scheme is combined with every AgenticCore processor, giving 15 methods named
"<scheme>-<processor>":

                 goa            moa            reasoning
    io           io-goa         io-moa         io-reasoning        no thoughts: the processor answers directly
    cot          cot-goa        ...                                one chain of thought, then the processor
    sc_cot       sc_cot-goa     ...                                5 chains, the processor on each, majority vote
    tot          tot-goa        ...                                BFS tree (depth 2, 3 proposals, keep 2)
    agot         agot-goa       agot-moa       agot-reasoning      adaptive graph (d_max 1, l_max 3, n_max 3)

All methods get the same questions, context and answer-format instruction, on the same vLLM model.
Questions run one at a time, one method at a time: io-goa over every GPQA question, then every HotpotQA
question, ... then io-moa, and so on (--order method-major; use --order block-major for the old interleaving).

Usage (from the repository root; start the model first with `docker compose up -d llm`):

    python -m experiments.test_run_thoughtcore                                  # everything: all questions of all 6 datasets
    python -m experiments.test_run_thoughtcore --limit 20                       # 20 shuffled questions per dataset
                                                                                # (20 x 6 = 120 questions, each run by all 15
                                                                                #  methods -> 1800 method-question jobs)
    python -m experiments.test_run_thoughtcore --schemes io agot --processors reasoning --limit 5
    python -m experiments.test_run_thoughtcore --resume latest                  # continue after a stop or crash
    python -m experiments.test_run_thoughtcore --report-only results/thoughtcore/<run_id>
    python -m experiments.test_run_thoughtcore --mock-llm --limit 1             # dry run without the GPU server

Output: results/thoughtcore/<run_id>/ with the same layout as AgenticCore (config.json, predictions/,
logs/checkpoint.jsonl, metrics.json, summary.md, figures/), plus scheme x processor heatmaps.

The loop, checkpointing, progress output and report are shared with AgenticCore
(experiments/evaluation/runner.py); this file only says which methods exist and how to run one.
"""
import argparse
import sys

from experiments.evaluation.runner import Experiment, add_common_arguments, run_experiment
from experiments.evaluation.thoughtcore_plots import make_thoughtcore_plots
from pipelines.AgenticCore.GoA.utils.goa_configs import DEFAULT_K, DEFAULT_POOLING, EDGE_THRESHOLD, POOLING_METHODS
from pipelines.ThoughtCore.AGoT.utils.agot_configs import D_MAX, L_MAX, N_MAX
from pipelines.ThoughtCore.SC_CoT.utils.sc_cot_configs import N_CHAINS
from pipelines.ThoughtCore.ToT.utils.tot_configs import BREADTH, DEPTH, PROPOSALS

ALL_SCHEMES = ["io", "cot", "sc_cot", "tot", "agot"]
ALL_PROCESSORS = ["goa", "moa", "reasoning"]

# Settings restored from config.json on --resume, so a resumed run uses the same methods and settings.
RESUME_KEYS = ("schemes", "processors", "datasets", "limit", "seed", "k", "threshold", "pooling", "moa_layers",
               "sc_chains", "tot_depth", "tot_proposals", "tot_breadth", "agot_max_depth", "agot_max_layers",
               "agot_max_nodes", "max_context_chars", "mock_llm", "order", "model_label")


def method_name(scheme: str, processor: str) -> str:
    return f"{scheme}-{processor}"


def methods_of(args) -> list[str]:
    """Every selected scheme x every selected processor, scheme by scheme."""
    return [method_name(scheme, processor) for scheme in args.schemes for processor in args.processors]


# =========================================================
# RUNNING ONE METHOD ON ONE QUESTION
# =========================================================
def run_method(method: str, example, args) -> dict:
    """Split "agot-goa" into scheme + processor and call that scheme's pipeline (imports are lazy)."""
    from pipelines.ThoughtCore.common.processors import ProcessorSettings

    scheme, processor = method.split("-", 1)
    settings = ProcessorSettings(k=args.k, threshold=args.threshold, pooling=args.pooling, moa_layers=args.moa_layers)
    query, context = example.query, example.context

    if scheme == "io":
        from pipelines.ThoughtCore.IO.IO_pipeline import run_io
        return run_io(query, context, processor, settings)
    if scheme == "cot":
        from pipelines.ThoughtCore.CoT.CoT_pipeline import run_cot
        return run_cot(query, context, processor, settings)
    if scheme == "sc_cot":
        from pipelines.ThoughtCore.SC_CoT.SC_CoT_pipeline import run_sc_cot
        return run_sc_cot(query, context, processor, settings, n_chains=args.sc_chains)
    if scheme == "tot":
        from pipelines.ThoughtCore.ToT.ToT_pipeline import run_tot
        return run_tot(query, context, processor, settings, depth=args.tot_depth, proposals=args.tot_proposals,
                       breadth=args.tot_breadth)
    if scheme == "agot":
        from pipelines.ThoughtCore.AGoT.AGoT_pipeline import run_agot
        return run_agot(query, context, processor, settings, max_depth=args.agot_max_depth,
                        max_layers=args.agot_max_layers, max_nodes=args.agot_max_nodes)
    raise KeyError(f"unknown scheme '{scheme}'")


def method_extras(method: str, result: dict) -> dict:
    """Small facts kept per question (the whole trace is stored with --save-traces)."""
    thoughts = result.get("thoughts") or {}
    if result.get("scheme") == "sc_cot":
        return {"votes": (thoughts.get("votes") or {}).get("votes")}
    if result.get("scheme") == "tot":
        return {"best_path": thoughts.get("best_path")}
    if result.get("scheme") == "agot":
        return {"ended_by": thoughts.get("ended_by"), "strategies": thoughts.get("strategies")}
    return {}


def comparisons(methods: list[str]) -> list[tuple[str, str]]:
    """
    The paired tests that answer the research questions:
      1. for each processor: AGoT against every other scheme      (agot-goa vs io-goa, cot-goa, ...)
      2. for each scheme:    GoA vs MoA, GoA vs reasoning, MoA vs reasoning
    """
    pairs = []
    for processor in ALL_PROCESSORS:
        for scheme in ALL_SCHEMES[:-1]:
            pairs.append((method_name("agot", processor), method_name(scheme, processor)))
    for scheme in ALL_SCHEMES:
        for i, first in enumerate(ALL_PROCESSORS):
            for second in ALL_PROCESSORS[i + 1:]:
                pairs.append((method_name(scheme, first), method_name(scheme, second)))
    return [(a, b) for a, b in pairs if a in methods and b in methods]


EXPERIMENT = Experiment(
    name="thoughtcore",
    title="ThoughtCore results",
    run_method=run_method,
    method_extras=method_extras,
    comparisons=comparisons,
    resume_keys=RESUME_KEYS,
    extra_plots=make_thoughtcore_plots,
    methods_of=methods_of,
)


# =========================================================
# MAIN
# =========================================================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Compare IO, CoT, SC-CoT, ToT and AGoT, each with GoA, MoA and a reasoning agent")
    parser.add_argument("--schemes", nargs="+", choices=ALL_SCHEMES, default=ALL_SCHEMES, help="thought schemes")
    parser.add_argument("--processors", nargs="+", choices=ALL_PROCESSORS, default=ALL_PROCESSORS,
                        help="how each thought is processed")
    add_common_arguments(parser, default_limit=0, default_order="method-major", default_out="results/thoughtcore")

    processor = parser.add_argument_group("processor settings (used for every thought)")
    processor.add_argument("--k", type=int, default=DEFAULT_K, help="GoA: agents per thought")
    processor.add_argument("--threshold", type=float, default=EDGE_THRESHOLD, help="GoA: edge-sampling pruning threshold")
    processor.add_argument("--pooling", choices=POOLING_METHODS, default=DEFAULT_POOLING, help="GoA: graph pooling")
    processor.add_argument("--moa-layers", type=int, default=None, help="MoA: proposer layers (default: MoA configs/agents.yaml)")

    scheme = parser.add_argument_group("thought-scheme settings")
    scheme.add_argument("--sc-chains", type=int, default=N_CHAINS, help="SC-CoT: chains sampled (= processor runs)")
    scheme.add_argument("--tot-depth", type=int, default=DEPTH, help="ToT: BFS levels")
    scheme.add_argument("--tot-proposals", type=int, default=PROPOSALS, help="ToT: thoughts proposed per kept state")
    scheme.add_argument("--tot-breadth", type=int, default=BREADTH, help="ToT: states kept per level")
    scheme.add_argument("--agot-max-depth", type=int, default=D_MAX, help="AGoT: maximum nesting depth (d_max)")
    scheme.add_argument("--agot-max-layers", type=int, default=L_MAX, help="AGoT: maximum layers per graph (l_max)")
    scheme.add_argument("--agot-max-nodes", type=int, default=N_MAX, help="AGoT: maximum thoughts per layer (n_max)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    return run_experiment(EXPERIMENT, parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
