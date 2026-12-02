"""
Command-line helpers shared by the five ThoughtCore demos, e.g.

    python -m pipelines.ThoughtCore.AGoT.AGoT_pipeline "Which is larger, 2^10 or 10^3?" --processor reasoning
    python -m pipelines.ThoughtCore.ToT.ToT_pipeline "..." --processor goa --k 3 --context-file ctx.txt --save out.json
"""
import argparse
import json

from pipelines.AgenticCore.GoA.utils.goa_configs import DEFAULT_K, DEFAULT_POOLING, EDGE_THRESHOLD, POOLING_METHODS
from pipelines.ThoughtCore.common.processors import PROCESSORS, ProcessorSettings


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("query", help="the question (include any answer-format instruction)")
    parser.add_argument("--context-file", help="text file with the evidence that comes with the question")
    parser.add_argument("--processor", choices=PROCESSORS, default="reasoning", help="how each thought is processed")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="GoA processor: agents per thought")
    parser.add_argument("--threshold", type=float, default=EDGE_THRESHOLD, help="GoA processor: pruning threshold")
    parser.add_argument("--pooling", choices=POOLING_METHODS, default=DEFAULT_POOLING, help="GoA processor: pooling")
    parser.add_argument("--moa-layers", type=int, default=None, help="MoA processor: proposer layers")
    parser.add_argument("--save", help="also write the full result to this JSON file")
    return parser


def settings_from_args(args) -> ProcessorSettings:
    return ProcessorSettings(k=args.k, threshold=args.threshold, pooling=args.pooling, moa_layers=args.moa_layers)


def read_context(args) -> str:
    if not args.context_file:
        return ""
    with open(args.context_file, "r", encoding="utf-8") as file:
        return file.read()


def print_step(name: str, update: dict, seconds: float) -> None:
    print(f"  done: {name:<24} {seconds:>7.2f}s")


def print_summary(result: dict) -> None:
    final = result["final_answer"]
    print(f"\n{'=' * 80}\n{result['method'].upper()} — FINAL ANSWER\n{'=' * 80}")
    print(f"Final answer : {final['final_answer']}")
    print(f"Explanation  : {final['answer']}")
    print(f"Confidence   : {final.get('confidence')}")
    print(f"Structure    : {result['structure']}")
    usage = result["usage"]
    print(f"Latency {result['latency']:.2f}s | LLM calls {usage.get('calls')} | prompt tokens {usage.get('prompt_tokens')} | "
          f"completion tokens {usage.get('completion_tokens')} | retries {usage.get('retries')}")
    for error in result["errors"]:
        print(f"[warning] {error}")


def save_result(result: dict, path: str | None) -> None:
    if path:
        with open(path, "w", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=2, default=str)
        print(f"\nFull result written to {path}")
