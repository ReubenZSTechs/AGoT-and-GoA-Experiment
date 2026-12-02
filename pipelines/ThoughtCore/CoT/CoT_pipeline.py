"""
Chain-of-Thought (CoT; Wei et al., 2022) with an AgenticCore processor.

    1. generate_chain   the cot_generator agent writes a step-by-step chain of thought
    2. process          the processor (GoA / MoA / reasoning) answers the ORIGINAL question,
                        with the chain added to its context ("check every step")

          question ──► cot_generator ──► chain ──┐
          question + evidence ───────────────────┴──► processor ──► answer

The chain is a THOUGHT; the processor turns it into the answer. If the chain cannot be generated
the processor answers without it (reported in `errors`), so a question never fails because of CoT.

Demo (run from the repository root, with the vLLM server up):
    python -m pipelines.ThoughtCore.CoT.CoT_pipeline "Which is larger, 2^10 or 10^3?" --processor reasoning
"""
import logging
from time import perf_counter
from typing import Callable, Optional

from pipelines.ThoughtCore.common import cli
from pipelines.ThoughtCore.common.processors import ProcessorSettings, process
from pipelines.ThoughtCore.common.result import build_result, time_stage
from pipelines.ThoughtCore.common.thought_prompts import combine_context
from pipelines.ThoughtCore.CoT.services.cot_generation_service import generate_chain
from pipelines.ThoughtCore.CoT.services.prompts import chain_block
from pipelines.ThoughtCore.CoT.utils.cot_configs import COT_TEMPERATURE
from pipelines.main.core.observability.usage_tracker import track_usage

logger = logging.getLogger(__name__)
SCHEME = "cot"


def run_cot(query: str, context: str = "", processor: str = "goa", settings: Optional[ProcessorSettings] = None,
            on_step: Optional[Callable[[str, dict, float], None]] = None) -> dict:
    """Generate one chain of thought, then let the processor answer with it. Returns the ThoughtCore output shape."""
    query = query.strip()
    start, timings, errors = perf_counter(), {}, []

    with track_usage() as usage:
        # ---- 1. the thought: one chain of thought ----
        with time_stage(timings, "generate_chain"):
            try:
                chain = generate_chain(query, context, COT_TEMPERATURE)
            except Exception as error:
                logger.warning("CoT chain generation failed: %s", error)
                chain = {"steps": [], "draft_answer": "", "confidence": None}
                errors.append(f"chain-of-thought generation failed, the processor answers without a chain: {error}")
        if on_step:
            on_step("generate_chain", chain, timings["generate_chain"])

        # ---- 2. the processor answers the question with the chain in its context ----
        with time_stage(timings, "process"):
            answer = process(processor, query, combine_context(context, chain_block(chain) if chain["steps"] else ""), settings)
        if on_step:
            on_step("process", answer, timings["process"])

    return build_result(
        SCHEME, processor, query, answer,
        thoughts={"chain": chain, "processed": answer},
        structure={"thoughts": 1 if chain["steps"] else 0, "chain_steps": len(chain["steps"]), "processor_runs": 1,
                   "processor_changed_draft": bool(chain["draft_answer"]) and chain["draft_answer"] != answer["final_answer"]},
        timings=timings, latency=perf_counter() - start, usage=usage.as_dict(), errors=errors + answer["errors"],
    )


if __name__ == "__main__":
    args = cli.base_parser("Demo: Chain-of-Thought + processor on one question").parse_args()
    result = run_cot(args.query, cli.read_context(args), args.processor, cli.settings_from_args(args), on_step=cli.print_step)
    print("\nChain of thought:")
    for number, step in enumerate(result["thoughts"]["chain"]["steps"], start=1):
        print(f"  {number}. {step}")
    print(f"  draft answer: {result['thoughts']['chain']['draft_answer']}")
    cli.print_summary(result)
    cli.save_result(result, args.save)
