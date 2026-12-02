"""
The THOUGHT PROCESSOR: the part of AgenticCore that turns one thought into an answer.

ThoughtCore methods decide WHICH thoughts to think (IO: none, CoT: one chain, SC-CoT: several
chains, ToT: a tree, AGoT: a graph). None of the papers says HOW a thought is turned into an
answer, so this project plugs in one of the three AgenticCore methods:

    "goa"        Graph-of-Agents      pipelines/AgenticCore/GoA       (k specialists, scoring, message passing)
    "moa"        Mixture-of-Agents    pipelines/AgenticCore/MoA       (fixed proposers in layers + aggregator)
    "reasoning"  one reasoning agent  pipelines/AgenticCore/reasoning (one LLM call)

Every scheme calls `process(processor, query, context, settings)` whenever a thought has to be
answered, so `agot-goa`, `agot-moa` and `agot-reasoning` differ ONLY in the processor.

    query    what to answer (a sub-step, or the original question with its answer-format instruction)
    context  the evidence of the question + whatever the scheme already worked out
"""
from dataclasses import asdict, dataclass
from typing import Optional

from pipelines.AgenticCore.GoA.utils.goa_configs import DEFAULT_K, DEFAULT_POOLING, EDGE_THRESHOLD

PROCESSORS = ("goa", "moa", "reasoning")


@dataclass
class ProcessorSettings:
    """The AgenticCore settings used for every thought (defaults = the AgenticCore experiment's defaults)."""
    k: int = DEFAULT_K                    # GoA: agents per thought
    threshold: float = EDGE_THRESHOLD     # GoA: edge-sampling pruning threshold
    pooling: str = DEFAULT_POOLING        # GoA: "mean" or "max"
    moa_layers: Optional[int] = None      # MoA: proposer layers (None = MoA configs/agents.yaml)

    def as_dict(self) -> dict:
        return asdict(self)


def run_processor(processor: str, query: str, context: str, settings: ProcessorSettings) -> dict:
    """Call one AgenticCore pipeline and return its full result. Imports are lazy (only what is used is loaded)."""
    if processor == "goa":
        from pipelines.AgenticCore.GoA.GoA_pipeline import run_goa
        return run_goa(query, context, k=settings.k, threshold=settings.threshold, pooling=settings.pooling)
    if processor == "moa":
        from pipelines.AgenticCore.MoA.MoA_pipeline import run_moa
        return run_moa(query, context, layers=settings.moa_layers)
    if processor == "reasoning":
        from pipelines.AgenticCore.reasoning.reasoning_pipeline import run_reasoning
        return run_reasoning(query, context)
    raise ValueError(f"unknown processor {processor!r}; choose from {PROCESSORS}")


def process(processor: str, query: str, context: str = "", settings: Optional[ProcessorSettings] = None) -> dict:
    """
    Answer one thought with the chosen processor.

    Returns a small, uniform dict (the full AgenticCore result is not kept, to keep traces readable):
        {"final_answer", "answer", "confidence", "processor", "latency", "errors"}
    Raises when the processor itself crashes; the scheme decides what to do then.

    Tokens and calls are NOT returned per thought: thoughts often run in parallel, and then a
    per-thought count would include its neighbours' calls. The scheme tracks the whole question instead.
    """
    result = run_processor(processor, query, context, settings or ProcessorSettings())
    final = result["final_answer"]
    return {
        "final_answer": str(final.get("final_answer") or "").strip(),
        "answer": str(final.get("answer") or "").strip(),
        "confidence": final.get("confidence"),
        "processor": processor,
        "latency": result.get("latency"),
        "errors": result.get("errors", []),
    }
