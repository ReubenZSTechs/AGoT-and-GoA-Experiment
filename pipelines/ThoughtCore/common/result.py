"""
The output shape of every ThoughtCore pipeline, plus a tiny timer for the pipeline stages.

It is the AgenticCore shape (so experiments/evaluation works unchanged) plus four keys:

    method        "<scheme>-<processor>", e.g. "agot-goa"
    scheme        "io" | "cot" | "sc_cot" | "tot" | "agot"
    processor     "goa" | "moa" | "reasoning"
    final_answer  {"method", "final_answer", "answer", "confidence"}   -> final_answer["final_answer"] is scored
    thoughts      the trace: what was thought and what the processor answered for each thought
    structure     numbers describing the trace (thoughts, processor_runs, ...); averaged by the metrics
    timings       seconds per stage
    latency       wall-clock seconds for the whole question
    usage         tokens / calls / retries of ALL LLM calls (controller + processor)
    errors        non-fatal warnings (a step failed and a fallback was used)
"""
from contextlib import contextmanager
from time import perf_counter
from typing import Optional


def final_answer_dict(scheme: str, processed: Optional[dict]) -> dict:
    """The scored answer, taken from the processor's answer to the final step."""
    processed = processed or {}
    return {
        "method": scheme,
        "final_answer": processed.get("final_answer", ""),
        "answer": processed.get("answer", ""),
        "confidence": processed.get("confidence"),
    }


def build_result(scheme: str, processor: str, query: str, final: Optional[dict], thoughts, structure: dict,
                 timings: dict, latency: float, usage: dict, errors: list[str]) -> dict:
    return {
        "method": f"{scheme}-{processor}",
        "scheme": scheme,
        "processor": processor,
        "query": query,
        "final_answer": final_answer_dict(scheme, final),
        "thoughts": thoughts,
        "structure": structure,
        "timings": timings,
        "latency": round(latency, 3),
        "usage": usage,
        "errors": errors,
    }


@contextmanager
def time_stage(timings: dict, name: str):
    """
    with time_stage(timings, "generate_chain"):
        ...                        # timings["generate_chain"] = seconds it took
    """
    start = perf_counter()
    try:
        yield
    finally:
        timings[name] = round(timings.get(name, 0.0) + perf_counter() - start, 3)
