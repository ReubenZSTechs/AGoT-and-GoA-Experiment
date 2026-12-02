"""
ToT step 2 — PROCESSING a thought (the part the ToT paper leaves open).

Every proposed thought is handed to the processor (GoA / MoA / reasoning) as a sub-step:

    query   = "Main question: ... Step to solve now: <thought>"     (common/thought_prompts.subtask_query)
    context = the question's evidence + the steps already solved on this path

The processor's answer becomes the node's "result", which the evaluator then judges and later
steps build on. The last step (answering from the best path) is in answer_from_path().
"""
from typing import Optional

from pipelines.ThoughtCore.common.processors import ProcessorSettings, process
from pipelines.ThoughtCore.common.thought_prompts import combine_context, solved_thoughts_block, subtask_query


def process_thought(processor: str, settings: Optional[ProcessorSettings], query: str, context: str,
                    path_before: list[dict], thought: str) -> dict:
    """Solve one thought, given the steps before it on its path."""
    return process(processor, subtask_query(query, thought), combine_context(context, solved_thoughts_block(path_before)), settings)


def answer_from_path(processor: str, settings: Optional[ProcessorSettings], query: str, context: str, path: list[dict]) -> dict:
    """The final answer: the ORIGINAL question (with its answer format), with the best path in the context."""
    block = solved_thoughts_block(path, title="Best reasoning path found by a tree search")
    return process(processor, query, combine_context(context, block), settings)
