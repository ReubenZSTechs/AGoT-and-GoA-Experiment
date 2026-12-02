"""
How a thought is handed to the processor (shared by CoT, SC-CoT, ToT and AGoT).

A processor (GoA / MoA / reasoning) always receives a (query, context) pair. Two kinds of query occur:

1. A SUB-STEP (a thought of ToT or AGoT). The processor must solve only that step, so the query
   says so, shows the main question for reference, and asks for a short result instead of the
   main question's answer format:

        subtask_query(main_query, "Find the year the director of the film was born")

2. The FINAL step. The query is the original question, unchanged, so it still carries the
   dataset's answer-format instruction ("give only the letter A-D") and the scorers work as usual.

The context is always the question's own evidence first, followed by what the scheme has
worked out so far (a chain of thought, or the solved thoughts of a tree or graph):

        combine_context(evidence, solved_thoughts_block(nodes))
"""
from pipelines.AgenticCore.common.agent_utils import shorten

MAX_THOUGHT_CHARS = 400          # one thought, as shown to later steps
MAX_RESULT_CHARS = 300           # one thought's result, as shown to later steps

SUBTASK_INSTRUCTION = (
    "Solve ONLY the step above, using the context. In 'final_answer' give only the result of this step "
    "(a short value, fact, phrase or partial solution). The answer-format instruction of the main question "
    "does not apply to this step."
)


def subtask_query(main_query: str, thought: str) -> str:
    """The query for one sub-step (a thought) of the main question."""
    return (
        f"Main question (for reference):\n{main_query.strip()}\n\n"
        f"Step to solve now:\n{thought.strip()}\n\n"
        f"{SUBTASK_INSTRUCTION}"
    )


def solved_thought_line(node_id: str, thought: str, result: dict | None) -> str:
    """[L1N2] thought: ... -> result: ... (confidence 0.8)"""
    line = f"[{node_id}] thought: {shorten(thought, MAX_THOUGHT_CHARS)}"
    if result:
        line += f"\n    result: {shorten(result.get('final_answer', ''), MAX_RESULT_CHARS)}"
        if result.get("answer"):
            line += f"\n    why: {shorten(result['answer'], MAX_RESULT_CHARS)}"
        if result.get("confidence") is not None:
            line += f" (confidence {result['confidence']})"
    return line


def solved_thoughts_block(nodes: list[dict], title: str = "Solved steps so far") -> str:
    """
    The thoughts worked out so far, as one text block. Each node is a dict with "id", "thought"
    and "result" (the processor's answer, or None when it is not solved yet).
    """
    if not nodes:
        return ""
    lines = [f"{title} (written by other models; they may contain mistakes, so check them):"]
    lines += [solved_thought_line(node["id"], node["thought"], node.get("result")) for node in nodes]
    return "\n".join(lines)


def combine_context(*blocks: str) -> str:
    """Join the non-empty blocks with a blank line (the evidence comes first)."""
    return "\n\n".join(block.strip() for block in blocks if block and block.strip())
