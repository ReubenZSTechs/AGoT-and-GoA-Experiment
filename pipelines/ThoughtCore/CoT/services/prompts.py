"""
Prompts of Chain-of-Thought (also used by SC-CoT).

    cot_prompt(query, context)   asks the cot_generator agent for a chain of thought
    chain_block(chain)           shows that chain to the processor, as part of its context
"""
from pipelines.AgenticCore.common.agent_utils import context_block, shorten
from pipelines.ThoughtCore.CoT.utils.cot_configs import MAX_STEP_CHARS


def cot_prompt(query: str, context: str) -> str:
    return (
        f"{context_block(context)}"
        f"Question:\n{query}\n\n"
        "Let's think step by step. Write the chain of thought as short steps in 'steps', then the answer it leads to "
        "in 'draft_answer' (in exactly the format the question asks for)."
    )


def chain_block(chain: dict, title: str = "Chain of thought") -> str:
    """
    Chain of thought (written by another model; check every step, it may contain mistakes):
    1. ...
    2. ...
    Draft answer: B
    """
    steps = chain.get("steps") or []
    lines = [f"{title} (written by another model; check every step, it may contain mistakes):"]
    lines += [f"{number}. {shorten(step, MAX_STEP_CHARS)}" for number, step in enumerate(steps, start=1)]
    if chain.get("draft_answer"):
        lines.append(f"Draft answer: {chain['draft_answer']}")
    return "\n".join(lines)
