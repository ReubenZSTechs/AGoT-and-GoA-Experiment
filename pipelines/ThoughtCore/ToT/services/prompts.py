"""
User-prompt templates of Tree of Thoughts (the system prompts are in the agents' YAML files).

    proposal_prompt    tot_proposer: "propose n different next steps from this state"
    evaluation_prompt  tot_evaluator: "is this partial solution sure / likely / impossible?"

Both show the path of solved steps from the root to the current state.
"""
from pipelines.AgenticCore.common.agent_utils import context_block
from pipelines.ThoughtCore.common.thought_prompts import solved_thoughts_block


def path_block(path: list[dict]) -> str:
    return solved_thoughts_block(path, title="Steps solved on this path") or "No steps solved yet (this is the start)."


def proposal_prompt(query: str, context: str, path: list[dict], n: int) -> str:
    return (
        f"{context_block(context)}"
        f"Question:\n{query}\n\n"
        f"{path_block(path)}\n\n"
        f"Propose exactly {n} different possible next steps towards the answer."
    )


def evaluation_prompt(query: str, context: str, path: list[dict]) -> str:
    return (
        f"{context_block(context)}"
        f"Question:\n{query}\n\n"
        f"Partial solution to judge:\n{path_block(path)}\n\n"
        "Is this partial solution sure, likely or impossible to lead to the correct answer?"
    )
