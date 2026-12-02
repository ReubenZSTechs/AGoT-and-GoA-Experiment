"""
ToT step 1 — the THOUGHT GENERATOR (the paper's "propose prompt").

For every kept state, the tot_proposer agent proposes `n` different next steps. Each proposal
becomes a new node of the tree, a child of that state.
"""
from pipelines.ThoughtCore.common.controllers import ask_controller
from pipelines.ThoughtCore.ToT.services.prompts import proposal_prompt
from pipelines.ThoughtCore.ToT.utils.tot_configs import PROPOSER_AGENT


def propose_thoughts(query: str, context: str, path: list[dict], n: int) -> list[str]:
    """
    Up to n different next steps after `path`. Empty and duplicate proposals are dropped.
    Raises if the agent fails (the caller records it and that state gets no children).
    """
    output = ask_controller(PROPOSER_AGENT, proposal_prompt(query, context, path, n), array_key="thoughts", limit=n)
    thoughts = []
    for thought in output.get("thoughts") or []:
        thought = " ".join(str(thought).split())
        if thought and thought not in thoughts:
            thoughts.append(thought)
    return thoughts[:n]
