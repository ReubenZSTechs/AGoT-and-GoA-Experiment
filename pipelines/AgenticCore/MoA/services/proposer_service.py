"""
The proposer layers of Mixture-of-Agents.

    layer 1      every proposer answers on its own, in parallel           y_i^1 = A_i(x)
    layer l > 1  every proposer reads ALL answers of layer l-1            y_i^l = A_i(x ⊕ y^{l-1})

Responses are shown anonymously (numbered 1..n), as in the paper. A proposer that fails in a
later layer keeps its previous answer, so a layer never shrinks; if every proposer fails in
layer 1 the run fails.
"""
import logging

from pipelines.AgenticCore.common.agent_utils import format_response_for_peers, run_in_parallel
from pipelines.AgenticCore.MoA.services import prompts
from pipelines.AgenticCore.MoA.services.agent_pool import get_proposer

logger = logging.getLogger(__name__)


def run_proposer_layer(query: str, context: str, proposers: list[str],
                       previous: dict[str, dict] | None) -> tuple[dict[str, dict], list[str]]:
    """
    Run one layer. `previous` is the last layer's {role: response}, or None for layer 1.
    Returns ({role: response}, errors).
    """
    if previous:
        shown = [format_response_for_peers(response) for response in previous.values()]
        user_prompt = prompts.refine_prompt(query, context, shown)
        step = "a refinement layer"
    else:
        user_prompt = prompts.proposer_prompt(query, context)
        step = "the first layer"

    results = run_in_parallel(lambda role: get_proposer(role).generate_llm_response(user_prompt), proposers)

    responses, errors = {}, []
    for role, result in results.items():
        if isinstance(result, Exception):
            logger.warning("Proposer %s failed in %s: %s", role, step, result)
            if previous and role in previous:
                responses[role] = previous[role]
                errors.append(f"proposer '{role}' failed in {step}, keeping its previous answer: {result}")
            else:
                errors.append(f"proposer '{role}' failed in {step} and was dropped: {result}")
        else:
            responses[role] = result
    return responses, errors
