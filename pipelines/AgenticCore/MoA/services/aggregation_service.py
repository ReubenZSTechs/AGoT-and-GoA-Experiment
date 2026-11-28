"""
The final layer of Mixture-of-Agents: one aggregator turns the last proposer layer into the
final answer. If the aggregator fails, the most confident proposer answer is used instead
(and the fallback is reported), so a run always ends with an answer.
"""
import logging

from pipelines.AgenticCore.common.agent_utils import answer_text, clamp_confidence, final_answer_text, format_response_for_peers
from pipelines.AgenticCore.MoA.services import prompts
from pipelines.AgenticCore.MoA.services.agent_pool import get_aggregator

logger = logging.getLogger(__name__)


def aggregate(query: str, context: str, responses: dict[str, dict]) -> tuple[dict, list[str]]:
    """Returns (final_answer, errors); final_answer = {"method", "answer", "final_answer", "confidence", "reasoning", "integrated_agents"}."""
    shown = [format_response_for_peers(response) for response in responses.values()]
    try:
        output = get_aggregator().generate_llm_response(prompts.aggregate_prompt(query, context, shown))
        if not final_answer_text(output):
            raise ValueError("aggregator returned an empty final answer")
        return {
            "method": "aggregator",
            "answer": answer_text(output),
            "final_answer": final_answer_text(output),
            "confidence": clamp_confidence(output.get("confidence")),
            "reasoning": output.get("reasoning", ""),
            "integrated_agents": list(responses),
        }, []
    except Exception as error:
        logger.exception("MoA aggregation failed")
        role = max(responses, key=lambda r: clamp_confidence(responses[r].get("confidence")) or 0.0)
        best = responses[role]
        return {
            "method": "most_confident_proposer",
            "answer": answer_text(best),
            "final_answer": final_answer_text(best),
            "confidence": clamp_confidence(best.get("confidence")),
            "reasoning": best.get("reasoning", ""),
            "integrated_agents": [role],
        }, [f"aggregation failed, used the most confident proposer ({role}) instead: {error}"]
