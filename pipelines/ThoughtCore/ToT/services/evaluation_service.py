"""
ToT step 3 — the STATE EVALUATOR (the paper's "value prompt").

The tot_evaluator agent reads the path root -> new node (with the processor's results) and says
whether it is "sure", "likely" or "impossible" to reach the answer. The label becomes a number
(VALUE_MAP: 20 / 1 / 0.001), which BFS uses to choose the states it keeps.
"""
from pipelines.ThoughtCore.common.controllers import ask_controller
from pipelines.ThoughtCore.ToT.services.prompts import evaluation_prompt
from pipelines.ThoughtCore.ToT.utils.tot_configs import EVALUATOR_AGENT, VALUE_MAP


def evaluate_state(query: str, context: str, path: list[dict]) -> dict:
    """Returns {"value_label", "value", "value_reasoning"}. Raises if the agent fails."""
    output = ask_controller(EVALUATOR_AGENT, evaluation_prompt(query, context, path))
    label = str(output.get("value", "")).strip().lower()
    if label not in VALUE_MAP:
        raise ValueError(f"unknown value label {label!r}")
    return {"value_label": label, "value": VALUE_MAP[label], "value_reasoning": output.get("reasoning", "")}
