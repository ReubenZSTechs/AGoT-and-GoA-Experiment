"""
AGoT step 2a — the COMPLEXITY CHECK (the paper's C).

For every new thought, the agot_complexity_checker agent decides:
    simple  -> the processor answers it directly (Eval)
    complex -> it gets its own nested graph (only while depth < d_max)
"""
from pipelines.ThoughtCore.AGoT.services.prompts import complexity_prompt
from pipelines.ThoughtCore.AGoT.utils.agot_configs import COMPLEXITY_CHECKER_AGENT
from pipelines.ThoughtCore.common.controllers import ask_controller


def check_complexity(main_query: str, thought: str, nodes: list[dict]) -> tuple[bool, str]:
    """Returns (is_complex, reasoning). Raises if the agent fails (the caller then treats the thought as simple)."""
    output = ask_controller(COMPLEXITY_CHECKER_AGENT, complexity_prompt(main_query, thought, nodes))
    return bool(output.get("is_complex")), str(output.get("reasoning") or "")
