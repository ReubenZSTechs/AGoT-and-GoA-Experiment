"""
Generating a chain of thought (CoT and SC-CoT).

The cot_generator agent answers in pipelines/config/schema/main/cot_generator.schema.json:
    {"steps": ["...", "..."], "draft_answer": "B", "confidence": 0.7}
"""
from typing import Optional

from pipelines.ThoughtCore.common.controllers import ask_controller
from pipelines.ThoughtCore.CoT.services.prompts import cot_prompt
from pipelines.ThoughtCore.CoT.utils.cot_configs import COT_GENERATOR_AGENT


def generate_chain(query: str, context: str, temperature: Optional[float] = None) -> dict:
    """
    One chain of thought for the question. `temperature` overrides the YAML value (SC-CoT samples at 0.7
    so the chains differ). Raises if the agent fails; the caller decides on the fallback.
    """
    output = ask_controller(COT_GENERATOR_AGENT, cot_prompt(query, context), temperature=temperature)
    steps = [str(step).strip() for step in output.get("steps") or [] if str(step).strip()]
    return {"steps": steps, "draft_answer": str(output.get("draft_answer") or "").strip(),
            "confidence": output.get("confidence")}
