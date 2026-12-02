"""
The CONTROLLER agents of ThoughtCore: plain single LLM agents that decide which thoughts to think.

    cot_generator             CoT / SC-CoT   writes a chain of thought
    tot_proposer              ToT            proposes next steps
    tot_evaluator             ToT            values a partial solution (sure / likely / impossible)
    agot_thought_generator    AGoT           creates the thoughts (and edges) of one graph layer
    agot_complexity_checker   AGoT           decides whether a thought gets its own nested graph

Their YAMLs live in pipelines/config/agent/main/<role>.yaml and their schemas in
pipelines/config/schema/main/<role>.schema.json. They never ANSWER a thought: that is the job of
the processor (GoA / MoA / reasoning, see processors.py).
"""
import copy
from functools import lru_cache
from typing import Optional

from pipelines.AgenticCore.common.agent_utils import get_agent
from pipelines.main.agent_init import LLMAgent

MAIN_AGENTS_DIR = "pipelines/config/agent/main"


def controller(role: str) -> LLMAgent:
    """The (cached) LLMAgent of one controller role."""
    return get_agent(f"{MAIN_AGENTS_DIR}/{role}.yaml")


@lru_cache(maxsize=None)
def response_format_with_limit(role: str, array_key: str, limit: int) -> dict:
    """
    The role's schema with `maxItems = limit` on one array, so constrained decoding cannot produce
    more thoughts than asked for (the same trick GoA's node sampler uses for k).
    """
    schema = copy.deepcopy(controller(role).agent_schema)
    schema["properties"][array_key]["maxItems"] = limit
    return {"type": "json_schema", "json_schema": {"name": role, "schema": schema, "strict": True}}


def ask_controller(role: str, user_prompt: str, array_key: Optional[str] = None, limit: Optional[int] = None,
                   temperature: Optional[float] = None) -> dict:
    """Send one prompt to a controller agent and return its parsed JSON answer."""
    extra_args = {}
    if array_key and limit:
        extra_args["response_format"] = response_format_with_limit(role, array_key, limit)
    if temperature is not None:
        extra_args["temperature"] = temperature
    return controller(role).generate_llm_response(user_prompt, extra_args=extra_args or None)
