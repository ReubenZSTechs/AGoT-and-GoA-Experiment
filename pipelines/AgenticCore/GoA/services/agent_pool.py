"""
The GoA agent pool: the model cards and the agents behind them.

In Graph-of-Agents every specialist agent is a *node* of the graph. Every node is an LLMAgent
(pipelines/main/agent_init.py) built from one YAML in pipelines/config/agent/hub/. All agents
run on the same vLLM model and share one output schema; what makes them different is the
expertise in their system prompt, described by their model card in configs/agents.yaml.
"""
from functools import lru_cache

import yaml

from pipelines.AgenticCore.common.agent_utils import (   # re-exported for the GoA services
    answer_text,
    final_answer_text,
    format_response_for_peers,
    get_agent,
    run_in_parallel,
)
from pipelines.AgenticCore.GoA.utils.goa_configs import AGENT_CARDS_FILE, HUB_AGENTS_DIR, MAIN_AGENTS_DIR
from pipelines.main.agent_init import LLMAgent

__all__ = ["answer_text", "final_answer_text", "format_response_for_peers", "run_in_parallel",
           "load_agent_cards", "list_roles", "get_hub_agent", "get_main_agent"]


@lru_cache(maxsize=1)
def load_agent_cards() -> tuple[dict, ...]:
    """
    Read the model cards from configs/agents.yaml (role, domain, task_specialization,
    special_features, config). The node sampler reads them to choose the agents.
    Returned as a tuple so the cached value cannot be changed by accident.
    """
    with open(AGENT_CARDS_FILE, "r", encoding="utf-8") as file:
        cards = yaml.safe_load(file)["agents"]
    return tuple(cards)


def list_roles() -> list[str]:
    """All hub agent roles, in the order of agents.yaml."""
    return [card["role"] for card in load_agent_cards()]


def get_hub_agent(role: str) -> LLMAgent:
    """Build (once) the specialist agent for a role, e.g. get_hub_agent("organic_chemist")."""
    cards = {card["role"]: card for card in load_agent_cards()}
    if role not in cards:
        raise KeyError(f"Unknown agent role '{role}'. Known roles: {', '.join(cards)}")
    return get_agent(cards[role].get("config") or str(HUB_AGENTS_DIR / f"{role}.yaml"))


def get_main_agent(name: str) -> LLMAgent:
    """Build (once) a Meta-LLM agent from pipelines/config/agent/main/, e.g. "node_sampler"."""
    return get_agent(str(MAIN_AGENTS_DIR / f"{name}.yaml"))
