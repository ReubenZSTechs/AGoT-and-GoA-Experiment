"""
The MoA agent pool: the fixed proposers and the aggregator from configs/agents.yaml.

The proposers are hub agents from pipelines/config/agent/hub (the same agents GoA can pick),
so GoA and MoA differ only in HOW the agents collaborate.
"""
from functools import lru_cache

import yaml

from pipelines.AgenticCore.common.agent_utils import get_agent
from pipelines.AgenticCore.MoA.utils.moa_configs import AGENTS_FILE, DEFAULT_LAYERS
from pipelines.main.agent_init import LLMAgent


@lru_cache(maxsize=1)
def load_moa_config() -> dict:
    with open(AGENTS_FILE, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_proposer_cards() -> list[dict]:
    return list(load_moa_config()["agents"])


def list_proposers() -> list[str]:
    """The fixed proposer roles, in the order of agents.yaml."""
    return [card["role"] for card in load_proposer_cards()]


def default_layers() -> int:
    return int(load_moa_config().get("layers", DEFAULT_LAYERS))


def get_proposer(role: str) -> LLMAgent:
    cards = {card["role"]: card for card in load_proposer_cards()}
    config = cards[role]["config"] if role in cards else f"pipelines/config/agent/hub/{role}.yaml"
    return get_agent(config)


def get_aggregator() -> LLMAgent:
    return get_agent(load_moa_config()["meta_agents"]["aggregator"])
