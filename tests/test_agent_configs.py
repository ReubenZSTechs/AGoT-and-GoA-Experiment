from pathlib import Path

import yaml

from pipelines.AgenticCore.GoA.services.agent_pool import get_hub_agent, list_roles, load_agent_cards
from pipelines.AgenticCore.MoA.services.agent_pool import get_aggregator, get_proposer, list_proposers

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_KEYS = set(yaml.safe_load((ROOT / "pipelines/config/agent/agent_template.yaml").read_text()))


def test_pool_size_and_single_generalist():
    cards = load_agent_cards()
    assert 40 <= len(cards) <= 50
    assert len({card["role"] for card in cards}) == len(cards)
    assert sum(bool(card.get("generalist")) for card in cards) == 1


def test_every_agent_yaml_follows_the_template_and_loads():
    for path in sorted((ROOT / "pipelines/config/agent").glob("*/*.yaml")):
        config = yaml.safe_load(path.read_text())
        assert set(config) == TEMPLATE_KEYS, path.name
        assert config["agent"]["model_type"] == "llm"
        assert config["schema"]["enabled"] and (ROOT / config["schema"]["path"]).exists(), path.name
    for role in list_roles():
        assert get_hub_agent(role).agent_schema


def test_moa_proposers_are_hub_agents():
    assert set(list_proposers()) <= set(list_roles())
    for role in list_proposers():
        get_proposer(role)
    get_aggregator()
