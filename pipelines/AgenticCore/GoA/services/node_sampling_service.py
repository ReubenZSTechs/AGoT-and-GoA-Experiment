"""
Step 1 of Graph-of-Agents — node sampling.

Calling all 45 agents for every question would be slow and noisy ("agent explosion").
Instead a Meta-LLM (the node_sampler agent) reads the question and the agents' model
cards and picks only the k most suitable agents:

    V_s = MetaLLM(Top-k | question, model cards)

Example: a GPQA organic-synthesis question -> ["organic_chemist", "chemist", "analytical_chemist", ...]

The node sampler's output schema (pipelines/config/schema/main/node_sampler.schema.json) is
tightened at runtime: the allowed roles become an `enum` taken from the cards, so constrained
decoding can only produce real roles.
"""
import copy
import logging
from functools import lru_cache

from pipelines.AgenticCore.GoA.services import prompts
from pipelines.AgenticCore.GoA.services.agent_pool import get_main_agent, list_roles, load_agent_cards
from pipelines.AgenticCore.GoA.utils.goa_configs import GENERALIST_ROLE, MAX_K, NODE_SAMPLER_AGENT, NODE_SAMPLER_SCHEMA_FILE
from pipelines.main.agent_init import resolve_repo_path
from pipelines.main.utils.read_agent_schema import read_schema

logger = logging.getLogger(__name__)


def format_agent_cards() -> str:
    """Write every model card as a short block the node sampler can read."""
    blocks = []
    for card in load_agent_cards():
        title = f"- role: {card['role']}" + (" (generalist)" if card.get("generalist") else "")
        blocks.append(
            f"{title}\n"
            f"  domain: {card['domain']}\n"
            f"  task specialization: {card['task_specialization']}\n"
            f"  special features: {card['special_features']}"
        )
    return "\n".join(blocks)


@lru_cache(maxsize=None)
def node_sampler_response_format(k: int) -> dict:
    """The node sampler schema with the roles as an enum (built once per k)."""
    schema = copy.deepcopy(read_schema(resolve_repo_path(NODE_SAMPLER_SCHEMA_FILE)))
    if not schema:
        raise FileNotFoundError(f"Node sampler schema could not be read: {NODE_SAMPLER_SCHEMA_FILE}")
    items = schema["properties"]["selected_agents"]
    items["items"] = {"type": "string", "enum": list_roles()}
    items["maxItems"] = k
    return {"type": "json_schema", "json_schema": {"name": "node_sampler", "schema": schema, "strict": True}}


def validate_selection(selected: list[str], k: int) -> list[str]:
    """
    Make sure we end up with exactly k different, existing agents.

    The LLM may return an unknown role, a duplicate, or too few/many agents. We:
      1. keep known roles in the LLM's order and drop duplicates;
      2. cut the list to k;
      3. if it is too short, add the generalist first, then the other agents in card order.
    """
    known_roles = list_roles()

    agents = []
    for role in selected:
        if role in known_roles and role not in agents:
            agents.append(role)
    agents = agents[:k]

    for role in [GENERALIST_ROLE] + known_roles:
        if len(agents) >= k:
            break
        if role not in agents:
            agents.append(role)

    return agents


def node_sampling(query: str, k: int) -> tuple[list[str], list[str]]:
    """
    Choose the k agents that will form the graph.

    Returns (selected_agents, errors). If the node sampler fails, we fall back to
    the generalist (plus other agents to reach k) and report the problem in `errors`.
    """
    max_k = min(MAX_K, len(list_roles()))
    if not 1 <= k <= max_k:
        raise ValueError(f"k must be between 1 and {max_k}, got {k}")

    try:
        output = get_main_agent(NODE_SAMPLER_AGENT).generate_llm_response(
            prompts.node_sampling_prompt(query, k, format_agent_cards()),
            extra_args={"response_format": node_sampler_response_format(k)},
        )
        selected = output.get("selected_agents", [])
        errors = []
    except Exception as error:
        logger.exception("Node sampling failed")
        selected = []
        errors = [f"node sampling failed, using the fallback agents: {error}"]

    agents = validate_selection(selected, k)
    if selected and len([role for role in selected if role in agents]) < k:
        errors.append(f"node sampler returned {len(selected)} usable roles for k={k}; filled up with fallback agents")
    return agents, errors
