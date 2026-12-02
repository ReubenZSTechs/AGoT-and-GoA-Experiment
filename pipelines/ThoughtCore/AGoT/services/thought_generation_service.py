"""
AGoT step 1 — THOUGHT GENERATION (the paper's T_∅, T_0 and T_e).

The agot_thought_generator agent returns one layer:
    {"strategy": "...", "thoughts": [{"thought": "...", "parents": ["L1N1"], "is_final": false}, ...]}

The output is then CLEANED, because an LLM may break the rules:
    - empty or repeated thoughts are dropped, and at most n_max are kept;
    - parents must be ids of thoughts that already exist in this graph (others are dropped), so
      every edge points from an older layer to the new one and the graph stays acyclic;
    - in the first layer there is nothing to build on, so parents are cleared and "is_final" is ignored.
"""
from pipelines.ThoughtCore.AGoT.services import prompts
from pipelines.ThoughtCore.AGoT.utils.agot_configs import THOUGHT_GENERATOR_AGENT
from pipelines.ThoughtCore.common.controllers import ask_controller


def generate_layer(main_query: str, graph_query: str, context: str, background: str, nodes: list[dict],
                   layer: int, max_layers: int, n_max: int, nested: bool) -> dict:
    """
    One new layer for the graph. Returns {"strategy": str, "thoughts": [{"thought", "parents", "is_final"}]}.
    Raises if the agent fails (the caller ends the graph and answers from what exists).
    """
    if layer == 1 and not nested:
        prompt = prompts.initial_layer_prompt(graph_query, context, n_max)                               # T_∅
    elif layer == 1:
        prompt = prompts.nested_initial_layer_prompt(main_query, graph_query, context, background, n_max)  # T_0
    else:
        prompt = prompts.next_layer_prompt(main_query, graph_query, context, background, nodes, n_max, layer, max_layers)  # T_e

    output = ask_controller(THOUGHT_GENERATOR_AGENT, prompt, array_key="thoughts", limit=n_max)
    return clean_layer(output, existing_ids=[node["id"] for node in nodes], first_layer=(layer == 1), n_max=n_max)


def clean_layer(output: dict, existing_ids: list[str], first_layer: bool, n_max: int) -> dict:
    """Apply the rules above to the generator's raw output (a pure function, unit-tested)."""
    thoughts, seen = [], set()
    for item in output.get("thoughts") or []:
        if not isinstance(item, dict):
            continue
        text = " ".join(str(item.get("thought", "")).split())
        if not text or text in seen:
            continue
        seen.add(text)
        parents = [] if first_layer else [p for p in dict.fromkeys(item.get("parents") or []) if p in existing_ids]
        thoughts.append({"thought": text, "parents": parents, "is_final": bool(item.get("is_final")) and not first_layer})
        if len(thoughts) == n_max:
            break
    return {"strategy": str(output.get("strategy") or "").strip(), "thoughts": thoughts}
