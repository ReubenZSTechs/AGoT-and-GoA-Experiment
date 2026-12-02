"""
User-prompt templates of Adaptive Graph of Thoughts (system prompts are in the agents' YAML files).

The paper names three thought generators; they differ only in what they are shown:

    T_∅  first layer of the TOP graph       the question (+ evidence)
    T_0  first layer of a NESTED graph      the complex thought to break down + the parent graph as background
    T_e  any later layer                    the graph so far (ids, thoughts, results, edges), to build on

plus the complexity check C (is this thought simple enough for one step?).
"""
from pipelines.AgenticCore.common.agent_utils import context_block, shorten
from pipelines.ThoughtCore.common.thought_prompts import solved_thought_line

MAX_QUESTION_CHARS = 3000          # the main question, as shown to the complexity checker


def graph_block(nodes: list[dict], title: str = "Thoughts of the graph so far") -> str:
    """
    Thoughts of the graph so far:
    [L1N1] thought: ... -> result: ...
    [L2N1] (builds on L1N1) thought: ... -> result: ...
    """
    if not nodes:
        return ""
    lines = [f"{title} (results were written by other models and may contain mistakes):"]
    for node in nodes:
        thought = node["thought"] if not node.get("parents") else f"(builds on {', '.join(node['parents'])}) {node['thought']}"
        lines.append(solved_thought_line(node["id"], thought, node.get("result")))
    return "\n".join(lines)


def initial_layer_prompt(graph_query: str, context: str, n: int) -> str:
    """T_∅: the first layer of the top-level graph."""
    return (
        f"{context_block(context)}"
        f"Question:\n{graph_query}\n\n"
        f"Create the FIRST layer of the reasoning graph: at most {n} independent sub-questions or approaches that, once "
        "answered, help answer the question. Leave 'parents' empty."
    )


def nested_initial_layer_prompt(main_query: str, graph_query: str, context: str, background: str, n: int) -> str:
    """T_0: the first layer of a nested graph, which breaks down one complex thought."""
    return (
        f"{context_block(context)}"
        f"Main question (for reference):\n{main_query}\n\n"
        f"{background + chr(10) + chr(10) if background else ''}"
        f"Sub-question to break down now:\n{graph_query}\n\n"
        f"Create the FIRST layer of a nested reasoning graph for this sub-question: at most {n} simpler steps. "
        "Leave 'parents' empty."
    )


def next_layer_prompt(main_query: str, graph_query: str, context: str, background: str, nodes: list[dict],
                      n: int, layer: int, max_layers: int) -> str:
    """T_e: a later layer that builds on the results so far."""
    nested = graph_query != main_query
    question = (f"Main question (for reference):\n{main_query}\n\nSub-question this graph answers:\n{graph_query}"
                if nested else f"Question:\n{main_query}")
    return (
        f"{context_block(context)}"
        f"{question}\n\n"
        f"{background + chr(10) + chr(10) if background else ''}"
        f"{graph_block(nodes)}\n\n"
        f"Existing node ids: {', '.join(node['id'] for node in nodes)}\n\n"
        f"Create layer {layer} of at most {max_layers}: at most {n} new thoughts that build on the results above "
        "(list the ids they use in 'parents'). If the results already answer the "
        f"{'sub-question' if nested else 'question'}, create ONE thought with is_final = true instead."
    )


def complexity_prompt(main_query: str, thought: str, nodes: list[dict]) -> str:
    """C: is this thought simple (one step) or complex (needs its own nested graph)? (No evidence text: it is long.)"""
    return (
        f"Main question (for reference):\n{shorten(main_query, MAX_QUESTION_CHARS)}\n\n"
        f"{graph_block(nodes) + chr(10) + chr(10) if nodes else ''}"
        f"Thought to classify:\n{thought}\n\n"
        "Can this thought be answered in one step (simple), or does it need several dependent steps (complex)?"
    )
