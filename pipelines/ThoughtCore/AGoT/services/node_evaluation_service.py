"""
AGoT step 2b — EVALUATING a thought (the paper's Eval), which is where the processor comes in.

The AGoT paper does not say how a thought is answered. Here the processor (GoA / MoA / reasoning)
answers it, with the whole graph so far as context (Eval(t, G) in the paper):

    query   = "Main question: ... Step to solve now: <thought>"           (a sub-step)
    context = evidence + parent-graph background + the solved thoughts of this graph

The graph's own question is answered the same way, but with the graph's question as the query:
    top-level graph: the ORIGINAL question (with its answer-format instruction -> scored)
    nested graph:    the complex thought, as a sub-step
"""
from typing import Optional

from pipelines.ThoughtCore.AGoT.services.prompts import graph_block
from pipelines.ThoughtCore.common.processors import ProcessorSettings, process
from pipelines.ThoughtCore.common.thought_prompts import combine_context, subtask_query


def graph_context(context: str, background: str, nodes: list[dict]) -> str:
    solved = [node for node in nodes if node.get("result") is not None]
    return combine_context(context, background, graph_block(solved))


def evaluate_thought(processor: str, settings: Optional[ProcessorSettings], main_query: str, context: str,
                     background: str, nodes: list[dict], thought: str) -> dict:
    """Eval(t, G) for one simple thought."""
    return process(processor, subtask_query(main_query, thought), graph_context(context, background, nodes), settings)


def answer_graph_question(processor: str, settings: Optional[ProcessorSettings], main_query: str, graph_query: str,
                          context: str, background: str, nodes: list[dict], final_thought: Optional[str] = None) -> dict:
    """
    The answer of a whole graph.
      - with a thought marked final: Eval(t_final, G)
      - otherwise (layer limit reached): Eval(Φ(G), G), where Φ(G) = "answer the graph's question from all its thoughts"
    """
    nested = graph_query != main_query
    if nested:
        step = graph_query if not final_thought else f"{graph_query}\n(Planned final step: {final_thought})"
        query = subtask_query(main_query, step)
    else:
        query = main_query if not final_thought else f"{main_query}\n\n(Planned final step: {final_thought})"
    return process(processor, query, graph_context(context, background, nodes), settings)
