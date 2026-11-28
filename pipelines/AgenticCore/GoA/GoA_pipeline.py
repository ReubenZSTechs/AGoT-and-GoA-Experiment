"""
Graph-of-Agents (GoA) pipeline — several specialist agents answer one question together.

Based on "Graph-of-Agents: A Graph-based Framework for Multi-Agent LLM Collaboration"
(Yun et al., ICLR 2026, arXiv 2604.17148). The agents are the NODES of a graph, and how
much they trust each other's answers decides the EDGES:

    node_sampling         Meta-LLM picks the k best agents from their model cards
          |
    initial_responses     every chosen agent answers on its own (in parallel)
          |
    edge_sampling         agents score each other -> relevance S_j, pruning, source->target edges
          |
    source_to_target      targets refine using their sources' answers
          |
    target_to_source      sources finalise using their targets' refined answers
          |
    graph_pooling         mean (Meta-LLM synthesis) or max (best agent) -> one final answer

There is NO retrieval step. The caller passes the question and, optionally, the evidence that
comes with it (e.g. the HotpotQA paragraphs); every agent sees that same context. This is
also the interface AGoT will use when GoA processes its thoughts.

Demo (run from the repository root, with the vLLM server up):
    python -m pipelines.AgenticCore.GoA.GoA_pipeline "Which is larger, 2^10 or 10^3?" --k 3
    python -m pipelines.AgenticCore.GoA.GoA_pipeline "Who directed the film?" --context-file ctx.txt
"""
import argparse
import json
from functools import lru_cache
from time import perf_counter
from typing import Callable, Optional

from langgraph.graph import END, START, StateGraph

from pipelines.AgenticCore.GoA.services.agent_pool import get_hub_agent, get_main_agent, list_roles, load_agent_cards
from pipelines.AgenticCore.GoA.services.edge_sampling_service import edge_sampling
from pipelines.AgenticCore.GoA.services.graph_pooling_service import graph_pooling
from pipelines.AgenticCore.GoA.services.message_passing_service import pass_source_to_target, pass_target_to_source
from pipelines.AgenticCore.GoA.services.node_sampling_service import node_sampling
from pipelines.AgenticCore.GoA.services.response_service import generate_initial_responses
from pipelines.AgenticCore.GoA.states import GoAState
from pipelines.AgenticCore.GoA.utils.goa_configs import (
    DEFAULT_K,
    DEFAULT_POOLING,
    EDGE_THRESHOLD,
    GRAPH_POOLER_AGENT,
    MAX_K,
    NODE_SAMPLER_AGENT,
    POOLING_METHODS,
)
from pipelines.main.core.decorators.log_node_call import log_node
from pipelines.main.core.observability.usage_tracker import track_usage


# =========================================================
# GoA NODES
# Each node reads what it needs from the state, calls one service, and returns only the
# keys it changed. The algorithm itself lives in services/.
# =========================================================
@log_node("goa.node_sampling")
def node_sampling_node(state: GoAState) -> dict:
    selected_agents, errors = node_sampling(state["query"], state["k"])
    return {"selected_agents": selected_agents, "errors": errors}


@log_node("goa.initial_responses")
def initial_responses_node(state: GoAState) -> dict:
    responses, errors = generate_initial_responses(state["selected_agents"], state["query"], state["context"])
    if not responses:
        raise RuntimeError("every selected agent failed to answer: " + "; ".join(errors))
    return {"initial_responses": responses, "errors": errors}


@log_node("goa.edge_sampling")
def edge_sampling_node(state: GoAState) -> dict:
    return edge_sampling(state["query"], state["initial_responses"], state["threshold"])
    # -> score_matrix, relevance, ranking, pruned_agents, edges, errors


@log_node("goa.source_to_target")
def source_to_target_node(state: GoAState) -> dict:
    forward, errors = pass_source_to_target(
        state["query"], state["context"], state["initial_responses"], state["edges"], state["ranking"]
    )
    return {"forward_responses": forward, "errors": errors}


@log_node("goa.target_to_source")
def target_to_source_node(state: GoAState) -> dict:
    final, errors = pass_target_to_source(
        state["query"], state["context"], state["forward_responses"], state["edges"], state["ranking"]
    )
    return {"final_responses": final, "errors": errors}


@log_node("goa.graph_pooling")
def graph_pooling_node(state: GoAState) -> dict:
    final_answer, errors = graph_pooling(
        state["query"], state["final_responses"], state["relevance"], state["ranking"],
        algorithm=state["pooling"], context=state["context"],
    )
    return {"final_answer": final_answer, "errors": errors}


# =========================================================
# GoA GRAPH
# =========================================================
@lru_cache(maxsize=1)
def build_goa_graph():
    """
    Wire the nodes together and compile the graph (done once, then cached).

    The graph is a straight line: every step needs the result of the step before it.
    The parallel work (several agents at once) happens *inside* each node.
    """
    graph = StateGraph(GoAState)

    graph.add_node("node_sampling", node_sampling_node)
    graph.add_node("initial_responses", initial_responses_node)
    graph.add_node("edge_sampling", edge_sampling_node)
    graph.add_node("source_to_target", source_to_target_node)
    graph.add_node("target_to_source", target_to_source_node)
    graph.add_node("graph_pooling", graph_pooling_node)

    graph.add_edge(START, "node_sampling")
    graph.add_edge("node_sampling", "initial_responses")
    graph.add_edge("initial_responses", "edge_sampling")
    graph.add_edge("edge_sampling", "source_to_target")
    graph.add_edge("source_to_target", "target_to_source")
    graph.add_edge("target_to_source", "graph_pooling")
    graph.add_edge("graph_pooling", END)

    return graph.compile()


# =========================================================
# RUNNING GoA
# =========================================================
def collect_agent_outputs(state: dict) -> dict:
    """
    Group every answer by agent so you can follow one agent through the algorithm:
        {role: {"relevance", "pruned", "initial", "source_to_target", "target_to_source"}}
    Pruned agents only have an initial answer.
    """
    pruned = set(state.get("pruned_agents", []))
    return {
        role: {
            "relevance": state.get("relevance", {}).get(role),
            "pruned": role in pruned,
            "initial": initial,
            "source_to_target": state.get("forward_responses", {}).get(role),
            "target_to_source": state.get("final_responses", {}).get(role),
        }
        for role, initial in state.get("initial_responses", {}).items()
    }


def run_goa(query: str, context: str = "", k: int = DEFAULT_K, threshold: float = EDGE_THRESHOLD,
            pooling: str = DEFAULT_POOLING, on_step: Optional[Callable[[str, dict, float], None]] = None) -> dict:
    """
    Run the whole Graph-of-Agents pipeline for one question.

    Args:
        query:      the question, including any instruction on the answer format.
        context:    evidence that comes with the question ("" when there is none). Not retrieved.
        k:          number of agents to select (1..MAX_K).
        threshold:  agents with relevance S_j below this are pruned (paper: 0.05).
        pooling:    "mean" (graph_pooler synthesis) or "max" (best agent's answer).
        on_step:    optional callback(node_name, node_update, seconds), called after each node.

    Returns a dict with: method, query, final_answer, selected_agents, ranking, pruned_agents,
    relevance, score_matrix, edges, agent_outputs, timings, latency, usage, errors.
    `final_answer["final_answer"]` is the short answer to score.
    """
    if pooling not in POOLING_METHODS:
        raise ValueError(f"pooling must be one of {POOLING_METHODS}, got {pooling!r}")

    start_time = perf_counter()
    initial_state = {
        "query": query.strip(),
        "context": (context or "").strip(),
        "k": k,
        "threshold": float(threshold),
        "pooling": pooling,
        "errors": [],
    }

    # stream() instead of invoke(): "updates" tells us when each node finishes (for timings),
    # "values" gives the full state after each step; the last one is the final state.
    final_state, timings, step_start = initial_state, {}, perf_counter()
    with track_usage() as usage:
        for mode, chunk in build_goa_graph().stream(initial_state, stream_mode=["updates", "values"]):
            if mode == "values":
                final_state = chunk
                continue
            for node_name, update in chunk.items():
                seconds = round(perf_counter() - step_start, 3)
                timings[node_name] = seconds
                if on_step:
                    on_step(node_name, update or {}, seconds)
            step_start = perf_counter()

    return {
        "method": "goa",
        "query": final_state["query"],
        "final_answer": final_state["final_answer"],
        "selected_agents": final_state["selected_agents"],
        "ranking": final_state["ranking"],
        "pruned_agents": final_state["pruned_agents"],
        "relevance": final_state["relevance"],
        "score_matrix": final_state["score_matrix"],
        "edges": final_state["edges"],
        "agent_outputs": collect_agent_outputs(final_state),
        "timings": timings,
        "latency": round(perf_counter() - start_time, 3),
        "usage": usage.as_dict(),
        "errors": final_state.get("errors", []),
    }


# =========================================================
# HEALTH CHECKS
# =========================================================
def list_agents() -> list[dict]:
    """The model cards of every agent the node sampler can choose from."""
    return list(load_agent_cards())


def check_component(check) -> str:
    """Run one health check and return "ok" or the error message."""
    try:
        check()
        return "ok"
    except Exception as error:
        return f"error: {error}"


def check_llm_server() -> None:
    agent = get_main_agent(NODE_SAMPLER_AGENT)
    served = [model.id for model in agent.client.models.list().data]
    if agent.agent_model not in served:
        raise RuntimeError(f"model '{agent.agent_model}' not served at {agent.agent_url}; found {served}")


def check_agent_configs() -> None:
    """Every hub and main agent config (and its schema) must load."""
    for role in list_roles():
        get_hub_agent(role)
    get_main_agent(NODE_SAMPLER_AGENT)
    get_main_agent(GRAPH_POOLER_AGENT)


def health() -> dict:
    components = {
        "llm": check_component(check_llm_server),
        "agent_configs": check_component(check_agent_configs),
    }
    status = "ok" if all(value == "ok" for value in components.values()) else "degraded"
    return {"status": status, "components": components}


# =========================================================
# DEMO
# =========================================================
def print_section(title: str) -> None:
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


def print_progress(node_name: str, update: dict, seconds: float) -> None:
    print(f"  done: {node_name:<18} {seconds:>7.2f}s")


def print_score_matrix(score_matrix: dict, roles: list[str]) -> None:
    """Rows = the agent giving the score, columns = the agent being scored."""
    width = max(len(role) for role in roles) + 2
    print("scorer \\ scored".ljust(width) + "".join(role[:12].rjust(14) for role in roles))
    for scorer in roles:
        row = score_matrix.get(scorer, {})
        cells = "".join((f"{row[role]:.2f}" if role in row else "-").rjust(14) for role in roles)
        print(scorer.ljust(width) + cells)


def demo(query: str, context: str = "", k: int = DEFAULT_K, pooling: str = DEFAULT_POOLING,
         threshold: float = EDGE_THRESHOLD) -> dict:
    print_section("1. RUNNING THE GRAPH-OF-AGENTS PIPELINE")
    result = run_goa(query, context, k, threshold, pooling, on_step=print_progress)

    print_section("2. NODE SAMPLING — selected agents")
    for role in result["selected_agents"]:
        print(f"  - {role}")

    print_section("3. INITIAL RESPONSES")
    for role, outputs in result["agent_outputs"].items():
        initial = outputs["initial"]
        print(f"\n[{role}] (confidence {initial.get('confidence')}) final answer: {initial.get('final_answer', '')}")

    print_section("4. EDGE SAMPLING — scores, relevance and edges")
    roles = list(result["agent_outputs"])
    if result["score_matrix"]:
        print_score_matrix(result["score_matrix"], roles)
    print("\nRelevance S_j (sum of the scores received, average = 1):")
    for role in sorted(result["relevance"], key=result["relevance"].get, reverse=True):
        status = "PRUNED" if role in result["pruned_agents"] else "kept"
        print(f"  {role:<28} {result['relevance'][role]:.3f}  {status}")
    print("\nEdges (source -> target, weight):")
    for edge in result["edges"]:
        print(f"  {edge['source']} -> {edge['target']}  ({edge['weight']:.2f})")
    if not result["edges"]:
        print("  (none: only one agent in the graph)")

    print_section("5. MESSAGE PASSING — how each final answer changed")
    for role in result["ranking"]:
        outputs = result["agent_outputs"][role]
        print(f"\n[{role}]")
        print(f"  initial          : {outputs['initial'].get('final_answer', '')}")
        print(f"  source -> target : {outputs['source_to_target'].get('final_answer', '')}")
        print(f"  target -> source : {outputs['target_to_source'].get('final_answer', '')}")

    final_answer = result["final_answer"]
    print_section(f"6. FINAL ANSWER ({final_answer['method']} pooling)")
    print(f"Final answer     : {final_answer['final_answer']}")
    print(f"Explanation      : {final_answer['answer']}")
    print(f"Integrated agents: {', '.join(final_answer['integrated_agents'])}")
    print(f"Confidence       : {final_answer.get('confidence')}")
    for disagreement in final_answer.get("unresolved_disagreements") or []:
        print(f"Unresolved: {disagreement}")

    print_section("7. TIMINGS, USAGE AND WARNINGS")
    for node_name, seconds in result["timings"].items():
        print(f"  {node_name:<18} {seconds:>7.2f}s")
    print(f"  {'total':<18} {result['latency']:>7.2f}s")
    usage = result["usage"]
    print(f"  LLM calls: {usage['calls']}, prompt tokens: {usage['prompt_tokens']}, completion tokens: {usage['completion_tokens']}")
    for error in result["errors"]:
        print(f"[warning] {error}")

    return result


def read_text_file(path: Optional[str]) -> str:
    if not path:
        return ""
    with open(path, "r", encoding="utf-8") as file:
        return file.read()


def parse_args():
    parser = argparse.ArgumentParser(description="Demo: Graph-of-Agents on one question")
    parser.add_argument("query", help="the question (include any answer-format instruction)")
    parser.add_argument("--context-file", help="text file with the evidence that comes with the question")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help=f"number of agents (1-{MAX_K})")
    parser.add_argument("--pooling", choices=POOLING_METHODS, default=DEFAULT_POOLING)
    parser.add_argument("--threshold", type=float, default=EDGE_THRESHOLD, help="edge-sampling pruning threshold")
    parser.add_argument("--save", help="also write the full result to this JSON file")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    demo_result = demo(args.query, read_text_file(args.context_file), args.k, args.pooling, args.threshold)
    if args.save:
        with open(args.save, "w", encoding="utf-8") as output_file:
            json.dump(demo_result, output_file, ensure_ascii=False, indent=2, default=str)
        print(f"\nFull result written to {args.save}")
