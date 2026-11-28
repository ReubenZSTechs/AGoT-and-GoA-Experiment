"""
Mixture-of-Agents (MoA) pipeline — fixed proposers in layers, then one aggregator.

Based on "Mixture-of-Agents Enhances Large Language Model Capabilities" (Wang et al., 2024,
arXiv 2406.04692):

    proposer_layer (1)    n fixed proposers answer independently (in parallel)
          |
    proposer_layer (2..L) each proposer reads ALL answers of the previous layer and improves its own
          |                (the graph loops back to proposer_layer until L layers are done)
    aggregate             the aggregator synthesises the last layer into one final answer

It is the baseline for Graph-of-Agents: the proposers are drawn from the same hub agents
(pipelines/config/agent/hub), use the same model and the same output schema, but there is no
node sampling, no scoring between agents and no directed message passing.

There is NO retrieval: the caller passes the question and the evidence that comes with it.

Demo (run from the repository root, with the vLLM server up):
    python -m pipelines.AgenticCore.MoA.MoA_pipeline "Which is larger, 2^10 or 10^3?" --layers 2
"""
import argparse
import json
from functools import lru_cache
from time import perf_counter
from typing import Callable, Optional

from langgraph.graph import END, START, StateGraph

from pipelines.AgenticCore.MoA.services.agent_pool import default_layers, list_proposers
from pipelines.AgenticCore.MoA.services.aggregation_service import aggregate
from pipelines.AgenticCore.MoA.services.proposer_service import run_proposer_layer
from pipelines.AgenticCore.MoA.states import MoAState
from pipelines.AgenticCore.MoA.utils.moa_configs import MAX_LAYERS
from pipelines.main.core.decorators.log_node_call import log_node
from pipelines.main.core.observability.usage_tracker import track_usage


# =========================================================
# MoA NODES
# =========================================================
@log_node("moa.proposer_layer")
def proposer_layer_node(state: MoAState) -> dict:
    previous = state["layer_responses"][-1] if state.get("layer_responses") else None
    responses, errors = run_proposer_layer(state["query"], state["context"], state["proposers"], previous)
    if not responses:
        raise RuntimeError("every proposer failed in the first layer: " + "; ".join(errors))
    return {"layer": state.get("layer", 0) + 1, "layer_responses": [responses], "errors": errors}


@log_node("moa.aggregate")
def aggregate_node(state: MoAState) -> dict:
    final_answer, errors = aggregate(state["query"], state["context"], state["layer_responses"][-1])
    return {"final_answer": final_answer, "errors": errors}


def next_step(state: MoAState) -> str:
    """Loop back for another proposer layer until `layers` are done, then aggregate."""
    return "proposer_layer" if state["layer"] < state["layers"] else "aggregate"


# =========================================================
# MoA GRAPH
# =========================================================
@lru_cache(maxsize=1)
def build_moa_graph():
    graph = StateGraph(MoAState)
    graph.add_node("proposer_layer", proposer_layer_node)
    graph.add_node("aggregate", aggregate_node)

    graph.add_edge(START, "proposer_layer")
    graph.add_conditional_edges("proposer_layer", next_step, {"proposer_layer": "proposer_layer", "aggregate": "aggregate"})
    graph.add_edge("aggregate", END)
    return graph.compile()


# =========================================================
# RUNNING MoA
# =========================================================
def collect_agent_outputs(layer_responses: list[dict]) -> dict:
    """{role: {"layer_1": response, "layer_2": response, ...}} to follow one proposer through the layers."""
    outputs: dict[str, dict] = {}
    for number, responses in enumerate(layer_responses, start=1):
        for role, response in responses.items():
            outputs.setdefault(role, {})[f"layer_{number}"] = response
    return outputs


def run_moa(query: str, context: str = "", layers: Optional[int] = None, proposers: Optional[list[str]] = None,
            on_step: Optional[Callable[[str, dict, float], None]] = None) -> dict:
    """
    Run Mixture-of-Agents for one question.

    Args:
        query:      the question, including any instruction on the answer format.
        context:    evidence that comes with the question ("" when there is none). Not retrieved.
        layers:     number of proposer layers before the aggregator (default: configs/agents.yaml).
        proposers:  proposer roles (default: the fixed proposers in configs/agents.yaml).
        on_step:    optional callback(step_name, node_update, seconds), called after each node.

    Returns a dict with: method, query, final_answer, proposers, layers, agent_outputs,
    timings, latency, usage, errors. `final_answer["final_answer"]` is the short answer to score.
    """
    layers = default_layers() if layers is None else int(layers)
    if not 1 <= layers <= MAX_LAYERS:
        raise ValueError(f"layers must be between 1 and {MAX_LAYERS}, got {layers}")
    proposers = list(proposers or list_proposers())

    start_time = perf_counter()
    initial_state = {
        "query": query.strip(),
        "context": (context or "").strip(),
        "proposers": proposers,
        "layers": layers,
        "layer": 0,
        "layer_responses": [],
        "errors": [],
    }

    final_state, timings, step_start, layer_count = initial_state, {}, perf_counter(), 0
    with track_usage() as usage:
        for mode, chunk in build_moa_graph().stream(initial_state, stream_mode=["updates", "values"]):
            if mode == "values":
                final_state = chunk
                continue
            for node_name, update in chunk.items():
                if node_name == "proposer_layer":
                    layer_count += 1
                    node_name = f"proposer_layer_{layer_count}"
                seconds = round(perf_counter() - step_start, 3)
                timings[node_name] = seconds
                if on_step:
                    on_step(node_name, update or {}, seconds)
            step_start = perf_counter()

    return {
        "method": "moa",
        "query": final_state["query"],
        "final_answer": final_state["final_answer"],
        "proposers": proposers,
        "layers": layers,
        "agent_outputs": collect_agent_outputs(final_state["layer_responses"]),
        "timings": timings,
        "latency": round(perf_counter() - start_time, 3),
        "usage": usage.as_dict(),
        "errors": final_state.get("errors", []),
    }


# =========================================================
# DEMO
# =========================================================
def demo(query: str, context: str = "", layers: Optional[int] = None) -> dict:
    print(f"\n{'=' * 80}\nRUNNING MIXTURE-OF-AGENTS\n{'=' * 80}")
    result = run_moa(query, context, layers, on_step=lambda name, _, s: print(f"  done: {name:<18} {s:>7.2f}s"))

    print("\nFinal answer per proposer and layer:")
    for role, by_layer in result["agent_outputs"].items():
        answers = " -> ".join(str(response.get("final_answer", "")) for response in by_layer.values())
        print(f"  {role:<28} {answers}")

    final_answer = result["final_answer"]
    print(f"\nFINAL ANSWER ({final_answer['method']}): {final_answer['final_answer']}")
    print(f"Explanation: {final_answer['answer']}")
    print(f"Confidence : {final_answer.get('confidence')}")
    usage = result["usage"]
    print(f"\nLatency {result['latency']:.2f}s | LLM calls {usage['calls']} | "
          f"prompt tokens {usage['prompt_tokens']} | completion tokens {usage['completion_tokens']}")
    for error in result["errors"]:
        print(f"[warning] {error}")
    return result


def parse_args():
    parser = argparse.ArgumentParser(description="Demo: Mixture-of-Agents on one question")
    parser.add_argument("query", help="the question (include any answer-format instruction)")
    parser.add_argument("--context-file", help="text file with the evidence that comes with the question")
    parser.add_argument("--layers", type=int, default=None, help="proposer layers before the aggregator")
    parser.add_argument("--save", help="also write the full result to this JSON file")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    context_text = open(args.context_file, encoding="utf-8").read() if args.context_file else ""
    demo_result = demo(args.query, context_text, args.layers)
    if args.save:
        with open(args.save, "w", encoding="utf-8") as output_file:
            json.dump(demo_result, output_file, ensure_ascii=False, indent=2, default=str)
        print(f"\nFull result written to {args.save}")
