"""
Adaptive Graph of Thoughts (AGoT; Pandey et al., 2025, arXiv 2502.05078) with an AgenticCore processor.

AGoT builds a directed acyclic graph (DAG) of thoughts, one LAYER at a time (Algorithm 1 of the paper):

    generate_layer   the agot_thought_generator agent creates up to N_MAX new thoughts and their edges
         |           (T_∅ for the first layer, T_0 for the first layer of a nested graph, T_e later)
    process_layer    for every new thought, in parallel:
         |             C:    is it complex?  -> yes (and depth < D_MAX): solve it with a NESTED AGoT graph
         |             Eval: otherwise the PROCESSOR (GoA / MoA / reasoning) answers it
         |           a thought marked "final" ends the graph at once: Eval(t_final) is the graph's answer
         |──────────► back to generate_layer until L_MAX layers are done
    final_answer     Φ: the processor answers the graph's question from all its thoughts

Example (top-level graph, D_MAX 1, L_MAX 3, N_MAX 3):

    layer 1:   L1N1      L1N2      L1N3              independent sub-questions
                 │  ╲      │        (complex: nested graph L1N3.L1N1, L1N3.L1N2, ...)
    layer 2:   L2N1      L2N2                        build on layer-1 results (edges = "parents")
                 │       ╱
    layer 3:   L3N1 (is_final)                       answers the question -> done

The AGoT paper leaves open HOW a thought is answered (Eval). In this project the processor does it,
which is the whole point of the agot-goa / agot-moa / agot-reasoning comparison.

Demo (run from the repository root, with the vLLM server up):
    python -m pipelines.ThoughtCore.AGoT.AGoT_pipeline "Which is larger, 2^10 or 10^3?" --processor reasoning
"""
import logging
from functools import lru_cache
from time import perf_counter
from typing import Callable, Optional

from langgraph.graph import END, START, StateGraph

from pipelines.AgenticCore.common.agent_utils import run_in_parallel
from pipelines.ThoughtCore.AGoT.services.complexity_service import check_complexity
from pipelines.ThoughtCore.AGoT.services.node_evaluation_service import answer_graph_question, evaluate_thought
from pipelines.ThoughtCore.AGoT.services.prompts import graph_block
from pipelines.ThoughtCore.AGoT.services.thought_generation_service import generate_layer
from pipelines.ThoughtCore.AGoT.states.agot_state import AGoTState
from pipelines.ThoughtCore.AGoT.utils.agot_configs import D_MAX, L_MAX, N_MAX
from pipelines.ThoughtCore.common import cli
from pipelines.ThoughtCore.common.processors import ProcessorSettings
from pipelines.ThoughtCore.common.result import build_result
from pipelines.main.core.decorators.log_node_call import log_node
from pipelines.main.core.observability.usage_tracker import track_usage

logger = logging.getLogger(__name__)
SCHEME = "agot"


# =========================================================
# AGoT NODES (each returns only the keys it changed)
# =========================================================
@log_node("agot.generate_layer")
def generate_layer_node(state: AGoTState) -> dict:
    """Create the next layer of thoughts (T_∅ / T_0 / T_e)."""
    layer = state["layer"] + 1
    try:
        output = generate_layer(state["main_query"], state["graph_query"], state["context"], state["background"],
                                state["nodes"], layer, state["max_layers"], state["max_nodes"], nested=state["depth"] > 0)
    except Exception as error:
        logger.warning("AGoT thought generation failed: %s", error)
        return {"layer": layer, "new_nodes": [],
                "errors": [f"{state['id_prefix']}layer {layer}: thought generation failed, answering from the graph so far: {error}"]}

    thoughts, discarded = output["thoughts"], 0
    finals = [thought for thought in thoughts if thought["is_final"]]
    if finals:                                       # a final thought ends the graph: only it is evaluated
        discarded = len(thoughts) - 1
        thoughts = finals[:1]

    new_nodes = []
    for index, thought in enumerate(thoughts, start=1):
        new_nodes.append({
            "id": f"{state['id_prefix']}L{layer}N{index}", "layer": layer, "thought": thought["thought"],
            "strategy": output["strategy"], "parents": [p for p in thought["parents"]], "is_final": thought["is_final"],
            "is_complex": False, "complexity_reasoning": "", "result": None, "subgraph": None,
        })
    return {
        "layer": layer,
        "nodes": state["nodes"] + new_nodes,
        "new_nodes": [node["id"] for node in new_nodes],
        "strategies": state["strategies"] + [output["strategy"]],
        "final_node": new_nodes[0]["id"] if finals else None,
        "discarded": state["discarded"] + discarded,
    }


def fallback_thought(solved: list[dict]) -> Optional[dict]:
    """
    Which solved thought's answer stands in for the graph's answer when answering the graph fails.

    solved   the graph's thoughts that have a result, in the order they were created (layer 1 first).
             Every node has "id", "layer", "thought", "parents" (ids of the thoughts it builds on),
             "is_final", "is_complex" and "result" = {"final_answer", "answer", "confidence", ...}
             ("confidence" may be None).
    Returns one of them, or None to give up (the error is then raised, as before).
    """
    # TODO(human)


def answer_graph(state: AGoTState, solved: list[dict], final_thought: Optional[str] = None) -> dict:
    """answer_graph_question, but if that processor run fails, fall back to a solved thought's answer (reported in `errors`)."""
    try:
        return answer_graph_question(state["processor"], state["settings"], state["main_query"], state["graph_query"],
                                     state["context"], state["background"], solved, final_thought)
    except Exception as error:
        fallback = fallback_thought(solved)
        if fallback is None:
            raise
        logger.warning("AGoT graph answer failed, using the answer of %s: %s", fallback["id"], error)
        return {**fallback["result"], "errors": [
            f"{state['id_prefix']}answering the graph failed, used the answer of thought {fallback['id']} instead: {error}"]}


def solve_thought(state: AGoTState, node: dict, solved_before: list[dict]) -> dict:
    """
    C, then Eval or a nested graph, for ONE new thought. Returns the updated node (+ "errors").
    `solved_before` = the thoughts of earlier layers (the new layer's thoughts are independent of each other).
    """
    node, errors = dict(node), []

    # ---- C: complexity check (only where nesting is still allowed) ----
    if state["depth"] < state["max_depth"]:
        try:
            node["is_complex"], node["complexity_reasoning"] = check_complexity(state["main_query"], node["thought"], solved_before)
        except Exception as error:
            errors.append(f"complexity check of {node['id']} failed, treated as simple: {error}")

    # ---- a complex thought: its own nested AGoT graph ----
    if node["is_complex"]:
        background = graph_block(solved_before, title="Thoughts of the parent graph")
        subgraph = run_agot_graph(state["main_query"], node["thought"], state["context"], state["processor"],
                                  state["settings"], depth=state["depth"] + 1, id_prefix=node["id"] + ".",
                                  background=background, max_depth=state["max_depth"],
                                  max_layers=state["max_layers"], max_nodes=state["max_nodes"])
        node["result"], node["subgraph"] = subgraph["final_answer"], subgraph
        errors += subgraph["errors"]
        return {**node, "errors": errors}

    # ---- a simple thought: Eval by the processor ----
    node["result"] = evaluate_thought(state["processor"], state["settings"], state["main_query"], state["context"],
                                      state["background"], solved_before, node["thought"])
    errors += node["result"]["errors"]
    return {**node, "errors": errors}


@log_node("agot.process_layer")
def process_layer_node(state: AGoTState) -> dict:
    """Answer the new layer: Eval(t_final) when a thought is final, else C + Eval / nested graph for every thought."""
    new_ids = set(state["new_nodes"])
    solved_before = [node for node in state["nodes"] if node["id"] not in new_ids and node.get("result") is not None]

    if state.get("final_node"):                                  # early exit, as in the paper
        final = next(node for node in state["nodes"] if node["id"] == state["final_node"])
        answer = answer_graph(state, solved_before, final["thought"])
        nodes = [dict(node, result=answer) if node["id"] == final["id"] else node for node in state["nodes"]]
        return {"nodes": nodes, "final_answer": answer, "ended_by": "final_thought", "errors": answer["errors"]}

    new_nodes = [node for node in state["nodes"] if node["id"] in new_ids]
    solved = run_in_parallel(lambda node_id: solve_thought(state, next(n for n in new_nodes if n["id"] == node_id), solved_before),
                             [node["id"] for node in new_nodes])
    errors, updated = [], {}
    for node_id, result in solved.items():
        if isinstance(result, Exception):
            logger.warning("AGoT thought %s failed: %s", node_id, result)
            errors.append(f"thought {node_id} could not be answered and is left without a result: {result}")
        else:
            errors += result.pop("errors")
            updated[node_id] = result
    return {"nodes": [updated.get(node["id"], node) for node in state["nodes"]], "errors": errors}


@log_node("agot.final_answer")
def final_answer_node(state: AGoTState) -> dict:
    """Φ: answer the graph's question from all its solved thoughts (the layer limit was reached)."""
    solved = [node for node in state["nodes"] if node.get("result") is not None]
    answer = answer_graph(state, solved)
    ended_by = "layer_limit" if state["new_nodes"] else "no_thoughts"
    return {"final_answer": answer, "ended_by": ended_by, "errors": answer["errors"]}


# =========================================================
# ROUTING
# =========================================================
def after_generate(state: AGoTState) -> str:
    return "process_layer" if state["new_nodes"] else "final_answer"


def after_process(state: AGoTState) -> str:
    if state.get("final_answer"):                          # a final thought answered the graph's question
        return "done"
    return "generate_layer" if state["layer"] < state["max_layers"] else "final_answer"


# =========================================================
# AGoT GRAPH (one per graph level; nested graphs run the same compiled graph again)
# =========================================================
@lru_cache(maxsize=1)
def build_agot_graph():
    graph = StateGraph(AGoTState)
    graph.add_node("generate_layer", generate_layer_node)
    graph.add_node("process_layer", process_layer_node)
    graph.add_node("final_answer", final_answer_node)

    graph.add_edge(START, "generate_layer")
    graph.add_conditional_edges("generate_layer", after_generate, {"process_layer": "process_layer", "final_answer": "final_answer"})
    graph.add_conditional_edges("process_layer", after_process,
                                {"generate_layer": "generate_layer", "final_answer": "final_answer", "done": END})
    graph.add_edge("final_answer", END)
    return graph.compile()


def initial_state(main_query: str, graph_query: str, context: str, processor: str, settings: ProcessorSettings,
                  depth: int, id_prefix: str, background: str, max_depth: int, max_layers: int, max_nodes: int) -> dict:
    return {
        "main_query": main_query, "graph_query": graph_query, "context": context, "background": background,
        "processor": processor, "settings": settings, "depth": depth, "id_prefix": id_prefix,
        "max_depth": max_depth, "max_layers": max_layers, "max_nodes": max_nodes,
        "layer": 0, "nodes": [], "new_nodes": [], "strategies": [], "final_node": None, "discarded": 0,
        "final_answer": None, "ended_by": "", "errors": [],
    }


def graph_summary(state: dict) -> dict:
    """The part of a graph's final state worth keeping in the trace."""
    return {key: state.get(key) for key in ("graph_query", "depth", "layer", "nodes", "strategies", "final_answer",
                                            "ended_by", "discarded", "errors")}


def run_agot_graph(main_query: str, graph_query: str, context: str, processor: str, settings: ProcessorSettings,
                   depth: int, id_prefix: str, background: str, max_depth: int, max_layers: int, max_nodes: int) -> dict:
    """Run ONE (nested) graph to the end and return its summary. Called recursively for complex thoughts."""
    state = initial_state(main_query, graph_query, context, processor, settings, depth, id_prefix, background,
                          max_depth, max_layers, max_nodes)
    return graph_summary(build_agot_graph().invoke(state, config={"recursion_limit": 10 + 3 * max_layers}))


# =========================================================
# STRUCTURE OF THE FINISHED GRAPH (counted recursively)
# =========================================================
def count_structure(graph: dict) -> dict:
    """
    thoughts          every thought, nested ones included
    processor_runs    simple thoughts answered by the processor + one graph answer per graph
    nested_graphs     complex thoughts that got their own graph
    edges             parent links
    """
    totals = {"thoughts": 0, "processor_runs": 1, "nested_graphs": 0, "edges": 0}      # 1 = this graph's answer
    for node in graph["nodes"]:
        totals["thoughts"] += 1
        totals["edges"] += len(node["parents"])
        if node.get("subgraph"):
            totals["nested_graphs"] += 1
            for key, value in count_structure(node["subgraph"]).items():
                totals[key] += value
        elif node.get("result") is not None and not node["is_final"]:
            totals["processor_runs"] += 1                  # the final thought's run is this graph's answer
    return totals


# =========================================================
# RUNNING AGoT
# =========================================================
def run_agot(query: str, context: str = "", processor: str = "goa", settings: Optional[ProcessorSettings] = None,
             on_step: Optional[Callable[[str, dict, float], None]] = None, max_depth: int = D_MAX,
             max_layers: int = L_MAX, max_nodes: int = N_MAX) -> dict:
    """Run Adaptive Graph of Thoughts for one question. Returns the ThoughtCore output shape."""
    if max_layers < 1 or max_nodes < 1 or max_depth < 0:
        raise ValueError("max_layers and max_nodes must be at least 1, max_depth at least 0")

    query = query.strip()
    start = perf_counter()
    state = initial_state(query, query, (context or "").strip(), processor, settings or ProcessorSettings(),
                          depth=0, id_prefix="", background="", max_depth=max_depth, max_layers=max_layers, max_nodes=max_nodes)

    # Top-level graph streamed (like GoA) so every step is timed; nested graphs run inside process_layer.
    final_state, timings, step_start, layer = state, {}, perf_counter(), 0
    with track_usage() as usage:
        for mode, chunk in build_agot_graph().stream(state, stream_mode=["updates", "values"],
                                                     config={"recursion_limit": 10 + 3 * max_layers}):
            if mode == "values":
                final_state = chunk
                continue
            for node_name, update in chunk.items():
                if node_name == "generate_layer":
                    layer += 1
                name = node_name if node_name == "final_answer" else f"{node_name}_{layer}"
                seconds = round(perf_counter() - step_start, 3)
                timings[name] = seconds
                if on_step:
                    on_step(name, update or {}, seconds)
            step_start = perf_counter()

    graph = graph_summary(final_state)
    structure = count_structure(graph)
    structure.update({"layers": graph["layer"], "early_final": graph["ended_by"] == "final_thought",
                      "discarded_thoughts": graph["discarded"]})
    return build_result(
        SCHEME, processor, query, graph["final_answer"], thoughts=graph, structure=structure,
        timings=timings, latency=perf_counter() - start, usage=usage.as_dict(), errors=graph["errors"],
    )


# =========================================================
# DEMO
# =========================================================
def print_graph(graph: dict, indent: str = "") -> None:
    for node in graph["nodes"]:
        tags = [tag for tag, on in (("final", node["is_final"]), ("complex", node["is_complex"])) if on]
        parents = f" <- {', '.join(node['parents'])}" if node["parents"] else ""
        answer = (node.get("result") or {}).get("final_answer")
        print(f"{indent}{node['id']}{parents} {'[' + ', '.join(tags) + '] ' if tags else ''}{node['thought'][:70]} -> {answer!r}")
        if node.get("subgraph"):
            print_graph(node["subgraph"], indent + "    ")


if __name__ == "__main__":
    parser = cli.base_parser("Demo: Adaptive Graph of Thoughts + processor on one question")
    parser.add_argument("--max-depth", type=int, default=D_MAX)
    parser.add_argument("--max-layers", type=int, default=L_MAX)
    parser.add_argument("--max-nodes", type=int, default=N_MAX)
    args = parser.parse_args()
    result = run_agot(args.query, cli.read_context(args), args.processor, cli.settings_from_args(args), on_step=cli.print_step,
                      max_depth=args.max_depth, max_layers=args.max_layers, max_nodes=args.max_nodes)
    print("\nGraph:")
    print_graph(result["thoughts"])
    print(f"Ended by: {result['thoughts']['ended_by']}")
    cli.print_summary(result)
    cli.save_result(result, args.save)
