"""
Tree of Thoughts (ToT; Yao et al., 2023) with an AgenticCore processor.

ToT explores several reasoning paths at once and keeps only the promising ones (breadth-first search):

    propose   the tot_proposer agent proposes PROPOSALS next steps under every kept state
        |
    process   the processor (GoA / MoA / reasoning) solves every new step          <- the "thought processing"
        |
    evaluate  the tot_evaluator agent values each new path: sure / likely / impossible
        |
    select    keep the BREADTH best paths  ──► back to propose until DEPTH levels are done
        |
    final     the processor answers the original question from the best path

Example with the defaults (DEPTH 2, PROPOSALS 3, BREADTH 2):

    level 1:            root
                  ┌──────┼──────┐
                D1N1   D1N2   D1N3          3 thoughts, 3 processor runs, keep the best 2 (say D1N1, D1N3)
    level 2:   ┌──┼──┐       ┌──┼──┐
             D2N1 N2 N3    D2N4 N5 N6       6 thoughts, 6 processor runs, keep the best 2
    final:   processor answers from the path root -> best leaf     (1 processor run)  = 10 runs

Inside a level, all proposals / processor runs / evaluations run in parallel.

Demo (run from the repository root, with the vLLM server up):
    python -m pipelines.ThoughtCore.ToT.ToT_pipeline "Use 4 6 8 2 to make 24 ..." --processor reasoning
"""
import logging
from functools import lru_cache
from time import perf_counter
from typing import Callable, Optional

from langgraph.graph import END, START, StateGraph

from pipelines.AgenticCore.common.agent_utils import run_in_parallel
from pipelines.ThoughtCore.common import cli
from pipelines.ThoughtCore.common.processors import ProcessorSettings
from pipelines.ThoughtCore.common.result import build_result
from pipelines.ThoughtCore.ToT.services.evaluation_service import evaluate_state
from pipelines.ThoughtCore.ToT.services.proposal_service import propose_thoughts
from pipelines.ThoughtCore.ToT.services.selection import path_of, select_best
from pipelines.ThoughtCore.ToT.services.thought_processing_service import answer_from_path, process_thought
from pipelines.ThoughtCore.ToT.states.tot_state import ToTState
from pipelines.ThoughtCore.ToT.utils.tot_configs import BREADTH, DEPTH, FALLBACK_VALUE_LABEL, PROPOSALS, VALUE_MAP
from pipelines.main.core.decorators.log_node_call import log_node
from pipelines.main.core.observability.usage_tracker import track_usage

logger = logging.getLogger(__name__)
SCHEME = "tot"


# =========================================================
# ToT NODES (each returns only the keys it changed)
# =========================================================
@log_node("tot.propose")
def propose_node(state: ToTState) -> dict:
    """Under every kept state, create PROPOSALS new child nodes."""
    nodes, level = dict(state["nodes"]), state["level"] + 1
    proposals = run_in_parallel(
        lambda parent: propose_thoughts(state["query"], state["context"], path_of(nodes, parent), state["proposals"]),
        state["frontier"],
    )
    candidates, errors = [], []
    for parent in state["frontier"]:                                    # keep the frontier's order
        thoughts = proposals[parent]
        if isinstance(thoughts, Exception):
            logger.warning("ToT proposal failed under %s: %s", parent, thoughts)
            errors.append(f"level {level}: proposing next steps after {parent or 'the root'} failed: {thoughts}")
            continue
        for thought in thoughts:
            node_id = f"D{level}N{len(candidates) + 1}"
            nodes[node_id] = {"id": node_id, "parent": parent, "level": level, "thought": thought,
                              "result": None, "value_label": None, "value": 0.0, "selected": False}
            candidates.append(node_id)
    return {"nodes": nodes, "candidates": candidates, "errors": errors}


@log_node("tot.process")
def process_node(state: ToTState) -> dict:
    """The processor solves every new thought (in parallel)."""
    nodes = {node_id: dict(node) for node_id, node in state["nodes"].items()}
    results = run_in_parallel(
        lambda node_id: process_thought(state["processor"], state["settings"], state["query"], state["context"],
                                        path_of(nodes, nodes[node_id]["parent"]), nodes[node_id]["thought"]),
        state["candidates"],
    )
    errors = []
    for node_id, result in results.items():
        if isinstance(result, Exception):
            errors.append(f"the processor failed on thought {node_id}; it is dropped from the search: {result}")
        else:
            nodes[node_id]["result"] = result
            errors += result["errors"]
    return {"nodes": nodes, "errors": errors}


@log_node("tot.evaluate")
def evaluate_node(state: ToTState) -> dict:
    """Value every new path (root -> candidate) as sure / likely / impossible (in parallel)."""
    nodes = {node_id: dict(node) for node_id, node in state["nodes"].items()}
    solved = [node_id for node_id in state["candidates"] if nodes[node_id]["result"] is not None]
    values = run_in_parallel(lambda node_id: evaluate_state(state["query"], state["context"], path_of(nodes, node_id)), solved)
    errors = []
    for node_id, value in values.items():
        if isinstance(value, Exception):
            errors.append(f"evaluating {node_id} failed, it is valued '{FALLBACK_VALUE_LABEL}': {value}")
            value = {"value_label": FALLBACK_VALUE_LABEL, "value": VALUE_MAP[FALLBACK_VALUE_LABEL], "value_reasoning": ""}
        nodes[node_id].update(value)
    return {"nodes": nodes, "errors": errors}


@log_node("tot.select")
def select_node(state: ToTState) -> dict:
    """BFS: keep the BREADTH best candidates as the states of the next level."""
    nodes = {node_id: dict(node) for node_id, node in state["nodes"].items()}
    kept = select_best(nodes, state["candidates"], state["breadth"])
    for node_id in kept:
        nodes[node_id]["selected"] = True
    errors = [] if kept else [f"level {state['level'] + 1}: no thought could be processed; keeping the previous states"]
    return {"nodes": nodes, "frontier": kept or state["frontier"], "level": state["level"] + 1, "errors": errors}


@log_node("tot.final_answer")
def final_answer_node(state: ToTState) -> dict:
    """
    The processor answers the original question from the best path (the first kept state).

    If that last processor run fails, the answer of the deepest solved thought on the best path is used
    instead (reported in `errors`, so it counts as a fallback). With no solved thought there is nothing
    to fall back on, and the error is raised.
    """
    best = state["frontier"][0] if state["frontier"] else None
    path = path_of(state["nodes"], best)
    best_path = [node["id"] for node in path]
    try:
        answer = answer_from_path(state["processor"], state["settings"], state["query"], state["context"], path)
    except Exception as error:
        solved = [node for node in path if node["result"] is not None]
        if not solved:
            raise
        fallback = solved[-1]
        logger.warning("ToT final answer failed, using the answer of %s: %s", fallback["id"], error)
        answer = {**fallback["result"], "errors": [
            f"answering from the best path failed, used the answer of its deepest thought {fallback['id']} instead: {error}"]}
    return {"final_answer": answer, "best_path": best_path, "errors": answer["errors"]}


# =========================================================
# ROUTING
# =========================================================
def after_propose(state: ToTState) -> str:
    """No proposal at all (every proposer call failed): answer from what we have."""
    return "process" if state["candidates"] else "final_answer"


def after_select(state: ToTState) -> str:
    return "propose" if state["level"] < state["depth"] else "final_answer"


# =========================================================
# ToT GRAPH
# =========================================================
@lru_cache(maxsize=1)
def build_tot_graph():
    graph = StateGraph(ToTState)
    graph.add_node("propose", propose_node)
    graph.add_node("process", process_node)
    graph.add_node("evaluate", evaluate_node)
    graph.add_node("select", select_node)
    graph.add_node("final_answer", final_answer_node)

    graph.add_edge(START, "propose")
    graph.add_conditional_edges("propose", after_propose, {"process": "process", "final_answer": "final_answer"})
    graph.add_edge("process", "evaluate")
    graph.add_edge("evaluate", "select")
    graph.add_conditional_edges("select", after_select, {"propose": "propose", "final_answer": "final_answer"})
    graph.add_edge("final_answer", END)
    return graph.compile()


# =========================================================
# RUNNING ToT
# =========================================================
def run_tot(query: str, context: str = "", processor: str = "goa", settings: Optional[ProcessorSettings] = None,
            on_step: Optional[Callable[[str, dict, float], None]] = None, depth: int = DEPTH,
            proposals: int = PROPOSALS, breadth: int = BREADTH) -> dict:
    """Run the Tree-of-Thoughts search for one question. Returns the ThoughtCore output shape."""
    if min(depth, proposals, breadth) < 1:
        raise ValueError("depth, proposals and breadth must all be at least 1")

    start = perf_counter()
    initial_state = {
        "query": query.strip(), "context": (context or "").strip(), "processor": processor,
        "settings": settings or ProcessorSettings(), "depth": depth, "proposals": proposals, "breadth": breadth,
        "level": 0, "nodes": {}, "frontier": [None], "candidates": [], "errors": [],
    }

    # Same pattern as GoA: "updates" tells us when each node finishes, "values" is the full state.
    final_state, timings, step_start, level = initial_state, {}, perf_counter(), 1
    with track_usage() as usage:
        for mode, chunk in build_tot_graph().stream(initial_state, stream_mode=["updates", "values"],
                                                    config={"recursion_limit": 10 + 5 * depth}):
            if mode == "values":
                final_state = chunk
                continue
            for node_name, update in chunk.items():
                name = node_name if node_name == "final_answer" else f"{node_name}_level_{level}"
                seconds = round(perf_counter() - step_start, 3)
                timings[name] = seconds
                if on_step:
                    on_step(name, update or {}, seconds)
                if node_name == "select":
                    level += 1
            step_start = perf_counter()

    nodes = final_state["nodes"]
    processed = [node for node in nodes.values() if node["result"] is not None]
    return build_result(
        SCHEME, processor, final_state["query"], final_state["final_answer"],
        thoughts={"nodes": list(nodes.values()), "best_path": final_state["best_path"]},
        structure={"thoughts": len(nodes), "processor_runs": len(processed) + 1, "evaluations": len(processed),
                   "levels": final_state["level"], "pruned_states": len(processed) - sum(n["selected"] for n in nodes.values()),
                   "best_path_length": len(final_state["best_path"])},
        timings=timings, latency=perf_counter() - start, usage=usage.as_dict(), errors=final_state.get("errors", []),
    )


if __name__ == "__main__":
    parser = cli.base_parser("Demo: Tree of Thoughts + processor on one question")
    parser.add_argument("--depth", type=int, default=DEPTH)
    parser.add_argument("--proposals", type=int, default=PROPOSALS)
    parser.add_argument("--breadth", type=int, default=BREADTH)
    args = parser.parse_args()
    result = run_tot(args.query, cli.read_context(args), args.processor, cli.settings_from_args(args), on_step=cli.print_step,
                     depth=args.depth, proposals=args.proposals, breadth=args.breadth)
    print("\nTree (value, kept?):")
    for node in result["thoughts"]["nodes"]:
        indent = "  " * node["level"]
        answer = (node["result"] or {}).get("final_answer")
        print(f"{indent}{node['id']} [{node['value_label']}{', kept' if node['selected'] else ''}] {node['thought'][:70]} -> {answer!r}")
    print(f"Best path: {' -> '.join(result['thoughts']['best_path']) or '(root)'}")
    cli.print_summary(result)
    cli.save_result(result, args.save)
