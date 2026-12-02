import operator
from typing import Annotated, Any, Optional, TypedDict

from pipelines.ThoughtCore.common.processors import ProcessorSettings

# One thought of the graph (a node), kept as a plain dict so the trace is easy to save as JSON:
#   {"id": "L2N1",                 layer 2, node 1 (in a nested graph: "L1N3.L2N1" = inside node L1N3)
#    "layer": 2,
#    "thought": "Find the year ...",
#    "strategy": "...",            the plan of the layer that created it
#    "parents": ["L1N1", "L1N2"],  the edges INTO this node (thoughts whose results it builds on)
#    "is_final": False,            the generator says it answers the whole (sub)question
#    "is_complex": False,          the complexity checker's verdict (C)
#    "complexity_reasoning": "...",
#    "result": {...} | None,       the answer (from the processor, or from the nested graph when complex)
#    "subgraph": {...} | None}     the nested graph of a complex thought
ThoughtNode = dict[str, Any]


class AGoTState(TypedDict, total=False):
    """
    The state of ONE graph of AGoT (the top-level graph, or a nested graph of a complex thought).

        generate_layer -> creates the thoughts of the next layer (T_∅, T_0 or T_e)
        process_layer  -> answers them: nested graph (complex) or processor (simple) = Eval
        final_answer   -> Φ: answers the graph's question from all its solved thoughts
    """

    # ---- Input ----
    main_query: str                    # the original question (with its answer-format instruction)
    graph_query: str                   # what THIS graph answers: main_query at depth 0, the complex thought when nested
    context: str                       # evidence that comes with the question ("" when there is none)
    background: str                    # nested graphs only: the parent graph's solved thoughts
    processor: str                     # "goa" | "moa" | "reasoning"
    settings: ProcessorSettings
    depth: int                         # 0 = top-level graph
    id_prefix: str                     # "" at the top level, "L1N3." inside node L1N3
    max_depth: int
    max_layers: int
    max_nodes: int

    # ---- The graph ----
    layer: int                         # layers generated so far
    nodes: list[ThoughtNode]           # every thought of this graph, in creation order
    new_nodes: list[str]               # ids created by the latest generate_layer
    strategies: list[str]              # one per layer
    final_node: Optional[str]          # id of a thought marked final (it ends the graph early)
    discarded: int                     # thoughts dropped because another thought of their layer was final

    # ---- Output ----
    final_answer: dict
    ended_by: str                      # "final_thought" | "layer_limit" | "no_thoughts"

    # ---- Errors (lists are concatenated, not overwritten) ----
    errors: Annotated[list[str], operator.add]
