import operator
from typing import Annotated, Any, Optional, TypedDict

from pipelines.ThoughtCore.common.processors import ProcessorSettings

# One node of the tree (one thought), kept as a plain dict so the trace is easy to save as JSON:
#   {"id": "D2N4",              depth 2, 4th node created at that depth
#    "parent": "D1N1" | None,   the state this thought extends (None = the root, i.e. the bare question)
#    "level": 2,
#    "thought": "Combine 4 and 6 ...",
#    "result": {...} | None,    the processor's answer to this thought (see common/processors.process)
#    "value_label": "likely",   the evaluator's verdict on the path root -> this node
#    "value": 1.0,              VALUE_MAP[value_label]
#    "selected": True}          kept by BFS for the next level
TreeNode = dict[str, Any]


class ToTState(TypedDict, total=False):
    """
    The shared state of the Tree-of-Thoughts search (one BFS level per loop of the graph).

        propose  -> creates `candidates` (new nodes) under every node in `frontier`
        process  -> fills each candidate's "result"
        evaluate -> fills each candidate's "value_label" / "value"
        select   -> keeps the best `breadth` candidates as the new `frontier`; level += 1
    """

    # ---- Input ----
    query: str                          # the question with its answer-format instruction
    context: str                        # evidence that comes with the question ("" when there is none)
    processor: str                      # "goa" | "moa" | "reasoning"
    settings: ProcessorSettings
    depth: int                          # BFS levels
    proposals: int                      # thoughts proposed per kept state
    breadth: int                        # states kept per level

    # ---- The tree ----
    level: int                          # levels finished so far
    nodes: dict[str, TreeNode]          # every node ever created, by id
    frontier: list[Optional[str]]       # the kept states (node ids); [None] = only the root
    candidates: list[str]               # node ids created in the current level

    # ---- Output ----
    final_answer: dict                  # the processor's answer from the best path
    best_path: list[str]                # node ids root -> best leaf

    # ---- Errors (lists are concatenated, not overwritten) ----
    errors: Annotated[list[str], operator.add]
