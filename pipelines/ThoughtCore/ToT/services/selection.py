"""
Pure tree helpers of Tree of Thoughts (no LLM, easy to unit-test).

    path_of(nodes, node_id)       the nodes from the root to node_id, in order
    select_best(nodes, ids, b)    BFS selection: the b candidates with the highest value

Example:
    nodes = {"D1N1": {..., "parent": None, "value": 1.0},
             "D1N2": {..., "parent": None, "value": 20.0},
             "D1N3": {..., "parent": None, "value": 0.001}}
    select_best(nodes, ["D1N1", "D1N2", "D1N3"], 2)  ->  ["D1N2", "D1N1"]
"""
from typing import Optional


def path_of(nodes: dict[str, dict], node_id: Optional[str]) -> list[dict]:
    """Follow the parent links up to the root, then reverse: [first step, ..., node_id]."""
    path = []
    while node_id is not None:
        node = nodes[node_id]
        path.append(node)
        node_id = node.get("parent")
    return list(reversed(path))


def select_best(nodes: dict[str, dict], candidate_ids: list[str], breadth: int) -> list[str]:
    """
    Keep the `breadth` candidates with the highest value (ties: the one created first).
    Candidates whose thought could not be processed have no result and are never kept.
    """
    usable = [node_id for node_id in candidate_ids if nodes[node_id].get("result") is not None]
    ranked = sorted(usable, key=lambda node_id: (-nodes[node_id].get("value", 0.0), candidate_ids.index(node_id)))
    return ranked[:breadth]
