from pipelines.AgenticCore.GoA.services.edge_sampling_service import build_edges, compute_relevance, normalize_scores, prune_agents
from pipelines.AgenticCore.GoA.services.node_sampling_service import validate_selection


def test_relevance_example_from_the_docstring():
    raw = {"A": {"B": 0.6, "C": 0.4}, "B": {"A": 0.7, "C": 0.3}, "C": {"A": 0.5, "B": 0.5}}
    matrix = normalize_scores(raw)
    relevance = compute_relevance(matrix, ["A", "B", "C"])
    assert {k: round(v, 2) for k, v in relevance.items()} == {"A": 1.2, "B": 1.1, "C": 0.7}
    ranking, pruned = prune_agents(relevance, ["A", "B", "C"], threshold=0.05)
    assert ranking == ["A", "B", "C"] and pruned == []
    edges = {(e["source"], e["target"]): e["weight"] for e in build_edges(ranking, relevance)}
    assert edges == {("A", "B"): 1.0, ("A", "C"): round(1.2 / 2.3, 4), ("B", "C"): round(1.1 / 2.3, 4)}


def test_pruning_keeps_at_least_one_agent():
    ranking, pruned = prune_agents({"A": 0.1, "B": 0.2}, ["A", "B"], threshold=5.0)
    assert ranking == ["B"] and pruned == ["A"]


def test_all_zero_scores_become_uniform():
    assert normalize_scores({"A": {"B": 0.0, "C": 0.0}}) == {"A": {"B": 0.5, "C": 0.5}}


def test_node_selection_is_repaired_to_k_known_roles():
    selected = validate_selection(["organic_chemist", "not_a_role", "organic_chemist"], k=3)
    assert selected[0] == "organic_chemist" and len(selected) == 3 and len(set(selected)) == 3
    assert "general_reasoner" in selected
