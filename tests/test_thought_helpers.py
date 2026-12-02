"""Pure helpers of ThoughtCore: voting (SC-CoT), BFS selection (ToT), layer cleaning (AGoT)."""
from pipelines.ThoughtCore.AGoT.services.thought_generation_service import clean_layer
from pipelines.ThoughtCore.common.voting import majority_vote, normalise_for_vote
from pipelines.ThoughtCore.ToT.services.selection import path_of, select_best


def test_normalise_for_vote():
    assert normalise_for_vote("(b)") == normalise_for_vote("B.") == normalise_for_vote("Option B") == "B"
    assert normalise_for_vote("abcde fghij klmno pqrst uvwxy") == "ABCDEFGHIJKLMNOPQRSTUVWXY"
    assert normalise_for_vote("The Beatles!") == normalise_for_vote("beatles") == "beatles"
    assert normalise_for_vote("(10 - 4) * (5 - 1)") == "(10 - 4) * (5 - 1)"


def test_majority_vote_and_tie_break():
    winner, details = majority_vote([{"final_answer": "B", "confidence": 0.5}, {"final_answer": "(b)", "confidence": 0.6},
                                     {"final_answer": "C", "confidence": 0.9}])
    assert winner["final_answer"] == "B" and details["agreement"] == round(2 / 3, 4) and details["distinct_answers"] == 2

    winner, _ = majority_vote([{"final_answer": "A", "confidence": 0.2}, {"final_answer": "D", "confidence": 0.8}])
    assert winner["final_answer"] == "D"                     # 1-1 tie: the more confident group wins
    assert majority_vote([]) == (None, {"votes": {}, "agreement": None, "distinct_answers": 0})


def test_tot_selection_and_paths():
    nodes = {
        "D1N1": {"id": "D1N1", "parent": None, "value": 1.0, "result": {}},
        "D1N2": {"id": "D1N2", "parent": None, "value": 20.0, "result": {}},
        "D1N3": {"id": "D1N3", "parent": None, "value": 20.0, "result": None},     # could not be processed
        "D2N1": {"id": "D2N1", "parent": "D1N2", "value": 1.0, "result": {}},
    }
    assert select_best(nodes, ["D1N1", "D1N2", "D1N3"], 2) == ["D1N2", "D1N1"]
    assert [node["id"] for node in path_of(nodes, "D2N1")] == ["D1N2", "D2N1"]
    assert path_of(nodes, None) == []


def test_agot_layer_cleaning():
    raw = {"strategy": " plan ", "thoughts": [
        {"thought": "find X", "parents": ["L1N1", "L9N9", "L1N1"], "is_final": False},
        {"thought": "find X", "parents": [], "is_final": False},                     # duplicate
        {"thought": "  ", "parents": [], "is_final": False},                         # empty
        {"thought": "answer", "parents": ["L1N2"], "is_final": True},
        {"thought": "extra", "parents": [], "is_final": False},
    ]}
    later = clean_layer(raw, existing_ids=["L1N1", "L1N2"], first_layer=False, n_max=2)
    assert later["strategy"] == "plan"
    assert later["thoughts"] == [{"thought": "find X", "parents": ["L1N1"], "is_final": False},
                                 {"thought": "answer", "parents": ["L1N2"], "is_final": True}]
    first = clean_layer(raw, existing_ids=[], first_layer=True, n_max=3)
    assert all(not t["parents"] and not t["is_final"] for t in first["thoughts"])
