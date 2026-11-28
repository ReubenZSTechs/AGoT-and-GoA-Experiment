"""Run each pipeline end to end on the fake LLM (no GPU server needed)."""
import pytest

from experiments.evaluation.mock_llm import install_mock_llm
from pipelines.main.core.observability import record_call


@pytest.fixture(autouse=True)
def mock_llm(tmp_path):
    record_call.CONFIG["DEFAULT_LOG_DIR"] = tmp_path
    install_mock_llm()


QUERY = "What is 2 + 2? In 'final_answer' give only the number."


def test_goa_runs_end_to_end():
    from pipelines.AgenticCore.GoA.GoA_pipeline import run_goa
    result = run_goa(QUERY, context="Some context.", k=4)
    assert len(result["selected_agents"]) == 4
    assert result["final_answer"]["final_answer"]
    assert result["usage"]["calls"] >= 1 + 4 + 4 + 1
    assert list(result["timings"]) == ["node_sampling", "initial_responses", "edge_sampling",
                                       "source_to_target", "target_to_source", "graph_pooling"]


def test_moa_runs_end_to_end():
    from pipelines.AgenticCore.MoA.MoA_pipeline import run_moa
    result = run_moa(QUERY, layers=2)
    n = len(result["proposers"])
    assert result["usage"]["calls"] == 2 * n + 1
    assert list(result["timings"]) == ["proposer_layer_1", "proposer_layer_2", "aggregate"]
    assert result["final_answer"]["final_answer"]


def test_reasoning_runs_end_to_end():
    from pipelines.AgenticCore.reasoning.reasoning_pipeline import run_reasoning
    result = run_reasoning(QUERY)
    assert result["usage"]["calls"] == 1 and result["final_answer"]["final_answer"]
