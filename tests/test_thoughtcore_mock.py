"""Run every ThoughtCore scheme end to end on the fake LLM (no GPU server needed)."""
import pytest

from experiments.evaluation.mock_llm import install_mock_llm
from pipelines.main.core.observability import record_call
from pipelines.ThoughtCore.common.processors import ProcessorSettings

QUERY = "What is 2 + 2? In 'final_answer' give only the number."
SETTINGS = ProcessorSettings(k=2)
SHARED_KEYS = {"method", "scheme", "processor", "final_answer", "thoughts", "structure", "timings", "latency", "usage", "errors"}


@pytest.fixture(autouse=True)
def mock_llm(tmp_path):
    record_call.CONFIG["DEFAULT_LOG_DIR"] = tmp_path
    install_mock_llm()


def run(scheme, processor, **kwargs):
    from pipelines.ThoughtCore.AGoT.AGoT_pipeline import run_agot
    from pipelines.ThoughtCore.CoT.CoT_pipeline import run_cot
    from pipelines.ThoughtCore.IO.IO_pipeline import run_io
    from pipelines.ThoughtCore.SC_CoT.SC_CoT_pipeline import run_sc_cot
    from pipelines.ThoughtCore.ToT.ToT_pipeline import run_tot
    functions = {"io": run_io, "cot": run_cot, "sc_cot": run_sc_cot, "tot": run_tot, "agot": run_agot}
    return functions[scheme](QUERY, "Some context.", processor, SETTINGS, **kwargs)


@pytest.mark.parametrize("scheme", ["io", "cot", "sc_cot", "tot", "agot"])
@pytest.mark.parametrize("processor", ["reasoning", "goa"])
def test_every_scheme_runs_with_the_shared_output_shape(scheme, processor):
    result = run(scheme, processor)
    assert SHARED_KEYS <= set(result)
    assert result["method"] == f"{scheme}-{processor}"
    assert result["final_answer"]["final_answer"]
    assert result["usage"]["calls"] >= result["structure"]["processor_runs"]
    assert set(result["usage"]["retries"]) == {"json_repair", "truncation", "http", "scoring"}


def test_io_reasoning_is_one_call():
    assert run("io", "reasoning")["usage"]["calls"] == 1


def test_sc_cot_counts():
    result = run("sc_cot", "reasoning", n_chains=5)
    assert result["structure"]["processor_runs"] == 5
    assert result["usage"]["calls"] == 5 + 5                   # 5 chains + 5 reasoning-agent runs
    assert 0 < result["structure"]["sc_agreement"] <= 1


def test_tot_counts():
    result = run("tot", "reasoning", depth=2, proposals=3, breadth=2)
    assert result["structure"]["thoughts"] == 3 + 6
    assert result["structure"]["processor_runs"] == 9 + 1
    assert result["usage"]["calls"] == 3 + 9 + 9 + 1          # proposals + processed + evaluations + final
    assert len(result["thoughts"]["best_path"]) == 2


@pytest.mark.parametrize("question", range(4))
def test_agot_graph_is_valid(question):
    from pipelines.ThoughtCore.AGoT.AGoT_pipeline import run_agot
    result = run_agot(f"Question {question}: {QUERY}", "ctx", "reasoning", SETTINGS)

    def check(graph, depth):
        ids = []
        assert graph["layer"] <= 3
        for node in graph["nodes"]:
            assert all(parent in ids for parent in node["parents"])       # edges point backwards only: a DAG
            ids.append(node["id"])
            if node["subgraph"]:
                assert depth == 0                                         # d_max = 1: no nesting inside nesting
                check(node["subgraph"], depth + 1)

    check(result["thoughts"], 0)
    assert result["thoughts"]["ended_by"] in {"final_thought", "layer_limit", "no_thoughts"}
