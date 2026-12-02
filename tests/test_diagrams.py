"""The diagram service on two small mock runs with different model labels (services/diagrams)."""
import pytest

from experiments.test_run_agenticcore import main as run_agenticcore
from services.diagrams.__main__ import main as run_diagrams
from tests.fixtures.fake_vllm_metrics import start_fake_metrics_server


@pytest.fixture
def two_runs(tmp_path, monkeypatch):
    server, url = start_fake_metrics_server()
    monkeypatch.setenv("VLLM_METRICS_URL", url)                # so the mock runs also get server metrics
    try:
        for label in ("model-a", "model-b"):
            assert run_agenticcore(["--mock-llm", "--limit", "1", "--datasets", "gpqa", "--k", "2", "--no-progress",
                                    "--model-label", label, "--run-name", label, "--out", str(tmp_path / "runs")]) == 0
    finally:
        server.shutdown()
    return tmp_path / "runs"


def test_comparison_figures_and_report(two_runs, tmp_path):
    out = tmp_path / "compare"
    assert run_diagrams(["--runs", str(two_runs / "model-a"), str(two_runs / "model-b"), "--out", str(out)]) == 0
    for name in ("accuracy_by_model.png", "ttft_by_model.png", "throughput_by_model.png", "tpot_by_model.png",
                 "latency_distribution.png", "ttft_distribution.png", "accuracy_vs_latency_by_model.png", "comparison.md"):
        assert (out / name).exists(), name
    report = (out / "comparison.md").read_text()
    assert "| Method | model-a | model-b |" in report and "Time to first token" in report
    assert (two_runs / "model-a" / "logs" / "checkpoint.jsonl").exists()
