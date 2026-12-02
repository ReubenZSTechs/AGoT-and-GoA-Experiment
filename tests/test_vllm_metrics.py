"""Reading vLLM's Prometheus /metrics (pipelines/main/core/observability/vllm_metrics.py)."""
from pipelines.main.core.observability import vllm_metrics
from tests.fixtures.fake_vllm_metrics import start_fake_metrics_server

SAMPLE = """
# HELP vllm:generation_tokens_total Number of generation tokens processed.
# TYPE vllm:generation_tokens_total counter
vllm:generation_tokens_total{engine="0",model_name="llm"} 120.0
vllm:generation_tokens_total{engine="1",model_name="llm"} 30.0
vllm:time_to_first_token_seconds_bucket{engine="0",le="0.1",model_name="llm"} 3.0
vllm:time_to_first_token_seconds_sum{engine="0",model_name="llm"} 1.5
vllm:time_to_first_token_seconds_count{engine="0",model_name="llm"} 5.0
vllm:kv_cache_usage_perc{engine="0",model_name="llm"} NaN
process_cpu_seconds_total 12.5
"""


def test_parser_adds_label_sets_and_skips_buckets_and_nan():
    values = vllm_metrics.parse_prometheus(SAMPLE)
    assert values["vllm:generation_tokens_total"] == 150.0
    assert values["vllm:time_to_first_token_seconds_sum"] == 1.5
    assert "vllm:time_to_first_token_seconds_bucket" not in values
    assert "vllm:kv_cache_usage_perc" not in values
    assert values["process_cpu_seconds_total"] == 12.5


def test_metrics_url_comes_from_llm_url(monkeypatch):
    monkeypatch.delenv("VLLM_METRICS_URL", raising=False)
    monkeypatch.setenv("LLM_URL", "http://gpu-box:15000/v1")
    assert vllm_metrics.metrics_url() == "http://gpu-box:15000/metrics"


def test_snapshot_and_delta_against_a_fake_server(monkeypatch):
    server, url = start_fake_metrics_server()
    monkeypatch.setenv("VLLM_METRICS_URL", url)
    monkeypatch.setattr(vllm_metrics, "_disabled", False)
    try:
        before, after = vllm_metrics.snapshot(), vllm_metrics.snapshot()
    finally:
        server.shutdown()
    result = vllm_metrics.delta(before, after, wall_seconds=2.0)
    assert result["requests"] == 4
    assert abs(result["ttft_mean_s"] - 0.2) < 1e-9
    assert abs(result["tpot_mean_s"] - 0.001) < 1e-9
    assert result["generation_tokens"] == 200 and result["generation_throughput_tok_s"] == 100.0
    assert result["prefix_cache_hit_rate"] == 0.2


def test_unreachable_server_gives_none(monkeypatch):
    monkeypatch.setenv("VLLM_METRICS_URL", "http://127.0.0.1:9/metrics")
    monkeypatch.setattr(vllm_metrics, "_disabled", False)
    assert vllm_metrics.snapshot() is None
    assert vllm_metrics.delta(None, None) is None
