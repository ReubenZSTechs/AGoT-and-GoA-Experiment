"""New metrics: reliability, calibration, server averages, McNemar (experiments/evaluation/metrics.py)."""
from experiments.evaluation.metrics import calibration, compute_metrics, mcnemar_exact_p, reliability, server_summary


def rec(method="goa", qid="q", score=1.0, confidence=0.9, retries=0, errors=(), failed=False, server=None, prediction="A"):
    return {"method": method, "dataset": "gpqa", "id": qid, "prediction": prediction, "confidence": confidence,
            "scores": {"score": score, "parsed": 1.0}, "latency": 2.0, "failed": failed, "errors": list(errors),
            "usage": {"calls": 2, "completion_tokens": 10, "total_tokens": 100, "truncated_calls": 0,
                      "retries": {"json_repair": retries, "truncation": 0, "http": 0, "scoring": 0}},
            "server": server}


def test_first_try_success_excludes_retries_and_fallbacks():
    records = [rec(qid="1"), rec(qid="2", retries=1), rec(qid="3", errors=["fallback"]), rec(qid="4", failed=True)]
    values = reliability(records)
    assert values["success_rate"] == 0.75
    assert values["first_try_success_rate"] == 0.25
    assert values["retry_rate"] == 0.25
    assert values["fallback_rate"] == 0.25


def test_calibration():
    perfect = calibration([rec(qid="1", score=1.0, confidence=1.0), rec(qid="2", score=0.0, confidence=0.0)])
    assert perfect["brier_score"] == 0 and perfect["ece"] == 0
    over = calibration([rec(qid="1", score=0.0, confidence=0.9), rec(qid="2", score=0.0, confidence=0.9)])
    assert over["overconfidence"] == 0.9 and over["ece"] == 0.9


def test_server_summary_is_request_weighted():
    a = {"requests": 1, "ttft_mean_s": 1.0, "ttft_sum_s": 1.0, "ttft_count": 1, "generation_throughput_tok_s": 10}
    b = {"requests": 3, "ttft_mean_s": 0.2, "ttft_sum_s": 0.6, "ttft_count": 3, "generation_throughput_tok_s": 30}
    summary = server_summary([rec(qid="1", server=a), rec(qid="2", server=b), rec(qid="3")])
    assert summary["ttft_mean_s"] == round(1.6 / 4, 5)
    assert summary["generation_throughput_tok_s"] == 20
    assert server_summary([rec()]) is None


def test_mcnemar():
    assert mcnemar_exact_p(0, 0) is None
    assert mcnemar_exact_p(5, 5) == 1.0
    assert mcnemar_exact_p(10, 0) == round(2 / 2 ** 10, 5)


def test_compute_metrics_with_comparisons():
    records = [rec("goa", "1", 1.0), rec("goa", "2", 1.0), rec("moa", "1", 0.0), rec("moa", "2", 1.0)]
    metrics = compute_metrics(records, ["goa", "moa"], ["gpqa"], comparisons=[("goa", "moa")])
    comparison = metrics["paired_comparisons"]["goa_vs_moa"]["overall"]
    assert comparison["wins"] == 1 and comparison["ties"] == 1 and comparison["mcnemar_p"] == 1.0
    assert metrics["overall"]["goa"]["first_try_success_rate"] == 1.0
