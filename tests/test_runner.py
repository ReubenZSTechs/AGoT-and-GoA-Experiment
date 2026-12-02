"""Job order and console preview of the shared runner (experiments/evaluation/runner.py)."""
from types import SimpleNamespace

from experiments.evaluation.runner import build_jobs, checkpoint_label, format_progress_line, preview


def examples():
    make = lambda d, i: SimpleNamespace(dataset=d, id=f"{d}{i}")
    return {"a": [make("a", 1), make("a", 2)], "b": [make("b", 1)]}


def ids(jobs):
    return [(method, example.id) for method, example in jobs]


def test_job_orders():
    methods = ["m1", "m2"]
    assert ids(build_jobs(methods, examples(), "method-major")) == [
        ("m1", "a1"), ("m1", "a2"), ("m1", "b1"), ("m2", "a1"), ("m2", "a2"), ("m2", "b1")]
    assert ids(build_jobs(methods, examples(), "item-major")) == [
        ("m1", "a1"), ("m2", "a1"), ("m1", "a2"), ("m2", "a2"), ("m1", "b1"), ("m2", "b1")]
    assert ids(build_jobs(methods, examples(), "block-major")) == [
        ("m1", "a1"), ("m1", "b1"), ("m2", "a1"), ("m2", "b1"), ("m1", "a2"), ("m2", "a2")]


def test_preview_and_progress_line():
    assert preview([3, 5, 7, 10], "game24") == "3 5 7 10"
    assert preview("ABCDEFGHIJKLMNOPQRSTUVWXY", "crosswords") == "ABCDE FGHIJ KLMNO PQRST UVWXY"
    assert len(preview("x" * 100)) == 30
    record = {"method": "goa", "dataset": "gpqa", "id": "rec1", "gold": "A", "prediction": "B", "failed": False,
              "scores": {"score": 0.0}, "latency": 3.0, "usage": {"calls": 4, "retries": {"http": 1}}, "errors": [],
              "server": {"ttft_mean_s": 0.25}}
    line = format_progress_line(1, 10, record)
    assert "gold=A pred=B" in line and "retries=1" in line and "ttft=0.25s" in line


def test_checkpoint_label():
    assert checkpoint_label("/models/models--nvidia--Llama-3.1-8B-Instruct-NVFP4") == "nvidia/Llama-3.1-8B-Instruct-NVFP4"
    assert checkpoint_label(None) is None
