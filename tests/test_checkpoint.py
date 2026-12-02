"""The checkpoint file and the de-duplication of predictions (experiments/evaluation/checkpoint.py, runner.py)."""
import json

from experiments.evaluation.checkpoint import Checkpoint
from experiments.evaluation.runner import read_records


def record(method="goa", qid="q1", failed=False, score=1.0):
    return {"method": method, "dataset": "gpqa", "id": qid, "failed": failed, "scores": {"score": score}, "latency": 1.0}


def test_marks_are_read_back(tmp_path):
    checkpoint = Checkpoint(tmp_path)
    checkpoint.mark(record(qid="q1"))
    checkpoint.mark(record(qid="q2", failed=True, score=0.0))

    again = Checkpoint(tmp_path)                              # a new process reading the same file
    assert again.completed() == {("goa", "gpqa", "q1")}
    assert again.failed() == {("goa", "gpqa", "q2")}
    assert again.to_skip(retry_failed=True) == {("goa", "gpqa", "q1")}
    assert again.to_skip(retry_failed=False) == {("goa", "gpqa", "q1"), ("goa", "gpqa", "q2")}


def test_a_retried_question_becomes_done(tmp_path):
    checkpoint = Checkpoint(tmp_path)
    checkpoint.mark(record(failed=True))
    checkpoint.mark(record(failed=False))
    assert Checkpoint(tmp_path).completed() == {("goa", "gpqa", "q1")}


def test_torn_last_line_is_ignored(tmp_path):
    checkpoint = Checkpoint(tmp_path)
    checkpoint.mark(record(qid="q1"))
    with open(checkpoint.path, "a", encoding="utf-8") as file:
        file.write('{"method": "goa", "dataset": "gp')        # the process died while writing
    assert Checkpoint(tmp_path).completed() == {("goa", "gpqa", "q1")}


def test_read_records_keeps_the_last_record_per_question(tmp_path):
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    lines = [record(failed=True, score=0.0), record(qid="q2"), record(failed=False, score=1.0)]
    (predictions / "goa.jsonl").write_text("\n".join(json.dumps(line) for line in lines) + "\n{broken", encoding="utf-8")
    records = read_records(tmp_path)
    assert len(records) == 2
    assert next(r for r in records if r["id"] == "q1")["scores"]["score"] == 1.0
