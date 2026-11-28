import pytest

from experiments.evaluation import datasets
from experiments.evaluation.datasets import format_hybrid_table, load_examples, sample_records


def available(name):
    return datasets.dataset_path(name).exists()


@pytest.mark.parametrize("name", datasets.ALL_DATASETS)
def test_examples_have_query_and_gold(name):
    if not available(name):
        pytest.skip(f"{name} not downloaded")
    examples = load_examples(name, limit=3, seed=1)
    assert len(examples) == 3
    for example in examples:
        assert example.query and "final_answer" in example.query
        assert example.gold not in (None, "", [])
        assert len(example.context) <= datasets.MAX_CONTEXT_CHARS


def test_sampling_is_reproducible():
    if not available("gpqa"):
        pytest.skip("gpqa not downloaded")
    first = [record["id"] for record in sample_records("gpqa", 5, seed=7)]
    again = [record["id"] for record in sample_records("gpqa", 5, seed=7)]
    other = [record["id"] for record in sample_records("gpqa", 5, seed=8)]
    assert first == again and first != other


def test_hybrid_context_is_capped_without_looking_at_the_question():
    table = {
        "title": "T", "header": ["a", "b"], "rows": [[str(i), "x" * 50] for i in range(2000)],
        "passages": {f"/wiki/P{i}": "word " * 400 for i in range(500)},
    }
    text = format_hybrid_table(table, max_chars=40_000)
    assert len(text) <= 40_000
    assert text.index("Table:") < text.index("Linked passages:")
    assert "more rows not shown" in text and "more passages not shown" in text
