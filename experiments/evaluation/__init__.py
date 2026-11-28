"""
Shared evaluation code for the experiments (AgenticCore today, ThoughtCore later).

    datasets.py   load + sample the JSONL benchmarks, build query (question + answer format) and context
    scorers.py    per-dataset scoring of a method's `final_answer`
    metrics.py    aggregate per-item records into accuracy / latency / cost metrics
    plots.py      PNG figures from the metrics
    mock_llm.py   fake LLM so the whole harness can be dry-run without the GPU server
"""
