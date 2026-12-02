"""
Shared evaluation code for both experiments (AgenticCore and ThoughtCore).

    runner.py             the benchmark loop: run directory, job order, one question, progress line, report
    checkpoint.py         logs/checkpoint.jsonl: which questions are finished (--resume)
    datasets.py           load + shuffle the JSONL benchmarks, build query (question + answer format) and context
    scorers.py            per-dataset scoring of a method's `final_answer`
    metrics.py            aggregate per-item records into accuracy / latency / reliability / server metrics
    plots.py              PNG figures from the metrics
    thoughtcore_plots.py  scheme x processor figures for ThoughtCore
    mock_llm.py           fake LLM so the whole harness can be dry-run without the GPU server
"""
