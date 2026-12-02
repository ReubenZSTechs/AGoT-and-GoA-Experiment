"""
Diagram service: compare finished experiment runs, e.g. the same experiment on DIFFERENT MODELS.

    run_loader.py   read each run directory (config.json, metrics.json, predictions/) into a `Run`
    metric_catalog  which numbers to compare (accuracy, latency, TTFT, throughput, ...) and how to show them
    charts.py       one function per figure
    report.py       comparison.md: one table per metric (method x model)
    __main__.py     the command line:  python -m services.diagrams --runs <run> <run> ... --out <dir>

Typical use (see docs/services.md):

    python -m experiments.test_run_agenticcore --model-label llama3.1-8b --limit 20
    # restart vLLM with another model, then
    python -m experiments.test_run_agenticcore --model-label qwen2.5-14b --limit 20
    python -m services.diagrams --runs results/agenticcore/<llama run> results/agenticcore/<qwen run> --out figures/llama_vs_qwen
"""
