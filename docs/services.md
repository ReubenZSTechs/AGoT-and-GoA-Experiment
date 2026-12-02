# Diagram service — comparing runs and models

`services/diagrams` reads **finished** run directories (it never calls the LLM). It draws one figure per metric,
with one bar per run, so the same experiment on different models can be compared: TTFT, time per output token,
throughput, latency, accuracy, reliability, tokens and calibration.

## Comparing two models

1. Run the experiment once per model, giving each run a label:

```bash
python -m experiments.test_run_agenticcore --limit 20 --model-label llama3.1-8b
```

2. Serve the other model. Change the checkpoint in `docker-compose.yaml` (keep `--served_model_name llm`) and restart:

```bash
docker compose up -d llm
```

3. Run the same experiment with the same seed and limit, so both runs answer the same questions:

```bash
python -m experiments.test_run_agenticcore --limit 20 --model-label qwen2.5-14b
```

4. Compare:

```bash
python -m services.diagrams --runs results/agenticcore/<llama run> results/agenticcore/<qwen run> --out figures/llama_vs_qwen
```

Without `--model-label`, a run is named after the checkpoint vLLM reports (the `root` of `/v1/models`, for example
`nvidia/Llama-3.1-8B-Instruct-NVFP4`). `--labels a b` on the service overrides the names. ThoughtCore runs and
mixed AgenticCore + ThoughtCore runs work the same way, and a single run works too.

## Output

| File | Shows |
|---|---|
| `comparison.md` | one table per metric (methods × runs), plus the model checkpoint of each run |
| `accuracy_by_model.png`, `success_by_model.png`, `first_try_success_by_model.png` | accuracy and reliability |
| `latency_mean_by_model.png`, `tokens_by_model.png`, `calls_by_model.png` | speed and cost per question |
| `ttft_by_model.png`, `tpot_by_model.png`, `request_latency_by_model.png`, `queue_by_model.png` | vLLM server latency (request-weighted averages) |
| `throughput_by_model.png`, `prompt_throughput_by_model.png`, `prefix_cache_by_model.png` | vLLM throughput and prefix cache |
| `ece_by_model.png` | calibration |
| `latency_distribution.png`, `ttft_distribution.png`, `throughput_distribution.png` | per-question box plots |
| `accuracy_vs_latency_by_model.png` | the trade-off, colour = model |
| `thoughtcore_heatmaps_<label>.png` | scheme × processor heatmaps of each ThoughtCore run |

A metric with no data in any run (for example, server metrics of a `--mock-llm` run) is skipped, and the console
says so. A method with no data for one metric is left out of that figure.

## Code

```
services/diagrams/
  run_loader.py      Run (label, config, metrics, records); load_runs(); get_value("server.ttft_mean_s")
  metric_catalog.py  METRICS: the list of compared numbers (key, title, format, higher-is-better, scale, file)
  charts.py          metric_by_model, latency/ttft/throughput distributions, accuracy_vs_latency, thoughtcore_heatmaps
  report.py          comparison.md
  __main__.py        the command line
```

To compare a new number, add one `Metric(...)` line to `metric_catalog.py`. It then appears as a figure and as a
table. All definitions are in [metrics.md](metrics.md).
