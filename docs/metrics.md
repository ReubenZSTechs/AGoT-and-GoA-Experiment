# Metrics, progress output and checkpointing

Both experiments (`experiments/test_run_agenticcore.py`, `experiments/test_run_thoughtcore.py`) use the same
loop (`experiments/evaluation/runner.py`) and the same metrics (`experiments/evaluation/metrics.py`).

## One record per (method, question)

`predictions/<method>.jsonl`, one JSON line per question:

| Key | Meaning |
|---|---|
| `method`, `dataset`, `id`, `gold`, `prediction`, `confidence` | what was asked, expected and answered |
| `scores` | `score` (primary, 0–1) + dataset extras (`f1`, `parsed`, `letter_acc`, …), see [datasets.md](datasets.md#scoring) |
| `latency`, `timings` | wall-clock seconds for the question (minus `server_wait_s`), and per pipeline stage |
| `server_wait_s` | seconds spent waiting for an unreachable vLLM server to come back (see below); not counted in `latency` |
| `usage` | `calls`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `retries` (by kind), `truncated_calls`, `failed_calls`, `by_role` |
| `server` | vLLM metrics of this question (below), or `null` when `/metrics` could not be read |
| `errors`, `failed` | non-fatal warnings (fallbacks); `failed` = the method crashed (scored 0) |
| `scheme`, `processor`, `structure` | ThoughtCore only: e.g. `agot`, `goa`, `{thoughts, processor_runs, nested_graphs, …}` |
| `extras` | small per-method facts (GoA's selected agents, SC-CoT's votes, ToT's best path, AGoT's strategies) |

## Progress output

A tqdm bar shows the current method and dataset, the time left, and the running accuracy. One line is printed
per question:

```
[12/270] goa            gpqa       gold=A pred=A | latency=43.9s
[13/270] goa            game24     gold=3 5 7 10 pred=4 * 6 | latency=51.2s
```

`gold` and `pred` are cut to 30 characters. Game of 24 shows its four numbers, and crossword grids are shown as
5 rows. A crashed question shows `pred=FAILED <error>`. Scores, calls, retries, TTFT and warnings are not printed,
but they are still stored per question in `predictions/*.jsonl` and summarised in `metrics.json`.

## Checkpointing

`<run>/logs/checkpoint.jsonl` gets one line per finished question:

```json
{"method": "goa", "dataset": "gpqa", "id": "rec123", "status": "done", "score": 1.0, "latency": 43.9, "timestamp": "..."}
```

- The line is written **after** the prediction line, and is flushed and fsync'ed, so a line always means the
  prediction is on disk. A crash can damage at most the last line, and that line is skipped when the file is read.
- `status: "failed"` = the method crashed (for example, the server was down). `--resume` **runs these again**,
  and the new record replaces the old one (`read_records` keeps the last record per question). Use
  `--keep-failed` to skip them.
- `--resume <run dir>` or `--resume latest` (the newest run under `--out`) restores the run's settings and its
  exact question ids from `config.json`, then skips every `done` question.
- Ctrl-C stops cleanly and prints the resume command. Questions already finished are never lost.

## Metric definitions (`metrics.json`, `summary.md`)

Every metric is computed per method and dataset (`per_dataset`) and per method overall (`overall`).

### Primary

| Metric | Definition |
|---|---|
| `accuracy` / `micro_accuracy` | mean primary `score` over questions; `accuracy_ci95` = 95% percentile bootstrap (2,000 resamples) |
| `macro_accuracy` | mean of the per-dataset accuracies (every dataset weighs the same) |
| `latency_mean_s`, `_median_s`, `_p95_s`, `_min_s`, `_max_s` | wall-clock seconds per question |

### Reliability

| Metric | Definition |
|---|---|
| `success_rate` | share of questions with **no crash and a readable answer** (`scores.parsed` when the scorer has it, otherwise a non-empty prediction) |
| **`first_try_success_rate`** | share of questions that succeeded **without any retry and without any fallback**: zero `json_repair`, `truncation`, `http` and `scoring` retries, and an empty `errors` list. This is the "task success rate without retry". |
| `retry_rate` | share of questions with at least one retry |
| `retries_mean` | mean retries per question, by kind |
| `truncation_rate` | share of LLM calls that stopped at `max_tokens` |
| `failed_call_rate` | share of LLM calls that raised an error |
| `fallback_rate` | share of questions where a pipeline step failed and a fallback was used (not crashed) |
| `answer_parse_rate` | share of answers the scorer could read |
| `failure_rate`, `warning_rate` | crashed questions; questions with any `errors` (kept from earlier reports) |

Where the retries come from:

| Kind | Counted in | When |
|---|---|---|
| `json_repair` | `LLMAgent.generate_llm_response` | the output was not valid JSON and the model is asked again |
| `truncation` | `LLMAgent.generate_llm_response` | the output hit `max_tokens` and is requested again with ×1.6 tokens (not when the context window was already full) |
| `http` | `LLMAgent.send_request` | connection error, time-out, 5xx or 429. The OpenAI client's own silent retries are switched off (`max_retries=0`), and the YAML `max_retries` is applied by this counted loop (backoff 1 s, 2 s, 4 s, …). When the server cannot be reached at all (not a time-out), the agent first waits for `/v1/models` to answer again |
| `scoring` | GoA `edge_sampling_service.request_scores` | a scoring reply was cut off or not valid JSON |

Two infrastructure problems are handled so they do not count against a method:

- **Server restart.** docker-compose restarts vLLM after a crash, and loading the model takes a minute or more. On a connection error the agent polls `/v1/models` every 10 s, for up to `LLM_SERVER_WAIT_SECONDS` (default 900 s), then retries. Only one agent polls; the others wait behind it. The wait is stored as `server_wait_s` and taken out of the question's `latency`.
- **Context window.** vLLM rejects a request whose prompt + `max_tokens` exceeds `max_model_len` (32,768). Before each request `LLMAgent.fit_max_tokens` lowers `max_tokens` to fit. A pessimistic estimate (2 characters per token) decides whether the request could be tight; only then is the exact length asked from vLLM's `/tokenize`. A prompt that alone fills the window is still sent and fails: that input is too long for the model.

### Calibration

Calibration is measured on questions where the method gave a `confidence`:

| Metric | Definition |
|---|---|
| `mean_confidence` | mean stated confidence |
| `brier_score` | mean of (confidence − score)²; 0 is perfect |
| `ece` | expected calibration error: 10 equal-width confidence bins; Σ (bin size / n) × \|mean confidence − accuracy\| |
| `overconfidence` | mean confidence − accuracy (> 0 = too sure) |

### Cost and efficiency

`prompt_tokens_mean`, `completion_tokens_mean`, `total_tokens_mean`, `llm_calls_mean`, `accuracy_per_1k_tokens`,
`accuracy_per_minute` (accuracy / mean minutes per question), `client_tokens_per_second` (completion tokens /
question latency), and `stage_latency_mean_s` (seconds per pipeline stage).

### Server metrics (vLLM `/metrics`)

The LLM client does not stream, so it cannot see the first token. vLLM measures it for every request and
publishes running totals at `/metrics` (Prometheus format). The runner reads them **just before and just after
each question** (`pipelines/main/core/observability/vllm_metrics.py`). Questions run one at a time, so the
difference belongs to that question:

```
mean TTFT of the question = (ttft_sum_after − ttft_sum_before) / (ttft_count_after − ttft_count_before)
```

Per question (`record["server"]`) and per method (`overall[method]["server"]`):

| Metric | Source (vLLM name) | Meaning |
|---|---|---|
| `ttft_mean_s` | `time_to_first_token_seconds` | time from the request arriving to the first output token |
| `tpot_mean_s` | `inter_token_latency_seconds` (older: `time_per_output_token_seconds`) | time between two output tokens (decode speed) |
| `e2e_mean_s` | `e2e_request_latency_seconds` | whole request, measured on the server |
| `queue_mean_s`, `prefill_mean_s`, `decode_mean_s` | `request_queue/prefill/decode_time_seconds` | waiting, reading the prompt, generating |
| `generation_throughput_tok_s` | `generation_tokens_total` | generated tokens / question wall-clock seconds |
| `prompt_throughput_tok_s` | `prompt_tokens_total` | prompt tokens / question wall-clock seconds |
| `prefix_cache_hit_rate` | `prefix_cache_hits_total / prefix_cache_queries_total` | share of prompt tokens served from the prefix cache |
| `requests_mean`, `preemptions_total` | `e2e_..._count`, `num_preemptions_total` | requests per question; KV-cache preemptions |

**How the per-method value is averaged:** the `*_mean_s` values are **request-weighted**: total seconds of all
requests ÷ number of requests, so the result is the average over every LLM request the method made. The
`*_question_median_s` and `*_question_p95_s` values describe the distribution of per-question means. Throughput is
the mean over questions.

The endpoint is `$VLLM_METRICS_URL`, or by default `LLM_URL` without `/v1`, plus `/metrics`
(`http://localhost:15000/metrics`). If it cannot be read, the run continues and these fields are `null`.
Several metric names changed between vLLM versions, so the scraper tries each known name in turn.

### ThoughtCore structure

`structure` holds the mean of every number the pipelines report: `thoughts`, `processor_runs`, `chain_steps`,
`sc_agreement`, `distinct_answers`, `evaluations`, `pruned_states`, `levels`, `nested_graphs`, `edges`, `layers`,
`early_final` (share of AGoT graphs that ended with a final thought), and `discarded_thoughts`.

### Paired comparisons

Each comparison uses the questions that both methods answered. The fields are:

- `accuracy_difference` (mean of score_a − score_b) with a 95% bootstrap CI
- `wins` / `ties` / `losses`
- `mcnemar_p`: the exact two-sided McNemar test on the discordant questions, which is a sign test,
  Binomial(n, ½). For partial scores (crossword word accuracy), a "win" means a strictly higher score.

AgenticCore compares GoA–MoA, GoA–reasoning and MoA–reasoning. ThoughtCore compares, for each processor,
AGoT with every other scheme, and, for each scheme, GoA–MoA, GoA–reasoning and MoA–reasoning.

## Figures

| File | Shows |
|---|---|
| `accuracy_by_dataset.png`, `latency_by_dataset.png`, `stage_latency.png` | per dataset / stage (runs with ≤ 6 methods) |
| `accuracy_vs_latency.png`, `cost_per_item.png` | trade-off and cost (marker = ThoughtCore scheme, colour = processor) |
| `reliability.png` | success rate vs first-try success rate |
| `server_metrics.png` | TTFT, time per output token, generation throughput (when vLLM metrics were read) |
| `thoughtcore_heatmaps.png`, `thoughtcore_accuracy_bars.png`, `thoughtcore_by_dataset.png` | ThoughtCore scheme × processor views |

To compare several runs or models, use the diagram service: [services.md](services.md).
