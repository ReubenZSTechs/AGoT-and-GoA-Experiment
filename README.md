# AGoT-Experiment

Experiments on structured LLM reasoning and multi-agent collaboration, all run on one local model
(Llama-3.1-8B-Instruct, NVFP4, served by vLLM).

## Research questions

1. **ThoughtCore** — does **Adaptive Graph of Thoughts (AGoT)** beat IO, Chain-of-Thought (CoT),
   self-consistent CoT (SC-CoT) and Tree of Thoughts (ToT)?
2. **AgenticCore** — does **Graph-of-Agents (GoA)** beat **Mixture-of-Agents (MoA)** and a
   **single reasoning agent**?

None of the thought-scheme papers says how a thought is processed into an answer. This project uses the three
AgenticCore methods as **thought processors**, so every ThoughtCore scheme is run three times: `agot-goa`,
`agot-moa`, `agot-reasoning`, `tot-goa`, and so on (5 schemes × 3 processors = 15 methods).

| Part | Status |
|---|---|
| AgenticCore: GoA, MoA, reasoning agent, benchmark harness | ✅ implemented: [docs/AgenticCore.md](docs/AgenticCore.md) |
| ThoughtCore: IO, CoT, SC-CoT, ToT, AGoT × {GoA, MoA, reasoning} | ✅ implemented: [docs/ThoughtCore.md](docs/ThoughtCore.md) |
| Metrics, progress output, checkpointing | [docs/metrics.md](docs/metrics.md) |
| Diagram service: compare runs and models (TTFT, throughput, latency, accuracy) | [docs/services.md](docs/services.md) |

Benchmarks: GPQA-diamond, HotpotQA (distractor), MoreHopQA, HybridQA, Game of 24 and Mini Crosswords
(see [docs/datasets.md](docs/datasets.md)). Every benchmark ships its own evidence, so **no pipeline has a
retrieval step**: methods get the question plus the context that comes with it.

## Repository layout

```
pipelines/
  main/                      LLMAgent (vLLM client, structured output, retries), logging, usage tracking
  config/agent/hub/          45 domain-specialist agents (YAML, format: config/agent/agent_template.yaml)
  config/agent/main/         node_sampler, graph_pooler, moa_aggregator, reasoning_agent
  config/schema/             JSON schemas for every agent output
  AgenticCore/GoA/           Graph-of-Agents (LangGraph): node sampling -> responses -> edge sampling
                             -> message passing -> graph pooling; configs/agents.yaml = model cards
  AgenticCore/MoA/           Mixture-of-Agents (LangGraph): proposer layers -> aggregator; configs/agents.yaml
  AgenticCore/reasoning/     single reasoning agent
  AgenticCore/common/        helpers shared by the three methods
  ThoughtCore/               IO, CoT, SC_CoT, ToT (LangGraph BFS), AGoT (LangGraph + nested graphs);
                             common/ = processor dispatch (GoA/MoA/reasoning), controller agents, voting, prompts
  main/core/observability/   usage + retry tracking, vLLM /metrics scraper (TTFT, throughput)
experiments/
  test_run_agenticcore.py    GoA vs MoA vs reasoning agent
  test_run_thoughtcore.py    IO / CoT / SC-CoT / ToT / AGoT x GoA / MoA / reasoning
  evaluation/                runner (loop, checkpoint, progress), datasets, scorers, metrics, plots, mock LLM
services/diagrams/           compare finished runs / models: figures + comparison.md
tests/                       unit tests + mock end-to-end runs (no GPU needed)
utils/                       download_datasets.py, download_model.py
docs/                        AgenticCore.md, ThoughtCore.md, metrics.md, services.md, datasets.md
docker-compose.yaml          the vLLM server (port 15000)
```

## Setup

Requirements: Python 3.11+, Docker with the NVIDIA runtime, and one GPU that supports NVFP4
(Blackwell, e.g. an RTX 50-series; 16 GB is enough).

```bash
pip install -r requirements.txt
```

```bash
cp .env.example .env            # then put your Hugging Face token in HF_TOKEN
```

Download the model and the datasets (GPQA is gated: accept its terms on Hugging Face first):

```bash
python utils/download_model.py --model_name nvidia/Llama-3.1-8B-Instruct-NVFP4 --local_dir models/models--nvidia--Llama-3.1-8B-Instruct-NVFP4
```

```bash
python utils/download_datasets.py --normalize eval
```

Start the vLLM server (the compose file uses an external network, so create it once):

```bash
docker network create experiment-net
```

```bash
docker compose up -d llm
```

```bash
curl http://localhost:15000/v1/models
```

The first start can take a while (the health check allows 30 minutes). The pipelines reach the server at
`LLM_URL` (default `http://localhost:15000/v1`).

## Running the pipelines on one question

```bash
python -m pipelines.AgenticCore.GoA.GoA_pipeline "Which is larger, 2^10 or 10^3? In 'final_answer' give only the number." --k 3
```

```bash
python -m pipelines.AgenticCore.MoA.MoA_pipeline "Which is larger, 2^10 or 10^3? In 'final_answer' give only the number."
```

```bash
python -m pipelines.AgenticCore.reasoning.reasoning_pipeline "Which is larger, 2^10 or 10^3? In 'final_answer' give only the number."
```

The ThoughtCore schemes take `--processor goa|moa|reasoning` (and the GoA/MoA settings):

```bash
python -m pipelines.ThoughtCore.AGoT.AGoT_pipeline "Which is larger, 2^10 or 10^3? In 'final_answer' give only the number." --processor reasoning
```

```bash
python -m pipelines.ThoughtCore.ToT.ToT_pipeline "Which is larger, 2^10 or 10^3? In 'final_answer' give only the number." --processor goa --k 3
```

The IO, CoT and SC-CoT demos are `pipelines.ThoughtCore.IO.IO_pipeline`, `pipelines.ThoughtCore.CoT.CoT_pipeline` and `pipelines.ThoughtCore.SC_CoT.SC_CoT_pipeline`.
Add `--context-file file.txt` to pass evidence and `--save out.json` to keep the full result. From Python:

```python
from pipelines.AgenticCore.GoA.GoA_pipeline import run_goa
result = run_goa("question + answer-format instruction", context="optional evidence", k=10, threshold=0.7)
print(result["final_answer"]["final_answer"], result["latency"], result["usage"])
```

## Running the AgenticCore experiment

```bash
python -m experiments.test_run_agenticcore
```

By default this runs GoA (k = 10, τ = 0.7, mean pooling), MoA (10 fixed proposers × 2 layers + aggregator)
and the single reasoning agent on 50 questions per dataset (all 20 crosswords), seed 42: 270 questions
per method. Questions run one at a time, so latency is per question. A tqdm progress bar shows the
current method and dataset, the time remaining and each method's running accuracy. GoA makes up to about 40 LLM calls
per question, MoA 21 and the single agent 1, so a full run takes hours. Every question prints a line with its
gold and predicted answer, and every finished question is checkpointed in `logs/checkpoint.jsonl`. Useful options:

| Option | Effect |
|---|---|
| `--limit 5 --datasets gpqa hotpotqa` | a quick smoke test |
| `--methods goa reasoning` | run only some methods |
| `--k 3 --threshold 0.05` | the GoA paper's settings |
| `--moa-layers 3` | deeper MoA |
| `--resume latest` or `--resume results/agenticcore/<run>` | continue an interrupted run (same settings, same questions; crashed questions run again unless `--keep-failed`) |
| `--model-label llama3.1-8b` | name the served model (used by the diagram service to compare models) |
| `--report-only results/agenticcore/<run>` | recompute metrics, summary and figures |
| `--save-traces` | keep every agent's intermediate answers (large) |
| `--mock-llm` | dry run with a fake LLM: checks the wiring without the GPU (accuracies are meaningless) |
| `--show-warnings` | also print pipeline warnings (truncated outputs, agent fallbacks) on the console; they always go to `logs/pipeline.log` |
| `--no-progress` | turn off the tqdm progress bars (for example when output goes to a log file) |

Each run writes `results/agenticcore/<run>/`:

```
config.json                 arguments, git commit, served model (+ label), sampled question ids
predictions/<method>.jsonl  one line per question: prediction, gold, scores, latency, stage timings, tokens, calls,
                            retries, vLLM server metrics, errors
metrics.json                all metrics
summary.md                  headline tables
figures/                    accuracy, latency, trade-off, cost, stage latency, reliability, server metrics (PNG)
logs/checkpoint.jsonl       one line per finished question (what --resume reads)
logs/                       pipeline.log (warnings, fallbacks) + per-call LLM and per-node logs
```

**Metrics.** Primary: **accuracy** (each dataset's primary score, with a 95% bootstrap CI; macro and
micro averages) and **latency** (seconds per question: mean, median, p95).

- **Reliability:** success rate and **first-try success rate**: no JSON-repair, truncation, HTTP or scoring
  retry, and no fallback.
- **Calibration:** Brier score, ECE.
- **Cost:** tokens, calls, accuracy per 1K tokens and per minute.
- **Server (from vLLM `/metrics`):** TTFT, time per output token, request latency, generation/prompt
  throughput, prefix-cache hit rate.
- **Comparisons:** paired comparisons with CIs, win/tie/loss and McNemar p-values.

Definitions: [docs/metrics.md](docs/metrics.md).

## Running the ThoughtCore experiment

```bash
python -m experiments.test_run_thoughtcore --limit 20
```

This runs the 15 methods (IO, CoT, SC-CoT, ToT, AGoT × GoA, MoA, reasoning) on 20 shuffled questions from each
of the 6 datasets. **Without `--limit`, every question of every split runs (12,307).** That takes a very long
time, so use the checkpoint: stop with Ctrl-C at any point and continue with `--resume latest`. Questions run in
blocks (one per dataset, every method on the block), so a stopped run is balanced over datasets and methods.
Useful options: `--schemes io agot`, `--processors reasoning`, `--k 3` (GoA inside every thought), `--sc-chains`,
`--tot-depth/--tot-proposals/--tot-breadth`, `--agot-max-depth/--agot-max-layers/--agot-max-nodes`, plus the
AgenticCore options above. Output goes to `results/thoughtcore/<run>/`, with extra scheme × processor heatmaps.
Details and cost per question: [docs/ThoughtCore.md](docs/ThoughtCore.md).

## Comparing runs and models

```bash
python -m services.diagrams --runs results/agenticcore/<run A> results/agenticcore/<run B> --out figures/compare
```

This draws TTFT, time per output token, throughput, latency, accuracy, reliability, tokens and calibration,
with one bar per run, plus distributions and a `comparison.md` table. Start each run with `--model-label` to name
its model. See [docs/services.md](docs/services.md).

`results/` is git-ignored. Keep it that way: GPQA questions must not be published.

## Tests

```bash
python -m pytest tests
```

The tests cover the scorers, dataset loading and the HybridQA context cap, the GoA graph maths, every
agent config against the template, full GoA/MoA/reasoning runs and every ThoughtCore scheme on the mock LLM
(including AGoT's DAG and nesting rules), the checkpoint and resume, the new metrics, the vLLM `/metrics` parser
(against a fake endpoint), and the diagram service. No GPU is needed.

## References

- Pandey et al., 2025. *Adaptive Graph of Thoughts: Test-Time Adaptive Reasoning Unifying Chain, Tree, and Graph Structures.*
- Yun et al., 2026. *Graph-of-Agents: A Graph-based Framework for Multi-Agent LLM Collaboration.* ICLR 2026, arXiv 2604.17148.
- Wang et al., 2024. *Mixture-of-Agents Enhances Large Language Model Capabilities.* arXiv 2406.04692.
- Yao et al., 2023. *Tree of Thoughts: Deliberate Problem Solving with Large Language Models.*
- Wei et al., 2022 (CoT); Wang et al., 2023 (self-consistency).
- Datasets: GPQA (Rein et al., 2023), HotpotQA (Yang et al., 2018), MoreHopQA (Schnitzler et al., 2024), HybridQA (Chen et al., 2020).

## License

See [LICENSE](LICENSE).
