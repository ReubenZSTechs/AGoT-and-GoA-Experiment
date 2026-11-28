# AGoT-Experiment

Experiments on structured LLM reasoning and multi-agent collaboration, all run on one local model
(Llama-3.1-8B-Instruct, NVFP4, served by vLLM).

## Research questions

1. **ThoughtCore** — does **Adaptive Graph of Thoughts (AGoT)** beat IO, Chain-of-Thought (CoT),
   self-consistent CoT (SC-CoT) and Tree of Thoughts (ToT)?
2. **AgenticCore** — does **Graph-of-Agents (GoA)** beat **Mixture-of-Agents (MoA)** and a
   **single reasoning agent**?

The AGoT paper does not say how a thought is processed into an answer. This project uses **GoA as AGoT's
thought processor**, so GoA, MoA and the single agent are built and compared first.

| Part | Status |
|---|---|
| AgenticCore: GoA, MoA, reasoning agent, benchmark harness | ✅ implemented: [docs/AgenticCore.md](docs/AgenticCore.md) |
| ThoughtCore: IO, CoT, SC-CoT, ToT, AGoT | 🚧 planned: [docs/ThoughtCore.md](docs/ThoughtCore.md) |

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
  ThoughtCore/               IO / CoT / ToT / AGoT (planned)
experiments/
  test_run_agenticcore.py    GoA vs MoA vs reasoning agent: accuracy, latency, cost -> JSON + figures
  evaluation/                datasets, scorers, metrics, plots, mock LLM (shared with ThoughtCore)
  test_run_thoughtcore.py    (planned)
tests/                       unit tests + mock end-to-end runs (no GPU needed)
utils/                       download_datasets.py, download_model.py
docs/                        AgenticCore.md, ThoughtCore.md, datasets.md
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
per question, MoA 21 and the single agent 1, so a full run takes hours. Useful options:

| Option | Effect |
|---|---|
| `--limit 5 --datasets gpqa hotpotqa` | a quick smoke test |
| `--methods goa reasoning` | run only some methods |
| `--k 3 --threshold 0.05` | the GoA paper's settings |
| `--moa-layers 3` | deeper MoA |
| `--resume results/agenticcore/<run>` | continue an interrupted run (same settings, same questions) |
| `--report-only results/agenticcore/<run>` | recompute metrics, summary and figures |
| `--save-traces` | keep every agent's intermediate answers (large) |
| `--mock-llm` | dry run with a fake LLM: checks the wiring without the GPU (accuracies are meaningless) |
| `--show-warnings` | also print pipeline warnings (truncated outputs, agent fallbacks) on the console; they always go to `logs/pipeline.log` |
| `--no-progress` | turn off the tqdm progress bars (for example when output goes to a log file) |

Each run writes `results/agenticcore/<run>/`:

```
config.json                 arguments, git commit, served model, sampled question ids
predictions/<method>.jsonl  one line per question: prediction, gold, scores, latency, stage timings, tokens, calls, errors
metrics.json                all metrics
summary.md                  headline tables
figures/                    accuracy_by_dataset, latency_by_dataset, accuracy_vs_latency, cost_per_item, stage_latency (PNG)
logs/                       pipeline.log (warnings, fallbacks) + per-call LLM and per-node logs
```

**Metrics.** Primary: **accuracy** (each dataset's primary score, with a 95% bootstrap CI; macro and
micro averages) and **latency** (seconds per question: mean, median, p95). Secondary: EM/F1, crossword
letter/word/solved rates, tokens and LLM calls per question, accuracy per 1K tokens, failure rate,
seconds per pipeline stage, GoA graph statistics, and paired per-item comparisons (GoA − MoA,
GoA − reasoning) with CIs and win/tie/loss counts. Details: [docs/AgenticCore.md](docs/AgenticCore.md).

`results/` is git-ignored. Keep it that way: GPQA questions must not be published.

## Tests

```bash
python -m pytest tests
```

The tests cover the scorers, dataset loading and the HybridQA context cap, the GoA graph maths, every
agent config against the template, and full GoA/MoA/reasoning runs on the mock LLM. No GPU is needed.

## References

- Pandey et al., 2025. *Adaptive Graph of Thoughts: Test-Time Adaptive Reasoning Unifying Chain, Tree, and Graph Structures.*
- Yun et al., 2026. *Graph-of-Agents: A Graph-based Framework for Multi-Agent LLM Collaboration.* ICLR 2026, arXiv 2604.17148.
- Wang et al., 2024. *Mixture-of-Agents Enhances Large Language Model Capabilities.* arXiv 2406.04692.
- Yao et al., 2023. *Tree of Thoughts: Deliberate Problem Solving with Large Language Models.*
- Wei et al., 2022 (CoT); Wang et al., 2023 (self-consistency).
- Datasets: GPQA (Rein et al., 2023), HotpotQA (Yang et al., 2018), MoreHopQA (Schnitzler et al., 2024), HybridQA (Chen et al., 2020).

## License

See [LICENSE](LICENSE).
