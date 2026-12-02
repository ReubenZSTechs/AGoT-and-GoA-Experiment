# AgenticCore — Graph-of-Agents, Mixture-of-Agents and a single reasoning agent

AgenticCore holds the three "answer processors" compared in the second research question:

| Method | Code | What it is |
|---|---|---|
| **GoA** — Graph-of-Agents | `pipelines/AgenticCore/GoA/` | Yun et al., ICLR 2026 (arXiv 2604.17148). A Meta-LLM picks *k* specialists, they score each other, information flows along a directed relevance graph, and the answers are pooled. |
| **MoA** — Mixture-of-Agents | `pipelines/AgenticCore/MoA/` | Wang et al., 2024 (arXiv 2406.04692). Fixed proposers answer in layers; each layer reads every answer of the previous layer; an aggregator writes the final answer. |
| **Reasoning agent** | `pipelines/AgenticCore/reasoning/` | One agent, one call, step-by-step reasoning. The no-collaboration baseline. |

The three methods are also the *thought processors* of ThoughtCore (see [ThoughtCore.md](ThoughtCore.md)): every
thought scheme (IO, CoT, SC-CoT, ToT, AGoT) hands its thoughts to `run_goa`, `run_moa` or `run_reasoning`
through `pipelines/ThoughtCore/common/processors.py`.

## No retrieval

The GoA code was ported from a retrieval-augmented app. In this repository **there is no retrieval
step**: every pipeline takes `(query, context)`, where `context` is the evidence that comes *with* the
question in the dataset (HotpotQA/MoreHopQA paragraphs, the HybridQA table and passages), or `""` when
there is none (GPQA, Game of 24, Crosswords). Prompts leave the context block out when it is empty.
How the context string is built from a dataset record is described in [datasets.md](datasets.md).

## One interface, one output shape

```python
from pipelines.AgenticCore.GoA.GoA_pipeline import run_goa
from pipelines.AgenticCore.MoA.MoA_pipeline import run_moa
from pipelines.AgenticCore.reasoning.reasoning_pipeline import run_reasoning

result = run_goa(query, context="", k=10, threshold=0.7, pooling="mean")
result = run_moa(query, context="", layers=2)
result = run_reasoning(query, context="")
```

Every result contains:

| Key | Meaning |
|---|---|
| `method` | `"goa"`, `"moa"` or `"reasoning"` |
| `final_answer` | `{"final_answer", "answer", "confidence", "reasoning", "method", ...}`. **`final_answer["final_answer"]` is the short answer that gets scored.** |
| `latency` | wall-clock seconds for the whole question |
| `timings` | seconds per pipeline stage (GoA: 6 stages; MoA: `proposer_layer_1..L`, `aggregate`) |
| `usage` | `{"calls", "prompt_tokens", "completion_tokens", "total_tokens", "retries", "truncated_calls", "failed_calls", "by_role"}` for this question |
| `errors` | non-fatal warnings (an agent failed and a fallback was used) |
| `agent_outputs` | every agent's answer at every stage/layer |

GoA also returns `selected_agents`, `ranking`, `pruned_agents`, `relevance`, `score_matrix`, `edges`;
MoA returns `proposers` and `layers`.

Every agent answers in the same JSON schema, `pipelines/config/schema/hub/agent_response.schema.json`:

```json
{"reasoning": "step-by-step working", "answer": "short explanation", "final_answer": "B", "confidence": 0.8}
```

The query carries the task instruction that fixes the format of `final_answer` (a letter, a short span,
an expression, a grid), so the three methods are scored the same way.

## Graph-of-Agents

```
node_sampling  ->  initial_responses  ->  edge_sampling  ->  source_to_target  ->  target_to_source  ->  graph_pooling
```

1. **Node sampling** (`services/node_sampling_service.py`). The `node_sampler` Meta-LLM reads the
   question and the 45 model cards in `GoA/configs/agents.yaml` and returns *k* roles,
   `V_s = MetaLLM(Top-k | q, cards)`. The role list is sent to the model as a JSON-schema `enum`, so
   constrained decoding can only produce real roles. Bad output is repaired to exactly *k* distinct roles
   (the generalist `general_reasoner` fills gaps). If the call fails, the generalist + card order is used.
2. **Initial responses** (`response_service.py`). The *k* agents answer independently, in parallel.
3. **Edge sampling** (`edge_sampling_service.py`). Every agent scores every *other* answer (shown
   anonymously as R1, R2, …) from 0 to 1. Each scorer's row is normalised to sum to 1, and
   relevance is `S_j = Σ_i score(i→j)` (mean 1). Agents with `S_j < τ` are pruned (the best agent is
   always kept). The kept agents are ranked by `S`; each agent is a *source* for every lower-ranked
   *target*, with weight `A_ij = S_i / Σ_{k∈sources(j)} S_k`.
4. **Message passing** (`message_passing_service.py`).
   *Source → target:* each target refines its answer after reading its sources' answers, labelled
   high/moderate/low relevance from the edge weight. *Target → source:* each source finalises its
   answer after reading how its targets refined theirs.
5. **Graph pooling** (`graph_pooling_service.py`). *Mean* (default): the `graph_pooler` Meta-LLM
   synthesises all final answers weighted by relevance. *Max*: the top-ranked agent's answer, no
   extra call. If mean pooling fails, max pooling is used and reported.

Settings live in `GoA/utils/goa_configs.py`.

| Setting | Value here | Paper |
|---|---|---|
| `DEFAULT_K` (agents per question) | **10** | 3 |
| `EDGE_THRESHOLD` τ | **0.7** | 0.05 |
| `DEFAULT_POOLING` | mean | mean |

Differences from the paper, on purpose:

- **One base model, many personas.** The paper's nodes are different LLMs. Here all 45 nodes run on the
  same vLLM model (Llama-3.1-8B-Instruct) and differ by their expertise prompt, so the experiment
  isolates the *collaboration structure* on a single GPU.
- **Target → source refines the latest answer** instead of the initial one, so an agent in the middle of
  the ranking keeps what it learned from its own sources.
- **Structured output.** Every step uses JSON schemas (constrained decoding); peers see a shortened
  version of each other's reasoning plus the final answer and confidence.

## Mixture-of-Agents

```
proposer_layer (1) -> proposer_layer (2..L) -> aggregate
```

- `MoA/configs/agents.yaml` lists **10 fixed proposers** (the same number as GoA's *k*) drawn from the
  same hub pool: `general_reasoner, multi_hop_reasoner, table_analyst, physicist, chemist, biologist,
  arithmetic_puzzle_solver, logician, crossword_solver, fact_checker`, covering every benchmark domain.
- **Layer 1:** every proposer answers alone. **Layers 2..L:** every proposer receives all answers of the
  previous layer (numbered, anonymous) with the paper's *Aggregate-and-Synthesize* instruction and
  writes an improved answer. **Aggregator:** `moa_aggregator` synthesises the last layer.
- Default `layers: 2`, i.e. 2 proposer layers plus the aggregator, which is the paper's 3-layer setup.
- A proposer that fails in a later layer keeps its previous answer. If the aggregator fails, the most
  confident proposer's answer is used (reported in `errors`).

Like the paper, MoA has no agent selection, no scoring and no directed edges: every agent sees every
answer. Because MoA and GoA use the same agents, model, schema and context, the comparison measures
*how* the agents collaborate.

## Single reasoning agent

`reasoning_pipeline.run_reasoning` makes one call to `pipelines/config/agent/main/reasoning_agent.yaml`
(a generalist step-by-step solver) with the same schema and sampling settings as the hub agents.

## Cost per question

| Method | LLM calls |
|---|---|
| GoA (k agents, m kept after pruning) | 1 + k + k + (m − 1) + (m − 1) + 1 → **≤ 40** for k = 10 (scoring is skipped when k = 1, pooling call only for mean pooling) |
| MoA (n proposers, L layers) | n·L + 1 → **21** for n = 10, L = 2 |
| Reasoning agent | **1** |

Calls inside a stage run in parallel threads (`MAX_PARALLEL_AGENTS = 16`), and vLLM batches them on the GPU.

## Agent pool and configuration files

```
pipelines/config/
  agent/agent_template.yaml          the format every agent YAML follows
  agent/hub/<role>.yaml              45 domain specialists (GoA nodes, MoA proposers)
  agent/main/node_sampler.yaml       GoA step 1
  agent/main/graph_pooler.yaml       GoA step 5 (mean pooling)
  agent/main/moa_aggregator.yaml     MoA final layer
  agent/main/reasoning_agent.yaml    single-agent baseline
  schema/hub/agent_response.schema.json        shared answer schema
  schema/main/{node_sampler,edge_scoring,graph_pooler,moa_aggregator}.schema.json
pipelines/AgenticCore/GoA/configs/agents.yaml  model cards of all 45 agents (what the node sampler reads)
pipelines/AgenticCore/MoA/configs/agents.yaml  the 10 fixed proposers, number of layers, aggregator
```

The 45 specialists, by group:

| Group | Roles |
|---|---|
| Generalist | `general_reasoner` (the fallback; `generalist: true`) |
| Physics | `physicist`, `quantum_physicist`, `electromagnetism_physicist`, `particle_physicist`, `astrophysicist`, `relativity_physicist`, `condensed_matter_physicist`, `statistical_physicist`, `optics_acoustics_physicist` |
| Chemistry | `chemist`, `organic_chemist`, `inorganic_chemist`, `physical_chemist`, `analytical_chemist` |
| Biology | `biologist`, `molecular_biologist`, `geneticist`, `biochemist` |
| Math & logic | `mathematician`, `arithmetic_puzzle_solver`, `algebraist`, `combinatorics_expert`, `logician`, `statistician` |
| Language | `crossword_solver`, `lexicographer`, `linguist` |
| World knowledge | `historian`, `geographer`, `film_tv_expert`, `music_expert`, `sports_analyst`, `literature_expert`, `politics_expert`, `business_economics_expert`, `arts_architecture_expert`, `science_technology_historian`, `biographer` |
| Evidence handling | `multi_hop_reasoner`, `table_analyst`, `numeric_date_reasoner`, `question_decomposer`, `fact_checker`, `skeptical_verifier` |

Generation settings (all hub agents and the reasoning agent): temperature 0.3, top_p 0.9,
max_tokens 2048 (one retry with ×1.6 tokens if cut off), no frequency/presence penalty, and a mild
**repetition penalty of 1.05** (`REPETITION_PENALTY` in `pipelines/main/agent_init.py`). Without it the 8B
model sometimes loops inside long reasoning (e.g. repeating one LaTeX step until `max_tokens`) on GPQA and
the puzzles. Raising `max_tokens` does not help, because the loop just runs longer. A strong penalty (1.2)
would distort JSON and crossword grids, which legitimately repeat letters. In a probe on GPQA, Game of 24
and Crosswords, 1.05 removed every loop and kept the answers parseable.

### Adding an agent

1. Copy any file in `pipelines/config/agent/hub/` to `<new_role>.yaml`; set `agent.role` and write the
   expertise into `system_prompt` (keep the shared "How you work" rules).
2. Add a card to `pipelines/AgenticCore/GoA/configs/agents.yaml` (`role`, `group`, `config`, `domain`,
   `task_specialization`, `special_features`). The node sampler sees it immediately.
3. Optionally add it to MoA's proposers. Keep the count equal to GoA's *k* for a fair comparison.
4. Run `python -m pytest tests/test_agent_configs.py`.

## Shared infrastructure (`pipelines/main`)

- `agent_init.LLMAgent` wraps the OpenAI-compatible vLLM endpoint (`LLM_URL`, default
  `http://localhost:15000/v1`). It handles structured output, JSON repair, truncation retries and HTTP retries
  (`send_request`). Every retry is counted. Relative paths in agent YAMLs resolve against the repository root.
- `core/observability/usage_tracker.py` counts calls, tokens and retries per question (`with track_usage() as u`).
  Nested trackers are allowed. When processor runs happen in parallel, only the outermost tracker (the whole
  question) is exact.
- `core/observability/vllm_metrics.py` reads vLLM's Prometheus `/metrics` before and after each question to get
  the server-side TTFT, time per output token, throughput and prefix-cache hits (see [metrics.md](metrics.md)).
- `core/decorators` write per-call (`llm_metrics.jsonl`) and per-node (`node_metrics.jsonl`) logs. The
  experiment redirects them to `results/.../<run>/logs/`.

## Command-line demos

```bash
python -m pipelines.AgenticCore.GoA.GoA_pipeline "Which is larger, 2^10 or 10^3? In 'final_answer' give only the number." --k 3
python -m pipelines.AgenticCore.MoA.MoA_pipeline "..." --layers 2 --context-file context.txt
python -m pipelines.AgenticCore.reasoning.reasoning_pipeline "..."
```

Each accepts `--save result.json`. The GoA demo prints the selected agents, the score matrix,
relevance, edges, how every answer changed, timings and token usage.

## The experiment

`experiments/test_run_agenticcore.py` runs the three methods on the same sampled questions (50 per dataset by
default, shuffled with seed 42). The loop is shared with ThoughtCore (`experiments/evaluation/runner.py`):

- **Progress:** a tqdm bar and one line per question, with the gold and predicted answers:
  `[12/270] goa gpqa recXYZ score=1.00 gold=A pred=A | latency=43.9s calls=34 retries=0 ttft=0.21s`.
- **Checkpoint:** `<run>/logs/checkpoint.jsonl` gets one line per finished question. `--resume latest` (or
  `--resume <run dir>`) continues after a crash or Ctrl-C, and runs questions that crashed again.
- **Metrics:**
  - *Primary:* accuracy (95% bootstrap CI; macro and micro) and latency (mean, median, p95).
  - *Reliability:* success rate, **first-try success rate** (no retry and no fallback), retry and truncation
    rates, fallback rate.
  - *Calibration:* Brier score, ECE, overconfidence.
  - *Cost:* tokens, calls, accuracy per 1K tokens and per minute, seconds per stage.
  - *Server (vLLM):* TTFT, time per output token, request latency, throughput, prefix-cache hit rate.
  - *GoA graph statistics.*
  - *Paired comparisons* with CIs, win/tie/loss counts and an exact McNemar p-value.

  All definitions are in [metrics.md](metrics.md).
- **Model comparison:** start each run with `--model-label NAME`, then compare runs with `python -m services.diagrams`
  ([services.md](services.md)).

Questions run one at a time and, by default, one method over all questions before the next
(`--order method-major`). That stops vLLM's prefix cache from carrying one method's context into another
method's latency. For strict latency comparisons you can also start vLLM with
`--no-enable-prefix-caching`.
