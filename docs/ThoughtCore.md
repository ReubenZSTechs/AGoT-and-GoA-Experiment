# ThoughtCore — IO, CoT, SC-CoT, ToT and AGoT, each with GoA, MoA or a reasoning agent

ThoughtCore answers the first research question: **does Adaptive Graph of Thoughts (AGoT) beat IO,
Chain-of-Thought (CoT), Self-Consistent CoT (SC-CoT) and Tree of Thoughts (ToT)?**

A thought scheme decides **which thoughts to think**. None of the five papers says **how a thought is
turned into an answer**. This project fills that gap with the three AgenticCore methods
([AgenticCore.md](AgenticCore.md)), called **processors** here. Every scheme is run with every processor:

|  | **GoA** (Graph-of-Agents) | **MoA** (Mixture-of-Agents) | **reasoning** (one agent) |
|---|---|---|---|
| **IO** — no thoughts | `io-goa` | `io-moa` | `io-reasoning` |
| **CoT** — one chain | `cot-goa` | `cot-moa` | `cot-reasoning` |
| **SC-CoT** — 5 chains + vote | `sc_cot-goa` | `sc_cot-moa` | `sc_cot-reasoning` |
| **ToT** — BFS tree | `tot-goa` | `tot-moa` | `tot-reasoning` |
| **AGoT** — adaptive graph | `agot-goa` | `agot-moa` | `agot-reasoning` |

So `agot-goa`, `agot-moa` and `agot-reasoning` build their graphs the same way and differ **only** in who
answers each thought. Comparing a row shows the effect of the processor. Comparing a column shows the
effect of the thought scheme.

## Two kinds of agent

| Role | Who | What it does |
|---|---|---|
| **Controller** | a single plain LLM agent per job (`pipelines/config/agent/main/`) | *decides the thoughts*: writes a chain (`cot_generator`), proposes and values tree states (`tot_proposer`, `tot_evaluator`), builds graph layers and checks complexity (`agot_thought_generator`, `agot_complexity_checker`) |
| **Processor** | GoA / MoA / reasoning (`pipelines/ThoughtCore/common/processors.py`) | *answers a thought*: `process(processor, query, context, settings)` calls `run_goa` / `run_moa` / `run_reasoning` |

How a thought is handed to the processor (`common/thought_prompts.py`):

- **A sub-step** (a ToT or AGoT thought): the query is *"Main question (for reference) … Step to solve now: \<thought>"*,
  and it asks for the result of that step only. The main question's answer format does not apply.
- **The final step**: the query is the **original question, unchanged**, so it keeps the dataset's answer-format
  instruction and the scorers work as in AgenticCore.
- **Context** = the question's own evidence, then what the scheme has worked out so far (a chain, or the solved
  thoughts with their results). The text says these may contain mistakes and should be checked.

## The five schemes

### IO (`IO/IO_pipeline.py`)

```
question + evidence ──► processor ──► answer
```

No thoughts. `io-X` makes the same call as AgenticCore's method X, so on the same questions its accuracy should
match AgenticCore's, which makes it a sanity check. (The reasoning agent's own prompt says "think step by step":
the processor is held constant across schemes, and IO means *no external thought scheme*.)

### CoT (`CoT/`)

```
question ──► cot_generator ──► chain {steps[], draft_answer} ──┐
question + evidence ───────────────────────────────────────────┴──► processor ──► answer
```

One chain of thought (temperature 0.3), shown to the processor as *"Chain of thought (written by another model;
check every step)"*. If the chain cannot be generated, the processor answers without it, and this is
reported in `errors`.

### SC-CoT (`SC_CoT/`; Wang et al., 2023)

```
question ──► chain 1 ──► processor ──► answer 1 ─┐
         ├─► chain 2 ──► processor ──► answer 2 ─┤
         └─► chain N ──► processor ──► answer N ─┴──► majority vote ──► answer
```

- N = 5 chains at temperature 0.7, generated in parallel. The processor solves each chain, also in parallel.
- **Vote** (`common/voting.py`): answers are normalised first (`(b)`, `B.`, `Option B` → `B`; crossword grids →
  25 letters; other answers lower-cased, without punctuation or articles). The biggest group wins. A tie goes
  to the highest mean confidence, then to the earliest answer.
- `structure.sc_agreement` = the share of votes for the winner.

### ToT (`ToT/`; Yao et al., 2023)

Breadth-first search over partial solutions, built as a LangGraph loop:

```
propose  ──►  process  ──►  evaluate  ──►  select  ──(level < depth)──► propose
                                              └──(done)──► final_answer
```

| Step | Who | What |
|---|---|---|
| propose | `tot_proposer` | under every kept state, `PROPOSALS` different next steps (the paper's *propose prompt*) |
| process | **processor** | solves each new step, given the steps before it on its path |
| evaluate | `tot_evaluator` | values the path root → node: `sure` = 20, `likely` = 1, `impossible` = 0.001 (the paper's *value prompt*, asked once rather than 3 times) |
| select | pure function | keeps the `BREADTH` best states (ties: the one created first) |
| final_answer | **processor** | answers the original question from the best path |

Defaults (`ToT/utils/tot_configs.py`): **depth 2, 3 proposals, keep 2.** That gives 3 + 6 = 9 processed thoughts plus
1 final answer. This keeps ToT about the size of an AGoT graph (3 layers × 3 thoughts), so the two are compared
at a similar budget. (The paper uses breadth 5 and depth 3 on Game of 24.)

```
level 1:            root
              ┌──────┼──────┐
            D1N1   D1N2   D1N3          keep the best 2
level 2:   ┌──┼──┐       ┌──┼──┐
         D2N1 N2 N3    D2N4 N5 N6       keep the best 2  ──►  final answer from the best path
```

If the final processor run fails, the answer of the deepest solved thought on the best path is used instead.
This is reported in `errors`, so it counts as a fallback. With no solved thought, the question fails.

### AGoT (`AGoT/`; Pandey et al., 2025, arXiv 2502.05078)

AGoT grows a **directed acyclic graph** of thoughts layer by layer. A thought that is too complex for one step gets
its own **nested graph**. This follows Algorithm 1 of the paper:

```
generate_layer ──► process_layer ──(final thought answered)──► done
      ▲                 │
      └──(layer < l_max)┘──(layer limit)──► final_answer (Φ)
```

| Paper | Code | What |
|---|---|---|
| T_∅(q, n_max) | `thought_generation_service.generate_layer` (first layer, top graph) | up to n_max independent first thoughts + a strategy |
| T_0(q, G_parent, n_max) | same (first layer, nested graph) | break a complex thought into simpler steps, with the parent graph as background |
| T_e(q, G, n_max) | same (later layers) | new thoughts + their **edges** (`parents` = ids of existing thoughts) + an optional `is_final` flag |
| C(t, G) | `complexity_service.check_complexity` | simple, or complex (only while depth < d_max) |
| Eval(t, G) | `node_evaluation_service.evaluate_thought` → **processor** | answers a simple thought with the solved graph as context |
| AGoT(t, h, G) | `run_agot_graph(...)` (recursion) | a complex thought's answer is its nested graph's answer |
| Eval(t_final, G) | `answer_graph_question(..., final_thought)` → **processor** | a thought marked final ends the graph at once |
| Eval(Φ(G), G) | `final_answer_node` → **processor** | at the layer limit: answer the graph's question from all its thoughts |

Defaults (`AGoT/utils/agot_configs.py`) are the paper's: **d_max = 1, l_max = 3, n_max = 3.**

Implementation choices where the paper is silent:

- Generator output is **cleaned** (`clean_layer`): duplicate or empty thoughts are dropped, at most n_max are kept,
  and `parents` keep only ids that already exist. That keeps every edge pointing from an older layer to a newer
  one, so the graph is always acyclic. First-layer thoughts have no parents, and their `is_final` flag is
  ignored because there are no results yet.
- When a layer contains a final thought, only that thought is evaluated (the paper's early exit). Its
  siblings are counted in `discarded_thoughts`.
- Node ids show the nesting: `L2N1` is layer 2, node 1, and `L1N3.L2N1` is the same position inside the
  nested graph of `L1N3`.
- The complexity checker does not see the evidence text, which can be 40K characters. It does see the question
  and the graph.
- The thoughts of one layer are processed in parallel. The paper runs "asynchronously wherever possible".
- If answering a graph's question fails (Eval(t_final) or Eval(Φ(G))), the answer of one of its solved thoughts is
  used instead (`fallback_thought`), and this is reported in `errors`. With no solved thought, the error is raised:
  at the top level the question fails, and in a nested graph the complex thought is left without a result.

## Output shape

Every pipeline returns the AgenticCore shape plus four keys (`common/result.py`):

```python
from pipelines.ThoughtCore.AGoT.AGoT_pipeline import run_agot
from pipelines.ThoughtCore.common.processors import ProcessorSettings

result = run_agot(query, context, processor="goa", settings=ProcessorSettings(k=10, threshold=0.7))
result["final_answer"]["final_answer"]   # the scored answer
result["method"], result["scheme"], result["processor"]          # "agot-goa", "agot", "goa"
result["thoughts"]      # the trace: chain(s) / tree nodes / the graph with nested subgraphs
result["structure"]     # counts: thoughts, processor_runs, nested_graphs, edges, layers, early_final, ...
result["latency"], result["timings"], result["usage"], result["errors"]
```

`usage` covers every LLM call of the question (controllers and processors). Thoughts often run in parallel,
so tokens are reported per question, not per thought.

## Cost per question

| Scheme | Controller calls | Processor runs |
|---|---|---|
| IO | 0 | 1 |
| CoT | 1 | 1 |
| SC-CoT | 5 | 5 |
| ToT | 3 proposals + 9 evaluations = 12 | 9 + 1 = 10 |
| AGoT | ≤ 3 generator + ≤ 9 complexity checks (+ ≤ 3 generator per nested graph) | ≤ 9 + 1, plus ≤ 9 + 1 per nested graph |

LLM calls = controller calls + processor runs × calls per run. A run is up to 40 calls for GoA (k = 10), 21 for MoA
and 1 for the reasoning agent. In the first AgenticCore smoke run, one GoA run took about 72 s, MoA about 40 s and
the reasoning agent about 8 s per question. So a `tot-goa` or `agot-goa` question takes roughly 5–15 minutes
(steps inside a level run in parallel), while an `*-reasoning` question takes well under a minute. The
default ThoughtCore run covers **every question of every split (12,307)**. That is far more than a few days
of GPU time, so use `--limit N` for a fixed-size sample, and rely on the checkpoint to stop and resume.

## Running the experiment

```bash
python -m experiments.test_run_thoughtcore --limit 20
```

| Option | Effect |
|---|---|
| `--limit N` | N shuffled questions from each of the 6 datasets (default 0 = every question) |
| `--schemes io agot --processors reasoning` | run only some cells of the grid |
| `--k 3 --threshold 0.05` | GoA settings used for every thought (default k = 10, τ = 0.7, as in AgenticCore) |
| `--sc-chains`, `--tot-depth/--tot-proposals/--tot-breadth`, `--agot-max-depth/--agot-max-layers/--agot-max-nodes` | scheme sizes |
| `--order method-major` (default) | one method over every question of every dataset (GPQA first, then HotpotQA, …), then the next method |
| `--order block-major` | blocks of one question per dataset; every method runs over a block before the next block starts |
| `--resume latest` / `--resume <run dir>` | continue a stopped run, see [metrics.md](metrics.md#checkpointing) |
| `--model-label NAME`, `--mock-llm`, `--report-only`, `--save-traces`, `--show-warnings`, `--no-progress` | as in AgenticCore |

The default order is method-major, as in AgenticCore: io-goa answers all of GPQA, then all of HotpotQA, and so on,
before io-moa starts. A method's runs on one question are far apart, so vLLM's prefix cache does not carry one
method's context into another method's latency. Because of this order, a run stopped early has results for the first
methods only. Use `--order block-major` if you want a stopped run to be balanced over methods and datasets. For strict
latency comparisons, start vLLM with `--no-enable-prefix-caching`.

Output: `results/thoughtcore/<run>/` with the same files as AgenticCore, plus `figures/thoughtcore_heatmaps.png`
(scheme × processor: accuracy, latency, tokens, first-try success), `thoughtcore_accuracy_bars.png` and
`thoughtcore_by_dataset.png`. `summary.md` adds a *Thought structure* table. The paired tests compare AGoT
with every other scheme for each processor, and the processors with each other for each scheme.

## Single-question demos

```bash
python -m pipelines.ThoughtCore.IO.IO_pipeline "Which is larger, 2^10 or 10^3? In 'final_answer' give only the number." --processor reasoning
python -m pipelines.ThoughtCore.CoT.CoT_pipeline "..." --processor moa
python -m pipelines.ThoughtCore.SC_CoT.SC_CoT_pipeline "..." --processor reasoning --chains 3
python -m pipelines.ThoughtCore.ToT.ToT_pipeline "..." --processor goa --k 3 --depth 2
python -m pipelines.ThoughtCore.AGoT.AGoT_pipeline "..." --processor reasoning --context-file ctx.txt --save out.json
```

The ToT demo prints the tree with values and kept states. The AGoT demo prints the graph with edges, complex
and final flags, and nested graphs.

## Code layout

```
pipelines/ThoughtCore/
  common/      processors.py (the processor), controllers.py (controller agents), thought_prompts.py,
               voting.py, result.py (output shape + stage timer), cli.py (demo arguments)
  IO/          IO_pipeline.py
  CoT/         CoT_pipeline.py, services/{cot_generation_service, prompts}.py, utils/cot_configs.py
  SC_CoT/      SC_CoT_pipeline.py, utils/sc_cot_configs.py          (reuses the CoT services)
  ToT/         ToT_pipeline.py (LangGraph), services/{proposal, thought_processing, evaluation}_service.py,
               selection.py, prompts.py; states/tot_state.py; utils/tot_configs.py
  AGoT/        AGoT_pipeline.py (LangGraph + recursion), services/{thought_generation, complexity,
               node_evaluation}_service.py, prompts.py; states/agot_state.py; utils/agot_configs.py
pipelines/config/agent/main/   cot_generator, tot_proposer, tot_evaluator, agot_thought_generator, agot_complexity_checker
pipelines/config/schema/main/  one schema per controller (array sizes are tightened at runtime with maxItems)
```
