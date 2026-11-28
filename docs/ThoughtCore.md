# ThoughtCore — IO, CoT, SC-CoT, ToT and AGoT (planned)

> **Status: not implemented yet.** `pipelines/ThoughtCore/*` and `experiments/test_run_thoughtcore.py`
> are placeholders. This page records the intended design so the AgenticCore work fits into it.

ThoughtCore answers the first research question: **does Adaptive Graph of Thoughts (AGoT) beat
IO, CoT, SC-CoT and ToT** on the same benchmarks?

| Method | Planned code | Idea |
|---|---|---|
| IO | `pipelines/ThoughtCore/IO/IO_pipeline.py` | Ask for the answer directly, with no reasoning. |
| CoT | `pipelines/ThoughtCore/CoT/CoT_pipeline.py` | "Think step by step", one sample. |
| SC-CoT | (CoT with sampling) | Self-consistency: sample several CoT answers and take a majority vote over `final_answer`. |
| ToT | `pipelines/ThoughtCore/ToT/ToT_pipeline.py` | Tree of Thoughts (Yao et al., 2023): propose, evaluate and search (BFS/DFS) over partial solutions. Game of 24 and Crosswords are its original benchmarks. |
| AGoT | `pipelines/ThoughtCore/AGoT/AGoT_pipeline.py` | Adaptive Graph of Thoughts (Pandey et al., 2025): a test-time graph of thoughts that recursively decomposes complex sub-problems into nested graphs (a DAG). |

## Where GoA comes in

The AGoT paper does not say how each thought (a node of the thought graph) is *processed* into an answer.
This project fills that gap with **Graph-of-Agents as the thought processor**: whenever AGoT needs a
node evaluated, it calls

```python
from pipelines.AgenticCore.GoA.GoA_pipeline import run_goa
result = run_goa(query=thought_prompt, context=parent_thoughts_and_evidence)
answer = result["final_answer"]["final_answer"]
```

`run_goa` already has the interface this needs: it takes a self-contained query plus a context string,
has no retrieval step, returns a short `final_answer` with a confidence, and reports latency, timings and
token usage. That is why AgenticCore (this sprint) comes before ThoughtCore. The AgenticCore experiment
also shows whether GoA is worth its cost compared with MoA and a single agent before it is built into AGoT.

## Shared evaluation

ThoughtCore will reuse `experiments/evaluation/` unchanged: the same datasets, task instructions,
scorers (Game of 24 validator, crossword grid scoring, EM/F1, GPQA letters), metrics and figures. Its
pipelines should return the same output shape as the AgenticCore ones (`final_answer`, `latency`,
`timings`, `usage`, `errors`) so the metrics code works as is.
