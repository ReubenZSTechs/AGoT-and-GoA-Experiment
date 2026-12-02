# Datasets

Six benchmarks cover the two research questions: multiple-choice science (GPQA), multi-hop reading
(HotpotQA, MoreHopQA), table + text reasoning (HybridQA) and search-heavy puzzles from the
Tree-of-Thoughts paper (Game of 24, Mini Crosswords).

## Getting the data

```bash
export HF_TOKEN=hf_xxx                                # GPQA is gated: accept its terms on Hugging Face first
python utils/download_datasets.py --normalize eval    # raw files + the evaluation splits (~0.5 GB)
python utils/download_datasets.py                     # everything, including training splits (~3 GB more)
python utils/download_datasets.py --datasets gpqa game24
```

Raw files land in `data/raw/<dataset>/`, normalised splits in `data/<dataset>/<split>.jsonl`, and
`data/manifest.json` records sources, sizes and row counts. `data/` is git-ignored except for the manifest.

> **GPQA must never be published.** Its authors ask that examples are not posted online, so GPQA files,
> and any results containing GPQA questions, are git-ignored (`results/` is ignored as a whole).

## Record format

Every normalised file has one JSON object per line:

```json
{"id": "...", "dataset": "hotpotqa", "question": "...", "answer": "...", "context": ..., "meta": {...}}
```

| Dataset | Split used by the experiment | Rows | `answer` | `context` | Useful `meta` |
|---|---|---|---|---|---|
| GPQA | `gpqa/gpqa_diamond.jsonl` | 198 | letter `A`–`D` (options are already in `question`) | `null` | `choices`, `correct_text`, `domain`, `subdomain` |
| HotpotQA | `hotpotqa/distractor_validation.jsonl` | 7,405 | short span / `yes` / `no` | 10 paragraphs `[{title, sentences}]` (2 gold + 8 distractors) | `type`, `level`, `supporting_facts` |
| MoreHopQA | `morehopqa/verified.jsonl` | 1,118 | short answer (often a number) | paragraphs `[{title, paragraphs}]` | `answer_type`, `no_of_hops`, `reasoning_type`, `question_decomposition` |
| HybridQA | `hybridqa/validation.jsonl` | 3,466 | short span | one Wikipedia table `{title, section_title, intro, header, rows, passages}` | `table_id` |
| Game of 24 | `game24/tot_test.jsonl` | 100 | `null` (any valid solution counts) | `null` | `numbers`, `rank`, `human_solved_rate` |
| Crosswords | `crosswords/tot_test.jsonl` | 20 | the 5 across words | `{clues}` | `answer_words` (h1–h5, v1–v5), `letters` (25) |

The ToT test splits (`tot_test`) are the ones used in the Tree-of-Thoughts paper (Game of 24 puzzles
901–1000, 20 crosswords), so results stay comparable to the ThoughtCore experiment.

## From record to (query, context, gold)

`experiments/evaluation/datasets.py` turns each record into an `Example(query, context, gold)`.

**Query** = the question + one task instruction that fixes the format of `final_answer`:

| Dataset | Instruction (summary) |
|---|---|
| GPQA | only the letter A, B, C or D |
| HotpotQA | the shortest exact answer; exactly `yes`/`no` for yes/no questions |
| MoreHopQA | the short answer after any extra reasoning/arithmetic; numbers as digits |
| HybridQA | find the row, then the linked passage; the shortest exact answer |
| Game of 24 | one expression using each number exactly once with + − × ÷ and parentheses, without `= 24` |
| Crosswords | the grid as 5 rows of 5 uppercase letters separated by spaces |

**Context** is the evidence that ships with the question. Nothing is retrieved:

- HotpotQA / MoreHopQA: each document as `[Title]` + its text, in dataset order.
- HybridQA: page and section header, intro, the table as `| cell | cell |` rows, then the linked passages
  as `[Name] text`. HybridQA contexts reach ~190K characters (median ~28K), more than the model's 32K-token
  window, so they are **capped deterministically**: table first (≤ 24K characters), then passages in
  dataset order, each cut to 700 characters, until the whole text reaches `--max-context-chars`
  (default 40K ≈ 10K tokens). The cut never looks at the question, so it is a size limit, not
  retrieval. A note says how many rows or passages were left out.
- GPQA, Game of 24, Crosswords: no context.

**Sampling.** Every split is **shuffled** with `random.Random(f"{dataset}:{seed}")` (seed 42 by default), and
`--limit N` keeps the first N questions of each of the selected datasets. `--limit 0` keeps every question.
When N is at least the split size, the whole split is used (Crosswords has 20). The same seed always gives
the same questions in the same order, for every method.

| Experiment | Default `--limit` | Questions |
|---|---|---|
| AgenticCore | 50 | 50 per dataset (20 crosswords) = 270 |
| ThoughtCore | 0 (everything) | 12,307 (GPQA 198, HotpotQA 7,405, MoreHopQA 1,118, HybridQA 3,466, Game of 24 100, Crosswords 20) |

The ids of the chosen questions are stored in the run's `config.json` (`sampled_ids`). `--resume` reloads
exactly those ids (`load_examples_by_ids`), so a resumed run never depends on how sampling works today.

## Scoring

`experiments/evaluation/scorers.py`; every item gets a primary `score` in [0, 1]:

| Dataset | Primary `score` | Also recorded |
|---|---|---|
| GPQA | letter exact match (the letter is parsed from e.g. `B`, `(B) ...`, `The answer is B`) | `parsed` |
| HotpotQA, MoreHopQA, HybridQA | exact match after SQuAD normalisation (lower case, no punctuation/articles, `1,000` → `1000`, number words → digits) | token `f1` (HotpotQA's yes/no rule), `em` |
| Game of 24 | 1 if the expression uses exactly the four given numbers once each and equals 24 (checked with exact fractions and a safe AST evaluator) | `parsed` |
| Crosswords | word accuracy over the 10 words (5 rows, 5 columns) of the predicted grid | `letter_acc`, `solved` (all 25 letters), `parsed` |

A method that crashes on a question gets 0 on every measure and the item is marked `failed`.
