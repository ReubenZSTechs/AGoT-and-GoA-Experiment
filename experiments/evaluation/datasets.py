"""
Benchmark loading for the experiments.

Every normalised dataset file (built by utils/download_datasets.py) has one JSON record per line:

    {"id", "dataset", "question", "answer", "context", "meta"}

For each record we build an `Example`:

    query    the question + a task instruction saying exactly what to put in `final_answer`
    context  the evidence that comes WITH the question, as plain text ("" when there is none)
    gold     what the scorer compares against

There is no retrieval anywhere: HotpotQA / MoreHopQA / HybridQA ship their own paragraphs or
table, and we pass them on unchanged except for HybridQA, whose table + linked passages can
reach ~190K characters. That is more than the model's 32K-token window, so HybridQA context is
cut to a fixed size in a fixed order (table first, then passages in the order the dataset lists
them). The cut never looks at the question, so it is a size limit, not a retrieval step.
"""
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]

DATASET_FILES = {
    "gpqa": "data/gpqa/gpqa_diamond.jsonl",
    "hotpotqa": "data/hotpotqa/distractor_validation.jsonl",
    "morehopqa": "data/morehopqa/verified.jsonl",
    "hybridqa": "data/hybridqa/validation.jsonl",
    "game24": "data/game24/tot_test.jsonl",
    "crosswords": "data/crosswords/tot_test.jsonl",
}
ALL_DATASETS = list(DATASET_FILES)

# HybridQA size limits (characters; ~3.5-4 characters per token for this text)
MAX_CONTEXT_CHARS = 40_000       # whole context
MAX_TABLE_CHARS = 24_000         # the table part (rows beyond this are dropped, with a note)
MAX_PASSAGE_CHARS = 700          # each linked passage


TASK_INSTRUCTIONS = {
    "gpqa": "This is a multiple-choice question. In 'final_answer' give only the letter of the correct option: A, B, C or D.",
    "hotpotqa": ("Answer using the context. In 'final_answer' give only the shortest exact answer (a few words, "
                 "usually a name, date or short phrase from the context). For yes/no questions answer exactly 'yes' or 'no'."),
    "morehopqa": ("Answer using the context, then do any extra reasoning or arithmetic the question needs. In 'final_answer' "
                  "give only the short answer (a few words); write numbers as digits."),
    "hybridqa": ("The context is a Wikipedia table followed by passages linked from the table's cells. Find the right row, "
                 "then the right passage if needed. In 'final_answer' give only the shortest exact answer (a few words)."),
}


@dataclass
class Example:
    dataset: str
    id: str
    query: str
    context: str
    gold: Any
    meta: dict = field(default_factory=dict)


# =========================================================
# LOADING AND SAMPLING
# =========================================================
def dataset_path(name: str) -> Path:
    if name not in DATASET_FILES:
        raise KeyError(f"unknown dataset '{name}'; choose from {', '.join(DATASET_FILES)}")
    return REPO_ROOT / DATASET_FILES[name]


def sample_records(name: str, limit: int | None, seed: int, show_progress: bool = False) -> list[dict]:
    """
    A reproducible sample: `limit` records chosen with random.Random(seed), or the whole file
    when limit is None or at least the file size. Lines are parsed only when selected, so the
    large HybridQA/HotpotQA files stay cheap to sample.
    """
    with open(dataset_path(name), "r", encoding="utf-8") as file:
        lines = [line for line in file if line.strip()]
    if limit is None or limit >= len(lines):
        indices = range(len(lines))
    else:
        indices = sorted(random.Random(f"{name}:{seed}").sample(range(len(lines)), limit))
    return [json.loads(lines[index]) for index in tqdm(indices, desc=f"  parsing {name}", unit="record",
                                                         leave=False, disable=not show_progress)]


def load_examples(name: str, limit: int | None = 50, seed: int = 42, max_context_chars: int = MAX_CONTEXT_CHARS,
                  show_progress: bool = False) -> list[Example]:
    builder = BUILDERS[name]
    return [builder(record, max_context_chars) for record in sample_records(name, limit, seed, show_progress)]


# =========================================================
# CONTEXT FORMATTING
# =========================================================
def format_paragraphs(items: list[dict], text_key: str) -> str:
    """HotpotQA (sentences) / MoreHopQA (paragraphs): one titled block per document."""
    blocks = []
    for item in items or []:
        text = "".join(item.get(text_key) or []).strip()
        blocks.append(f"[{item.get('title', '')}]\n{text}")
    return "\n\n".join(blocks)


def cut(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."


def format_hybrid_table(context: dict, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """
    HybridQA: page/section header, intro, the table as pipe rows, then the linked passages.
    Deterministic size limit: table (up to MAX_TABLE_CHARS), then passages in dataset order,
    each cut to MAX_PASSAGE_CHARS, until the whole text reaches `max_chars`.
    """
    header_lines = [f"Page: {context.get('title', '')}"]
    if context.get("section_title"):
        header_lines.append(f"Section: {context['section_title']}")
    if context.get("section_text"):
        header_lines.append(cut(context["section_text"], 500))
    if context.get("intro"):
        header_lines.append(f"Intro: {cut(context['intro'], 1000)}")
    text = "\n".join(header_lines) + "\n\nTable:\n"

    table_lines = ["| " + " | ".join(context.get("header") or []) + " |"]
    rows = context.get("rows") or []
    used = len(table_lines[0])
    for number, row in enumerate(rows):
        line = "| " + " | ".join(str(cell) for cell in row) + " |"
        if used + len(line) > MAX_TABLE_CHARS:
            table_lines.append(f"(... {len(rows) - number} more rows not shown)")
            break
        table_lines.append(line)
        used += len(line) + 1
    text += "\n".join(table_lines)

    passages = context.get("passages") or {}
    if passages:
        text += "\n\nLinked passages:"
        for number, (link, passage) in enumerate(passages.items()):
            name = link.rsplit("/", 1)[-1].replace("_", " ")
            block = f"\n[{name}] {cut(passage, MAX_PASSAGE_CHARS)}"
            if len(text) + len(block) > max_chars:
                text += f"\n(... {len(passages) - number} more passages not shown)"
                break
            text += block
    return text[:max_chars]


# =========================================================
# ONE BUILDER PER DATASET
# =========================================================
def build_gpqa(record: dict, max_context_chars: int) -> Example:
    query = f"{record['question'].strip()}\n\n{TASK_INSTRUCTIONS['gpqa']}"
    return Example("gpqa", record["id"], query, "", record["answer"].strip().upper(), record.get("meta") or {})


def build_hotpotqa(record: dict, max_context_chars: int) -> Example:
    context = format_paragraphs(record.get("context"), "sentences")[:max_context_chars]
    return Example("hotpotqa", record["id"], f"{record['question'].strip()}\n\n{TASK_INSTRUCTIONS['hotpotqa']}",
                   context, record["answer"], record.get("meta") or {})


def build_morehopqa(record: dict, max_context_chars: int) -> Example:
    context = format_paragraphs(record.get("context"), "paragraphs")[:max_context_chars]
    return Example("morehopqa", record["id"], f"{record['question'].strip()}\n\n{TASK_INSTRUCTIONS['morehopqa']}",
                   context, record["answer"], record.get("meta") or {})


def build_hybridqa(record: dict, max_context_chars: int) -> Example:
    context = format_hybrid_table(record.get("context") or {}, max_context_chars)
    return Example("hybridqa", record["id"], f"{record['question'].strip()}\n\n{TASK_INSTRUCTIONS['hybridqa']}",
                   context, record["answer"], record.get("meta") or {})


def build_game24(record: dict, max_context_chars: int) -> Example:
    numbers = record["meta"]["numbers"]
    shown = " ".join(str(number) for number in numbers)
    query = (
        f"Game of 24. Use each of these four numbers exactly once: {shown}.\n"
        "Combine them with +, -, *, / and parentheses so that the result is exactly 24. "
        "Every number must be used exactly once, and no other numbers may be used.\n\n"
        "In 'final_answer' give only the arithmetic expression, for example (10 - 4) * (5 - 1), without '= 24'."
    )
    return Example("game24", record["id"], query, "", numbers, record.get("meta") or {})


def build_crosswords(record: dict, max_context_chars: int) -> Example:
    query = (
        "Solve this 5x5 mini crossword. h1-h5 are the clues for the across words in rows 1-5 (top to bottom); "
        "v1-v5 are the clues for the down words in columns 1-5 (left to right). Every answer is a 5-letter word, "
        "and the across and down words must agree letter by letter where they cross.\n\n"
        f"Clues:\n{record['question'].strip()}\n\n"
        "In 'final_answer' give only the completed grid: 5 rows of 5 uppercase letters, rows separated by single "
        "spaces, row 1 first (for example: ABCDE FGHIJ KLMNO PQRST UVWXY)."
    )
    letters = record["meta"]["letters"]
    return Example("crosswords", record["id"], query, "", "".join(letters).upper(), record.get("meta") or {})


BUILDERS = {
    "gpqa": build_gpqa,
    "hotpotqa": build_hotpotqa,
    "morehopqa": build_morehopqa,
    "hybridqa": build_hybridqa,
    "game24": build_game24,
    "crosswords": build_crosswords,
}
