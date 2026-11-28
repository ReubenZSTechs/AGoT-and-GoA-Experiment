#!/usr/bin/env python3
"""
Download datasets of the following:

    GPQA, HotPotQA, MoreHopQA, HybridQA, Mini Crosswords, Game of 24

Two stages
----------
1. RAW        every original file, untouched, every split and config
              -> <out>/raw/<dataset>/...
2. NORMALISED one JSONL per split with one shared schema, built from the raw files
              -> <out>/<dataset>/<split>.jsonl

    {"id", "dataset", "question", "answer", "context", "meta"}

<out>/manifest.json records the source used, file sizes and row counts.

Usage
-----
    pip install -U datasets huggingface_hub pyarrow
    export HF_TOKEN=hf_xxx                # GPQA is gated: accept its terms on HF first
    python download_datasets.py                          # raw + normalise everything
    python download_datasets.py --datasets hybridqa gpqa
    python download_datasets.py --normalize eval         # normalise eval splits only (saves ~3 GB)
    python download_datasets.py --normalize none         # raw files only
    python download_datasets.py --sample 100 --seed 42   # also write 100-item subsets
    python download_datasets.py --force-fallback         # skip Hugging Face
"""

from __future__ import annotations

import argparse
import ast
import csv
import functools
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Iterable, Iterator
from huggingface_hub import snapshot_download

# Sources
GPQA_HF = "Idavidrein/gpqa"                    # gated
GPQA_ZIP = "https://raw.githubusercontent.com/idavidrein/gpqa/main/dataset.zip"
GPQA_ZIP_PASSWORD = b"deserted-untie-orchid"
GPQA_QUESTION_FILES = ["gpqa_diamond", "gpqa_main", "gpqa_extended"]

HOTPOT_HF = "hotpotqa/hotpot_qa"
HOTPOT_URL = "http://curtis.ml.cmu.edu/datasets/hotpot/"
HOTPOT_OFFICIAL = {
    "distractor_train": "hotpot_train_v1.1.json",
    "distractor_validation": "hotpot_dev_distractor_v1.json",
    "fullwiki_validation": "hotpot_dev_fullwiki_v1.json",
    "fullwiki_test": "hotpot_test_fullwiki_v1.json",   # no answers
}

MOREHOP_HF = "alabnii/morehopqa"
MOREHOP_FILES = {"verified": "data/with_human_verification.json",
                 "unverified": "data/without_human_verification.json"}

HYBRID_GH_Q = "https://raw.githubusercontent.com/wenhuchen/HybridQA/master/released_data/{}.json"
HYBRID_SPLITS = {"train": "train", "validation": "dev", "test": "test"}
HYBRID_HF = "wenhu/hybrid_qa"
HYBRID_TABLE_ZIP = "WikiTables-WithLinks-f4ed68e54e25c495f63d309de0b89c0f97b3c508.zip"
HYBRID_TABLE_GIT = "https://github.com/wenhuchen/WikiTables-WithLinks.git"
HYBRID_HF_PARQUET_REV = "refs/convert/parquet"

TOT_RAW = "https://raw.githubusercontent.com/princeton-nlp/tree-of-thought-llm/master/src/tot/data/"
GAME24_FILES = ["24/24.csv"]
CROSSWORD_FILES = ["crosswords/mini0505.json", "crosswords/mini0505_0_100_5.json"]

EVAL_SPLITS = {
    "gpqa": {"gpqa_diamond", "gpqa_main"},
    "hotpotqa": {"distractor_validation"},
    "morehopqa": {"verified"},
    "hybridqa": {"validation"},
    "crosswords": {"all", "tot_test"},
    "game24": {"all", "tot_test"},
}


# Helper function
def log(msg: str) -> None:
    print(msg, flush=True)


def http_download(url: str, dest: Path, timeout: int = 600) -> Path:
    """Stream a URL to disk (skips if the file already exists)."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "dataset-downloader/2.0"})

    with urllib.request.urlopen(req, timeout=timeout) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)

    tmp.rename(dest)
    log(f"    downloaded {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def hf_snapshot(repo: str, dest: Path, token=None, revision=None, allow=None) -> Path:
    snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(dest),
                      token=token, revision=revision, allow_patterns=allow)
    return dest


def dir_size(path: Path) -> tuple[int, int]:
    files = [p for p in path.rglob("*") if p.is_file() and ".cache" not in p.parts]
    return sum(p.stat().st_size for p in files), len(files)


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000:
            return f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} TB"


def maybe_literal(x):
    if isinstance(x, str) and x[:1] in "[{":
        try:
            return ast.literal_eval(x)
        except (ValueError, SyntaxError):
            return x
    return x


def try_sources(name: str, sources: list[tuple[str, Callable[[], None]]], force_fallback: bool) -> str:
    if force_fallback and len(sources) > 1:
        sources = sources[1:]
    errors = []
    for label, fn in sources:
        try:
            log(f"[{name}] raw: trying {label} ...")
            fn()
            log(f"[{name}] raw: OK via {label}")
            return label
        except Exception as e:  # noqa: BLE001
            log(f"[{name}] raw: {label} failed: {type(e).__name__}: {str(e)[:200]}")
            errors.append(f"{label}: {e}")
    raise RuntimeError(f"All raw sources failed for {name}:\n  " + "\n  ".join(errors))


def write_split(rows: Iterable[dict], path: Path, sample: int, seed: int) -> dict:
    """Stream rows to JSONL; reservoir-sample `sample` rows into <split>.sample<N>.jsonl."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng, reservoir, n = random.Random(seed), [], 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            line = json.dumps(r, ensure_ascii=False)
            f.write(line + "\n")
            if sample:
                if len(reservoir) < sample:
                    reservoir.append(line)
                else:
                    j = rng.randint(0, n)
                    if j < sample:
                        reservoir[j] = line
            n += 1
    info = {str(path): {"rows": n, "bytes": path.stat().st_size}}
    if sample and n > sample:
        sp = path.with_name(f"{path.stem}.sample{sample}.jsonl")
        sp.write_text("\n".join(reservoir) + "\n", encoding="utf-8")
        info[str(sp)] = {"rows": len(reservoir), "bytes": sp.stat().st_size}
    return info


def iter_parquet(path: Path, batch_size: int = 1000) -> Iterator[dict]:
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
        yield from batch.to_pylist()


# ----------------------------------------------------------------------------
# GPQA
# ----------------------------------------------------------------------------
def raw_gpqa(d: Path, args) -> str:
    def from_hf():
        hf_snapshot(GPQA_HF, d, token=args.hf_token, allow=["*.csv", "*.txt", "*.md"])

    def from_github():
        z = zipfile.ZipFile(http_download(GPQA_ZIP, d / "dataset.zip"))
        for info in z.infolist():
            name = Path(info.filename).name
            if name.endswith((".csv", ".txt")):
                (d / name).write_bytes(z.read(info, pwd=GPQA_ZIP_PASSWORD))

    return try_sources("gpqa", [("huggingface:" + GPQA_HF, from_hf),
                                ("github:idavidrein/gpqa dataset.zip", from_github)],
                       args.force_fallback)


def norm_gpqa(d: Path) -> dict[str, Iterable[dict]]:
    def rows(cfg: str):
        with (d / f"{cfg}.csv").open(encoding="utf-8") as f:
            for i, r in enumerate(csv.DictReader(f)):
                rid = r.get("Record ID") or f"{cfg}-{i}"
                correct = r["Correct Answer"].strip()
                choices = [correct] + [r[f"Incorrect Answer {k}"].strip() for k in (1, 2, 3)]
                random.Random(int(hashlib.md5(rid.encode()).hexdigest(), 16)).shuffle(choices)
                q = r["Question"].strip() + "\n\n" + "\n".join(
                    f"({l}) {c}" for l, c in zip("ABCD", choices))
                yield {"id": rid, "dataset": "gpqa", "question": q,
                       "answer": "ABCD"[choices.index(correct)], "context": None,
                       "meta": {"config": cfg, "choices": choices, "correct_text": correct,
                                "domain": r.get("High-level domain"),
                                "subdomain": r.get("Subdomain")}}
    return {cfg: rows(cfg) for cfg in GPQA_QUESTION_FILES if (d / f"{cfg}.csv").exists()}


# ----------------------------------------------------------------------------
# HotPotQA  (distractor: train/validation; fullwiki: train/validation/test)
# ----------------------------------------------------------------------------
def raw_hotpot(d: Path, args) -> str:
    def from_hf():
        hf_snapshot(HOTPOT_HF, d / "hf", allow=["*.parquet", "README.md"])

    def from_official():
        for fname in HOTPOT_OFFICIAL.values():
            http_download(HOTPOT_URL + fname, d / "official" / fname)

    return try_sources("hotpotqa", [("huggingface:" + HOTPOT_HF, from_hf),
                                    ("official:curtis.ml.cmu.edu", from_official)],
                       args.force_fallback)


def _hotpot_row(r: dict) -> dict:
    ctx, sf = maybe_literal(r["context"]), maybe_literal(r.get("supporting_facts"))
    if isinstance(ctx, dict):
        ctx = [{"title": t, "sentences": list(s)} for t, s in zip(ctx["title"], ctx["sentences"])]
    else:
        ctx = [{"title": t, "sentences": s} for t, s in ctx]
    if isinstance(sf, dict):
        sf = [[t, int(i)] for t, i in zip(sf["title"], sf["sent_id"])]
    return {"id": r.get("id") or r.get("_id"), "dataset": "hotpotqa",
            "question": r["question"], "answer": r.get("answer") or None, "context": ctx,
            "meta": {"type": r.get("type") or None, "level": r.get("level") or None,
                     "supporting_facts": sf or None}}


def norm_hotpot(d: Path) -> dict[str, Iterable[dict]]:
    out = {}
    if (d / "hf").exists():
        for cfg in ("distractor", "fullwiki"):
            for split in ("train", "validation", "test"):
                files = sorted((d / "hf" / cfg).glob(f"{split}-*.parquet"))
                if not files:
                    continue
                if cfg == "fullwiki" and split == "train":
                    continue  # byte-identical to distractor/train; kept in raw only
                out[f"{cfg}_{split}"] = (
                    _hotpot_row(r) for f in files for r in iter_parquet(f))
    else:
        for split, fname in HOTPOT_OFFICIAL.items():
            p = d / "official" / fname
            if p.exists():
                out[split] = (_hotpot_row(r) for r in json.loads(p.read_text(encoding="utf-8")))
    return out


# ----------------------------------------------------------------------------
# MoreHopQA  (the HF parquet has empty context paragraphs -> use the raw JSON)
# ----------------------------------------------------------------------------
def raw_morehop(d: Path, args) -> str:
    def from_hf():
        hf_snapshot(MOREHOP_HF, d)

    def from_url():
        base = f"https://huggingface.co/datasets/{MOREHOP_HF}/resolve/main/"
        for f in MOREHOP_FILES.values():
            http_download(base + f, d / f)

    return try_sources("morehopqa", [("huggingface:" + MOREHOP_HF, from_hf),
                                     ("https:huggingface.co/resolve", from_url)],
                       args.force_fallback)


def norm_morehop(d: Path) -> dict[str, Iterable[dict]]:
    def rows(subset: str, path: Path):
        for i, r in enumerate(json.loads(path.read_text(encoding="utf-8"))):
            ctx = [{"title": t, "paragraphs": p} for t, p in maybe_literal(r["context"])]
            yield {"id": r.get("_id", f"{subset}-{i}"), "dataset": "morehopqa",
                   "question": r["question"], "answer": r["answer"], "context": ctx,
                   "meta": {"answer_type": r.get("answer_type"),
                            "no_of_hops": r.get("no_of_hops"),
                            "reasoning_type": r.get("reasoning_type"),
                            "previous_question": r.get("previous_question"),
                            "previous_answer": r.get("previous_answer"),
                            "question_on_last_hop": r.get("ques_on_last_hop"),
                            "question_decomposition": maybe_literal(r.get("question_decomposition"))}}
    return {s: rows(s, d / f) for s, f in MOREHOP_FILES.items() if (d / f).exists()}


# ----------------------------------------------------------------------------
# HybridQA  (official: question JSONs + WikiTables-WithLinks tables/passages)
# ----------------------------------------------------------------------------
def raw_hybrid(d: Path, args) -> str:
    def questions():
        for name in HYBRID_SPLITS.values():
            http_download(HYBRID_GH_Q.format(name), d / "released_data" / f"{name}.json")

    def official_hf_tables():
        questions()
        from huggingface_hub import hf_hub_download
        hf_hub_download(HYBRID_HF, HYBRID_TABLE_ZIP, repo_type="dataset", local_dir=str(d))

    def official_git_tables():
        questions()
        dest = d / "WikiTables-WithLinks"
        if not dest.exists():
            subprocess.run(["git", "clone", "--depth", "1", HYBRID_TABLE_GIT, str(dest)], check=True)

    def hf_parquet():
        hf_snapshot(HYBRID_HF, d / "hf_parquet", revision=HYBRID_HF_PARQUET_REV, allow=["*.parquet"])

    return try_sources("hybridqa", [
        ("github questions + huggingface table zip", official_hf_tables),
        ("github questions + git clone WikiTables-WithLinks", official_git_tables),
        ("huggingface:" + HYBRID_HF + "@" + HYBRID_HF_PARQUET_REV + " (1.3 GB)", hf_parquet),
    ], args.force_fallback)


class _TableStore:
    """Reads tables_tok/<id>.json and request_tok/<id>.json from the zip or a cloned dir."""

    def __init__(self, d: Path):
        self.zip = zipfile.ZipFile(d / HYBRID_TABLE_ZIP) if (d / HYBRID_TABLE_ZIP).exists() else None
        self.dir = d / "WikiTables-WithLinks"
        if self.zip:
            self.prefix = self.zip.namelist()[0].split("/")[0] + "/"

    def _read(self, sub: str, tid: str):
        if self.zip:
            return json.loads(self.zip.read(f"{self.prefix}{sub}/{tid}.json"))
        return json.loads((self.dir / sub / f"{tid}.json").read_text(encoding="utf-8"))

    @functools.lru_cache(maxsize=4096)
    def get(self, tid: str) -> dict:
        t, p = self._read("tables_tok", tid), self._read("request_tok", tid)
        return {"title": t.get("title"), "url": t.get("url"),
                "section_title": t.get("section_title"), "section_text": t.get("section_text"),
                "intro": t.get("intro"), "header": [h[0] for h in t["header"]],
                "rows": [[c[0] for c in row] for row in t["data"]], "passages": p}


def _hybrid_table_from_parquet(t: dict) -> dict:
    header, cells = list(t["header"]), t["data"]
    w = len(header)
    passages = {u["url"]: u["summary"] for c in cells for u in c["urls"]}
    return {"title": t["title"], "url": t["url"], "section_title": t["section_title"],
            "section_text": t["section_text"], "intro": t["intro"], "header": header,
            "rows": [[c["value"] for c in cells[i:i + w]] for i in range(0, len(cells), w)],
            "passages": passages}


def norm_hybrid(d: Path) -> dict[str, Iterable[dict]]:
    out = {}
    if (d / "released_data").exists() and ((d / HYBRID_TABLE_ZIP).exists()
                                           or (d / "WikiTables-WithLinks").exists()):
        store = _TableStore(d)

        def rows(fname: str):
            for q in json.loads((d / "released_data" / f"{fname}.json").read_text(encoding="utf-8")):
                yield {"id": q["question_id"], "dataset": "hybridqa", "question": q["question"],
                       "answer": q.get("answer-text") or None, "context": store.get(q["table_id"]),
                       "meta": {"table_id": q["table_id"],
                                "answer_node": q.get("answer-node")}}
        for split, fname in HYBRID_SPLITS.items():
            out[split] = rows(fname)
    elif (d / "hf_parquet").exists():
        def rows_pq(split: str):
            for f in sorted((d / "hf_parquet" / "hybrid_qa" / split).glob("*.parquet")):
                for r in iter_parquet(f, batch_size=200):
                    yield {"id": r["question_id"], "dataset": "hybridqa", "question": r["question"],
                           "answer": r["answer_text"] or None,
                           "context": _hybrid_table_from_parquet(r["table"]),
                           "meta": {"table_id": r["table_id"]}}
        for split in HYBRID_SPLITS:
            out[split] = rows_pq(split)
    return out


# ----------------------------------------------------------------------------
# Tree-of-Thoughts tasks
# ----------------------------------------------------------------------------
def _raw_tot(name: str, files: list[str], d: Path, args) -> str:
    def from_github():
        for rel in files:
            http_download(TOT_RAW + rel, d / Path(rel).name)

    def from_pip():  # pip install tree-of-thoughts-llm
        from importlib import resources
        for rel in files:
            src = resources.files("tot") / "data" / rel
            d.mkdir(parents=True, exist_ok=True)
            (d / Path(rel).name).write_bytes(src.read_bytes())

    return try_sources(name, [("github:princeton-nlp/tree-of-thought-llm", from_github),
                              ("pip:tree-of-thoughts-llm", from_pip)], args.force_fallback)


def norm_game24(d: Path) -> dict[str, Iterable[dict]]:
    rows = []
    with (d / "24.csv").open(encoding="utf-8") as f:
        for idx, r in enumerate(csv.DictReader(f)):
            rows.append({"id": f"game24-{idx}", "dataset": "game24", "question": r["Puzzles"],
                         "answer": None, "context": None,   # many solutions -> use a checker
                         "meta": {"numbers": [int(x) for x in r["Puzzles"].split()],
                                  "rank": int(r["Rank"]), "human_solved_rate": r["Solved rate"],
                                  "tot_test": 900 <= idx < 1000}})
    return {"all": rows, "tot_test": [r for r in rows if r["meta"]["tot_test"]]}


def norm_crosswords(d: Path) -> dict[str, Iterable[dict]]:
    keys = [f"h{i}" for i in range(1, 6)] + [f"v{i}" for i in range(1, 6)]
    rows = []
    for idx, (clues, letters) in enumerate(json.loads((d / "mini0505.json").read_text(encoding="utf-8"))):
        clue_map = dict(zip(keys, clues))
        grid = ["".join(letters[i * 5:(i + 1) * 5]) for i in range(5)]
        cols = ["".join(grid[r][c] for r in range(5)) for c in range(5)]
        rows.append({"id": f"crosswords-{idx}", "dataset": "crosswords",
                     "question": "\n".join(f"{k}. {v}" for k, v in clue_map.items()),
                     "answer": grid, "context": {"clues": clue_map},
                     "meta": {"answer_words": dict(zip(keys, grid + cols)), "letters": letters,
                              "tot_test": idx < 100 and idx % 5 == 0}})
    return {"all": rows, "tot_test": [r for r in rows if r["meta"]["tot_test"]]}


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
DATASETS: dict[str, tuple[Callable, Callable]] = {
    "gpqa": (raw_gpqa, norm_gpqa),
    "hotpotqa": (raw_hotpot, norm_hotpot),
    "morehopqa": (raw_morehop, norm_morehop),
    "hybridqa": (raw_hybrid, norm_hybrid),
    "crosswords": (lambda d, a: _raw_tot("crosswords", CROSSWORD_FILES, d, a), norm_crosswords),
    "game24": (lambda d, a: _raw_tot("game24", GAME24_FILES, d, a), norm_game24),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["all"], choices=["all", *DATASETS])
    ap.add_argument("--out", default="data")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    ap.add_argument("--normalize", choices=["all", "eval", "none"], default="all",
                    help="which splits to convert to JSONL (default: all)")
    ap.add_argument("--sample", type=int, default=0, help="also write N-item random subsets")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force-fallback", action="store_true", help="skip the first (HF) source")
    args = ap.parse_args()

    names = list(DATASETS) if "all" in args.datasets else args.datasets
    out = Path(args.out)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    failed = []

    for name in names:
        raw_fn, norm_fn = DATASETS[name]
        raw_dir = out / "raw" / name
        raw_dir.mkdir(parents=True, exist_ok=True)
        try:
            source = raw_fn(raw_dir, args)
        except Exception as e:  # noqa: BLE001
            log(f"[{name}] FAILED: {e}")
            failed.append(name)
            continue
        size, nfiles = dir_size(raw_dir)
        entry = {"source": source, "raw_dir": str(raw_dir), "raw_bytes": size,
                 "raw_files": nfiles, "normalized": {}}
        log(f"[{name}] raw size: {human(size)} in {nfiles} files")

        if args.normalize != "none":
            for split, rows in norm_fn(raw_dir).items():
                if args.normalize == "eval" and split not in EVAL_SPLITS[name]:
                    continue
                info = write_split(rows, out / name / f"{split}.jsonl", args.sample, args.seed)
                entry["normalized"].update(info)
                for p, v in info.items():
                    log(f"[{name}] wrote {v['rows']:>7} rows  {human(v['bytes']):>9}  {p}")
        manifest[name] = entry
        manifest_path.write_text(json.dumps(manifest, indent=2))

    log("\n=== summary ===")
    log(f"{'dataset':<11} {'raw':>10} {'normalised':>11}  source")
    tot_raw = tot_norm = 0
    for n, m in manifest.items():
        norm_bytes = sum(v["bytes"] for v in m["normalized"].values())
        tot_raw, tot_norm = tot_raw + m["raw_bytes"], tot_norm + norm_bytes
        log(f"{n:<11} {human(m['raw_bytes']):>10} {human(norm_bytes):>11}  {m['source']}")
        for p, v in m["normalized"].items():
            log(f"{'':<11} {v['rows']:>10} rows  {p}")
    log(f"{'TOTAL':<11} {human(tot_raw):>10} {human(tot_norm):>11}")
    if failed:
        log(f"\nFailed: {failed}  (GPQA: accept the terms at "
            f"https://huggingface.co/datasets/{GPQA_HF} and set HF_TOKEN)")
        sys.exit(1)


if __name__ == "__main__":
    main()