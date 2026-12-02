"""
Checkpointing: remember which questions are finished, so a stopped run continues where it stopped.

A run can take days. If the machine reboots, the vLLM server crashes or you press Ctrl-C, you do
not want to start again from question 1. The checkpoint is a small JSON-lines file:

    results/<core>/<run>/logs/checkpoint.jsonl

with ONE line per finished (method, question):

    {"method": "goa", "dataset": "gpqa", "id": "rec123", "status": "done",   "score": 1.0, "latency": 43.9, "timestamp": "..."}
    {"method": "moa", "dataset": "gpqa", "id": "rec123", "status": "failed", "score": 0.0, "latency": 2.1,  "timestamp": "..."}

    status "done"    the method answered (right or wrong) -> never run again
    status "failed"  the method crashed (e.g. the server was down) -> run again on --resume
                     (unless --keep-failed is given)

Order of writing, for every question:
    1. the full result line is appended to predictions/<method>.jsonl
    2. THEN the checkpoint line is appended, and flushed + fsync'ed to disk
So a line in the checkpoint always means the prediction is safely stored. If the program dies
between 1 and 2, the question simply runs again and the newer prediction replaces the older one
(see read_records in experiments/evaluation/runner.py, which keeps the LAST record per question).

JSON lines (not one big JSON file) means a crash can at most damage the last line, which is
skipped when the file is read back.
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

CHECKPOINT_FILE = "checkpoint.jsonl"

Key = tuple[str, str, str]          # (method, dataset, question id)


class Checkpoint:
    def __init__(self, run_dir: Path):
        self.path = Path(run_dir) / "logs" / CHECKPOINT_FILE
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.status: dict[Key, str] = {}           # latest status of every question seen so far
        self._load()

    # ---------------------------------------------------------
    # Reading
    # ---------------------------------------------------------
    def _load(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, "r", encoding="utf-8") as file:
            for line in file:
                try:
                    entry = json.loads(line)
                    self.status[(entry["method"], entry["dataset"], entry["id"])] = entry["status"]
                except (json.JSONDecodeError, KeyError):
                    continue                        # a torn last line after a crash: ignore it

    def completed(self) -> set[Key]:
        """Questions that never need to run again."""
        return {key for key, status in self.status.items() if status == "done"}

    def failed(self) -> set[Key]:
        """Questions whose method crashed last time."""
        return {key for key, status in self.status.items() if status == "failed"}

    def to_skip(self, retry_failed: bool = True) -> set[Key]:
        """What a resumed run skips: the completed questions, plus the failed ones when retry_failed is False."""
        return self.completed() if retry_failed else self.completed() | self.failed()

    # ---------------------------------------------------------
    # Writing
    # ---------------------------------------------------------
    def mark(self, record: dict) -> None:
        """Append one line for a finished question (call AFTER its prediction line is written)."""
        key = (record["method"], record["dataset"], record["id"])
        status = "failed" if record.get("failed") else "done"
        entry = {
            "method": key[0], "dataset": key[1], "id": key[2], "status": status,
            "score": (record.get("scores") or {}).get("score"),
            "latency": record.get("latency"),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with open(self.path, "a", encoding="utf-8") as file:
            file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            file.flush()
            os.fsync(file.fileno())                 # really on disk before we move to the next question
        self.status[key] = status

    def __len__(self) -> int:
        return len(self.status)
