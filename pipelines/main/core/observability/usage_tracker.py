"""
Token and call accounting for one pipeline run.

Every LLMAgent.request_completion() reports its `usage` here. A benchmark wraps one
question in `track_usage()` and reads the totals afterwards:

    with track_usage() as usage:
        result = run_goa(question)
    usage.as_dict()   # {"calls": 31, "prompt_tokens": ..., "completion_tokens": ..., "total_tokens": ..., "by_role": {...}}

The agents of one pipeline run in a ThreadPoolExecutor, so the tracker is a process-wide
object guarded by a lock (not a context variable, which worker threads would not inherit).
This means only ONE run should be tracked at a time, which is how the experiments run
(one question after another, so latency is not distorted by other questions).
"""
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class UsageTotals:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    by_role: dict = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(self, role: str, prompt_tokens: int, completion_tokens: int) -> None:
        self.calls += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        entry = self.by_role.setdefault(role, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
        entry["calls"] += 1
        entry["prompt_tokens"] += prompt_tokens
        entry["completion_tokens"] += completion_tokens

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "by_role": {role: dict(values) for role, values in self.by_role.items()},
        }


_lock = threading.Lock()
_active: list[UsageTotals] = []      # a stack, so nested track_usage() blocks both count


def record_usage(role: str, usage: Optional[Any]) -> None:
    """Called after every completion. Does nothing when no run is being tracked."""
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion = int(getattr(usage, "completion_tokens", 0) or 0)
    with _lock:
        for totals in _active:
            totals.add(role, prompt, completion)


@contextmanager
def track_usage():
    totals = UsageTotals()
    with _lock:
        _active.append(totals)
    try:
        yield totals
    finally:
        with _lock:
            _active.remove(totals)
