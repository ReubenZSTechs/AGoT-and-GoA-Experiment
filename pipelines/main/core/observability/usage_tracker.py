"""
Token and call accounting for one pipeline run.

Every LLMAgent.request_completion() reports its `usage` here. A benchmark wraps one
question in `track_usage()` and reads the totals afterwards:

    with track_usage() as usage:
        result = run_goa(question)
    usage.as_dict()   # {"calls": 31, "prompt_tokens": ..., "completion_tokens": ..., "total_tokens": ...,
                      #  "retries": {"json_repair": 0, "truncation": 1, "http": 0, "scoring": 0},
                      #  "truncated_calls": 1, "failed_calls": 0, "by_role": {...}}

Besides tokens, it counts every RETRY (an extra attempt made because something went wrong):

    json_repair   the model's JSON could not be parsed, so it was asked again   (LLMAgent.generate_llm_response)
    truncation    the output hit max_tokens, so it was asked again with more room (LLMAgent.generate_llm_response)
    http          the request to the vLLM server failed and was sent again       (LLMAgent.request_completion)
    scoring       a GoA scoring reply was cut off or broken and was asked again  (GoA edge_sampling_service)

and two events: `truncated_calls` (calls that stopped at max_tokens) and `failed_calls` (calls that raised).
These feed the "first-try success rate" metric (experiments/evaluation/metrics.py).

`server_wait_s` is the wall-clock time spent waiting for an unreachable vLLM server to come back
(LLMAgent.wait_for_server). It is not the method's own time, so the experiment runner subtracts it
from the question's latency.

The agents of one pipeline run in a ThreadPoolExecutor, so the tracker is a process-wide
object guarded by a lock (not a context variable, which worker threads would not inherit).
This means only ONE question should be tracked at a time, which is how the experiments run
(one question after another, so latency is not distorted by other questions).

Nested trackers are allowed (a ThoughtCore question tracks itself, and every GoA/MoA run inside it
tracks itself too); every call is added to every active tracker. When several processor runs of
one question run IN PARALLEL, each inner tracker also sees its siblings' calls, so only the
OUTERMOST tracker (the whole question) is exact. That is the one the experiments report.
"""
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Optional

RETRY_KINDS = ("json_repair", "truncation", "http", "scoring")


@dataclass(eq=False)       # eq=False: two trackers are only "equal" if they are the SAME object (see track_usage)
class UsageTotals:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    by_role: dict = field(default_factory=dict)
    retries: dict = field(default_factory=lambda: {kind: 0 for kind in RETRY_KINDS})
    truncated_calls: int = 0
    failed_calls: int = 0
    server_wait_s: float = 0.0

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

    def add_retry(self, kind: str) -> None:
        self.retries[kind] = self.retries.get(kind, 0) + 1

    def add_event(self, event: str) -> None:
        if event == "truncated":
            self.truncated_calls += 1
        elif event == "failed":
            self.failed_calls += 1

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "retries": dict(self.retries),
            "truncated_calls": self.truncated_calls,
            "failed_calls": self.failed_calls,
            "server_wait_s": round(self.server_wait_s, 3),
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


def record_retry(role: str, kind: str) -> None:
    """Called whenever an agent makes an extra attempt (kind is one of RETRY_KINDS)."""
    if kind not in RETRY_KINDS:
        raise ValueError(f"unknown retry kind {kind!r}; use one of {RETRY_KINDS}")
    with _lock:
        for totals in _active:
            totals.add_retry(kind)


def record_event(role: str, event: str) -> None:
    """Called for a call that was cut off ("truncated") or raised an error ("failed")."""
    with _lock:
        for totals in _active:
            totals.add_event(event)


def record_server_wait(seconds: float) -> None:
    """Called once per outage by the agent that waited for the server (the others waited in the same window)."""
    with _lock:
        for totals in _active:
            totals.server_wait_s += seconds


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
