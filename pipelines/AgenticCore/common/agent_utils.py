"""
Helpers shared by GoA, MoA and the single reasoning agent.

    get_agent(path)               build (once) an LLMAgent from an agent YAML
    run_in_parallel(fn, items)    call fn(item) for every item at the same time
    answer_text / final_answer_text / format_response_for_peers
                                  read and show one agent's JSON answer to another agent
    context_block(context)        the "Context:" section of a prompt (empty when there is no context)

Every agent answers in the same JSON shape (pipelines/config/schema/hub/agent_response.schema.json):
    {"reasoning", "answer", "final_answer", "confidence"}
"""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Union

from pipelines.main.agent_init import LLMAgent, resolve_repo_path

MAX_PARALLEL_AGENTS = 16          # threads used to call agents at the same time (vLLM batches them on the GPU)
MAX_PEER_REASONING_CHARS = 1200   # a peer's reasoning is cut to this length before another agent reads it
MAX_PEER_ANSWER_CHARS = 600


# =========================================================
# LOADING AGENTS
# =========================================================
@lru_cache(maxsize=None)
def get_agent(config_path: Union[str, Path]) -> LLMAgent:
    """Build an agent from its YAML (path relative to the repository root) and cache it."""
    return LLMAgent(agent_config=str(resolve_repo_path(config_path)))


# =========================================================
# CALLING AGENTS IN PARALLEL
# =========================================================
def run_in_parallel(function: Callable[[Any], Any], items: Iterable[Any], max_workers: int = MAX_PARALLEL_AGENTS) -> dict[Any, Any]:
    """
    Call `function(item)` for every item at the same time and return {item: result}.

    If a call raises, its result is the exception object instead, so one failing agent never
    stops the others. The caller decides what to do with failures.
    """
    items = list(items)
    if not items:
        return {}

    def safe_call(item):
        try:
            return function(item)
        except Exception as error:      # noqa: BLE001 - reported to the caller, not hidden
            return error

    with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as pool:
        results = list(pool.map(safe_call, items))
    return dict(zip(items, results))


# =========================================================
# READING AND SHOWING ANSWERS
# =========================================================
def shorten(text: str, limit: int) -> str:
    """Collapse whitespace and cut long text at a word boundary."""
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."


def answer_text(response: dict) -> str:
    """The explanation of a response (falls back to the reasoning when "answer" is empty)."""
    return (str(response.get("answer") or "")).strip() or (str(response.get("reasoning") or "")).strip()


def final_answer_text(response: dict) -> str:
    """The short, scored answer of a response (falls back to "answer" when "final_answer" is empty)."""
    return str(response.get("final_answer") or "").strip() or str(response.get("answer") or "").strip()


def clamp_confidence(value: Any) -> float | None:
    try:
        return min(max(float(value), 0.0), 1.0)
    except (TypeError, ValueError):
        return None


def format_response_for_peers(response: dict) -> str:
    """
    Turn an agent's JSON answer into short text another agent can read.

    Peers see the (shortened) reasoning, so they can check HOW the answer was reached, plus
    the final answer and the confidence. This keeps prompts small enough for an 8B model.
    """
    lines = []
    reasoning = shorten(response.get("reasoning", ""), MAX_PEER_REASONING_CHARS)
    if reasoning:
        lines.append(f"Reasoning: {reasoning}")
    explanation = shorten(response.get("answer", ""), MAX_PEER_ANSWER_CHARS)
    if explanation:
        lines.append(f"Explanation: {explanation}")
    lines.append(f"Final answer: {final_answer_text(response)}")
    if response.get("confidence") is not None:
        lines.append(f"Confidence: {response['confidence']}")
    return "\n".join(lines)


def context_block(context: str) -> str:
    """The context section of a prompt, or nothing when the task has no context."""
    context = (context or "").strip()
    return f"Context:\n{context}\n\n" if context else ""
