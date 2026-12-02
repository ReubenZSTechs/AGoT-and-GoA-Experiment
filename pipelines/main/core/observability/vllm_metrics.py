"""
Server-side metrics read from the vLLM server's Prometheus endpoint (`/metrics`).

Why: the LLM client does not stream, so it cannot see when the FIRST token arrives (TTFT). vLLM
measures that itself, for every request, and publishes running totals at `/metrics`:

    vllm:time_to_first_token_seconds_sum   12.3     <- total TTFT of all requests so far
    vllm:time_to_first_token_seconds_count 45       <- number of requests so far
    vllm:generation_tokens_total           9876     <- tokens generated so far

These numbers only ever go up. So if we read them just BEFORE and just AFTER one question
(snapshot -> run the question -> snapshot), the difference belongs to that question alone
(the experiments run one question at a time):

    mean TTFT of the question = (sum_after - sum_before) / (count_after - count_before)

Usage:
    before = snapshot()
    ... run one question ...
    server = delta(before, snapshot(), wall_seconds)   # None when the server could not be read

Metric names changed between vLLM versions, so every quantity lists the names it may have; the
first one present is used. Only the standard library is used (urllib + a small text parser).
"""
import logging
import os
import urllib.request
from time import perf_counter
from typing import Optional

logger = logging.getLogger(__name__)

SCRAPE_TIMEOUT_SECONDS = 3.0

# Histograms: we read their _sum and _count. Key = our short name, value = possible vLLM names.
HISTOGRAMS = {
    "ttft": ["vllm:time_to_first_token_seconds"],                      # time to first token
    "tpot": ["vllm:inter_token_latency_seconds",                       # time between two output tokens
             "vllm:time_per_output_token_seconds",
             "vllm:request_time_per_output_token_seconds"],
    "e2e": ["vllm:e2e_request_latency_seconds"],                       # whole request, server side
    "queue": ["vllm:request_queue_time_seconds"],                      # waiting before being scheduled
    "prefill": ["vllm:request_prefill_time_seconds"],                  # reading the prompt
    "decode": ["vllm:request_decode_time_seconds"],                    # generating the output
}

# Counters: a single number that only goes up.
COUNTERS = {
    "prompt_tokens": ["vllm:prompt_tokens_total"],
    "generation_tokens": ["vllm:generation_tokens_total"],
    "prefix_cache_queries": ["vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total"],
    "prefix_cache_hits": ["vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total"],
    "preemptions": ["vllm:num_preemptions_total"],
}

_disabled = False          # set by disable() for mock runs


# =========================================================
# WHERE THE METRICS LIVE
# =========================================================
def metrics_url() -> str:
    """$VLLM_METRICS_URL, or the LLM_URL without its "/v1" plus "/metrics" (http://localhost:15000/metrics)."""
    explicit = os.getenv("VLLM_METRICS_URL")
    if explicit:
        return explicit
    base = os.getenv("LLM_URL", "http://localhost:15000/v1").rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    return base + "/metrics"


def disable() -> None:
    """Stop scraping (used by --mock-llm: there is no server)."""
    global _disabled
    _disabled = True


# =========================================================
# PARSING THE PROMETHEUS TEXT FORMAT
# =========================================================
def parse_prometheus(text: str) -> dict[str, float]:
    """
    Turn the Prometheus text format into {metric_name: value}, ADDING UP all label sets.

        vllm:generation_tokens_total{engine="0",model_name="llm"} 120.0
        vllm:generation_tokens_total{engine="1",model_name="llm"} 30.0     ->  {"vllm:generation_tokens_total": 150.0}

    Comment lines (# HELP, # TYPE) and histogram buckets (..._bucket) are skipped.
    """
    totals: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "{" in line:                                   # name{labels} value
            name = line[: line.index("{")]
            rest = line[line.rindex("}") + 1:]
        else:                                             # name value
            name, _, rest = line.partition(" ")
        if name.endswith("_bucket"):
            continue
        parts = rest.split()
        if not parts:
            continue
        try:
            value = float(parts[0])
        except ValueError:
            continue
        if value != value:                                # NaN
            continue
        totals[name] = totals.get(name, 0.0) + value
    return totals


def first_present(values: dict[str, float], names: list[str], suffix: str = "") -> Optional[float]:
    for name in names:
        if name + suffix in values:
            return values[name + suffix]
    return None


# =========================================================
# SNAPSHOT AND DELTA
# =========================================================
def snapshot() -> Optional[dict]:
    """Read /metrics once. Returns {"time", "histograms": {key: (sum, count)}, "counters": {key: value}} or None."""
    if _disabled:
        return None
    try:
        with urllib.request.urlopen(metrics_url(), timeout=SCRAPE_TIMEOUT_SECONDS) as response:
            values = parse_prometheus(response.read().decode("utf-8", errors="replace"))
    except Exception as error:                            # server down, endpoint off, ...: the run goes on
        logger.debug("could not read vLLM metrics at %s: %s", metrics_url(), error)
        return None

    histograms = {}
    for key, names in HISTOGRAMS.items():
        total, count = first_present(values, names, "_sum"), first_present(values, names, "_count")
        if total is not None and count is not None:
            histograms[key] = (total, count)
    counters = {key: first_present(values, names) for key, names in COUNTERS.items()}
    return {"time": perf_counter(), "histograms": histograms, "counters": {k: v for k, v in counters.items() if v is not None}}


def _mean_between(before: dict, after: dict, key: str) -> Optional[float]:
    """Mean of one histogram over the requests made between two snapshots."""
    if key not in before["histograms"] or key not in after["histograms"]:
        return None
    sum_before, count_before = before["histograms"][key]
    sum_after, count_after = after["histograms"][key]
    requests = count_after - count_before
    return round((sum_after - sum_before) / requests, 5) if requests > 0 else None


def delta(before: Optional[dict], after: Optional[dict], wall_seconds: Optional[float] = None) -> Optional[dict]:
    """
    What the server did between two snapshots (= during one question).

    Returns, or None when either snapshot is missing:
        requests                       number of LLM requests the server finished
        ttft_mean_s, tpot_mean_s, e2e_mean_s, queue_mean_s, prefill_mean_s, decode_mean_s
                                       mean seconds per request (tpot: per output token)
        *_sum_s                        the raw sums, so a whole run can be averaged per REQUEST later
        prompt_tokens, generation_tokens
        generation_throughput_tok_s    generated tokens / wall-clock seconds of the question
        prompt_throughput_tok_s        prompt tokens / wall-clock seconds of the question
        prefix_cache_hit_rate          share of prompt tokens served from vLLM's prefix cache
    """
    if not before or not after:
        return None
    wall = wall_seconds if wall_seconds is not None else after["time"] - before["time"]

    def counter(key: str) -> Optional[float]:
        if key in before["counters"] and key in after["counters"]:
            return after["counters"][key] - before["counters"][key]
        return None

    result: dict = {}
    e2e = before["histograms"].get("e2e"), after["histograms"].get("e2e")
    result["requests"] = int(e2e[1][1] - e2e[0][1]) if all(e2e) else None
    for key in HISTOGRAMS:
        result[f"{key}_mean_s"] = _mean_between(before, after, key)
        if key in before["histograms"] and key in after["histograms"]:
            result[f"{key}_sum_s"] = round(after["histograms"][key][0] - before["histograms"][key][0], 5)
            result[f"{key}_count"] = after["histograms"][key][1] - before["histograms"][key][1]

    prompt_tokens, generation_tokens = counter("prompt_tokens"), counter("generation_tokens")
    result["prompt_tokens"] = prompt_tokens
    result["generation_tokens"] = generation_tokens
    result["generation_throughput_tok_s"] = round(generation_tokens / wall, 3) if generation_tokens is not None and wall > 0 else None
    result["prompt_throughput_tok_s"] = round(prompt_tokens / wall, 3) if prompt_tokens is not None and wall > 0 else None

    queries, hits = counter("prefix_cache_queries"), counter("prefix_cache_hits")
    result["prefix_cache_queries"] = queries
    result["prefix_cache_hits"] = hits
    result["prefix_cache_hit_rate"] = round(hits / queries, 4) if queries and hits is not None else None
    result["preemptions"] = counter("preemptions")
    return result
