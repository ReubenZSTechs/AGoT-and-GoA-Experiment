"""
The numbers the diagram service compares, in one list.

Each entry: (key in metrics.json "overall" (dotted), title, unit formatter, higher_is_better, scale)
`scale` multiplies the stored value before it is shown (e.g. seconds -> milliseconds).
Add a line here and it appears in comparison.md and as a figure.
"""
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Metric:
    key: str
    title: str
    fmt: Callable[[float], str]
    higher_is_better: bool
    scale: float = 1.0
    file: str = ""

    @property
    def filename(self) -> str:
        return self.file or self.key.replace(".", "_") + ".png"


def seconds(value: float) -> str:
    return f"{value:.0f}s" if value >= 10 else f"{value:.1f}s" if value >= 1 else f"{value:.2f}s"


METRICS = [
    Metric("macro_accuracy", "Macro accuracy", lambda v: f"{v:.3f}", True, file="accuracy_by_model.png"),
    Metric("first_try_success_rate", "First-try success rate", lambda v: f"{v:.0%}", True, file="first_try_success_by_model.png"),
    Metric("success_rate", "Success rate", lambda v: f"{v:.0%}", True, file="success_by_model.png"),
    Metric("latency_mean_s", "Mean latency per question", seconds, False, file="latency_mean_by_model.png"),
    Metric("total_tokens_mean", "Tokens per question", lambda v: f"{v:,.0f}", False, file="tokens_by_model.png"),
    Metric("llm_calls_mean", "LLM calls per question", lambda v: f"{v:.1f}", False, file="calls_by_model.png"),
    Metric("server.ttft_mean_s", "Time to first token (TTFT)", seconds, False, file="ttft_by_model.png"),
    Metric("server.tpot_mean_s", "Time per output token (ms)", lambda v: f"{v:.1f}", False, scale=1000, file="tpot_by_model.png"),
    Metric("server.e2e_mean_s", "Server time per request", seconds, False, file="request_latency_by_model.png"),
    Metric("server.queue_mean_s", "Queue time per request", seconds, False, file="queue_by_model.png"),
    Metric("server.generation_throughput_tok_s", "Generation throughput (tokens/s)", lambda v: f"{v:,.0f}", True,
           file="throughput_by_model.png"),
    Metric("server.prompt_throughput_tok_s", "Prompt throughput (tokens/s)", lambda v: f"{v:,.0f}", True,
           file="prompt_throughput_by_model.png"),
    Metric("server.prefix_cache_hit_rate", "Prefix-cache hit rate", lambda v: f"{v:.0%}", True, file="prefix_cache_by_model.png"),
    Metric("calibration.ece", "Expected calibration error", lambda v: f"{v:.3f}", False, file="ece_by_model.png"),
]
