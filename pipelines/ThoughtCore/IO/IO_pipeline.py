"""
IO (input -> output) — the no-thought baseline of ThoughtCore.

There is no thought scheme at all: the question goes straight to the processor.

    question + context  ->  processor (GoA / MoA / reasoning)  ->  answer

So "io-goa" is Graph-of-Agents on the plain question, "io-reasoning" is the single reasoning agent,
and so on. These are the same calls as the AgenticCore experiment (a useful sanity check: io-X
should score like AgenticCore's X on the same questions). Every other scheme adds thoughts on top of this.

Demo (run from the repository root, with the vLLM server up):
    python -m pipelines.ThoughtCore.IO.IO_pipeline "Which is larger, 2^10 or 10^3?" --processor reasoning
"""
from time import perf_counter
from typing import Callable, Optional

from pipelines.ThoughtCore.common import cli
from pipelines.ThoughtCore.common.processors import ProcessorSettings, process
from pipelines.ThoughtCore.common.result import build_result, time_stage
from pipelines.main.core.observability.usage_tracker import track_usage

SCHEME = "io"


def run_io(query: str, context: str = "", processor: str = "goa", settings: Optional[ProcessorSettings] = None,
           on_step: Optional[Callable[[str, dict, float], None]] = None) -> dict:
    """
    Answer the question with the processor directly. Returns the ThoughtCore output shape
    (see pipelines/ThoughtCore/common/result.py); `final_answer["final_answer"]` is scored.
    """
    start, timings = perf_counter(), {}
    with track_usage() as usage:
        with time_stage(timings, "process"):
            answer = process(processor, query.strip(), context, settings)
    if on_step:
        on_step("process", answer, timings["process"])

    return build_result(
        SCHEME, processor, query.strip(), answer,
        thoughts=[],
        structure={"thoughts": 0, "processor_runs": 1},
        timings=timings, latency=perf_counter() - start, usage=usage.as_dict(), errors=answer["errors"],
    )


if __name__ == "__main__":
    args = cli.base_parser("Demo: IO (no thoughts) on one question").parse_args()
    result = run_io(args.query, cli.read_context(args), args.processor, cli.settings_from_args(args), on_step=cli.print_step)
    cli.print_summary(result)
    cli.save_result(result, args.save)
