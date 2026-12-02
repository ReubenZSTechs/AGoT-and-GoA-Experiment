"""
Self-Consistent Chain-of-Thought (SC-CoT; Wang et al., 2023) with an AgenticCore processor.

    1. sample_chains   the cot_generator agent writes N different chains (temperature 0.7), in parallel
    2. process_chains  the processor solves the question once PER chain (N processor runs, in parallel)
    3. vote            majority vote over the N final answers (ties: highest mean confidence)

          question ──► chain 1 ──► processor ──► answer 1 ─┐
                   ├─► chain 2 ──► processor ──► answer 2 ─┤
                   ├─►   ...                                ├──► majority vote ──► answer
                   └─► chain N ──► processor ──► answer N ─┘

It is CoT repeated N times plus a vote, so it costs about N times CoT (N = 5 by default).
A chain or processor run that fails is left out of the vote (reported in `errors`).

Demo (run from the repository root, with the vLLM server up):
    python -m pipelines.ThoughtCore.SC_CoT.SC_CoT_pipeline "Which is larger, 2^10 or 10^3?" --processor reasoning --chains 3
"""
from time import perf_counter
from typing import Callable, Optional

from pipelines.AgenticCore.common.agent_utils import run_in_parallel
from pipelines.ThoughtCore.common import cli
from pipelines.ThoughtCore.common.processors import ProcessorSettings, process
from pipelines.ThoughtCore.common.result import build_result, time_stage
from pipelines.ThoughtCore.common.thought_prompts import combine_context
from pipelines.ThoughtCore.common.voting import majority_vote
from pipelines.ThoughtCore.CoT.services.cot_generation_service import generate_chain
from pipelines.ThoughtCore.CoT.services.prompts import chain_block
from pipelines.ThoughtCore.SC_CoT.utils.sc_cot_configs import N_CHAINS, SAMPLING_TEMPERATURE
from pipelines.main.core.observability.usage_tracker import track_usage

SCHEME = "sc_cot"


def run_sc_cot(query: str, context: str = "", processor: str = "goa", settings: Optional[ProcessorSettings] = None,
               on_step: Optional[Callable[[str, dict, float], None]] = None, n_chains: int = N_CHAINS,
               temperature: float = SAMPLING_TEMPERATURE) -> dict:
    """Sample n_chains chains, process each one, vote. Returns the ThoughtCore output shape."""
    if n_chains < 1:
        raise ValueError(f"n_chains must be at least 1, got {n_chains}")
    query = query.strip()
    start, timings, errors = perf_counter(), {}, []
    chain_ids = list(range(1, n_chains + 1))

    with track_usage() as usage:
        # ---- 1. N chains of thought ----
        with time_stage(timings, "sample_chains"):
            sampled = run_in_parallel(lambda _: generate_chain(query, context, temperature), chain_ids)
        chains = {}
        for chain_id, chain in sampled.items():
            if isinstance(chain, Exception):
                errors.append(f"chain {chain_id} could not be generated and is left out: {chain}")
            else:
                chains[chain_id] = chain
        if on_step:
            on_step("sample_chains", chains, timings["sample_chains"])
        if not chains:
            raise RuntimeError("every chain of thought failed: " + "; ".join(errors))

        # ---- 2. the processor solves the question once per chain ----
        with time_stage(timings, "process_chains"):
            processed = run_in_parallel(
                lambda chain_id: process(processor, query, combine_context(context, chain_block(chains[chain_id])), settings),
                list(chains),
            )
        answers = {}
        for chain_id, answer in processed.items():
            if isinstance(answer, Exception):
                errors.append(f"the processor failed on chain {chain_id}, which is left out of the vote: {answer}")
            else:
                answers[chain_id] = answer
                errors += answer["errors"]
        if on_step:
            on_step("process_chains", answers, timings["process_chains"])
        if not answers:
            raise RuntimeError("the processor failed on every chain: " + "; ".join(errors))

        # ---- 3. majority vote ----
        with time_stage(timings, "vote"):
            winner, votes = majority_vote(list(answers.values()))

    return build_result(
        SCHEME, processor, query, winner,
        thoughts={"chains": [{"chain_id": chain_id, **chains[chain_id], "processed": answers.get(chain_id)}
                             for chain_id in chains],
                  "votes": votes},
        structure={"thoughts": len(chains), "processor_runs": len(chains), "chains_voted": len(answers),
                   "sc_agreement": votes["agreement"], "distinct_answers": votes["distinct_answers"]},
        timings=timings, latency=perf_counter() - start, usage=usage.as_dict(), errors=errors,
    )


if __name__ == "__main__":
    parser = cli.base_parser("Demo: Self-Consistent CoT + processor on one question")
    parser.add_argument("--chains", type=int, default=N_CHAINS, help="number of chains of thought")
    args = parser.parse_args()
    result = run_sc_cot(args.query, cli.read_context(args), args.processor, cli.settings_from_args(args),
                        on_step=cli.print_step, n_chains=args.chains)
    print("\nAnswer per chain:")
    for chain in result["thoughts"]["chains"]:
        print(f"  chain {chain['chain_id']}: draft {chain['draft_answer']!r} -> processed "
              f"{(chain['processed'] or {}).get('final_answer')!r}")
    print(f"Votes: {result['thoughts']['votes']['votes']}")
    cli.print_summary(result)
    cli.save_result(result, args.save)
