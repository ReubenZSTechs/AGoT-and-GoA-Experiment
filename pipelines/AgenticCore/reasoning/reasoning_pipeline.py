"""
Single reasoning agent — the one-agent baseline for Graph-of-Agents and Mixture-of-Agents.

One LLM call: the reasoning agent (pipelines/config/agent/main/reasoning_agent.yaml) thinks step
by step in its "reasoning" field and answers in the same JSON schema as every hub agent
(pipelines/config/schema/hub/agent_response.schema.json), with the same model and the same
sampling settings. So the only difference from GoA/MoA is that no other agents are involved.

There is NO retrieval: the caller passes the question and the evidence that comes with it.

Demo (run from the repository root, with the vLLM server up):
    python -m pipelines.AgenticCore.reasoning.reasoning_pipeline "Which is larger, 2^10 or 10^3?"
"""
import argparse
import json
from time import perf_counter

from pipelines.AgenticCore.common.agent_utils import answer_text, clamp_confidence, context_block, final_answer_text, get_agent
from pipelines.main.core.observability.usage_tracker import track_usage

REASONING_AGENT_CONFIG = "pipelines/config/agent/main/reasoning_agent.yaml"

ANSWER_RULES = (
    "Output rules:\n"
    "- 'reasoning': your step-by-step working (facts used, every calculation).\n"
    "- 'answer': a short explanation for the reader (1-3 sentences).\n"
    "- 'final_answer': ONLY the final answer, in exactly the format the task asks for.\n"
    "- 'confidence': your probability (0.0 to 1.0) that 'final_answer' is correct."
)


def reasoning_prompt(query: str, context: str) -> str:
    return (
        f"{context_block(context)}"
        f"Question:\n{query}\n\n"
        "Think step by step, then answer.\n\n"
        f"{ANSWER_RULES}"
    )


def run_reasoning(query: str, context: str = "") -> dict:
    """
    Answer one question with a single reasoning agent.

    Returns the same shape as run_goa / run_moa: method, query, final_answer, response,
    timings, latency, usage, errors. `final_answer["final_answer"]` is the short answer to score.
    """
    start_time = perf_counter()
    with track_usage() as usage:
        response = get_agent(REASONING_AGENT_CONFIG).generate_llm_response(reasoning_prompt(query.strip(), context))
    latency = round(perf_counter() - start_time, 3)

    return {
        "method": "reasoning",
        "query": query.strip(),
        "final_answer": {
            "method": "single_agent",
            "answer": answer_text(response),
            "final_answer": final_answer_text(response),
            "confidence": clamp_confidence(response.get("confidence")),
            "reasoning": response.get("reasoning", ""),
        },
        "response": response,
        "timings": {"reasoning": latency},
        "latency": latency,
        "usage": usage.as_dict(),
        "errors": [],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Demo: single reasoning agent on one question")
    parser.add_argument("query", help="the question (include any answer-format instruction)")
    parser.add_argument("--context-file", help="text file with the evidence that comes with the question")
    parser.add_argument("--save", help="also write the full result to this JSON file")
    args = parser.parse_args()

    context_text = open(args.context_file, encoding="utf-8").read() if args.context_file else ""
    result = run_reasoning(args.query, context_text)
    print(f"Reasoning   : {result['final_answer']['reasoning']}\n")
    print(f"Final answer: {result['final_answer']['final_answer']}")
    print(f"Confidence  : {result['final_answer']['confidence']}")
    print(f"Latency {result['latency']:.2f}s | completion tokens {result['usage']['completion_tokens']}")
    if args.save:
        with open(args.save, "w", encoding="utf-8") as output_file:
            json.dump(result, output_file, ensure_ascii=False, indent=2, default=str)
