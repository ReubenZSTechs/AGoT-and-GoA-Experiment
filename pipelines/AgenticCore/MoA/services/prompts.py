"""
User-prompt templates of Mixture-of-Agents.

Layer 1 is a plain answer prompt. Layers 2..L and the aggregator use the paper's
"Aggregate-and-Synthesize" prompt (Wang et al., 2024, Table 1), adapted so the agents keep
answering in the shared JSON schema. The query already contains the task instruction that
says what format `final_answer` must have. There is no retrieval: the context block is the
evidence that comes with the question, and is left out when there is none.
"""
from pipelines.AgenticCore.common.agent_utils import context_block

ANSWER_RULES = (
    "Output rules:\n"
    "- 'reasoning': your step-by-step working (facts used, every calculation).\n"
    "- 'answer': a short explanation for the reader (1-3 sentences).\n"
    "- 'final_answer': ONLY the final answer, in exactly the format the task asks for.\n"
    "- 'confidence': your probability (0.0 to 1.0) that 'final_answer' is correct."
)

AGGREGATE_AND_SYNTHESIZE = (
    "You have been provided with a set of responses from various agents to the latest user query. "
    "Your task is to synthesize these responses into a single, high-quality response. It is crucial to "
    "critically evaluate the information provided in these responses, recognizing that some of it may be "
    "biased or incorrect. Your response should not simply replicate the given answers but should offer a "
    "refined, accurate, and comprehensive reply to the instruction."
)


def format_previous_responses(responses: list[str]) -> str:
    return "\n\n".join(f"{number}. {response}" for number, response in enumerate(responses, start=1))


def proposer_prompt(query: str, context: str) -> str:
    """Layer 1: answer on your own."""
    return (
        f"{context_block(context)}"
        f"Question:\n{query}\n\n"
        "Answer the question from your specialist perspective.\n\n"
        f"{ANSWER_RULES}"
    )


def refine_prompt(query: str, context: str, previous_responses: list[str]) -> str:
    """Layers 2..L: a proposer reads every answer of the previous layer."""
    return (
        f"{context_block(context)}"
        f"Question:\n{query}\n\n"
        f"{AGGREGATE_AND_SYNTHESIZE}\n\n"
        f"Responses from the previous layer:\n{format_previous_responses(previous_responses)}\n\n"
        "Write your own improved answer from your specialist perspective.\n\n"
        f"{ANSWER_RULES}"
    )


def aggregate_prompt(query: str, context: str, previous_responses: list[str]) -> str:
    """Final layer: the aggregator synthesises the last proposer layer."""
    return (
        f"{context_block(context)}"
        f"Question:\n{query}\n\n"
        f"{AGGREGATE_AND_SYNTHESIZE}\n\n"
        f"Responses from the agents:\n{format_previous_responses(previous_responses)}\n\n"
        f"{ANSWER_RULES}"
    )
