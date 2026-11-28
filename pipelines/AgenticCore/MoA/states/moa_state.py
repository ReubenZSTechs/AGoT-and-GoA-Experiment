import operator
from typing import Annotated, Any, TypedDict

AgentResponse = dict[str, Any]     # shared schema: {"reasoning", "answer", "final_answer", "confidence"}


class MoAState(TypedDict, total=False):
    """
    The shared state of the Mixture-of-Agents graph.

    `layer_responses` grows by one entry per proposer layer ({role: response}), so at the end
    you can follow how every proposer's answer changed from layer to layer.
    """

    # ---- Input ----
    query: str                      # the question, including the task instruction for 'final_answer'
    context: str                    # evidence that comes with the question ("" when there is none); no retrieval
    proposers: list[str]            # fixed proposer roles
    layers: int                     # number of proposer layers (before the aggregator)

    # ---- Filled by proposer_layer (once per layer) ----
    layer: int                                                          # layers finished so far
    layer_responses: Annotated[list[dict[str, AgentResponse]], operator.add]

    # ---- Filled by aggregate ----
    final_answer: dict[str, Any]

    # ---- Errors ----
    errors: Annotated[list[str], operator.add]
