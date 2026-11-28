"""
Settings used by the Mixture-of-Agents pipeline (pipelines/AgenticCore/MoA).

Mixture-of-Agents (MoA) — Wang et al., 2024 (arXiv 2406.04692) — stacks LLM agents in layers:

    layer 1      n proposers answer independently
    layer 2..L   the same n proposers each read ALL answers of the previous layer and write an improved one
    aggregator   one Meta-LLM synthesises the last layer into the final answer

Unlike Graph-of-Agents there is no node sampling (the proposers are fixed), no scoring
between agents and no directed message passing: every agent sees every answer of the
previous layer. Every number and path lives here.
"""
from pathlib import Path

MOA_DIR = Path(__file__).resolve().parents[1]
AGENTS_FILE = MOA_DIR / "configs" / "agents.yaml"     # fixed proposers + aggregator + number of layers

DEFAULT_LAYERS = 2            # proposer layers before the aggregator (the paper's default is 3 layers incl. the aggregator)
MAX_LAYERS = 5
