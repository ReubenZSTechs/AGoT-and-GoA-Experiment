"""
Settings used by the Graph-of-Agents pipeline (pipelines/AgenticCore/GoA).

Graph-of-Agents (GoA) — Yun et al., ICLR 2026 (arXiv 2604.17148) — answers a question
with a small *graph* of specialist LLM agents:

    node sampling  ->  initial responses  ->  edge sampling  ->  message passing  ->  graph pooling
    (pick k agents)    (each agent answers)   (agents score       (source -> target,   (combine into
                                               each other)         target -> source)    one answer)

Every tunable number and every config path lives here, so the services only describe *what*
they do. Paths are relative to the repository root (resolved by pipelines.main.agent_init).
"""
from pathlib import Path


# =========================================================
# PATHS
# =========================================================
GOA_DIR = Path(__file__).resolve().parents[1]

AGENT_CARDS_FILE = GOA_DIR / "configs" / "agents.yaml"                        # model cards of the hub agents
HUB_AGENTS_DIR = Path("pipelines/config/agent/hub")                           # one <role>.yaml per specialist agent
MAIN_AGENTS_DIR = Path("pipelines/config/agent/main")                         # node_sampler, graph_pooler, ...
NODE_SAMPLER_SCHEMA_FILE = Path("pipelines/config/schema/main/node_sampler.schema.json")
EDGE_SCORING_SCHEMA_FILE = Path("pipelines/config/schema/main/edge_scoring.schema.json")

NODE_SAMPLER_AGENT = "node_sampler"     # Meta-LLM that chooses the agents (step 1)
GRAPH_POOLER_AGENT = "graph_pooler"     # Meta-LLM that synthesises the final answer (mean pooling)


# =========================================================
# NODE SAMPLING
# =========================================================
DEFAULT_K = 10               # the paper uses k = 3 for its main results; this experiment uses 10
MAX_K = 45                   # = size of the agent pool in configs/agents.yaml
GENERALIST_ROLE = "general_reasoner"   # always-safe fallback agent


# =========================================================
# EDGE SAMPLING
# =========================================================
# Each agent scores the other agents' answers. The scores of one agent are normalised to
# sum to 1, and the relevance of agent j is the sum of the scores it received:
#       S_j = sum_i score(i -> j)          (so the average S_j is exactly 1)
# Agents with S_j below the threshold are removed from the graph (paper default: 0.05).
EDGE_THRESHOLD = 0.7
SCORING_MAX_TOKENS = 512     # a list of k-1 scores is tiny; a small budget stops a runaway reply quickly
SCORING_ATTEMPTS = 2         # try again once if the scores are cut off or are not valid JSON


# =========================================================
# MESSAGE PASSING
# =========================================================
# When an agent reads another agent's answer it is told how relevant that answer is.
# The label comes from the edge weight (0..1):
HIGH_RELEVANCE = 0.7         # weight > 0.7          -> "high relevance"
MODERATE_RELEVANCE = 0.4     # 0.4 < weight <= 0.7   -> "moderate relevance", otherwise "low relevance"


# =========================================================
# GRAPH POOLING
# =========================================================
POOLING_METHODS = ("mean", "max")
DEFAULT_POOLING = "mean"     # "mean": graph_pooler LLM synthesises all answers; "max": take the best agent's answer
