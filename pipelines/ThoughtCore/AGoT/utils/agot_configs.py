"""
Settings of Adaptive Graph of Thoughts (AGoT; Pandey et al., 2025, arXiv 2502.05078) in ThoughtCore.

AGoT builds a directed acyclic graph of thoughts LAYER BY LAYER. A thought that is too complex
to answer in one step gets its own NESTED graph (recursion), up to a maximum depth.

The paper's hyperparameters (used in all its experiments):
    d_max = 1   maximum nesting depth (a top-level thought may get ONE nested graph; nested thoughts may not)
    l_max = 3   maximum layers per graph
    n_max = 3   maximum new thoughts per layer

So one graph has at most 3 x 3 = 9 thoughts; with nesting, at most 9 + 9 x 9 = 90 (rare in practice:
the complexity checker is told to prefer "simple").
"""
D_MAX = 1          # maximum nesting depth
L_MAX = 3          # maximum layers per graph
N_MAX = 3          # maximum new thoughts per layer

THOUGHT_GENERATOR_AGENT = "agot_thought_generator"     # T_∅ / T_0 / T_e   (pipelines/config/agent/main/)
COMPLEXITY_CHECKER_AGENT = "agot_complexity_checker"   # C
