"""
Settings of Tree of Thoughts (ToT; Yao et al., 2023) in ThoughtCore.

ToT searches a TREE of partial solutions with breadth-first search (BFS):

    level 1:   root ──► PROPOSALS thoughts                      (3 thoughts)
    level 2:   the best BREADTH states ──► PROPOSALS thoughts each (2 x 3 = 6 thoughts)
    ...        up to DEPTH levels, then the processor answers from the best path (1 more run)

With the defaults: 3 + 6 = 9 processed thoughts + 1 final answer = 10 processor runs per question.
(The paper uses breadth 5 and depth 3 on Game of 24; this experiment keeps ToT about the size of
AGoT's graph, l_max x n_max = 9 thoughts, so the two are compared at a similar budget.)
"""
DEPTH = 2              # BFS levels (T in the paper)
PROPOSALS = 3          # new thoughts proposed per kept state (k)
BREADTH = 2            # states kept after each level (b)

# The paper's value prompt answers sure / likely / impossible, mapped to numbers and summed.
# We ask once per state (the paper samples 3 times) to keep the cost down.
VALUE_MAP = {"sure": 20.0, "likely": 1.0, "impossible": 0.001}
FALLBACK_VALUE_LABEL = "likely"      # used when the evaluator fails: neither rewarded nor punished

PROPOSER_AGENT = "tot_proposer"      # pipelines/config/agent/main/tot_proposer.yaml
EVALUATOR_AGENT = "tot_evaluator"    # pipelines/config/agent/main/tot_evaluator.yaml
