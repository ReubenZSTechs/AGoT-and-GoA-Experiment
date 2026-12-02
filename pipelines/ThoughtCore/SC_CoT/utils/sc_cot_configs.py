"""
Settings of Self-Consistent Chain-of-Thought (SC-CoT; Wang et al., 2023) in ThoughtCore.

SC-CoT samples several DIFFERENT chains of thought (a higher temperature makes them differ),
lets the processor solve the question once per chain, and takes a majority vote.
"""
N_CHAINS = 5                  # chains sampled per question (= processor runs per question)
SAMPLING_TEMPERATURE = 0.7    # the self-consistency paper samples at T = 0.5-0.7; CoT uses 0.3
