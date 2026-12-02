"""
Settings of Chain-of-Thought (CoT; Wei et al., 2022) in ThoughtCore.

CoT here = a controller agent writes ONE step-by-step chain of thought, then the processor
(GoA / MoA / reasoning) solves the question with that chain in its context.
"""
COT_GENERATOR_AGENT = "cot_generator"     # pipelines/config/agent/main/cot_generator.yaml
COT_TEMPERATURE = None                    # None = the temperature in the agent YAML (0.3)
MAX_STEP_CHARS = 600                      # one step, as shown to the processor
