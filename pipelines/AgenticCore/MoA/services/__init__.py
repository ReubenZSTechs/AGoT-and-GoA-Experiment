"""
The building blocks of Mixture-of-Agents:

    proposer_service.py      layer 1: independent answers; layers 2..L: refine using all previous answers
    aggregation_service.py   the aggregator synthesises the last layer into one final answer

    agent_pool.py            load the fixed proposers and the aggregator from configs/agents.yaml
    prompts.py               every user-prompt template in one place
"""
