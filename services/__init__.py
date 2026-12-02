"""
Stand-alone services that work on FINISHED experiment runs (they never call the LLM).

    services/diagrams   compare runs and models: TTFT, throughput, latency, accuracy, reliability figures
                        python -m services.diagrams --runs results/agenticcore/<A> results/agenticcore/<B>
"""
