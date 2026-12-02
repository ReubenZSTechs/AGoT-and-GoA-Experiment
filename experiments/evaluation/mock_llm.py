"""
A fake LLM for dry runs (`--mock-llm`): no GPU server needed.

It replaces LLMAgent.request_completion with a function that returns schema-valid JSON built
from the request's response_format (or the agent's own schema), with token counts and a
short sleep, so every pipeline, the usage tracker, the metrics and the plots can be exercised
end to end. The answers are random, so the accuracies of a mock run mean nothing.
"""
import json
import random
import re
import time
from types import SimpleNamespace

from pipelines.main.agent_init import LLMAgent
from pipelines.main.core.observability.usage_tracker import record_usage

MOCK_SECONDS_PER_CALL = 0.02


def fake_value(schema: dict, name: str, prompt: str, rng: random.Random):
    kind = schema.get("type")
    if "enum" in schema:
        return rng.choice(schema["enum"])
    if kind == "object":
        properties = schema.get("properties", {})
        return {key: fake_value(sub, key, prompt, rng) for key, sub in properties.items()}
    if kind == "array":
        if name == "scores":                                  # edge scoring: one score per response id
            ids = re.findall(r"\bR\d+\b", prompt.split("response ids:")[-1]) or ["R1"]
            return [{"response_id": rid, "score": round(rng.random(), 2)} for rid in dict.fromkeys(ids)]
        if name == "parents":                                 # AGoT edges: pick from the node ids shown in the prompt
            ids = list(dict.fromkeys(re.findall(r"\b[\w.]*L\d+N\d+\b", prompt.split("Existing node ids:")[-1])))
            return rng.sample(ids, min(len(ids), rng.randint(0, 2))) if ids else []
        items = schema.get("items", {})
        count = schema.get("maxItems", 2)
        if "enum" in items:
            return rng.sample(items["enum"], min(count, len(items["enum"])))
        if name == "thoughts":                                # ToT proposals / AGoT layers: as many as allowed
            return [fake_value(items, "thought", prompt, rng) for _ in range(count)]
        return [fake_value(items, name, prompt, rng) for _ in range(min(count, 2))]
    if kind == "boolean":
        return rng.random() < 0.25                            # is_final / is_complex: mostly false
    if kind in ("number", "integer"):
        return round(rng.random(), 2)
    if name in ("final_answer", "draft_answer"):
        if "letter of the correct option" in prompt:
            return rng.choice("ABCD")
        if "Game of 24" in prompt:
            return rng.choice(["(10 - 4) * (5 - 1)", "4 * 6", "(8 - 2) * 4"])
        if "mini crossword" in prompt:
            return " ".join("".join(rng.choice("AEIOURSTLN") for _ in range(5)) for _ in range(5))
        return rng.choice(["yes", "no", "4", "Martha Coolidge"])
    return f"mock {name} {rng.randint(1, 999)}"


def fake_request_completion(self, user_prompt, extra_args=None, error_throwback_msg=None, structured=True):
    response_format = (extra_args or {}).get("response_format")
    schema = response_format["json_schema"]["schema"] if response_format else (self.agent_schema or {"type": "object"})
    rng = random.Random(f"{self.agent_role}:{user_prompt}")
    content = json.dumps(fake_value(schema, "", user_prompt, rng))
    time.sleep(MOCK_SECONDS_PER_CALL)

    usage = SimpleNamespace(prompt_tokens=len(user_prompt) // 4 + 200, completion_tokens=len(content) // 4,
                            total_tokens=len(user_prompt) // 4 + 200 + len(content) // 4)
    self.last_usage = usage
    self.last_finish_reason = "stop"
    record_usage(self.agent_role, usage)
    message = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=usage)


def install_mock_llm() -> None:
    LLMAgent.request_completion = fake_request_completion
