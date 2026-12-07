from dotenv import load_dotenv
load_dotenv()

import os

from pathlib import Path
from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError
from typing import Optional, Union

from pipelines.main.utils.read_agent_config import read_config
from pipelines.main.utils.read_agent_schema import read_schema
from pipelines.main.core.decorators.log_llm_call import log_process_call, log_stream_call
from pipelines.main.core.exceptions.AgentExceptions import SchemaValidationError, AgentCallError, LLMOutputTruncatedError
from pipelines.main.core.observability.usage_tracker import record_event, record_retry, record_server_wait, record_usage

import httpx
import yaml
import logging
import json
import threading
import time

logger = logging.getLogger(__name__)

# Repository root: relative paths in agent YAML files (e.g. schema.path) are resolved against it,
# so the pipelines work no matter which directory they are started from.
REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_repo_path(path: Union[str, Path]) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


CONFIG = {
    "MODEL_BRIDGE": {
        'llm': {
            'URL': os.getenv("LLM_URL", "http://localhost:15000/v1"),
            'SERVED_MODEL_NAME': "llm"
        },

        'embedding': {
            'URL': os.getenv("EMBEDDING_URL", "http://localhost:15001/v1"),
            'SERVED_MODEL_NAME': "embedding"
        },
        
        'translate': {
            'URL': os.getenv("TRANSLATE_URL", "http://localhost:15003/v1"),
            'SERVED_MODEL_NAME': "translate"
        }
    },
    "DEFAULT_SETTINGS": {
        'TIMEOUT': 300,
        'MAX_RETRIES': 2,
        'MAX_TOKENS': 4096,
        'TEMPERATURE': 0.2,
        'TOP_P': 0.9,
        'MIN_P': 0.05,
        'FREQUENCY_PENALTY': 0.0,
        'PRESENCE_PENALTY': 0.0,
        'REPETITION_PENALTY': 1.05,  # mild: stops the 8B model looping inside long reasoning; 1.2 would distort grids and JSON
        'REPAIR_JSON_ATTEMPTS': 2,
        'REPAIR_TRUNCATION_ATTEMPTS': 2,
        'GUIDED_DECODING_BACKEND': "xgrammar"
    }
}

REQUIRED_AGENT_KEYS = ["model_type", "role"]

# Temporary server problems that are worth sending the same request again for.
# (APITimeoutError is a subclass of APIConnectionError, so time-outs are included.)
RETRYABLE_HTTP_ERRORS = (APIConnectionError, InternalServerError, RateLimitError)
HTTP_BACKOFF_SECONDS = 1.0      # wait 1s, 2s, 4s, ... between HTTP retries

# When the server cannot be reached at all (connection refused/reset), it is usually restarting
# (docker-compose restarts vLLM after a crash; loading the model takes a minute or more). Instead of
# using up the few HTTP retries in seconds, the agent waits until /v1/models answers again.
SERVER_WAIT_SECONDS = float(os.getenv("LLM_SERVER_WAIT_SECONDS", "900"))
SERVER_POLL_SECONDS = 10.0
_server_wait_lock = threading.Lock()        # one thread polls; the agents running in parallel queue behind it

# Context window: prompt tokens + max_tokens must fit in the server's max_model_len, or vLLM rejects
# the request (HTTP 400) before generating anything. max_tokens is lowered to fit (see fit_max_tokens).
CONTEXT_MARGIN_TOKENS = 64      # room for the chat template / special tokens
MIN_COMPLETION_TOKENS = 256     # below this the prompt alone fills the window: send it and let vLLM reject it
CHARS_PER_TOKEN_LOW = 2         # a pessimistic estimate; only when it says "tight" is the exact count asked for
_context_windows: dict[str, int] = {}       # max_model_len per server URL, read once


class LLMManager:
    def __init__(self):
        pass


    def read_config(self, agent_config: str) -> dict:
        return read_config(resolve_repo_path(agent_config))


    def read_schema(self, schema_file: str) -> dict:
        return read_schema(resolve_repo_path(schema_file))


class LLMAgent:
    def __init__(self, agent_config: str):
        self.manager = LLMManager()
        self._local_agent = threading.local()

        self.agent_config = self.manager.read_config(agent_config)

        if not self.agent_config:
            raise ValueError(f"Agent config returned empty content. Check for errors!")

        # Agent settings
        self.agent_id = self.agent_config.get("agent") or {}

        missing_agent_field = [field for field in REQUIRED_AGENT_KEYS if field not in self.agent_id]
        if missing_agent_field:
            raise KeyError(f"Agent ID missing keys {' '.join(missing_agent_field)}")

        self.agent_role = self.agent_id['role']
        self.agent_type = self.agent_id['model_type']


        # Prompt and Generation settings
        self.agent_system_prompt = self.agent_config.get("system_prompt")
        self.agent_generation_config = {**CONFIG['DEFAULT_SETTINGS'], **(self.agent_config.get("generation") or {})}


        # Schema settings
        schema_config = self.agent_config.get("schema") or {}
        self.schema_enabled = bool(schema_config.get("enabled", False))
        self.schema_repair_attempts = schema_config.get("repair_attempts", CONFIG['DEFAULT_SETTINGS']['REPAIR_JSON_ATTEMPTS'])
        self.agent_schema = None

        if self.schema_enabled:
            schema_path = schema_config.get("path")
            if not schema_path:
                raise KeyError(f"Agent with role {self.agent_role} has schema enabled but no 'schema.path'")

            self.agent_schema = self.manager.read_schema(schema_path)
            if not self.agent_schema:
                raise ValueError(f"Agent schema '{schema_path}' returned empty content. Check for errors!")


        # Model bridging to vLLM
        bridge = CONFIG['MODEL_BRIDGE'].get(self.agent_type)
        if not bridge:
            raise ValueError(f"No vLLM container bridge available for model type {self.agent_type} with role {self.agent_role}")

        self.agent_url = bridge['URL']
        self.agent_model = bridge['SERVED_MODEL_NAME']
        self.model_name = self.agent_model  # read by the logging decorators

        # HTTP retries are done by send_request() below, not silently inside the OpenAI client,
        # so that every retry is counted (usage["retries"]["http"]) for the first-try success metric.
        self.max_http_retries = int(self.agent_generation_config.get("max_retries", CONFIG['DEFAULT_SETTINGS']['MAX_RETRIES']))
        self.client = OpenAI(
            base_url=self.agent_url,
            api_key=os.getenv("VLLM_API_KEY", "not-needed"),
            timeout=self.agent_generation_config.get("timeout", CONFIG['DEFAULT_SETTINGS']['TIMEOUT']),
            max_retries=0
        )

        self.last_usage = None
        logger.info(f"Initiated agent with role {self.agent_role}")


    @property
    def last_usage(self):
        return getattr(self._local_agent, "usage", None)

    @property
    def last_finish_reason(self):
        return getattr(self._local_agent, "finish_reason", None)

    @last_usage.setter
    def last_usage(self, value):
        self._local_agent.usage = value

    @last_finish_reason.setter
    def last_finish_reason(self, value):
        self._local_agent.finish_reason = value

    @property
    def last_max_tokens(self):
        """max_tokens actually sent with the last request (lower than asked when the context window was full)."""
        return getattr(self._local_agent, "max_tokens", None)

    @last_max_tokens.setter
    def last_max_tokens(self, value):
        self._local_agent.max_tokens = value


    # ---------------------------------------------------------
    # Server availability
    # ---------------------------------------------------------
    def server_is_up(self) -> bool:
        try:
            self.client.with_options(timeout=5.0).models.list()
            return True
        except Exception:
            return False


    def wait_for_server(self) -> bool:
        """
        Block until the vLLM server answers again, at most SERVER_WAIT_SECONDS. Returns False if it never does.

        Only one thread polls at a time: the other agents of the same question queue on the lock and find
        the server up as soon as they get it. The wall-clock time spent waiting is recorded once
        (usage["server_wait_s"]), so the experiment runner can take it out of the question's latency.
        """
        with _server_wait_lock:
            if self.server_is_up():
                return True
            start = time.monotonic()
            logger.warning(f"vLLM server at {self.agent_url} is not reachable; waiting up to {SERVER_WAIT_SECONDS:.0f}s for it to come back")
            while time.monotonic() - start < SERVER_WAIT_SECONDS:
                time.sleep(SERVER_POLL_SECONDS)
                if self.server_is_up():
                    waited = time.monotonic() - start
                    record_server_wait(waited)
                    logger.warning(f"vLLM server at {self.agent_url} is back after {waited:.0f}s")
                    return True
            record_server_wait(time.monotonic() - start)
            logger.error(f"vLLM server at {self.agent_url} did not come back within {SERVER_WAIT_SECONDS:.0f}s")
            return False


    # ---------------------------------------------------------
    # Context window
    # ---------------------------------------------------------
    def context_window(self) -> Optional[int]:
        """max_model_len of the served model, read once per server from /v1/models (None if unknown)."""
        if self.agent_url not in _context_windows:
            try:
                models = self.client.models.list().data
                model = next((m for m in models if m.id == self.agent_model), models[0])
                window = getattr(model, "max_model_len", None)
            except Exception:
                return None                                  # not cached: asked again next time
            if not window:
                return None
            _context_windows[self.agent_url] = int(window)
        return _context_windows[self.agent_url]


    def count_prompt_tokens(self, messages: list[dict]) -> Optional[int]:
        """Exact prompt length from vLLM's /tokenize endpoint (it applies the chat template). None on any error."""
        base_url = self.agent_url.rstrip("/").removesuffix("/v1")
        api_key = os.getenv("VLLM_API_KEY")
        try:
            response = httpx.post(f"{base_url}/tokenize", json={"model": self.agent_model, "messages": messages},
                                  headers={"Authorization": f"Bearer {api_key}"} if api_key else None, timeout=10.0)
            response.raise_for_status()
            return int(response.json()["count"])
        except Exception:
            return None


    def fit_max_tokens(self, messages: list[dict], max_tokens: int) -> int:
        """
        Lower max_tokens so that prompt + max_tokens fits in the context window.

        A cheap, pessimistic estimate (2 characters per token) decides whether the request could be tight;
        only then is the exact prompt length asked from the server, so normal requests cost nothing extra.
        """
        window = self.context_window()
        if not window:
            return max_tokens
        estimate = sum(len(str(message.get("content") or "")) for message in messages) // CHARS_PER_TOKEN_LOW
        if estimate + max_tokens + CONTEXT_MARGIN_TOKENS <= window:
            return max_tokens
        prompt_tokens = self.count_prompt_tokens(messages) or estimate
        room = window - prompt_tokens - CONTEXT_MARGIN_TOKENS
        if room >= max_tokens:
            return max_tokens
        if room < MIN_COMPLETION_TOKENS:
            return max_tokens          # the prompt itself is too long: nothing to fix here, vLLM will reject it
        logger.warning(f"Agent with role {self.agent_role}: prompt is {prompt_tokens} tokens, so max_tokens is lowered "
                       f"from {max_tokens} to {room} to fit the {window}-token context window")
        return room


    def format_msg_payload(self, user_prompt: str, error_throwback_msg: dict=None) -> list[dict[str, str]]:
        agent_input = [
            {
                'role': 'system',
                'content': self.agent_system_prompt
            }
        ]

        if error_throwback_msg:
            agent_input.extend(error_throwback_msg)

        agent_input.append(            
            {
                'role': 'user',
                'content': user_prompt
            }
        )

        return agent_input


    def format_generation_payload(self, extra_args: dict=None) -> dict[str, Union[str, float, int]]:
        generation_payload = {
            'max_tokens': self.agent_generation_config.get('max_tokens', CONFIG['DEFAULT_SETTINGS']['MAX_TOKENS']),
            'temperature': self.agent_generation_config.get('temperature', CONFIG['DEFAULT_SETTINGS']['TEMPERATURE']),
            'top_p': self.agent_generation_config.get('top_p', CONFIG['DEFAULT_SETTINGS']['TOP_P']),
            'frequency_penalty': self.agent_generation_config.get("frequency_penalty", CONFIG['DEFAULT_SETTINGS']['FREQUENCY_PENALTY']),
            'presence_penalty': self.agent_generation_config.get("presence_penalty", CONFIG['DEFAULT_SETTINGS']['PRESENCE_PENALTY']),
            # vLLM-only sampling params: the OpenAI SDK rejects unknown kwargs, so they travel in extra_body.
            # (Structured output is sent through `response_format`; the decoding backend is a vLLM server flag.)
            'extra_body': {
                'min_p': self.agent_generation_config.get("min_p", CONFIG['DEFAULT_SETTINGS']['MIN_P']),
                'repetition_penalty': self.agent_generation_config.get("repetition_penalty", CONFIG['DEFAULT_SETTINGS']['REPETITION_PENALTY']),
            }
        }

        if extra_args:
            extra_args = dict(extra_args)
            generation_payload['extra_body'].update(extra_args.pop('extra_body', None) or {})
            generation_payload.update(extra_args)

        return generation_payload


    def format_response_format(self) -> dict[str, Union[str, dict]]:
        json_schema = {
            'name': self.agent_role
        }

        if self.agent_schema:
            json_schema['schema'] = self.agent_schema

        response_format = {
            'type': 'json_schema',
            'json_schema': {
                'name': self.agent_role,
                'schema': self.agent_schema,
                'strict': True
            }
        }
        return response_format


    def build_request_kwargs(self, msg_payload: dict, extra_args: dict, structured: bool = True) -> dict[str, Union[str, dict]]:
        request_input = {
            "model": self.agent_model,
            "messages": msg_payload,
        }

        if structured and self.agent_schema:
            response_input = self.format_response_format()
            request_input['response_format'] = response_input

        generation_input = self.format_generation_payload(extra_args)

        request_input.update(generation_input)

        return request_input


    def parse_output(self, raw_output) -> dict:
        cleaned = raw_output.strip()

        if cleaned.startswith('```'):
            cleaned = cleaned.split('```')[1]
            if cleaned.startswith('json'):
                cleaned = cleaned[4:]
            cleaned = cleaned.strip()

        return json.loads(cleaned)


    def send_request(self, request_kwargs: dict):
        """
        Send one request to the vLLM server. If the server has a temporary problem (connection error,
        time-out, 5xx, 429), wait and send it again, up to `max_retries` times. Every retry is
        recorded with record_retry(role, "http").

        When the server cannot be reached at all (not a time-out), it is probably restarting: wait for
        it to come back (wait_for_server) before the retry, instead of failing the question in seconds.
        """
        for attempt in range(self.max_http_retries + 1):
            try:
                return self.client.chat.completions.create(**request_kwargs)
            except RETRYABLE_HTTP_ERRORS as exep:
                if attempt >= self.max_http_retries:
                    raise
                server_unreachable = isinstance(exep, APIConnectionError) and not isinstance(exep, APITimeoutError)
                if server_unreachable and not self.wait_for_server():
                    raise
                wait = HTTP_BACKOFF_SECONDS * 2 ** attempt
                record_retry(self.agent_role, "http")
                logger.warning(f"Agent with role {self.agent_role}: server error ({type(exep).__name__}); retrying in {wait:.0f}s "
                               f"(retry {attempt + 1} of {self.max_http_retries})")
                time.sleep(wait)


    @log_process_call
    def request_completion(self, user_prompt: str, extra_args: Optional[dict]=None, error_throwback_msg: dict=None, structured: bool=True):
        """Send one chat completion request and return the full response object (e.g. to read logprobs)."""
        msg_payload = self.format_msg_payload(user_prompt, error_throwback_msg)
        request_kwargs = self.build_request_kwargs(msg_payload, extra_args, structured=structured)
        request_kwargs['max_tokens'] = self.fit_max_tokens(msg_payload, request_kwargs['max_tokens'])
        self.last_max_tokens = request_kwargs['max_tokens']

        try:
            response = self.send_request(request_kwargs)

        except Exception as exep:
            record_event(self.agent_role, "failed")
            error_msg = str(exep)

            if "context" in error_msg and ("length" in error_msg or "token" in error_msg):
                raise SchemaValidationError(f"Agent with role {self.agent_role} exceeded context window tokens (max_tokens = {request_kwargs.get('max_tokens')})") from exep

            raise AgentCallError(f"Agent with role {self.agent_role} failed to call LLM (timeout_limit: {self.agent_generation_config.get('timeout')}s). Error got type {type(exep).__name__}. Error details below\n\n{exep}")

        
        self.last_usage = response.usage
        self.last_finish_reason = response.choices[0].finish_reason
        record_usage(self.agent_role, response.usage)
        if self.last_finish_reason == "length":
            record_event(self.agent_role, "truncated")

        return response


    def call_llm(self, user_prompt: str, extra_args: Optional[dict]=None, error_throwback_msg: dict=None) -> str:
        response = self.request_completion(user_prompt, extra_args, error_throwback_msg)
        content = response.choices[0].message.content

        if self.last_finish_reason == 'length':
            logger.warning(f"Role '{self.agent_role}' hit max_tokens; output is truncated")

        return content


    def generate_llm_response(self, user_prompt: str, extra_args: Optional[dict]=None) -> dict:
        json_attempt = 0
        truncation_attempt = 0

        error_throwback_msg = None
        last_error = None
        token_budget = self.agent_generation_config.get("max_tokens", CONFIG['DEFAULT_SETTINGS']['MAX_TOKENS'])

        if not isinstance(token_budget, int):
            raise TypeError(f"Agent with role {self.agent_role} is not set to int type. Got {type(token_budget).__name__}")

        # Limits come from the agent YAML (see pipelines/config/agent/agent_template.yaml).
        json_attempt_limit = self.schema_repair_attempts
        truncation_limit = self.agent_generation_config.get("truncation_retry_limit", CONFIG['DEFAULT_SETTINGS']['REPAIR_TRUNCATION_ATTEMPTS'])
        token_ceiling = self.agent_generation_config.get("max_tokens_ceiling", token_budget * 4)

        while json_attempt <= json_attempt_limit:
            llm_output = self.call_llm(user_prompt, {**(extra_args or {}), 'max_tokens': token_budget}, error_throwback_msg)

            # Error: truncated output; insufficient max_tokens
            if self.last_finish_reason == "length":
                last_error = LLMOutputTruncatedError(f"Output is cut is {len(llm_output)} characters with max_tokens parameter set to {token_budget}", partial_output=llm_output)

                # No room left: more retries cannot help once the context window, not max_tokens, was the limit.
                window_full = self.last_max_tokens is not None and self.last_max_tokens < token_budget
                if truncation_attempt >= truncation_limit or token_budget >= token_ceiling or window_full:
                    break

                truncation_attempt += 1
                token_budget = min(int(token_budget * 1.6), token_ceiling)
                record_retry(self.agent_role, "truncation")
                error_throwback_msg = None
                logger.warning(f"Agent with role {self.agent_role} has truncated output. Attempting to repair with increased tokens.\nNew token budget={token_budget} ; Attempt {truncation_attempt}")

                continue

                
            # Error: JSON output failed to decode to json
            try:
                return self.parse_output(llm_output)

            except json.JSONDecodeError as exep:
                last_error = exep
                json_attempt += 1
                if json_attempt <= json_attempt_limit:
                    record_retry(self.agent_role, "json_repair")
                logger.warning(f"Agent with role {self.agent_role} returned unparseable JSON on attempt {json_attempt}. Detailed error:\n{exep}")

                error_throwback_msg = [
                    {
                        'role': 'assistant',
                        'content': llm_output
                    },
                    {
                        'role': 'user',
                        'content': f"Failed output parsing to json. Error details are {exep}. Return the parseable raw JSON object following the structure schema"
                    }
                ]

            except AgentCallError as exep:
                last_error = exep
                logger.warning(f"Agent with role {self.agent_role} failed to call LLM server. Detailed error:\n{exep}")


        if isinstance(last_error, LLMOutputTruncatedError):
            raise last_error

        if isinstance(last_error, AgentCallError):
            raise last_error

        raise SchemaValidationError(f"Agent with role {self.agent_role} failed to produce parseable JSON after {json_attempt + 1} attempts. Last error:\n{last_error}")


    @log_stream_call
    def generate_llm_answer(self, user_prompt: str, extra_args: Optional[dict]=None):
        msg_payload = self.format_msg_payload(user_prompt)
        request_kwargs = self.build_request_kwargs(msg_payload, extra_args, structured=False)

        request_kwargs['stream'] = True
        request_kwargs['stream_options'] = {'include_usage': True}

        stream = self.client.chat.completions.create(**request_kwargs)

        for chunk in stream:
            if chunk.usage:
                self.last_usage = chunk.usage

            if chunk.choices:
                delta = chunk.choices[0].delta.content
            else:
                delta = None

            if delta:
                yield delta