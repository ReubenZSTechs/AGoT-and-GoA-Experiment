"""
A fake vLLM /metrics endpoint for tests: every time it is read, the counters grow as if
`REQUESTS_PER_SCRAPE` requests had finished (TTFT 0.2 s, 1 ms per output token, 50 output tokens each).
"""
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

REQUESTS_PER_SCRAPE = 4


class FakeMetrics:
    def __init__(self):
        self.requests = 0

    def text(self) -> str:
        self.requests += REQUESTS_PER_SCRAPE
        n = self.requests
        lines = ["# HELP vllm:time_to_first_token_seconds Histogram of time to first token in seconds.",
                 "# TYPE vllm:time_to_first_token_seconds histogram"]
        for engine in ("0", "1"):                           # two label sets: the parser must add them up
            half = n / 2
            lines += [
                f'vllm:time_to_first_token_seconds_bucket{{engine="{engine}",le="+Inf",model_name="llm"}} {half}',
                f'vllm:time_to_first_token_seconds_sum{{engine="{engine}",model_name="llm"}} {0.2 * half}',
                f'vllm:time_to_first_token_seconds_count{{engine="{engine}",model_name="llm"}} {half}',
                f'vllm:inter_token_latency_seconds_sum{{engine="{engine}",model_name="llm"}} {0.001 * 49 * half}',
                f'vllm:inter_token_latency_seconds_count{{engine="{engine}",model_name="llm"}} {49 * half}',
                f'vllm:e2e_request_latency_seconds_sum{{engine="{engine}",model_name="llm"}} {0.25 * half}',
                f'vllm:e2e_request_latency_seconds_count{{engine="{engine}",model_name="llm"}} {half}',
                f'vllm:generation_tokens_total{{engine="{engine}",model_name="llm"}} {50 * half}',
                f'vllm:prompt_tokens_total{{engine="{engine}",model_name="llm"}} {500 * half}',
                f'vllm:prefix_cache_queries_total{{engine="{engine}",model_name="llm"}} {500 * half}',
                f'vllm:prefix_cache_hits_total{{engine="{engine}",model_name="llm"}} {100 * half}',
            ]
        return "\n".join(lines) + "\n"


def start_fake_metrics_server() -> tuple[HTTPServer, str]:
    """Start the endpoint on a free local port; returns (server, url). Call server.shutdown() when done."""
    fake = FakeMetrics()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = fake.text().encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/metrics"
