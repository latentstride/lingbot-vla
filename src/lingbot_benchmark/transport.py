from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock, Thread

from .policies.base import Capabilities, EpisodeContext
from .protocol import MAX_MESSAGE, VERSION, Request, Response, pack, require, unpack

MSG_TYPE = "application/msgpack"


@contextmanager
def serve(adapter):
    """Expose one policy process on an ephemeral loopback port."""
    lock = Lock()
    caps = adapter.describe()
    episode = None
    last = None

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            self.request.settimeout(15)
            super().setup()

        def log_message(self, *args):
            pass

        def send_payload(self, payload, status=200, content_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)

        def send_json(self, data, status=200):
            self.send_payload(json.dumps(data).encode(), status)

        def do_GET(self):
            if self.path == "/healthz":
                self.send_json(dict(vars(caps), schema_version=VERSION, warm=True))
            else:
                self.send_json({"error": "not_found"}, 404)

        def do_POST(self):
            nonlocal episode, last
            request_id = None
            try:
                length = int(self.headers.get("Content-Length", "0"))
                require(0 < length <= MAX_MESSAGE, "Invalid request length")
                payload = self.rfile.read(length)
                require(len(payload) == length, "Incomplete body")
                with lock:
                    if self.path == "/v1/reset":
                        require(
                            self.headers.get("Content-Type") == "application/json",
                            "Expected JSON reset",
                        )
                        context = EpisodeContext(**json.loads(payload))
                        adapter.reset(context)
                        episode, last = context, None
                        self.send_json(
                            {"schema_version": VERSION, "episode_id": episode.episode_id}
                        )
                    elif self.path == "/v1/infer":
                        require(
                            self.headers.get("Content-Type") == MSG_TYPE, "Expected MessagePack"
                        )
                        request = unpack(payload, Request)
                        request_id = request.request_id
                        require(
                            episode is not None
                            and request.episode_id == episode.episode_id
                            and request.seed == episode.seed,
                            "Episode mismatch",
                        )
                        caps.validate_request(request)
                        if last is not None and request_id == last[0]:
                            require(payload == last[2], "Conflicting request replay")
                            encoded = last[3]
                        else:
                            require(last is None or request.request_seq > last[1], "Stale request")
                            response = adapter.predict(request)
                            response.validate_request(request)
                            caps.validate_response(response)
                            encoded = pack(response)
                            last = request_id, request.request_seq, payload, encoded
                        self.send_payload(encoded, content_type=MSG_TYPE)
                    else:
                        self.send_json({"error": "not_found"}, 404)
            except (ValueError, TypeError):
                self.close_connection = True
                self.send_json(
                    {
                        "schema_version": VERSION,
                        "request_id": request_id,
                        "error": {"code": "invalid_request", "retryable": False},
                    },
                    400,
                )
            except OSError:
                self.close_connection = True
            except Exception:
                self.close_connection = True
                self.log_error("Policy failed while processing request")
                self.send_json(
                    {
                        "schema_version": VERSION,
                        "request_id": request_id,
                        "error": {"code": "policy_failure", "retryable": False},
                    },
                    500,
                )

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        worker.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            worker.join()
            adapter.close()


class PolicyClient:
    def __init__(self, port, *, timeout=15, keep_alive=True):
        self.connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
        self.keep_alive = keep_alive

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.connection.close()

    def _call(self, method, path, data=None, content_type="application/json"):
        headers = {"Content-Type": content_type}
        if not self.keep_alive:
            headers["Connection"] = "close"
        self.connection.request(method, path, data, headers=headers)
        response = self.connection.getresponse()
        body = response.read(MAX_MESSAGE + 1)
        require(len(body) <= MAX_MESSAGE, "Response exceeds size limit")
        require(response.status == 200, f"Policy HTTP request failed ({response.status})")
        return body

    def describe(self):
        data = json.loads(self._call("GET", "/healthz"))
        require(data.pop("schema_version") == VERSION, "Unsupported server")
        require(data.pop("warm") is True, "Policy is not ready")
        return Capabilities(**data)

    def reset(self, context):
        reply = json.loads(self._call("POST", "/v1/reset", json.dumps(vars(context)).encode()))
        require(
            reply == {"schema_version": VERSION, "episode_id": context.episode_id},
            "Unexpected reset response",
        )

    def predict(self, request):
        payload = self._call("POST", "/v1/infer", pack(request), MSG_TYPE)
        response = unpack(payload, Response)
        response.validate_request(request)
        return response


class AsyncInference:
    """Single in-flight request whose result is polled from the control thread."""

    def __init__(self, client, clock):
        self.client = client
        self.clock = clock
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = None

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.pool.shutdown()

    def submit(self, request):
        require(self.pending is None, "An inference request is already pending")

        def predict():
            response = self.client.predict(request)
            return response, self.clock()

        self.pending = self.pool.submit(predict)

    def poll(self):
        if self.pending is None or not self.pending.done():
            return None
        return self.collect()

    def collect(self):
        """Join the current request at the simulated delivery tick."""
        require(self.pending is not None, "No inference request is pending")
        future, self.pending = self.pending, None
        return future.result()
