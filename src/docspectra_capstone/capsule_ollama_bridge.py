"""Narrow HTTP bridge from an offline capsule to host-loopback Ollama.

The scientific capsule joins only a Docker internal network.  A local relay in
that capsule preserves the frozen ``127.0.0.1:11434`` policy, while a separate
mountless gateway is the sole member of both the internal and host-facing
Docker networks.  Both hops enforce the exact Ollama API surface used by the
harness.
"""

from __future__ import annotations

import argparse
import http.client
import ipaddress
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Sequence


MAX_BODY_BYTES = 4 * 1024 * 1024
ALLOWED_REQUESTS = {
    ("GET", "/api/version"),
    ("GET", "/api/tags"),
    ("POST", "/api/show"),
    ("POST", "/api/chat"),
}
ALLOWED_CLI_COMMANDS = {
    "probe-ollama-structured-output",
    "verify-ollama-identity",
    "run-workflow",
    "run-direct-exp1",
    "report-direct-exp1",
    "analyze-paired-contrasts",
    "synthesize-direct-exp1",
    # S050: the semantic editor calibration replay (editor calls through the relay).
    "replay-semantic-editor",
    # S056: the E-EXP7 candidate author (Gemma through the relay; S054 [F-D1]).
    "exp7-candidates",
    # S058b: the local review judges (judge B Gemma, the calibration-only qwen3) through the relay.
    "review-judge",
}


class BridgeError(RuntimeError):
    """Raised when the bridge contract cannot be enforced."""


def _resolve_private(host: str, port: int) -> tuple[str, ...]:
    """Resolve one fixed upstream name to non-global unicast addresses."""

    try:
        infos = socket.getaddrinfo(
            host, port, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP
        )
    except OSError as error:
        raise BridgeError(f"bridge upstream resolution failed: {host}: {error}") from error
    addresses: set[str] = set()
    for info in infos:
        raw = info[4][0].split("%", maxsplit=1)[0]
        try:
            address = ipaddress.ip_address(raw)
        except ValueError as error:
            raise BridgeError(f"bridge upstream is not an IP address: {raw}") from error
        if (
            address.is_unspecified
            or address.is_multicast
            or address.is_loopback
            or address.is_global
        ):
            raise BridgeError(f"bridge upstream address is prohibited: {address}")
        addresses.add(address.compressed)
    if not addresses:
        raise BridgeError("bridge upstream resolution returned no addresses")
    return tuple(sorted(addresses))


class _BridgeServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(
        self,
        bind: tuple[str, int],
        *,
        upstream_host: str,
        upstream_port: int,
        timeout_seconds: float,
    ) -> None:
        self.upstream_host = upstream_host
        self.upstream_port = upstream_port
        self.timeout_seconds = timeout_seconds
        super().__init__(bind, _BridgeHandler)


class _BridgeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "DocSpectraOllamaBridge/1"
    sys_version = ""

    @property
    def bridge(self) -> _BridgeServer:
        assert isinstance(self.server, _BridgeServer)
        return self.server

    def log_message(self, _format: str, *_args: object) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802 - stdlib handler contract
        self._forward("GET")

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler contract
        self._forward("POST")

    def do_PUT(self) -> None:  # noqa: N802 - stdlib handler contract
        self._reject(405, b"method not allowed")

    def do_DELETE(self) -> None:  # noqa: N802 - stdlib handler contract
        self._reject(405, b"method not allowed")

    def _reject(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _request_body(self, method: str) -> bytes | None:
        if self.headers.get("Transfer-Encoding") is not None:
            raise BridgeError("chunked request bodies are prohibited")
        raw_length = self.headers.get("Content-Length")
        if method == "GET":
            if raw_length not in {None, "0"}:
                raise BridgeError("GET request body is prohibited")
            return None
        if raw_length is None or not raw_length.isascii() or not raw_length.isdigit():
            raise BridgeError("POST requires a decimal Content-Length")
        length = int(raw_length)
        if length > MAX_BODY_BYTES:
            raise BridgeError("request body exceeds 4 MiB")
        return self.rfile.read(length)

    def _forward(self, method: str) -> None:
        if self.path != self.path.split("?", maxsplit=1)[0]:
            self._reject(403, b"query strings are prohibited")
            return
        if (method, self.path) not in ALLOWED_REQUESTS:
            self._reject(403, b"Ollama route is not allowlisted")
            return
        try:
            body = self._request_body(method)
            addresses = _resolve_private(
                self.bridge.upstream_host, self.bridge.upstream_port
            )
            last_error: Exception | None = None
            for address in addresses:
                connection = http.client.HTTPConnection(
                    address,
                    self.bridge.upstream_port,
                    timeout=self.bridge.timeout_seconds,
                )
                try:
                    connection.putrequest(
                        method, self.path, skip_host=True, skip_accept_encoding=True
                    )
                    connection.putheader(
                        "Host",
                        f"{self.bridge.upstream_host}:{self.bridge.upstream_port}",
                    )
                    connection.putheader("Accept", "application/json")
                    if body is not None:
                        connection.putheader("Content-Type", "application/json")
                        connection.putheader("Content-Length", str(len(body)))
                    connection.endheaders(body)
                    response = connection.getresponse()
                    response_body = response.read(MAX_BODY_BYTES + 1)
                    if len(response_body) > MAX_BODY_BYTES:
                        raise BridgeError("upstream response exceeds 4 MiB")
                    if 300 <= response.status < 400:
                        raise BridgeError("upstream redirects are prohibited")
                    self.send_response(response.status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(response_body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(response_body)
                    self.close_connection = True
                    return
                except (OSError, TimeoutError, http.client.HTTPException) as error:
                    last_error = error
                finally:
                    connection.close()
            raise BridgeError(f"bridge upstream connection failed: {last_error}")
        except BridgeError as error:
            self._reject(502, str(error).encode("utf-8"))


def _serve(
    *, bind_host: str, upstream_host: str, port: int, timeout_seconds: float
) -> None:
    with _BridgeServer(
        (bind_host, port),
        upstream_host=upstream_host,
        upstream_port=port,
        timeout_seconds=timeout_seconds,
    ) as server:
        server.serve_forever(poll_interval=0.1)


def _run_with_local_relay(cli_arguments: Sequence[str], timeout_seconds: float,
                          upstream_host: str = "ollama-gateway") -> int:
    if not cli_arguments or cli_arguments[0] not in ALLOWED_CLI_COMMANDS:
        raise BridgeError("capsule bridge CLI command is not allowlisted")
    server = _BridgeServer(
        ("127.0.0.1", 11434),
        upstream_host=upstream_host,
        upstream_port=11434,
        timeout_seconds=timeout_seconds,
    )
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1})
    thread.start()
    try:
        from docspectra_capstone.cli import main as cli_main

        return cli_main(list(cli_arguments))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    gateway = subparsers.add_parser("gateway")
    gateway.add_argument("--upstream-host", default="host.docker.internal")
    gateway.add_argument("--timeout-seconds", type=float, default=120.0)
    relay = subparsers.add_parser("run")
    relay.add_argument("--timeout-seconds", type=float, default=120.0)
    # The direct EXP-1 lane runs without the gateway container and relays
    # straight to the host alias; the default keeps the two-hop pilot topology.
    relay.add_argument("--upstream-host", default="ollama-gateway",
                       choices=("ollama-gateway", "host.docker.internal"))
    relay.add_argument("cli_arguments", nargs=argparse.REMAINDER)
    arguments = parser.parse_args(argv)
    if arguments.mode == "gateway":
        if arguments.upstream_host != "host.docker.internal":
            raise BridgeError("gateway upstream host is not the pinned host alias")
        _serve(
            bind_host="0.0.0.0",
            upstream_host=arguments.upstream_host,
            port=11434,
            timeout_seconds=arguments.timeout_seconds,
        )
        return 0
    cli_arguments = list(arguments.cli_arguments)
    if cli_arguments[:1] == ["--"]:
        cli_arguments = cli_arguments[1:]
    return _run_with_local_relay(cli_arguments, arguments.timeout_seconds,
                                 upstream_host=arguments.upstream_host)


if __name__ == "__main__":
    raise SystemExit(main())
