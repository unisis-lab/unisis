"""Local mock of robo-server-style SO101 joint ingest for Unisis self-tests.

Listens UDP (command stream from sim) and serves GET /state /health /events
using the same JSON envelope as the documented follower status service.
"""
from __future__ import annotations

import argparse
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from unisis.teleop.devices.so101_remote.protocol import (
    DEFAULT_CMD_UDP_PORT,
    DEFAULT_STALE_AFTER_S,
)


class JointStateHub:
    def __init__(self, *, stale_after_s: float = DEFAULT_STALE_AFTER_S) -> None:
        self.stale_after_s = float(stale_after_s)
        self._lock = threading.Lock()
        self._state: dict[str, Any] | None = None
        self._recv_mono: float | None = None

    def update(self, state: dict[str, Any]) -> None:
        with self._lock:
            self._state = state
            self._recv_mono = time.monotonic()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            state = self._state
            recv = self._recv_mono
        if state is None or recv is None:
            return {"status": "waiting", "age_seconds": None, "state": None}
        age = time.monotonic() - recv
        status = "live" if age <= self.stale_after_s else "stale"
        return {"status": status, "age_seconds": float(age), "state": state}


def _udp_loop(hub: JointStateHub, host: str, port: int, stop: threading.Event) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.settimeout(0.2)
    while not stop.is_set():
        try:
            raw, _ = sock.recvfrom(65535)
        except socket.timeout:
            continue
        except OSError:
            break
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and "joints" in payload:
            hub.update(payload)
        elif isinstance(payload, dict) and isinstance(payload.get("state"), dict):
            hub.update(payload["state"])
    sock.close()


def make_handler(hub: JointStateHub):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

        def _json(self, code: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/state", "/health"):
                self._json(200, hub.snapshot())
                return
            if path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                try:
                    while True:
                        snap = hub.snapshot()
                        chunk = (
                            f"event: state\ndata: {json.dumps(snap)}\n\n"
                        ).encode("utf-8")
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        time.sleep(1.0 / 30.0)
                except (BrokenPipeError, ConnectionResetError):
                    return
            self._json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path not in ("/command", "/action"):
                self._json(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._json(400, {"error": "bad_json"})
                return
            if isinstance(payload, dict) and "joints" in payload:
                hub.update(payload)
            elif isinstance(payload, dict) and isinstance(payload.get("state"), dict):
                hub.update(payload["state"])
            else:
                self._json(400, {"error": "expected_state_or_joints"})
                return
            self._json(200, {"ok": True, **hub.snapshot()})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mock SO101 command ingest + status HTTP (protocol self-test)"
    )
    parser.add_argument("--http-host", default="127.0.0.1")
    parser.add_argument("--http-port", type=int, default=9870)
    parser.add_argument("--udp-host", default="127.0.0.1")
    parser.add_argument("--udp-port", type=int, default=DEFAULT_CMD_UDP_PORT)
    parser.add_argument("--stale-after", type=float, default=DEFAULT_STALE_AFTER_S)
    args = parser.parse_args()

    hub = JointStateHub(stale_after_s=args.stale_after)
    stop = threading.Event()
    udp_thread = threading.Thread(
        target=_udp_loop,
        args=(hub, args.udp_host, args.udp_port, stop),
        daemon=True,
    )
    udp_thread.start()
    server = ThreadingHTTPServer((args.http_host, args.http_port), make_handler(hub))
    print(
        f"SO101 mock: UDP cmd {args.udp_host}:{args.udp_port} → "
        f"HTTP http://{args.http_host}:{args.http_port}/state",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.shutdown()


if __name__ == "__main__":
    main()
