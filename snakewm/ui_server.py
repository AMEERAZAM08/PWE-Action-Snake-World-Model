"""Local HTTP server for the Snake inference UI."""

from __future__ import annotations

import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from snakewm.config import Config, ROOT
from snakewm.infer import InferenceSession

UI_DIR = ROOT / "ui"


class UiState:
    def __init__(self, cfg: Config, model_name: str):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.session = InferenceSession(cfg, model_name=model_name)
        self.session.reset(seed=20_000)


def make_handler(state: UiState):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(UI_DIR), **kwargs)

        def log_message(self, format: str, *args) -> None:
            print("[ui]", format % args)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/status":
                with state.lock:
                    self._json(state.session.status())
                return
            if path == "/api/state":
                with state.lock:
                    session = state.session
                    if session.env is None:
                        payload = session.reset()
                    else:
                        payload = session.snapshot(session.env.frame(), session.env.grid())
                    self._json(payload)
                return
            if path == "/":
                self.path = "/index.html"
            return super().do_GET()

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(raw.decode("utf-8") or "{}")
            except json.JSONDecodeError:
                self._json({"error": "invalid JSON"}, status=400)
                return
            try:
                with state.lock:
                    payload = self._dispatch(path, body)
                self._json(payload)
            except Exception as exc:
                self._json({"error": str(exc)}, status=400)

        def _dispatch(self, path: str, body: dict):
            session = state.session
            if path == "/api/model":
                session.load_model(str(body.get("model", "pwe")))
                return session.reset(seed=body.get("seed", session.seed))
            if path == "/api/reset":
                return session.reset(seed=body.get("seed"))
            if path == "/api/step":
                return session.step(
                    policy=str(body.get("policy", "manual")),
                    action=body.get("action"),
                )
            if path == "/api/imagine":
                return session.open_loop(
                    horizon=int(body.get("horizon", 8)),
                    policy=str(body.get("policy", "random")),
                )
            raise ValueError(f"Unknown endpoint {path}")

        def _json(self, payload: dict, status: int = 200) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

    return Handler


def serve_ui(cfg: Config, host: str = "127.0.0.1", port: int = 8765, model: str = "pwe") -> None:
    UI_DIR.mkdir(parents=True, exist_ok=True)
    state = UiState(cfg, model)
    server = ThreadingHTTPServer((host, port), make_handler(state))
    print(f"Inference UI: http://{host}:{port}")
    print(f"config={cfg.name} model={model} device={state.session.device}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nUI stopped")
    finally:
        server.server_close()
