"""Local HTTP static + bridge server for running RPG Maker MV/MZ games in a web browser.

Serves the game's static files AND maps:
  POST   /_autorpg/state   -> writes <bridge_dir>/state.json atomically
  GET    /_autorpg/command -> returns <bridge_dir>/command.json (204 when empty)
  DELETE /_autorpg/command -> removes <bridge_dir>/command.json

This lets any browser-hosted RPG Maker MV/MZ game talk directly to the standard
RPGMakerBridgeAdapter / FileBridgeAdapter with zero CORS issues.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import threading
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

from adapters.rpgmaker_mvz.installer import detect_rpgmaker_layout


class RPGMakerWebBridgeHandler(SimpleHTTPRequestHandler):
    """Serves RPG Maker game files + /_autorpg/* JSON bridge endpoints."""

    def __init__(self, *args, directory: str, bridge_dir: Path, **kwargs) -> None:
        self.bridge_dir = bridge_dir
        self.state_path = bridge_dir / "state.json"
        self.state_tmp = bridge_dir / "state.tmp"
        self.command_path = bridge_dir / "command.json"
        super().__init__(*args, directory=directory, **kwargs)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        # Keep console clean while serving hundreds of game assets
        return

    def _send_json(self, status: int, payload: object) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_command_json(self) -> Optional[dict]:
        if not self.command_path.exists():
            return None
        try:
            data = json.loads(self.command_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/_autorpg/state":
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        length = int(self.headers.get("Content-Length", "0") or 0)
        body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            data = json.loads(body.decode("utf-8"))
        except Exception as err:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(err)})
            return

        self.bridge_dir.mkdir(parents=True, exist_ok=True)
        # Clear any stale command belonging to an earlier seq before publishing a new awaiting state
        if isinstance(data, dict) and data.get("awaiting_input"):
            new_seq = data.get("seq")
            existing_cmd = self._read_command_json()
            if existing_cmd is not None and existing_cmd.get("seq") != new_seq:
                try:
                    self.command_path.unlink(missing_ok=True)
                except OSError:
                    pass

        self.state_tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(self.state_tmp, self.state_path)
        self._send_json(HTTPStatus.OK, {"ok": True})

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/_autorpg/command":
            data = self._read_command_json()
            if data is None:
                self.send_response(HTTPStatus.NO_CONTENT)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            qs = parse_qs(parsed.query)
            if "seq" in qs:
                try:
                    expected_seq = int(qs["seq"][0])
                    if data.get("seq") is not None and int(data["seq"]) != expected_seq:
                        self.send_response(HTTPStatus.NO_CONTENT)
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        return
                except ValueError:
                    pass
            self._send_json(HTTPStatus.OK, data)
            return

        if parsed.path == "/_autorpg/health":
            self._send_json(HTTPStatus.OK, {"ok": True, "bridge_dir": str(self.bridge_dir)})
            return

        super().do_GET()

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/_autorpg/command":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        qs = parse_qs(parsed.query)
        should_delete = True
        if "seq" in qs:
            existing = self._read_command_json()
            if existing is not None and existing.get("seq") is not None:
                try:
                    should_delete = int(existing["seq"]) == int(qs["seq"][0])
                except ValueError:
                    should_delete = True
        if should_delete:
            try:
                self.command_path.unlink(missing_ok=True)
            except OSError:
                pass
        self._send_json(HTTPStatus.OK, {"ok": True})


def start_web_bridge_server(
    game_dir: str | Path,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> tuple[ThreadingHTTPServer, threading.Thread, Path]:
    """Start the RPG Maker web+bridge server in a daemon thread."""
    layout = detect_rpgmaker_layout(game_dir)
    bridge_dir = layout.default_bridge_dir
    bridge_dir.mkdir(parents=True, exist_ok=True)

    handler = functools.partial(
        RPGMakerWebBridgeHandler,
        directory=str(layout.content_root),
        bridge_dir=bridge_dir,
    )
    server = ThreadingHTTPServer((host, port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, bridge_dir


def cli(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Serve an RPG Maker MV/MZ game with AutoRPG HTTP bridge")
    parser.add_argument("game_dir", help="Path to the RPG Maker MV/MZ game directory")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    server, _thread, bridge_dir = start_web_bridge_server(args.game_dir, host=args.host, port=args.port)
    print(f"Serving RPG Maker game on http://{args.host}:{args.port}/ (bridge: {bridge_dir})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(cli())
