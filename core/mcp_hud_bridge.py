"""Atomic file-based bidirectional IPC bridge between MCP Agent and the Overlay HUD window.

Files inside `bridge_dir`:
  - `mcp_hud_state.json` (Agent -> HUD):
      Live status header, commentary/review message stream, active fork choice buttons.
  - `mcp_hud_inbox.json` (HUD -> Agent):
      User-typed directives, clicked fork selections, and pause/resume toggles.

Designed for zero external dependencies, atomic Windows-safe `os.replace()` writes,
and seamless interoperability whether the Agent runs inside `mcp_server.py` or a
direct Python helper.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    raw = json.dumps(payload, ensure_ascii=False, indent=2)
    tmp.write_text(raw, encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.03)


def _safe_read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    for attempt in range(4):
        try:
            text = path.read_text(encoding="utf-8")
            if not text.strip():
                return None
            data = json.loads(text)
            return data if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError):
            if attempt == 3:
                return None
            time.sleep(0.02)
    return None


class MCPHudBridge:
    """Bidirectional mailbox connecting an MCP Agent session and a standalone Overlay HUD."""

    MAX_FEED_MESSAGES = 60
    MAX_INBOX_HISTORY = 100

    def __init__(self, bridge_dir: str | Path) -> None:
        self.bridge_dir = Path(bridge_dir)
        self.state_path = self.bridge_dir / "mcp_hud_state.json"
        self.inbox_path = self.bridge_dir / "mcp_hud_inbox.json"

    def _load_state(self) -> Dict[str, Any]:
        data = _safe_read_json(self.state_path)
        if not data:
            return {
                "adapter": "rance10",
                "phase": "idle",
                "status_line": "待机中 · 等待 MCP Agent 指令",
                "fork_options": [],
                "next_msg_id": 1,
                "messages": [],
                "updated_at": time.time(),
            }
        data.setdefault("fork_options", [])
        data.setdefault("messages", [])
        data.setdefault("next_msg_id", len(data["messages"]) + 1)
        return data

    def _load_inbox(self) -> Dict[str, Any]:
        data = _safe_read_json(self.inbox_path)
        if not data:
            return {
                "paused": False,
                "next_id": 1,
                "last_read_id": 0,
                "messages": [],
                "updated_at": time.time(),
            }
        data.setdefault("paused", False)
        data.setdefault("messages", [])
        data.setdefault("next_id", len(data["messages"]) + 1)
        data.setdefault("last_read_id", 0)
        return data

    # ---- Agent -> HUD ----

    def update_status(
        self,
        *,
        adapter: Optional[str] = None,
        phase: Optional[str] = None,
        status_line: Optional[str] = None,
        fork_options: Optional[List[Dict[str, Any]]] = None,
        clear_fork: bool = False,
    ) -> Dict[str, Any]:
        """Update the HUD header status bar and optional clickable fork buttons."""
        st = self._load_state()
        if adapter is not None:
            st["adapter"] = str(adapter)
        if phase is not None:
            st["phase"] = str(phase)
        if status_line is not None:
            st["status_line"] = str(status_line)
        if clear_fork:
            st["fork_options"] = []
        elif fork_options is not None:
            cleaned: List[Dict[str, Any]] = []
            for idx, opt in enumerate(fork_options):
                if isinstance(opt, dict):
                    cleaned.append(
                        {
                            "index": int(opt.get("index", idx)),
                            "branch_type": int(opt.get("branch_type", idx)),
                            "label": str(opt.get("label") or opt.get("desc") or f"选项 {idx + 1}"),
                        }
                    )
            st["fork_options"] = cleaned
        st["updated_at"] = time.time()
        _atomic_write_json(self.state_path, st)
        return st

    def post_message(
        self,
        text: str,
        *,
        kind: str = "commentary",
        title: str = "",
        phase: Optional[str] = None,
        status_line: Optional[str] = None,
        fork_options: Optional[List[Dict[str, Any]]] = None,
        clear_fork: bool = False,
    ) -> Dict[str, Any]:
        """Push a commentary, review, alert, or fork message from the Agent to the HUD feed."""
        clean_text = (text or "").strip()
        st = self._load_state()
        msg_id = int(st.get("next_msg_id", 1))
        entry: Optional[Dict[str, Any]] = None
        if clean_text:
            entry = {
                "id": msg_id,
                "kind": str(kind or "commentary"),
                "title": str(title or "").strip(),
                "text": clean_text,
                "ts": time.strftime("%H:%M:%S"),
            }
            msgs = list(st.get("messages") or [])
            msgs.append(entry)
            st["messages"] = msgs[-self.MAX_FEED_MESSAGES :]
            st["next_msg_id"] = msg_id + 1
        if phase is not None:
            st["phase"] = str(phase)
        if status_line is not None:
            st["status_line"] = str(status_line)
        if clear_fork:
            st["fork_options"] = []
        elif fork_options is not None:
            st["fork_options"] = [
                {
                    "index": int(o.get("index", i)),
                    "branch_type": int(o.get("branch_type", i)),
                    "label": str(o.get("label") or o.get("desc") or f"选项 {i + 1}"),
                }
                for i, o in enumerate(fork_options)
                if isinstance(o, dict)
            ]
        st["updated_at"] = time.time()
        _atomic_write_json(self.state_path, st)
        return {"ok": True, "message": entry, "fork_options": st["fork_options"]}

    def read_state(self) -> Dict[str, Any]:
        """Read current HUD state (called periodically by the Overlay HUD)."""
        return self._load_state()

    # ---- HUD -> Agent ----

    def send_user_message(
        self,
        text: str,
        *,
        kind: str = "directive",
        branch_type: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Queue a user directive or fork selection sent from the Overlay HUD to the MCP Agent."""
        clean = (text or "").strip()
        if not clean:
            return {"ok": False, "error": "Empty message."}

        inbox = self._load_inbox()
        uid = int(inbox.get("next_id", 1))
        msg: Dict[str, Any] = {
            "id": uid,
            "kind": str(kind or "directive"),
            "text": clean,
            "ts": time.strftime("%H:%M:%S"),
        }
        if branch_type is not None:
            msg["branch_type"] = int(branch_type)
        msgs = list(inbox.get("messages") or [])
        msgs.append(msg)
        inbox["messages"] = msgs[-self.MAX_INBOX_HISTORY :]
        inbox["next_id"] = uid + 1
        inbox["updated_at"] = time.time()
        _atomic_write_json(self.inbox_path, inbox)

        # Also echo into HUD feed & clear active fork buttons on fork choice
        self.post_message(
            clean,
            kind="user",
            title="你 · 选路" if kind == "fork_choice" else "你 · 指令",
            clear_fork=(kind == "fork_choice"),
        )
        return {"ok": True, "message": msg}

    def set_paused(self, paused: bool) -> Dict[str, Any]:
        """Toggle user pause state from the HUD and notify the MCP Agent."""
        inbox = self._load_inbox()
        inbox["paused"] = bool(paused)
        uid = int(inbox.get("next_id", 1))
        msg = {
            "id": uid,
            "kind": "pause" if paused else "resume",
            "text": "用户点击暂停" if paused else "用户点击继续",
            "ts": time.strftime("%H:%M:%S"),
        }
        msgs = list(inbox.get("messages") or [])
        msgs.append(msg)
        inbox["messages"] = msgs[-self.MAX_INBOX_HISTORY :]
        inbox["next_id"] = uid + 1
        inbox["updated_at"] = time.time()
        _atomic_write_json(self.inbox_path, inbox)
        return {"ok": True, "paused": bool(paused), "message": msg}

    def is_paused(self) -> bool:
        return bool(self._load_inbox().get("paused", False))

    def poll_user_messages(
        self,
        *,
        mark_read: bool = True,
        wait_seconds: float = 0.0,
        poll_interval: float = 0.25,
    ) -> Dict[str, Any]:
        """Fetch unread user messages from the HUD inbox (optionally blocking until one arrives)."""
        deadline = time.monotonic() + max(0.0, min(300.0, float(wait_seconds)))
        while True:
            inbox = self._load_inbox()
            last_read = int(inbox.get("last_read_id", 0))
            all_msgs = list(inbox.get("messages") or [])
            unread = [m for m in all_msgs if int(m.get("id", 0)) > last_read]
            if unread or time.monotonic() >= deadline:
                if unread and mark_read:
                    inbox["last_read_id"] = max(int(m.get("id", 0)) for m in unread)
                    inbox["updated_at"] = time.time()
                    _atomic_write_json(self.inbox_path, inbox)
                return {
                    "ok": True,
                    "paused": bool(inbox.get("paused", False)),
                    "messages": unread,
                }
            time.sleep(max(0.05, poll_interval))
