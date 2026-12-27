"""Atomic file-based bidirectional IPC bridge between MCP Agent and the Overlay HUD window.

Files inside `bridge_dir`:
  - `mcp_hud_state.json` (Agent -> HUD):
      Live status header, commentary/review message stream, active fork/card choice buttons.
  - `mcp_hud_inbox.json` (HUD -> Agent):
      User-typed directives, clicked fork/card selections, and pause/resume toggles.
  - `mcp_hud_tts.json` (HUD -> Agent):
      Desktop pet heartbeat and TTS playback progress for Speak-Then-Act synchronization.

Designed for zero external dependencies, atomic Windows-safe `os.replace()` writes,
and seamless interoperability whether the Agent runs inside `mcp_server.py` or a
direct Python helper.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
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


def _normalize_fork_options(fork_options: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize fork/card choice buttons while preserving recommendation metadata."""
    cleaned: List[Dict[str, Any]] = []
    for idx, opt in enumerate(fork_options):
        if not isinstance(opt, dict):
            continue
        item: Dict[str, Any] = {
            "index": int(opt.get("index", idx)),
            "branch_type": int(opt.get("branch_type", idx)),
            "label": str(opt.get("label") or opt.get("desc") or f"选项 {idx + 1}"),
        }
        if opt.get("kind"):
            item["kind"] = str(opt["kind"])
        if "recommended" in opt:
            item["recommended"] = bool(opt.get("recommended"))
        if opt.get("reason") is not None and str(opt.get("reason")).strip():
            item["reason"] = str(opt["reason"]).strip()
        if opt.get("pick_index") is not None:
            item["pick_index"] = int(opt["pick_index"])
        if opt.get("slot") is not None:
            item["slot"] = int(opt["slot"])
        if opt.get("op") is not None and str(opt.get("op")).strip():
            item["op"] = str(opt["op"]).strip()
        cleaned.append(item)
    return cleaned


class MCPHudBridge:
    """Bidirectional mailbox connecting an MCP Agent session and a standalone Overlay HUD."""

    MAX_FEED_MESSAGES = 60
    MAX_INBOX_HISTORY = 100
    PET_ONLINE_MAX_AGE_SECONDS = 15.0

    def __init__(self, bridge_dir: str | Path) -> None:
        self.bridge_dir = Path(bridge_dir)
        self.state_path = self.bridge_dir / "mcp_hud_state.json"
        self.inbox_path = self.bridge_dir / "mcp_hud_inbox.json"
        self.tts_path = self.bridge_dir / "mcp_hud_tts.json"
        self._tts_lock = threading.Lock()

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
            st["fork_options"] = _normalize_fork_options(fork_options)
        st["updated_at"] = time.time()
        _atomic_write_json(self.state_path, st)
        return st

    def clear_stale_interactive_state(
        self,
        status_text: str = "游戏未运行 · 待机中",
        *,
        clear_game_snapshots: bool = True,
    ) -> Dict[str, Any]:
        """Clear stale fork/card choice buttons and obsolete bridge snapshots when game is not running."""
        if clear_game_snapshots:
            for fname in (
                "card_select.r10",
                "card_select.tmp",
                "map_state.r10",
                "map_state.tmp",
                "binfo_state.r10",
                "binfo_state.tmp",
                "state.r10",
                "state.tmp",
                "result.r10",
                "result.tmp",
                "title_state.r10",
                "title_state.tmp",
                "cp_state.r10",
                "cp_state.tmp",
                "dialog_state.r10",
                "dialog_state.tmp",
                "save_slots.r10",
                "save_slots.tmp",
                "strategy_state.r10",
                "strategy_state.tmp",
                "food_state.r10",
                "food_state.tmp",
                "auto_skip_unread.flag",
                "world_state.json",
                "world_state.tmp",
                "world_command.json",
                "world_config.json",
            ):
                p = self.bridge_dir / fname
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass
        st = self._load_state()
        st["phase"] = "idle"
        st["fork_options"] = []
        st["status_line"] = str(status_text)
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
            st["fork_options"] = _normalize_fork_options(fork_options)
        st["updated_at"] = time.time()
        _atomic_write_json(self.state_path, st)
        return {"ok": True, "message": entry, "fork_options": st["fork_options"]}

    def read_state(self) -> Dict[str, Any]:
        """Read current HUD state (called periodically by the Overlay HUD)."""
        return self._load_state()

    # ---- TTS Playback Sync (HUD -> Agent via dedicated mcp_hud_tts.json) ----

    def read_tts_state(self) -> Dict[str, Any]:
        """Read current desktop pet heartbeat and TTS playback progress."""
        data = _safe_read_json(self.tts_path)
        if not data:
            return {
                "speaking": False,
                "current_msg_id": 0,
                "last_started_msg_id": 0,
                "last_finished_msg_id": 0,
                "pet_alive_ts": 0.0,
                "updated_ts": 0.0,
            }
        return {
            "speaking": bool(data.get("speaking", False)),
            "current_msg_id": int(data.get("current_msg_id", 0)),
            "last_started_msg_id": int(data.get("last_started_msg_id", 0)),
            "last_finished_msg_id": int(data.get("last_finished_msg_id", 0)),
            "pet_alive_ts": float(data.get("pet_alive_ts", 0.0)),
            "updated_ts": float(data.get("updated_ts", 0.0)),
        }

    def is_pet_online(self, max_age_seconds: Optional[float] = None) -> bool:
        """Return True if the desktop pet heartbeat is fresh within max_age_seconds."""
        limit = self.PET_ONLINE_MAX_AGE_SECONDS if max_age_seconds is None else float(max_age_seconds)
        tts = self.read_tts_state()
        alive_ts = float(tts.get("pet_alive_ts", 0.0))
        return alive_ts > 0.0 and (time.time() - alive_ts) <= limit

    def report_tts_state(
        self,
        *,
        speaking: Optional[bool] = None,
        current_msg_id: Optional[int] = None,
        last_started_msg_id: Optional[int] = None,
        last_finished_msg_id: Optional[int] = None,
        pet_alive_ts: Optional[float] = None,
        touch_alive: bool = True,
        reset: bool = False,
    ) -> Dict[str, Any]:
        """Atomically update desktop pet heartbeat and TTS playback progress."""
        now = time.time()
        with self._tts_lock:
            st = self.read_tts_state()
            if speaking is not None:
                st["speaking"] = bool(speaking)
            if current_msg_id is not None:
                st["current_msg_id"] = int(current_msg_id)
            if last_started_msg_id is not None:
                val = int(last_started_msg_id)
                st["last_started_msg_id"] = val if reset else max(int(st["last_started_msg_id"]), val)
            if last_finished_msg_id is not None:
                val = int(last_finished_msg_id)
                st["last_finished_msg_id"] = val if reset else max(int(st["last_finished_msg_id"]), val)
            if pet_alive_ts is not None:
                st["pet_alive_ts"] = float(pet_alive_ts)
            elif touch_alive:
                st["pet_alive_ts"] = now
            st["updated_ts"] = now
            _atomic_write_json(self.tts_path, st)
            return st

    def wait_for_speech(
        self,
        msg_id: int,
        mode: str = "finished",
        timeout: float = 6.0,
        poll_interval: float = 0.05,
    ) -> Dict[str, Any]:
        """Wait for desktop pet TTS to start or finish playing `msg_id`.

        Returns immediately when `mode == 'none'`, `msg_id <= 0`, pet is offline
        (`pet_alive_ts` stale > 15s), or the user pauses / sends an interrupting message.
        """
        norm_mode = str(mode or "none").strip().lower()
        target_id = int(msg_id or 0)
        if norm_mode == "none" or target_id <= 0:
            return {"waited": False, "reason": "skipped", "mode": norm_mode, "msg_id": target_id}

        if norm_mode not in ("started", "finished"):
            norm_mode = "finished"

        if not self.is_pet_online():
            return {"waited": False, "reason": "pet_offline", "mode": norm_mode, "msg_id": target_id}

        init_inbox = self._load_inbox()
        if bool(init_inbox.get("paused", False)):
            return {"waited": False, "reason": "paused", "mode": norm_mode, "msg_id": target_id}
        init_next_inbox_id = int(init_inbox.get("next_id", 1))

        start_mono = time.monotonic()
        deadline = start_mono + max(0.0, float(timeout))
        while True:
            tts = self.read_tts_state()
            elapsed = round(time.monotonic() - start_mono, 3)

            alive_ts = float(tts.get("pet_alive_ts", 0.0))
            if alive_ts <= 0.0 or (time.time() - alive_ts) > self.PET_ONLINE_MAX_AGE_SECONDS:
                return {
                    "waited": elapsed > 0.0,
                    "reason": "pet_offline",
                    "mode": norm_mode,
                    "msg_id": target_id,
                    "elapsed": elapsed,
                }

            started_id = int(tts.get("last_started_msg_id", 0))
            finished_id = int(tts.get("last_finished_msg_id", 0))
            if norm_mode == "started" and (started_id >= target_id or finished_id >= target_id):
                return {
                    "waited": True,
                    "reason": "started",
                    "mode": norm_mode,
                    "msg_id": target_id,
                    "elapsed": elapsed,
                }
            if norm_mode == "finished" and finished_id >= target_id:
                return {
                    "waited": True,
                    "reason": "finished",
                    "mode": norm_mode,
                    "msg_id": target_id,
                    "elapsed": elapsed,
                }

            inbox = self._load_inbox()
            if bool(inbox.get("paused", False)):
                return {
                    "waited": True,
                    "reason": "paused",
                    "mode": norm_mode,
                    "msg_id": target_id,
                    "elapsed": elapsed,
                }
            if int(inbox.get("next_id", 1)) > init_next_inbox_id:
                return {
                    "waited": True,
                    "reason": "user_interrupted",
                    "mode": norm_mode,
                    "msg_id": target_id,
                    "elapsed": elapsed,
                }

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return {
                    "waited": True,
                    "reason": "timeout",
                    "mode": norm_mode,
                    "msg_id": target_id,
                    "elapsed": round(time.monotonic() - start_mono, 3),
                }
            time.sleep(min(max(0.02, float(poll_interval)), remaining))

    # ---- HUD -> Agent ----

    def send_user_message(
        self,
        text: str,
        *,
        kind: str = "directive",
        branch_type: Optional[int] = None,
        pick_index: Optional[int] = None,
        slot: Optional[int] = None,
        op: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Queue a user directive or fork/card/save selection sent from the Overlay HUD to the MCP Agent."""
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
        if pick_index is not None:
            msg["pick_index"] = int(pick_index)
        if slot is not None:
            msg["slot"] = int(slot)
        if op is not None and str(op).strip():
            msg["op"] = str(op).strip()
        msgs = list(inbox.get("messages") or [])
        msgs.append(msg)
        inbox["messages"] = msgs[-self.MAX_INBOX_HISTORY :]
        inbox["next_id"] = uid + 1
        inbox["updated_at"] = time.time()
        _atomic_write_json(self.inbox_path, inbox)

        # Also echo into HUD feed & clear active fork/card/save buttons on choice
        title_map = {
            "fork_choice": "你 · 选路",
            "card_choice": "你 · 选卡",
            "save_confirm": "你 · 存取档确认",
        }
        self.post_message(
            clean,
            kind="user",
            title=title_map.get(kind, "你 · 指令"),
            clear_fork=(kind in ("fork_choice", "card_choice", "save_confirm")),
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

    def clear_stale_pause_if_offline(self) -> bool:
        """Reset stale `paused: true` left by an offline session without altering message history."""
        if self.is_pet_online():
            return False
        if not self.inbox_path.exists():
            return False
        inbox = self._load_inbox()
        if not bool(inbox.get("paused", False)):
            return False
        inbox["paused"] = False
        inbox["updated_at"] = time.time()
        _atomic_write_json(self.inbox_path, inbox)
        return True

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
