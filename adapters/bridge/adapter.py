"""Generic File JSON Bridge Adapter (Tier 1 'artificial real-time log' protocol).

Protocol contract inside `bridge_dir`:
- Game Mod writes `state.json` atomically whenever awaiting player input:
  {
    "seq": 1,
    "awaiting_input": true,
    "game_rules": "optional static/dynamic rules",
    "state": { ... standard BattleState JSON ... }
  }
  (Also accepts a bare BattleState JSON object directly for minimal Mods.)
- AutoRPG-Agent reads `state.json` once per unique `seq` (or file digest), decides an
  ActionCommand, and atomically writes `command.json`:
  {
    "seq": 1,
    "action_id": "...",
    "target_id": null,
    "reasoning": "..."
  }
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from adapters.base import BaseAdapter
from core.protocol import ActionCommand, BattleState


class FileBridgeAdapter(BaseAdapter):
    """Connects AutoRPG-Agent to any game Mod exchanging standard JSON files."""

    name = "bridge"

    def __init__(
        self,
        bridge_dir: str | Path,
        state_filename: str = "state.json",
        command_filename: str = "command.json",
    ) -> None:
        self.bridge_dir = Path(bridge_dir)
        self.state_path = self.bridge_dir / state_filename
        self.command_path = self.bridge_dir / command_filename

        self._attached = False
        self._last_answered_key: Optional[str] = None
        self._current_key: Optional[str] = None
        self._current_seq: Optional[Any] = None
        self._game_rules: str = ""

    def attach(self) -> bool:
        self.bridge_dir.mkdir(parents=True, exist_ok=True)
        self._attached = True
        return True

    def _load_envelope(self) -> Optional[tuple[str, Dict[str, Any]]]:
        if not self._attached or not self.state_path.exists():
            return None
        try:
            raw_bytes = self.state_path.read_bytes()
            if not raw_bytes.strip():
                return None
            payload = json.loads(raw_bytes.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None

        if not isinstance(payload, dict):
            return None

        if "seq" in payload:
            key = f"seq:{payload['seq']}"
        else:
            key = f"sha:{hashlib.sha256(raw_bytes).hexdigest()}"
        return key, payload

    def is_in_battle(self) -> bool:
        loaded = self._load_envelope()
        if loaded is None:
            return False
        key, payload = loaded
        if payload.get("awaiting_input", True) is False:
            return False
        return key != self._last_answered_key

    def read_state(self) -> BattleState:
        loaded = self._load_envelope()
        if loaded is None:
            raise RuntimeError(f"Bridge state file not readable: {self.state_path}")
        key, payload = loaded
        self._current_key = key
        self._current_seq = payload.get("seq")
        if "game_rules" in payload and isinstance(payload["game_rules"], str):
            self._game_rules = payload["game_rules"]

        state_data = payload["state"] if "state" in payload and isinstance(payload["state"], dict) else payload
        return BattleState.model_validate(state_data)

    def get_game_rules(self) -> str:
        return self._game_rules

    def execute(self, cmd: ActionCommand) -> bool:
        if not self._attached:
            return False

        out_payload: Dict[str, Any] = cmd.model_dump()
        if self._current_seq is not None:
            out_payload["seq"] = self._current_seq

        tmp_path = self.command_path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps(out_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_path, self.command_path)
        self._last_answered_key = self._current_key
        return True
