"""Python adapter connecting AutoRPG-Agent to any RPG Maker MV / MZ game running AutoRPG_Bridge.js."""

from __future__ import annotations

import atexit
import json
import os
import time
import weakref
from pathlib import Path
from typing import Any, Dict, Optional

from adapters.bridge.adapter import FileBridgeAdapter
from adapters.rpgmaker_mvz.installer import detect_rpgmaker_layout

DEFAULT_RM_RULES = (
    "你正在接管一款 RPG Maker MV/MZ 回合制游戏。每回合依次为当前行动角色（allies 中 `is_active: true`）选择 1 个技能或道具。"
    "1) 仔细阅读技能与道具的原版描述（`description`）及作用范围标签（`[单体敌方]`/`[全体敌方]`/`[单体友方]`/`[全体友方]`）；"
    "2) 当有队友血量危险（<45%）或阵亡时，优先使用治疗/复活技能或回复药水；"
    "3) 面对多名敌人时优先使用高性价比全体技，单体技能优先集火残血或高威胁目标；"
    "4) 杂兵战注意合理节省 MP/道具，Boss 战则积极使用增益、破防和强力技能。"
)

_VALID_STORY_ADVANCE = frozenset({"manual", "skip_read_only", "auto_all"})
_VALID_STORY_CHOICES = frozenset({"manual", "confirm", "auto"})
_VALID_EXPLORE_ACTIONS = frozenset({"interact_event", "move_to", "recover_heal"})
_VALID_TITLE_ACTIONS = frozenset({"new_game"})

_SAFE_DISABLED_WORLD_CONFIG: Dict[str, Any] = {
    "world_enabled": False,
    "story_advance": "manual",
    "story_choices": "manual",
    "allow_map_explore": False,
}


def _atexit_reset_world_config(ref: "weakref.ReferenceType[RPGMakerBridgeAdapter]") -> None:
    inst = ref()
    if inst is not None:
        inst._reset_world_config_safe()


class RPGMakerBridgeAdapter(FileBridgeAdapter):
    """Universal adapter for RPG Maker MV & MZ via AutoRPG_Bridge.js."""

    name = "rpgmaker"

    def __init__(
        self,
        game_dir: Optional[str | Path] = None,
        bridge_dir: Optional[str | Path] = None,
    ) -> None:
        if bridge_dir is not None:
            resolved_dir = Path(bridge_dir).expanduser().resolve()
        elif game_dir is not None:
            layout = detect_rpgmaker_layout(game_dir)
            resolved_dir = layout.default_bridge_dir
        else:
            resolved_dir = Path(".autorpg_bridge").resolve()

        super().__init__(bridge_dir=resolved_dir)
        self.game_dir = Path(game_dir).expanduser().resolve() if game_dir is not None else None
        self.world_config_path = self.bridge_dir / "world_config.json"
        self.world_state_path = self.bridge_dir / "world_state.json"
        self.world_command_path = self.bridge_dir / "world_command.json"
        self._last_world_cmd_seq: int = 0
        self._world_config_touched: bool = False
        atexit.register(_atexit_reset_world_config, weakref.ref(self))

    def _write_json_atomic(self, target_path: Path, payload: Dict[str, Any]) -> None:
        self.bridge_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_path, target_path)

    @property
    def _last_save_cmd_seq(self) -> int:
        return self._last_world_cmd_seq

    @_last_save_cmd_seq.setter
    def _last_save_cmd_seq(self, value: int) -> None:
        self._last_world_cmd_seq = int(value)

    def _observe_external_world_seq(self) -> int:
        """Read current seq / last_op_seq from world_state.json so restarts never get commands swallowed."""
        if not self.world_state_path.exists():
            return 0
        try:
            raw = self.world_state_path.read_bytes()
            if not raw.strip():
                return 0
            payload = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return 0
        if not isinstance(payload, dict):
            return 0
        observed = 0
        for candidate in (
            payload.get("seq"),
            (payload.get("save_slots") or {}).get("last_op_seq") if isinstance(payload.get("save_slots"), dict) else None,
        ):
            if isinstance(candidate, int) and not isinstance(candidate, bool) and candidate > observed:
                observed = candidate
        return observed

    def _next_world_cmd_seq(self, seq: int) -> Optional[int]:
        if isinstance(seq, bool):
            return None
        try:
            seq_int = int(seq)
        except (TypeError, ValueError):
            return None
        floor_seq = max(self._last_world_cmd_seq, self._observe_external_world_seq())
        cmd_seq = seq_int if seq_int > floor_seq else floor_seq + 1
        self._last_world_cmd_seq = cmd_seq
        return cmd_seq

    def _reset_world_config_safe(self) -> None:
        if not self._world_config_touched and not self.world_config_path.exists():
            return
        try:
            if self.world_config_path.exists():
                self._write_json_atomic(self.world_config_path, dict(_SAFE_DISABLED_WORLD_CONFIG))
        except OSError:
            pass
        self._world_config_touched = False

    def close(self) -> None:
        self._reset_world_config_safe()
        self._attached = False
        super().close()

    def detach(self) -> None:
        self.close()

    def set_world_config(
        self,
        world_enabled: bool,
        story_advance: str = "manual",
        story_choices: str = "manual",
        allow_map_explore: bool = False,
        *,
        ttl_seconds: Optional[float] = None,
    ) -> bool:
        """Atomically write opt-in world autonomy configuration to `world_config.json`."""
        if not isinstance(world_enabled, bool) or not isinstance(allow_map_explore, bool):
            return False
        adv = str(story_advance).strip().lower()
        ch = str(story_choices).strip().lower()
        if adv not in _VALID_STORY_ADVANCE or ch not in _VALID_STORY_CHOICES:
            return False
        payload: Dict[str, Any] = {
            "world_enabled": world_enabled,
            "story_advance": adv,
            "story_choices": ch,
            "allow_map_explore": allow_map_explore,
            "updated_at": time.time(),
        }
        if ttl_seconds is not None:
            if isinstance(ttl_seconds, bool):
                return False
            try:
                ttl_val = float(ttl_seconds)
            except (TypeError, ValueError):
                return False
            if ttl_val <= 0:
                return False
            payload["ttl_seconds"] = ttl_val
        try:
            self._write_json_atomic(self.world_config_path, payload)
            self._world_config_touched = True
            return True
        except OSError:
            return False

    def read_world_state(self) -> Optional[Dict[str, Any]]:
        """Read latest exported `world_state.json` snapshot when world channel is active."""
        if not self._attached or not self.world_state_path.exists():
            return None
        try:
            raw = self.world_state_path.read_bytes()
            if not raw.strip():
                return None
            payload = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None
        return payload if isinstance(payload, dict) else None

    def read_title_state(self) -> Optional[Dict[str, Any]]:
        """Read active Scene_Title snapshot if currently on the title screen."""
        state = self.read_world_state()
        if not state:
            return None
        title = state.get("title")
        if not isinstance(title, dict) or not title.get("active"):
            return None
        return title

    def execute_title_action(self, seq: int, action: str) -> bool:
        """Send a Scene_Title menu command (`new_game`) with monotonic seq replay protection."""
        if not self._attached:
            return False
        action_norm = str(action).strip().lower()
        if action_norm not in _VALID_TITLE_ACTIONS:
            return False
        cmd_seq = self._next_world_cmd_seq(seq)
        if cmd_seq is None:
            return False
        try:
            self._write_json_atomic(
                self.world_command_path,
                {"seq": cmd_seq, "type": "title_action", "action": action_norm},
            )
            return True
        except OSError:
            return False

    def read_save_slots(self) -> Optional[Dict[str, Any]]:
        """Read latest exported native save-slot summary from `world_state.json`.

        Normalizes `last_op_ok` to `True | False | None` to align with `mcp_service.py` checks.
        """
        state = self.read_world_state()
        if not state:
            return None
        save_slots = state.get("save_slots")
        if not isinstance(save_slots, dict):
            return None
        normalized = dict(save_slots)
        raw_ok = normalized.get("last_op_ok")
        if raw_ok is True or raw_ok == 1:
            normalized["last_op_ok"] = True
        elif raw_ok is False or raw_ok == 0:
            normalized["last_op_ok"] = False
        else:
            normalized["last_op_ok"] = None
        return normalized

    def execute_save_op(
        self,
        seq: int,
        op: str,
        slot: int,
        *,
        confirmed: bool = False,
    ) -> bool:
        """Send native save/load/refresh command (`world_command.json`).

        Safety gate:
        - `save` strictly requires `confirmed is True` and `slot >= 1` (manual slot).
        - `load` strictly requires `confirmed is True` and `slot >= 0` (allows MZ autosave slot 0).
        - Monotonic `_last_world_cmd_seq` prevents stale command replay.
        """
        if not self._attached:
            return False
        op_norm = str(op).strip().lower()
        if op_norm not in ("save", "load", "refresh"):
            return False
        if isinstance(slot, bool):
            return False
        try:
            slot_int = int(slot)
        except (TypeError, ValueError):
            return False

        if op_norm == "save":
            if confirmed is not True or slot_int < 1:
                return False
            cmd_type = "save_game"
        elif op_norm == "load":
            if confirmed is not True or slot_int < 0:
                return False
            cmd_type = "load_game"
        else:
            if slot_int < 0:
                return False
            cmd_type = "refresh_saves"

        cmd_seq = self._next_world_cmd_seq(seq)
        if cmd_seq is None:
            return False
        try:
            self._write_json_atomic(
                self.world_command_path,
                {"seq": cmd_seq, "type": cmd_type, "slot": slot_int},
            )
        except OSError:
            return False

        if op_norm == "load":
            self._last_answered_key = None
        return True

    def read_dialog_state(self) -> Optional[Dict[str, Any]]:
        """Read active non-battle choice dialog (`rm_choice`) from `world_state.json`."""
        state = self.read_world_state()
        if not state:
            return None
        dialog = state.get("dialog")
        if not isinstance(dialog, dict) or not dialog.get("active"):
            return None
        return dialog

    def execute_dialog_choice(self, seq: int, option_index: int) -> bool:
        """Send an option index to an active RPG Maker map choice window."""
        if not self._attached or isinstance(option_index, bool):
            return False
        try:
            idx_int = int(option_index)
        except (TypeError, ValueError):
            return False
        if idx_int < 0:
            return False
        cmd_seq = self._next_world_cmd_seq(seq)
        if cmd_seq is None:
            return False
        try:
            self._write_json_atomic(
                self.world_command_path,
                {"seq": cmd_seq, "type": "dialog_choice", "option_index": idx_int},
            )
            return True
        except OSError:
            return False

    def read_map_explore_state(self) -> Optional[Dict[str, Any]]:
        """Read active map exploration snapshot (`map_explore`) from `world_state.json`."""
        state = self.read_world_state()
        if not state:
            return None
        explore = state.get("map_explore")
        if not isinstance(explore, dict) or not explore.get("active"):
            return None
        return explore

    def execute_map_explore_action(
        self,
        seq: int,
        explore_action: str,
        *,
        event_id: int = 0,
        x: int = -1,
        y: int = -1,
    ) -> bool:
        """Send a native map exploration action (`interact_event`, `move_to`, `recover_heal`)."""
        if not self._attached:
            return False
        act_norm = str(explore_action).strip().lower()
        if act_norm not in _VALID_EXPLORE_ACTIONS:
            return False

        payload: Dict[str, Any] = {"type": act_norm}
        if act_norm == "interact_event":
            if isinstance(event_id, bool):
                return False
            try:
                ev_int = int(event_id)
            except (TypeError, ValueError):
                return False
            if ev_int < 1:
                return False
            payload["event_id"] = ev_int
        elif act_norm == "move_to":
            if isinstance(x, bool) or isinstance(y, bool):
                return False
            try:
                x_int = int(x)
                y_int = int(y)
            except (TypeError, ValueError):
                return False
            if x_int < 0 or y_int < 0:
                return False
            payload["x"] = x_int
            payload["y"] = y_int

        cmd_seq = self._next_world_cmd_seq(seq)
        if cmd_seq is None:
            return False
        payload["seq"] = cmd_seq
        try:
            self._write_json_atomic(self.world_command_path, payload)
            return True
        except OSError:
            return False

    def get_game_rules(self) -> str:
        dynamic_rules = super().get_game_rules()
        return dynamic_rules if dynamic_rules.strip() else DEFAULT_RM_RULES

    def supports_turn_plan(self) -> bool:
        # In standard RPG Maker MV/MZ, each actor selects 1 action in sequence, so 1 action per prompt is exact.
        return False
