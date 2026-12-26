"""Stateful game-session service backing the AutoRPG-Agent MCP Server.

Designed specifically for Agent windows and short-lived per-battle subagents:
- `observe_battle()` returns a 100% self-contained compact BattleState snapshot + game rules.
- `execute_action()` validates, executes, and immediately returns the updated BattleState.
- `execute_turn_plan()` executes a multi-step same-turn combo with per-step live re-validation.
- `get_session_summary()` returns a concise 1-2 line report for a subagent to return to the parent chat.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from adapters.base import BaseAdapter
from adapters.bridge import FileBridgeAdapter
from adapters.mock_rpg import MockRPGAdapter
from core.config import AppConfig, KnowledgeConfig, load_config
from core.engine import BattleEngine
from core.knowledge import KnowledgeProvider
from core.mcp_hud_bridge import MCPHudBridge
from core.protocol import ActionCommand, BattleState, diff_battle_states
from core.window_utils import BorderlessWindowController


class BattleSessionService:
    """Manages one attached RPG adapter session for MCP / external Agent control."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        allow_world_actions: bool = False,
    ) -> None:
        self.config = config or AppConfig()
        self._sleep_fn = sleep_fn
        self.allow_world_actions = allow_world_actions

        self._adapter: Optional[BaseAdapter] = None
        self._knowledge_provider: Optional[KnowledgeProvider] = None
        self._hud_bridge: Optional[MCPHudBridge] = None
        self._window_ctl = BorderlessWindowController()
        self._prev_raw_state: Optional[BattleState] = None
        self._event_history: List[str] = []
        self._last_fingerprint: Optional[str] = None
        self._stall_count: int = 0
        self._steps_executed: int = 0
        self._plans_executed: int = 0

    @property
    def is_attached(self) -> bool:
        return self._adapter is not None

    def attach_game(
        self,
        adapter: str = "mock_rpg",
        boss: bool = False,
        bridge_dir: str = "./bridge_io",
        game_dir: Optional[str] = None,
        dcss_seed: int = 42,
        enable_online_wiki: Optional[bool] = None,
        action_delay_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Attach to a supported game adapter (closing any previously active session)."""
        self.detach_game()

        if action_delay_seconds is not None:
            self.config.engine.action_delay_seconds = max(0.0, action_delay_seconds)

        knowledge_cfg: KnowledgeConfig = self.config.knowledge.model_copy()
        if enable_online_wiki is not None:
            knowledge_cfg.enable_online_wiki = enable_online_wiki

        target_adapter: BaseAdapter
        if adapter == "mock_rpg":
            target_adapter = MockRPGAdapter(boss_battle=boss)
        elif adapter == "bridge":
            target_adapter = FileBridgeAdapter(bridge_dir=bridge_dir)
        elif adapter == "rpgmaker":
            from adapters.rpgmaker_mvz import RPGMakerBridgeAdapter

            target_adapter = RPGMakerBridgeAdapter(
                game_dir=game_dir,
                bridge_dir=None if game_dir else bridge_dir,
            )
        elif adapter == "rance10":
            from adapters.rance10 import Rance10BridgeAdapter

            target_adapter = Rance10BridgeAdapter(
                game_dir=game_dir,
                bridge_dir=None if game_dir else bridge_dir,
            )
        elif adapter == "dcss":
            from adapters.dcss import DCSSAdapter

            target_adapter = DCSSAdapter(seed=dcss_seed)
        else:
            return {
                "ok": False,
                "error": f"Unsupported adapter '{adapter}'. Supported: mock_rpg, bridge, rpgmaker, rance10, dcss.",
            }

        if not target_adapter.attach():
            return {"ok": False, "error": f"Failed to attach adapter '{adapter}'."}

        self._adapter = target_adapter
        self._knowledge_provider = target_adapter.get_knowledge_provider(knowledge_cfg)
        self._init_hud_bridge(target_adapter)
        self._reset_tracking()

        return {
            "ok": True,
            "adapter": target_adapter.name,
            "in_battle": target_adapter.is_in_battle(),
            "supports_turn_plan": target_adapter.supports_turn_plan(),
            "game_rules": target_adapter.get_game_rules(),
            "status": self._adapter_outcome_info(),
        }

    def attach_existing_adapter(
        self,
        adapter: BaseAdapter,
        knowledge_provider: Optional[KnowledgeProvider] = None,
    ) -> Dict[str, Any]:
        """Attach an already-constructed adapter instance (useful for custom games & tests)."""
        self.detach_game()
        self._adapter = adapter
        self._knowledge_provider = (
            knowledge_provider
            if knowledge_provider is not None
            else adapter.get_knowledge_provider(self.config.knowledge)
        )
        self._init_hud_bridge(adapter)
        self._reset_tracking()
        return {
            "ok": True,
            "adapter": adapter.name,
            "in_battle": adapter.is_in_battle(),
            "supports_turn_plan": adapter.supports_turn_plan(),
            "game_rules": adapter.get_game_rules(),
        }

    def detach_game(self) -> Dict[str, Any]:
        """Close and release the currently attached game adapter."""
        prev_name = self._adapter.name if self._adapter is not None else None
        if self._adapter is not None:
            close_fn = getattr(self._adapter, "close", None)
            if callable(close_fn):
                close_fn()
        if self._window_ctl.is_enabled:
            try:
                self._window_ctl.restore()
            except Exception:
                pass
        self._adapter = None
        self._knowledge_provider = None
        self._hud_bridge = None
        self._reset_tracking()
        return {"ok": True, "detached": prev_name}

    def _init_hud_bridge(self, adapter: BaseAdapter) -> None:
        bdir = getattr(adapter, "bridge_dir", None)
        if bdir is not None:
            self._hud_bridge = MCPHudBridge(bdir)
            self._hud_bridge.update_status(
                adapter=adapter.name,
                phase="attached",
                status_line=f"已挂载 {adapter.name} · 等待指令",
            )
        else:
            self._hud_bridge = None

    def _get_or_create_hud_bridge(self) -> MCPHudBridge:
        if self._hud_bridge is None:
            bdir = getattr(self._adapter, "bridge_dir", None) if self._adapter is not None else None
            self._hud_bridge = MCPHudBridge(bdir if bdir is not None else Path(".autorpg_bridge"))
        return self._hud_bridge

    def _attach_hud_inbox(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Deliver any unread HUD user directives/fork selections inline in tool responses."""
        if self._hud_bridge is None:
            return payload
        res = self._hud_bridge.poll_user_messages(mark_read=True, wait_seconds=0.0)
        msgs = res.get("messages") or []
        if msgs:
            payload["user_messages"] = msgs
        if res.get("paused"):
            payload["hud_paused"] = True
        return payload

    def _sync_hud_world(self, world: Dict[str, Any]) -> None:
        if self._hud_bridge is None:
            return
        phase = str(world.get("phase") or "idle")
        if phase == "battle" and isinstance(world.get("state"), dict):
            st = world["state"]
            res = st.get("resources") or {}
            ap_s = f"AP {res.get('AP', '?')}/{res.get('max_AP', '?')}" if "AP" in res else ""
            allies = st.get("allies") or []
            enemies = st.get("enemies") or []
            hp_s = f"HP {allies[0].get('hp')}/{allies[0].get('max_hp')}" if allies else ""
            en_s = f"{enemies[0].get('name')}({enemies[0].get('hp')})" if enemies else ""
            line = " · ".join(p for p in [f"T{st.get('turn', 1)}", ap_s, hp_s, en_s] if p)
            self._hud_bridge.update_status(phase=phase, status_line=line, clear_fork=True)
        elif phase == "battle_info" and isinstance(world.get("battle_info"), dict):
            bi = world["battle_info"]
            line = f"战前准备 · {bi.get('enemy_name', '')} ({bi.get('hp', 0)} HP)"
            self._hud_bridge.update_status(phase=phase, status_line=line, clear_fork=True)
        elif phase == "quest_map_fork" and isinstance(world.get("map"), dict):
            ms = world["map"]
            sels = list(ms.get("selectable") or [])
            line = f"岔路等待选路 · {ms.get('quest_name', '')} ({len(sels)} 条路)"
            self._hud_bridge.update_status(phase=phase, status_line=line, fork_options=sels)
        elif phase == "quest_map" and isinstance(world.get("map"), dict):
            ms = world["map"]
            line = f"推图中 · {ms.get('quest_name', '')} · HP {ms.get('party_hp', '?')}/{ms.get('party_max_hp', '?')}"
            self._hud_bridge.update_status(phase=phase, status_line=line, clear_fork=True)
        elif phase == "card_select":
            self._hud_bridge.update_status(phase=phase, status_line="宝箱选卡中...", clear_fork=True)

    def post_hud_message(
        self,
        text: str,
        kind: str = "commentary",
        title: str = "",
        fork_options: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Push live commentary, post-battle reflection, or fork choices into the MCP Overlay HUD."""
        bridge = self._get_or_create_hud_bridge()
        return bridge.post_message(
            text=text,
            kind=kind,
            title=title,
            fork_options=fork_options,
        )

    def poll_hud_messages(
        self,
        wait_seconds: float = 0.0,
        mark_read: bool = True,
    ) -> Dict[str, Any]:
        """Read unread directives or clicked fork choices sent from the MCP Overlay HUD."""
        bridge = self._get_or_create_hud_bridge()
        return bridge.poll_user_messages(mark_read=mark_read, wait_seconds=wait_seconds)

    def toggle_game_borderless(
        self,
        enabled: Optional[bool] = None,
        title_hint: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Enable, restore, or toggle Win32 Borderless Windowed Fullscreen on the game window."""
        hints = [title_hint] if title_hint else None
        if enabled is True:
            return self._window_ctl.enable(title_hints=hints)
        if enabled is False:
            return self._window_ctl.restore()
        return self._window_ctl.toggle(title_hints=hints)

    def _reset_tracking(self) -> None:
        self._prev_raw_state = None
        self._event_history.clear()
        self._last_fingerprint = None
        self._stall_count = 0
        self._steps_executed = 0
        self._plans_executed = 0

    def _merge_and_enrich(self, raw_state: BattleState) -> BattleState:
        same_battle = self._prev_raw_state is not None and self._prev_raw_state.battle_id == raw_state.battle_id
        if not same_battle:
            self._event_history.clear()

        diff_events = diff_battle_states(self._prev_raw_state, raw_state)
        prev_raw_events = self._prev_raw_state.recent_events if same_battle and self._prev_raw_state else []
        new_adapter_events = BattleEngine._extract_new_events(prev_raw_events, raw_state.recent_events)

        for event in [*diff_events, *new_adapter_events]:
            clean = event.strip()
            if clean and (not self._event_history or self._event_history[-1] != clean):
                self._event_history.append(clean)

        max_events = self.config.engine.max_recent_events
        if max_events > 0:
            self._event_history = self._event_history[-max_events:]
        else:
            self._event_history.clear()

        merged = raw_state.model_copy(update={"recent_events": list(self._event_history)})
        if self._knowledge_provider is not None:
            merged = self._knowledge_provider.enrich_state(merged)
        return merged

    def _adapter_outcome_info(self) -> Dict[str, Any]:
        if self._adapter is None:
            return {"attached": False}

        info: Dict[str, Any] = {
            "attached": True,
            "adapter": self._adapter.name,
            "in_battle": self._adapter.is_in_battle(),
            "steps_executed": self._steps_executed,
            "plans_executed": self._plans_executed,
        }
        if isinstance(self._adapter, MockRPGAdapter):
            info.update(
                {
                    "outcome": self._adapter.outcome,
                    "turn": self._adapter.turn,
                    "party_hp": self._adapter.party_hp,
                    "party_max_hp": self._adapter.party_max_hp,
                }
            )
        elif hasattr(self._adapter, "get_last_snapshot") and hasattr(self._adapter, "is_alive"):
            snap = self._adapter.get_last_snapshot()  # type: ignore[attr-defined]
            info.update(
                {
                    "outcome": "alive" if self._adapter.is_alive() else "defeat",  # type: ignore[attr-defined]
                    "place": getattr(snap, "place", ""),
                    "xl": getattr(snap, "xl", 1),
                    "hp": getattr(snap, "hp", 0),
                    "max_hp": getattr(snap, "max_hp", 0),
                    "kills": getattr(self._adapter, "total_kills", 0),
                    "battles_completed": getattr(self._adapter, "battles_completed", 0),
                }
            )
        return info

    def observe_battle(
        self,
        compact: bool = True,
        advance_to_battle: bool = False,
    ) -> Dict[str, Any]:
        """Return a self-contained battle snapshot ready for a fresh Agent or subagent."""
        if self._adapter is None:
            return {
                "ok": False,
                "error": "No game attached. Call attach_game(adapter=...) first.",
            }

        if not self._adapter.is_in_battle() and advance_to_battle:
            adv_fn = getattr(self._adapter, "advance_to_next_battle", None)
            if callable(adv_fn):
                adv_fn()

        if not self._adapter.is_in_battle():
            world = self.observe_world(compact=compact)
            return {
                "ok": True,
                "in_battle": False,
                "status": self._adapter_outcome_info(),
                "world": world,
                "summary": self.get_session_summary()["summary_text"],
            }

        raw_state = self._adapter.read_state()
        enriched = self._merge_and_enrich(raw_state)

        payload: Dict[str, Any] = {
            "ok": True,
            "in_battle": True,
            "adapter": self._adapter.name,
            "supports_turn_plan": self._adapter.supports_turn_plan(),
            "game_rules": self._adapter.get_game_rules(),
            "state": enriched.to_prompt_dict(compact=compact),
        }
        if enriched.screenshot_b64:
            payload["has_screenshot"] = True
        return self._attach_hud_inbox(payload)

    def _run_single_validated_step(
        self,
        cmd: ActionCommand,
    ) -> Dict[str, Any]:
        assert self._adapter is not None

        if not self._adapter.is_in_battle():
            return {"ok": False, "error": "Not currently in battle.", "in_battle": False}

        raw_state = self._adapter.read_state()

        # Stall circuit breaker
        fp = raw_state.state_fingerprint()
        if self._last_fingerprint is not None and fp == self._last_fingerprint:
            self._stall_count += 1
        else:
            self._stall_count = 0

        if self._stall_count >= self.config.engine.max_stalled_steps:
            return {
                "ok": False,
                "stalled": True,
                "error": (
                    f"Stall detected: battle state unchanged for {self._stall_count} consecutive actions "
                    "(possible popup or stuck UI). Stopping safely."
                ),
            }

        enriched = self._merge_and_enrich(raw_state)
        validation_error = enriched.validate_command(cmd)
        if validation_error is not None:
            return {
                "ok": False,
                "validation_error": validation_error,
                "error": validation_error,
            }

        executed = self._adapter.execute(cmd)
        if not executed:
            return {"ok": False, "error": f"Adapter failed to execute '{cmd.action_id}'."}

        self._steps_executed += 1
        action_obj = enriched.get_action(cmd.action_id)
        action_label = action_obj.name if action_obj else cmd.action_id
        target_suffix = f" -> {cmd.target_id}" if cmd.target_id else ""
        self._event_history.append(f"[T{enriched.turn}] Executed {action_label}{target_suffix}")
        if self.config.engine.max_recent_events > 0:
            self._event_history = self._event_history[-self.config.engine.max_recent_events :]

        self._prev_raw_state = raw_state
        self._last_fingerprint = fp

        if self.config.engine.action_delay_seconds > 0:
            self._sleep_fn(self.config.engine.action_delay_seconds)

        self._wait_for_live_animation()

        return {
            "ok": True,
            "action_id": cmd.action_id,
            "action_name": action_label,
            "target_id": cmd.target_id,
            "turn": enriched.turn,
        }

    def _wait_for_live_animation(self, max_wait_seconds: float = 15.0, poll_seconds: float = 0.2) -> None:
        """Wait for live bridge adapters (e.g. Rance 10) to finish playing an action/enemy animation."""
        if self._adapter is None:
            return
        anim_fn = getattr(self._adapter, "is_awaiting_animation", None)
        if not callable(anim_fn):
            return

        # Give the game loop up to 1.5s to pick up command.r10 and enter animation or produce next seq
        deadline = time.monotonic() + max_wait_seconds
        pickup_deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            if self._adapter.is_in_battle():
                return
            if anim_fn():
                self._sleep_fn(poll_seconds)
                continue
            if time.monotonic() < pickup_deadline:
                self._sleep_fn(poll_seconds)
                continue
            return

    def observe_world(
        self,
        compact: bool = True,
        wait_seconds: float = 0.0,
    ) -> Dict[str, Any]:
        """Unified observation across battle, pre-battle info, card select, quest map, and battle result."""
        if self._adapter is None:
            return {"ok": False, "error": "No game attached. Call attach_game(adapter=...) first."}

        deadline = time.monotonic() + max(0.0, min(15.0, float(wait_seconds)))
        while True:
            if self._adapter.is_in_battle():
                raw_state = self._adapter.read_state()
                enriched = self._merge_and_enrich(raw_state)
                res = {
                    "ok": True,
                    "phase": "battle",
                    "in_battle": True,
                    "supports_turn_plan": self._adapter.supports_turn_plan(),
                    "state": enriched.to_prompt_dict(compact=compact),
                }
                self._sync_hud_world(res)
                return self._attach_hud_inbox(res)

            read_bi = getattr(self._adapter, "read_battle_info", None)
            bi = read_bi() if callable(read_bi) else None
            if bi:
                read_party = getattr(self._adapter, "read_party_state", None)
                res = {
                    "ok": True,
                    "phase": "battle_info",
                    "in_battle": False,
                    "battle_info": bi,
                    "party": read_party() if callable(read_party) else None,
                }
                self._sync_hud_world(res)
                return self._attach_hud_inbox(res)

            read_card = getattr(self._adapter, "read_card_select", None)
            cs = read_card() if callable(read_card) else None
            if cs:
                res = {
                    "ok": True,
                    "phase": "card_select",
                    "in_battle": False,
                    "card_select": cs,
                }
                self._sync_hud_world(res)
                return self._attach_hud_inbox(res)

            read_map = getattr(self._adapter, "read_map_state", None)
            ms = read_map() if callable(read_map) else None
            if ms:
                read_party = getattr(self._adapter, "read_party_state", None)
                selectable = ms.get("selectable") or []
                res = {
                    "ok": True,
                    "phase": "quest_map_fork" if len(selectable) >= 2 else "quest_map",
                    "in_battle": False,
                    "map": ms,
                    "party": read_party() if callable(read_party) else None,
                }
                self._sync_hud_world(res)
                return self._attach_hud_inbox(res)

            read_res = getattr(self._adapter, "read_battle_result", None)
            br = read_res() if callable(read_res) else None
            if br:
                res = {
                    "ok": True,
                    "phase": "battle_result",
                    "in_battle": False,
                    "battle_result": br,
                }
                return self._attach_hud_inbox(res)

            if time.monotonic() >= deadline:
                anim_fn = getattr(self._adapter, "is_awaiting_animation", None)
                res = {
                    "ok": True,
                    "phase": "animating" if (callable(anim_fn) and anim_fn()) else "idle",
                    "in_battle": False,
                }
                return self._attach_hud_inbox(res)
            self._sleep_fn(0.2)

    def advance_world(
        self,
        action: str,
        seq: int = 0,
        branch_type: int = 0,
        pick_index: int = 0,
        party_ops: Optional[List[List[Any]]] = None,
        auto_result: Optional[bool] = None,
        auto_skip_summary: Optional[bool] = None,
        wait_seconds: float = 4.0,
    ) -> Dict[str, Any]:
        """Execute a non-battle dungeon/prep action (`start_battle`, `advance_map`, `pick_card`, `apply_party_ops`, `set_auto_result`)."""
        if self._adapter is None:
            return {"ok": False, "error": "No game attached. Call attach_game(adapter=...) first."}
        if not self.allow_world_actions:
            return {
                "ok": False,
                "error": (
                    "Non-battle world actions are disabled by default for safety. "
                    "Start MCP with `--allow-world-actions` or construct BattleSessionService(allow_world_actions=True)."
                ),
            }

        if auto_result is not None:
            sync_fn = getattr(self._adapter, "set_auto_advance_result", None)
            if callable(sync_fn):
                sync_fn(bool(auto_result))

        if auto_skip_summary is not None:
            skip_fn = getattr(self._adapter, "set_auto_skip_summary", None)
            if callable(skip_fn):
                skip_fn(bool(auto_skip_summary))

        parsed_ops: List[tuple[int, int, str]] = []
        for op in party_ops or []:
            if isinstance(op, (list, tuple)) and len(op) >= 3:
                try:
                    parsed_ops.append((int(op[0]), int(op[1]), str(op[2])))
                except (TypeError, ValueError) as err:
                    return {"ok": False, "error": f"Invalid party_ops entry {op!r}: {err}"}

        ok = False
        if action == "start_battle":
            fn = getattr(self._adapter, "execute_battle_start", None)
            ok = bool(fn(seq, start_battle=True, ops=parsed_ops)) if callable(fn) else False
        elif action == "apply_party_ops":
            fn = getattr(self._adapter, "execute_party_ops", None)
            ok = bool(fn(seq, parsed_ops)) if callable(fn) else False
        elif action == "advance_map":
            fn = getattr(self._adapter, "execute_map_selection", None)
            ok = bool(fn(seq, branch_type)) if callable(fn) else False
        elif action == "pick_card":
            fn = getattr(self._adapter, "execute_card_pick", None)
            ok = bool(fn(seq, pick_index)) if callable(fn) else False
        elif action == "set_auto_result":
            ok = True
        else:
            return {"ok": False, "error": f"Unknown world action '{action}'."}

        if ok and wait_seconds > 0:
            self._sleep_fn(0.35)
        world = self.observe_world(compact=True, wait_seconds=wait_seconds if ok else 0.0)
        return {"ok": ok, "action": action, "world": world}

    def execute_action(
        self,
        action_id: str,
        target_id: Optional[str] = None,
        reasoning: str = "",
        compact: bool = True,
    ) -> Dict[str, Any]:
        """Validate and execute one ActionCommand, immediately returning the updated battle state."""
        if self._adapter is None:
            return {"ok": False, "error": "No game attached. Call attach_game(adapter=...) first."}

        # Allow optional world actions via execute_action only when explicitly permitted
        if action_id.startswith("world_"):
            if not self.allow_world_actions:
                return {
                    "ok": False,
                    "error": "Non-battle `world_*` actions are disabled unless `allow_world_actions=True`.",
                }
            if action_id == "world_start_battle":
                bi = getattr(self._adapter, "read_battle_info", lambda: None)()
                if not bi:
                    return {"ok": False, "error": "Not on pre-battle info screen.", "world": self.observe_world(compact=compact)}
                return self.advance_world("start_battle", seq=int(bi["seq"]))
            if action_id.startswith("world_advance_map:"):
                ms = getattr(self._adapter, "read_map_state", lambda: None)()
                if not ms:
                    return {"ok": False, "error": "Not on quest map screen.", "world": self.observe_world(compact=compact)}
                try:
                    bt = int(action_id.split(":", 1)[1])
                except ValueError:
                    return {"ok": False, "error": f"Invalid branch_type in action_id={action_id!r}."}
                return self.advance_world("advance_map", seq=int(ms["seq"]), branch_type=bt)
            if action_id.startswith("world_pick_card:"):
                cs = getattr(self._adapter, "read_card_select", lambda: None)()
                if not cs:
                    return {"ok": False, "error": "Not on card selection screen.", "world": self.observe_world(compact=compact)}
                try:
                    pidx = int(action_id.split(":", 1)[1])
                except ValueError:
                    return {"ok": False, "error": f"Invalid pick_index in action_id={action_id!r}."}
                return self.advance_world("pick_card", seq=int(cs["seq"]), pick_index=pidx)

        cmd = ActionCommand(
            reasoning=reasoning or "MCP agent action",
            action_id=action_id,
            target_id=target_id,
        )
        step_res = self._run_single_validated_step(cmd)
        if not step_res["ok"]:
            obs = self.observe_battle(compact=compact)
            return {**step_res, "observation": obs}

        obs = self.observe_battle(compact=compact)
        if self._hud_bridge is not None and reasoning.strip():
            self._hud_bridge.post_message(
                reasoning.strip(),
                kind="commentary",
                title=f"T{step_res.get('turn', '?')} · {step_res.get('action_name', action_id)}",
            )
        return self._attach_hud_inbox({
            "ok": True,
            "executed": step_res,
            "observation": obs,
        })

    def execute_turn_plan(
        self,
        steps: List[Dict[str, Any]],
        reasoning: str = "",
        compact: bool = True,
    ) -> Dict[str, Any]:
        """Execute an ordered sequence of actions for the current turn with per-step live re-validation.

        Stops early cleanly if the battle ends, the turn advances, or a later step becomes illegal,
        returning the executed trace and the latest self-contained BattleState.
        """
        if self._adapter is None:
            return {"ok": False, "error": "No game attached. Call attach_game(adapter=...) first."}
        if not steps:
            return {"ok": False, "error": "steps must be a non-empty list of action dicts."}

        max_steps = self.config.engine.max_plan_steps
        trimmed_steps = steps[:max_steps]
        executed_trace: List[Dict[str, Any]] = []
        stopped_reason: Optional[str] = None
        initial_turn: Optional[int] = None

        self._plans_executed += 1

        for idx, raw_step in enumerate(trimmed_steps):
            if not self._adapter.is_in_battle():
                stopped_reason = "Battle ended during turn plan."
                break

            try:
                cmd = ActionCommand(
                    reasoning=str(raw_step.get("reasoning") or reasoning or f"Plan step {idx + 1}"),
                    action_id=str(raw_step["action_id"]),
                    target_id=raw_step.get("target_id"),
                )
            except Exception as err:
                stopped_reason = f"Malformed step #{idx + 1}: {err}"
                break

            curr_raw = self._adapter.read_state()
            if initial_turn is None:
                initial_turn = curr_raw.turn
            elif curr_raw.turn != initial_turn:
                stopped_reason = (
                    f"Turn advanced ({initial_turn} -> {curr_raw.turn}) before step #{idx + 1}; "
                    "stopping so the agent can plan the new turn."
                )
                break

            step_res = self._run_single_validated_step(cmd)
            if not step_res["ok"]:
                stopped_reason = f"Stopped at step #{idx + 1} ({cmd.action_id}): {step_res['error']}"
                break

            executed_trace.append(step_res)

        obs = self.observe_battle(compact=compact)
        if self._hud_bridge is not None and executed_trace:
            chain = " → ".join(str(t.get("action_name", t.get("action_id", ""))) for t in executed_trace)
            body = reasoning.strip() if reasoning.strip() else chain
            self._hud_bridge.post_message(
                body,
                kind="commentary",
                title=f"T{initial_turn or '?'} 连招 · {chain}",
            )
        return self._attach_hud_inbox({
            "ok": len(executed_trace) > 0,
            "plan_reasoning": reasoning,
            "steps_requested": len(trimmed_steps),
            "steps_executed": len(executed_trace),
            "trace": executed_trace,
            "stopped_reason": stopped_reason,
            "observation": obs,
        })

    def get_session_summary(self) -> Dict[str, Any]:
        """Return a concise summary ideal for a short-lived battle subagent to hand back to the main chat."""
        info = self._adapter_outcome_info()
        if not info.get("attached"):
            return {"ok": True, "status": info, "summary_text": "未挂载任何游戏会话。"}

        if info.get("adapter") == "mock_rpg":
            summary_text = (
                f"[mock_rpg] 状态={str(info.get('outcome', 'ongoing')).upper()} | "
                f"回合=T{info.get('turn')} | 执行步数={info.get('steps_executed')} "
                f"(连招规划 {info.get('plans_executed')} 次) | "
                f"剩余HP={info.get('party_hp')}/{info.get('party_max_hp')}"
            )
        elif info.get("adapter") == "dcss":
            summary_text = (
                f"[dcss] 状态={info.get('outcome')} | 地点={info.get('place')} | "
                f"XL={info.get('xl')} | HP={info.get('hp')}/{info.get('max_hp')} | "
                f"击杀={info.get('kills')} | 完战={info.get('battles_completed')} | "
                f"执行步数={info.get('steps_executed')}"
            )
        else:
            summary_text = (
                f"[{info.get('adapter')}] in_battle={info.get('in_battle')} | "
                f"执行步数={info.get('steps_executed')} (连招规划 {info.get('plans_executed')} 次)"
            )

        return {"ok": True, "status": info, "summary_text": summary_text}


def create_default_service(config_path: Optional[str | Path] = None) -> BattleSessionService:
    """Construct a BattleSessionService loaded from config.yaml if present."""
    if config_path is not None and Path(config_path).exists():
        cfg = load_config(config_path)
    elif Path("config.yaml").exists():
        cfg = load_config("config.yaml")
    else:
        cfg = AppConfig()
    return BattleSessionService(config=cfg)
