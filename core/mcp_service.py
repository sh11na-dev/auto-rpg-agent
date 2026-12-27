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

_NORMAL_RARITY_LABELS = frozenset({"", "normal", "0", "通常", "common", "普通"})
_STABLE_NON_BATTLE_PHASES = frozenset(
    {
        "card_select",
        "quest_map",
        "quest_map_fork",
        "map_explore",
        "battle_info",
        "battle_result",
        "dialog_choice",
        "cp_select",
        "title",
        "food_ticket",
        "strategy_select",
    }
)
_VALID_TITLE_ACTIONS = frozenset({"new_game", "chapter1", "load_menu", "chapter2"})
_VALID_FOOD_OPS = frozenset({"pick_card", "finish"})
_VALID_EXPLORE_ACTIONS = frozenset({"interact_event", "move_to", "recover_heal"})
_VALID_STORY_ADVANCE = frozenset({"manual", "skip_read_only", "auto_all"})
_VALID_STORY_CHOICES = frozenset({"manual", "confirm", "auto"})


def _is_op_failed(val: Any) -> bool:
    """Treat both boolean False and integer 0 as explicit engine rejection/failure."""
    return val is False or (isinstance(val, int) and val == 0)


def _active_actor_key(state: BattleState) -> Optional[str]:
    """Identify the currently acting ally (`is_active: true`) in actor-by-actor RPGs."""
    for ally in state.allies:
        extra = ally.extra if isinstance(ally.extra, dict) else {}
        if bool(getattr(ally, "is_active", False)) or bool(extra.get("is_active", False)):
            return str(ally.id or ally.name)
    return None


def _annotate_card_select(cs: Dict[str, Any]) -> Dict[str, Any]:
    """Annotate treasure card selection with rarity/event info and auto-pick-best policy."""
    annotated = dict(cs)
    candidates = list(cs.get("candidates") or [])
    is_rare_or_event = False
    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        rare = str(cand.get("rare_type") or "").strip().lower()
        event_text = str(cand.get("on_get_event") or "").strip()
        if (rare and rare not in _NORMAL_RARITY_LABELS) or bool(event_text):
            is_rare_or_event = True
            break
    annotated["is_rare_or_event_chest"] = is_rare_or_event
    annotated["recommended_policy"] = "auto_pick_best"
    return annotated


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
        self._rules_sent_battle_id: Optional[str] = None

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
            self._hud_bridge.clear_stale_pause_if_offline()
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

    def _attach_hud_inbox(
        self,
        payload: Dict[str, Any],
        *,
        consume_inbox: bool = True,
    ) -> Dict[str, Any]:
        """Deliver unread HUD user directives/fork selections inline in tool responses."""
        if self._hud_bridge is None:
            return payload
        res = self._hud_bridge.poll_user_messages(mark_read=consume_inbox, wait_seconds=0.0)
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
        existing_opts = list(self._hud_bridge.read_state().get("fork_options") or [])
        has_pending_confirm = any(
            isinstance(o, dict)
            and str(o.get("kind") or "").strip().lower() in ("save_confirm", "dialog_confirm")
            for o in existing_opts
        )
        if phase == "battle" and isinstance(world.get("state"), dict):
            st = world["state"]
            res = st.get("resources") or {}
            ap_s = f"AP {res.get('AP', '?')}/{res.get('max_AP', '?')}" if "AP" in res else ""
            allies = st.get("allies") or []
            enemies = st.get("enemies") or []
            hp_s = f"HP {allies[0].get('hp')}/{allies[0].get('max_hp')}" if allies else ""
            en_s = f"{enemies[0].get('name')}({enemies[0].get('hp')})" if enemies else ""
            line = " · ".join(p for p in [f"T{st.get('turn', 1)}", ap_s, hp_s, en_s] if p)
            self._hud_bridge.update_status(phase=phase, status_line=line, clear_fork=not has_pending_confirm)
        elif phase == "battle_info" and isinstance(world.get("battle_info"), dict):
            bi = world["battle_info"]
            line = f"战前准备 · {bi.get('enemy_name', '')} ({bi.get('hp', 0)} HP)"
            self._hud_bridge.update_status(phase=phase, status_line=line, clear_fork=not has_pending_confirm)
        elif phase == "dialog_choice" and isinstance(world.get("dialog"), dict):
            ds = world["dialog"]
            dkind = str(ds.get("kind") or "对话")
            dcount = len(ds.get("options") or [])
            line = f"剧情选项 · {dkind} ({dcount} 项)"
            self._hud_bridge.update_status(phase=phase, status_line=line, clear_fork=not has_pending_confirm)
        elif phase == "cp_select" and isinstance(world.get("cp_state"), dict):
            cp = world["cp_state"]
            line = f"周目CP选择 · 可用 {cp.get('avail_points', 0)} CP"
            self._hud_bridge.update_status(phase=phase, status_line=line, clear_fork=not has_pending_confirm)
        elif phase == "title":
            self._hud_bridge.update_status(
                phase=phase,
                status_line="标题界面 · 等待建档或读档确认",
                clear_fork=False,
            )
        elif phase == "food_ticket" and isinstance(world.get("food"), dict):
            fd = world["food"]
            line = f"食券养成 · T{fd.get('turn', '?')} · 食券 {fd.get('food_ticket', 0)}"
            self._hud_bridge.update_status(phase=phase, status_line=line, clear_fork=not has_pending_confirm)
        elif phase == "strategy_select" and isinstance(world.get("strategy"), dict):
            strat = world["strategy"]
            mode_cn = {
                "preparation": "准备阶段",
                "mission": "作战选关",
                "basecamp": "据点事件",
                "quest_select": "任务选择",
            }.get(str(strat.get("mode") or ""), "大战略")
            dead_pct = float(strat.get("human_dead_pct", 0.0) or 0.0)
            line = f"T{strat.get('turn', '?')} {mode_cn} · 死亡{dead_pct:.1f}% · 食券{strat.get('food_ticket', 0)}"
            self._hud_bridge.update_status(phase=phase, status_line=line, clear_fork=not has_pending_confirm)
        elif phase == "map_explore" and isinstance(world.get("map_explore"), dict):
            me = world["map_explore"]
            mname = str(me.get("map_name") or f"地图#{me.get('map_id', '?')}")
            line = (
                f"地图探索 · {mname} ({me.get('player_x', 0)},{me.get('player_y', 0)}) "
                f"· 金币{me.get('gold', 0)}"
            )
            self._hud_bridge.update_status(phase=phase, status_line=line, clear_fork=not has_pending_confirm)
        elif phase == "quest_map_fork" and isinstance(world.get("map"), dict):
            ms = world["map"]
            sels = list(ms.get("selectable") or [])
            line = f"岔路等待选路 · {ms.get('quest_name', '')} ({len(sels)} 条路)"
            # Preserve agent-authored recommendation metadata or pending confirmation buttons
            if has_pending_confirm:
                self._hud_bridge.update_status(phase=phase, status_line=line)
            else:
                existing_bts = {int(o.get("branch_type", -1)) for o in existing_opts if isinstance(o, dict)}
                new_bts = {int(o.get("branch_type", -1)) for o in sels if isinstance(o, dict)}
                has_rec_meta = any(
                    isinstance(o, dict) and ("recommended" in o or o.get("reason"))
                    for o in existing_opts
                )
                self._hud_bridge.update_status(
                    phase=phase,
                    status_line=line,
                    fork_options=None if (has_rec_meta and existing_bts == new_bts and bool(new_bts)) else sels,
                )
        elif phase == "quest_map" and isinstance(world.get("map"), dict):
            ms = world["map"]
            line = f"推图中 · {ms.get('quest_name', '')} · HP {ms.get('party_hp', '?')}/{ms.get('party_max_hp', '?')}"
            self._hud_bridge.update_status(phase=phase, status_line=line, clear_fork=not has_pending_confirm)
        elif phase == "card_select":
            has_card_opts = any(
                isinstance(o, dict) and str(o.get("kind") or "") == "card_select"
                for o in existing_opts
            )
            self._hud_bridge.update_status(
                phase=phase,
                status_line="宝箱选卡中...",
                clear_fork=not (has_card_opts or has_pending_confirm),
            )
        elif phase == "game_error":
            self._hud_bridge.update_status(
                phase=phase,
                status_line="游戏出现错误弹窗 · 已暂停等待处理",
                clear_fork=False,
            )

    def post_hud_message(
        self,
        text: str,
        kind: str = "commentary",
        title: str = "",
        fork_options: Optional[List[Dict[str, Any]]] = None,
        wait_for_speech: str = "none",
        speech_timeout: float = 6.0,
    ) -> Dict[str, Any]:
        """Push live commentary, post-battle reflection, or confirm-before-act choices to the HUD."""
        bridge = self._get_or_create_hud_bridge()
        res = bridge.post_message(
            text=text,
            kind=kind,
            title=title,
            fork_options=fork_options,
        )
        mode = str(wait_for_speech or "none").strip().lower()
        if mode != "none" and isinstance(res.get("message"), dict):
            msg_id = int(res["message"].get("id", 0))
            res["speech_sync"] = bridge.wait_for_speech(
                msg_id,
                mode=mode,
                timeout=float(speech_timeout),
            )
        return res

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
        self._rules_sent_battle_id = None

    def _check_adapter_process_health(self, *, force: bool = False) -> Optional[Dict[str, Any]]:
        """Query optional live-process health check exposed by the attached adapter."""
        if self._adapter is None:
            return None
        fn = getattr(self._adapter, "check_live_process_health", None)
        if not callable(fn):
            return None
        try:
            res = fn(force=force)
        except TypeError:
            res = fn()
        return res if isinstance(res, dict) else None

    def _classify_non_battle_stop_reason(self) -> str:
        """Distinguish process crash / error dialog / unconsumed command / animation timeout from battle end."""
        health = self._check_adapter_process_health(force=True)
        if isinstance(health, dict):
            if health.get("error_dialog"):
                return f"Game error dialog detected during turn plan: {health['error_dialog']}"
            if health.get("running") is False:
                return "Game process exited during turn plan."
        pending_fn = getattr(self._adapter, "has_pending_command", None)
        if callable(pending_fn) and pending_fn():
            return "Timed out waiting for game to consume previous battle command (command.r10 still pending)."
        anim_fn = getattr(self._adapter, "is_awaiting_animation", None)
        if callable(anim_fn) and anim_fn():
            return "Timed out waiting for battle animation to settle."
        return "Battle ended during turn plan."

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
        # Always record the merged snapshot so repeated observations or validation failures never duplicate events.
        self._prev_raw_state = raw_state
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

        health = self._check_adapter_process_health(force=True)
        if isinstance(health, dict) and (health.get("error_dialog") or health.get("running") is False):
            world = self.observe_world(compact=compact)
            self._rules_sent_battle_id = None
            return {
                "ok": True,
                "in_battle": False,
                "status": self._adapter_outcome_info(),
                "world": world,
                "summary": self.get_session_summary()["summary_text"],
            }

        if not self._adapter.is_in_battle() and advance_to_battle:
            adv_fn = getattr(self._adapter, "advance_to_next_battle", None)
            if callable(adv_fn):
                adv_fn()

        if not self._adapter.is_in_battle():
            world = self.observe_world(compact=compact)
            if world.get("phase") not in ("battle", "animating"):
                self._rules_sent_battle_id = None
            return {
                "ok": True,
                "in_battle": False,
                "status": self._adapter_outcome_info(),
                "world": world,
                "summary": self.get_session_summary()["summary_text"],
            }

        raw_state = self._adapter.read_state()
        enriched = self._merge_and_enrich(raw_state)

        include_rules = (not compact) or (self._rules_sent_battle_id != raw_state.battle_id)
        self._rules_sent_battle_id = raw_state.battle_id

        payload: Dict[str, Any] = {
            "ok": True,
            "in_battle": True,
            "adapter": self._adapter.name,
            "supports_turn_plan": self._adapter.supports_turn_plan(),
            "state": enriched.to_prompt_dict(compact=compact),
        }
        if include_rules:
            payload["game_rules"] = self._adapter.get_game_rules()
        if enriched.screenshot_b64:
            payload["has_screenshot"] = True
        return self._attach_hud_inbox(payload)

    def _run_single_validated_step(
        self,
        cmd: ActionCommand,
    ) -> Dict[str, Any]:
        assert self._adapter is not None

        health = self._check_adapter_process_health(force=True)
        if isinstance(health, dict):
            if health.get("error_dialog"):
                return {
                    "ok": False,
                    "error": f"Game error dialog detected: {health['error_dialog']}",
                    "in_battle": False,
                    "game_error": str(health["error_dialog"]),
                }
            if health.get("running") is False:
                return {
                    "ok": False,
                    "error": "Game process is no longer running.",
                    "in_battle": False,
                    "game_running": False,
                }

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
            health = self._check_adapter_process_health(force=True)
            if isinstance(health, dict) and (health.get("error_dialog") or health.get("running") is False):
                return
            if self._adapter.is_in_battle():
                return
            if anim_fn():
                self._sleep_fn(poll_seconds)
                continue
            if time.monotonic() < pickup_deadline:
                self._sleep_fn(poll_seconds)
                continue
            return

    def _wait_until_post_step_settled(
        self,
        max_wait_seconds: float = 10.0,
        poll_seconds: float = 0.2,
    ) -> Dict[str, Any]:
        """Wait for transient `animating` phases (e.g. enemy turn) to settle into a stable phase."""
        if self._adapter is None:
            return {"ok": False, "phase": "idle", "in_battle": False}

        has_anim_check = callable(getattr(self._adapter, "is_awaiting_animation", None))
        deadline = time.monotonic() + max(0.0, float(max_wait_seconds))
        max_polls = max(5, int(max_wait_seconds / max(0.05, poll_seconds)) + 2)
        idle_streak = 0
        world: Dict[str, Any] = {"ok": True, "phase": "idle", "in_battle": False}

        for _ in range(max_polls):
            world = self.observe_world(
                compact=True,
                wait_seconds=0.0,
                consume_inbox=False,
                full_save_slots=False,
            )
            phase = str(world.get("phase") or "idle")
            if phase == "game_error" or world.get("game_running") is False:
                return world
            if phase == "battle" or phase in _STABLE_NON_BATTLE_PHASES:
                return world
            if phase == "idle":
                if not has_anim_check:
                    return world
                idle_streak += 1
                if idle_streak >= 3:
                    return world
            else:
                # phase == "animating"
                idle_streak = 0

            if time.monotonic() >= deadline:
                return world
            self._sleep_fn(poll_seconds)
        return world

    @staticmethod
    def _normalize_save_slots(slots_data: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize save_slots entries while preserving both adapter native & canonical keys."""
        out = dict(slots_data)
        norm_slots: List[Dict[str, Any]] = []
        for s in list(slots_data.get("slots") or []):
            if not isinstance(s, dict):
                continue
            item = dict(s)
            slot_num = item.get("slot") if item.get("slot") is not None else item.get("slot_index")
            if slot_num is not None and not isinstance(slot_num, bool):
                try:
                    s_int = int(slot_num)
                    item["slot"] = s_int
                    item["slot_index"] = s_int
                except (TypeError, ValueError):
                    pass
            title_val = str(item.get("title") or item.get("title_or_comment") or "")
            item["title"] = title_val
            item["title_or_comment"] = title_val
            norm_slots.append(item)
        out["slots"] = norm_slots
        return out

    @staticmethod
    def _normalize_cp_state(cp_data: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize cp_state options so both `selected`/`is_selected` and `enabled`/`is_enabled` work."""
        out = dict(cp_data)
        active = bool(out.get("awaiting_cp") or out.get("active"))
        out["awaiting_cp"] = active
        out["active"] = active
        norm_opts: List[Dict[str, Any]] = []
        for opt in list(cp_data.get("options") or []):
            if not isinstance(opt, dict):
                continue
            item = dict(opt)
            sel = bool(item["is_selected"] if "is_selected" in item else item.get("selected", False))
            ena = bool(item["is_enabled"] if "is_enabled" in item else item.get("enabled", True))
            item["selected"] = sel
            item["is_selected"] = sel
            item["enabled"] = ena
            item["is_enabled"] = ena
            norm_opts.append(item)
        out["options"] = norm_opts
        return out

    @staticmethod
    def _compact_save_slots(normalized: Dict[str, Any]) -> Dict[str, Any]:
        """Compress `save_slots` to a lightweight summary for high-frequency compact observations."""
        slots = [s for s in (normalized.get("slots") or []) if isinstance(s, dict)]
        occupied_slots = normalized.get("occupied_slots")
        if isinstance(occupied_slots, list):
            occupied_count = len(occupied_slots)
        else:
            occupied_count = sum(1 for s in slots if s.get("exists"))

        raw_empty = normalized.get("empty_slots")
        if isinstance(raw_empty, list):
            empty_slots = list(raw_empty[:5])
        else:
            empty_slots = [
                s["slot_index"]
                for s in slots
                if not s.get("exists") and "slot_index" in s
            ][:5]

        summary: Dict[str, Any] = {
            "seq": normalized.get("seq", 0),
            "can_save": normalized.get("can_save"),
            "can_load": normalized.get("can_load"),
            "first_empty_slot": normalized.get("first_empty_slot", -1),
            "current_turn": normalized.get("current_turn", 0),
            "occupied_count": occupied_count,
            "empty_slots": empty_slots,
        }
        for key in ("current_phase", "last_op_seq", "last_op_ok"):
            if key in normalized:
                summary[key] = normalized[key]
        return summary

    @staticmethod
    def _compact_party_state(
        party: Optional[Dict[str, Any]],
        *,
        compact: bool = True,
        max_pool: int = 24,
    ) -> Optional[Dict[str, Any]]:
        """Compress large Rance 10 party/pool payloads when `compact=True` while preserving tactical value."""
        if not isinstance(party, dict) or not compact:
            return party

        out = dict(party)

        raw_bonuses = list(party.get("bonuses") or [])
        bonus_avail_pts = int(party.get("bonus_avail_pts", 0) or 0)
        if bonus_avail_pts == 0 and raw_bonuses:
            out["bonuses"] = [
                b for b in raw_bonuses if isinstance(b, dict) and (b.get("is_use") or b.get("is_enable"))
            ]
            out["bonuses_total"] = len(raw_bonuses)

        raw_pool = [c for c in (party.get("pool") or []) if isinstance(c, dict)]
        if len(raw_pool) > max_pool:
            adv_elems = {str(e) for e in (party.get("advantage_elements") or []) if e}

            def _card_key(card: Dict[str, Any], idx: int) -> str:
                cid = str(card.get("card_id") or "").strip()
                return cid if cid else f"__idx_{idx}"

            def _max_heal_pct(card: Dict[str, Any]) -> int:
                best = 0
                for sk in card.get("skills") or []:
                    if isinstance(sk, dict):
                        hp_pct = int(sk.get("heal_pct", 0) or 0)
                        if hp_pct > best:
                            best = hp_pct
                return best

            def _atk_sort_key(item: tuple[int, Dict[str, Any]]) -> tuple[int, int, int]:
                _, c = item
                return (int(c.get("atk", 0) or 0), int(c.get("star", 0) or 0), int(c.get("hp", 0) or 0))

            indexed = list(enumerate(raw_pool))
            selected: List[Dict[str, Any]] = []
            seen_keys: set[str] = set()

            def _add_card(idx: int, card: Dict[str, Any]) -> None:
                if len(selected) >= max_pool:
                    return
                k = _card_key(card, idx)
                if k in seen_keys:
                    return
                seen_keys.add(k)
                selected.append(card)

            # 1. High-ATK cards matching dungeon advantage elements
            if adv_elems:
                adv_cards = [it for it in indexed if str(it[1].get("element") or "") in adv_elems]
                adv_cards.sort(key=_atk_sort_key, reverse=True)
                for idx, card in adv_cards[:8]:
                    _add_card(idx, card)

            # 2. Healer cards (highest heal_pct / ATK)
            heal_cards = [it for it in indexed if _max_heal_pct(it[1]) > 0]
            heal_cards.sort(
                key=lambda it: (
                    _max_heal_pct(it[1]),
                    int(it[1].get("atk", 0) or 0),
                    int(it[1].get("hp", 0) or 0),
                ),
                reverse=True,
            )
            for idx, card in heal_cards[:4]:
                _add_card(idx, card)

            # 3. Highest-ATK representative per organization (org_id)
            best_by_org: Dict[int, tuple[int, Dict[str, Any]]] = {}
            for idx, card in indexed:
                oid = int(card.get("org_id", 0) or 0)
                if oid <= 0:
                    continue
                cur = best_by_org.get(oid)
                if cur is None or _atk_sort_key((idx, card)) > _atk_sort_key(cur):
                    best_by_org[oid] = (idx, card)
            for idx, card in sorted(best_by_org.values(), key=_atk_sort_key, reverse=True):
                _add_card(idx, card)

            # 4. Global top-ATK cards to fill up to max_pool
            for idx, card in sorted(indexed, key=_atk_sort_key, reverse=True):
                if len(selected) >= max_pool:
                    break
                _add_card(idx, card)

            out["pool"] = selected
            out["pool_total_count"] = len(raw_pool)
            out["pool_truncated"] = True

        return out

    def _attach_save_slots(
        self,
        payload: Dict[str, Any],
        *,
        compact_slots: bool = False,
    ) -> Dict[str, Any]:
        """Attach save slot metadata (full or compact summary) when adapter exposes `read_save_slots()`."""
        if self._adapter is None:
            return payload
        read_slots = getattr(self._adapter, "read_save_slots", None)
        slots_data = read_slots() if callable(read_slots) else None
        if isinstance(slots_data, dict) and slots_data:
            normalized = self._normalize_save_slots(slots_data)
            payload["save_slots"] = self._compact_save_slots(normalized) if compact_slots else normalized
        return payload

    def observe_world(
        self,
        compact: bool = True,
        wait_seconds: float = 0.0,
        consume_inbox: bool = True,
        full_save_slots: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Unified observation across battle, card select, battle info, dialog, CP, title, quest map, and result."""
        if self._adapter is None:
            return {"ok": False, "error": "No game attached. Call attach_game(adapter=...) first."}

        def _should_compact_slots(phase_name: str) -> bool:
            if not compact or phase_name == "title":
                return False
            if full_save_slots is not None:
                return not bool(full_save_slots)
            # Keep full slot details for internal slot-lookup probes (`consume_inbox=False`), compact for MCP calls.
            return bool(consume_inbox)

        deadline = time.monotonic() + max(0.0, min(15.0, float(wait_seconds)))
        while True:
            health = self._check_adapter_process_health(force=True)
            if isinstance(health, dict):
                if health.get("error_dialog"):
                    res: Dict[str, Any] = {
                        "ok": True,
                        "phase": "game_error",
                        "in_battle": False,
                        "game_running": bool(health.get("running", True)),
                        "game_error": str(health["error_dialog"]),
                    }
                    self._sync_hud_world(res)
                    return self._attach_hud_inbox(res, consume_inbox=consume_inbox)
                if health.get("running") is False:
                    res = {
                        "ok": True,
                        "phase": "idle",
                        "in_battle": False,
                        "game_running": False,
                    }
                    return self._attach_hud_inbox(res, consume_inbox=consume_inbox)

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
                self._attach_save_slots(res, compact_slots=_should_compact_slots("battle"))
                self._sync_hud_world(res)
                return self._attach_hud_inbox(res, consume_inbox=consume_inbox)

            read_card = getattr(self._adapter, "read_card_select", None)
            cs = read_card() if callable(read_card) else None
            if cs:
                annotated_cs = _annotate_card_select(cs)
                res = {
                    "ok": True,
                    "phase": "card_select",
                    "in_battle": False,
                    "card_select": annotated_cs,
                }
                self._attach_save_slots(res, compact_slots=_should_compact_slots("card_select"))
                self._sync_hud_world(res)
                return self._attach_hud_inbox(res, consume_inbox=consume_inbox)

            read_bi = getattr(self._adapter, "read_battle_info", None)
            bi = read_bi() if callable(read_bi) else None
            if bi:
                read_party = getattr(self._adapter, "read_party_state", None)
                raw_party = read_party() if callable(read_party) else None
                res = {
                    "ok": True,
                    "phase": "battle_info",
                    "in_battle": False,
                    "battle_info": bi,
                    "party": self._compact_party_state(raw_party, compact=compact),
                }
                self._attach_save_slots(res, compact_slots=_should_compact_slots("battle_info"))
                self._sync_hud_world(res)
                return self._attach_hud_inbox(res, consume_inbox=consume_inbox)

            read_dialog = getattr(self._adapter, "read_dialog_state", None)
            ds = read_dialog() if callable(read_dialog) else None
            if isinstance(ds, dict) and (ds.get("awaiting_dialog") or ds.get("active")):
                norm_ds = dict(ds)
                norm_ds["awaiting_dialog"] = True
                norm_ds["active"] = True
                res = {
                    "ok": True,
                    "phase": "dialog_choice",
                    "in_battle": False,
                    "dialog": norm_ds,
                }
                self._attach_save_slots(res, compact_slots=_should_compact_slots("dialog_choice"))
                self._sync_hud_world(res)
                return self._attach_hud_inbox(res, consume_inbox=consume_inbox)

            read_cp = getattr(self._adapter, "read_cp_state", None)
            cp = read_cp() if callable(read_cp) else None
            if isinstance(cp, dict) and (cp.get("awaiting_cp") or cp.get("active")):
                res = {
                    "ok": True,
                    "phase": "cp_select",
                    "in_battle": False,
                    "cp_state": self._normalize_cp_state(cp),
                }
                self._attach_save_slots(res, compact_slots=_should_compact_slots("cp_select"))
                self._sync_hud_world(res)
                return self._attach_hud_inbox(res, consume_inbox=consume_inbox)

            read_title = getattr(self._adapter, "read_title_state", None)
            ts = read_title() if callable(read_title) else None
            if isinstance(ts, dict) and (ts.get("awaiting_title") or ts.get("active")):
                norm_ts = dict(ts)
                norm_ts["awaiting_title"] = True
                norm_ts["active"] = True
                res = {
                    "ok": True,
                    "phase": "title",
                    "in_battle": False,
                    "title": norm_ts,
                }
                self._attach_save_slots(res, compact_slots=_should_compact_slots("title"))
                self._sync_hud_world(res)
                return self._attach_hud_inbox(res, consume_inbox=consume_inbox)

            read_food = getattr(self._adapter, "read_food_state", None)
            fd = read_food() if callable(read_food) else None
            if isinstance(fd, dict) and (fd.get("awaiting_food") or fd.get("active")):
                norm_fd = dict(fd)
                norm_fd["awaiting_food"] = True
                norm_fd["active"] = True
                res = {
                    "ok": True,
                    "phase": "food_ticket",
                    "in_battle": False,
                    "food": norm_fd,
                }
                self._attach_save_slots(res, compact_slots=_should_compact_slots("food_ticket"))
                self._sync_hud_world(res)
                return self._attach_hud_inbox(res, consume_inbox=consume_inbox)

            read_strategy = getattr(self._adapter, "read_strategy_state", None)
            strat = read_strategy() if callable(read_strategy) else None
            if isinstance(strat, dict) and (strat.get("awaiting_strategy") or strat.get("active")):
                norm_strat = dict(strat)
                norm_strat["awaiting_strategy"] = True
                norm_strat["active"] = True
                res = {
                    "ok": True,
                    "phase": "strategy_select",
                    "in_battle": False,
                    "strategy": norm_strat,
                }
                self._attach_save_slots(res, compact_slots=_should_compact_slots("strategy_select"))
                self._sync_hud_world(res)
                return self._attach_hud_inbox(res, consume_inbox=consume_inbox)

            read_map_explore = getattr(self._adapter, "read_map_explore_state", None)
            me = read_map_explore() if callable(read_map_explore) else None
            if isinstance(me, dict) and (me.get("awaiting_explore") or me.get("active")):
                norm_me = dict(me)
                norm_me["awaiting_explore"] = True
                norm_me["active"] = True
                res = {
                    "ok": True,
                    "phase": "map_explore",
                    "in_battle": False,
                    "map_explore": norm_me,
                }
                self._attach_save_slots(res, compact_slots=_should_compact_slots("map_explore"))
                self._sync_hud_world(res)
                return self._attach_hud_inbox(res, consume_inbox=consume_inbox)

            read_map = getattr(self._adapter, "read_map_state", None)
            ms = read_map() if callable(read_map) else None
            if ms:
                read_party = getattr(self._adapter, "read_party_state", None)
                raw_party = read_party() if callable(read_party) else None
                selectable = ms.get("selectable") or []
                map_phase = "quest_map_fork" if len(selectable) >= 2 else "quest_map"
                res = {
                    "ok": True,
                    "phase": map_phase,
                    "in_battle": False,
                    "map": ms,
                    "party": self._compact_party_state(raw_party, compact=compact),
                }
                self._attach_save_slots(res, compact_slots=_should_compact_slots(map_phase))
                self._sync_hud_world(res)
                return self._attach_hud_inbox(res, consume_inbox=consume_inbox)

            read_res = getattr(self._adapter, "read_battle_result", None)
            br = read_res() if callable(read_res) else None
            if br:
                res = {
                    "ok": True,
                    "phase": "battle_result",
                    "in_battle": False,
                    "battle_result": br,
                }
                self._attach_save_slots(res, compact_slots=_should_compact_slots("battle_result"))
                return self._attach_hud_inbox(res, consume_inbox=consume_inbox)

            if time.monotonic() >= deadline:
                anim_fn = getattr(self._adapter, "is_awaiting_animation", None)
                idle_phase = "animating" if (callable(anim_fn) and anim_fn()) else "idle"
                res = {
                    "ok": True,
                    "phase": idle_phase,
                    "in_battle": False,
                }
                self._attach_save_slots(res, compact_slots=_should_compact_slots(idle_phase))
                return self._attach_hud_inbox(res, consume_inbox=consume_inbox)
            self._sleep_fn(0.2)

    def _read_adapter_save_cmd_seq(self) -> Optional[int]:
        """Read latest save/world command seq from either Rance 10 or RPG Maker adapter."""
        if self._adapter is None:
            return None
        for attr in ("_last_save_cmd_seq", "_last_world_cmd_seq"):
            raw = getattr(self._adapter, attr, None)
            if isinstance(raw, int) and not isinstance(raw, bool):
                return raw
        return None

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
        say: str = "",
        say_kind: str = "status",
        wait_for_speech: str = "finished",
        speech_timeout: float = 6.0,
        fast_forward_max_tiles: int = 0,
        title_action: Optional[str] = None,
        toggle_indices: Optional[List[int]] = None,
        confirm: bool = True,
        option_index: int = 0,
        slot: int = -1,
        confirmed: bool = False,
        auto_skip_unread: Optional[bool] = None,
        quest_index: int = -1,
        quest_id: int = 0,
        food_op: str = "pick_card",
        card_index: int = -1,
        explore_action: str = "interact_event",
        event_id: int = 0,
        x: int = -1,
        y: int = -1,
        world_enabled: bool = False,
        story_advance: str = "manual",
        story_choices: str = "manual",
        allow_map_explore: bool = False,
    ) -> Dict[str, Any]:
        """Execute a non-battle dungeon/prep/campaign action with optional Speak-Then-Act and fast-forward.

        Supported actions: `start_battle`, `advance_map`, `pick_card`, `apply_party_ops`,
        `set_auto_result`, `fast_forward`, `title_action`, `cp_select`, `dialog_choice`,
        `save_game`, `load_game`, `refresh_saves`, `set_auto_skip_unread`,
        `select_quest`, `food_action`, `explore_map`, `set_world_config`.
        """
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

        # Hard confirmation gate for save/load before any side effect or speech (strict bool/int checks)
        if action in ("save_game", "load_game"):
            if confirmed is not True or isinstance(slot, bool) or not isinstance(slot, int) or slot < 0:
                return {
                    "ok": False,
                    "error": "Save/Load requires explicit player confirmation (confirmed=True) and valid slot.",
                }

        if action == "title_action":
            t_act = str(title_action or "").strip()
            if t_act not in _VALID_TITLE_ACTIONS:
                return {
                    "ok": False,
                    "error": f"Invalid title_action '{t_act}'. Expected one of {sorted(_VALID_TITLE_ACTIONS)}.",
                }

        if action == "select_quest":
            if isinstance(quest_index, bool) or not isinstance(quest_index, int) or quest_index < 0:
                return {
                    "ok": False,
                    "error": "select_quest requires a non-negative integer `quest_index`.",
                }
            if isinstance(quest_id, bool) or not isinstance(quest_id, int):
                return {
                    "ok": False,
                    "error": "select_quest requires an integer `quest_id`.",
                }

        if action == "food_action":
            norm_food_op = str(food_op or "").strip()
            if norm_food_op not in _VALID_FOOD_OPS:
                return {
                    "ok": False,
                    "error": f"Invalid food_op '{norm_food_op}'. Expected one of {sorted(_VALID_FOOD_OPS)}.",
                }
            if norm_food_op == "pick_card" and (
                isinstance(card_index, bool) or not isinstance(card_index, int) or card_index < 0
            ):
                return {
                    "ok": False,
                    "error": "food_action with food_op='pick_card' requires a non-negative integer `card_index`.",
                }

        if action == "explore_map":
            norm_exp = str(explore_action or "").strip()
            if norm_exp not in _VALID_EXPLORE_ACTIONS:
                return {
                    "ok": False,
                    "error": (
                        f"Invalid explore_action '{norm_exp}'. "
                        f"Expected one of {sorted(_VALID_EXPLORE_ACTIONS)}."
                    ),
                }
            if norm_exp == "interact_event" and (
                isinstance(event_id, bool) or not isinstance(event_id, int) or event_id <= 0
            ):
                return {
                    "ok": False,
                    "error": "explore_map with explore_action='interact_event' requires integer `event_id > 0`.",
                }
            if norm_exp == "move_to" and (
                isinstance(x, bool)
                or not isinstance(x, int)
                or x < 0
                or isinstance(y, bool)
                or not isinstance(y, int)
                or y < 0
            ):
                return {
                    "ok": False,
                    "error": "explore_map with explore_action='move_to' requires non-negative integers `x >= 0` and `y >= 0`.",
                }

        if action == "set_world_config":
            norm_sa = str(story_advance or "manual").strip()
            norm_sc = str(story_choices or "manual").strip()
            if norm_sa not in _VALID_STORY_ADVANCE:
                return {
                    "ok": False,
                    "error": f"Invalid story_advance '{norm_sa}'. Expected one of {sorted(_VALID_STORY_ADVANCE)}.",
                }
            if norm_sc not in _VALID_STORY_CHOICES:
                return {
                    "ok": False,
                    "error": f"Invalid story_choices '{norm_sc}'. Expected one of {sorted(_VALID_STORY_CHOICES)}.",
                }

        speech_sync: Optional[Dict[str, Any]] = None
        if say and say.strip():
            bridge = self._get_or_create_hud_bridge()
            post_res = bridge.post_message(say.strip(), kind=say_kind or "status")
            msg_id = int((post_res.get("message") or {}).get("id", 0))
            speech_sync = bridge.wait_for_speech(
                msg_id,
                mode=wait_for_speech,
                timeout=float(speech_timeout),
            )
            if speech_sync.get("reason") in ("paused", "user_interrupted"):
                world_now = self.observe_world(compact=True, wait_seconds=0.0)
                return {
                    "ok": True,
                    "action": action,
                    "interrupted": True,
                    "speech_sync": speech_sync,
                    "world": world_now,
                }

        if auto_result is not None:
            sync_fn = getattr(self._adapter, "set_auto_advance_result", None)
            if callable(sync_fn):
                sync_fn(bool(auto_result))

        if auto_skip_summary is not None:
            skip_fn = getattr(self._adapter, "set_auto_skip_summary", None)
            if callable(skip_fn):
                skip_fn(bool(auto_skip_summary))

        if auto_skip_unread is not None and action != "set_auto_skip_unread":
            unread_fn = getattr(self._adapter, "set_auto_skip_unread", None)
            if callable(unread_fn):
                unread_fn(bool(auto_skip_unread))

        parsed_ops: List[tuple[int, int, str]] = []
        for op in party_ops or []:
            if isinstance(op, (list, tuple)) and len(op) >= 3:
                try:
                    parsed_ops.append((int(op[0]), int(op[1]), str(op[2])))
                except (TypeError, ValueError) as err:
                    return {"ok": False, "error": f"Invalid party_ops entry {op!r}: {err}"}

        pre_save_phase: Optional[str] = None
        pre_save_cmd_seq: Optional[int] = None
        if action in ("save_game", "load_game"):
            pre_save_cmd_seq = self._read_adapter_save_cmd_seq()
            if action == "load_game":
                pre_world = self.observe_world(
                    compact=True,
                    wait_seconds=0.0,
                    consume_inbox=False,
                    full_save_slots=False,
                )
                pre_save_phase = str(pre_world.get("phase") or "idle")

        ok = False
        action_error: Optional[str] = None
        action_supported: Optional[bool] = None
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
        elif action == "title_action":
            fn = getattr(self._adapter, "execute_title_action", None)
            ok = bool(fn(seq, str(title_action))) if callable(fn) else False
        elif action == "cp_select":
            fn = getattr(self._adapter, "execute_cp_ops", None)
            indices = [int(i) for i in (toggle_indices or [])]
            ok = bool(fn(seq, indices, confirm=bool(confirm))) if callable(fn) else False
        elif action == "dialog_choice":
            fn = getattr(self._adapter, "execute_dialog_choice", None)
            ok = bool(fn(seq, int(option_index))) if callable(fn) else False
        elif action == "save_game":
            fn = getattr(self._adapter, "execute_save_op", None)
            ok = bool(fn(seq, "save", int(slot), confirmed=True)) if callable(fn) else False
        elif action == "load_game":
            fn = getattr(self._adapter, "execute_save_op", None)
            ok = bool(fn(seq, "load", int(slot), confirmed=True)) if callable(fn) else False
        elif action == "refresh_saves":
            fn = getattr(self._adapter, "execute_save_op", None)
            safe_slot = 0 if (isinstance(slot, bool) or not isinstance(slot, int) or slot < 0) else slot
            ok = bool(fn(seq, "refresh", safe_slot, confirmed=False)) if callable(fn) else False
        elif action == "set_auto_skip_unread":
            if auto_skip_unread is None:
                return {"ok": False, "error": "set_auto_skip_unread requires boolean `auto_skip_unread`."}
            fn = getattr(self._adapter, "set_auto_skip_unread", None)
            ok = bool(fn(bool(auto_skip_unread))) if callable(fn) else False
        elif action == "select_quest":
            fn = getattr(self._adapter, "execute_strategy_select", None)
            ok = bool(fn(seq, int(quest_index), int(quest_id))) if callable(fn) else False
        elif action == "food_action":
            fn = getattr(self._adapter, "execute_food_action", None)
            norm_food_op = str(food_op or "").strip()
            target_card_idx = int(card_index) if norm_food_op == "pick_card" else -1
            ok = bool(fn(seq, norm_food_op, target_card_idx)) if callable(fn) else False
        elif action == "explore_map":
            fn = getattr(self._adapter, "execute_map_explore_action", None)
            norm_exp = str(explore_action or "").strip()
            ok = (
                bool(fn(seq, norm_exp, event_id=int(event_id), x=int(x), y=int(y)))
                if callable(fn)
                else False
            )
        elif action == "set_world_config":
            fn = getattr(self._adapter, "set_world_config", None)
            if callable(fn):
                ok = bool(
                    fn(
                        bool(world_enabled),
                        story_advance=str(story_advance or "manual").strip(),
                        story_choices=str(story_choices or "manual").strip(),
                        allow_map_explore=bool(allow_map_explore),
                    )
                )
                action_supported = True
            else:
                ok = True
                action_supported = False
        elif action == "set_auto_result":
            ok = True
        elif action == "fast_forward":
            ok = True
        else:
            return {"ok": False, "error": f"Unknown world action '{action}'."}

        want_full_slots = action in ("save_game", "load_game", "refresh_saves")
        consume_after = action not in (
            "set_auto_skip_unread",
            "set_auto_result",
            "refresh_saves",
            "set_world_config",
        )

        if ok and action in ("save_game", "load_game"):
            sent_cmd_seq = self._read_adapter_save_cmd_seq()
            tracks_cmd_seq = (
                sent_cmd_seq is not None
                and sent_cmd_seq > 0
                and (pre_save_cmd_seq is None or sent_cmd_seq != pre_save_cmd_seq)
            )
            if wait_seconds > 0 and tracks_cmd_seq:
                poll_step = 0.2
                wait_budget = max(0.0, min(15.0, float(wait_seconds)))
                deadline = time.monotonic() + wait_budget
                max_polls = max(2, int(wait_budget / poll_step) + 2)
                for _ in range(max_polls):
                    probe = self.observe_world(
                        compact=True,
                        wait_seconds=0.0,
                        consume_inbox=False,
                        full_save_slots=True,
                    )
                    probe_phase = str(probe.get("phase") or "idle")
                    if probe_phase == "game_error" or probe.get("game_running") is False:
                        break
                    slots_now = probe.get("save_slots")
                    if isinstance(slots_now, dict) and slots_now.get("last_op_seq") == sent_cmd_seq:
                        break
                    if (
                        action == "load_game"
                        and pre_save_phase is not None
                        and probe_phase != pre_save_phase
                        and probe_phase not in ("idle", "animating")
                    ):
                        break
                    if time.monotonic() >= deadline:
                        break
                    self._sleep_fn(poll_step)

            world = self.observe_world(
                compact=True,
                wait_seconds=0.0,
                consume_inbox=consume_after,
                full_save_slots=True,
            )
            slots_final = world.get("save_slots")
            if isinstance(slots_final, dict):
                last_op_seq = slots_final.get("last_op_seq")
                last_op_ok = slots_final.get("last_op_ok")
                if tracks_cmd_seq and last_op_seq == sent_cmd_seq and _is_op_failed(last_op_ok):
                    ok = False
                    action_error = (
                        f"Game engine rejected {action} at current phase "
                        f"(last_op_seq={last_op_seq}, last_op_ok={last_op_ok})."
                    )
                elif not tracks_cmd_seq and _is_op_failed(last_op_ok):
                    ok = False
                    action_error = (
                        f"Game engine rejected {action} at current phase (last_op_ok={last_op_ok})."
                    )
        else:
            if ok and action != "fast_forward" and wait_seconds > 0:
                self._sleep_fn(0.35)
            initial_wait = (
                min(wait_seconds, 1.0) if action == "fast_forward" else (wait_seconds if ok else 0.0)
            )
            world = self.observe_world(
                compact=True,
                wait_seconds=max(0.0, initial_wait),
                consume_inbox=consume_after,
                full_save_slots=want_full_slots,
            )

        ff_limit = int(fast_forward_max_tiles or 0)
        if action == "fast_forward" and ff_limit <= 0:
            ff_limit = 10

        fast_forwarded: List[Dict[str, Any]] = []
        ff_stop_reason: Optional[str] = None
        seen_seqs: set[int] = set()

        if ok and ff_limit > 0:
            map_exec_fn = getattr(self._adapter, "execute_map_selection", None)
            while len(fast_forwarded) < ff_limit:
                if world.get("phase") == "game_error":
                    ff_stop_reason = "game_error"
                    break
                if world.get("game_running") is False:
                    ff_stop_reason = "game_not_running"
                    break
                if world.get("hud_paused"):
                    ff_stop_reason = "hud_paused"
                    break
                if world.get("user_messages"):
                    ff_stop_reason = "user_messages"
                    break
                if world.get("phase") != "quest_map":
                    ff_stop_reason = str(world.get("phase") or "stopped")
                    break
                ms = world.get("map") if isinstance(world.get("map"), dict) else {}
                selectable = list(ms.get("selectable") or [])
                if len(selectable) != 1:
                    ff_stop_reason = "fork_or_non_single_path"
                    break
                tile_seq = int(ms.get("seq", 0))
                if tile_seq > 0 and tile_seq in seen_seqs:
                    ff_stop_reason = "same_seq_stall"
                    break
                seen_seqs.add(tile_seq)
                only_opt = selectable[0]
                bt = int(only_opt.get("branch_type", 0))
                if not callable(map_exec_fn) or not bool(map_exec_fn(tile_seq, bt)):
                    ff_stop_reason = "execute_failed"
                    break
                fast_forwarded.append(
                    {
                        "seq": tile_seq,
                        "branch_type": bt,
                        "label": str(only_opt.get("label") or only_opt.get("desc") or ""),
                    }
                )
                if wait_seconds > 0:
                    self._sleep_fn(0.35)
                world = self.observe_world(
                    compact=True,
                    wait_seconds=min(wait_seconds, 2.5) if wait_seconds > 0 else 0.0,
                    full_save_slots=False,
                )

        result: Dict[str, Any] = {"ok": ok, "action": action, "world": world}
        if action_supported is not None:
            result["supported"] = action_supported
        if action_error is not None:
            result["error"] = action_error
        if speech_sync is not None:
            result["speech_sync"] = speech_sync
        if action == "fast_forward" or int(fast_forward_max_tiles or 0) > 0:
            result["fast_forwarded"] = fast_forwarded
            result["fast_forward_count"] = len(fast_forwarded)
            if ff_stop_reason is not None:
                result["fast_forward_stop_reason"] = ff_stop_reason
        return result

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
        wait_for_speech: str = "started",
        speech_timeout: float = 5.0,
    ) -> Dict[str, Any]:
        """Execute an ordered sequence of actions for the current turn with per-step live re-validation.

        When `reasoning` is provided and the desktop pet HUD is online, announces commentary first
        and waits according to `wait_for_speech` ('started'/'finished'/'none') before acting.
        Waits cleanly across transient `animating` enemy-turn frames instead of misreporting battle end.
        """
        if self._adapter is None:
            return {"ok": False, "error": "No game attached. Call attach_game(adapter=...) first."}
        if not steps:
            return {"ok": False, "error": "steps must be a non-empty list of action dicts."}

        supports_plan = bool(self._adapter.supports_turn_plan())
        max_steps = self.config.engine.max_plan_steps if supports_plan else 1
        trimmed_steps = steps[:max_steps]
        truncated_for_single_step = (not supports_plan) and len(steps) > 1
        executed_trace: List[Dict[str, Any]] = []
        stopped_reason: Optional[str] = None
        initial_turn: Optional[int] = None
        initial_active_actor: Optional[str] = None
        speech_sync: Optional[Dict[str, Any]] = None
        announced_before = False

        if self._hud_bridge is not None and reasoning.strip():
            turn_hint = getattr(self._prev_raw_state, "turn", None)
            title = f"T{turn_hint} 连招" if turn_hint else "战况连招"
            post_res = self._hud_bridge.post_message(
                reasoning.strip(),
                kind="commentary",
                title=title,
            )
            announced_before = True
            msg_id = int((post_res.get("message") or {}).get("id", 0))
            if msg_id > 0:
                speech_sync = self._hud_bridge.wait_for_speech(
                    msg_id,
                    mode=wait_for_speech,
                    timeout=float(speech_timeout),
                )
                if speech_sync.get("reason") in ("paused", "user_interrupted"):
                    obs_int = self.observe_battle(compact=compact)
                    reason_text = (
                        "HUD paused during speech sync; aborted turn plan before executing."
                        if speech_sync.get("reason") == "paused"
                        else "User interrupted during speech sync; aborted turn plan before executing."
                    )
                    int_payload: Dict[str, Any] = {
                        "ok": True,
                        "interrupted": True,
                        "plan_reasoning": reasoning,
                        "steps_requested": len(trimmed_steps),
                        "steps_executed": 0,
                        "trace": [],
                        "stopped_reason": reason_text,
                        "speech_sync": speech_sync,
                        "observation": obs_int,
                    }
                    int_payload = self._attach_hud_inbox(int_payload)
                    obs_msgs = obs_int.get("user_messages") or (
                        (obs_int.get("world") or {}).get("user_messages")
                        if isinstance(obs_int.get("world"), dict)
                        else None
                    )
                    if obs_msgs and "user_messages" not in int_payload:
                        int_payload["user_messages"] = obs_msgs
                    if obs_int.get("hud_paused") or (
                        isinstance(obs_int.get("world"), dict) and obs_int["world"].get("hud_paused")
                    ):
                        int_payload["hud_paused"] = True
                    return int_payload

        self._plans_executed += 1
        settled_after_exit = False

        for idx, raw_step in enumerate(trimmed_steps):
            health = self._check_adapter_process_health(force=True)
            if isinstance(health, dict) and (health.get("error_dialog") or health.get("running") is False):
                settled_after_exit = True
                stopped_reason = self._classify_non_battle_stop_reason()
                break

            if not self._adapter.is_in_battle():
                if executed_trace:
                    self._wait_until_post_step_settled(max_wait_seconds=10.0)
                if not self._adapter.is_in_battle():
                    settled_after_exit = True
                    stopped_reason = self._classify_non_battle_stop_reason()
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
            curr_active = _active_actor_key(curr_raw)
            if initial_turn is None:
                initial_turn = curr_raw.turn
                initial_active_actor = curr_active
            elif curr_raw.turn != initial_turn:
                stopped_reason = (
                    f"Turn advanced ({initial_turn} -> {curr_raw.turn}) before step #{idx + 1}; "
                    "stopping so the agent can plan the new turn."
                )
                break
            elif (
                initial_active_actor is not None
                and curr_active is not None
                and curr_active != initial_active_actor
            ):
                stopped_reason = (
                    f"Active actor changed ({initial_active_actor} -> {curr_active}) before step #{idx + 1}; "
                    "stopping so the agent can plan for the next actor."
                )
                break

            step_res = self._run_single_validated_step(cmd)
            if not step_res["ok"]:
                stopped_reason = f"Stopped at step #{idx + 1} ({cmd.action_id}): {step_res['error']}"
                break

            executed_trace.append(step_res)

        if truncated_for_single_step and executed_trace and stopped_reason is None:
            stopped_reason = "Adapter does not support multi-step turn plans; executed 1 step only."

        if executed_trace and not settled_after_exit and not self._adapter.is_in_battle():
            self._wait_until_post_step_settled(max_wait_seconds=10.0)
            if not self._adapter.is_in_battle() and stopped_reason is None:
                post_reason = self._classify_non_battle_stop_reason()
                if post_reason != "Battle ended during turn plan.":
                    stopped_reason = post_reason

        obs = self.observe_battle(compact=compact)
        if self._hud_bridge is not None and executed_trace and not announced_before:
            chain = " → ".join(str(t.get("action_name", t.get("action_id", ""))) for t in executed_trace)
            body = reasoning.strip() if reasoning.strip() else chain
            self._hud_bridge.post_message(
                body,
                kind="commentary",
                title=f"T{initial_turn or '?'} 连招 · {chain}",
            )
        payload: Dict[str, Any] = {
            "ok": len(executed_trace) > 0,
            "plan_reasoning": reasoning,
            "steps_requested": len(trimmed_steps),
            "steps_executed": len(executed_trace),
            "trace": executed_trace,
            "stopped_reason": stopped_reason,
            "observation": obs,
        }
        if speech_sync is not None:
            payload["speech_sync"] = speech_sync
        return self._attach_hud_inbox(payload)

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
