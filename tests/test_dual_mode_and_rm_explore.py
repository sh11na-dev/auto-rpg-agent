"""Comprehensive tests for unified dual-mode automation policy and RPG Maker map exploration."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from adapters.base import BaseAdapter
from core.companion_runner import CompanionRunner, build_arg_parser
from core.config import (
    AppConfig,
    AutomationConfig,
    EngineConfig,
    ResolvedAutomationPolicy,
    load_config,
)
from core.mcp_hud_bridge import MCPHudBridge
from core.mcp_service import BattleSessionService, _STABLE_NON_BATTLE_PHASES
from core.protocol import ActionCommand, AvailableAction, BattleState, Entity
from mcp_server import build_mcp_server


# ---------------------------------------------------------------------------
# Helpers & Contract-Locked Mock RPG Maker Adapter
# ---------------------------------------------------------------------------


class FakeLLMClient:
    """Deterministic scripted LLM client tracking model routing and payloads."""

    def __init__(
        self,
        responses: Optional[List[Any]] = None,
        *,
        fast_model: str = "deepseek-chat",
        smart_model: str = "deepseek-reasoner",
    ) -> None:
        self.fast_model = fast_model
        self.smart_model = smart_model
        self._responses = list(responses or [])
        self.calls: List[Dict[str, Any]] = []

    def chat_json(
        self,
        messages: List[Dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: int = 256,
    ) -> Tuple[Dict[str, Any], int]:
        self.calls.append(
            {
                "model": model or self.fast_model,
                "messages": messages,
                "max_tokens": max_tokens,
            }
        )
        if not self._responses:
            raise RuntimeError("No scripted LLM response left")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class MockRPGMakerWorldAdapter(BaseAdapter):
    """Duck-typed RPG Maker adapter matching the cross-line map_explore/world_config contract."""

    name = "rpgmaker_mvz"

    def __init__(self, bridge_dir: Path) -> None:
        self.bridge_dir = Path(bridge_dir)
        self.bridge_dir.mkdir(parents=True, exist_ok=True)

        self.in_battle = False
        self.is_boss = False
        self.title_state: Optional[Dict[str, Any]] = None
        self.dialog_state: Optional[Dict[str, Any]] = None
        self.strategy_state: Optional[Dict[str, Any]] = None
        self.map_explore_state: Optional[Dict[str, Any]] = None
        self.map_state: Optional[Dict[str, Any]] = None
        self.battle_result: Optional[Dict[str, Any]] = None
        self.save_slots: Optional[Dict[str, Any]] = None

        self.world_configs: List[Dict[str, Any]] = []
        self.calls: List[Tuple[str, Any]] = []

    def attach(self) -> bool:
        return True

    def is_in_battle(self) -> bool:
        return self.in_battle

    def supports_turn_plan(self) -> bool:
        return True

    def read_state(self) -> BattleState:
        return BattleState(
            battle_id="rm_b1",
            turn=1,
            is_boss_battle=self.is_boss,
            allies=[Entity(id="actor_1", name="勇者", side="ally", hp=120, max_hp=150)],
            enemies=[
                Entity(
                    id="enemy_0",
                    name="森林史莱姆王" if self.is_boss else "绿史莱姆",
                    side="enemy",
                    hp=200,
                    max_hp=200,
                )
            ],
            resources={"AP": 3, "max_AP": 3},
            available_actions=[
                AvailableAction(
                    action_id="attack_1",
                    name="斩击",
                    category="attack",
                    usable=True,
                    cost={"AP": 1},
                    valid_targets=["enemy_0"],
                ),
                AvailableAction(
                    action_id="end_turn",
                    name="结束回合",
                    category="end_turn",
                    usable=True,
                ),
            ],
        )

    def execute(self, command: ActionCommand) -> bool:
        self.calls.append(("execute", command.action_id))
        if command.action_id == "end_turn":
            self.in_battle = False
        return True

    def get_game_rules(self) -> str:
        return "Mock RPG Maker rules"

    def set_world_config(
        self,
        world_enabled: bool,
        story_advance: str = "manual",
        story_choices: str = "manual",
        allow_map_explore: bool = False,
    ) -> bool:
        cfg = {
            "world_enabled": bool(world_enabled),
            "story_advance": story_advance,
            "story_choices": story_choices,
            "allow_map_explore": bool(allow_map_explore),
        }
        self.world_configs.append(cfg)
        self.calls.append(("set_world_config", cfg))
        return True

    def read_title_state(self) -> Optional[Dict[str, Any]]:
        return self.title_state

    def execute_title_action(self, seq: int, action: str) -> bool:
        self.calls.append(("title_action", {"seq": seq, "action": action}))
        self.title_state = None
        return True

    def read_dialog_state(self) -> Optional[Dict[str, Any]]:
        return self.dialog_state

    def execute_dialog_choice(self, seq: int, option_index: int) -> bool:
        self.calls.append(("dialog_choice", {"seq": seq, "option_index": option_index}))
        self.dialog_state = None
        return True

    def read_save_slots(self) -> Optional[Dict[str, Any]]:
        return self.save_slots

    def execute_save_op(self, seq: int, op: str, slot: int, *, confirmed: bool = False) -> bool:
        self.calls.append(("save_op", {"seq": seq, "op": op, "slot": slot, "confirmed": confirmed}))
        if op in ("save", "load") and not confirmed:
            return False
        if op == "load":
            self.title_state = None
        return True

    def read_strategy_state(self) -> Optional[Dict[str, Any]]:
        return self.strategy_state

    def read_map_explore_state(self) -> Optional[Dict[str, Any]]:
        return self.map_explore_state

    def read_map_state(self) -> Optional[Dict[str, Any]]:
        return self.map_state

    def read_battle_result(self) -> Optional[Dict[str, Any]]:
        return self.battle_result

    def execute_map_explore_action(
        self,
        seq: int,
        explore_action: str,
        *,
        event_id: int = 0,
        x: int = -1,
        y: int = -1,
    ) -> bool:
        self.calls.append(
            (
                "map_explore",
                {
                    "seq": seq,
                    "explore_action": explore_action,
                    "event_id": event_id,
                    "x": x,
                    "y": y,
                },
            )
        )
        self.map_explore_state = None
        return True


class MockRance10FlagAdapter(BaseAdapter):
    """Minimal Rance 10 style adapter without `set_world_config` to test story_advance syncing."""

    name = "rance10"

    def __init__(self, bridge_dir: Path) -> None:
        self.bridge_dir = Path(bridge_dir)
        self.bridge_dir.mkdir(parents=True, exist_ok=True)
        self.calls: List[Tuple[str, Any]] = []
        self.map_state: Optional[Dict[str, Any]] = None
        self.dialog_state: Optional[Dict[str, Any]] = None

    def attach(self) -> bool:
        return True

    def is_in_battle(self) -> bool:
        return False

    def read_state(self) -> BattleState:
        raise RuntimeError("not in battle")

    def execute(self, command: ActionCommand) -> bool:
        return True

    def get_game_rules(self) -> str:
        return "Rance10"

    def read_map_state(self) -> Optional[Dict[str, Any]]:
        return self.map_state

    def read_dialog_state(self) -> Optional[Dict[str, Any]]:
        return self.dialog_state

    def set_auto_skip_unread(self, enabled: bool) -> bool:
        self.calls.append(("set_auto_skip_unread", bool(enabled)))
        return True

    def set_auto_skip_summary(self, enabled: bool) -> bool:
        self.calls.append(("set_auto_skip_summary", bool(enabled)))
        return True

    def set_auto_advance_result(self, enabled: bool) -> bool:
        self.calls.append(("set_auto_advance_result", bool(enabled)))
        return True


def _sample_rm_save_slots(
    *,
    can_save: bool = True,
    can_load: bool = True,
    first_empty: int = 1,
    slots: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    return {
        "seq": 10,
        "can_save": can_save,
        "can_load": can_load,
        "first_empty_slot": first_empty,
        "current_turn": 1,
        "slots": slots
        if slots is not None
        else [
            {"slot": 0, "exists": True, "title": "玩家手动档", "turn": 1, "info": "村口"},
            {"slot": 1, "exists": False, "title": "", "turn": 0, "info": ""},
            {"slot": 7, "exists": False, "title": "", "turn": 0, "info": ""},
        ],
    }


def _sample_map_explore(
    *,
    seq: int = 101,
    map_id: int = 2,
    map_name: str = "新手村",
    needs_heal: bool = False,
    can_heal: bool = False,
    events: Optional[List[Dict[str, Any]]] = None,
    exits: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    return {
        "seq": seq,
        "active": True,
        "awaiting_explore": True,
        "map_id": map_id,
        "map_name": map_name,
        "player_x": 8,
        "player_y": 10,
        "player_dir": 2,
        "gold": 350,
        "can_save": True,
        "needs_heal": needs_heal,
        "can_heal_out_of_battle": can_heal,
        "party": [{"name": "勇者", "hp": 40 if needs_heal else 140, "max_hp": 150, "mp": 25, "max_mp": 40}],
        "recent_dialog": ["村长：北边的森林最近有史莱姆出没。"],
        "events": events
        if events is not None
        else [
            {
                "event_id": 5,
                "name": "村长",
                "x": 9,
                "y": 9,
                "distance": 2,
                "reachable": True,
                "trigger": 0,
                "tags": ["npc", "quest"],
                "visited": True,
            },
            {
                "event_id": 12,
                "name": "补给宝箱",
                "x": 11,
                "y": 10,
                "distance": 3,
                "reachable": True,
                "trigger": 0,
                "tags": ["chest"],
                "visited": False,
            },
            {
                "event_id": 99,
                "name": "隔墙机关",
                "x": 20,
                "y": 20,
                "distance": 22,
                "reachable": False,
                "trigger": 0,
                "tags": ["locked"],
                "visited": False,
            },
        ],
        "exits": exits
        if exits is not None
        else [
            {
                "event_id": 20,
                "name": "前往北侧森林",
                "x": 8,
                "y": 1,
                "distance": 9,
                "reachable": True,
                "target_map_id": 3,
                "visited": False,
            }
        ],
    }


def _make_service(adapter: BaseAdapter) -> BattleSessionService:
    cfg = AppConfig(engine=EngineConfig(action_delay_seconds=0.0))
    svc = BattleSessionService(config=cfg, sleep_fn=lambda _: None, allow_world_actions=True)
    svc.attach_existing_adapter(adapter)
    return svc


# ---------------------------------------------------------------------------
# 1. AutomationConfig Presets, Fine-Grained Overrides & YAML Backward Compat
# ---------------------------------------------------------------------------


def test_automation_config_presets_overrides_and_backward_compat_yaml(tmp_path: Path) -> None:
    # 1) Legacy config.yaml without `automation` section loads cleanly with battle_only defaults
    legacy_yaml = tmp_path / "legacy_config.yaml"
    legacy_yaml.write_text("llm:\n  fast_model: gpt-4o-mini\n", encoding="utf-8")
    cfg = load_config(legacy_yaml)
    p_default = cfg.automation.resolve_effective()
    assert p_default.mode == "battle_only"
    assert p_default.story_advance == "manual"
    assert p_default.story_choices == "manual"
    assert p_default.allow_map_explore is False
    assert p_default.map_fork_policy == "manual"
    assert p_default.allow_strategy_select is False
    assert p_default.allow_growth_and_camp is False
    assert p_default.allow_party_management is False
    assert p_default.save_load_policy == "disabled"
    assert p_default.prompt_save_on_turn_change is True
    assert p_default.prompt_save_after_boss is True

    # 2) Full autonomous preset
    p_auto = AutomationConfig(mode="autonomous").resolve_effective()
    assert p_auto.mode == "autonomous"
    assert p_auto.story_advance == "auto_all"
    assert p_auto.story_choices == "auto"
    assert p_auto.allow_map_explore is True
    assert p_auto.map_fork_policy == "auto"
    assert p_auto.allow_strategy_select is True
    assert p_auto.allow_growth_and_camp is True
    assert p_auto.allow_party_management is True
    assert p_auto.save_load_policy == "confirm"

    # 3) Key hybrid preset: autonomous global play, but story & choices strictly left to player
    p_hybrid = AutomationConfig(
        mode="autonomous",
        story_advance="manual",
        story_choices="manual",
    ).resolve_effective()
    assert p_hybrid.mode == "autonomous"
    assert p_hybrid.story_advance == "manual"
    assert p_hybrid.story_choices == "manual"
    assert p_hybrid.allow_map_explore is True
    assert p_hybrid.map_fork_policy == "auto"
    assert p_hybrid.allow_strategy_select is True
    assert p_hybrid.allow_growth_and_camp is True
    assert p_hybrid.save_load_policy == "confirm"

    # 4) Battle-only base with selective overrides
    p_custom = AutomationConfig(
        mode="battle_only",
        allow_map_explore=True,
        story_choices="confirm",
        save_load_policy="auto_dedicated_slot",
        dedicated_save_slot=5,
    ).resolve_effective()
    assert p_custom.mode == "battle_only"
    assert p_custom.allow_map_explore is True
    assert p_custom.story_choices == "confirm"
    assert p_custom.story_advance == "manual"
    assert p_custom.save_load_policy == "auto_dedicated_slot"
    assert p_custom.effective_save_load_policy() == "auto_dedicated_slot"
    assert p_custom.dedicated_save_slot == 5


def test_save_load_auto_dedicated_slot_downgrades_to_confirm_without_valid_slot() -> None:
    for bad_slot in (None, -1, 999, 1200):
        resolved = AutomationConfig(
            mode="autonomous",
            save_load_policy="auto_dedicated_slot",
            dedicated_save_slot=bad_slot,
        ).resolve_effective()
        assert resolved.save_load_policy == "confirm", bad_slot
        assert resolved.effective_save_load_policy() == "confirm", bad_slot

        # Even if ResolvedAutomationPolicy is constructed directly bypassing resolve_effective()
        direct = ResolvedAutomationPolicy(
            mode="autonomous",
            save_load_policy="auto_dedicated_slot",
            dedicated_save_slot=bad_slot,
        )
        assert direct.effective_save_load_policy() == "confirm", bad_slot


# ---------------------------------------------------------------------------
# 2. MCPHudBridge Cleanup & BattleSessionService / MCPServer Contract
# ---------------------------------------------------------------------------


def test_hud_bridge_clears_rpgmaker_world_snapshot_files(tmp_path: Path) -> None:
    bridge = MCPHudBridge(tmp_path)
    rm_files = ("world_state.json", "world_state.tmp", "world_command.json", "world_config.json")
    for fname in rm_files:
        (tmp_path / fname).write_text("{}", encoding="utf-8")

    bridge.clear_stale_interactive_state("游戏未运行")
    for fname in rm_files:
        assert not (tmp_path / fname).exists(), fname


def test_mcp_service_map_explore_priority_validation_and_set_world_config(tmp_path: Path) -> None:
    assert "map_explore" in _STABLE_NON_BATTLE_PHASES

    adapter = MockRPGMakerWorldAdapter(tmp_path / "bridge")
    adapter.save_slots = _sample_rm_save_slots()
    svc = _make_service(adapter)
    hud = MCPHudBridge(adapter.bridge_dir)

    # Priority: strategy_select > map_explore > quest_map > battle_result
    adapter.battle_result = {"seq": 1, "victory": True}
    adapter.map_state = {"seq": 2, "selectable": [{"index": 0, "branch_type": 0, "label": "前进"}]}
    adapter.map_explore_state = _sample_map_explore(seq=3)
    w_me = svc.observe_world(wait_seconds=0.0)
    assert w_me["phase"] == "map_explore"
    assert w_me["map_explore"]["map_name"] == "新手村"
    assert "save_slots" in w_me
    assert w_me["save_slots"]["first_empty_slot"] == 1

    adapter.strategy_state = {"seq": 4, "active": True, "mode": "preparation", "turn": 1, "quests": []}
    assert svc.observe_world(wait_seconds=0.0)["phase"] == "strategy_select"
    adapter.strategy_state = None

    # Parameter validation for explore_map
    assert svc.advance_world(action="explore_map", seq=3, explore_action="bad_op", wait_seconds=0.0)["ok"] is False
    assert (
        svc.advance_world(action="explore_map", seq=3, explore_action="interact_event", event_id=0, wait_seconds=0.0)[
            "ok"
        ]
        is False
    )
    assert (
        svc.advance_world(action="explore_map", seq=3, explore_action="move_to", x=-1, y=2, wait_seconds=0.0)["ok"]
        is False
    )
    assert not any(c[0] == "map_explore" for c in adapter.calls)

    # Valid explore_map calls
    r_ev = svc.advance_world(
        action="explore_map",
        seq=3,
        explore_action="interact_event",
        event_id=12,
        say="去开宝箱！",
        wait_for_speech="none",
        wait_seconds=0.0,
    )
    assert r_ev["ok"] is True
    assert ("map_explore", {"seq": 3, "explore_action": "interact_event", "event_id": 12, "x": -1, "y": -1}) in adapter.calls

    r_mv = svc.advance_world(
        action="explore_map", seq=4, explore_action="move_to", x=5, y=6, wait_seconds=0.0
    )
    assert r_mv["ok"] is True
    assert ("map_explore", {"seq": 4, "explore_action": "move_to", "event_id": 0, "x": 5, "y": 6}) in adapter.calls

    r_heal = svc.advance_world(action="explore_map", seq=5, explore_action="recover_heal", wait_seconds=0.0)
    assert r_heal["ok"] is True
    assert ("map_explore", {"seq": 5, "explore_action": "recover_heal", "event_id": 0, "x": -1, "y": -1}) in adapter.calls

    # set_world_config MUST NOT consume unread HUD inbox messages
    hud.send_user_message("留着别被消费", kind="directive")
    r_cfg = svc.advance_world(
        action="set_world_config",
        world_enabled=True,
        story_advance="manual",
        story_choices="manual",
        allow_map_explore=True,
        wait_seconds=0.0,
    )
    assert r_cfg["ok"] is True
    assert r_cfg["supported"] is True
    assert adapter.world_configs[-1] == {
        "world_enabled": True,
        "story_advance": "manual",
        "story_choices": "manual",
        "allow_map_explore": True,
    }
    unread = hud.poll_user_messages(mark_read=True)
    assert len(unread["messages"]) == 1 and unread["messages"][0]["text"] == "留着别被消费"

    # Unsupported adapter returns ok=True & supported=False harmlessly
    r10_adapter = MockRance10FlagAdapter(tmp_path / "r10_bridge")
    svc_r10 = _make_service(r10_adapter)
    r_unsup = svc_r10.advance_world(action="set_world_config", world_enabled=True, wait_seconds=0.0)
    assert r_unsup["ok"] is True
    assert r_unsup["supported"] is False

    # MCPServer tool pass-through keeps 11 tools and accepts new advance_world args
    server = build_mcp_server(svc)

    async def _call_mcp() -> None:
        tools = await server.list_tools()
        assert len(tools) == 11
        res = await server.call_tool(
            "advance_world",
            {
                "action": "explore_map",
                "seq": 9,
                "explore_action": "recover_heal",
                "wait_seconds": 0.0,
            },
        )
        assert not getattr(res, "isError", False)

    asyncio.run(_call_mcp())
    assert any(c[0] == "map_explore" and c[1]["seq"] == 9 for c in adapter.calls)


# ---------------------------------------------------------------------------
# 3. CompanionRunner Dual-Mode & Fine-Grained Control Tests
# ---------------------------------------------------------------------------


def test_battle_only_mode_never_touches_map_dialog_title_or_save(tmp_path: Path) -> None:
    adapter = MockRPGMakerWorldAdapter(tmp_path / "bridge")
    adapter.save_slots = _sample_rm_save_slots()
    svc = _make_service(adapter)
    llm = FakeLLMClient(
        responses=[({"steps": ["attack_1", "end_turn"], "say": "斩击收掉史莱姆！"}, 120)]
    )
    sleeps: List[float] = []
    runner = CompanionRunner(
        svc,
        llm,
        config=AppConfig(automation=AutomationConfig(mode="battle_only")),
        poll_interval=0.1,
        sleep_fn=sleeps.append,
        log_fn=lambda _: None,
    )

    # 1) Title screen -> waits silently, syncs world_enabled=False
    adapter.title_state = {"seq": 1, "active": True}
    r_title = runner.step_once()
    assert r_title["action"] == "title"
    assert r_title["detail"]["waiting"] is True
    assert adapter.world_configs == [
        {
            "world_enabled": False,
            "story_advance": "manual",
            "story_choices": "manual",
            "allow_map_explore": False,
        }
    ]
    assert not any(c[0] in ("title_action", "save_op") for c in adapter.calls)

    # 2) Map explore -> waits silently & sleeps in run_forever
    adapter.title_state = None
    adapter.map_explore_state = _sample_map_explore(seq=2)
    runner.run_forever(max_ticks=2)
    assert len(sleeps) == 1
    assert not any(c[0] == "map_explore" for c in adapter.calls)

    # 3) Dialog choice -> waits silently
    adapter.map_explore_state = None
    adapter.dialog_state = {"seq": 3, "active": True, "kind": "choice", "options": [{"index": 0, "label": "好"}]}
    r_dlg = runner.step_once()
    assert r_dlg["action"] == "dialog_choice"
    assert r_dlg["detail"]["waiting"] is True
    assert not any(c[0] == "dialog_choice" for c in adapter.calls)

    # 4) Voice save request in battle_only -> refused cleanly, no save_op
    adapter.dialog_state = None
    hud = MCPHudBridge(adapter.bridge_dir)
    hud.send_user_message("存档", kind="directive")
    r_save = runner.step_once()
    assert r_save["action"] == "request_save"
    assert r_save["detail"]["detail"]["reason"] == "save_load_disabled"
    assert not any(c[0] == "save_op" for c in adapter.calls)

    # 5) Combat still works normally!
    adapter.in_battle = True
    r_battle = runner.step_once()
    assert r_battle["action"] == "battle_turn"
    assert ("execute", "attack_1") in adapter.calls
    assert ("execute", "end_turn") in adapter.calls


def test_autonomous_with_manual_story_explores_and_fights_but_waits_on_dialogs(tmp_path: Path) -> None:
    # A) RPG Maker: explores map & fights, but syncs manual story and waits on dialog_choice
    rm_adapter = MockRPGMakerWorldAdapter(tmp_path / "rm_bridge")
    rm_svc = _make_service(rm_adapter)
    policy = AutomationConfig(
        mode="autonomous",
        story_advance="manual",
        story_choices="manual",
    ).resolve_effective()
    llm = FakeLLMClient(
        responses=[
            (
                {
                    "explore_action": "interact_event",
                    "event_id": 12,
                    "x": -1,
                    "y": -1,
                    "next_goal": "开村里的补给宝箱",
                    "say": "先去开旁边的补给宝箱拿物资！",
                },
                180,
            ),
            ({"steps": ["attack_1", "end_turn"], "say": "顺手清掉这只史莱姆！"}, 140),
        ]
    )
    runner = CompanionRunner(
        rm_svc,
        llm,
        automation_policy=policy,
        journal_dir=tmp_path / "journals",
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )

    rm_adapter.map_explore_state = _sample_map_explore(seq=11, map_id=2)
    r_exp = runner.step_once()
    assert r_exp["action"] == "map_explore"
    assert r_exp["detail"]["ok"] is True
    assert r_exp["detail"]["event_id"] == 12
    assert rm_adapter.world_configs == [
        {
            "world_enabled": True,
            "story_advance": "manual",
            "story_choices": "manual",
            "allow_map_explore": True,
        }
    ]
    assert ("map_explore", {"seq": 11, "explore_action": "interact_event", "event_id": 12, "x": -1, "y": -1}) in rm_adapter.calls

    # Dialog choice appears -> MUST silently wait for player to click, ZERO LLM call!
    llm_calls_before_dlg = len(llm.calls)
    rm_adapter.dialog_state = {
        "seq": 12,
        "active": True,
        "kind": "choice",
        "caption": "是否接受村长的委托？",
        "options": [{"index": 0, "label": "接受"}, {"index": 1, "label": "拒绝"}],
    }
    r_dlg = runner.step_once()
    assert r_dlg["action"] == "dialog_choice"
    assert r_dlg["detail"]["waiting"] is True
    assert len(llm.calls) == llm_calls_before_dlg
    assert not any(c[0] == "dialog_choice" for c in rm_adapter.calls)

    # Battle triggers -> fights normally
    rm_adapter.dialog_state = None
    rm_adapter.in_battle = True
    r_bat = runner.step_once()
    assert r_bat["action"] == "battle_turn"
    assert ("execute", "attack_1") in rm_adapter.calls

    # B) Rance 10: autonomous + story_advance="manual" explicitly disables auto_skip_unread & auto_skip_summary
    r10_adapter = MockRance10FlagAdapter(tmp_path / "r10_bridge")
    r10_svc = _make_service(r10_adapter)
    r10_runner = CompanionRunner(
        r10_svc,
        FakeLLMClient(),
        automation_policy=policy,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    r10_runner.step_once()
    assert ("set_auto_skip_unread", False) in r10_adapter.calls
    assert ("set_auto_skip_summary", False) in r10_adapter.calls
    assert ("set_auto_advance_result", True) not in r10_adapter.calls


def test_story_choices_confirm_mode_advises_and_waits_for_player(tmp_path: Path) -> None:
    adapter = MockRPGMakerWorldAdapter(tmp_path / "bridge")
    svc = _make_service(adapter)
    hud = MCPHudBridge(adapter.bridge_dir)
    policy = AutomationConfig(
        mode="autonomous",
        story_choices="confirm",
    ).resolve_effective()
    llm = FakeLLMClient(
        responses=[
            ({"option_index": 1, "reason": "先了解情报更稳", "say": "这里建议选询问细节，先摸清情报，行吗？"}, 110)
        ]
    )
    runner = CompanionRunner(
        svc,
        llm,
        automation_policy=policy,
        journal_dir=tmp_path / "j",
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )

    adapter.dialog_state = {
        "seq": 31,
        "active": True,
        "kind": "story",
        "caption": "旅人向你搭话",
        "options": [{"index": 0, "label": "直接离开"}, {"index": 1, "label": "询问细节"}],
    }
    r1 = runner.step_once()
    assert r1["action"] == "dialog_choice"
    assert r1["detail"]["waiting"] is True
    assert r1["detail"]["policy"] == "confirm"
    assert runner.pending_dialog_confirm is not None
    assert not any(c[0] == "dialog_choice" for c in adapter.calls)

    # Player confirms via spoken "听你的"
    hud.send_user_message("听你的", kind="directive")
    r2 = runner.step_once()
    assert r2["action"] == "dialog_confirm"
    assert r2["detail"]["option_index"] == 1
    assert ("dialog_choice", {"seq": 31, "option_index": 1}) in adapter.calls


def test_full_autonomous_rpgmaker_closed_loop_and_explore_fallbacks(tmp_path: Path) -> None:
    jdir = tmp_path / "campaigns"
    adapter = MockRPGMakerWorldAdapter(tmp_path / "bridge")
    adapter.save_slots = _sample_rm_save_slots(first_empty=1)
    svc = _make_service(adapter)
    hud = MCPHudBridge(adapter.bridge_dir)

    llm = FakeLLMClient(
        responses=[
            # 1) Map explore step 1 on new map_id=2 -> routed to smart_model; LLM outputs unreachable event 99 -> fallback to nearest unvisited event 12!
            ({"explore_action": "interact_event", "event_id": 99, "x": -1, "y": -1, "next_goal": "乱指", "say": "乱说"}, 210),
            # 2) Map explore step 2 on same map_id=2 -> routed to fast_model -> chooses exit 20
            ({"explore_action": "interact_event", "event_id": 20, "x": -1, "y": -1, "next_goal": "去北侧森林", "say": "物资拿齐了，去北侧森林探索！"}, 140),
            # 3) Dialog choice on forest entry -> auto decision
            ({"option_index": 0, "reason": "推进主线", "say": "这里选深入森林探查源头！"}, 120),
            # 4) Map explore step 3 on new map_id=3 with low HP -> recover_heal
            ({"explore_action": "recover_heal", "event_id": 0, "x": -1, "y": -1, "next_goal": "先回复状态", "say": "血量偏低，先战外回口血再往前探！"}, 160),
            # 5) BOSS battle turn -> smart_model
            ({"steps": ["attack_1", "end_turn"], "say": "全力一击拿下史莱姆王！"}, 260),
            # 6) BOSS post-battle review
            ({"say": "漂亮！森林史莱姆王顺利拿下了！"}, 130),
        ]
    )
    runner = CompanionRunner(
        svc,
        llm,
        automation_policy=AutomationConfig(mode="autonomous").resolve_effective(),
        journal_dir=jdir,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )

    # Step 1: Title screen -> confirmation popup -> player confirms new_game
    adapter.title_state = {"seq": 1, "active": True}
    r_title = runner.step_once()
    assert r_title["action"] == "title"
    assert r_title["detail"]["waiting"] is True
    assert runner.pending_save_confirm["options"][0]["op"] == "new_game"
    assert runner.pending_save_confirm["options"][0]["slot"] == 1
    assert not any(c[0] == "title_action" for c in adapter.calls)

    hud.send_user_message("开局吧", kind="directive")
    r_ng = runner.step_once()
    assert r_ng["action"] == "save_confirm"
    assert ("title_action", {"seq": 1, "action": "new_game"}) in adapter.calls

    # Step 2: Map explore on map_id=2 (new map -> smart_model; unreachable event_id=99 -> safe fallback to event 12)
    adapter.map_explore_state = _sample_map_explore(seq=10, map_id=2, map_name="新手村")
    r_m1 = runner.step_once()
    assert r_m1["action"] == "map_explore"
    assert r_m1["detail"]["model"] == llm.smart_model
    assert r_m1["detail"]["used_fallback"] is True
    assert r_m1["detail"]["event_id"] == 12
    assert ("map_explore", {"seq": 10, "explore_action": "interact_event", "event_id": 12, "x": -1, "y": -1}) in adapter.calls

    # Step 3: Same map_id=2 -> fast_model chooses exit 20
    adapter.map_explore_state = _sample_map_explore(seq=11, map_id=2, map_name="新手村")
    r_m2 = runner.step_once()
    assert r_m2["action"] == "map_explore"
    assert r_m2["detail"]["model"] == llm.fast_model
    assert r_m2["detail"]["used_fallback"] is False
    assert r_m2["detail"]["event_id"] == 20

    # Step 4: Dialog choice -> auto executes
    adapter.dialog_state = {
        "seq": 12,
        "active": True,
        "kind": "choice",
        "caption": "森林入口",
        "options": [{"index": 0, "label": "深入森林"}, {"index": 1, "label": "返回村子"}],
    }
    r_dlg = runner.step_once()
    assert r_dlg["action"] == "dialog_choice"
    assert ("dialog_choice", {"seq": 12, "option_index": 0}) in adapter.calls

    # Step 5: Out-of-battle heal on new map_id=3 -> smart_model chooses recover_heal
    adapter.map_explore_state = _sample_map_explore(
        seq=13, map_id=3, map_name="北侧森林", needs_heal=True, can_heal=True
    )
    r_heal = runner.step_once()
    assert r_heal["action"] == "map_explore"
    assert r_heal["detail"]["model"] == llm.smart_model
    assert r_heal["detail"]["explore_action"] == "recover_heal"
    assert ("map_explore", {"seq": 13, "explore_action": "recover_heal", "event_id": 0, "x": -1, "y": -1}) in adapter.calls

    # Step 6: BOSS battle -> victory -> returns to map_explore -> prompts save confirmation!
    adapter.is_boss = True
    adapter.in_battle = True
    r_boss = runner.step_once()
    assert r_boss["action"] == "battle_turn"
    assert adapter.in_battle is False

    adapter.map_explore_state = _sample_map_explore(seq=14, map_id=3, map_name="北侧森林")
    r_save_prompt = runner.step_once()
    assert r_save_prompt["action"] == "request_save"
    assert runner.pending_save_confirm is not None
    assert runner.pending_save_confirm["options"][0]["slot"] == 1
    assert not any(c[0] == "save_op" for c in adapter.calls)

    # Player confirms save -> saves to slot 1 & writes journal
    hud.send_user_message("存吧", kind="directive")
    r_save_ok = runner.step_once()
    assert r_save_ok["action"] == "save_confirm"
    assert r_save_ok["detail"]["ok"] is True
    assert ("save_op", {"seq": 10, "op": "save", "slot": 1, "confirmed": True}) in adapter.calls
    assert (jdir / "slot_1.json").exists()

    # Step 7: No reachable targets -> returns waiting=True and does NOT call LLM or busy-wait
    llm_before = len(llm.calls)
    sleeps: List[float] = []
    runner._sleep_fn = sleeps.append
    adapter.map_explore_state = _sample_map_explore(seq=15, map_id=3, events=[], exits=[])
    runner.run_forever(max_ticks=2)
    assert len(llm.calls) == llm_before
    assert len(sleeps) == 1


def test_auto_dedicated_slot_guardrail_and_valid_slot_execution(tmp_path: Path) -> None:
    # Case A: invalid dedicated_save_slot=None MUST downgrade to confirm even if passed directly
    adapter_a = MockRPGMakerWorldAdapter(tmp_path / "bridge_a")
    adapter_a.save_slots = _sample_rm_save_slots(first_empty=1)
    adapter_a.title_state = {"seq": 1, "active": True}
    svc_a = _make_service(adapter_a)
    unsafe_policy = ResolvedAutomationPolicy(
        mode="autonomous",
        save_load_policy="auto_dedicated_slot",
        dedicated_save_slot=None,
    )
    runner_a = CompanionRunner(
        svc_a,
        FakeLLMClient(),
        automation_policy=unsafe_policy,
        journal_dir=tmp_path / "j_a",
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    r_a = runner_a.step_once()
    assert r_a["action"] == "title"
    assert r_a["detail"]["waiting"] is True
    assert runner_a.pending_save_confirm is not None
    assert not any(c[0] in ("title_action", "save_op") for c in adapter_a.calls)

    # Case B: valid dedicated_save_slot=7 auto-starts new game on empty slot 7 and auto-saves ONLY slot 7 after boss
    adapter_b = MockRPGMakerWorldAdapter(tmp_path / "bridge_b")
    adapter_b.save_slots = _sample_rm_save_slots(first_empty=1)
    adapter_b.title_state = {"seq": 2, "active": True}
    svc_b = _make_service(adapter_b)
    safe_policy = AutomationConfig(
        mode="autonomous",
        save_load_policy="auto_dedicated_slot",
        dedicated_save_slot=7,
    ).resolve_effective()
    runner_b = CompanionRunner(
        svc_b,
        FakeLLMClient(responses=[({"say": "BOSS战大胜！"}, 80)]),
        automation_policy=safe_policy,
        journal_dir=tmp_path / "j_b",
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    r_b_title = runner_b.step_once()
    assert r_b_title["action"] == "title"
    assert r_b_title["detail"]["auto"] is True
    assert r_b_title["detail"]["slot"] == 7
    assert ("title_action", {"seq": 2, "action": "new_game"}) in adapter_b.calls

    # Simulate BOSS win -> auto-saves exclusively to dedicated slot 7
    runner_b._active_battle = {
        "enemy_name": "史莱姆王",
        "is_boss": True,
        "start_hp": 150,
        "min_hp": 100,
        "last_hp": 120,
        "max_hp": 150,
        "turns": 2,
    }
    adapter_b.map_explore_state = _sample_map_explore(seq=20, map_id=3)
    r_b_save = runner_b.step_once()
    assert r_b_save["action"] == "auto_save"
    assert r_b_save["detail"]["slot"] == 7
    assert ("save_op", {"seq": 10, "op": "save", "slot": 7, "confirmed": True}) in adapter_b.calls
    assert (tmp_path / "j_b" / "slot_7.json").exists()


def test_cli_new_mode_and_fine_grained_flags() -> None:
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--adapter",
            "rpgmaker",
            "--mode",
            "autonomous",
            "--story-advance",
            "manual",
            "--story-choices",
            "confirm",
            "--save-policy",
            "confirm",
        ]
    )
    assert args.adapter == "rpgmaker"
    assert args.mode == "autonomous"
    assert args.story_advance == "manual"
    assert args.story_choices == "confirm"
    assert args.save_policy == "confirm"

    # Legacy --autonomous flag remains intact
    args_legacy = parser.parse_args(["--autonomous"])
    assert args_legacy.autonomous is True
    assert args_legacy.mode is None


# ---------------------------------------------------------------------------
# 4. Blind-Review Regression & Real RPGMakerBridgeAdapter Integration Tests
# ---------------------------------------------------------------------------


def test_p0_3_and_p2_2_story_choices_confirm_preserves_order_hud_buttons_and_cancel_guard(
    tmp_path: Path,
) -> None:
    adapter = MockRPGMakerWorldAdapter(tmp_path / "bridge")
    svc = _make_service(adapter)
    hud = MCPHudBridge(adapter.bridge_dir)
    policy = AutomationConfig(mode="autonomous", story_choices="confirm").resolve_effective()
    llm = FakeLLMClient(
        responses=[
            ({"option_index": 1, "reason": "情报更关键", "say": "建议选第2项询问细节，行吗？"}, 90),
        ]
    )
    runner = CompanionRunner(
        svc,
        llm,
        automation_policy=policy,
        journal_dir=tmp_path / "j",
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )

    adapter.dialog_state = {
        "seq": 61,
        "active": True,
        "kind": "rm_choice",
        "caption": "神秘商人问话",
        "options": [
            {"index": 0, "label": "直接离开"},
            {"index": 1, "label": "询问细节"},
            {"index": 2, "label": "掏出武器"},
        ],
    }
    r1 = runner.step_once()
    assert r1["action"] == "dialog_choice"
    assert r1["detail"]["waiting"] is True

    # 1) Original game option order MUST be preserved (index 0 first, recommended index 1 marked in-place + cancel at end)
    opts = r1["detail"]["options"]
    assert [o["index"] for o in opts[:3]] == [0, 1, 2]
    assert opts[0]["label"] == "直接离开" and opts[0]["recommended"] is False
    assert "(推荐)" in opts[1]["label"] and opts[1]["recommended"] is True
    assert opts[2]["label"] == "掏出武器" and opts[2]["recommended"] is False
    assert opts[3]["op"] == "cancel" and opts[3]["index"] == -1

    # 2) Subsequent observe_world() MUST NOT clear active `dialog_confirm` buttons in HUD!
    svc.observe_world(wait_seconds=0.0, consume_inbox=False)
    hud_opts_after_obs = hud.read_state()["fork_options"]
    assert len(hud_opts_after_obs) == 4
    assert all(o.get("kind") == "dialog_confirm" for o in hud_opts_after_obs)

    # 3) Spoken cancel ("我自己点") exits confirm state, sends no dialog_choice, and suppresses re-prompt on same seq
    hud.send_user_message("算了，我自己点", kind="directive")
    r_cancel = runner.step_once()
    assert r_cancel["action"] == "dialog_confirm_cancelled"
    assert runner.pending_dialog_confirm is None
    assert not any(c[0] == "dialog_choice" for c in adapter.calls)

    # Next tick on SAME seq=61 does NOT call LLM or re-popup
    r_stay_quiet = runner.step_once()
    assert r_stay_quiet["action"] == "dialog_choice"
    assert r_stay_quiet["detail"].get("cancelled_by_user") is True
    assert len(llm.calls) == 1


def test_p1_1_strict_battle_only_gates_skip_read_only_and_cli_config_preservation(
    tmp_path: Path,
) -> None:
    # A) Explicit battle_only gates card_select, battle_info, battle_result (no auto_result.flag!)
    r10 = MockRance10FlagAdapter(tmp_path / "r10_strict")
    r10.card_select = {"seq": 1, "candidates": [{"index": 0, "name": "希露"}]}  # type: ignore[attr-defined]
    r10.read_card_select = lambda: r10.card_select  # type: ignore[attr-defined]
    r10.battle_info = None  # type: ignore[attr-defined]
    r10.read_battle_info = lambda: r10.battle_info  # type: ignore[attr-defined]
    r10.battle_result = None  # type: ignore[attr-defined]
    r10.read_battle_result = lambda: r10.battle_result  # type: ignore[attr-defined]

    svc = _make_service(r10)
    runner_strict = CompanionRunner(
        svc,
        FakeLLMClient(),
        config=AppConfig(automation=AutomationConfig(mode="battle_only")),
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    r_card = runner_strict.step_once()
    assert r_card["action"] == "card_select"
    assert r_card["detail"]["waiting"] is True
    # Explicit battle_only + manual actively clears residual skip flags, never enables auto_result
    assert ("set_auto_skip_unread", False) in r10.calls
    assert ("set_auto_skip_summary", False) in r10.calls
    assert ("set_auto_advance_result", True) not in r10.calls

    r10.card_select = None  # type: ignore[attr-defined]
    r10.battle_info = {"seq": 2, "enemy_name": "先锋", "hp": 300}  # type: ignore[attr-defined]
    r_bi = runner_strict.step_once()
    assert r_bi["action"] == "battle_info"
    assert r_bi["detail"]["waiting"] is True

    r10.battle_info = None  # type: ignore[attr-defined]
    r10.battle_result = {"seq": 3, "victory": True}  # type: ignore[attr-defined]
    r_br = runner_strict.step_once()
    assert r_br["action"] == "battle_result"
    assert r_br["detail"]["waiting"] is True
    assert ("set_auto_advance_result", True) not in r10.calls

    # B) Explicit story_advance="skip_read_only" enables ONLY auto_skip_summary=True, auto_skip_unread=False (NOT auto_result=True!)
    r10_skip = MockRance10FlagAdapter(tmp_path / "r10_skip")
    svc_skip = _make_service(r10_skip)
    runner_skip = CompanionRunner(
        svc_skip,
        FakeLLMClient(),
        automation_policy=AutomationConfig(mode="battle_only", story_advance="skip_read_only").resolve_effective(),
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    runner_skip.step_once()
    assert ("set_auto_skip_unread", False) in r10_skip.calls
    assert ("set_auto_skip_summary", True) in r10_skip.calls
    assert ("set_auto_advance_result", True) not in r10_skip.calls

    # C) CLI without --auto-save-prompt preserves config.yaml prompt_save_on_turn_change=False
    parser = build_arg_parser()
    args_implicit = parser.parse_args([])
    assert getattr(args_implicit, "_auto_save_prompt_explicit", False) is False
    explicit_flag = args_implicit.auto_save_prompt if getattr(args_implicit, "_auto_save_prompt_explicit", False) else None
    cfg_no_prompt = AppConfig(
        automation=AutomationConfig(mode="autonomous", prompt_save_on_turn_change=False)
    )
    runner_cfg = CompanionRunner(
        svc_skip,
        FakeLLMClient(),
        config=cfg_no_prompt,
        auto_save_prompt=explicit_flag,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    assert runner_cfg.policy.prompt_save_on_turn_change is False
    assert runner_cfg.auto_save_prompt is False

    # Passing --auto-save-prompt explicitly DOES override config.yaml
    args_explicit = parser.parse_args(["--auto-save-prompt"])
    assert getattr(args_explicit, "_auto_save_prompt_explicit", False) is True
    runner_override = CompanionRunner(
        svc_skip,
        FakeLLMClient(),
        config=cfg_no_prompt,
        auto_save_prompt=args_explicit.auto_save_prompt,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    assert runner_override.policy.prompt_save_on_turn_change is True


def test_p2_1_voice_override_load_slot_requires_second_confirm_and_rejects_empty(tmp_path: Path) -> None:
    adapter = MockRPGMakerWorldAdapter(tmp_path / "bridge")
    adapter.save_slots = _sample_rm_save_slots(
        first_empty=4,
        slots=[
            {"slot": 1, "exists": True, "title": "村口", "turn": 1, "info": "Lv2"},
            {"slot": 2, "exists": True, "title": "森林", "turn": 2, "info": "Lv4"},
            {"slot": 3, "exists": True, "title": "山洞", "turn": 3, "info": "Lv6"},
            {"slot": 4, "exists": False, "title": "", "turn": 0, "info": ""},
            {"slot": 5, "exists": True, "title": "王城", "turn": 5, "info": "Lv10"},
        ],
    )
    svc = _make_service(adapter)
    hud = MCPHudBridge(adapter.bridge_dir)
    runner = CompanionRunner(
        svc,
        FakeLLMClient(),
        automation_policy=AutomationConfig(mode="autonomous").resolve_effective(),
        journal_dir=tmp_path / "j",
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )

    # Initial load confirmation offers slots 1, 2, 3 (NOT slot 4 or slot 5)
    runner.request_load_confirmation(reason="测试读档")
    assert runner.pending_save_confirm is not None

    # 1) Spoken override to empty slot 4 -> rejected, no load_game
    hud.send_user_message("读4号槽", kind="directive")
    r_empty = runner.step_once()
    assert r_empty["action"] == "save_confirm_rejected"
    assert r_empty["detail"]["error"] == "load_slot_empty"
    assert not any(c[0] == "save_op" for c in adapter.calls)

    # 2) Spoken override to existing unoffered slot 5 -> reprompts second confirmation first!
    hud.send_user_message("读5号槽", kind="directive")
    r_reprompt = runner.step_once()
    assert r_reprompt["action"] == "save_confirm_reprompt"
    assert r_reprompt["detail"]["op"] == "load"
    assert r_reprompt["detail"]["slot"] == 5
    assert "王城" in r_reprompt["detail"]["say"]
    assert not any(c[0] == "save_op" for c in adapter.calls)

    # 3) Confirming the second prompt executes load on slot 5
    hud.send_user_message("读吧", kind="directive")
    r_ok = runner.step_once()
    assert r_ok["action"] == "save_confirm"
    assert r_ok["detail"]["ok"] is True
    assert ("save_op", {"seq": 10, "op": "load", "slot": 5, "confirmed": True}) in adapter.calls


def test_real_rpgmaker_bridge_adapter_end_to_end_contract(tmp_path: Path) -> None:
    """Real cross-line integration test using real `RPGMakerBridgeAdapter` JSON files."""
    from adapters.rpgmaker_mvz.adapter import RPGMakerBridgeAdapter

    bdir = tmp_path / "rm_bridge"
    jdir = tmp_path / "rm_campaigns"
    adapter = RPGMakerBridgeAdapter(bridge_dir=bdir)
    assert adapter.attach() is True
    assert adapter.supports_turn_plan() is False

    svc = _make_service(adapter)
    hud = MCPHudBridge(bdir)

    # 1) dedicated_save_slot=0 (MZ autosave) MUST downgrade to confirm on real RPGMakerBridgeAdapter!
    policy_slot0 = AutomationConfig(
        mode="autonomous",
        save_load_policy="auto_dedicated_slot",
        dedicated_save_slot=0,
    ).resolve_effective()
    llm = FakeLLMClient(
        responses=[
            # Single-step RPG Maker combat: heal wounded ally_1!
            (
                {
                    "steps": [{"action_id": "skill_heal", "target_id": "ally_1"}],
                    "say": "队友残血了，先给法师回一口血！",
                },
                150,
            ),
        ]
    )
    runner = CompanionRunner(
        svc,
        llm,
        automation_policy=policy_slot0,
        journal_dir=jdir,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    assert runner._min_writable_save_slot() == 1
    assert runner._effective_save_load_policy() == "confirm"

    # 2) Write real `world_state.json` with full manual slots (`first_empty_slot == -1`) on Title screen
    world_state_full = {
        "seq": 10,
        "title": {"seq": 10, "active": True},
        "save_slots": {
            "seq": 10,
            "can_save": True,
            "can_load": True,
            "first_empty_slot": -1,
            "current_turn": 1,
            "slots": [
                {"slot": 0, "exists": True, "title": "自动存档", "turn": 1, "info": "Auto"},
                {"slot": 1, "exists": True, "title": "手动档1", "turn": 2, "info": "村口"},
                {"slot": 2, "exists": True, "title": "手动档2", "turn": 3, "info": "森林"},
            ],
        },
    }
    (bdir / "world_state.json").write_text(json.dumps(world_state_full, ensure_ascii=False), encoding="utf-8")

    # Title screen: downgraded to confirm (NOT auto), and does NOT falsely claim an empty slot
    r_title = runner.step_once()
    assert r_title["action"] == "title"
    assert r_title["detail"]["waiting"] is True
    assert runner.pending_save_confirm["options"][0]["slot"] is None
    assert "已满" in runner.pending_save_confirm["options"][0]["label"]
    assert (bdir / "world_config.json").exists()
    wcfg = json.loads((bdir / "world_config.json").read_text(encoding="utf-8"))
    assert wcfg["world_enabled"] is True and wcfg["allow_map_explore"] is True
    assert not (bdir / "world_command.json").exists()

    # Clear title confirm -> simulate full-slots save request
    runner.pending_save_confirm = None
    world_state_map = {
        "seq": 11,
        "map_explore": _sample_map_explore(seq=11, map_id=2),
        "save_slots": dict(world_state_full["save_slots"], seq=11),
    }
    (bdir / "world_state.json").write_text(json.dumps(world_state_map, ensure_ascii=False), encoding="utf-8")
    r_full_save = runner.request_save_confirmation(reason="满槽测试")
    assert r_full_save["ok"] is True and r_full_save["slots_full"] is True
    assert "手动槽位已满" in r_full_save["say"]

    # 3) Spoken override to slot 0 (MZ autosave) MUST be rejected and NEVER write `world_command.json`!
    hud.send_user_message("改存0号槽", kind="directive")
    r_slot0 = runner.step_once()
    assert r_slot0["action"] == "save_confirm_rejected"
    assert r_slot0["detail"]["error"] == "slot_below_min_writable"
    assert "自动存档" in r_slot0["detail"]["say"]
    assert not (bdir / "world_command.json").exists()

    # 4) Override to valid slot 2 -> second confirm -> engine writes `last_op_ok: 0` (int 0!) -> MUST fail & NOT save journal!
    hud.send_user_message("改存2号槽", kind="directive")
    r_reprompt2 = runner.step_once()
    assert r_reprompt2["action"] == "save_confirm_reprompt"
    assert r_reprompt2["detail"]["slot"] == 2

    orig_exec_save = adapter.execute_save_op

    def _exec_save_then_engine_reject_zero(seq: int, op: str, slot: int, *, confirmed: bool = False) -> bool:
        wrote = orig_exec_save(seq, op, slot, confirmed=confirmed)
        if wrote and op == "save":
            # Game engine replies with integer `last_op_ok: 0` matching adapter._last_world_cmd_seq
            rejected_state = {
                "seq": 12,
                "map_explore": _sample_map_explore(seq=12, map_id=2),
                "save_slots": {
                    **world_state_map["save_slots"],
                    "seq": 12,
                    "last_op_seq": adapter._last_world_cmd_seq,
                    "last_op_ok": 0,
                },
            }
            (bdir / "world_state.json").write_text(json.dumps(rejected_state, ensure_ascii=False), encoding="utf-8")
        return wrote

    adapter.execute_save_op = _exec_save_then_engine_reject_zero  # type: ignore[method-assign]
    hud.send_user_message("存吧", kind="directive")
    r_save_zero = runner.step_once()
    assert r_save_zero["action"] == "save_confirm"
    assert r_save_zero["detail"]["ok"] is False
    assert (bdir / "world_command.json").exists()
    cmd_written = json.loads((bdir / "world_command.json").read_text(encoding="utf-8"))
    assert cmd_written["type"] == "save_game" and cmd_written["slot"] == 2
    assert runner.journal.slot is None
    assert not (jdir / "slot_2.json").exists()

    # 5) Real `state.json` single-step combat (`supports_turn_plan=False`, 2 allies, heal `ally_1`)
    state_json = {
        "seq": 201,
        "awaiting_input": True,
        "state": {
            "battle_id": "rm_battle_1",
            "turn": 1,
            "is_boss_battle": False,
            "resources": {},
            "allies": [
                {
                    "id": "ally_0",
                    "name": "勇者",
                    "side": "ally",
                    "hp": 140,
                    "max_hp": 150,
                    "extra": {"is_active": True, "mp": 30, "max_mp": 40, "tp": 15, "max_tp": 100},
                },
                {
                    "id": "ally_1",
                    "name": "法师",
                    "side": "ally",
                    "hp": 20,
                    "max_hp": 150,
                    "extra": {"is_active": False, "mp": 50, "max_mp": 60, "tp": 10, "max_tp": 100},
                },
            ],
            "enemies": [
                {"id": "enemy_0", "name": "史莱姆", "side": "enemy", "hp": 120, "max_hp": 120}
            ],
            "available_actions": [
                {
                    "action_id": "attack_basic",
                    "name": "普通攻击",
                    "category": "attack",
                    "usable": True,
                    "cost": {},
                    "valid_targets": ["enemy_0"],
                },
                {
                    "action_id": "skill_heal",
                    "name": "治愈术",
                    "category": "heal",
                    "usable": True,
                    "cost": {"MP": 5},
                    "description": "[单体友方] 回复大量HP",
                    "valid_targets": ["ally_0", "ally_1"],
                },
            ],
        },
    }
    (bdir / "state.json").write_text(json.dumps(state_json, ensure_ascii=False), encoding="utf-8")

    r_combat = runner.step_once()
    assert r_combat["action"] == "battle_turn"
    assert r_combat["detail"]["ok"] is True
    assert len(r_combat["detail"]["steps"]) == 1
    assert r_combat["detail"]["steps"][0] == {"action_id": "skill_heal", "target_id": "ally_1"}

    # Verify LLM prompt received ally id, is_active, mp, cost, and max_steps=1
    sent_payload = json.loads(llm.calls[0]["messages"][1]["content"])
    assert sent_payload["max_steps"] == 1
    assert sent_payload["supports_turn_plan"] is False
    assert sent_payload["allies"][0]["id"] == "ally_0"
    assert sent_payload["allies"][0]["is_active"] is True
    assert sent_payload["allies"][0]["mp"] == 30
    assert any(sk["action_id"] == "skill_heal" and sk["cost"] == {"MP": 5} for sk in sent_payload["usable_skills"])

    # Verify real `command.json` written by RPGMakerBridgeAdapter
    battle_cmd = json.loads((bdir / "command.json").read_text(encoding="utf-8"))
    assert battle_cmd["seq"] == 201
    assert battle_cmd["action_id"] == "skill_heal"
    assert battle_cmd["target_id"] == "ally_1"

    # 6) execute_turn_plan enforces single step on supports_turn_plan=False even if 2 steps supplied
    state_json["seq"] = 202
    (bdir / "state.json").write_text(json.dumps(state_json, ensure_ascii=False), encoding="utf-8")
    multi_res = svc.execute_turn_plan(
        steps=[
            {"action_id": "attack_basic", "target_id": "enemy_0"},
            {"action_id": "skill_heal", "target_id": "ally_1"},
        ],
        wait_for_speech="none",
    )
    assert multi_res["ok"] is True
    assert multi_res["steps_executed"] == 1
    assert "does not support multi-step" in str(multi_res["stopped_reason"])

    adapter.close()


def test_execute_turn_plan_stops_immediately_when_active_actor_changes() -> None:
    """Even if an adapter reports supports_turn_plan=True, switching `is_active` actor must halt immediately."""

    class SwitchingActorAdapter(BaseAdapter):
        name = "switching_actor_mock"

        def __init__(self) -> None:
            self.step = 0
            self.executed: List[str] = []

        def attach(self) -> bool:
            return True

        def is_in_battle(self) -> bool:
            return True

        def supports_turn_plan(self) -> bool:
            return True

        def read_state(self) -> BattleState:
            return BattleState(
                battle_id="sw_1",
                turn=1,
                allies=[
                    Entity(id="ally_0", name="勇者", side="ally", hp=100, max_hp=100, extra={"is_active": self.step == 0}),
                    Entity(id="ally_1", name="法师", side="ally", hp=100, max_hp=100, extra={"is_active": self.step > 0}),
                ],
                enemies=[Entity(id="enemy_0", name="史莱姆", side="enemy", hp=100, max_hp=100)],
                available_actions=[
                    AvailableAction(action_id="a1", name="攻击", category="attack", usable=True, valid_targets=["enemy_0"]),
                    AvailableAction(action_id="a2", name="火球", category="magic", usable=True, valid_targets=["enemy_0"]),
                ],
            )

        def execute(self, command: ActionCommand) -> bool:
            self.executed.append(command.action_id)
            self.step += 1
            return True

        def get_game_rules(self) -> str:
            return "test"

    adapter = SwitchingActorAdapter()
    svc = _make_service(adapter)
    res = svc.execute_turn_plan(
        steps=[
            {"action_id": "a1", "target_id": "enemy_0"},
            {"action_id": "a2", "target_id": "enemy_0"},
        ],
        wait_for_speech="none",
    )
    assert res["ok"] is True
    assert res["steps_executed"] == 1
    assert adapter.executed == ["a1"]
    assert "Active actor changed" in str(res["stopped_reason"])

