"""Comprehensive unit tests for Phase 2 + Phase 3 grand-strategy & food-ticket loop:
- MCPHudBridge stale strategy/food snapshot cleanup
- CampaignJournal strategy snapshot, saved-turn tracking, and bounded summary
- BattleSessionService phase priority (food_ticket > strategy_select > quest_map) & parameter validation
- MCPServer advance_world new strategy/food parameter pass-through
- CompanionRunner(autonomous=True) multi-turn loop:
  Turn 1 preparation -> food_ticket (LLM + fast-finish) -> mission -> basecamp
  -> Turn 2 new-turn save confirmation (confirm & cancel paths, no re-prompt, no silent save)
- Hard safety fallbacks for invalid LLM outputs in strategy_select and food_ticket
- Non-autonomous mode wait behavior without busy-spinning in run_forever
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from adapters.base import BaseAdapter
from core.campaign_journal import CampaignJournal
from core.companion_runner import CompanionRunner, build_arg_parser
from core.config import AppConfig, EngineConfig
from core.mcp_hud_bridge import MCPHudBridge
from core.mcp_service import BattleSessionService
from core.protocol import ActionCommand, AvailableAction, BattleState, Entity
from mcp_server import MCP_INSTRUCTIONS, build_mcp_server


# ---------------------------------------------------------------------------
# Helpers & Contract-Locked Mock Adapter
# ---------------------------------------------------------------------------


class FakeLLMClient:
    """Deterministic scripted LLM client recording model routing and user payloads."""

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


class MockStrategyAdapter(BaseAdapter):
    """Contract-locked mock adapter exposing Phase 1 + Phase 2/3 strategy & food hooks."""

    name = "mock_rance10_strategy"

    def __init__(self, bridge_dir: Path) -> None:
        self.bridge_dir = Path(bridge_dir)
        self.bridge_dir.mkdir(parents=True, exist_ok=True)

        self.in_battle = False
        self.card_select: Optional[Dict[str, Any]] = None
        self.battle_info: Optional[Dict[str, Any]] = None
        self.dialog_state: Optional[Dict[str, Any]] = None
        self.cp_state: Optional[Dict[str, Any]] = None
        self.title_state: Optional[Dict[str, Any]] = None
        self.food_state: Optional[Dict[str, Any]] = None
        self.strategy_state: Optional[Dict[str, Any]] = None
        self.map_state: Optional[Dict[str, Any]] = None
        self.battle_result: Optional[Dict[str, Any]] = None
        self.save_slots: Optional[Dict[str, Any]] = None
        self.animating = False

        self.calls: List[Tuple[str, Any]] = []
        self.on_strategy_select: Optional[Any] = None
        self.on_food_action: Optional[Any] = None
        self.auto_result_flags: List[bool] = []
        self.auto_skip_summary_flags: List[bool] = []
        self.fail_next_load: bool = False

    def attach(self) -> bool:
        return True

    def is_in_battle(self) -> bool:
        return self.in_battle

    def read_state(self) -> BattleState:
        return BattleState(
            battle_id="mock_s1",
            turn=1,
            allies=[Entity(id="party", name="兰斯小队", side="ally", hp=900, max_hp=1000)],
            enemies=[Entity(id="enemy_0", name="魔军先锋", side="enemy", hp=400, max_hp=400)],
            resources={"AP": 3, "max_AP": 5},
            available_actions=[
                AvailableAction(action_id="end_turn", name="结束回合", category="end_turn", usable=True)
            ],
        )

    def execute(self, command: ActionCommand) -> bool:
        self.calls.append(("execute", command.action_id))
        return True

    def get_game_rules(self) -> str:
        return "Mock strategy rules"

    def is_awaiting_animation(self) -> bool:
        return self.animating

    def read_card_select(self) -> Optional[Dict[str, Any]]:
        return self.card_select

    def read_battle_info(self) -> Optional[Dict[str, Any]]:
        return self.battle_info

    def read_dialog_state(self) -> Optional[Dict[str, Any]]:
        return self.dialog_state

    def read_cp_state(self) -> Optional[Dict[str, Any]]:
        return self.cp_state

    def read_title_state(self) -> Optional[Dict[str, Any]]:
        return self.title_state

    def read_food_state(self) -> Optional[Dict[str, Any]]:
        return self.food_state

    def read_strategy_state(self) -> Optional[Dict[str, Any]]:
        return self.strategy_state

    def read_map_state(self) -> Optional[Dict[str, Any]]:
        return self.map_state

    def read_battle_result(self) -> Optional[Dict[str, Any]]:
        return self.battle_result

    def read_save_slots(self) -> Optional[Dict[str, Any]]:
        return self.save_slots

    def execute_strategy_select(self, seq: int, quest_index: int, quest_id: int = 0) -> bool:
        self.calls.append(("strategy_select", {"seq": seq, "quest_index": quest_index, "quest_id": quest_id}))
        if callable(self.on_strategy_select):
            return bool(self.on_strategy_select(seq, quest_index, quest_id))
        self.strategy_state = None
        return True

    def execute_food_action(self, seq: int, op: str, card_index: int = -1) -> bool:
        self.calls.append(("food_action", {"seq": seq, "op": op, "card_index": card_index}))
        if callable(self.on_food_action):
            return bool(self.on_food_action(seq, op, card_index))
        self.food_state = None
        return True

    def execute_save_op(self, seq: int, op: str, slot: int, *, confirmed: bool = False) -> bool:
        self.calls.append(("save_op", {"seq": seq, "op": op, "slot": slot, "confirmed": confirmed}))
        if op in ("save", "load") and not confirmed:
            return False
        if op == "load" and self.fail_next_load:
            self.fail_next_load = False
            return False
        return True

    def execute_title_action(self, seq: int, action: str) -> bool:
        self.calls.append(("title_action", {"seq": seq, "action": action}))
        self.title_state = None
        return True

    def set_auto_advance_result(self, enabled: bool) -> bool:
        self.auto_result_flags.append(bool(enabled))
        self.calls.append(("set_auto_advance_result", bool(enabled)))
        return True

    def set_auto_skip_summary(self, enabled: bool) -> bool:
        self.auto_skip_summary_flags.append(bool(enabled))
        self.calls.append(("set_auto_skip_summary", bool(enabled)))
        return True

    def set_auto_skip_unread(self, enabled: bool) -> bool:
        self.calls.append(("set_auto_skip_unread", bool(enabled)))
        return True


def _sample_countries() -> List[Dict[str, Any]]:
    return [
        {
            "index": 0,
            "name": "利萨斯",
            "war_state": "激战",
            "player_army": 12000,
            "enemy_army": 18000,
            "admiral_dead": 0,
            "is_dead": False,
        },
        {
            "index": 1,
            "name": "赫尔曼",
            "war_state": "危机",
            "player_army": 6000,
            "enemy_army": 21000,
            "admiral_dead": 1,
            "is_dead": False,
        },
        {
            "index": 2,
            "name": "自由都市",
            "war_state": "胶着",
            "player_army": 15000,
            "enemy_army": 15000,
            "admiral_dead": 0,
            "is_dead": False,
        },
        {
            "index": 3,
            "name": "塞斯",
            "war_state": "陷落",
            "player_army": 0,
            "enemy_army": 25000,
            "admiral_dead": 0,
            "is_dead": True,
        },
    ]


def _sample_strategy_state(
    *,
    seq: int = 101,
    mode: str = "preparation",
    turn: int = 1,
    phase_id: int = 1,
    phase_name: str = "准备阶段",
    human_count: int = 1000000,
    human_dead: int = 125000,
    human_dead_pct: float = 12.5,
    food_ticket: int = 2,
    quests: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    return {
        "seq": seq,
        "awaiting_strategy": True,
        "active": True,
        "mode": mode,
        "turn": turn,
        "phase_id": phase_id,
        "phase_name": phase_name,
        "human_count": human_count,
        "human_dead": human_dead,
        "human_dead_pct": human_dead_pct,
        "food_ticket": food_ticket,
        "countries": _sample_countries(),
        "quests": quests
        if quests is not None
        else [
            {
                "index": 0,
                "quest_id": 1001,
                "selectable": False,
                "is_end_turn": False,
                "category": "准备",
                "name": "已锁任务",
                "desc": "前置未满足",
            },
            {
                "index": 1,
                "quest_id": 1002,
                "selectable": True,
                "is_end_turn": False,
                "category": "准备",
                "name": "救援赫尔曼前线",
                "desc": "增援赫尔曼并获取食券",
            },
            {
                "index": 2,
                "quest_id": 1003,
                "selectable": True,
                "is_end_turn": False,
                "category": "准备",
                "name": "利萨斯军备整顿",
                "desc": "提升主力战力",
            },
            {
                "index": 3,
                "quest_id": 9999,
                "selectable": True,
                "is_end_turn": True,
                "category": "系统",
                "name": "结束准备进入作战",
                "desc": "推进至下一阶段",
            },
        ],
    }


def _sample_food_state(
    *,
    seq: int = 201,
    food_ticket: int = 2,
    turn: int = 1,
    can_skip: bool = True,
    cards: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    return {
        "seq": seq,
        "awaiting_food": True,
        "active": True,
        "food_ticket": food_ticket,
        "turn": turn,
        "can_skip": can_skip,
        "cards": cards
        if cards is not None
        else [
            {
                "index": 0,
                "card_id": "rance_01",
                "name": "兰斯",
                "star": 3,
                "atk": 850,
                "hp": 1200,
                "cost": 1,
                "selectable": True,
            },
            {
                "index": 1,
                "card_id": "sill_01",
                "name": "希露",
                "star": 2,
                "atk": 420,
                "hp": 900,
                "cost": 1,
                "selectable": True,
            },
            {
                "index": 2,
                "card_id": "locked_01",
                "name": "未解锁高星卡",
                "star": 5,
                "atk": 1500,
                "hp": 2500,
                "cost": 5,
                "selectable": True,
            },
            {
                "index": 3,
                "card_id": "unselectable_01",
                "name": "满级卡",
                "star": 5,
                "atk": 2000,
                "hp": 3000,
                "cost": 1,
                "selectable": False,
            },
        ],
    }


def _sample_save_slots(
    *,
    can_save: bool = True,
    current_turn: int = 2,
    first_empty: int = 2,
) -> Dict[str, Any]:
    return {
        "seq": 30,
        "can_save": can_save,
        "can_load": True,
        "first_empty_slot": first_empty,
        "current_turn": current_turn,
        "slots": [
            {"slot": 0, "exists": True, "title": "旧档0", "turn": 1, "info": "主线"},
            {"slot": 1, "exists": True, "title": "AI周目", "turn": 1, "info": "T1"},
            {"slot": 2, "exists": False, "title": "", "turn": 0, "info": ""},
        ],
    }


def _make_service(adapter: MockStrategyAdapter) -> BattleSessionService:
    cfg = AppConfig(engine=EngineConfig(action_delay_seconds=0.0))
    svc = BattleSessionService(config=cfg, sleep_fn=lambda _: None, allow_world_actions=True)
    svc.attach_existing_adapter(adapter)
    return svc


# ---------------------------------------------------------------------------
# 1. MCPHudBridge & CampaignJournal Extensions
# ---------------------------------------------------------------------------


def test_hud_bridge_clears_strategy_and_food_snapshots(tmp_path: Path) -> None:
    bridge = MCPHudBridge(tmp_path)
    targets = [
        "strategy_state.r10",
        "strategy_state.tmp",
        "food_state.r10",
        "food_state.tmp",
    ]
    for fname in targets:
        (tmp_path / fname).write_text("stale", encoding="utf-8")

    bridge.clear_stale_interactive_state("已清理", clear_game_snapshots=True)
    for fname in targets:
        assert not (tmp_path / fname).exists()


def test_campaign_journal_strategy_snapshot_and_saved_turn(tmp_path: Path) -> None:
    jdir = tmp_path / "campaigns"
    journal = CampaignJournal(slot=1, base_dir=jdir)
    journal.update_strategy_snapshot(
        turn=3,
        human_dead_pct=18.75,
        countries=_sample_countries(),
    )
    journal.mark_saved_turn(3)
    journal.update_progress(next_goal="救援赫尔曼并收割魔人")
    saved_path = journal.save()
    assert saved_path.exists()

    reloaded = CampaignJournal.load(1, base_dir=jdir)
    assert reloaded.current_turn == 3
    assert reloaded.last_saved_turn == 3
    assert reloaded.last_human_dead_pct == pytest.approx(18.75)
    assert "利萨斯" in reloaded.last_countries_summary
    assert "塞斯(陷落)" in reloaded.last_countries_summary

    summary = reloaded.to_prompt_summary()
    assert len(summary) <= 520
    assert "死亡18.8%" in summary
    assert "利萨斯" in summary
    assert "塞斯(陷落)" in summary
    assert "救援赫尔曼" in summary

    # Backward compatibility when loading old JSON lacking new fields
    legacy_path = jdir / "slot_9.json"
    legacy_path.write_text(json.dumps({"slot": 9, "current_turn": 2}), encoding="utf-8")
    legacy = CampaignJournal.load(9, base_dir=jdir)
    assert legacy.last_human_dead_pct == 0.0
    assert legacy.last_countries_summary == ""
    assert legacy.last_saved_turn == 0


# ---------------------------------------------------------------------------
# 2. BattleSessionService Phase Priority & Action Validation + MCP Server
# ---------------------------------------------------------------------------


def test_service_phase_priority_and_action_validation(tmp_path: Path) -> None:
    adapter = MockStrategyAdapter(tmp_path)
    adapter.save_slots = _sample_save_slots(current_turn=1)
    svc = _make_service(adapter)

    # Priority: title > food_ticket > strategy_select > quest_map
    adapter.map_state = {"seq": 1, "selectable": [{"branch_type": 0, "label": "前进"}]}
    adapter.strategy_state = _sample_strategy_state(seq=11, mode="preparation", turn=1)
    adapter.food_state = _sample_food_state(seq=22, food_ticket=2, turn=1)
    adapter.title_state = {"seq": 33, "awaiting_title": True, "active": True}

    assert svc.observe_world()["phase"] == "title"

    adapter.title_state = None
    w_food = svc.observe_world()
    assert w_food["phase"] == "food_ticket"
    assert w_food["food"]["seq"] == 22
    assert w_food["food"]["food_ticket"] == 2
    assert "save_slots" in w_food

    adapter.food_state = None
    w_strat = svc.observe_world()
    assert w_strat["phase"] == "strategy_select"
    assert w_strat["strategy"]["seq"] == 11
    assert w_strat["strategy"]["mode"] == "preparation"
    assert len(w_strat["strategy"]["countries"]) == 4
    assert "save_slots" in w_strat

    # select_quest parameter validation
    bad_q1 = svc.advance_world(action="select_quest", seq=11, quest_index=-1)
    assert bad_q1["ok"] is False
    bad_q2 = svc.advance_world(action="select_quest", seq=11, quest_index=True)  # type: ignore[arg-type]
    assert bad_q2["ok"] is False
    bad_q3 = svc.advance_world(action="select_quest", seq=11, quest_index=1, quest_id=False)  # type: ignore[arg-type]
    assert bad_q3["ok"] is False
    assert adapter.calls == []

    ok_q = svc.advance_world(
        action="select_quest",
        seq=11,
        quest_index=1,
        quest_id=1002,
        say="选择救援赫尔曼",
        wait_for_speech="none",
        wait_seconds=0.0,
    )
    assert ok_q["ok"] is True
    assert adapter.calls[-1] == ("strategy_select", {"seq": 11, "quest_index": 1, "quest_id": 1002})

    # food_action parameter validation
    bad_f1 = svc.advance_world(action="food_action", seq=22, food_op="invalid_op", card_index=0)
    assert bad_f1["ok"] is False
    bad_f2 = svc.advance_world(action="food_action", seq=22, food_op="pick_card", card_index=-1)
    assert bad_f2["ok"] is False
    bad_f3 = svc.advance_world(action="food_action", seq=22, food_op="pick_card", card_index=True)  # type: ignore[arg-type]
    assert bad_f3["ok"] is False

    ok_f_pick = svc.advance_world(
        action="food_action",
        seq=22,
        food_op="pick_card",
        card_index=0,
        say="给兰斯吃食券",
        wait_for_speech="none",
        wait_seconds=0.0,
    )
    assert ok_f_pick["ok"] is True
    assert adapter.calls[-1] == ("food_action", {"seq": 22, "op": "pick_card", "card_index": 0})

    ok_f_fin = svc.advance_world(
        action="food_action",
        seq=23,
        food_op="finish",
        card_index=-1,
        wait_for_speech="none",
        wait_seconds=0.0,
    )
    assert ok_f_fin["ok"] is True
    assert adapter.calls[-1] == ("food_action", {"seq": 23, "op": "finish", "card_index": -1})


def test_mcp_server_exposes_strategy_and_food_advance_world_params(tmp_path: Path) -> None:
    adapter = MockStrategyAdapter(tmp_path)
    svc = _make_service(adapter)
    server = build_mcp_server(svc)

    assert "strategy_select" in MCP_INSTRUCTIONS
    assert "food_ticket" in MCP_INSTRUCTIONS

    async def _run_calls() -> None:
        r1 = await server.call_tool(
            "advance_world",
            {
                "action": "select_quest",
                "seq": 50,
                "quest_index": 2,
                "quest_id": 1003,
                "wait_for_speech": "none",
                "wait_seconds": 0.0,
            },
        )
        assert r1 is not None
        r2 = await server.call_tool(
            "advance_world",
            {
                "action": "food_action",
                "seq": 51,
                "food_op": "pick_card",
                "card_index": 1,
                "wait_for_speech": "none",
                "wait_seconds": 0.0,
            },
        )
        assert r2 is not None

    asyncio.run(_run_calls())
    assert ("strategy_select", {"seq": 50, "quest_index": 2, "quest_id": 1003}) in adapter.calls
    assert ("food_action", {"seq": 51, "op": "pick_card", "card_index": 1}) in adapter.calls


# ---------------------------------------------------------------------------
# 3. CompanionRunner(autonomous=True) Full Cross-Turn Loop Mock
# ---------------------------------------------------------------------------


def test_autonomous_cross_turn_strategy_food_basecamp_and_turn2_save_confirm(tmp_path: Path) -> None:
    adapter = MockStrategyAdapter(tmp_path / "bridge")
    adapter.save_slots = _sample_save_slots(can_save=True, current_turn=1, first_empty=2)
    svc = _make_service(adapter)
    jdir = tmp_path / "campaigns"
    logs: List[str] = []

    llm = FakeLLMClient(
        responses=[
            # 1) Turn 1 preparation -> select quest_index=1 (救援赫尔曼前线)
            (
                {
                    "quest_index": 1,
                    "next_goal": "稳住赫尔曼并培养兰斯",
                    "say": "第一回合先去救援赫尔曼前线，顺便拿食券稳住局势！",
                },
                120,
            ),
            # 2) Turn 1 food_ticket (2 tickets) -> pick_card index=0 (兰斯)
            (
                {
                    "op": "pick_card",
                    "card_index": 0,
                    "say": "把食券喂给兰斯，主力输出拉起来推图更稳！",
                },
                95,
            ),
            # 3) Turn 1 mission -> select quest_index=0 (击破魔军先锋)
            (
                {
                    "quest_index": 0,
                    "next_goal": "压低魔军兵力准备据点",
                    "say": "作战阶段直接打魔军先锋，帮赫尔曼减轻前线压力！",
                },
                110,
            ),
            # 4) Turn 1 basecamp -> select quest_index=1 (希露补给事件)
            (
                {
                    "quest_index": 1,
                    "next_goal": "第二回合全力解放利萨斯",
                    "say": "据点阶段先触发希露补给事件，给主力补充状态再进下回合！",
                },
                88,
            ),
            # 5) Turn 2 preparation (after player confirms save) -> select quest_index=2
            (
                {
                    "quest_index": 2,
                    "next_goal": "解放利萨斯王都",
                    "say": "第二回合接着整顿利萨斯军备，准备正面反攻！",
                },
                130,
            ),
        ]
    )

    runner = CompanionRunner(
        service=svc,
        llm=llm,
        autonomous=True,
        journal_dir=jdir,
        sleep_fn=lambda _: None,
        log_fn=logs.append,
    )
    runner.journal.slot = 1
    runner.pending_directive = "这回合优先救赫尔曼"

    # Stage 1: Turn 1 preparation
    adapter.strategy_state = _sample_strategy_state(seq=101, mode="preparation", turn=1)
    r1 = runner.step_once()
    assert r1["action"] == "strategy_select"
    assert r1["detail"]["ok"] is True
    assert r1["detail"]["quest_index"] == 1
    assert r1["detail"]["quest_id"] == 1002
    assert r1["detail"]["model"] == "deepseek-reasoner"
    assert runner.pending_directive is None
    assert runner.journal.next_goal == "稳住赫尔曼并培养兰斯"
    assert runner.journal.last_human_dead_pct == pytest.approx(12.5)
    assert "赫尔曼" in runner.journal.last_countries_summary

    # Verify prompt payload only exposed selectable quests & carried pending_directive
    sent_t1 = json.loads(llm.calls[0]["messages"][1]["content"])
    assert sent_t1["pending_directive"] == "这回合优先救赫尔曼"
    assert all(q["index"] != 0 for q in sent_t1["quests"])
    assert llm.calls[0]["model"] == "deepseek-reasoner"

    # Stage 2a: Turn 1 food_ticket with 2 tickets -> smart_model picks card 0
    adapter.food_state = _sample_food_state(seq=201, food_ticket=2, turn=1)
    r2a = runner.step_once()
    assert r2a["action"] == "food_ticket"
    assert r2a["detail"]["op"] == "pick_card"
    assert r2a["detail"]["card_index"] == 0
    assert r2a["detail"]["used_llm"] is True
    assert llm.calls[1]["model"] == "deepseek-reasoner"

    # Stage 2b: Turn 1 food_ticket with 0 tickets -> fast finish without calling LLM
    llm_calls_before = len(llm.calls)
    adapter.food_state = _sample_food_state(seq=202, food_ticket=0, turn=1)
    r2b = runner.step_once()
    assert r2b["action"] == "food_ticket"
    assert r2b["detail"]["op"] == "finish"
    assert r2b["detail"]["used_llm"] is False
    assert len(llm.calls) == llm_calls_before

    # Stage 3: Turn 1 mission
    adapter.strategy_state = _sample_strategy_state(
        seq=102,
        mode="mission",
        turn=1,
        phase_name="作战阶段",
        quests=[
            {
                "index": 0,
                "quest_id": 2001,
                "selectable": True,
                "is_end_turn": False,
                "category": "作战",
                "name": "击破魔军先锋",
                "desc": "主力进攻赫尔曼魔军",
            }
        ],
    )
    r3 = runner.step_once()
    assert r3["action"] == "strategy_select"
    assert r3["detail"]["quest_id"] == 2001
    assert any("[战略选关]" in line for line in logs)

    # Stage 4: Turn 1 basecamp
    adapter.strategy_state = _sample_strategy_state(
        seq=103,
        mode="basecamp",
        turn=1,
        phase_name="据点阶段",
        quests=[
            {
                "index": 1,
                "quest_id": 3001,
                "selectable": True,
                "is_end_turn": False,
                "category": "据点",
                "name": "希露补给事件",
                "desc": "恢复全队并加好感",
            }
        ],
    )
    r4 = runner.step_once()
    assert r4["action"] == "strategy_select"
    assert r4["detail"]["mode"] == "basecamp"
    assert r4["detail"]["quest_id"] == 3001
    assert any("[据点事件]" in line for line in logs)
    assert any("[食券养成]" in line for line in logs)

    # Stage 5: Entering Turn 2 triggers save confirmation (NEVER saves silently!)
    adapter.save_slots = _sample_save_slots(can_save=True, current_turn=2, first_empty=2)
    adapter.strategy_state = _sample_strategy_state(seq=104, mode="preparation", turn=2)
    r5_prompt = runner.step_once()
    assert r5_prompt["action"] == "strategy_select"
    assert r5_prompt["detail"]["waiting"] is True
    assert r5_prompt["detail"]["save_prompted"] is True
    assert runner.pending_save_confirm is not None
    assert not any(c[0] == "save_op" for c in adapter.calls)

    # Next tick before player answers stays waiting and never silently saves
    r5_wait = runner.step_once()
    assert r5_wait["action"] == "waiting_save_confirm"
    assert not any(c[0] == "save_op" for c in adapter.calls)

    # Player confirms saving to slot 1 via HUD button
    bridge = MCPHudBridge(tmp_path / "bridge")
    bridge.send_user_message("存到 1 号槽", kind="save_confirm", op="save", slot=1)
    r5_save = runner.step_once()
    assert r5_save["action"] == "save_confirm"
    assert r5_save["detail"]["ok"] is True
    assert ("save_op", {"seq": 30, "op": "save", "slot": 1, "confirmed": True}) in adapter.calls
    assert runner.journal.last_saved_turn == 2
    assert runner.pending_save_confirm is None

    # Next tick proceeds directly into Turn 2 strategy select without re-prompting save!
    r5_exec = runner.step_once()
    assert r5_exec["action"] == "strategy_select"
    assert r5_exec["detail"]["ok"] is True
    assert r5_exec["detail"]["turn"] == 2
    assert r5_exec["detail"]["quest_index"] == 2
    assert r5_exec["detail"]["quest_id"] == 1003
    assert len([c for c in adapter.calls if c[0] == "save_op"]) == 1


def test_turn2_save_cancel_never_writes_and_proceeds_without_reprompt(tmp_path: Path) -> None:
    adapter = MockStrategyAdapter(tmp_path / "bridge")
    adapter.save_slots = _sample_save_slots(can_save=True, current_turn=2, first_empty=2)
    adapter.strategy_state = _sample_strategy_state(seq=301, mode="preparation", turn=2)
    svc = _make_service(adapter)

    llm = FakeLLMClient(
        responses=[
            (
                {
                    "quest_index": 1,
                    "next_goal": "继续推进主线",
                    "say": "第二回合继续救援赫尔曼，不耽误节奏！",
                },
                80,
            )
        ]
    )
    runner = CompanionRunner(
        service=svc,
        llm=llm,
        autonomous=True,
        journal_dir=tmp_path / "campaigns",
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )

    # Trigger Turn 2 save prompt
    r1 = runner.step_once()
    assert r1["detail"]["waiting"] is True
    assert runner.pending_save_confirm is not None

    # Player cancels save
    bridge = MCPHudBridge(tmp_path / "bridge")
    bridge.send_user_message("暂不存档", kind="save_confirm", op="cancel")
    r2 = runner.step_once()
    assert r2["action"] == "save_confirm"
    assert r2["detail"]["op"] == "cancel"
    assert not any(c[0] == "save_op" for c in adapter.calls)

    # Next tick immediately executes Turn 2 strategy without re-prompting
    r3 = runner.step_once()
    assert r3["action"] == "strategy_select"
    assert r3["detail"]["ok"] is True
    assert r3["detail"]["quest_index"] == 1
    assert runner.pending_save_confirm is None


def test_auto_save_prompt_disabled_skips_turn2_prompt(tmp_path: Path) -> None:
    adapter = MockStrategyAdapter(tmp_path / "bridge")
    adapter.save_slots = _sample_save_slots(can_save=True, current_turn=2, first_empty=2)
    adapter.strategy_state = _sample_strategy_state(seq=401, mode="preparation", turn=2)
    svc = _make_service(adapter)
    llm = FakeLLMClient(
        responses=[
            (
                {
                    "quest_index": 2,
                    "next_goal": "速推压测",
                    "say": "直接整顿利萨斯军备推进！",
                },
                50,
            )
        ]
    )
    runner = CompanionRunner(
        service=svc,
        llm=llm,
        autonomous=True,
        auto_save_prompt=False,
        journal_dir=tmp_path / "campaigns",
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    r = runner.step_once()
    assert r["action"] == "strategy_select"
    assert r["detail"]["ok"] is True
    assert r["detail"]["quest_index"] == 2
    assert runner.pending_save_confirm is None


# ---------------------------------------------------------------------------
# 4. Hard Safety Fallbacks (Strategy & Food)
# ---------------------------------------------------------------------------


def test_strategy_and_food_hard_safety_fallbacks(tmp_path: Path) -> None:
    adapter = MockStrategyAdapter(tmp_path / "bridge")
    svc = _make_service(adapter)

    # 1) Strategy LLM picks unselectable quest_index=0 -> fallback to first non-end-turn selectable quest (index=1)
    llm = FakeLLMClient(
        responses=[
            ({"quest_index": 0, "next_goal": "非法选择", "say": "胡说选0号"}, 40),
            # 2) Strategy LLM fails when only end-turn quest is selectable -> fallback to end-turn item (index=3)
            RuntimeError("timeout"),
            # 3) Food LLM picks over-budget card (index=2, cost=5 > ticket=2) -> fallback to highest ATK affordable (index=0, atk=850)
            ({"op": "pick_card", "card_index": 2, "say": "胡说买5券卡"}, 45),
        ]
    )
    runner = CompanionRunner(
        service=svc,
        llm=llm,
        autonomous=True,
        auto_save_prompt=False,
        journal_dir=tmp_path / "campaigns",
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )

    adapter.strategy_state = _sample_strategy_state(seq=501, mode="preparation", turn=1)
    r1 = runner.step_once()
    assert r1["detail"]["used_fallback"] is True
    assert r1["detail"]["quest_index"] == 1
    assert "救援赫尔曼前线" in r1["detail"]["say"]

    adapter.strategy_state = _sample_strategy_state(
        seq=502,
        mode="preparation",
        turn=1,
        quests=[
            {
                "index": 3,
                "quest_id": 9999,
                "selectable": True,
                "is_end_turn": True,
                "category": "系统",
                "name": "结束准备进入作战",
                "desc": "推进",
            }
        ],
    )
    r2 = runner.step_once()
    assert r2["detail"]["used_fallback"] is True
    assert r2["detail"]["quest_index"] == 3
    assert r2["detail"]["quest_id"] == 9999

    adapter.food_state = _sample_food_state(seq=601, food_ticket=2, turn=1)
    r3 = runner.step_once()
    assert r3["detail"]["used_fallback"] is True
    assert r3["detail"]["op"] == "pick_card"
    assert r3["detail"]["card_index"] == 0
    assert "兰斯" in r3["detail"]["say"]

    # 4) All selectable cards cost more than food_ticket -> fast finish without calling LLM
    llm_calls_before = len(llm.calls)
    adapter.food_state = _sample_food_state(
        seq=602,
        food_ticket=1,
        turn=1,
        cards=[
            {
                "index": 0,
                "card_id": "expensive",
                "name": "高耗卡",
                "star": 5,
                "atk": 1500,
                "hp": 2500,
                "cost": 3,
                "selectable": True,
            }
        ],
    )
    r4 = runner.step_once()
    assert r4["detail"]["op"] == "finish"
    assert r4["detail"]["used_llm"] is False
    assert len(llm.calls) == llm_calls_before


# ---------------------------------------------------------------------------
# 5. Non-Autonomous Mode Parity & Anti-Busy-Wait + CLI Flags
# ---------------------------------------------------------------------------


def test_non_autonomous_waits_and_sleeps_in_strategy_and_food_phases(tmp_path: Path) -> None:
    adapter = MockStrategyAdapter(tmp_path / "bridge")
    svc = _make_service(adapter)
    llm = FakeLLMClient(responses=[])
    sleeps: List[float] = []

    runner = CompanionRunner(
        service=svc,
        llm=llm,
        autonomous=False,
        poll_interval=0.15,
        sleep_fn=sleeps.append,
        log_fn=lambda _: None,
    )

    adapter.strategy_state = _sample_strategy_state(seq=701, mode="preparation", turn=1)
    runner.run_forever(max_ticks=3)
    assert len(sleeps) == 2
    assert all(s == pytest.approx(0.15) for s in sleeps)
    assert adapter.calls == []
    assert llm.calls == []

    sleeps.clear()
    adapter.strategy_state = None
    adapter.food_state = _sample_food_state(seq=702, food_ticket=3, turn=1)
    runner.run_forever(max_ticks=3)
    assert len(sleeps) == 2
    assert adapter.calls == []
    assert llm.calls == []


def test_cli_auto_save_prompt_flags() -> None:
    parser = build_arg_parser()
    args_default = parser.parse_args([])
    assert args_default.auto_save_prompt is True

    args_on = parser.parse_args(["--auto-save-prompt"])
    assert args_on.auto_save_prompt is True

    args_off = parser.parse_args(["--no-auto-save-prompt"])
    assert args_off.auto_save_prompt is False


# ---------------------------------------------------------------------------
# 6. Audit Regressions: P0-1, P2-5, P2-6
# ---------------------------------------------------------------------------


def test_p0_1_autonomous_syncs_auto_result_and_summary_on_startup_strategy_and_food(tmp_path: Path) -> None:
    # 1) Autonomous mode (even with auto_skip_unread=False) syncs auto_result & auto_skip_summary on startup
    adapter = MockStrategyAdapter(tmp_path / "auto_bridge")
    svc = _make_service(adapter)
    llm = FakeLLMClient(
        responses=[
            ({"quest_index": 1, "next_goal": "推进", "say": "先选救援赫尔曼！"}, 60),
            ({"op": "pick_card", "card_index": 0, "say": "给兰斯吃食券！"}, 55),
        ]
    )
    runner = CompanionRunner(
        service=svc,
        llm=llm,
        autonomous=True,
        auto_skip_unread=False,
        auto_save_prompt=False,
        journal_dir=tmp_path / "campaigns",
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    runner.announce_startup()
    assert adapter.auto_result_flags == [True]
    assert adapter.auto_skip_summary_flags == [True]

    # select_quest explicitly re-asserts auto_result=True & auto_skip_summary=True
    adapter.auto_result_flags.clear()
    adapter.auto_skip_summary_flags.clear()
    adapter.strategy_state = _sample_strategy_state(seq=801, mode="preparation", turn=1)
    r_strat = runner.step_once()
    assert r_strat["detail"]["ok"] is True
    assert adapter.auto_result_flags == [True]
    assert adapter.auto_skip_summary_flags == [True]

    # food_action (pick_card) explicitly re-asserts auto_result=True & auto_skip_summary=True
    adapter.auto_result_flags.clear()
    adapter.auto_skip_summary_flags.clear()
    adapter.food_state = _sample_food_state(seq=802, food_ticket=2, turn=1)
    r_food_pick = runner.step_once()
    assert r_food_pick["detail"]["op"] == "pick_card"
    assert adapter.auto_result_flags == [True]
    assert adapter.auto_skip_summary_flags == [True]

    # food_action (fast finish) explicitly re-asserts auto_result=True & auto_skip_summary=True
    adapter.auto_result_flags.clear()
    adapter.auto_skip_summary_flags.clear()
    adapter.food_state = _sample_food_state(seq=803, food_ticket=0, turn=1)
    r_food_fin = runner.step_once()
    assert r_food_fin["detail"]["op"] == "finish"
    assert adapter.auto_result_flags == [True]
    assert adapter.auto_skip_summary_flags == [True]

    # 2) Non-autonomous mode NEVER silently enables auto_result or auto_skip_summary
    adapter_manual = MockStrategyAdapter(tmp_path / "manual_bridge")
    svc_manual = _make_service(adapter_manual)
    runner_manual = CompanionRunner(
        service=svc_manual,
        llm=FakeLLMClient(responses=[]),
        autonomous=False,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    runner_manual.announce_startup()
    runner_manual.step_once()
    assert adapter_manual.auto_result_flags == []
    assert adapter_manual.auto_skip_summary_flags == []


def test_p2_5_no_selectable_quests_returns_waiting_and_run_forever_sleeps_on_failure(tmp_path: Path) -> None:
    adapter = MockStrategyAdapter(tmp_path / "bridge")
    svc = _make_service(adapter)
    sleeps: List[float] = []
    runner = CompanionRunner(
        service=svc,
        llm=FakeLLMClient(responses=[]),
        autonomous=True,
        auto_save_prompt=False,
        poll_interval=0.12,
        sleep_fn=sleeps.append,
        log_fn=lambda _: None,
    )

    # All quests are unselectable -> returns waiting=True and run_forever sleeps without busy-spinning
    adapter.strategy_state = _sample_strategy_state(
        seq=901,
        mode="preparation",
        turn=1,
        quests=[
            {
                "index": 0,
                "quest_id": 1001,
                "selectable": False,
                "is_end_turn": False,
                "category": "准备",
                "name": "锁定任务",
                "desc": "暂不可选",
            }
        ],
    )
    res_once = runner.handle_strategy_select(svc.observe_world())
    assert res_once["ok"] is False
    assert res_once["waiting"] is True
    assert res_once["error"] == "no_selectable_quests"

    runner.run_forever(max_ticks=3)
    assert len(sleeps) == 2
    assert all(s == pytest.approx(0.12) for s in sleeps)

    # Generic detail.ok is False (e.g. dialog_choice with empty options) also sleeps safely in run_forever
    sleeps.clear()
    adapter.strategy_state = None
    adapter.dialog_state = {"seq": 902, "awaiting_dialog": True, "active": True, "kind": "choice", "options": []}
    runner.run_forever(max_ticks=3)
    assert len(sleeps) == 2
    assert all(s == pytest.approx(0.12) for s in sleeps)


def test_p2_6_load_and_new_game_reset_turn_save_prompted(tmp_path: Path) -> None:
    bridge_dir = tmp_path / "bridge"
    jdir = tmp_path / "campaigns"
    adapter = MockStrategyAdapter(bridge_dir)
    adapter.save_slots = _sample_save_slots(can_save=True, current_turn=2, first_empty=2)
    svc = _make_service(adapter)
    bridge = MCPHudBridge(bridge_dir)

    # Pre-seed slot 1 journal at Turn 1 (last_saved_turn=1) so loading slot 1 then entering Turn 2 should prompt save
    j1 = CampaignJournal(slot=1, base_dir=jdir)
    j1.update_progress(turn=1)
    j1.mark_saved_turn(1)
    j1.save()

    runner = CompanionRunner(
        service=svc,
        llm=FakeLLMClient(responses=[]),
        autonomous=True,
        auto_save_prompt=True,
        journal_dir=jdir,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )

    # 1) Turn 2 prompts save; player cancels -> 2 recorded in _turn_save_prompted
    adapter.strategy_state = _sample_strategy_state(seq=951, mode="preparation", turn=2)
    r_prompt = runner.step_once()
    assert r_prompt["detail"]["save_prompted"] is True
    assert 2 in runner._turn_save_prompted
    bridge.send_user_message("暂不存档", kind="save_confirm", op="cancel")
    runner.step_once()
    assert runner.pending_save_confirm is None
    assert 2 in runner._turn_save_prompted

    # 2) Failed load must NOT clear _turn_save_prompted
    adapter.fail_next_load = True
    runner.request_load_confirmation(reason="测试读档失败")
    bridge.send_user_message("读取 1 号槽", kind="save_confirm", op="load", slot=1)
    r_load_fail = runner.step_once()
    assert r_load_fail["detail"]["ok"] is False
    assert 2 in runner._turn_save_prompted

    # 3) Successful load clears _turn_save_prompted so Turn 2 prompts save again!
    runner.request_load_confirmation(reason="回档重来")
    bridge.send_user_message("读取 1 号槽", kind="save_confirm", op="load", slot=1)
    r_load_ok = runner.step_once()
    assert r_load_ok["detail"]["ok"] is True
    assert runner._turn_save_prompted == set()

    r_reprompt = runner.step_once()
    assert r_reprompt["action"] == "strategy_select"
    assert r_reprompt["detail"]["save_prompted"] is True
    assert r_reprompt["detail"]["waiting"] is True
    assert 2 in runner._turn_save_prompted
    bridge.send_user_message("取消", kind="save_confirm", op="cancel")
    runner.step_once()

    # 4) Starting a new game from title also clears _turn_save_prompted
    adapter.strategy_state = None
    adapter.title_state = {"seq": 960, "awaiting_title": True, "active": True}
    runner.step_once()
    assert runner.pending_save_confirm is not None
    bridge.send_user_message("从头开新档", kind="save_confirm", op="new_game", slot=2)
    r_new = runner.step_once()
    assert r_new["action"] == "save_confirm"
    assert r_new["detail"]["op"] == "new_game"
    assert runner._turn_save_prompted == set()

