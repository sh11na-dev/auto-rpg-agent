"""Comprehensive unit tests for Phase 1 autonomous campaign mode:
- CampaignJournal persistence and bounded prompt summaries
- MCPHudBridge save_confirm normalization & stale snapshot cleanup
- pet_overlay_ui spoken save_confirm matching & STT routing
- BattleSessionService new scene detection & strict save/load confirmation gate
- MCPServer advance_world new parameter pass-through
- CompanionRunner(autonomous=True) end-to-end mock loops & non-autonomous parity
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from adapters.base import BaseAdapter
from core.campaign_journal import CampaignJournal
from core.companion_runner import CompanionRunner, build_arg_parser
from core.config import AppConfig, EngineConfig
from core.mcp_hud_bridge import MCPHudBridge
from core.mcp_service import BattleSessionService
from core.pet_overlay_ui import handle_stt_transcript, match_spoken_save_confirm
from core.protocol import ActionCommand, AvailableAction, BattleState, Entity
from mcp_server import build_mcp_server


# ---------------------------------------------------------------------------
# Helpers & Fakes
# ---------------------------------------------------------------------------


class FakeLLMClient:
    """Deterministic scripted LLM client recording model routing and prompts."""

    def __init__(
        self,
        responses: Optional[List[Tuple[Dict[str, Any], int]]] = None,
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


class MockCampaignAdapter(BaseAdapter):
    """Duck-typed mock adapter implementing all Phase 1 campaign & save/load interfaces."""

    name = "mock_rance10_campaign"

    def __init__(self, bridge_dir: Path) -> None:
        self.bridge_dir = Path(bridge_dir)
        self.bridge_dir.mkdir(parents=True, exist_ok=True)

        self.in_battle = False
        self.card_select: Optional[Dict[str, Any]] = None
        self.battle_info: Optional[Dict[str, Any]] = None
        self.dialog_state: Optional[Dict[str, Any]] = None
        self.cp_state: Optional[Dict[str, Any]] = None
        self.title_state: Optional[Dict[str, Any]] = None
        self.map_state: Optional[Dict[str, Any]] = None
        self.battle_result: Optional[Dict[str, Any]] = None
        self.save_slots: Optional[Dict[str, Any]] = None
        self.animating = False

        self.calls: List[Tuple[str, Any]] = []
        self.auto_skip_unread_flag: Optional[bool] = None

    def attach(self) -> bool:
        return True

    def is_in_battle(self) -> bool:
        return self.in_battle

    def read_state(self) -> BattleState:
        return BattleState(
            battle_id="mock_b1",
            turn=1,
            allies=[Entity(id="party", name="兰斯小队", side="ally", hp=800, max_hp=1000)],
            enemies=[Entity(id="enemy_0", name="魔军先锋", side="enemy", hp=500, max_hp=500)],
            resources={"AP": 3, "max_AP": 5},
            available_actions=[
                AvailableAction(action_id="end_turn", name="结束回合", category="end_turn", usable=True)
            ],
        )

    def execute(self, command: ActionCommand) -> bool:
        self.calls.append(("execute", command.action_id))
        return True

    def get_game_rules(self) -> str:
        return "Mock campaign rules"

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

    def read_map_state(self) -> Optional[Dict[str, Any]]:
        return self.map_state

    def read_battle_result(self) -> Optional[Dict[str, Any]]:
        return self.battle_result

    def read_save_slots(self) -> Optional[Dict[str, Any]]:
        return self.save_slots

    def execute_title_action(self, seq: int, action: str) -> bool:
        self.calls.append(("title_action", {"seq": seq, "action": action}))
        self.title_state = None
        return True

    def execute_cp_ops(self, seq: int, toggle_indices: List[int], confirm: bool = True) -> bool:
        self.calls.append(("cp_ops", {"seq": seq, "toggle_indices": list(toggle_indices), "confirm": confirm}))
        self.cp_state = None
        return True

    def execute_dialog_choice(self, seq: int, option_index: int) -> bool:
        self.calls.append(("dialog_choice", {"seq": seq, "option_index": option_index}))
        self.dialog_state = None
        return True

    def execute_save_op(self, seq: int, op: str, slot: int, *, confirmed: bool = False) -> bool:
        self.calls.append(("save_op", {"seq": seq, "op": op, "slot": slot, "confirmed": confirmed}))
        if op in ("save", "load") and not confirmed:
            return False
        if op == "load":
            self.title_state = None
        return True

    def execute_map_selection(self, seq: int, branch_type: int) -> bool:
        self.calls.append(("map_selection", {"seq": seq, "branch_type": branch_type}))
        self.map_state = None
        return True

    def set_auto_skip_unread(self, enabled: bool) -> bool:
        self.auto_skip_unread_flag = bool(enabled)
        self.calls.append(("set_auto_skip_unread", bool(enabled)))
        return True


def _sample_save_slots(
    *,
    can_save: bool = True,
    can_load: bool = True,
    first_empty: int = 2,
    current_turn: int = 3,
    slots: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    return {
        "seq": 10,
        "can_save": can_save,
        "can_load": can_load,
        "first_empty_slot": first_empty,
        "current_turn": current_turn,
        "current_phase": "quest_map",
        "slots": slots
        if slots is not None
        else [
            {"slot": 0, "exists": True, "title": "赫尔曼解放", "turn": 2, "info": "主线"},
            {"slot": 1, "exists": True, "title": "AI周目存档", "turn": 3, "info": "利萨斯"},
            {"slot": 2, "exists": False, "title": "", "turn": 0, "info": ""},
            {"slot": 5, "exists": False, "title": "", "turn": 0, "info": ""},
        ],
    }


# ---------------------------------------------------------------------------
# 1. CampaignJournal Persistence & Bounded Prompt Summary
# ---------------------------------------------------------------------------


def test_campaign_journal_persistence_decision_cap_and_prompt_summary(tmp_path: Path) -> None:
    jdir = tmp_path / "campaigns"
    journal = CampaignJournal(slot=None, base_dir=jdir)

    # Cannot save without confirmed slot
    with pytest.raises(ValueError):
        journal.save()

    journal.update_progress(
        turn=4,
        difficulty_mode="普通难度",
        cp_bonuses=["初期资金+5000", "经验值+20%", "宝箱稀有度提升"],
        party_core="兰斯/希露/加奈美/米拉库露",
        next_goal="优先解放利萨斯并攒食券",
        lesson="打魔人先锋前务必保留减伤与回血技能",
    )
    for i in range(25):
        journal.record_decision("map_fork", f"路线{i}", f"收益最高理由{i}" * 3)

    assert len(journal.recent_decisions) == 20
    assert journal.recent_decisions[0]["choice"] == "路线5"
    assert journal.recent_decisions[-1]["choice"] == "路线24"

    saved_path = journal.save(slot=3)
    assert saved_path == jdir / "slot_3.json"
    assert saved_path.exists()

    reloaded = CampaignJournal.load(3, base_dir=jdir)
    assert reloaded.slot == 3
    assert reloaded.current_turn == 4
    assert reloaded.difficulty_mode == "普通难度"
    assert reloaded.cp_bonuses == ["初期资金+5000", "经验值+20%", "宝箱稀有度提升"]
    assert reloaded.party_core == "兰斯/希露/加奈美/米拉库露"
    assert reloaded.next_goal == "优先解放利萨斯并攒食券"
    assert len(reloaded.recent_decisions) == 20
    assert len(reloaded.lessons) == 1

    # Strict prompt summary length control
    summary_450 = reloaded.to_prompt_summary(max_chars=450)
    assert len(summary_450) <= 450
    assert "槽位3" in summary_450
    assert "优先解放利萨斯" in summary_450

    summary_120 = reloaded.to_prompt_summary(max_chars=120)
    assert len(summary_120) <= 120
    assert summary_120.endswith("…")

    # find_latest picks most recently updated slot journal
    latest = CampaignJournal.find_latest(base_dir=jdir)
    assert latest is not None and latest.slot == 3


# ---------------------------------------------------------------------------
# 2. MCPHudBridge & pet_overlay_ui Save Confirm Extensions
# ---------------------------------------------------------------------------


def test_hud_bridge_clears_new_snapshots_and_preserves_save_confirm_fields(tmp_path: Path) -> None:
    bridge = MCPHudBridge(tmp_path)
    new_files = [
        "title_state.r10",
        "title_state.tmp",
        "cp_state.r10",
        "cp_state.tmp",
        "dialog_state.r10",
        "dialog_state.tmp",
        "save_slots.r10",
        "save_slots.tmp",
        "auto_skip_unread.flag",
    ]
    for fname in new_files:
        (tmp_path / fname).write_text("stale", encoding="utf-8")

    bridge.post_message(
        "请确认存档槽位",
        kind="fork",
        title="存档确认",
        fork_options=[
            {"index": 0, "kind": "save_confirm", "op": "save", "slot": 2, "label": "存到2号槽", "recommended": True},
            {"index": 1, "kind": "save_confirm", "op": "cancel", "slot": None, "label": "取消"},
        ],
    )
    st = bridge.read_state()
    assert st["fork_options"][0]["slot"] == 2
    assert st["fork_options"][0]["op"] == "save"
    assert st["fork_options"][1]["op"] == "cancel"
    assert "slot" not in st["fork_options"][1]

    # send_user_message with kind="save_confirm" records slot/op and clears buttons
    sent = bridge.send_user_message("确认存2号槽", kind="save_confirm", slot=2, op="save")
    assert sent["ok"] is True
    assert sent["message"]["slot"] == 2
    assert sent["message"]["op"] == "save"
    assert bridge.read_state()["fork_options"] == []

    # clear_stale_interactive_state deletes all new snapshot files
    bridge.clear_stale_interactive_state("游戏退出")
    for fname in new_files:
        assert not (tmp_path / fname).exists(), fname


def test_pet_stt_save_confirm_natural_confirmation_override_and_cancel(tmp_path: Path) -> None:
    bridge = MCPHudBridge(tmp_path)
    opts = [
        {"index": 0, "kind": "save_confirm", "op": "save", "slot": 1, "label": "存到 1 号槽（已有旧档）", "recommended": True},
        {"index": 1, "kind": "save_confirm", "op": "save", "slot": 2, "label": "改存 2 号槽（空槽）", "recommended": False},
        {"index": 2, "kind": "save_confirm", "op": "cancel", "slot": None, "label": "暂不存档", "recommended": False},
    ]

    for phrase in ("好", "行", "可以", "存吧", "听你的"):
        m = match_spoken_save_confirm(phrase, opts)
        assert m is not None and m["op"] == "save" and m["slot"] == 1, phrase

    # Explicit slot override to an unoffered slot (5)
    res5 = handle_stt_transcript("改存5号槽", bridge=bridge, has_active_fork=True, fork_options=opts)
    assert res5["accepted"] is True
    assert res5["kind"] == "save_confirm"
    assert res5["matched"]["op"] == "save"
    assert res5["matched"]["slot"] == 5

    # Alternative slot ("换一个") picks slot 2
    m_alt = match_spoken_save_confirm("换一个", opts)
    assert m_alt is not None and m_alt["slot"] == 2 and m_alt["op"] == "save"

    # Explicit option/slot pick ("选2号")
    m_2 = match_spoken_save_confirm("选2号", opts)
    assert m_2 is not None and m_2["slot"] == 2

    # Cancel phrases
    for phrase in ("取消", "先不存", "别存了"):
        m_c = match_spoken_save_confirm(phrase, opts)
        assert m_c is not None and m_c["op"] == "cancel", phrase

    # Verify bridge inbox received save_confirm message for slot 5
    polled = bridge.poll_user_messages(mark_read=True)
    assert len(polled["messages"]) == 1
    assert polled["messages"][0]["kind"] == "save_confirm"
    assert polled["messages"][0]["slot"] == 5
    assert polled["messages"][0]["op"] == "save"


# ---------------------------------------------------------------------------
# 3. BattleSessionService New Phases & Hard Save/Load Confirmation Gate
# ---------------------------------------------------------------------------


def test_mcp_service_phase_priority_save_slots_and_confirmation_gate(tmp_path: Path) -> None:
    adapter = MockCampaignAdapter(tmp_path / ".autorpg_bridge")
    adapter.save_slots = _sample_save_slots()
    cfg = AppConfig(engine=EngineConfig(action_delay_seconds=0.0))
    svc = BattleSessionService(config=cfg, sleep_fn=lambda _: None, allow_world_actions=True)
    svc.attach_existing_adapter(adapter)

    # Priority: battle > card_select > battle_info > dialog_choice > cp_select > title > quest_map
    adapter.title_state = {"seq": 1, "awaiting_title": True, "has_cp_bonus": True}
    w_title = svc.observe_world(wait_seconds=0.0)
    assert w_title["phase"] == "title"
    assert w_title["save_slots"]["first_empty_slot"] == 2

    adapter.cp_state = {"seq": 2, "awaiting_cp": True, "avail_points": 5, "start_type": 0, "options": []}
    assert svc.observe_world(wait_seconds=0.0)["phase"] == "cp_select"

    adapter.dialog_state = {"seq": 3, "awaiting_dialog": True, "kind": "story", "options": [{"index": 0, "label": "继续"}]}
    assert svc.observe_world(wait_seconds=0.0)["phase"] == "dialog_choice"

    adapter.battle_info = {"seq": 4, "enemy_name": "魔军", "hp": 500}
    assert svc.observe_world(wait_seconds=0.0)["phase"] == "battle_info"

    adapter.card_select = {"seq": 5, "candidates": [{"index": 0, "name": "希露"}]}
    assert svc.observe_world(wait_seconds=0.0)["phase"] == "card_select"

    adapter.in_battle = True
    assert svc.observe_world(wait_seconds=0.0)["phase"] == "battle"

    # Hard confirmation gate: save_game & load_game MUST reject confirmed=False or slot < 0
    adapter.in_battle = False
    for act in ("save_game", "load_game"):
        blocked = svc.advance_world(action=act, seq=10, slot=1, confirmed=False, wait_seconds=0.0)
        assert blocked["ok"] is False
        assert "confirmed=True" in blocked["error"]

        bad_slot = svc.advance_world(action=act, seq=10, slot=-1, confirmed=True, wait_seconds=0.0)
        assert bad_slot["ok"] is False
        assert "confirmed=True" in bad_slot["error"]

    # No execute_save_op call should have leaked through
    assert not any(c[0] == "save_op" for c in adapter.calls)

    # With confirmed=True and valid slot, executes cleanly
    ok_save = svc.advance_world(action="save_game", seq=10, slot=2, confirmed=True, wait_seconds=0.0)
    assert ok_save["ok"] is True
    assert ("save_op", {"seq": 10, "op": "save", "slot": 2, "confirmed": True}) in adapter.calls

    ok_load = svc.advance_world(action="load_game", seq=10, slot=1, confirmed=True, wait_seconds=0.0)
    assert ok_load["ok"] is True
    assert ("save_op", {"seq": 10, "op": "load", "slot": 1, "confirmed": True}) in adapter.calls

    ok_title = svc.advance_world(action="title_action", seq=1, title_action="new_game", wait_seconds=0.0)
    assert ok_title["ok"] is True
    assert ("title_action", {"seq": 1, "action": "new_game"}) in adapter.calls

    ok_cp = svc.advance_world(action="cp_select", seq=2, toggle_indices=[0, 2], confirm=True, wait_seconds=0.0)
    assert ok_cp["ok"] is True
    assert ("cp_ops", {"seq": 2, "toggle_indices": [0, 2], "confirm": True}) in adapter.calls

    ok_dlg = svc.advance_world(action="dialog_choice", seq=3, option_index=1, wait_seconds=0.0)
    assert ok_dlg["ok"] is True
    assert ("dialog_choice", {"seq": 3, "option_index": 1}) in adapter.calls

    ok_unread = svc.advance_world(action="set_auto_skip_unread", auto_skip_unread=True, wait_seconds=0.0)
    assert ok_unread["ok"] is True
    assert adapter.auto_skip_unread_flag is True


def test_mcp_server_exposes_new_advance_world_params_without_breaking_tool_set(tmp_path: Path) -> None:
    adapter = MockCampaignAdapter(tmp_path / ".autorpg_bridge")
    svc = BattleSessionService(sleep_fn=lambda _: None, allow_world_actions=True)
    svc.attach_existing_adapter(adapter)
    server = build_mcp_server(svc)

    async def _run() -> None:
        tools = await server.list_tools()
        assert len(tools) == 11
        res_blocked = await server.call_tool(
            "advance_world",
            {"action": "save_game", "seq": 1, "slot": 0, "confirmed": False, "wait_seconds": 0.0},
        )
        assert not getattr(res_blocked, "isError", False)
        assert not any(c[0] == "save_op" for c in adapter.calls)

        res_ok = await server.call_tool(
            "advance_world",
            {"action": "save_game", "seq": 1, "slot": 0, "confirmed": True, "wait_seconds": 0.0},
        )
        assert not getattr(res_ok, "isError", False)
        assert ("save_op", {"seq": 1, "op": "save", "slot": 0, "confirmed": True}) in adapter.calls

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. CompanionRunner(autonomous=True) End-to-End Mock Loops
# ---------------------------------------------------------------------------


def test_autonomous_title_screen_never_acts_silently_and_recommends_existing_journal_slot(tmp_path: Path) -> None:
    jdir = tmp_path / "campaigns"
    # Pre-seed an AI journal on slot 1 which still exists in save_slots
    prev = CampaignJournal(slot=1, base_dir=jdir)
    prev.update_progress(turn=3, next_goal="继续推赫尔曼")
    prev.save()

    adapter = MockCampaignAdapter(tmp_path / ".autorpg_bridge")
    adapter.title_state = {"seq": 11, "awaiting_title": True, "has_cp_bonus": True}
    adapter.save_slots = _sample_save_slots(first_empty=2)

    svc = BattleSessionService(sleep_fn=lambda _: None, allow_world_actions=True)
    svc.attach_existing_adapter(adapter)
    llm = FakeLLMClient()
    runner = CompanionRunner(
        svc,
        llm,
        autonomous=True,
        journal_dir=jdir,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )

    # Tick 1: posts title confirmation, MUST NOT call title_action or load_game yet
    r1 = runner.step_once()
    assert r1["action"] == "title"
    assert r1["detail"]["waiting"] is True
    assert runner.pending_save_confirm is not None
    assert runner.pending_save_confirm["options"][0]["op"] == "load"
    assert runner.pending_save_confirm["options"][0]["slot"] == 1
    assert not any(c[0] in ("title_action", "save_op") for c in adapter.calls)
    # Auto-skip-unread should be enabled automatically in autonomous mode
    assert adapter.auto_skip_unread_flag is True

    # Tick 2 without confirmation: still waiting, no duplicate action
    r2 = runner.step_once()
    assert r2["action"] == "title"
    assert not any(c[0] in ("title_action", "save_op") for c in adapter.calls)

    # Player confirms via spoken "读吧"
    hud = MCPHudBridge(adapter.bridge_dir)
    hud.send_user_message("读吧", kind="directive")
    r3 = runner.step_once()
    assert r3["action"] == "save_confirm"
    assert r3["detail"]["op"] == "load"
    assert r3["detail"]["slot"] == 1
    assert ("save_op", {"seq": 10, "op": "load", "slot": 1, "confirmed": True}) in adapter.calls
    assert runner.journal.slot == 1
    assert runner.journal.next_goal == "继续推赫尔曼"


def test_autonomous_title_new_game_cp_smart_model_fork_and_dialog_journal_loop(tmp_path: Path) -> None:
    jdir = tmp_path / "campaigns"
    adapter = MockCampaignAdapter(tmp_path / ".autorpg_bridge")
    adapter.title_state = {"seq": 20, "awaiting_title": True, "has_cp_bonus": True}
    adapter.save_slots = _sample_save_slots(first_empty=2)

    svc = BattleSessionService(sleep_fn=lambda _: None, allow_world_actions=True)
    svc.attach_existing_adapter(adapter)

    llm = FakeLLMClient(
        responses=[
            # 1) CP selection (must route to smart_model!)
            # Option 2 costs 4, option 0 costs 2, option 1 costs 3 (total 6 > 5 -> budget guard keeps valid subset!)
            ({"toggle_indices": [0, 1, 2], "say": "先点经验加成和初期资源，开局最稳！"}, 420),
            # 2) Autonomous map fork decision
            ({"chosen_index": 1, "reason": "右边有宝箱且风险低", "say": "我直接走右边拿宝箱，血线更稳！"}, 210),
            # 3) Autonomous dialog choice
            ({"option_index": 1, "reason": "接受援军更赚", "say": "这里选接受援军，战力立刻提升！"}, 180),
        ]
    )
    runner = CompanionRunner(
        svc,
        llm,
        autonomous=True,
        journal_dir=jdir,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )

    # Step 1: Title screen proposes new_game on empty slot 2
    r_title = runner.step_once()
    assert r_title["action"] == "title"
    assert runner.pending_save_confirm["options"][0]["op"] == "new_game"
    assert runner.pending_save_confirm["options"][0]["slot"] == 2

    # Player clicks confirm button for new_game
    hud = MCPHudBridge(adapter.bridge_dir)
    hud.send_user_message("确认开新档", kind="save_confirm", slot=2, op="new_game")
    r_ng = runner.step_once()
    assert r_ng["action"] == "save_confirm"
    assert ("title_action", {"seq": 20, "action": "new_game"}) in adapter.calls

    # Step 2: CP selection screen -> uses smart_model & enforces avail_points budget (5 CP)
    adapter.cp_state = {
        "seq": 21,
        "awaiting_cp": True,
        "avail_points": 5,
        "start_type": 0,
        "options": [
            {"index": 0, "cost": 2, "selected": False, "enabled": True, "name": "经验+20%", "desc": "升级更快"},
            {"index": 1, "cost": 3, "selected": False, "enabled": True, "name": "初期食券", "desc": "开局强化"},
            {"index": 2, "cost": 4, "selected": False, "enabled": True, "name": "超级神器", "desc": "太贵超预算"},
        ],
    }
    r_cp = runner.step_once()
    assert r_cp["action"] == "cp_select"
    assert llm.calls[0]["model"] == llm.smart_model
    # Only [0, 1] fit in 5 CP (2 + 3 = 5); index 2 (cost 4) must be clipped by budget guard!
    assert ("cp_ops", {"seq": 21, "toggle_indices": [0, 1], "confirm": True}) in adapter.calls
    assert runner.journal.cp_bonuses == ["经验+20%", "初期食券"]

    # Step 3: Map fork in autonomous mode -> decides & advances immediately without blocking
    adapter.map_state = {
        "seq": 22,
        "quest_name": "利萨斯防卫战",
        "party_hp": 850,
        "party_max_hp": 1000,
        "selectable": [
            {"index": 0, "branch_type": 0, "label": "左路硬刚强敌"},
            {"index": 1, "branch_type": 2, "label": "右路拿宝箱"},
        ],
    }
    r_fork = runner.step_once()
    assert r_fork["action"] == "map_fork"
    assert runner.pending_fork is None
    assert ("map_selection", {"seq": 22, "branch_type": 2}) in adapter.calls
    assert any(d["category"] == "map_fork" and d["choice"] == "右路拿宝箱" for d in runner.journal.recent_decisions)

    # Step 4: Dialog choice in autonomous mode -> decides & logs to journal
    adapter.dialog_state = {
        "seq": 23,
        "awaiting_dialog": True,
        "kind": "story_branch",
        "options": [
            {"index": 0, "label": "独自前进"},
            {"index": 1, "label": "接受援军"},
        ],
    }
    r_dlg = runner.step_once()
    assert r_dlg["action"] == "dialog_choice"
    assert ("dialog_choice", {"seq": 23, "option_index": 1}) in adapter.calls
    assert any(d["category"] == "dialog_choice" and d["choice"] == "接受援军" for d in runner.journal.recent_decisions)


def test_autonomous_voice_save_confirmation_default_and_override_slot(tmp_path: Path) -> None:
    jdir = tmp_path / "campaigns"
    adapter = MockCampaignAdapter(tmp_path / ".autorpg_bridge")
    adapter.save_slots = _sample_save_slots(first_empty=2, current_turn=5)
    svc = BattleSessionService(sleep_fn=lambda _: None, allow_world_actions=True)
    svc.attach_existing_adapter(adapter)

    llm = FakeLLMClient()
    runner = CompanionRunner(
        svc,
        llm,
        autonomous=True,
        journal_dir=jdir,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    runner.journal.update_progress(cp_bonuses=["经验+20%"], next_goal="稳推主线")
    hud = MCPHudBridge(adapter.bridge_dir)

    # Case A: Player says "保存一下" -> prompts confirmation for empty slot 2, NEVER saves yet
    hud.send_user_message("保存一下", kind="directive")
    r1 = runner.step_once()
    assert r1["action"] == "request_save"
    assert runner.pending_save_confirm is not None
    assert runner.pending_save_confirm["options"][0]["slot"] == 2
    assert not any(c[0] == "save_op" for c in adapter.calls)

    # Player says "改存5号槽" -> NOT in offered options, MUST trigger second confirmation first!
    hud.send_user_message("改存5号槽", kind="directive")
    r2 = runner.step_once()
    assert r2["action"] == "save_confirm_reprompt"
    assert r2["detail"]["waiting"] is True
    assert r2["detail"]["slot"] == 5
    assert not any(c[0] == "save_op" for c in adapter.calls)

    # Second confirmation ("存吧") -> executes confirmed save on slot 5 & writes slot_5.json
    hud.send_user_message("存吧", kind="directive")
    r2b = runner.step_once()
    assert r2b["action"] == "save_confirm"
    assert r2b["detail"]["op"] == "save"
    assert r2b["detail"]["ok"] is True
    assert r2b["detail"]["slot"] == 5
    assert ("save_op", {"seq": 10, "op": "save", "slot": 5, "confirmed": True}) in adapter.calls
    assert (jdir / "slot_5.json").exists()
    loaded5 = CampaignJournal.load(5, base_dir=jdir)
    assert loaded5.slot == 5
    assert loaded5.current_turn == 5
    assert loaded5.cp_bonuses == ["经验+20%"]

    # Case B: Next time player says "存档", recommends current campaign slot 5, and "存吧" confirms it
    adapter.save_slots["slots"][-1]["exists"] = True
    adapter.save_slots["slots"][-1]["title"] = "AI第5回合"
    hud.send_user_message("存档", kind="directive")
    r3 = runner.step_once()
    assert r3["action"] == "request_save"
    assert runner.pending_save_confirm["options"][0]["slot"] == 5
    assert "已有旧档" in runner.pending_save_confirm["options"][0]["label"]

    hud.send_user_message("存吧", kind="directive")
    r4 = runner.step_once()
    assert r4["action"] == "save_confirm"
    assert r4["detail"]["slot"] == 5
    assert adapter.calls.count(("save_op", {"seq": 10, "op": "save", "slot": 5, "confirmed": True})) == 2


def test_non_autonomous_mode_still_pauses_on_map_fork_and_cli_flags(tmp_path: Path) -> None:
    adapter = MockCampaignAdapter(tmp_path / ".autorpg_bridge")
    adapter.map_state = {
        "seq": 30,
        "quest_name": "测试岔路",
        "party_hp": 700,
        "party_max_hp": 1000,
        "selectable": [
            {"index": 0, "branch_type": 0, "label": "左路"},
            {"index": 1, "branch_type": 2, "label": "右路"},
        ],
    }
    svc = BattleSessionService(sleep_fn=lambda _: None, allow_world_actions=True)
    svc.attach_existing_adapter(adapter)
    llm = FakeLLMClient(
        responses=[({"recommended_index": 1, "reason": "右路更安全", "say": "推荐走右路，听我的吗？"}, 120)]
    )

    runner = CompanionRunner(
        svc,
        llm,
        autonomous=False,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    assert runner.auto_skip_unread is False
    res = runner.step_once()
    assert res["action"] == "map_fork"
    assert res["detail"]["waiting"] is True
    assert runner.pending_fork is not None
    assert not any(c[0] == "map_selection" for c in adapter.calls)

    # CLI flags check
    parser = build_arg_parser()
    args_auto = parser.parse_args(["--autonomous", "--journal-dir", str(tmp_path)])
    assert args_auto.autonomous is True
    assert args_auto.journal_dir == str(tmp_path)
    assert args_auto.auto_skip_unread is None  # resolved to True by CompanionRunner when autonomous=True

    args_no_skip = parser.parse_args(["--autonomous", "--no-auto-skip-unread"])
    assert args_no_skip.autonomous is True
    assert args_no_skip.auto_skip_unread is False


def test_autonomous_voice_directive_updates_journal_goal_and_boss_win_prompts_save(tmp_path: Path) -> None:
    jdir = tmp_path / "campaigns"
    adapter = MockCampaignAdapter(tmp_path / ".autorpg_bridge")
    adapter.save_slots = _sample_save_slots(can_save=True, first_empty=2, current_turn=6)
    svc = BattleSessionService(sleep_fn=lambda _: None, allow_world_actions=True)
    svc.attach_existing_adapter(adapter)

    llm = FakeLLMClient(
        responses=[
            (
                {
                    "intent": "directive",
                    "reply": "收到！这周目优先救赫尔曼！",
                    "directive": "优先救赫尔曼并稳住前排血线",
                },
                160,
            ),
            ({"say": "漂亮，魔人凯布利斯拿下啦！"}, 140),
        ]
    )
    runner = CompanionRunner(
        svc,
        llm,
        autonomous=True,
        journal_dir=jdir,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    hud = MCPHudBridge(adapter.bridge_dir)

    # 1. Player voices a strategic directive -> updates journal.next_goal
    hud.send_user_message("这周目优先救赫尔曼，前排注意保血", kind="directive")
    runner.step_once()
    assert runner.journal.next_goal == "优先救赫尔曼并稳住前排血线"

    # 2. Simulate finishing a BOSS battle and returning to map with can_save=True -> auto-prompts save confirm
    runner._active_battle = {
        "enemy_name": "魔人凯布利斯",
        "is_boss": True,
        "start_hp": 1000,
        "min_hp": 850,
        "last_hp": 900,
        "max_hp": 1000,
        "turns": 3,
    }
    adapter.map_state = {
        "seq": 40,
        "quest_name": "赫尔曼解放",
        "party_hp": 900,
        "party_max_hp": 1000,
        "selectable": [{"index": 0, "branch_type": 0, "label": "前进"}],
    }
    res = runner.step_once()
    assert res["action"] == "request_save"
    assert runner.pending_save_confirm is not None
    assert runner.pending_save_confirm["options"][0]["slot"] == 2
    assert not any(c[0] == "save_op" for c in adapter.calls)


# ---------------------------------------------------------------------------
# 5. Blind-Review Security & Edge-Case Regression Tests (P0-5, P1-1~5, P2-1~2)
# ---------------------------------------------------------------------------


def test_p0_5_and_p1_3_spoken_save_confirm_strict_safety_guards(tmp_path: Path) -> None:
    bridge = MCPHudBridge(tmp_path)
    opts = [
        {"index": 0, "kind": "save_confirm", "op": "save", "slot": 1, "label": "存到 1 号槽（空槽）", "recommended": True},
        {"index": 1, "kind": "save_confirm", "op": "save", "slot": 7, "label": "改存 7 号槽（空槽）", "recommended": False},
        {"index": 2, "kind": "save_confirm", "op": "cancel", "slot": None, "label": "暂不存档", "recommended": False},
    ]
    title_opts = [
        {"index": 0, "kind": "save_confirm", "op": "new_game", "slot": 2, "label": "开新档", "recommended": True},
        {"index": 1, "kind": "save_confirm", "op": "cancel", "slot": None, "label": "先不操作", "recommended": False},
    ]

    # Questions and negated slot/action utterances MUST NEVER return save/load/new_game
    blocked_utterances = [
        "不要存5号槽",
        "别用5号槽",
        "不是5号槽",
        "不要覆盖5号槽",
        "先别存5号槽",
        "别开新档",
        "要开新档吗",
        "存5号槽吗",
        "存吧？",
        "选2号呢",
        "走吧",
        "左边",
        "第一",
        "改存999号槽",
        "改存1000号槽",
        "改存-1号槽",
    ]
    for phrase in blocked_utterances:
        m1 = match_spoken_save_confirm(phrase, opts)
        assert m1 is None or m1.get("op") == "cancel", f"Unexpected match for {phrase!r}: {m1}"
        m2 = match_spoken_save_confirm(phrase, title_opts)
        assert m2 is None or m2.get("op") == "cancel", f"Unexpected title match for {phrase!r}: {m2}"

    # handle_stt_transcript MUST NOT fall through to match_spoken_fork_choice on "走吧"/"左边"/"第一"
    for fork_phrase in ("走吧", "左边", "第一", "不要存5号槽"):
        res = handle_stt_transcript(fork_phrase, bridge=bridge, has_active_fork=True, fork_options=opts)
        assert res["kind"] == "directive", f"Leaked into save_confirm for {fork_phrase!r}: {res}"

    # "选2号" (no 槽/存/读) strictly picks 1-based option #2 (slot 7), NOT slot 2!
    m_opt2 = match_spoken_save_confirm("选2号", opts)
    assert m_opt2 is not None and m_opt2["slot"] == 7

    # Explicit "改存2号槽" parses slot number 2
    m_slot2 = match_spoken_save_confirm("改存2号槽", opts)
    assert m_slot2 is not None and m_slot2["slot"] == 2 and m_slot2["op"] == "save"

    # CompanionRunner fail-closed when receiving kind="save_confirm" with missing/invalid op
    adapter = MockCampaignAdapter(tmp_path / ".autorpg_bridge")
    adapter.save_slots = _sample_save_slots(first_empty=2)
    svc = BattleSessionService(sleep_fn=lambda _: None, allow_world_actions=True)
    svc.attach_existing_adapter(adapter)
    runner = CompanionRunner(svc, FakeLLMClient(), autonomous=True, journal_dir=tmp_path / "j", sleep_fn=lambda _: None, log_fn=lambda _: None)
    runner.request_save_confirmation()
    out = runner.handle_user_message({"id": 99, "kind": "save_confirm", "text": "误触消息", "slot": 2})
    assert out["intent"] == "save_confirm_rejected"
    assert runner.pending_save_confirm is not None
    assert not any(c[0] == "save_op" for c in adapter.calls)


def test_p1_1_override_occupied_slot_warns_and_requires_second_confirm(tmp_path: Path) -> None:
    jdir = tmp_path / "campaigns"
    adapter = MockCampaignAdapter(tmp_path / ".autorpg_bridge")
    adapter.save_slots = _sample_save_slots(
        first_empty=2,
        current_turn=7,
        slots=[
            {"slot": 0, "exists": True, "title": "旧主线", "turn": 2, "info": "利萨斯"},
            {"slot": 2, "exists": False, "title": "", "turn": 0, "info": ""},
            {"slot": 5, "exists": True, "title": "重要旧档", "turn": 4, "info": "自由都市"},
        ],
    )
    svc = BattleSessionService(sleep_fn=lambda _: None, allow_world_actions=True)
    svc.attach_existing_adapter(adapter)
    runner = CompanionRunner(svc, FakeLLMClient(), autonomous=True, journal_dir=jdir, sleep_fn=lambda _: None, log_fn=lambda _: None)
    hud = MCPHudBridge(adapter.bridge_dir)

    runner.request_save_confirmation()
    # Spoken override to occupied slot 5 MUST NOT immediately overwrite
    hud.send_user_message("改存5号槽", kind="directive")
    r_warn = runner.step_once()
    assert r_warn["action"] == "save_confirm_reprompt"
    assert r_warn["detail"]["exists"] is True
    assert "Turn 4" in r_warn["detail"]["say"] and "覆盖" in r_warn["detail"]["say"]
    assert not any(c[0] == "save_op" for c in adapter.calls)

    # Confirm overwrite -> now saves to slot 5
    hud.send_user_message("存吧", kind="directive")
    r_ok = runner.step_once()
    assert r_ok["action"] == "save_confirm"
    assert r_ok["detail"]["ok"] is True
    assert ("save_op", {"seq": 10, "op": "save", "slot": 5, "confirmed": True}) in adapter.calls


def test_p1_2_refresh_saves_fail_closed_and_last_op_ok_check(tmp_path: Path) -> None:
    jdir = tmp_path / "campaigns"
    adapter = MockCampaignAdapter(tmp_path / ".autorpg_bridge")
    adapter.save_slots = None  # No snapshot initially
    svc = BattleSessionService(sleep_fn=lambda _: None, allow_world_actions=True)
    svc.attach_existing_adapter(adapter)
    runner = CompanionRunner(svc, FakeLLMClient(), autonomous=True, journal_dir=jdir, sleep_fn=lambda _: None, log_fn=lambda _: None)

    # 1. Missing save_slots triggers refresh_saves and fails closed (never guesses slot 0!)
    res_no = runner.request_save_confirmation()
    assert res_no["ok"] is False
    assert res_no["reason"] == "no_save_slots"
    assert runner.pending_save_confirm is None
    assert any(c[0] == "save_op" and c[1]["op"] == "refresh" for c in adapter.calls)

    # 2. If save_game returns last_op_ok=False in post-save snapshot, do NOT update journal
    adapter.save_slots = _sample_save_slots(can_save=True, first_empty=2)

    orig_exec_save = adapter.execute_save_op

    def _failing_write(seq: int, op: str, slot: int, *, confirmed: bool = False) -> bool:
        ok = orig_exec_save(seq, op, slot, confirmed=confirmed)
        if op == "save":
            adapter.save_slots["last_op_ok"] = False
        return ok

    adapter.execute_save_op = _failing_write  # type: ignore[method-assign]
    r_req = runner.request_save_confirmation()
    assert r_req["ok"] is True
    hud = MCPHudBridge(adapter.bridge_dir)
    hud.send_user_message("存吧", kind="directive")
    r_fail = runner.step_once()
    assert r_fail["action"] == "save_confirm"
    assert r_fail["detail"]["ok"] is False
    assert runner.journal.slot is None
    assert not (jdir / "slot_2.json").exists()


def test_p1_5_non_autonomous_run_forever_sleeps_on_dialog_and_cp(tmp_path: Path) -> None:
    adapter = MockCampaignAdapter(tmp_path / ".autorpg_bridge")
    svc = BattleSessionService(sleep_fn=lambda _: None, allow_world_actions=True)
    svc.attach_existing_adapter(adapter)

    sleeps: List[float] = []
    runner = CompanionRunner(
        svc,
        FakeLLMClient(),
        autonomous=False,
        poll_interval=0.1,
        sleep_fn=sleeps.append,
        log_fn=lambda _: None,
    )

    adapter.dialog_state = {"seq": 1, "active": True, "kind": "adv_selection", "options": [{"index": 0, "label": "A"}]}
    runner.run_forever(max_ticks=3)
    assert len(sleeps) == 2

    sleeps.clear()
    adapter.dialog_state = None
    adapter.cp_state = {"seq": 2, "active": True, "avail_points": 5, "start_type": 0, "options": []}
    runner.run_forever(max_ticks=3)
    assert len(sleeps) == 2


def test_p2_1_and_p2_2_dangerous_yes_no_escalates_and_strict_bool_gate(tmp_path: Path) -> None:
    adapter = MockCampaignAdapter(tmp_path / ".autorpg_bridge")
    svc = BattleSessionService(sleep_fn=lambda _: None, allow_world_actions=True)
    svc.attach_existing_adapter(adapter)

    # P2-2: strict bool/int confirmation gate rejects truthy strings/ints and bool slot
    for bad_kwargs in (
        {"action": "save_game", "seq": 1, "slot": 0, "confirmed": "yes"},
        {"action": "save_game", "seq": 1, "slot": 0, "confirmed": 1},
        {"action": "save_game", "seq": 1, "slot": True, "confirmed": True},
        {"action": "load_game", "seq": 1, "slot": False, "confirmed": True},
    ):
        r = svc.advance_world(wait_seconds=0.0, **bad_kwargs)  # type: ignore[arg-type]
        assert r["ok"] is False, bad_kwargs
    assert not any(c[0] == "save_op" for c in adapter.calls)

    # P2-1: dangerous yes_no dialog escalates to player confirmation (never auto-clicks Yes)
    llm = FakeLLMClient(
        responses=[
            ({"option_index": 0, "reason": "正常推进剧情", "say": "安全剧情我选接受任务！"}, 100),
        ]
    )
    runner = CompanionRunner(svc, llm, autonomous=True, journal_dir=tmp_path / "j", sleep_fn=lambda _: None, log_fn=lambda _: None)

    adapter.dialog_state = {
        "seq": 50,
        "active": True,
        "kind": "yes_no",
        "caption": "是否覆盖并删除当前存档数据？",
        "options": [{"index": 0, "label": "是"}, {"index": 1, "label": "否"}],
    }
    r_danger = runner.step_once()
    assert r_danger["action"] == "dialog_choice"
    assert r_danger["detail"]["waiting"] is True
    assert r_danger["detail"]["dangerous"] is True
    assert runner.pending_dialog_confirm is not None
    assert not any(c[0] == "dialog_choice" for c in adapter.calls)
    assert len(llm.calls) == 0

    # Safe dialog injects caption into LLM payload and executes automatically
    adapter.dialog_state = {
        "seq": 51,
        "active": True,
        "kind": "adv_selection",
        "caption": "选择下一站支援的国家",
        "options": [{"index": 0, "label": "支援利萨斯"}, {"index": 1, "label": "支援赫尔曼"}],
    }
    r_safe = runner.step_once()
    assert r_safe["action"] == "dialog_choice"
    assert ("dialog_choice", {"seq": 51, "option_index": 0}) in adapter.calls
    assert "选择下一站支援的国家" in llm.calls[0]["messages"][1]["content"]


# ---------------------------------------------------------------------------
# 6. Real Cross-Line Contract Integration Test (Real Rance10BridgeAdapter TSV!)
# ---------------------------------------------------------------------------


def test_real_rance10_adapter_tsv_contract_end_to_end(tmp_path: Path) -> None:
    """Instantiate real Rance10BridgeAdapter with TSV snapshots -> BattleSessionService -> CompanionRunner."""
    from adapters.rance10.adapter import Rance10BridgeAdapter

    bridge_dir = tmp_path / ".autorpg_bridge"
    bridge_dir.mkdir(parents=True, exist_ok=True)
    jdir = tmp_path / "campaigns"

    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    assert adapter.attach() is True

    svc = BattleSessionService(sleep_fn=lambda _: None, allow_world_actions=True)
    svc.attach_existing_adapter(adapter)

    llm = FakeLLMClient(
        responses=[
            # CP select via smart_model
            ({"toggle_indices": [0, 1], "say": "用战略脑挑经验与食券加成开局！"}, 300),
            # Story dialog via fast_model
            ({"option_index": 1, "reason": "增援更稳", "say": "这里选请希露支援！"}, 150),
        ]
    )
    runner = CompanionRunner(
        svc,
        llm,
        autonomous=True,
        journal_dir=jdir,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    hud = MCPHudBridge(bridge_dir)

    # 1. Real `title_state.r10` + `save_slots.r10` TSV (uses `active`, `slot_index`, `title_or_comment`)
    (bridge_dir / "title_state.r10").write_text("TITLE_HEADER\t101\t1\nEND\n", encoding="utf-8")
    (bridge_dir / "save_slots.r10").write_text(
        "SAVE_HEADER\t201\t1\t1\t2\t1\tTitle\n"
        "SLOT\t0\t1\t赫尔曼开局\t1\t普通\n"
        "SLOT\t1\t1\t利萨斯T3\t3\t普通\n"
        "SLOT\t2\t0\t\t0\t\n"
        "END\n",
        encoding="utf-8",
    )

    r_title = runner.step_once()
    assert r_title["action"] == "title"
    assert r_title["detail"]["waiting"] is True
    assert runner.pending_save_confirm["options"][0]["op"] == "new_game"
    assert runner.pending_save_confirm["options"][0]["slot"] == 2
    assert (bridge_dir / "auto_skip_unread.flag").exists()
    assert not (bridge_dir / "title_cmd.r10").exists()

    # Player confirms opening new game -> writes real `title_cmd.r10` ("101\n1\n")
    hud.send_user_message("开局吧", kind="directive")
    # Simulate game transitioning out of title into CP select after command
    (bridge_dir / "title_state.r10").write_text("TITLE_IDLE\t101\nEND\n", encoding="utf-8")
    (bridge_dir / "cp_state.r10").write_text(
        "CP_HEADER\t301\t5\t0\n"
        "CP_OPT\t0\t2\t0\t1\t经验+20%\t升级更快\n"
        "CP_OPT\t1\t3\t0\t1\t初期食券\t开局强化\n"
        "CP_OPT\t2\t4\t0\t0\t已锁定项\t未解锁\n"
        "END\n",
        encoding="utf-8",
    )
    r_ng = runner.step_once()
    assert r_ng["action"] == "save_confirm"
    assert (bridge_dir / "title_cmd.r10").read_text(encoding="ascii") == "101\n1\n"

    # 2. Real `cp_state.r10` (uses `active`, `is_selected`, `is_enabled`) -> writes `cp_cmd.r10`
    r_cp = runner.step_once()
    assert r_cp["action"] == "cp_select"
    assert llm.calls[0]["model"] == llm.smart_model
    assert (bridge_dir / "cp_cmd.r10").read_text(encoding="ascii") == "301\n2\n0\n1\n1\n"
    assert runner.journal.cp_bonuses == ["经验+20%", "初期食券"]

    # 3. Real `dialog_state.r10` (uses `active`, `caption`) -> writes `dialog_cmd.r10`
    (bridge_dir / "cp_state.r10").write_text("CP_IDLE\t301\nEND\n", encoding="utf-8")
    (bridge_dir / "dialog_state.r10").write_text(
        "DIALOG_HEADER\t401\tadv_selection\t选择同行伙伴\n"
        "OPT\t0\t独自探索\n"
        "OPT\t1\t请希露支援\n"
        "END\n",
        encoding="utf-8",
    )
    r_dlg = runner.step_once()
    assert r_dlg["action"] == "dialog_choice"
    assert (bridge_dir / "dialog_cmd.r10").read_text(encoding="ascii") == "401\n1\n"
    assert "选择同行伙伴" in llm.calls[1]["messages"][1]["content"]

    # 4. Real voice save confirmation -> writes `save_cmd.r10` ("201\n1\n2\n") & persists `slot_2.json`
    (bridge_dir / "dialog_state.r10").write_text("DIALOG_IDLE\t401\nEND\n", encoding="utf-8")
    hud.send_user_message("存档", kind="directive")
    r_save_req = runner.step_once()
    assert r_save_req["action"] == "request_save"
    assert runner.pending_save_confirm["options"][0]["slot"] == 2
    assert not (bridge_dir / "save_cmd.r10").exists()

    hud.send_user_message("存吧", kind="directive")
    r_save_do = runner.step_once()
    assert r_save_do["action"] == "save_confirm"
    assert r_save_do["detail"]["ok"] is True
    assert (bridge_dir / "save_cmd.r10").read_text(encoding="ascii") == "201\n1\n2\n"
    assert (jdir / "slot_2.json").exists()

    # Cleanup adapter flags
    adapter.close()


