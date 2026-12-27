"""Unit tests for `core.companion_runner` (FastLLMClient, sanitizer, CompanionRunner)."""

from __future__ import annotations

import http.client
import json
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest

from core.companion_runner import (
    CompanionRunner,
    FastLLMClient,
    sanitize_battle_steps,
)
from core.config import AppConfig, LLMConfig


class FakeLLMClient:
    """Deterministic in-memory stand-in for `FastLLMClient`."""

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


class FakeBattleSessionService:
    """In-memory mock of `BattleSessionService(allow_world_actions=True)`."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig()
        self.allow_world_actions = True
        self._hud_bridge = None

        self.inbox_queue: List[Dict[str, Any]] = []
        self.hud_paused: bool = False
        self.world_queue: List[Dict[str, Any]] = []
        self.default_world: Dict[str, Any] = {"ok": True, "phase": "idle", "in_battle": False}

        self.posted_messages: List[Dict[str, Any]] = []
        self.advance_calls: List[Dict[str, Any]] = []
        self.turn_plan_calls: List[Dict[str, Any]] = []
        self.observe_calls: int = 0
        self.next_advance_world: Dict[str, Any] = {"ok": True, "phase": "idle"}

    def poll_hud_messages(self, wait_seconds: float = 0.0, mark_read: bool = True) -> Dict[str, Any]:
        msgs = list(self.inbox_queue)
        if mark_read:
            self.inbox_queue.clear()
        return {"ok": True, "paused": self.hud_paused, "messages": msgs}

    def post_hud_message(
        self,
        text: str,
        kind: str = "commentary",
        title: str = "",
        fork_options: Optional[List[Dict[str, Any]]] = None,
        wait_for_speech: str = "none",
        speech_timeout: float = 6.0,
    ) -> Dict[str, Any]:
        entry = {
            "text": text,
            "kind": kind,
            "title": title,
            "fork_options": fork_options,
            "wait_for_speech": wait_for_speech,
        }
        self.posted_messages.append(entry)
        return {"ok": True, "message": {"id": len(self.posted_messages), "text": text}}

    def observe_world(
        self,
        compact: bool = True,
        wait_seconds: float = 0.0,
        consume_inbox: bool = True,
    ) -> Dict[str, Any]:
        self.observe_calls += 1
        if self.world_queue:
            return self.world_queue.pop(0)
        return dict(self.default_world)

    def advance_world(self, **kwargs: Any) -> Dict[str, Any]:
        self.advance_calls.append(kwargs)
        return {
            "ok": True,
            "action": kwargs.get("action"),
            "fast_forward_count": 3 if kwargs.get("action") == "fast_forward" else 0,
            "fast_forward_stop_reason": "battle_info",
            "world": dict(self.next_advance_world),
        }

    def execute_turn_plan(
        self,
        steps: List[Dict[str, Any]],
        reasoning: str = "",
        compact: bool = True,
        wait_for_speech: str = "started",
        speech_timeout: float = 5.0,
    ) -> Dict[str, Any]:
        self.turn_plan_calls.append(
            {
                "steps": steps,
                "reasoning": reasoning,
                "compact": compact,
                "wait_for_speech": wait_for_speech,
            }
        )
        return {
            "ok": True,
            "steps_requested": len(steps),
            "steps_executed": len(steps),
            "trace": steps,
            "observation": {"ok": True, "in_battle": True},
        }


def _sample_battle_state(*, ap: int = 3, is_boss: bool = False) -> Dict[str, Any]:
    return {
        "turn": 2,
        "is_boss_battle": is_boss,
        "resources": {"AP": ap, "max_AP": 5, "combo": 1},
        "allies": [
            {
                "id": "party",
                "name": "兰斯小队",
                "hp": 900,
                "max_hp": 1000,
                "buffs": ["攻击+20%"],
                "extra": {"party_bonuses": ["暴击率+15%"]},
            }
        ],
        "enemies": [
            {
                "id": "enemy_0",
                "name": "魔人凯布利斯" if is_boss else "魔军先锋",
                "hp": 4200,
                "max_hp": 5000,
                "intent": "下回合强力全体斩击",
                "extra": {"weak_point": "火", "race": "魔人"},
            }
        ],
        "available_actions": [
            {
                "action_id": "skill_1",
                "name": "火焰斩",
                "category": "attack",
                "usable": True,
                "cost": {"AP": 2},
                "description": "火属性 2.5倍 伤害，克制弱火敌人",
                "valid_targets": ["enemy_0"],
            },
            {
                "action_id": "skill_2",
                "name": "破甲突刺",
                "category": "attack",
                "usable": True,
                "cost": {"AP": 1},
                "description": "1.2倍 伤害并降低防御",
                "valid_targets": ["enemy_0"],
            },
            {
                "action_id": "skill_heavy",
                "name": "毁灭陨石",
                "category": "magic",
                "usable": True,
                "cost": {"AP": 4},
                "description": "5.0倍 大伤害",
                "valid_targets": ["enemy_0"],
            },
            {
                "action_id": "skill_locked",
                "name": "已冷却大招",
                "category": "attack",
                "usable": False,
                "cost": {"AP": 1},
            },
            {
                "action_id": "end_turn",
                "name": "结束回合",
                "category": "end_turn",
                "usable": True,
                "cost": {},
            },
        ],
    }


# ---------------------------------------------------------------------------
# 1. Voice Chat & Start/Push Auto-Transition
# ---------------------------------------------------------------------------


def test_voice_chat_replies_immediately_without_changing_idle_state() -> None:
    svc = FakeBattleSessionService()
    llm = FakeLLMClient(
        responses=[
            ({"intent": "chat", "reply": "这关魔军弱火，一会儿上火系打起来很轻松！", "directive": ""}, 380)
        ]
    )
    logs: List[str] = []
    runner = CompanionRunner(svc, llm, start_idle=True, sleep_fn=lambda _: None, log_fn=logs.append)

    svc.inbox_queue.append({"id": 1, "kind": "directive", "text": "这关难不难打呀"})
    res = runner.step_once()

    assert res["action"] == "idle_waiting"
    assert runner.running is False
    assert runner.paused is False
    assert svc.observe_calls == 0
    assert len(svc.posted_messages) == 1
    assert svc.posted_messages[0]["kind"] == "commentary"
    assert "弱火" in svc.posted_messages[0]["text"]
    assert any("llm=380ms" in ln and "语音闲聊" in ln for ln in logs)


def test_spoken_start_switches_to_auto_advance_linear_map() -> None:
    svc = FakeBattleSessionService()
    svc.world_queue.append(
        {
            "ok": True,
            "phase": "quest_map",
            "in_battle": False,
            "map": {
                "seq": 10,
                "quest_name": "利萨斯防卫战",
                "selectable": [{"index": 0, "branch_type": 1, "label": "前进"}],
            },
        }
    )
    llm = FakeLLMClient()
    runner = CompanionRunner(svc, llm, start_idle=True, sleep_fn=lambda _: None, log_fn=lambda _: None)

    assert runner.running is False
    svc.inbox_queue.append({"id": 1, "kind": "directive", "text": "开推！"})
    res = runner.step_once()

    # Zero-latency fast control word does NOT burn an LLM call
    assert len(llm.calls) == 0
    assert runner.running is True
    assert runner.paused is False
    assert res["action"] == "fast_forward"
    assert len(svc.advance_calls) == 1
    call = svc.advance_calls[0]
    assert call["action"] == "fast_forward"
    assert call["auto_result"] is True
    assert call["auto_skip_summary"] is True
    assert call["fast_forward_max_tiles"] == 15
    assert call["wait_for_speech"] == "none"


def test_directive_saved_and_consumed_in_next_battle_turn() -> None:
    svc = FakeBattleSessionService()
    llm = FakeLLMClient(
        responses=[
            ({"intent": "directive", "reply": "收到，下回合优先打火属性破弱点！", "directive": "优先放火焰斩打弱点"}, 410),
            ({"steps": ["skill_1", "skill_2", "end_turn"], "say": "按你说的先火焰斩打弱点再补破甲！"}, 450),
        ]
    )
    runner = CompanionRunner(svc, llm, start_idle=False, sleep_fn=lambda _: None, log_fn=lambda _: None)

    svc.inbox_queue.append({"id": 1, "kind": "directive", "text": "下回合优先打火弱点"})
    svc.world_queue.append({"ok": True, "phase": "battle", "in_battle": True, "state": _sample_battle_state(ap=3)})
    res = runner.step_once()

    assert res["action"] == "battle_turn"
    assert runner.pending_directive is None  # Consumed after successful turn execution
    battle_prompt_payload = json.loads(llm.calls[1]["messages"][1]["content"])
    assert battle_prompt_payload["pending_directive"] == "优先放火焰斩打弱点"
    assert len(svc.turn_plan_calls) == 1
    assert [s["action_id"] for s in svc.turn_plan_calls[0]["steps"]] == ["skill_1", "skill_2", "end_turn"]


# ---------------------------------------------------------------------------
# 2. Battle AP Budget & Safety Sanitizer + Model Routing
# ---------------------------------------------------------------------------


def test_sanitize_battle_steps_enforces_ap_budget_usability_and_no_spam() -> None:
    state = _sample_battle_state(ap=3)
    # LLM hallucinates: locked skill, nonexistent skill, skill_1 (2AP), duplicate skill_1 (blocked),
    # skill_heavy (4AP > remaining 1AP), skill_2 (1AP -> fits!)
    raw = ["skill_locked", "ghost_skill", "skill_1", "skill_1", "skill_heavy", "skill_2"]
    steps, used_fallback = sanitize_battle_steps(raw, state, max_plan_steps=6)

    assert used_fallback is False
    assert [s["action_id"] for s in steps] == ["skill_1", "skill_2", "end_turn"]
    assert steps[0]["target_id"] == "enemy_0"
    assert steps[1]["target_id"] == "enemy_0"
    assert steps[2]["target_id"] is None


def test_sanitize_battle_steps_all_invalid_falls_back_to_best_damage_plus_end_turn() -> None:
    state = _sample_battle_state(ap=3)
    # skill_heavy needs 4AP (too expensive), skill_locked unusable, fake nonexistent
    steps, used_fallback = sanitize_battle_steps(["fake", "skill_locked", "skill_heavy"], state)

    assert used_fallback is True
    # Highest affordable damage skill is skill_1 (2.5x fire) + end_turn
    assert [s["action_id"] for s in steps] == ["skill_1", "end_turn"]
    assert steps[0]["target_id"] == "enemy_0"


def test_boss_battle_routes_to_smart_model_and_calls_execute_turn_plan() -> None:
    svc = FakeBattleSessionService()
    llm = FakeLLMClient(
        responses=[
            ({"steps": ["skill_1", "end_turn"], "say": "BOSS弱火，先用火焰斩打一波爆发！"}, 520),
            ({"steps": ["skill_2", "end_turn"], "say": "杂兵直接破甲收掉！"}, 310),
        ],
        fast_model="deepseek-chat",
        smart_model="deepseek-reasoner",
    )
    runner = CompanionRunner(svc, llm, start_idle=False, sleep_fn=lambda _: None, log_fn=lambda _: None)

    out_boss = runner.plan_battle_turn(_sample_battle_state(ap=3, is_boss=True))
    out_normal = runner.plan_battle_turn(_sample_battle_state(ap=3, is_boss=False))

    assert out_boss["model"] == "deepseek-reasoner"
    assert out_normal["model"] == "deepseek-chat"
    assert llm.calls[0]["model"] == "deepseek-reasoner"
    assert llm.calls[1]["model"] == "deepseek-chat"
    assert svc.turn_plan_calls[0]["wait_for_speech"] == "started"
    assert svc.turn_plan_calls[0]["compact"] is True


# ---------------------------------------------------------------------------
# 3. Map Fork Advisor (Never Auto-Pick; 0ms Spoken/Button Confirmation)
# ---------------------------------------------------------------------------


def test_map_fork_never_auto_advances_and_confirms_at_zero_llm_latency() -> None:
    svc = FakeBattleSessionService()
    fork_world = {
        "ok": True,
        "phase": "quest_map_fork",
        "in_battle": False,
        "map": {
            "seq": 42,
            "quest_name": "魔军前线",
            "place_name": "十字路口",
            "party_hp": 820,
            "party_max_hp": 1000,
            "selectable": [
                {"index": 0, "branch_type": 1, "label": "左路：强敌营地", "desc": "强敌与高阶宝箱"},
                {"index": 1, "branch_type": 2, "label": "右路：回复温泉", "desc": "全员回血并拿支援卡"},
            ],
        },
    }
    svc.world_queue.append(fork_world)
    svc.world_queue.append(fork_world)  # Second tick while waiting should NOT re-query LLM

    llm = FakeLLMClient(
        responses=[
            (
                {
                    "recommended_index": 1,
                    "reason": "先回血拿支援更稳",
                    "say": "前面有两条路，建议先走右路回复温泉稳血线，听我的吗？",
                },
                440,
            )
        ]
    )
    runner = CompanionRunner(svc, llm, start_idle=False, sleep_fn=lambda _: None, log_fn=lambda _: None)

    # Tick 1: advises fork, does NOT call advance_world
    r1 = runner.step_once()
    assert r1["action"] == "map_fork"
    assert len(svc.advance_calls) == 0
    assert len(llm.calls) == 1
    assert runner.pending_fork is not None
    assert len(svc.posted_messages) == 1
    posted = svc.posted_messages[0]
    assert posted["kind"] == "fork"
    assert posted["title"] == "路线确认"
    assert posted["wait_for_speech"] == "finished"
    opts = posted["fork_options"]
    assert opts[0]["branch_type"] == 2
    assert opts[0]["recommended"] is True
    assert opts[0]["reason"] == "先回血拿支援更稳"
    assert opts[1]["branch_type"] == 1
    assert opts[1]["recommended"] is False

    # Tick 2: still waiting on same seq, no duplicate LLM or HUD spam
    r2 = runner.step_once()
    assert r2["action"] == "map_fork"
    assert r2["detail"]["waiting"] is True
    assert len(llm.calls) == 1
    assert len(svc.posted_messages) == 1
    assert len(svc.advance_calls) == 0

    # Tick 3: user speaks "听你的" -> 0ms direct execution without calling LLM
    svc.inbox_queue.append({"id": 7, "kind": "directive", "text": "听你的"})
    r3 = runner.step_once()
    assert r3["action"] == "fork_choice"
    assert len(llm.calls) == 1  # Still 1! Zero extra LLM call
    assert runner.pending_fork is None
    assert len(svc.advance_calls) == 1
    adv = svc.advance_calls[0]
    assert adv["action"] == "advance_map"
    assert adv["seq"] == 42
    assert adv["branch_type"] == 2
    assert adv["wait_for_speech"] == "finished"
    assert adv["fast_forward_max_tiles"] == 15


def test_map_fork_button_click_overrides_recommendation_at_zero_latency() -> None:
    svc = FakeBattleSessionService()
    llm = FakeLLMClient(
        responses=[({"recommended_index": 0, "reason": "拿宝箱", "say": "建议走左路拿宝箱，行吗？"}, 360)]
    )
    runner = CompanionRunner(svc, llm, start_idle=False, sleep_fn=lambda _: None, log_fn=lambda _: None)

    fork_world = {
        "ok": True,
        "phase": "quest_map_fork",
        "map": {
            "seq": 55,
            "selectable": [
                {"index": 0, "branch_type": 1, "label": "左路宝箱"},
                {"index": 1, "branch_type": 2, "label": "右路BOSS"},
            ],
        },
    }
    runner.advise_map_fork(fork_world)
    assert len(llm.calls) == 1

    # Player clicks button for branch_type=2 directly
    out = runner.handle_user_message({"id": 9, "kind": "fork_choice", "branch_type": 2, "text": "右路BOSS"})
    assert out["intent"] == "fork_choice"
    assert out["branch_type"] == 2
    assert len(llm.calls) == 1
    assert svc.advance_calls[-1]["branch_type"] == 2


# ---------------------------------------------------------------------------
# 4. Treasure Card Selection (Direct Pick + Event Fallback)
# ---------------------------------------------------------------------------


def test_treasure_card_direct_pick_even_for_rare_event_chest() -> None:
    svc = FakeBattleSessionService()
    card_world = {
        "ok": True,
        "phase": "card_select",
        "in_battle": False,
        "card_select": {
            "seq": 88,
            "remaining_picks": 1,
            "total_picks": 1,
            "is_rare_or_event_chest": True,
            "party_cards": [{"name": "兰斯", "atk": 320, "hp": 500, "star": 2}],
            "candidates": [
                {
                    "index": 0,
                    "name": "普通步兵",
                    "card_type": "角色",
                    "rare_type": "Normal",
                    "get_state": "已有",
                    "hp": 120,
                    "atk": 90,
                    "on_get_event": "",
                },
                {
                    "index": 1,
                    "name": "希露",
                    "card_type": "角色",
                    "rare_type": "Rare",
                    "get_state": "新卡",
                    "hp": 260,
                    "atk": 180,
                    "on_get_event": "参战事件",
                    "skills": [{"name": "治愈之光", "cost_ap": 1, "desc": "回复队伍HP"}],
                },
            ],
        },
    }
    svc.world_queue.append(card_world)
    llm = FakeLLMClient(
        responses=[({"pick_index": 1, "say": "直接拿希露，不仅能触发参战事件还能补奶！"}, 410)]
    )
    runner = CompanionRunner(svc, llm, start_idle=False, sleep_fn=lambda _: None, log_fn=lambda _: None)

    res = runner.step_once()
    assert res["action"] == "pick_card"
    assert len(svc.posted_messages) == 0  # Does NOT post a fork popup to wait
    assert len(svc.advance_calls) == 1
    adv = svc.advance_calls[0]
    assert adv["action"] == "pick_card"
    assert adv["seq"] == 88
    assert adv["pick_index"] == 1
    assert "希露" in adv["say"]
    assert adv["wait_for_speech"] == "finished"
    assert adv["fast_forward_max_tiles"] == 15


def test_treasure_card_invalid_llm_index_falls_back_to_event_card() -> None:
    svc = FakeBattleSessionService()
    card_world = {
        "ok": True,
        "phase": "card_select",
        "card_select": {
            "seq": 89,
            "candidates": [
                {"index": 0, "name": "高攻白板", "rare_type": "Normal", "atk": 300, "hp": 300, "on_get_event": ""},
                {"index": 2, "name": "事件同伴", "rare_type": "Normal", "atk": 100, "hp": 100, "on_get_event": "入队事件"},
            ],
        },
    }
    llm = FakeLLMClient(responses=[({"pick_index": 99, "say": ""}, 300)])
    runner = CompanionRunner(svc, llm, start_idle=False, sleep_fn=lambda _: None, log_fn=lambda _: None)

    out = runner.pick_treasure_card(card_world)
    assert out["used_fallback"] is True
    assert out["pick_index"] == 2
    assert svc.advance_calls[0]["pick_index"] == 2


# ---------------------------------------------------------------------------
# 5. Pause / Resume / Stop & Post-Battle Review Filter
# ---------------------------------------------------------------------------


def test_pause_halts_world_actions_and_resume_restores() -> None:
    svc = FakeBattleSessionService()
    svc.default_world = {
        "ok": True,
        "phase": "quest_map",
        "map": {"seq": 1, "selectable": [{"index": 0, "branch_type": 1, "label": "前进"}]},
    }
    llm = FakeLLMClient()
    runner = CompanionRunner(svc, llm, start_idle=False, sleep_fn=lambda _: None, log_fn=lambda _: None)

    # Voice pause (0ms)
    svc.inbox_queue.append({"id": 1, "kind": "directive", "text": "暂停一下"})
    r1 = runner.step_once()
    assert r1["action"] == "paused"
    assert runner.paused is True
    assert svc.observe_calls == 0
    assert len(svc.advance_calls) == 0

    # Still paused on next tick
    r2 = runner.step_once()
    assert r2["action"] == "paused"
    assert svc.observe_calls == 0

    # Voice resume (0ms) -> immediately observes and advances map
    svc.inbox_queue.append({"id": 2, "kind": "directive", "text": "继续"})
    r3 = runner.step_once()
    assert r3["action"] == "fast_forward"
    assert runner.paused is False
    assert svc.observe_calls == 1
    assert len(svc.advance_calls) == 1

    # Voice stop -> says goodbye & stops loop
    svc.inbox_queue.append({"id": 3, "kind": "directive", "text": "退出"})
    r4 = runner.step_once()
    assert r4["action"] == "stopped"
    assert runner.stopped is True
    assert svc.posted_messages[-1]["wait_for_speech"] == "finished"


def test_post_battle_review_only_for_boss_or_heavy_hp_loss() -> None:
    svc = FakeBattleSessionService()
    llm = FakeLLMClient(
        responses=[
            # Normal battle turn
            ({"steps": ["skill_1", "end_turn"], "say": "打杂兵"}, 200),
            # Boss battle turn
            ({"steps": ["skill_1", "end_turn"], "say": "打BOSS"}, 300),
            # Boss post-battle review
            ({"say": "漂亮拿下BOSS，刚才火系连招节奏拉满了！"}, 260),
        ]
    )
    runner = CompanionRunner(svc, llm, start_idle=False, sleep_fn=lambda _: None, log_fn=lambda _: None)

    # Normal mob fight with low loss (900 -> 850 out of 1000 => 5% loss) -> NO review
    svc.world_queue.append({"ok": True, "phase": "battle", "state": _sample_battle_state(is_boss=False)})
    runner.step_once()
    svc.world_queue.append(
        {"ok": True, "phase": "quest_map", "map": {"seq": 2, "party_hp": 850, "party_max_hp": 1000, "selectable": []}}
    )
    runner.step_once()
    assert not any(m["kind"] == "review" for m in svc.posted_messages)

    # BOSS fight -> MUST post 1 concise review upon exit
    svc.world_queue.append({"ok": True, "phase": "battle", "state": _sample_battle_state(is_boss=True)})
    runner.step_once()
    svc.world_queue.append(
        {"ok": True, "phase": "quest_map", "map": {"seq": 3, "party_hp": 700, "party_max_hp": 1000, "selectable": []}}
    )
    runner.step_once()
    reviews = [m for m in svc.posted_messages if m["kind"] == "review"]
    assert len(reviews) == 1
    assert "BOSS" in reviews[0]["text"]


# ---------------------------------------------------------------------------
# 6. FastLLMClient Keep-Alive, Reconnect, 400 Fallback & Secret Safety
# ---------------------------------------------------------------------------


def test_fast_llm_client_keepalive_reconnect_and_no_secret_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(env_k, raising=False)

    secret_key = "sk-super-secret-do-not-leak-12345"
    cfg = LLMConfig(
        base_url="https://api.deepseek.com/v1",
        api_key=secret_key,
        fast_model="deepseek-chat",
        smart_model="deepseek-reasoner",
    )
    client = FastLLMClient(cfg)

    created_conns: List[MagicMock] = []
    call_counter = {"n": 0}

    def _make_fake_conn(*args: Any, **kwargs: Any) -> MagicMock:
        conn = MagicMock()
        conn_idx = len(created_conns)

        def _fake_request(method: str, path: str, body: bytes, headers: Dict[str, str]) -> None:
            call_counter["n"] += 1
            assert path == "/v1/chat/completions"
            assert headers.get("Connection") == "keep-alive"
            assert headers.get("Authorization") == f"Bearer {secret_key}"
            # Simulate dropped keep-alive connection on 2nd request
            if call_counter["n"] == 2:
                raise http.client.RemoteDisconnected("Remote end closed connection")

        def _fake_getresponse() -> MagicMock:
            resp = MagicMock()
            resp.status = 200
            resp.will_close = False
            resp.read.return_value = json.dumps(
                {"choices": [{"message": {"content": '{"intent":"chat","reply":"你好呀","directive":""}'}}]}
            ).encode("utf-8")
            return resp

        conn.request.side_effect = _fake_request
        conn.getresponse.side_effect = _fake_getresponse
        created_conns.append(conn)
        return conn

    monkeypatch.setattr(http.client, "HTTPSConnection", _make_fake_conn)

    # First request opens connection #0
    parsed1, ms1 = client.chat_json([{"role": "user", "content": "hi"}])
    assert parsed1["intent"] == "chat"
    assert isinstance(ms1, int) and ms1 >= 0
    assert len(created_conns) == 1

    # Second request hits RemoteDisconnected on conn #0, transparently reconnects conn #1 and succeeds
    parsed2, _ = client.chat_json([{"role": "user", "content": "hi again"}])
    assert parsed2["reply"] == "你好呀"
    assert len(created_conns) == 2

    # Third request reuses conn #1 without creating conn #2
    parsed3, _ = client.chat_json([{"role": "user", "content": "hi 3"}])
    assert parsed3["intent"] == "chat"
    assert len(created_conns) == 2

    # Error message must never leak API key
    def _fail_request(*args: Any, **kwargs: Any) -> None:
        raise OSError("connection refused")

    created_conns[-1].request.side_effect = _fail_request
    monkeypatch.setattr(
        http.client,
        "HTTPSConnection",
        lambda *a, **kw: MagicMock(request=MagicMock(side_effect=_fail_request)),
    )
    with pytest.raises(RuntimeError) as exc_info:
        client.chat([{"role": "user", "content": "fail"}])
    assert secret_key not in str(exc_info.value)
    client.close()
