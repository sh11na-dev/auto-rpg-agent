"""Unit tests for voice pipelining, Speak-Then-Act sync, confirm-before-act, fast-forward, and pet HUD logic."""

from __future__ import annotations

import asyncio
import http.client
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from adapters.base import BaseAdapter
from core.config import AppConfig, EngineConfig, VoiceConfig
from core.mcp_hud_bridge import MCPHudBridge
from core.mcp_service import BattleSessionService
from core.pet_overlay_ui import (
    AudioPlaybackQueue,
    GameWindowWatchdog,
    format_choice_button_label,
    handle_stt_transcript,
)
from core.protocol import ActionCommand, AvailableAction, BattleState, Entity
from core.voice import (
    VoiceSynthesizer,
    _FISH_KEEPALIVE_POOL,
    is_meaningful_transcript,
    match_spoken_fork_choice,
    normalize_rpg_transcript,
    split_speech_sentences,
    synthesize_fish_audio,
)
from mcp_server import build_mcp_server


# ---- 1. Voice: sentence chunking, STT filtering, homophones, confirm matching, Fish keep-alive ----


def test_split_speech_sentences_fast_first_chunk_and_max_three():
    assert split_speech_sentences("") == []
    assert split_speech_sentences("✦ ☆☆") == []
    assert split_speech_sentences("先0费起手！") == ["先0费起手！"]

    long_comma = "这回合先用兰斯零费普攻垫连击，然后让希露给大家回血，最后用火之矢压轴收尾！"
    chunks = split_speech_sentences(long_comma, first_max_chars=24, max_chars=90)
    assert 2 <= len(chunks) <= 3
    assert len(chunks[0]) <= 24
    assert chunks[0].endswith("，")

    many_sents = "第一句很短。第二句也短。第三句继续。第四句补充。第五句结束！"
    packed = split_speech_sentences(many_sents, first_max_chars=24, max_chars=90)
    assert 2 <= len(packed) <= 3
    assert packed[0] == "第一句很短。"


def test_stt_noise_filter_homophones_and_confirm_before_act_matching():
    assert is_meaningful_transcript("") is False
    assert is_meaningful_transcript("。") is False
    assert is_meaningful_transcript("  ，。！？...~—() ") is False
    assert is_meaningful_transcript("好") is True
    assert is_meaningful_transcript("1") is True
    assert is_meaningful_transcript("听你的。") is True

    assert normalize_rpg_transcript("蓝试实直接开退，兰斯实走起") == "兰斯10直接开推，兰斯10走起"

    forks_with_rec = [
        {"index": 0, "branch_type": 0, "label": "走左边刷经验"},
        {"index": 1, "branch_type": 2, "label": "走右边安全路", "recommended": True, "reason": "当前血量偏低"},
    ]
    # Explicit recommendation phrases -> recommended option
    for phrase in ("听你的", "按你推荐", "按你说的", "就推荐", "选推荐", "走推荐", "推荐的", "都听你的"):
        matched = match_spoken_fork_choice(phrase, forks_with_rec)
        assert matched is not None and matched["branch_type"] == 2, phrase

    # Natural confirm-before-act replies -> recommended option
    for phrase in ("好的", "好", "好！", "行", "行吧", "可以", "同意", "确认", "没问题", "就这个", "就它", "就选这个", "走吧"):
        matched = match_spoken_fork_choice(phrase, forks_with_rec)
        assert matched is not None and matched["branch_type"] == 2, phrase

    # Negations / overrides / unrelated directives must NOT falsely accept recommendation
    for phrase in ("不要", "不行", "别选这个", "换一个", "先把血加好", "先回血"):
        assert match_spoken_fork_choice(phrase, forks_with_rec) is None, phrase

    # Explicit override chooses the named option instead of recommended
    assert match_spoken_fork_choice("好的，走左边", forks_with_rec)["branch_type"] == 0
    assert match_spoken_fork_choice("选1", forks_with_rec)["branch_type"] == 0

    # Without any recommended flag: "听你的" falls back to index 0, while plain "好的" does not blindly guess
    forks_no_rec = [
        {"index": 0, "branch_type": 0, "label": "左边"},
        {"index": 1, "branch_type": 2, "label": "右边"},
    ]
    assert match_spoken_fork_choice("听你的", forks_no_rec)["branch_type"] == 0
    assert match_spoken_fork_choice("好的", forks_no_rec) is None


def test_fish_audio_keepalive_reuse_reconnect_and_proxy_fallback(monkeypatch):
    _FISH_KEEPALIVE_POOL.close_all()
    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)

    created_conns: List[Any] = []
    request_count = {"n": 0}

    class _FakeResp:
        def __init__(self, status: int, body: bytes, will_close: bool = False) -> None:
            self.status = status
            self.reason = "OK" if status == 200 else "Bad Request"
            self._body = body
            self.will_close = will_close

        def read(self) -> bytes:
            return self._body

    class _FakeHTTPSConn:
        def __init__(self, host: str, port: int = 443, timeout: float = 20.0) -> None:
            self.host = host
            self.port = port
            self.timeout = timeout
            self.closed = False
            self.headers_seen: List[Dict[str, str]] = []
            created_conns.append(self)

        def request(self, method: str, path: str, body: bytes = b"", headers: Optional[Dict[str, str]] = None) -> None:
            request_count["n"] += 1
            self.headers_seen.append(dict(headers or {}))
            # Simulate dropped idle connection on 3rd request -> pool must auto-reconnect once
            if request_count["n"] == 3:
                raise http.client.RemoteDisconnected("peer closed")

        def getresponse(self) -> _FakeResp:
            return _FakeResp(200, b"FAKE_MP3")

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(http.client, "HTTPSConnection", _FakeHTTPSConn)

    r1 = synthesize_fish_audio("第一句", api_key="secret-key-xyz", reference_id="ref1")
    r2 = synthesize_fish_audio("第二句", api_key="secret-key-xyz", reference_id="ref1")
    assert r1 == b"FAKE_MP3" and r2 == b"FAKE_MP3"
    # Same HTTPSConnection reused across calls with keep-alive header
    assert len(created_conns) == 1
    assert created_conns[0].headers_seen[0]["Connection"] == "keep-alive"

    # 3rd call triggers RemoteDisconnected -> auto-reconnects on a 2nd connection seamlessly
    r3 = synthesize_fish_audio("第三句", api_key="secret-key-xyz", reference_id="ref1")
    assert r3 == b"FAKE_MP3"
    assert len(created_conns) == 2
    assert created_conns[0].closed is True

    # With HTTPS_PROXY set, falls back to urllib.request.urlopen
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7890")
    urlopen_called = {"ok": False}

    class _FakeUrlopenCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return b"PROXY_MP3"

    def _fake_urlopen(req, timeout=20.0):
        urlopen_called["ok"] = True
        return _FakeUrlopenCtx()

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    r4 = synthesize_fish_audio("走代理", api_key="secret-key-xyz", reference_id="ref1")
    assert urlopen_called["ok"] is True
    assert r4 == b"PROXY_MP3"
    _FISH_KEEPALIVE_POOL.close_all()


def test_voice_synthesizer_ordered_queue_legacy_callback_and_interrupt(monkeypatch):
    # Test 1: ordered multi-chunk queue with 4-arg callback (no AI self-interruption)
    events: List[tuple[int, bool, str]] = []
    done_ev = threading.Event()

    def _fake_edge(text: str, *, voice: str = "") -> bytes:
        time.sleep(0.01)
        return f"MP3:{text}".encode("utf-8")

    monkeypatch.setattr("core.voice.synthesize_edge_tts", _fake_edge)
    vcfg = VoiceConfig(enabled=True, tts_provider="edge_tts")

    def _on_ready(path: Path, backend: str, msg_id: int, is_last: bool) -> None:
        events.append((msg_id, is_last, backend))
        if msg_id == 2 and is_last:
            done_ev.set()

    synth = VoiceSynthesizer(config=vcfg, on_audio_ready=_on_ready)
    try:
        assert synth.speak("第一句很快出来开声。第二句内容稍微长一点所以会切分成第二段紧跟着播！", msg_id=1) is True
        assert synth.speak("第二条消息不会打断第一条。", msg_id=2) is True
        assert done_ev.wait(timeout=3.0)
        msg1_events = [e for e in events if e[0] == 1]
        msg2_events = [e for e in events if e[0] == 2]
        assert len(msg1_events) >= 2
        assert msg1_events[-1][1] is True
        assert msg2_events[-1][1] is True
        # Ensure message 1 finished before message 2 started
        last_m1_idx = max(i for i, e in enumerate(events) if e[0] == 1)
        first_m2_idx = min(i for i, e in enumerate(events) if e[0] == 2)
        assert last_m1_idx < first_m2_idx
    finally:
        synth.close()

    # Test 2: legacy 2-arg callback compatibility
    legacy_events: List[tuple[Path, str]] = []
    legacy_done = threading.Event()

    def _legacy_cb(path: Path, backend: str) -> None:
        legacy_events.append((path, backend))
        legacy_done.set()

    synth2 = VoiceSynthesizer(config=vcfg, on_audio_ready=_legacy_cb)
    try:
        assert synth2.speak("兼容旧回调", msg_id=10) is True
        assert legacy_done.wait(timeout=2.0)
        assert len(legacy_events) == 1
        assert legacy_events[0][1] == "edge_tts"
    finally:
        synth2.close()

    # Test 3: queue overflow drops oldest 'status' item when > 3 queued, and interrupt() clears queue
    gate = threading.Event()
    started_first = threading.Event()
    synthesized_texts: List[str] = []
    skipped_ids: List[tuple[int, str]] = []

    def _blocking_edge(text: str, *, voice: str = "") -> bytes:
        synthesized_texts.append(text)
        if text == "占位长语音":
            started_first.set()
            gate.wait(timeout=2.0)
        return b"MP3"

    monkeypatch.setattr("core.voice.synthesize_edge_tts", _blocking_edge)
    synth3 = VoiceSynthesizer(
        config=vcfg,
        on_msg_skipped=lambda mid, reason: skipped_ids.append((mid, reason)),
    )
    try:
        synth3.speak("占位长语音", msg_id=100, kind="commentary")
        assert started_first.wait(timeout=2.0)
        # Queue 3 items while worker is busy with msg 100
        synth3.speak("旧状态消息", msg_id=101, kind="status")
        synth3.speak("重要战况", msg_id=102, kind="commentary")
        synth3.speak("新状态消息", msg_id=103, kind="status")
        # 4th queued item forces dropping oldest 'status' (msg 101)
        synth3.speak("最新岔路确认", msg_id=104, kind="fork")
        assert (101, "queue_overflow") in skipped_ids
        # Interrupt clears remaining queue cleanly
        synth3.interrupt()
        gate.set()
        time.sleep(0.05)
        assert "最新岔路确认" not in synthesized_texts
    finally:
        gate.set()
        synth3.close()


# ---- 2. MCPHudBridge: TTS sync, pet offline fast-path, interruption, stale cleanup ----


def test_mcp_hud_bridge_tts_sync_and_stale_cleanup(tmp_path: Path):
    bridge = MCPHudBridge(tmp_path / ".autorpg_bridge")

    # Recommended fields preserved on fork_options
    bridge.post_message(
        "建议走右边安全路。",
        kind="fork",
        fork_options=[
            {"index": 0, "branch_type": 0, "label": "左路"},
            {"index": 1, "branch_type": 2, "label": "右路", "recommended": True, "reason": "血量偏低"},
        ],
    )
    st = bridge.read_state()
    assert st["fork_options"][1]["recommended"] is True
    assert st["fork_options"][1]["reason"] == "血量偏低"

    # Offline pet -> wait_for_speech returns immediately without sleeping 6s
    t0 = time.monotonic()
    res_off = bridge.wait_for_speech(1, mode="finished", timeout=6.0)
    assert res_off["waited"] is False
    assert res_off["reason"] == "pet_offline"
    assert (time.monotonic() - t0) < 0.5

    # Stale pet heartbeat (>15s ago) -> also treated as offline immediately
    bridge.report_tts_state(pet_alive_ts=time.time() - 30.0, touch_alive=False)
    assert bridge.wait_for_speech(1, mode="finished", timeout=6.0)["reason"] == "pet_offline"

    # Online pet -> unblocks as soon as last_finished_msg_id catches up
    bridge.report_tts_state(speaking=True, current_msg_id=5, last_started_msg_id=5, last_finished_msg_id=4)

    def _finish_soon() -> None:
        time.sleep(0.08)
        bridge.report_tts_state(speaking=False, current_msg_id=0, last_finished_msg_id=5)

    th = threading.Thread(target=_finish_soon, daemon=True)
    th.start()
    res_fin = bridge.wait_for_speech(5, mode="finished", timeout=3.0, poll_interval=0.02)
    th.join(timeout=1.0)
    assert res_fin["waited"] is True
    assert res_fin["reason"] == "finished"

    # User barge-in during wait -> breaks out immediately with user_interrupted
    def _user_interrupt() -> None:
        time.sleep(0.08)
        bridge.send_user_message("等等先别动", kind="directive")

    th2 = threading.Thread(target=_user_interrupt, daemon=True)
    th2.start()
    res_int = bridge.wait_for_speech(99, mode="finished", timeout=4.0, poll_interval=0.02)
    th2.join(timeout=1.0)
    assert res_int["reason"] == "user_interrupted"

    # clear_stale_interactive_state resets fork_options & status
    cleared = bridge.clear_stale_interactive_state("游戏未运行 · 待机中")
    assert cleared["fork_options"] == []
    assert cleared["phase"] == "idle"
    assert cleared["status_line"] == "游戏未运行 · 待机中"


# ---- 3. MCPService: rare/event chest tagging, fast_forward + say, animating non-false-end ----


class _FakeWorldAdapter(BaseAdapter):
    """Deterministic fake live adapter for testing card_select tagging, fast_forward, and animating transitions."""

    def __init__(self, bridge_dir: Path) -> None:
        self.bridge_dir = bridge_dir
        self._in_battle = False
        self._awaiting_anim = False
        self._turn = 1
        self._anim_ticks_left = 0
        self._card_select: Optional[Dict[str, Any]] = None
        self._map_queue: List[Dict[str, Any]] = []
        self._battle_info: Optional[Dict[str, Any]] = None
        self.map_selections: List[tuple[int, int]] = []
        self.card_picks: List[tuple[int, int]] = []

    @property
    def name(self) -> str:
        return "fake_live"

    def attach(self) -> bool:
        return True

    def is_in_battle(self) -> bool:
        if self._anim_ticks_left > 0:
            self._anim_ticks_left -= 1
            if self._anim_ticks_left == 0:
                self._awaiting_anim = False
                self._in_battle = True
                self._turn += 1
            return False
        return self._in_battle

    def is_awaiting_animation(self) -> bool:
        return self._awaiting_anim

    def supports_turn_plan(self) -> bool:
        return True

    def read_state(self) -> BattleState:
        return BattleState(
            battle_id="b1",
            turn=self._turn,
            resources={"AP": 4, "max_AP": 4},
            allies=[Entity(id="party", name="Hero", side="ally", hp=1000, max_hp=1000)],
            enemies=[Entity(id="e1", name="Slime", side="enemy", hp=500, max_hp=500)],
            available_actions=[
                AvailableAction(
                    action_id="act_hit",
                    name="Hit",
                    category="attack",
                    cost={"AP": 1},
                    usable=True,
                    valid_targets=["e1"],
                ),
                AvailableAction(
                    action_id="act_end",
                    name="EndTurn",
                    category="end_turn",
                    cost={"AP": 0},
                    usable=True,
                ),
            ],
        )

    def execute(self, command: ActionCommand) -> bool:
        if command.action_id == "act_end":
            # Simulate enemy turn animation spanning 4 polls before returning to T2 battle!
            self._in_battle = False
            self._awaiting_anim = True
            self._anim_ticks_left = 4
        return True

    def read_card_select(self) -> Optional[Dict[str, Any]]:
        return self._card_select

    def read_map_state(self) -> Optional[Dict[str, Any]]:
        return self._map_queue[0] if self._map_queue else None

    def read_battle_info(self) -> Optional[Dict[str, Any]]:
        return self._battle_info

    def execute_map_selection(self, seq: int, branch_type: int) -> bool:
        self.map_selections.append((seq, branch_type))
        if self._map_queue:
            self._map_queue.pop(0)
        return True

    def execute_card_pick(self, seq: int, pick_index: int) -> bool:
        self.card_picks.append((seq, pick_index))
        self._card_select = None
        return True


def test_mcp_service_card_select_rare_and_event_annotation(tmp_path: Path):
    adapter = _FakeWorldAdapter(tmp_path / ".bridge")
    svc = BattleSessionService(allow_world_actions=True, sleep_fn=lambda _: None)
    svc.attach_existing_adapter(adapter)

    # Normal chest -> auto_pick_best
    adapter._card_select = {
        "seq": 10,
        "candidates": [
            {"index": 0, "name": "杂兵A", "rare_type": "Normal", "on_get_event": ""},
            {"index": 1, "name": "杂兵B", "rare_type": "Normal", "on_get_event": ""},
        ],
    }
    w_norm = svc.observe_world()
    assert w_norm["phase"] == "card_select"
    assert w_norm["card_select"]["is_rare_or_event_chest"] is False
    assert w_norm["card_select"]["recommended_policy"] == "auto_pick_best"

    # Rare chest -> flagged is_rare_or_event_chest=True, still auto_pick_best (announce choice without blocking)
    adapter._card_select = {
        "seq": 11,
        "candidates": [
            {"index": 0, "name": "杂兵A", "rare_type": "Normal", "on_get_event": ""},
            {"index": 1, "name": "希露", "rare_type": "Rare", "on_get_event": ""},
        ],
    }
    w_rare = svc.observe_world()
    assert w_rare["card_select"]["is_rare_or_event_chest"] is True
    assert w_rare["card_select"]["recommended_policy"] == "auto_pick_best"

    # Event chest (even with Normal rarity) -> flagged is_rare_or_event_chest=True, still auto_pick_best
    adapter._card_select = {
        "seq": 12,
        "candidates": [
            {"index": 0, "name": "食券", "rare_type": "Normal", "on_get_event": "获得食券事件"},
        ],
    }
    w_ev = svc.observe_world()
    assert w_ev["card_select"]["is_rare_or_event_chest"] is True
    assert w_ev["card_select"]["recommended_policy"] == "auto_pick_best"


def test_mcp_service_advance_world_say_and_fast_forward_stops_on_fork(tmp_path: Path):
    bdir = tmp_path / ".bridge"
    adapter = _FakeWorldAdapter(bdir)
    adapter._card_select = {
        "seq": 1,
        "candidates": [{"index": 0, "name": "小兵", "rare_type": "Normal", "on_get_event": ""}],
    }
    # After picking card: 2 linear single-path tiles, then a 2-way fork!
    adapter._map_queue = [
        {"seq": 2, "quest_name": "Q1", "selectable": [{"branch_type": 0, "label": "直走1"}]},
        {"seq": 3, "quest_name": "Q1", "selectable": [{"branch_type": 0, "label": "直走2"}]},
        {
            "seq": 4,
            "quest_name": "Q1",
            "selectable": [
                {"branch_type": 0, "label": "左路刷怪"},
                {"branch_type": 2, "label": "右路安全"},
            ],
        },
    ]

    svc = BattleSessionService(allow_world_actions=True, sleep_fn=lambda _: None)
    svc.attach_existing_adapter(adapter)

    res = svc.advance_world(
        action="pick_card",
        seq=1,
        pick_index=0,
        say="普通箱我直接选好，顺便往前推直线格！",
        wait_for_speech="finished",
        fast_forward_max_tiles=5,
        wait_seconds=0.0,
    )
    assert res["ok"] is True
    assert adapter.card_picks == [(1, 0)]
    assert adapter.map_selections == [(2, 0), (3, 0)]
    assert res["fast_forward_count"] == 2
    assert res["world"]["phase"] == "quest_map_fork"
    assert res["speech_sync"]["reason"] == "pet_offline"

    # Message was posted to HUD
    hud_state = MCPHudBridge(bdir).read_state()
    assert any("普通箱我直接选好" in m["text"] for m in hud_state["messages"])


def test_mcp_service_execute_turn_plan_waits_across_animating_without_false_battle_end(tmp_path: Path):
    bdir = tmp_path / ".bridge"
    adapter = _FakeWorldAdapter(bdir)
    adapter._in_battle = True

    svc = BattleSessionService(
        config=AppConfig(engine=EngineConfig(action_delay_seconds=0.0)),
        sleep_fn=lambda _: None,
    )
    svc.attach_existing_adapter(adapter)

    # Plan: hit -> end_turn (triggers 4 animating ticks then T2 battle) -> extra step meant for T1
    res = svc.execute_turn_plan(
        steps=[
            {"action_id": "act_hit", "target_id": "e1"},
            {"action_id": "act_end", "target_id": None},
            {"action_id": "act_hit", "target_id": "e1"},
        ],
        reasoning="先打一下再结束回合",
        wait_for_speech="started",
    )
    assert res["ok"] is True
    assert res["steps_executed"] == 2
    assert res["stopped_reason"] is not None
    assert "Turn advanced (1 -> 2)" in res["stopped_reason"]
    assert "Battle ended" not in res["stopped_reason"]
    assert res["observation"]["in_battle"] is True
    assert res["observation"]["state"]["turn"] == 2


def test_mcp_server_accepts_new_speak_and_fast_forward_parameters(tmp_path: Path):
    svc = BattleSessionService(
        config=AppConfig(engine=EngineConfig(action_delay_seconds=0.0)),
        sleep_fn=lambda _: None,
        allow_world_actions=True,
    )
    adapter = _FakeWorldAdapter(tmp_path / ".bridge")
    adapter._map_queue = [
        {"seq": 10, "quest_name": "Q", "selectable": [{"branch_type": 0, "label": "前进"}]},
    ]
    svc.attach_existing_adapter(adapter)
    server = build_mcp_server(svc)

    async def _run() -> None:
        r1 = await server.call_tool(
            "post_hud_message",
            {
                "text": "前面有岔路，建议走右路更稳，可以吗？",
                "kind": "fork",
                "fork_options": [
                    {"index": 0, "branch_type": 0, "label": "左路"},
                    {"index": 1, "branch_type": 2, "label": "右路", "recommended": True, "reason": "省血"},
                ],
                "wait_for_speech": "none",
            },
        )
        assert not getattr(r1, "isError", False)

        r2 = await server.call_tool(
            "advance_world",
            {
                "action": "fast_forward",
                "say": "继续往前推！",
                "wait_for_speech": "finished",
                "fast_forward_max_tiles": 3,
                "wait_seconds": 0.0,
            },
        )
        assert not getattr(r2, "isError", False)
        assert adapter.map_selections == [(10, 0)]

    asyncio.run(_run())


# ---- 4. Pet Overlay headless logic: sequential audio queue, game-exit watchdog, STT handler ----


def test_pet_audio_playback_queue_sequential_and_interrupt(tmp_path: Path):
    bridge = MCPHudBridge(tmp_path / ".bridge")
    played: List[Path] = []
    stops = {"n": 0}
    q = AudioPlaybackQueue(
        bridge,
        play_fn=lambda p: played.append(p),
        stop_fn=lambda: stops.__setitem__("n", stops["n"] + 1),
    )

    # Enqueue 2 chunks of msg 1 and 1 chunk of msg 2
    q.enqueue(tmp_path / "m1_c1.mp3", "fish_audio", 1, False)
    q.enqueue(tmp_path / "m1_c2.mp3", "fish_audio", 1, True)
    q.enqueue(tmp_path / "m2_c1.mp3", "fish_audio", 2, True)

    assert len(played) == 1 and played[0].name == "m1_c1.mp3"
    tts = bridge.read_tts_state()
    assert tts["speaking"] is True
    assert tts["last_started_msg_id"] == 1
    assert tts["last_finished_msg_id"] == 0

    # Finish chunk 1 of msg 1 -> starts chunk 2, msg 1 NOT finished yet
    q.on_media_finished()
    assert len(played) == 2 and played[1].name == "m1_c2.mp3"
    assert bridge.read_tts_state()["last_finished_msg_id"] == 0

    # Finish chunk 2 of msg 1 -> marks msg 1 finished AND starts msg 2 immediately
    q.on_media_finished()
    assert len(played) == 3 and played[2].name == "m2_c1.mp3"
    tts2 = bridge.read_tts_state()
    assert tts2["last_finished_msg_id"] == 1
    assert tts2["last_started_msg_id"] == 2
    assert tts2["speaking"] is True

    # User interrupts during msg 2 -> stops playback and advances last_finished_msg_id to 2
    q.interrupt(up_to_msg_id=2)
    assert stops["n"] == 1
    assert q.is_playing is False
    tts3 = bridge.read_tts_state()
    assert tts3["speaking"] is False
    assert tts3["last_finished_msg_id"] == 2


def test_pet_watchdog_clears_stale_state_on_startup_and_game_exit(tmp_path: Path):
    bridge = MCPHudBridge(tmp_path / ".bridge")
    bridge.post_message(
        "旧的岔路",
        kind="fork",
        fork_options=[{"index": 0, "branch_type": 0, "label": "旧路"}],
    )

    # Startup enabled: game not running -> startup_absent triggers cleanup
    wd_startup = GameWindowWatchdog(lambda: (None, ""), startup_cleanup_enabled=True, miss_threshold=2)
    assert wd_startup.check() == "startup_absent"
    bridge.clear_stale_interactive_state("游戏未运行 · 待机中")
    assert bridge.read_state()["fork_options"] == []

    # Preview mode (startup_cleanup_enabled=False): does NOT wipe on startup,
    # yet if game WAS running and disappears twice -> returns "lost"!
    window_seq = [(None, ""), (12345, "兰斯10"), (None, ""), (None, ""), (None, "")]
    idx = {"i": 0}

    def _find() -> tuple[Optional[int], str]:
        val = window_seq[min(idx["i"], len(window_seq) - 1)]
        idx["i"] += 1
        return val

    wd_preview = GameWindowWatchdog(_find, startup_cleanup_enabled=False, miss_threshold=2)
    assert wd_preview.check() == "absent"
    assert wd_preview.check() == "alive"
    assert wd_preview.check() == "missing_pending"
    assert wd_preview.check() == "lost"
    assert wd_preview.check() == "absent"


def test_pet_stt_handler_filters_punctuation_and_dispatches_card_choice(tmp_path: Path):
    bridge = MCPHudBridge(tmp_path / ".bridge")
    card_opts = [
        {"index": 0, "branch_type": 0, "pick_index": 0, "kind": "card_select", "label": "杂兵A"},
        {
            "index": 1,
            "branch_type": 1,
            "pick_index": 1,
            "kind": "card_select",
            "label": "希露 (Rare)",
            "recommended": True,
            "reason": "稀有治疗主力",
        },
    ]
    assert format_choice_button_label(0, card_opts[0]) == "1. 杂兵A"
    assert format_choice_button_label(1, card_opts[1]) == "2. 希露 (Rare) (推荐)"

    # Mis-triggered right Ctrl producing standalone punctuation -> ignored, inbox stays empty
    r_noise = handle_stt_transcript("。", bridge=bridge, has_active_fork=True, fork_options=card_opts)
    assert r_noise["accepted"] is False
    assert bridge.poll_user_messages(wait_seconds=0.0)["messages"] == []

    # Natural spoken confirmation "好的" selects recommended card and writes card_choice with pick_index
    r_ok = handle_stt_transcript("好的", bridge=bridge, has_active_fork=True, fork_options=card_opts)
    assert r_ok["accepted"] is True
    assert r_ok["kind"] == "card_choice"
    inbox = bridge.poll_user_messages(wait_seconds=0.0)
    assert len(inbox["messages"]) == 1
    assert inbox["messages"][0]["kind"] == "card_choice"
    assert inbox["messages"][0]["pick_index"] == 1


# ---- 5. Blind-review regression tests (P1-1 ~ P1-5, P2-1, P2-3) ----


def test_p1_1_post_step_settle_does_not_swallow_unread_user_messages(tmp_path: Path):
    bdir = tmp_path / ".bridge"
    adapter = _FakeWorldAdapter(bdir)
    adapter._in_battle = True
    svc = BattleSessionService(
        config=AppConfig(engine=EngineConfig(action_delay_seconds=0.0)),
        sleep_fn=lambda _: None,
    )
    svc.attach_existing_adapter(adapter)
    bridge = MCPHudBridge(bdir)

    # Inject a user directive mid-animation (after 1st animating poll)
    orig_is_in_battle = adapter.is_in_battle
    injected = {"done": False}

    def _wrapped_in_battle() -> bool:
        res = orig_is_in_battle()
        if not res and adapter._awaiting_anim and not injected["done"]:
            injected["done"] = True
            bridge.send_user_message("下回合先保血！", kind="directive")
        return res

    adapter.is_in_battle = _wrapped_in_battle  # type: ignore[method-assign]

    res = svc.execute_turn_plan(
        steps=[{"action_id": "act_end", "target_id": None}],
        reasoning="结束本回合",
        wait_for_speech="none",
    )
    assert res["ok"] is True
    assert res["observation"]["in_battle"] is True
    # Unread message sent during animating settlement MUST survive into final observation!
    obs_msgs = res["observation"].get("user_messages") or []
    assert len(obs_msgs) == 1
    assert obs_msgs[0]["text"] == "下回合先保血！"


def test_p1_2_execute_turn_plan_aborts_on_speech_pause_or_user_interrupt(tmp_path: Path):
    bdir = tmp_path / ".bridge"
    adapter = _FakeWorldAdapter(bdir)
    adapter._in_battle = True
    executed_cmds: List[str] = []
    orig_exec = adapter.execute

    def _spy_exec(cmd: ActionCommand) -> bool:
        executed_cmds.append(cmd.action_id)
        return orig_exec(cmd)

    adapter.execute = _spy_exec  # type: ignore[method-assign]

    svc = BattleSessionService(
        config=AppConfig(engine=EngineConfig(action_delay_seconds=0.0)),
        sleep_fn=lambda _: None,
    )
    svc.attach_existing_adapter(adapter)
    bridge = MCPHudBridge(bdir)

    # Case A: Pet online + HUD already paused -> aborts immediately before running any step
    bridge.report_tts_state(speaking=False, current_msg_id=0, last_started_msg_id=0, last_finished_msg_id=0)
    bridge.set_paused(True)
    res_paused = svc.execute_turn_plan(
        steps=[{"action_id": "act_hit", "target_id": "e1"}],
        reasoning="准备出招",
        wait_for_speech="started",
        speech_timeout=2.0,
    )
    assert res_paused["ok"] is True
    assert res_paused["interrupted"] is True
    assert res_paused["steps_executed"] == 0
    assert executed_cmds == []
    assert res_paused["speech_sync"]["reason"] == "paused"

    # Case B: Pet online + user sends interrupting directive while waiting for speech -> aborts before execution
    bridge.set_paused(False)
    bridge.poll_user_messages(mark_read=True, wait_seconds=0.0)
    bridge.report_tts_state(speaking=False, current_msg_id=0, last_started_msg_id=0, last_finished_msg_id=0)

    def _barge_in() -> None:
        time.sleep(0.06)
        bridge.send_user_message("等等先别打，换人！", kind="directive")

    th = threading.Thread(target=_barge_in, daemon=True)
    th.start()
    res_int = svc.execute_turn_plan(
        steps=[{"action_id": "act_hit", "target_id": "e1"}],
        reasoning="准备打史莱姆",
        wait_for_speech="started",
        speech_timeout=2.0,
    )
    th.join(timeout=1.0)
    assert res_int["ok"] is True
    assert res_int["interrupted"] is True
    assert res_int["steps_executed"] == 0
    assert executed_cmds == []
    assert res_int["speech_sync"]["reason"] == "user_interrupted"
    assert any("等等先别打" in m["text"] for m in (res_int.get("user_messages") or []))


def test_p1_3_match_spoken_fork_choice_blocks_negations_questions_and_overrides():
    forks = [
        {"index": 0, "branch_type": 0, "label": "走左边刷经验"},
        {"index": 1, "branch_type": 2, "label": "走右边安全路", "recommended": True, "reason": "省血"},
    ]

    # All negated, interrogative, hesitant, or non-matching utterances must return None
    must_reject = (
        "不听你的",
        "别选推荐的",
        "不要推荐的",
        "算了，不按你推荐",
        "要按你推荐吗",
        "我还没确认",
        "先加血可以吗",
        "这条路可以吗",
        "好的，选中间",
        "好的，等一下",
        "好的，先回血",
        "别走右边",
        "不要选2号",
        "不要走左边",
        "行吗",
        "好吗",
        "可以吗",
    )
    for text in must_reject:
        assert match_spoken_fork_choice(text, forks) is None, f"Should reject: {text!r}"

    # Negating recommendation + explicit choice selects the explicitly chosen non-negated route
    assert match_spoken_fork_choice("不听你的，走左边", forks)["branch_type"] == 0
    assert match_spoken_fork_choice("别选推荐的，选1", forks)["branch_type"] == 0
    assert match_spoken_fork_choice("不要选2号，选1号", forks)["branch_type"] == 0

    # Pure multi-clause confirmation still hits recommended
    assert match_spoken_fork_choice("好的，没问题", forks)["branch_type"] == 2
    assert match_spoken_fork_choice("好，走吧", forks)["branch_type"] == 2


def test_p1_4_pet_overlay_qss_uses_valid_attribute_selectors():
    src = Path(__file__).resolve().parent.parent / "core" / "pet_overlay_ui.py"
    text = src.read_text(encoding="utf-8")
    assert 'QPushButton[class="ForkBtn"]' in text
    assert 'QPushButton[class="ForkBtn"]:hover' in text
    assert 'QPushButton[class="ForkBtnRec"]' in text
    assert 'QPushButton[class="ForkBtnRec"]:hover' in text
    assert 'QLabel[class="ForkReason"]' in text
    assert "QPushButton.ForkBtn" not in text
    assert "QPushButton.ForkBtnRec" not in text
    assert "QLabel.ForkReason" not in text


def test_p1_5_audio_queue_guards_double_signal_and_defers_out_of_order_skip(tmp_path: Path):
    bridge = MCPHudBridge(tmp_path / ".bridge")
    played: List[Path] = []
    q = AudioPlaybackQueue(
        bridge,
        play_fn=lambda p: played.append(p),
        stop_fn=lambda: None,
    )

    # Enqueue broken msg 1 and valid msg 2
    p1 = tmp_path / "broken_m1.mp3"
    p2 = tmp_path / "good_m2.mp3"
    q.enqueue(p1, "fish_audio", 1, True)
    q.enqueue(p2, "fish_audio", 2, True)
    tok1 = q.active_token
    assert tok1 is not None and played == [p1]

    # Simulate InvalidMedia + errorOccurred both firing for tok1 (same broken file!)
    q.on_media_finished(token=tok1)
    tok2 = q.active_token
    assert tok2 is not None and tok2 != tok1
    assert played == [p1, p2]
    assert q.is_playing is True

    # Stale second signal for tok1 (or stale source_path=p1) MUST NOT kill p2!
    q.on_media_finished(token=tok1)
    q.on_media_finished(source_path=p1)
    assert q.is_playing is True
    assert q.active_token == tok2
    assert bridge.read_tts_state()["last_finished_msg_id"] == 1

    # Out-of-order mark_skipped(3) while msg 2 is STILL playing must NOT prematurely finish msg 2!
    q.mark_skipped(3)
    assert bridge.read_tts_state()["last_finished_msg_id"] == 1

    # Once msg 2 finishes, both msg 2 and deferred skipped msg 3 advance last_finished_msg_id to 3!
    q.on_media_finished(token=tok2)
    assert q.is_playing is False
    assert bridge.read_tts_state()["last_finished_msg_id"] == 3


def test_p2_1_fish_pool_does_not_retry_timeout_and_closes_on_synth_close(monkeypatch):
    _FISH_KEEPALIVE_POOL.close_all()
    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)

    attempts = {"n": 0}
    closed_conns: List[bool] = []

    class _TimeoutHTTPSConn:
        def __init__(self, host: str, port: int = 443, timeout: float = 8.0) -> None:
            self.timeout = timeout
            self.closed = False

        def request(self, method: str, path: str, body: bytes = b"", headers=None) -> None:
            attempts["n"] += 1
            raise TimeoutError("timed out")

        def close(self) -> None:
            self.closed = True
            closed_conns.append(True)

    monkeypatch.setattr(http.client, "HTTPSConnection", _TimeoutHTTPSConn)
    try:
        synthesize_fish_audio("超时测试", api_key="k", reference_id="r")
        assert False, "Expected TimeoutError"
    except TimeoutError:
        pass
    # Timeout must fail fast on 1st attempt without retrying!
    assert attempts["n"] == 1
    assert len(closed_conns) == 1

    # Verify VoiceSynthesizer.close() evicts cached pool connections
    pool_closed = {"called": False}
    orig_close_all = _FISH_KEEPALIVE_POOL.close_all

    def _spy_close_all() -> None:
        pool_closed["called"] = True
        orig_close_all()

    monkeypatch.setattr(_FISH_KEEPALIVE_POOL, "close_all", _spy_close_all)
    synth = VoiceSynthesizer(config=VoiceConfig(enabled=False))
    synth.close()
    assert pool_closed["called"] is True


def test_p2_3_execute_turn_plan_does_not_double_settle_after_battle_end(tmp_path: Path):
    bdir = tmp_path / ".bridge"
    adapter = _FakeWorldAdapter(bdir)
    adapter._in_battle = True

    def _kill_on_hit(cmd: ActionCommand) -> bool:
        # Battle ends cleanly immediately after step 1
        adapter._in_battle = False
        adapter._awaiting_anim = False
        adapter._card_select = {
            "seq": 99,
            "candidates": [{"index": 0, "name": "小兵", "rare_type": "Normal", "on_get_event": ""}],
        }
        return True

    adapter.execute = _kill_on_hit  # type: ignore[method-assign]
    svc = BattleSessionService(
        config=AppConfig(engine=EngineConfig(action_delay_seconds=0.0)),
        sleep_fn=lambda _: None,
    )
    svc.attach_existing_adapter(adapter)

    settle_calls = {"n": 0}
    orig_settle = svc._wait_until_post_step_settled

    def _spy_settle(*args, **kwargs):
        settle_calls["n"] += 1
        return orig_settle(*args, **kwargs)

    svc._wait_until_post_step_settled = _spy_settle  # type: ignore[method-assign]

    res = svc.execute_turn_plan(
        steps=[
            {"action_id": "act_hit", "target_id": "e1"},
            {"action_id": "act_hit", "target_id": "e1"},
        ],
        reasoning="秒杀收尾",
        wait_for_speech="none",
    )
    assert res["ok"] is True
    assert res["steps_executed"] == 1
    assert res["stopped_reason"] == "Battle ended during turn plan."
    assert settle_calls["n"] == 1

