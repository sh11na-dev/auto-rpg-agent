"""Tests for BattleSessionService and the AutoRPG-Agent MCP Server (tools + real stdio handshake)."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path

from core.config import AppConfig, EngineConfig
from core.mcp_service import BattleSessionService
from mcp_server import build_mcp_server


def test_mcp_service_wins_mock_boss_battle_in_three_turn_plans():
    cfg = AppConfig(engine=EngineConfig(action_delay_seconds=0.0))
    svc = BattleSessionService(config=cfg, sleep_fn=lambda _: None)

    attach_res = svc.attach_game(adapter="mock_rpg", boss=True)
    assert attach_res["ok"] is True
    assert attach_res["supports_turn_plan"] is True

    obs = svc.observe_battle()
    assert obs["ok"] is True and obs["in_battle"] is True
    assert "[图鉴/攻略速查]" in obs["state"]["extra_context"]

    # Turn 1: 4AP -> Tactician(0) + 0AP Jab(0) + Breaker Boss(1) + AoE(2) + End Turn(0)
    t1 = svc.execute_turn_plan(
        reasoning="T1 combo: buff, build combo, break boss barrier, AoE burst",
        steps=[
            {"action_id": "skill_tactician", "target_id": None},
            {"action_id": "skill_0ap_jab", "target_id": "enemy_guard"},
            {"action_id": "skill_breaker", "target_id": "enemy_boss"},
            {"action_id": "skill_aoe", "target_id": None},
            {"action_id": "end_turn", "target_id": None},
        ],
    )
    assert t1["ok"] is True and t1["steps_executed"] == 5
    assert t1["observation"]["in_battle"] is True
    assert t1["observation"]["state"]["turn"] == 2

    # Turn 2: 6AP -> Stun charging boss(2) + 0AP Jab(0) + AoE(2) + Rance Attack(2) + End Turn(0)
    t2 = svc.execute_turn_plan(
        reasoning="T2 combo: interrupt boss charge, clear guard with AoE, burst boss",
        steps=[
            {"action_id": "skill_stun", "target_id": "enemy_boss"},
            {"action_id": "skill_0ap_jab", "target_id": "enemy_guard"},
            {"action_id": "skill_aoe", "target_id": None},
            {"action_id": "skill_rance_attack", "target_id": "enemy_boss"},
            {"action_id": "end_turn", "target_id": None},
        ],
    )
    assert t2["ok"] is True and t2["steps_executed"] == 5
    assert t2["observation"]["in_battle"] is True
    assert t2["observation"]["state"]["turn"] == 3

    # Turn 3: 8AP -> 0AP Jab(0) + Rance Attack(2) -> Victory!
    t3 = svc.execute_turn_plan(
        reasoning="T3 finish boss",
        steps=[
            {"action_id": "skill_0ap_jab", "target_id": "enemy_boss"},
            {"action_id": "skill_rance_attack", "target_id": "enemy_boss"},
        ],
    )
    assert t3["ok"] is True and t3["steps_executed"] == 2
    assert t3["observation"]["in_battle"] is False

    summary = svc.get_session_summary()
    assert summary["status"]["outcome"] == "victory"
    assert "VICTORY" in summary["summary_text"]
    assert svc.detach_game()["ok"] is True


def test_mcp_service_rejects_illegal_action_and_stops_overbudget_plan():
    cfg = AppConfig(engine=EngineConfig(action_delay_seconds=0.0))
    svc = BattleSessionService(config=cfg, sleep_fn=lambda _: None)
    svc.attach_game(adapter="mock_rpg", boss=True)

    # Single illegal target returns actionable validation_error + fresh observation
    bad = svc.execute_action(action_id="skill_breaker", target_id="nonexistent")
    assert bad["ok"] is False
    assert "Invalid target_id" in bad["validation_error"]
    assert bad["observation"]["in_battle"] is True

    # Plan spending 1+2+2=5 AP on Turn 1 (only 4 AP) executes 2 valid steps then stops safely
    partial = svc.execute_turn_plan(
        steps=[
            {"action_id": "skill_breaker", "target_id": "enemy_boss"},
            {"action_id": "skill_aoe", "target_id": None},
            {"action_id": "skill_rance_attack", "target_id": "enemy_boss"},
        ]
    )
    assert partial["ok"] is True
    assert partial["steps_executed"] == 2
    assert partial["stopped_reason"] is not None
    assert "NOT usable" in partial["stopped_reason"] or "Insufficient" in partial["stopped_reason"]
    svc.detach_game()


def test_mcp_server_registers_and_invokes_all_six_tools():
    cfg = AppConfig(engine=EngineConfig(action_delay_seconds=0.0))
    svc = BattleSessionService(config=cfg, sleep_fn=lambda _: None)
    server = build_mcp_server(svc)

    async def _exercise() -> None:
        tools = await server.list_tools()
        names = {t.name for t in tools}
        assert names == {
            "attach_game",
            "observe_battle",
            "observe_world",
            "advance_world",
            "execute_action",
            "execute_turn_plan",
            "post_hud_message",
            "poll_hud_messages",
            "toggle_game_borderless",
            "get_session_summary",
            "detach_game",
        }

        res_attach = await server.call_tool("attach_game", {"adapter": "mock_rpg", "boss": False})
        assert not getattr(res_attach, "isError", False)

        res_obs = await server.call_tool("observe_battle", {"compact": True})
        assert not getattr(res_obs, "isError", False)

        res_act = await server.call_tool(
            "execute_action",
            {"action_id": "skill_tactician", "target_id": None, "reasoning": "Buff first"},
        )
        assert not getattr(res_act, "isError", False)

        res_sum = await server.call_tool("get_session_summary", {})
        assert not getattr(res_sum, "isError", False)

        res_det = await server.call_tool("detach_game", {})
        assert not getattr(res_det, "isError", False)

    asyncio.run(_exercise())


def test_mcp_server_real_stdio_jsonrpc_handshake():
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.Popen(
        [sys.executable, str(repo_root / "mcp_server.py"), "--adapter", "mock_rpg", "--boss"],
        cwd=str(repo_root),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        init_req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "pytest-client", "version": "0.1.0"},
            },
        }
        proc.stdin.write(json.dumps(init_req) + "\n")
        proc.stdin.flush()
        init_resp_line = proc.stdout.readline()
        init_resp = json.loads(init_resp_line)
        assert init_resp["id"] == 1
        assert "result" in init_resp
        assert init_resp["result"]["serverInfo"]["name"] == "AutoRPG-Agent"

        # Send initialized notification and list tools
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}) + "\n")
        proc.stdin.flush()

        tools_resp_line = proc.stdout.readline()
        tools_resp = json.loads(tools_resp_line)
        assert tools_resp["id"] == 2
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        assert "observe_battle" in tool_names
        assert "execute_turn_plan" in tool_names
        assert "post_hud_message" in tool_names
        assert "poll_hud_messages" in tool_names
        assert "toggle_game_borderless" in tool_names
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_mcp_hud_bridge_bidirectional_messaging_and_fork_choice(tmp_path: Path):
    from adapters.rance10.adapter import Rance10BridgeAdapter
    from core.mcp_hud_bridge import MCPHudBridge

    bridge_dir = tmp_path / ".autorpg_bridge"
    bridge_dir.mkdir()
    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    assert adapter.attach() is True

    svc = BattleSessionService(allow_world_actions=True, sleep_fn=lambda _: None)
    svc.attach_existing_adapter(adapter)

    # 1. Agent posts commentary + fork options to HUD
    post_res = svc.post_hud_message(
        text="前面有两条岔路，请选一条。",
        kind="fork",
        title="岔路选择",
        fork_options=[
            {"index": 0, "branch_type": 0, "label": "走左边刷经验"},
            {"index": 1, "branch_type": 2, "label": "走右边安全路"},
        ],
    )
    assert post_res["ok"] is True
    assert len(post_res["fork_options"]) == 2

    hud = MCPHudBridge(bridge_dir)
    hud_state = hud.read_state()
    assert len(hud_state["messages"]) == 1
    assert hud_state["messages"][0]["text"] == "前面有两条岔路，请选一条。"
    assert len(hud_state["fork_options"]) == 2

    # 2. User types a directive and clicks fork option #2 in HUD
    hud.send_user_message("这波先保血，别贪超杀", kind="directive")
    hud.send_user_message("选路：走右边安全路", kind="fork_choice", branch_type=2)
    # Clicking fork_choice clears active fork buttons automatically
    assert hud.read_state()["fork_options"] == []

    # 3. User messages are delivered inline inside observe_world() and marked read
    world = svc.observe_world(wait_seconds=0.0)
    assert world["ok"] is True
    assert len(world["user_messages"]) == 2
    assert world["user_messages"][0]["text"] == "这波先保血，别贪超杀"
    assert world["user_messages"][1]["kind"] == "fork_choice"
    assert world["user_messages"][1]["branch_type"] == 2

    # 4. Subsequent poll returns empty until a new message arrives
    poll_empty = svc.poll_hud_messages(wait_seconds=0.0)
    assert poll_empty["ok"] is True
    assert poll_empty["messages"] == []
    assert poll_empty["paused"] is False

    # 5. Pause toggle propagates to MCP
    hud.set_paused(True)
    poll_pause = svc.poll_hud_messages(wait_seconds=0.0)
    assert poll_pause["paused"] is True
    assert poll_pause["messages"][0]["kind"] == "pause"

    # 6. Safe borderless toggle returns clean error when no matching window exists
    bl = svc.toggle_game_borderless(enabled=True, title_hint="__NONEXISTENT_GAME_WINDOW_XYZ__")
    assert bl["ok"] is False
    assert bl["borderless"] is False

    svc.detach_game()


def test_pet_overlay_mood_mapping_and_default_gemini_sprites():
    from core.pet_overlay_ui import DEFAULT_SKIN_DIR, choose_pet_mood

    assert choose_pet_mood("quest_map_fork") == "alert"
    assert choose_pet_mood("battle", {"kind": "commentary", "text": "先0费起手垫连击"}) == "thinking"
    assert choose_pet_mood("idle", {"kind": "review", "text": "1回合无伤超杀掉箱！"}) == "happy"
    assert choose_pet_mood("idle") == "idle"
    for mood in ("idle", "thinking", "happy", "alert"):
        sprite = DEFAULT_SKIN_DIR / f"{mood}.png"
        assert sprite.exists() and sprite.stat().st_size > 1000


def test_voice_text_cleanup_homophones_fork_matching_and_fish_config(monkeypatch):
    from core.config import VoiceConfig
    from core.voice import (
        VoiceSynthesizer,
        clean_text_for_speech,
        match_spoken_fork_choice,
        normalize_rpg_transcript,
    )

    assert clean_text_for_speech("✦ **T1 连招**：先0费起手，火之矢压轴！ https://example.com") == "T1 连招：先0费起手，火之矢压轴！"
    assert normalize_rpg_transcript("让西露治疗，米拉库路换上来，开启穷追猛达") == "让希露治疗，米拉库露换上来，开启穷追猛打"

    forks = [
        {"index": 0, "branch_type": 0, "label": "喽啰全杀掉，经验值！"},
        {"index": 1, "branch_type": 2, "label": "我去侦察过了 这边这条路是安全的"},
    ]
    assert match_spoken_fork_choice("走左边吧", forks)["branch_type"] == 0
    assert match_spoken_fork_choice("选第二个", forks)["branch_type"] == 2
    assert match_spoken_fork_choice("安全", forks)["branch_type"] == 2
    assert match_spoken_fork_choice("先回血", forks) is None

    monkeypatch.delenv("FISH_API_KEY", raising=False)
    monkeypatch.delenv("FISH_AUDIO_API_KEY", raising=False)
    vcfg = VoiceConfig()
    assert vcfg.fish_audio_reference_id == "d43a973ef6784a8183959c0d115feb7f"
    assert vcfg.resolve_fish_api_key(check_registry=False) is None
    monkeypatch.setattr(VoiceConfig, "resolve_fish_api_key", lambda self, **kw: None)
    synth_edge = VoiceSynthesizer(config=vcfg)
    assert "Edge TTS" in synth_edge.active_provider_label
    synth_edge.close()

    monkeypatch.undo()
    monkeypatch.setenv("FISH_API_KEY", "test-fish-key")
    assert vcfg.resolve_fish_api_key(check_registry=False) == "test-fish-key"
    synth_fish = VoiceSynthesizer(config=vcfg)
    assert "Fish Audio" in synth_fish.active_provider_label
    synth_fish.close()
