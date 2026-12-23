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
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
