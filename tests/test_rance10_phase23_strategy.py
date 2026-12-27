"""Phase 2 + Phase 3 tests for Rance 10 Strategy/Basecamp/FoodTicket AIN patcher & adapter.

Covers:
  1. `strategy_state.r10` & `food_state.r10`: GBK/UTF-8 parsing, tag cleanup, IDLE handling,
     exact schema verification, malformed/truncated rejection, and monotonic cmd_seq replay protection
     on `execute_strategy_select` / `execute_food_action`.
  2. Real `Rance10.ain.autorpg.bak` in-memory patch verification:
     - `verify_patched_code_whitelist()` 100% pass;
     - all appended globals have `group_index == -1`;
     - all 29 exact 6-byte trampoline jump sites & targets verified;
     - `PATCH_MARKER_FUNC` / `LEGACY_PATCH_MARKER_FUNCS` transition verified;
     - temp-dir install -> idempotent reinstall -> byte-exact SHA-256 restore loop.
"""

from __future__ import annotations

import hashlib
import shutil
import struct
from pathlib import Path

import pytest

from adapters.rance10.adapter import (
    Rance10BridgeAdapter,
    parse_r10_food_state_snapshot,
    parse_r10_strategy_state_snapshot,
)
from adapters.rance10.ain_parser import decode_ain_bytes, parse_ain_bytes
from adapters.rance10.ain_patcher import (
    LEGACY_PATCH_MARKER_FUNCS,
    OP_JUMP,
    PATCH_MARKER_FUNC,
    is_battle_hook_installed,
    patch_rance10_battle_hooks,
)
from adapters.rance10.installer import install_rance10_bridge, uninstall_rance10_bridge


REAL_R10_BAK = Path(r"D:\Game\ALICE\Rance Series\R 10_CN\Rance10.ain.autorpg.bak")
EXPECTED_BAK_SHA = "63487ec8bf4c6a8b6715d75fbb9990a39c1634a3061357cfc245baafe6e128f5"


# =============================================================================
# 1. Strategy & FoodTicket bridge protocol parsing & command replay protection
# =============================================================================


def test_strategy_state_gbk_utf8_parse_idle_and_monotonic_dispatch(tmp_path: Path):
    bridge_dir = tmp_path / ".autorpg_bridge"
    bridge_dir.mkdir()
    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    assert adapter.attach() is True

    tsv = "\n".join(
        [
            "STRAT_HEADER\t14\t1\tpreparation\t3\t5\tPreparationSelect\t285000\t15000\t5.0\t2",
            "COUNTRY\t0\t利萨斯\t胶着\t80000\t75000\t1\t0",
            "COUNTRY\t1\t赫尔曼\t劣势\t40000\t95000\t0\t0",
            "COUNTRY\t2\t赛斯\t优势\t90000\t30000\t2\t0",
            "COUNTRY\t3\t自由都市\t陷落\t0\t120000\t0\t1",
            "QUEST\t0\t101\t1\t0\t利萨斯\t{255,200,0}防卫利萨斯城{}\t击退魔军前锋r奖励：食券＋１",
            "QUEST\t1\t205\t1\t0\t赫尔曼\t救援希拉\t阻止魔人进军",
            "QUEST\t2\t999\t0\t1\t其他\t跳过本阶段\t结束当前准备阶段",
            "END",
        ]
    )

    # 1) Direct GBK bytes parsing
    raw_gbk = (tsv + "\n").encode("gbk")
    st_gbk = parse_r10_strategy_state_snapshot(raw_gbk)
    assert st_gbk == {
        "seq": 14,
        "awaiting_strategy": True,
        "active": True,
        "mode": "preparation",
        "turn": 3,
        "phase_id": 5,
        "phase_name": "PreparationSelect",
        "human_count": 285000,
        "human_dead": 15000,
        "human_dead_pct": 5.0,
        "food_ticket": 2,
        "countries": [
            {
                "index": 0,
                "name": "利萨斯",
                "war_state": "胶着",
                "player_army": 80000,
                "enemy_army": 75000,
                "admiral_dead": 1,
                "is_dead": False,
            },
            {
                "index": 1,
                "name": "赫尔曼",
                "war_state": "劣势",
                "player_army": 40000,
                "enemy_army": 95000,
                "admiral_dead": 0,
                "is_dead": False,
            },
            {
                "index": 2,
                "name": "赛斯",
                "war_state": "优势",
                "player_army": 90000,
                "enemy_army": 30000,
                "admiral_dead": 2,
                "is_dead": False,
            },
            {
                "index": 3,
                "name": "自由都市",
                "war_state": "陷落",
                "player_army": 0,
                "enemy_army": 120000,
                "admiral_dead": 0,
                "is_dead": True,
            },
        ],
        "quests": [
            {
                "index": 0,
                "quest_id": 101,
                "selectable": True,
                "is_end_turn": False,
                "category": "利萨斯",
                "name": "防卫利萨斯城",
                "desc": "击退魔军前锋 奖励：食券＋１",
            },
            {
                "index": 1,
                "quest_id": 205,
                "selectable": True,
                "is_end_turn": False,
                "category": "赫尔曼",
                "name": "救援希拉",
                "desc": "阻止魔人进军",
            },
            {
                "index": 2,
                "quest_id": 999,
                "selectable": False,
                "is_end_turn": True,
                "category": "其他",
                "name": "跳过本阶段",
                "desc": "结束当前准备阶段",
            },
        ],
    }

    # 2) Direct UTF-8 bytes parsing matches GBK identically
    assert parse_r10_strategy_state_snapshot((tsv + "\n").encode("utf-8")) == st_gbk

    # 3) Adapter read_strategy_state() reads GBK file
    (bridge_dir / "strategy_state.r10").write_bytes(raw_gbk)
    assert adapter.read_strategy_state() == st_gbk

    # 4) Command dispatch with monotonic cmd_seq anti-replay
    cmd_path = bridge_dir / "strategy_cmd.r10"
    assert adapter.execute_strategy_select(14, 1, 205) is True
    assert cmd_path.read_text(encoding="ascii") == "14\n1\n205\n"

    # Re-sending same seq=14 or lower seq=10 MUST auto-bump monotonically
    assert adapter.execute_strategy_select(14, 0, 101) is True
    assert cmd_path.read_text(encoding="ascii") == "15\n0\n101\n"

    assert adapter.execute_strategy_select(10, 0) is True
    assert cmd_path.read_text(encoding="ascii") == "16\n0\n0\n"

    # Invalid arguments rejected without touching strategy_cmd.r10
    assert adapter.execute_strategy_select(20, -1, 101) is False
    assert adapter.execute_strategy_select(20, 0, -5) is False
    assert adapter.execute_strategy_select(20, True, 0) is False  # type: ignore[arg-type]
    assert adapter.execute_strategy_select(20, 0, False) is False  # type: ignore[arg-type]
    assert cmd_path.read_text(encoding="ascii") == "16\n0\n0\n"

    # 5) STRAT_IDLE parsing & adapter suppression
    idle_bytes = b"STRAT_IDLE\t14\nEND\n"
    idle_parsed = parse_r10_strategy_state_snapshot(idle_bytes)
    assert idle_parsed is not None
    assert idle_parsed["seq"] == 14
    assert idle_parsed["active"] is False
    assert idle_parsed["awaiting_strategy"] is False
    assert idle_parsed["countries"] == []
    assert idle_parsed["quests"] == []

    (bridge_dir / "strategy_state.r10").write_bytes(idle_bytes)
    assert adapter.read_strategy_state() is None

    # 6) Truncated payload without END rejected
    assert parse_r10_strategy_state_snapshot(b"STRAT_HEADER\t1\t1\tmission\t1\t8\tMissionSelect\t1\t0\t0\t0\n") is None

    # 7) Detached adapter refuses writes
    adapter.close()
    assert adapter.execute_strategy_select(30, 0, 101) is False


def test_food_state_gbk_utf8_parse_idle_and_monotonic_dispatch(tmp_path: Path):
    bridge_dir = tmp_path / ".autorpg_bridge"
    bridge_dir.mkdir()
    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    assert adapter.attach() is True

    tsv = "\n".join(
        [
            "FOOD_HEADER\t7\t1\t3\t4\t1",
            "FCARD\t0\tC_RANCE_01\t{255,100,100}鬼畜战士兰斯{}\t5\t1850\t4200\t1\t1",
            "FCARD\t1\tC_SILL_01\t希露·普莱恩r支援型\t4\t920\t3100\t1\t1",
            "FCARD\t2\tC_KENTO_01\t健太郎\t3\t700\t2500\t1\t0",
            "END",
        ]
    )

    raw_gbk = (tsv + "\n").encode("gbk")
    fd_gbk = parse_r10_food_state_snapshot(raw_gbk)
    assert fd_gbk == {
        "seq": 7,
        "awaiting_food": True,
        "active": True,
        "food_ticket": 3,
        "turn": 4,
        "can_skip": True,
        "cards": [
            {
                "index": 0,
                "card_id": "C_RANCE_01",
                "name": "鬼畜战士兰斯",
                "star": 5,
                "atk": 1850,
                "hp": 4200,
                "cost": 1,
                "selectable": True,
            },
            {
                "index": 1,
                "card_id": "C_SILL_01",
                "name": "希露·普莱恩 支援型",
                "star": 4,
                "atk": 920,
                "hp": 3100,
                "cost": 1,
                "selectable": True,
            },
            {
                "index": 2,
                "card_id": "C_KENTO_01",
                "name": "健太郎",
                "star": 3,
                "atk": 700,
                "hp": 2500,
                "cost": 1,
                "selectable": False,
            },
        ],
    }

    # UTF-8 matches GBK identically
    assert parse_r10_food_state_snapshot((tsv + "\n").encode("utf-8")) == fd_gbk

    (bridge_dir / "food_state.r10").write_bytes(raw_gbk)
    assert adapter.read_food_state() == fd_gbk

    # Monotonic cmd_seq dispatch for pick_card (1) and finish (2)
    cmd_path = bridge_dir / "food_cmd.r10"
    assert adapter.execute_food_action(7, "pick_card", 1) is True
    assert cmd_path.read_text(encoding="ascii") == "7\n1\n1\n"

    # Re-sending seq=7 auto-increments to 8
    assert adapter.execute_food_action(7, "pick_card", 0) is True
    assert cmd_path.read_text(encoding="ascii") == "8\n1\n0\n"

    # finish with default card_index=-1 and lower seq=1 auto-increments to 9
    assert adapter.execute_food_action(1, "finish") is True
    assert cmd_path.read_text(encoding="ascii") == "9\n2\n-1\n"

    # Invalid ops / negative index for pick_card / bool rejected
    assert adapter.execute_food_action(10, "pick_card", -1) is False
    assert adapter.execute_food_action(10, "pick_card", True) is False  # type: ignore[arg-type]
    assert adapter.execute_food_action(10, "eat_all", 0) is False
    assert cmd_path.read_text(encoding="ascii") == "9\n2\n-1\n"

    # FOOD_IDLE parsing & adapter suppression
    idle_bytes = b"FOOD_IDLE\t7\nEND\n"
    idle_parsed = parse_r10_food_state_snapshot(idle_bytes)
    assert idle_parsed == {
        "seq": 7,
        "awaiting_food": False,
        "active": False,
        "food_ticket": 0,
        "turn": 0,
        "can_skip": False,
        "cards": [],
    }
    (bridge_dir / "food_state.r10").write_bytes(idle_bytes)
    assert adapter.read_food_state() is None

    # Truncated payload rejected
    assert parse_r10_food_state_snapshot(b"FOOD_HEADER\t1\t1\t2\t1\t1\n") is None

    adapter.close()
    assert adapter.execute_food_action(20, "finish") is False


# =============================================================================
# 2. Real Rance10.ain.autorpg.bak in-memory patch & temp-dir install/restore
# =============================================================================


@pytest.mark.skipif(not REAL_R10_BAK.exists(), reason="Local Rance10.ain.autorpg.bak not present")
def test_real_ain_phase23_patch_whitelist_trampolines_globals_and_reparse():
    raw_bak = REAL_R10_BAK.read_bytes()
    assert hashlib.sha256(raw_bak).hexdigest() == EXPECTED_BAK_SHA

    plain_bak, _ = decode_ain_bytes(raw_bak)
    orig_ain = parse_ain_bytes(plain_bak, encoding="gbk")
    orig_code_start, orig_code_end = orig_ain.sections["CODE"]
    orig_code_len = orig_code_end - (orig_code_start + 8)

    assert PATCH_MARKER_FUNC == "AutoRPG_OnFoodFrame"
    assert "AutoRPG_OnSaveFrame" in LEGACY_PATCH_MARKER_FUNCS
    assert is_battle_hook_installed(plain_bak) is False

    patched_plain, info = patch_rance10_battle_hooks(plain_bak)
    assert info["already_patched"] is False
    assert info["added_globals"] == 79
    assert info["added_functions"] == 47
    assert len(info["hooks"]) == 32
    assert info["whitelist_verified"]["functions"] == 47
    assert info["whitelist_verified"]["instructions"] > 12000
    assert info["whitelist_verified"]["bytes"] == info["added_code_bytes"]

    # Verify all 12 new Phase 2+3 trampolines are present & write exact 6-byte JUMP into appended CODE
    expected_phase23_hooks = (
        "SceneQuestSelect@0",
        "SceneQuestListSelect@0",
        "SceneQuestSelectBaseCamp@0",
        "SceneQuestConfirmDialog@0",
        "SceneTurnStart@0",
        "SceneTurnStart@OnFadeInButtonFinishEvent",
        "SceneQuestResult@0",
        "SceneCardRankUp@0",
        "SceneFoodTicket@0",
        "SceneFoodTicketConfirmDialog@0",
        "FoodTicketTargetGroup@SetEnable",
        "FoodTicketTargetGroup@OnFinishFadeIn",
    )
    for hname in expected_phase23_hooks:
        assert hname in info["hooks"]

    patched_ain = parse_ain_bytes(patched_plain, encoding="gbk")
    p_code_start, p_code_end = patched_ain.sections["CODE"]
    p_code = patched_plain[p_code_start + 8 : p_code_end]
    assert len(p_code) == orig_code_len + info["added_code_bytes"]

    for hname, hex_addr in info["hooks"].items():
        addr = int(hex_addr, 16)
        op, target = struct.unpack_from("<Hi", p_code, addr)
        assert op == OP_JUMP, f"Trampoline {hname} at {hex_addr} did not write OP_JUMP"
        assert orig_code_len <= target < len(p_code), (
            f"Trampoline {hname} target 0x{target:x} outside appended code "
            f"[0x{orig_code_len:x}, 0x{len(p_code):x})"
        )

    # All 79 appended globals MUST have group_index == -1 (excluded from save files)
    added_globals = patched_ain.globals[len(orig_ain.globals) :]
    assert len(added_globals) == 79
    assert all(g.group_index == -1 for g in added_globals)
    added_g_names = {g.name for g in added_globals}
    assert {
        "g_autorpg_qsel",
        "g_autorpg_qlsel",
        "g_autorpg_qbase",
        "g_autorpg_strat_kind",
        "g_autorpg_strat_waiting",
        "g_autorpg_strat_seq",
        "g_autorpg_strat_last_cmd",
        "g_autorpg_strat_save_seq",
        "g_autorpg_qconfirm",
        "g_autorpg_turnstart",
        "g_autorpg_turnstart_ready",
        "g_autorpg_qresult",
        "g_autorpg_cardrankup",
        "g_autorpg_food",
        "g_autorpg_food_waiting",
        "g_autorpg_food_seq",
        "g_autorpg_food_last_cmd",
        "g_autorpg_food_confirm",
        "g_autorpg_food_enabled",
    }.issubset(added_g_names)

    # All Phase 2+3 functions exist in FUNC table
    added_fn_names = {f.name for f in patched_ain.functions[len(orig_ain.functions) :]}
    assert {
        "AutoRPG_WriteStratIdle",
        "AutoRPG_DumpStrategyState",
        "AutoRPG_OnStrategyFrame",
        "AutoRPG_WriteFoodIdle",
        "AutoRPG_DumpFoodState",
        "AutoRPG_OnFoodFrame",
    }.issubset(added_fn_names)

    # Idempotency check
    assert is_battle_hook_installed(patched_plain) is True
    patched_again, info2 = patch_rance10_battle_hooks(patched_plain)
    assert info2 == {"already_patched": True}
    assert patched_again == patched_plain


@pytest.mark.skipif(not REAL_R10_BAK.exists(), reason="Local Rance10.ain.autorpg.bak not present")
def test_real_ain_phase23_temp_dir_install_idempotent_and_byte_exact_restore(tmp_path: Path):
    game_dir = tmp_path / "Rance10_Phase23_Sandbox"
    game_dir.mkdir()
    ain_copy = game_dir / "Rance10.ain"
    shutil.copy2(REAL_R10_BAK, ain_copy)
    orig_bytes = ain_copy.read_bytes()
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()
    assert orig_sha == EXPECTED_BAK_SHA

    # 1. Install on temp copy (never touching real game directory)
    res1 = install_rance10_bridge(game_dir, register_hll=False, patch_battle_hooks=True)
    assert res1["ok"] is True
    assert res1["battle_hooks"]["already_patched"] is False
    assert res1["battle_hooks"]["added_functions"] == 47
    assert res1["battle_hooks"]["added_globals"] == 79
    assert len(res1["battle_hooks"]["hooks"]) == 32
    patched_bytes = ain_copy.read_bytes()
    assert patched_bytes != orig_bytes

    # 2. Idempotent second install keeps patched binary unchanged
    res2 = install_rance10_bridge(game_dir, register_hll=False, patch_battle_hooks=True)
    assert res2["ok"] is True
    assert res2["battle_hooks"] == {"already_patched": True}
    assert ain_copy.read_bytes() == patched_bytes

    # 3. Uninstall restores Rance10.ain byte-for-byte with identical SHA-256
    un = uninstall_rance10_bridge(game_dir)
    assert un["ok"] is True
    assert un["restored_ain_from_backup"] is True
    assert un["ain_sha256"] == orig_sha
    assert ain_copy.read_bytes() == orig_bytes
