"""Phase 1 Autonomy tests for Rance 10 AIN patcher and bridge adapter.

Covers:
  1. All 5 new bridge protocols (title, cp, save_slots, dialog, auto_skip_unread):
     GBK/UTF-8 decoding, `_strip_r10_tags` cleanup, IDLE handling, atomic command writes,
     and strict `confirmed=True` / `slot >= 0` safety guards on save/load.
  2. Real `Rance10.ain.autorpg.bak` in-memory patch verification:
     whitelist opcode verification, `group_index == -1` for all appended globals,
     exact 6-byte trampoline jump targets, `ain_parser` re-parse verification,
     legacy-marker detection, and temp-dir install -> idempotent reinstall -> byte-exact restore.
"""

from __future__ import annotations

import hashlib
import shutil
import struct
from pathlib import Path

import pytest

from adapters.rance10.adapter import (
    Rance10BridgeAdapter,
    parse_r10_cp_state_snapshot,
    parse_r10_dialog_state_snapshot,
    parse_r10_save_slots_snapshot,
    parse_r10_title_state_snapshot,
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
# 1. Bridge protocol parsing, command dispatch & safety gate unit tests
# =============================================================================


def test_title_state_gbk_parse_idle_and_commands(tmp_path: Path):
    bridge_dir = tmp_path / ".autorpg_bridge"
    bridge_dir.mkdir()
    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    assert adapter.attach() is True

    # Active title state (GBK)
    (bridge_dir / "title_state.r10").write_bytes("TITLE_HEADER\t5\t1\nEND\n".encode("gbk"))
    st = adapter.read_title_state()
    assert st == {"seq": 5, "active": True, "awaiting_title": True, "has_cp_bonus": True}

    # Valid actions map cleanly
    assert adapter.execute_title_action(5, "new_game") is True
    assert (bridge_dir / "title_cmd.r10").read_text(encoding="ascii") == "5\n1\n"

    assert adapter.execute_title_action(6, "chapter1") is True
    assert (bridge_dir / "title_cmd.r10").read_text(encoding="ascii") == "6\n1\n"

    assert adapter.execute_title_action(7, "load_menu") is True
    assert (bridge_dir / "title_cmd.r10").read_text(encoding="ascii") == "7\n2\n"

    assert adapter.execute_title_action(8, "chapter2") is True
    assert (bridge_dir / "title_cmd.r10").read_text(encoding="ascii") == "8\n3\n"

    # Invalid action rejected without overwriting command file
    assert adapter.execute_title_action(9, "delete_all") is False
    assert (bridge_dir / "title_cmd.r10").read_text(encoding="ascii") == "8\n3\n"

    # IDLE hides active title state
    (bridge_dir / "title_state.r10").write_bytes("TITLE_IDLE\t5\nEND\n".encode("gbk"))
    assert parse_r10_title_state_snapshot("TITLE_IDLE\t5\nEND\n") == {
        "seq": 5,
        "active": False,
        "awaiting_title": False,
    }
    assert adapter.read_title_state() is None


def test_cp_state_gbk_parse_strip_tags_and_ops_dispatch(tmp_path: Path):
    bridge_dir = tmp_path / ".autorpg_bridge"
    bridge_dir.mkdir()
    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    assert adapter.attach() is True

    tsv = "\n".join(
        [
            "CP_HEADER\t3\t4\t1",
            "CP_OPT\t0\t1\t1\t1\t{255,200,0}初始部队强化{}\t全队攻击＋２０％r限制１次",
            "CP_OPT\t1\t1\t0\t1\t经验值加成\t战斗经验＋５０％",
            "CP_OPT\t2\t1\t0\t0\t困难模式专用\t需剩余ＣＰ点",
            "END",
        ]
    )
    (bridge_dir / "cp_state.r10").write_bytes((tsv + "\n").encode("gbk"))
    cp = adapter.read_cp_state()
    assert cp is not None
    assert cp["seq"] == 3
    assert cp["active"] is True
    assert cp["awaiting_cp"] is True
    assert cp["avail_points"] == 4
    assert cp["start_type"] == 1
    assert len(cp["options"]) == 3
    assert cp["options"][0] == {
        "index": 0,
        "cost": 1,
        "selected": True,
        "enabled": True,
        "is_selected": True,
        "is_enabled": True,
        "name": "初始部队强化",
        "desc": "全队攻击＋２０％ 限制１次",
    }
    assert cp["options"][2]["enabled"] is False
    assert cp["options"][2]["is_enabled"] is False

    # Toggle two indices and confirm
    assert adapter.execute_cp_ops(3, [1, 4], confirm=True) is True
    assert (bridge_dir / "cp_cmd.r10").read_text(encoding="ascii") == "3\n2\n1\n4\n1\n"

    # Toggle-only (confirm=False) and empty toggle list (confirm=True)
    assert adapter.execute_cp_ops(4, [0], confirm=False) is True
    assert (bridge_dir / "cp_cmd.r10").read_text(encoding="ascii") == "4\n1\n0\n0\n"
    assert adapter.execute_cp_ops(5, [], confirm=True) is True
    assert (bridge_dir / "cp_cmd.r10").read_text(encoding="ascii") == "5\n0\n1\n"

    # Negative or bool indices rejected
    assert adapter.execute_cp_ops(6, [-1], confirm=True) is False
    assert adapter.execute_cp_ops(6, [True], confirm=True) is False  # type: ignore[list-item]

    # CP_IDLE returns None from adapter
    (bridge_dir / "cp_state.r10").write_bytes("CP_IDLE\t3\nEND\n".encode("gbk"))
    assert parse_r10_cp_state_snapshot("CP_IDLE\t3\nEND\n") == {
        "seq": 3,
        "active": False,
        "awaiting_cp": False,
    }
    assert adapter.read_cp_state() is None


def test_save_slots_gbk_parse_and_hard_confirmation_gate(tmp_path: Path):
    bridge_dir = tmp_path / ".autorpg_bridge"
    bridge_dir.mkdir()
    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    assert adapter.attach() is True

    tsv = "\n".join(
        [
            "SAVE_HEADER\t12\t1\t1\t2\t4\tPreparationSelect\t103\t1",
            "SLOT\t0\t1\t{255,255,255}准备环节{}\t3\tChapter1 | Preparation | 2026/12/27 10:00",
            "SLOT\t1\t1\t作战环节r人类反攻\t4\tChapter1 | Mission | 2026/12/27 11:30",
            "SLOT\t2\t0\t\t0\t",
            "SLOT\t3\t0\t\t0\t",
            "END",
        ]
    )
    (bridge_dir / "save_slots.r10").write_bytes((tsv + "\n").encode("gbk"))

    snap = adapter.read_save_slots()
    assert snap is not None
    assert snap["seq"] == 12
    assert snap["can_save"] is True
    assert snap["can_load"] is True
    assert snap["first_empty_slot"] == 2
    assert snap["current_turn"] == 4
    assert snap["current_phase"] == "PreparationSelect"
    assert snap["last_op_seq"] == 103
    assert snap["last_op_ok"] == 1
    assert len(snap["slots"]) == 4
    assert len(snap["occupied_slots"]) == 2
    assert snap["occupied_slots"][0]["slot"] == 0
    assert snap["occupied_slots"][0]["slot_index"] == 0
    assert snap["occupied_slots"][0]["title"] == "准备环节"
    assert snap["occupied_slots"][0]["title_or_comment"] == "准备环节"
    assert snap["occupied_slots"][1]["title"] == "作战环节 人类反攻"
    assert snap["occupied_slots"][1]["title_or_comment"] == "作战环节 人类反攻"
    assert snap["empty_slots"] == [2, 3]

    # Backward compatibility with 7-column legacy SAVE_HEADER (last_op_seq/ok default to -1)
    legacy_snap = parse_r10_save_slots_snapshot("SAVE_HEADER\t7\t0\t1\t0\t1\tTop\nEND\n")
    assert legacy_snap is not None
    assert legacy_snap["last_op_seq"] == -1
    assert legacy_snap["last_op_ok"] == -1

    # 9-column failure feedback (last_op_ok == 0)
    fail_snap = parse_r10_save_slots_snapshot("SAVE_HEADER\t8\t1\t1\t0\t2\tMission\t55\t0\nEND\n")
    assert fail_snap is not None
    assert fail_snap["last_op_seq"] == 55
    assert fail_snap["last_op_ok"] == 0

    # Hard gate: save/load MUST fail closed when confirmed is not True or slot < 0
    cmd_path = bridge_dir / "save_cmd.r10"
    assert adapter.execute_save_op(101, "save", 2) is False
    assert adapter.execute_save_op(101, "save", 2, confirmed=False) is False
    assert adapter.execute_save_op(101, "save", 2, confirmed=1) is False  # type: ignore[arg-type]
    assert adapter.execute_save_op(101, "save", -1, confirmed=True) is False
    assert adapter.execute_save_op(101, "load", 0) is False
    assert adapter.execute_save_op(101, "load", 0, confirmed=False) is False
    assert adapter.execute_save_op(101, "load", -5, confirmed=True) is False
    assert adapter.execute_save_op(101, "save", True, confirmed=True) is False  # type: ignore[arg-type]
    assert adapter.execute_save_op(101, "delete", 0, confirmed=True) is False
    assert not cmd_path.exists()

    # Refresh works without confirmed=True; seq=0 auto-bumps to >= 1
    assert adapter.execute_save_op(0, "refresh", 0) is True
    assert cmd_path.read_text(encoding="ascii") == "1\n3\n0\n"

    # Monotonic cmd_seq guard: repeated identical seq MUST auto-increment so AIN never drops it
    assert adapter.execute_save_op(103, "save", 2, confirmed=True) is True
    assert cmd_path.read_text(encoding="ascii") == "103\n1\n2\n"

    assert adapter.execute_save_op(103, "save", 3, confirmed=True) is True
    assert cmd_path.read_text(encoding="ascii") == "104\n1\n3\n"

    assert adapter.execute_save_op(103, "load", 1, confirmed=True) is True
    assert cmd_path.read_text(encoding="ascii") == "105\n2\n1\n"

    # Also verify direct parser rejects truncated payload without END
    assert parse_r10_save_slots_snapshot("SAVE_HEADER\t1\t1\t1\t0\t1\tTop\n") is None


def test_dialog_state_all_three_kinds_gbk_and_choice_dispatch(tmp_path: Path):
    bridge_dir = tmp_path / ".autorpg_bridge"
    bridge_dir.mkdir()
    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    assert adapter.attach() is True

    # 1) adv_selection
    adv_tsv = "\n".join(
        [
            "DIALOG_HEADER\t10\tadv_selection",
            "OPT\t0\t正面突击{255,80,80}魔军阵地{}",
            "OPT\t1\t绕道侦察r避免正面冲突",
            "END",
        ]
    )
    (bridge_dir / "dialog_state.r10").write_bytes((adv_tsv + "\n").encode("gbk"))
    dlg = adapter.read_dialog_state()
    assert dlg == {
        "seq": 10,
        "active": True,
        "awaiting_dialog": True,
        "kind": "adv_selection",
        "caption": "",
        "options": [
            {"index": 0, "label": "正面突击魔军阵地"},
            {"index": 1, "label": "绕道侦察 避免正面冲突"},
        ],
    }
    assert adapter.execute_dialog_choice(10, 1) is True
    assert (bridge_dir / "dialog_cmd.r10").read_text(encoding="ascii") == "10\n1\n"

    # 2) quest_adv_selection
    qadv_tsv = "DIALOG_HEADER\t11\tquest_adv_selection\nOPT\t0\t支援利萨斯\nOPT\t2\t支援赫尔曼\nEND\n"
    (bridge_dir / "dialog_state.r10").write_bytes(qadv_tsv.encode("utf-8"))
    dlg2 = adapter.read_dialog_state()
    assert dlg2 is not None and dlg2["kind"] == "quest_adv_selection" and dlg2["awaiting_dialog"] is True
    assert [o["index"] for o in dlg2["options"]] == [0, 2]

    # 3) yes_no (with optional 4th column caption)
    yn_tsv = "DIALOG_HEADER\t12\tyes_no\t确定要覆盖存档吗？\nOPT\t0\t是\nOPT\t1\t否\nEND\n"
    (bridge_dir / "dialog_state.r10").write_bytes(yn_tsv.encode("gbk"))
    dlg3 = adapter.read_dialog_state()
    assert dlg3 == {
        "seq": 12,
        "active": True,
        "awaiting_dialog": True,
        "kind": "yes_no",
        "caption": "确定要覆盖存档吗？",
        "options": [{"index": 0, "label": "是"}, {"index": 1, "label": "否"}],
    }

    # Invalid option indices rejected
    assert adapter.execute_dialog_choice(12, -1) is False
    assert adapter.execute_dialog_choice(12, False) is False  # type: ignore[arg-type]

    # DIALOG_IDLE returns None from adapter
    (bridge_dir / "dialog_state.r10").write_bytes("DIALOG_IDLE\t12\nEND\n".encode("gbk"))
    assert parse_r10_dialog_state_snapshot("DIALOG_IDLE\t12\nEND\n") == {
        "seq": 12,
        "active": False,
        "awaiting_dialog": False,
    }
    assert adapter.read_dialog_state() is None


def test_auto_skip_unread_flag_lifecycle_and_close_cleanup(tmp_path: Path):
    bridge_dir = tmp_path / ".autorpg_bridge"
    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    assert adapter.attach() is True

    flag = bridge_dir / "auto_skip_unread.flag"
    assert not flag.exists()
    assert adapter.set_auto_skip_unread(True) is True
    assert flag.exists() and flag.read_text(encoding="ascii").strip() == "1"

    assert adapter.set_auto_skip_unread(False) is True
    assert not flag.exists()

    # Closing adapter must clear unread flag to prevent leaving unread skip stuck ON
    assert adapter.set_auto_skip_unread(True) is True
    assert flag.exists()
    adapter.close()
    assert not flag.exists()
    # Detached adapter refuses command writes
    assert adapter.execute_title_action(1, "new_game") is False
    assert adapter.execute_cp_ops(1, [0], confirm=True) is False
    assert adapter.execute_save_op(1, "refresh", 0) is False
    assert adapter.execute_dialog_choice(1, 0) is False


# =============================================================================
# 2. Real Rance10.ain.autorpg.bak in-memory patch & temp-dir install/restore
# =============================================================================


@pytest.mark.skipif(not REAL_R10_BAK.exists(), reason="Local Rance10.ain.autorpg.bak not present")
def test_real_ain_phase1_patch_whitelist_trampolines_globals_and_reparse():
    raw_bak = REAL_R10_BAK.read_bytes()
    assert hashlib.sha256(raw_bak).hexdigest() == EXPECTED_BAK_SHA

    plain_bak, _ = decode_ain_bytes(raw_bak)
    orig_ain = parse_ain_bytes(plain_bak, encoding="gbk")
    orig_code_start, orig_code_end = orig_ain.sections["CODE"]
    orig_code_len = orig_code_end - (orig_code_start + 8)

    assert PATCH_MARKER_FUNC == "AutoRPG_OnFoodFrame"
    assert "AutoRPG_OnAdvSkipFrame" in LEGACY_PATCH_MARKER_FUNCS
    assert "AutoRPG_OnSaveFrame" in LEGACY_PATCH_MARKER_FUNCS
    assert is_battle_hook_installed(plain_bak) is False

    patched_plain, info = patch_rance10_battle_hooks(plain_bak)
    assert info["already_patched"] is False
    assert info["added_globals"] >= 53
    assert info["added_functions"] >= 41
    assert len(info["hooks"]) >= 20
    assert info["whitelist_verified"]["functions"] == info["added_functions"]
    assert info["whitelist_verified"]["instructions"] > 10000
    assert info["whitelist_verified"]["bytes"] == info["added_code_bytes"]

    # Verify all 4 new Phase 1 trampolines are present & write exact 6-byte JUMP into appended CODE
    expected_new_hooks = (
        "SceneTitle@0",
        "SceneClearPoint@0",
        "SceneAdvQuestSelection@0",
        "SceneYesNoDialog@0",
    )
    for hname in expected_new_hooks:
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

    # Re-parse check: all appended globals MUST have group_index == -1 (excluded from saves)
    added_globals = patched_ain.globals[len(orig_ain.globals) :]
    assert len(added_globals) == info["added_globals"]
    assert all(g.group_index == -1 for g in added_globals)
    added_g_names = {g.name for g in added_globals}
    assert {
        "g_autorpg_save_seq",
        "g_autorpg_save_last_cmd",
        "g_autorpg_save_last_op_seq",
        "g_autorpg_save_last_op_ok",
        "g_autorpg_save_last_map_seq",
        "g_autorpg_title",
        "g_autorpg_cp",
        "g_autorpg_adv_qsel",
        "g_autorpg_yesno",
        "g_autorpg_yesno_caption",
        "g_autorpg_adv_unread_skip",
    }.issubset(added_g_names)

    # All Phase 1 functions exist in FUNC table
    added_fn_names = {f.name for f in patched_ain.functions[len(orig_ain.functions) :]}
    assert {
        "AutoRPG_OnAdvSkipFrame",
        "AutoRPG_CanSaveNow",
        "AutoRPG_DumpSaveSlots",
        "AutoRPG_OnTitleFrame",
        "AutoRPG_OnCpFrame",
        "AutoRPG_OnDialogFrame",
        "AutoRPG_OnSaveFrame",
    }.issubset(added_fn_names)

    # Idempotency check
    assert is_battle_hook_installed(patched_plain) is True
    patched_again, info2 = patch_rance10_battle_hooks(patched_plain)
    assert info2 == {"already_patched": True}
    assert patched_again == patched_plain


@pytest.mark.skipif(not REAL_R10_BAK.exists(), reason="Local Rance10.ain.autorpg.bak not present")
def test_real_ain_temp_dir_install_idempotent_and_byte_exact_restore(tmp_path: Path):
    game_dir = tmp_path / "Rance10_Sandbox"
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
    assert res1["battle_hooks"]["added_functions"] >= 41
    assert res1["battle_hooks"]["added_globals"] >= 53
    assert len(res1["battle_hooks"]["hooks"]) >= 20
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
