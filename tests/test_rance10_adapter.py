"""Focused unit & bytecode verification tests for Rance 10 adapter & AIN patcher."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import pytest

from adapters.rance10.adapter import (
    _strip_r10_tags,
    parse_r10_map_state_snapshot,
    parse_r10_tsv_snapshot,
)
from adapters.rance10.ain_parser import decode_ain_bytes, parse_ain_bytes
from adapters.rance10.ain_patcher import (
    OP_CALLFUNC,
    OP_ENDFUNC,
    OP_FUNC,
    OP_JUMP,
    OP_PUSH,
    OP_RETURN,
    PATCH_MARKER_FUNC,
    is_battle_hook_installed,
    patch_rance10_battle_hooks,
    verify_patched_code_whitelist,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Real observed cases from Rance 10 map forks & skill descriptions
        ("……太危险……r再等一阵子吧", "……太危险…… 再等一阵子吧"),
        ("ＨＰ大恢复 行动后＝DOWNr 限制１次", "ＨＰ大恢复 行动后＝DOWN 限制１次"),
        (
            "支援配置[洛璐璐荷鲁斯]r 限制１次 条件:４轮以后",
            "支援配置[洛璐璐荷鲁斯] 限制１次 条件:４轮以后",
        ),
        # Existing cases
        ("魔法(1倍)r\u3000▼燃烧 20%r\u3000对魔法生物", "魔法(1倍) ▼燃烧 20% 对魔法生物"),
        ("我去侦察过了r这边这条路是安全的", "我去侦察过了 这边这条路是安全的"),
        ("攻击(1倍)(远程)r\u3000命中率 +25%", "攻击(1倍)(远程) 命中率 +25%"),
        # Comprehensive Chinese punctuation before inline 'r'
        ("第一句。r第二句", "第一句。 第二句"),
        ("先等一下，r然后再进", "先等一下， 然后再进"),
        ("太危险了！r快撤退", "太危险了！ 快撤退"),
        ("真的要开吗？r请确认", "真的要开吗？ 请确认"),
        ("「芝麻开门」r门打开了", "「芝麻开门」 门打开了"),
        ("『遗迹核心』r限制１次", "『遗迹核心』 限制１次"),
        ("物理（近战）r命中率提升", "物理（近战） 命中率提升"),
        ("【必杀】r伤害＋１００％", "【必杀】 伤害＋１００％"),
        ("炎、r冰、r雷", "炎、 冰、 雷"),
        ("条件：r第４回合后", "条件： 第４回合后"),
        ("第一段；r第二段", "第一段； 第二段"),
        ("芝麻开门——r大门缓缓开启", "芝麻开门—— 大门缓缓开启"),
        ("恢复全队～r限制１次", "恢复全队～ 限制１次"),
        # Uppercase English token followed by inline 'r' + space/CJK
        ("状态UP+HP恢复 AP_MAXr 限制２次", "状态UP+HP恢复 AP_MAX 限制２次"),
        ("行动后＝DOWNr限制１次", "行动后＝DOWN 限制１次"),
        ("{255,80,80}支援配置[洛璐璐荷鲁斯]{}r 限制１次", "支援配置[洛璐璐荷鲁斯] 限制１次"),
    ],
)
def test_strip_r10_tags_cleans_inline_linebreaks(raw: str, expected: str):
    assert _strip_r10_tags(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Rare",
        "Normal",
        "Turn",
        "Round",
        "Trigger",
        "AP_recover",
        "border",
        "error",
        "clear",
        "card",
        "star",
        "power",
        "user",
        "Normal 100% rate",
        "Rare 角色卡",
        "Turn 回合",
        "Round 轮数",
        "Trigger 触发效果",
        "AP_recover 回复AP",
        "HP_recover 回复HP",
        "border 边框",
        "error 错误提示",
        "clear 通关奖励",
        "card 卡牌列表",
        "star 星级",
        "power 力量",
        "user 用户",
        "Mr 兰斯",
        "Dr 博士",
        "for 测试",
        "or 选择",
        "APrecover 测试",
        "1st 2nd 3rd",
        "Lv42 兰斯",
    ],
)
def test_strip_r10_tags_preserves_english_words_and_abbreviations(text: str):
    assert _strip_r10_tags(text) == text


def test_map_and_battle_parsers_clean_observed_inline_r():
    map_tsv = "\n".join(
        [
            "MAP_HEADER\t8\t巨型战舰遗跡的冒险\t冷冻室\t1\t20000\t20000",
            "SEL\t0\t1\t1\t1\tN09\t\t打开冷冻睡眠装置 放出人类\tEvent",
            "SEL\t1\t2\t1\t1\tN10\t\t……太危险……r再等一阵子吧\tEvent",
            "END",
        ]
    )
    parsed_map = parse_r10_map_state_snapshot(map_tsv)
    assert parsed_map is not None
    assert parsed_map["selectable"][1]["label"] == "……太危险…… 再等一阵子吧"

    battle_tsv = "\n".join(
        [
            "HEADER\t1\t1\t0\t3\t6\t2\t0\t1\t10\t2\t0\t0",
            "ALLY\t10000\t10000\t1000\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0",
            "ENEMY\t加哈卡斯\t58000\t58000\t1200\t0\t0\t0\t0\t1\t1\t宇宙人",
            "SKILL\t0\t0\t希露\t800\t201\tＨＰ大恢复\t2\t1\t1\t100\t0\t0\tＨＰ大恢复 行动后＝DOWNr 限制１次\t1\t1\t0\t0.00\t0\t50\t0",
            "SKILL\t1\t0\t荷鲁斯\t900\t202\t支援配置\t1\t1\t1\t100\t0\t0\t支援配置[洛璐璐荷鲁斯]r 限制１次 条件:４轮以后\t5\t1\t0\t0.00\t0\t0\t0",
            "END",
        ]
    )
    parsed_battle = parse_r10_tsv_snapshot(battle_tsv)
    assert parsed_battle is not None
    acts = {a["action_id"]: a["description"] for a in parsed_battle["state"]["available_actions"]}
    assert "行动后＝DOWN 限制１次" in acts["p0_s0"]
    assert "DOWNr" not in acts["p0_s0"]
    assert "支援配置[洛璐璐荷鲁斯] 限制１次 条件:４轮以后" in acts["p1_s0"]
    assert "]r" not in acts["p1_s0"]


def test_verify_patched_code_whitelist_checks_opcodes_bounds_and_pairing():
    valid = (
        struct.pack("<Hi", OP_FUNC, 100)
        + struct.pack("<Hi", OP_PUSH, 0)
        + struct.pack("<Hi", OP_CALLFUNC, 1)
        + struct.pack("<Hi", OP_JUMP, 1000)
        + struct.pack("<H", OP_RETURN)
        + struct.pack("<Hi", OP_ENDFUNC, 100)
    )
    stats = verify_patched_code_whitelist(valid, base_addr=1000, total_code_len=2000)
    assert stats["functions"] == 1
    assert stats["instructions"] == 6
    assert stats["bytes"] == len(valid)

    # Disallowed / undefined opcode must fail closed
    bad_op = struct.pack("<H", 0x9999)
    with pytest.raises(RuntimeError, match="Disallowed opcode"):
        verify_patched_code_whitelist(bad_op, base_addr=1000, total_code_len=2000)

    # Out-of-bounds jump target must fail closed
    bad_jump = struct.pack("<Hi", OP_JUMP, 999999)
    with pytest.raises(RuntimeError, match="Out-of-bounds jump"):
        verify_patched_code_whitelist(bad_jump, base_addr=1000, total_code_len=2000)

    # Unmatched FUNC/ENDFUNC must fail closed
    unmatched = struct.pack("<Hi", OP_FUNC, 100) + struct.pack("<H", OP_RETURN)
    with pytest.raises(RuntimeError, match="Mismatched FUNC/ENDFUNC"):
        verify_patched_code_whitelist(unmatched, base_addr=1000, total_code_len=2000)


REAL_R10_BAK = Path(r"D:\Game\ALICE\Rance Series\R 10_CN\Rance10.ain.autorpg.bak")
EXPECTED_BAK_SHA = "63487ec8bf4c6a8b6715d75fbb9990a39c1634a3061357cfc245baafe6e128f5"


@pytest.mark.skipif(not REAL_R10_BAK.exists(), reason="Local Rance10.ain.autorpg.bak not present")
def test_real_rance10_ain_patch_includes_sceneadv_read_only_skip_and_passes_whitelist():
    raw_bak = REAL_R10_BAK.read_bytes()
    assert hashlib.sha256(raw_bak).hexdigest() == EXPECTED_BAK_SHA

    plain_bak, _ = decode_ain_bytes(raw_bak)
    orig_ain = parse_ain_bytes(plain_bak, encoding="gbk")
    assert is_battle_hook_installed(plain_bak) is False

    patched_plain, info = patch_rance10_battle_hooks(plain_bak)
    assert info["already_patched"] is False
    assert info["added_globals"] >= 30
    assert info["added_functions"] >= 29
    assert "SceneAdv@0" in info["hooks"]
    assert "SceneSummary@0" in info["hooks"]
    assert len(info["hooks"]) >= 16
    assert info["whitelist_verified"]["functions"] == info["added_functions"]
    assert info["whitelist_verified"]["instructions"] > 0

    # Re-parse patched AIN & confirm all appended globals are excluded from save data (group_index == -1)
    patched_ain = parse_ain_bytes(patched_plain, encoding="gbk")
    assert is_battle_hook_installed(patched_plain) is True
    assert any(f.name == PATCH_MARKER_FUNC for f in patched_ain.functions)
    assert any(f.name == "AutoRPG_OnPopupFrame" for f in patched_ain.functions)
    assert any(f.name == "AutoRPG_OnAdvSkipFrame" for f in patched_ain.functions)

    added_globals = patched_ain.globals[len(orig_ain.globals) :]
    assert len(added_globals) == info["added_globals"]
    assert all(g.group_index == -1 for g in added_globals)
    assert {
        "g_autorpg_adv",
        "g_autorpg_adv_tick",
        "g_autorpg_adv_autoskip",
    }.issubset({g.name for g in added_globals})

    # Idempotency check
    patched_again, info2 = patch_rance10_battle_hooks(patched_plain)
    assert info2 == {"already_patched": True}
    assert patched_again == patched_plain
