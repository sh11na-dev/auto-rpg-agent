"""Tests for Rance 10 native HLL bridge (C/ctypes), AIN v12 parser/installer, directives, review, and console."""

from __future__ import annotations

import ctypes
import hashlib
import json
import shutil
import struct
import subprocess
import urllib.request
from pathlib import Path

import pytest

from adapters.mock_rpg import MockRPGAdapter
from adapters.rance10 import (
    Rance10BridgeAdapter,
    build_battle_symbol_report,
    encode_ain_bytes,
    install_rance10_bridge,
    parse_ain,
    uninstall_rance10_bridge,
)
from adapters.rance10.ain_parser import AIN_INT, AIN_STRUCT, AIN_VOID
from core.config import EngineConfig, RoutingConfig
from core.console_server import start_console_server
from core.engine import BattleEngine
from core.protocol import ActionCommand
from core.router import DecisionRouter
from core.usage import TokenUsage


def _build_synthetic_ain_v12() -> bytes:
    """Create a spec-faithful AIN v12 binary (compressed as AI2) with VERS/CODE/FUNC/GLOB/STRT/HLL0."""
    parts: list[bytes] = []

    # VERS = 12
    parts.append(b"VERS" + struct.pack("<i", 12))
    # CODE = 8 dummy bytes
    parts.append(b"CODE" + struct.pack("<I", 8) + b"\x00" * 8)

    # FUNC: 1 battle function
    func_buf = bytearray()
    func_buf += struct.pack("<i", 1)
    func_buf += struct.pack("<i", 0)  # address
    func_buf += "BattleSelector@Run".encode("gbk") + b"\x00"
    func_buf += struct.pack("<iii", AIN_INT, -1, 0)  # return type
    func_buf += struct.pack("<iiii", 1, 1, 0, 0)  # nr_args=1, nr_vars=1, is_lambda=0, crc=0
    # 1 local arg var (v12: name, name2, type(3 i32), has_initval)
    func_buf += b"ap\x00\x00" + struct.pack("<iiii", AIN_INT, -1, 0, 0)
    parts.append(b"FUNC" + bytes(func_buf))

    # GLOB: 2 globals (BattleContext + TroopBonusParams)
    glob_buf = bytearray()
    glob_buf += struct.pack("<i", 2)
    glob_buf += b"g_BattleContext\x00\x00" + struct.pack("<iiii", AIN_STRUCT, 0, 0, -1)
    glob_buf += "部队等级加成".encode("gbk") + b"\x00\x00" + struct.pack("<iiii", AIN_INT, -1, 0, -1)
    parts.append(b"GLOB" + bytes(glob_buf))

    # STRT: 1 struct (BattleContext with 2 members)
    strt_buf = bytearray()
    strt_buf += struct.pack("<i", 1)
    strt_buf += b"BattleContext\x00"
    strt_buf += struct.pack("<iiii", 0, -1, -1, 2)  # nr_interfaces=0, ctor=-1, dtor=-1, nr_members=2
    strt_buf += b"m_ap\x00\x00" + struct.pack("<iiii", AIN_INT, -1, 0, 0)
    strt_buf += b"m_troop_bonus\x00\x00" + struct.pack("<iiii", AIN_INT, -1, 0, 0)
    parts.append(b"STRT" + bytes(strt_buf))

    # HLL0: 1 existing library ("SystemService")
    hll_buf = bytearray()
    hll_buf += struct.pack("<i", 1)
    hll_buf += b"SystemService\x00"
    hll_buf += struct.pack("<i", 1)
    hll_buf += b"GetTime\x00" + struct.pack("<ii", AIN_INT, 0)
    parts.append(b"HLL0" + bytes(hll_buf))

    plain = b"".join(parts)
    return encode_ain_bytes(plain, compress_ai2=True)


def test_ain_v12_parser_inspector_and_safe_install_restore(tmp_path: Path):
    game_dir = tmp_path / "Rance10"
    game_dir.mkdir()
    ain_path = game_dir / "Rance10.ain"
    original_bytes = _build_synthetic_ain_v12()
    original_sha = hashlib.sha256(original_bytes).hexdigest()
    ain_path.write_bytes(original_bytes)

    # 1. Verify precompiled 32-bit Windows DLL exists and is a valid PE binary
    precompiled_dll = Path(__file__).resolve().parents[1] / "adapters" / "rance10" / "native" / "AutoRPG_R10.dll"
    assert precompiled_dll.exists()
    assert precompiled_dll.read_bytes()[:2] == b"MZ"

    # 2. Parse & inspect battle symbols (including global troop level bonus)
    parsed = parse_ain(ain_path, encoding="gbk")
    assert parsed.version == 12
    assert parsed.was_ai2 is True
    assert len(parsed.functions) == 1
    assert len(parsed.globals) == 2
    assert len(parsed.structures) == 1
    assert len(parsed.hll_libraries) == 1

    report = build_battle_symbol_report(parsed)
    assert any(g["name"] == "部队等级加成" for g in report["battle_globals"])
    assert any(s["name"] == "BattleContext" for s in report["battle_structs"])
    assert any(f["name"] == "BattleSelector@Run" for f in report["battle_functions"])

    # 3a. Fail-closed by default when AIN lacks battle hook symbols (Rance10.ain must stay untouched)
    res_fail = install_rance10_bridge(game_dir, register_hll=True)
    assert res_fail["ok"] is False
    assert "error" in res_fail
    assert ain_path.read_bytes() == original_bytes

    # 3b. Explicit allow_skip_hooks=True succeeds idempotently with SHA-keyed backup
    res1 = install_rance10_bridge(game_dir, register_hll=True, allow_skip_hooks=True)
    res2 = install_rance10_bridge(game_dir, register_hll=True, allow_skip_hooks=True)
    assert res1["ok"] is True and res1["hll_library_index"] == 1
    assert res2["ok"] is True and res2["hll_library_index"] == 1
    assert (game_dir / "DLL" / "AutoRPG_R10.dll").exists()
    expected_backup = game_dir / f"Rance10.ain.{original_sha[:12]}.autorpg.bak"
    assert expected_backup.exists()

    patched = parse_ain(ain_path, encoding="gbk")
    assert [lib.name for lib in patched.hll_libraries] == ["SystemService", "AutoRPG_R10"]
    assert len(patched.hll_libraries[1].functions) == 22

    # 4. Uninstall restores Rance10.ain byte-for-byte from SHA-keyed backup
    un = uninstall_rance10_bridge(game_dir)
    assert un["ok"] is True and un["removed_dll"] is True and un["restored_ain_from_backup"] is True
    assert un["ain_sha256"] == original_sha
    assert ain_path.read_bytes() == original_bytes
    assert not (game_dir / "DLL" / "AutoRPG_R10.dll").exists()


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc not installed")
def test_native_c_hll_bridge_roundtrip_with_troop_bonuses_and_buffs(tmp_path: Path):
    import sys

    c_src = Path(__file__).resolve().parents[1] / "adapters" / "rance10" / "native" / "AutoRPG_R10.c"
    if sys.platform == "win32":
        lib_path = tmp_path / "AutoRPG_R10_test.dll"
        cmd = ["gcc", "-std=c99", "-shared", "-O2", str(c_src), "-o", str(lib_path)]
    else:
        lib_path = tmp_path / "libAutoRPG_R10.so"
        cmd = ["gcc", "-std=c99", "-shared", "-fPIC", "-O2", str(c_src), "-o", str(lib_path)]
    subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(lib_path))
    assert lib.BridgeVersion() == 100

    def push_text(channel: int, text: str, encoding: str = "utf-8") -> None:
        lib.PushTextByte(channel, 0)
        for b in text.encode(encoding):
            lib.PushTextByte(channel, b)

    bridge_dir = tmp_path / ".autorpg_bridge"
    push_text(8, str(bridge_dir))  # CH_BRIDGE_DIR
    assert lib.CommitBridgeDir() == 1

    # Game thread publishes a rich Rance 10 battle frame with troop bonuses + buffs + skills
    seq = lib.BeginState(42, 3, 1)
    assert seq == 1
    lib.SetResources(5, 8, 2, 0)

    push_text(0, "兰斯军团")
    ally_idx = lib.AddAlly(1, 3200, 4000, 300)
    push_text(3, "攻击强化")
    lib.AddBuff(0, ally_idx, 2)

    push_text(0, "魔人凯布利斯")
    push_text(7, "2回合后全体大招")
    enemy_idx = lib.AddEnemy(99, 8500, 12000, 2)
    push_text(3, "物理耐性")
    lib.AddBuff(1, enemy_idx, 50)

    push_text(1, "希露·治愈光环")
    push_text(2, "回复我方全体 900 HP 并净化异常。")
    lib.AddAction(101, 2, 3, 1, 0)

    push_text(1, "兰斯·鬼畜攻击")
    push_text(2, "高倍率单体破盾攻击。")
    lib.AddAction(102, 2, 2, 1, 1)

    # Global troop bonuses
    push_text(4, "部队等级加成ATK%")
    lib.AddMetaInt(145)
    push_text(4, "支援被动")
    push_text(5, "全员初始AP+1")
    lib.AddMetaText()

    push_text(6, "第2回合：兰斯破除了魔人1层护盾")
    lib.AddEvent()

    assert lib.CommitState() == 1

    # Python Rance10BridgeAdapter reads exact BattleState & sends command back
    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    assert adapter.attach() is True
    assert adapter.is_in_battle() is True
    state = adapter.read_state()
    assert state.is_boss_battle is True
    assert state.resources["AP"] == 5 and state.resources["combo"] == 2
    assert state.allies[0].name == "兰斯军团" and "攻击强化(2)" in state.allies[0].buffs
    assert state.enemies[0].name == "魔人凯布利斯" and state.enemies[0].intent == "2回合后全体大招"
    assert "部队等级加成ATK%=145" in state.extra_context
    assert "全员初始AP+1" in state.extra_context

    assert adapter.execute(ActionCommand(reasoning="破盾输出", action_id="skill_102", target_id="enemy_0")) is True

    # Native HLL DLL polls and receives exact integer action_id + target_idx
    assert lib.PollCommand() == 1
    assert lib.GetCommandKind() == 1
    assert lib.GetCommandAction() == 102
    assert lib.GetCommandTarget() == 0
    assert lib.AckCommand() == 1
    assert adapter.is_in_battle() is False

    # Verify GBK (CP936) -> UTF-8 transcoding on Windows (including 2-byte GBK '人' that collides with UTF-8)
    if sys.platform == "win32":
        assert lib.SetCodePage(936) == 936
        seq2 = lib.BeginState(43, 1, 0)
        assert seq2 == 2
        lib.SetResources(3, 8, 0, 0)
        push_text(0, "兰斯军团", encoding="gbk")
        lib.AddAlly(0, 1000, 1000, 0)
        push_text(0, "人", encoding="gbk")
        lib.AddEnemy(0, 500, 500, 0)
        push_text(1, "兰斯攻击", encoding="gbk")
        push_text(2, "普通物理攻击", encoding="gbk")
        lib.AddAction(0, 1, -1, 1, 0)
        assert lib.CommitState() == 2
        raw_utf8 = (bridge_dir / "state.json").read_bytes().decode("utf-8")
        assert '"人"' in raw_utf8 and '"兰斯攻击"' in raw_utf8
        state2 = adapter.read_state()
        assert state2.enemies[0].name == "人"
        assert state2.available_actions[0].name == "兰斯攻击"


class _StubReviewLLM:
    def __init__(self) -> None:
        self.seen_extra_contexts: list[str] = []
        self.review_calls: list[str] = []

    def is_configured(self) -> bool:
        return True

    def decide_with_usage(self, state, model, game_rules="", retry_feedback=None):
        self.seen_extra_contexts.append(state.extra_context)
        usable = state.usable_actions()
        act = next((a for a in usable if a.category == "attack"), usable[0])
        tgt = act.valid_targets[0] if act.valid_targets else None
        return (
            ActionCommand(reasoning="按指令攻击", action_id=act.action_id, target_id=tgt),
            TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
        )

    def review_battle(self, battle_summary: str, model: str, game_rules: str = ""):
        self.review_calls.append(battle_summary)
        return (
            "评分：A。AP 分配稳健，建议下场提前留 1 点 AP 应对护盾。",
            TokenUsage(prompt_tokens=150, completion_tokens=40, total_tokens=190),
        )


def test_interactive_console_directives_single_step_and_post_battle_review():
    adapter = MockRPGAdapter(boss_battle=False)
    assert adapter.attach() is True
    stub_llm = _StubReviewLLM()
    router = DecisionRouter(
        RoutingConfig(strategy="fast_llm"),
        fast_model="deepseek-chat",
        smart_model="deepseek-chat",
        llm_client=stub_llm,
    )
    reviews_seen = []
    engine = BattleEngine(
        adapter=adapter,
        router=router,
        config=EngineConfig(
            action_delay_seconds=0.0,
            poll_interval_seconds=0.01,
            enable_turn_plan=False,
            enable_post_battle_review=True,
        ),
        llm_client=stub_llm,
        on_review=lambda rev: reviews_seen.append(rev),
    )

    server, _thread, base_url = start_console_server(engine, host="127.0.0.1", port=0)
    try:
        # 1. Verify HTML console loads
        with urllib.request.urlopen(base_url) as resp:
            assert resp.status == 200
            assert "AutoRPG-Agent" in resp.read().decode("utf-8")

        # 2. Send persistent + one-turn directive via HTTP API
        for payload in (
            {"mode": "persistent", "text": "血量低于50%优先治疗"},
            {"mode": "one_turn", "text": "本回合留AP破盾"},
        ):
            req = urllib.request.Request(
                f"{base_url}api/directive",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                assert json.loads(resp.read().decode("utf-8"))["ok"] is True

        # 3. Step 1 sees BOTH directives; Step 2 sees only persistent directive!
        assert engine.step() is not None
        assert engine.step() is not None
        assert "血量低于50%优先治疗" in stub_llm.seen_extra_contexts[0]
        assert "本回合留AP破盾" in stub_llm.seen_extra_contexts[0]
        assert "血量低于50%优先治疗" in stub_llm.seen_extra_contexts[1]
        assert "本回合留AP破盾" not in stub_llm.seen_extra_contexts[1]

        # 4. Finish battle and verify automatic post-battle review fires & appears in /api/status
        engine.run_loop(max_steps=40, wait_when_idle=False)
        assert len(reviews_seen) == 1
        assert "评分：A" in reviews_seen[0].summary_text

        with urllib.request.urlopen(f"{base_url}api/status") as resp:
            status = json.loads(resp.read().decode("utf-8"))
            assert status["last_review"] is not None
            assert "评分：A" in status["last_review"]["summary_text"]
    finally:
        server.shutdown()


def test_commentary_prompt_injection_and_overlay_formatting():
    from core.config import LLMConfig
    from core.llm_client import OpenAICompatibleLLMClient
    from core.overlay_ui import format_overlay_feed_item

    adapter = MockRPGAdapter(boss_battle=True)
    adapter.attach()
    state = adapter.read_state()

    client_on = OpenAICompatibleLLMClient(
        LLMConfig(enable_commentary=True, commentary_prompt="用简短自然的中文口语同步说明本步判断。")
    )
    msgs_on = client_on.build_messages(state)
    assert "用简短自然的中文口语同步说明本步判断。" in msgs_on[0]["content"]

    client_off = OpenAICompatibleLLMClient(
        LLMConfig(enable_commentary=False, commentary_prompt="用简短自然的中文口语同步说明本步判断。")
    )
    msgs_off = client_off.build_messages(state)
    assert "用简短自然的中文口语同步说明本步判断。" not in msgs_off[0]["content"]

    header, body = format_overlay_feed_item(
        {
            "turn": 4,
            "action_name": "兰斯·鬼畜攻击",
            "target_id": "enemy_0",
            "reasoning": "护盾还剩一层，先用破盾技能打掉再衔接输出。",
            "from_plan_queue": False,
        }
    )
    assert header == "T4 · 兰斯·鬼畜攻击 → enemy_0"
    assert "破盾" in body


def test_rance10_tsv_r10_bridge_gbk_roundtrip_with_bonuses_buffs_and_actions(tmp_path: Path):
    bridge_dir = tmp_path / ".autorpg_bridge"
    bridge_dir.mkdir()
    tsv = "\n".join(
        [
            "HEADER\t7\t2\t0\t4\t8\t3\t1\t5\t12\t3",
            "ALLY\t4200\t5000\t1250\t120\t100\t25\t10\t5\t30\t15\t10\t5\t0",
            "ENEMY\t{255,80,80}魔物将军{}\t9800\t12000\t600\t20\t0\t0\t10\t2\t1",
            "ENEMY_ACT\t1\t501\t重斩\t造成高额物理伤害",
            "BUFF\t0\t部队防御\t1\t物理伤害减少30%",
            "DEBUFF\t1\t毒\t2",
            "BONUS\t全面强化\t20\t＋20％",
            "CP_BONUS\t经验加成\t50\t＋50％",
            "SKILL\t0\t0\t兰斯\t480\t101\t兰斯攻击\t1\t1\t1\t100\t0\t0\t造成1.5倍物理攻击",
            "SKILL\t0\t1\t兰斯\t480\t102\t鬼畜被动\t0\t0\t20\t100\t0\t0\t全队攻击+10%",
            "LOG\t{255,80,80}兰斯{}发动了兰斯攻击！",
            "END",
        ]
    )
    (bridge_dir / "state.r10").write_bytes((tsv + "\n").encode("gbk"))

    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    assert adapter.attach() is True
    assert adapter.is_in_battle() is True
    state = adapter.read_state()
    assert state.turn == 2
    assert state.is_boss_battle is False
    assert state.resources["AP"] == 4 and state.resources["combo"] == 1
    assert state.allies[0].hp == 4200 and "部队防御(1T):物理伤害减少30%" in state.allies[0].buffs
    assert state.enemies[0].name == "魔物将军" and "[异常]毒(2T)" in state.enemies[0].buffs
    assert "弱点:冰属性(+100%伤害)" in (state.enemies[0].intent or "")
    assert "重斩" in (state.enemies[0].intent or "")
    assert "全面强化" in state.extra_context
    assert "经验加成" in state.extra_context
    assert "鬼畜被动[持续]" in state.extra_context
    assert any(a.action_id == "p0_s0" and a.usable for a in state.available_actions)
    assert any(a.action_id == "defence" and a.usable for a in state.available_actions)
    assert any(a.action_id == "end_turn" and a.usable for a in state.available_actions)

    assert adapter.execute(ActionCommand(reasoning="测试出牌", action_id="p0_s0")) is True
    cmd_lines = (bridge_dir / "command.r10").read_text(encoding="ascii").splitlines()
    assert cmd_lines == ["7", "1", "0", "0"]
    assert adapter.is_in_battle() is False


def test_rance10_card_select_advisor_default_readonly_and_optin_autopick(tmp_path: Path):
    bridge_dir = tmp_path / ".autorpg_bridge"
    bridge_dir.mkdir()
    card_tsv = "\n".join(
        [
            "CARD_HEADER\t1\t1\t1\t0\t12",
            "PARTY_CARD\t兰斯\t500\t1200\t3",
            "CAND\t0\t普通士兵\t::c種別通用\tNormal\tHave\t1\t2\t1\t400\t200\t0",
            "CAND_SKILL\t0\t普通斩击\t1\t1\t1.0倍物理伤害",
            "CAND\t1\t上杉谦信\t::c種別通用\tRare\tOnFirst\t2\t0\t2\t900\t650\t::c参战",
            "CAND_SKILL\t1\t车悬之阵\t0\t1\t0费高倍率物理连击",
            "END",
        ]
    )
    (bridge_dir / "card_select.r10").write_bytes((card_tsv + "\n").encode("gbk"))

    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    assert adapter.attach() is True
    router = DecisionRouter(RoutingConfig(strategy="heuristic"), fast_model="deepseek-chat", smart_model="deepseek-chat")
    engine = BattleEngine(adapter=adapter, router=router, config=EngineConfig(enable_auto_pick_card=False))

    # 1. Default mode (enable_auto_pick_card=False): advises card #1 (Rare + OnFirst) WITHOUT writing card_command.r10
    adv1 = engine.poll_card_selection()
    assert adv1 is not None
    assert adv1["recommended_index"] == 1
    assert adv1["recommended_name"] == "上杉谦信"
    assert adv1["auto_picked"] is False
    assert not (bridge_dir / "card_command.r10").exists()

    # 2. Opt-in auto-pick mode on next card_seq=2: writes card_command.r10 with exact seq & index
    (bridge_dir / "card_select.r10").write_bytes((card_tsv.replace("CARD_HEADER\t1\t", "CARD_HEADER\t2\t") + "\n").encode("gbk"))
    engine.set_auto_pick_card_enabled(True)
    # Auto-result flag is created when unpaused & auto-pick enabled, removed when paused or disabled
    assert (bridge_dir / "auto_result.flag").exists()
    engine.set_paused(True)
    assert not (bridge_dir / "auto_result.flag").exists()
    engine.set_paused(False)
    assert (bridge_dir / "auto_result.flag").exists()
    adv2 = engine.poll_card_selection()
    assert adv2 is not None
    assert adv2["auto_picked"] is True
    assert (bridge_dir / "card_command.r10").read_text(encoding="ascii").splitlines() == ["2", "1"]
    engine.set_auto_pick_card_enabled(False)
    assert not (bridge_dir / "auto_result.flag").exists()


def test_smart_review_skips_easy_mob_and_grounds_no_usable_attack_in_transcript(tmp_path: Path):
    bridge_dir = tmp_path / ".autorpg_bridge"
    bridge_dir.mkdir()
    # Normal mob (is_boss=0, grade=1), 0 usable attack skills left, only defence + end_turn
    easy_tsv = "\n".join(
        [
            "HEADER\t1\t1\t0\t1\t8\t3\t2\t1\t10\t2",
            "ALLY\t4800\t5000\t1000\t100\t100\t0\t0\t0\t0\t0\t0\t0\t0",
            "ENEMY\t普通哥布林\t200\t1000\t100\t0\t0\t0\t0\t0\t0",
            "SKILL\t0\t0\t兰斯\t400\t101\t兰斯攻击\t1\t0\t1\t100\t0\t1\t物理攻击",
            "END",
        ]
    )
    (bridge_dir / "state.r10").write_bytes((easy_tsv + "\n").encode("gbk"))
    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    adapter.attach()
    stub_llm = _StubReviewLLM()
    router = DecisionRouter(RoutingConfig(strategy="fast_llm"), fast_model="deepseek-chat", smart_model="deepseek-chat", llm_client=stub_llm)
    engine = BattleEngine(
        adapter=adapter,
        router=router,
        config=EngineConfig(
            enable_turn_plan=False,
            enable_post_battle_review=True,
            review_only_notable_battles=True,
            review_min_hp_loss_ratio=0.25,
            review_min_turns=3,
        ),
        llm_client=stub_llm,
    )
    assert engine.step() is not None
    # Transcript must explicitly state that NO usable attack skills remained
    transcript, _, _, _ = engine._format_battle_transcript("victory")
    assert "无可用攻击技" in transcript
    # Easy 1-turn grade=1 mob with <25% HP loss should NOT trigger LLM review
    assert engine.generate_battle_review("victory") is None
    assert len(stub_llm.review_calls) == 0

    # Elite (grade=2) battle MUST trigger review
    elite_tsv = easy_tsv.replace("HEADER\t1\t1\t0\t1\t8\t3\t2\t1\t10\t2", "HEADER\t2\t1\t0\t1\t8\t3\t2\t2\t10\t2")
    (bridge_dir / "state.r10").write_bytes((elite_tsv + "\n").encode("gbk"))
    assert engine.step() is not None
    rev = engine.generate_battle_review("victory")
    assert rev is not None and len(stub_llm.review_calls) == 1


def test_rance10_extended_multipliers_elements_weakness_and_race_effectiveness(tmp_path: Path):
    bridge_dir = tmp_path / ".autorpg_bridge"
    bridge_dir.mkdir()
    # Enemy: 魔人, weak to 炎 (1), show_wp=1, 物防%=20, 魔防%=0; Ally: 物攻%=20, 魔攻%=10, combo=2 (+20%)
    tsv = "\n".join(
        [
            "HEADER\t12\t3\t1\t5\t8\t3\t2\t6\t15\t4",
            "ALLY\t6000\t8000\t1500\t20\t10\t10\t10\t0\t0\t0\t0\t0\t0",
            "ENEMY\t魔人凯布利斯\t50000\t60000\t1200\t20\t0\t0\t20\t1\t1\t魔人",
            # Physical melee skill (proc=3, is_atk=1), card_elem=1(炎 -> weak point match!), ratio=2.00, race_match=1, heal=0, sk_elem=0
            "SKILL\t0\t0\t兰斯\t1000\t101\t兰斯斩\t2\t1\t1\t100\t0\t0\t强力斩击\t1\t3\t1\t2.00\t1\t0\t0",
            # Magic skill (proc=4, is_atk=1), card_elem=0(无), sk_elem=1(炎 -> composite weak point match!), ratio=1.50, race_match=0
            "SKILL\t1\t0\t希露\t800\t201\t烈焰魔法\t1\t1\t1\t100\t0\t0\t火焰魔法\t0\t4\t1\t1.50\t0\t0\t1",
            # Heal skill (proc=1, is_atk=0), heal_pct=30
            "SKILL\t1\t1\t希露\t800\t202\t治愈术\t1\t1\t1\t100\t0\t0\t回复我方HP\t2\t1\t0\t1.00\t0\t30\t0",
            "END",
        ]
    )
    (bridge_dir / "state.r10").write_bytes((tsv + "\n").encode("gbk"))
    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    assert adapter.attach() is True
    state = adapter.read_state()

    assert "种族:魔人" in (state.enemies[0].intent or "")
    assert "弱点:炎属性(+100%伤害)" in (state.enemies[0].intent or "")

    a0 = state.get_action("p0_s0")
    assert a0 is not None
    assert a0.category == "attack"
    assert "物理(近)" in a0.description
    assert "倍率=2.00x" in a0.description
    assert "属性=炎" in a0.description
    assert "★克制弱点(+100%)" in a0.description
    assert "★种族特攻(+100%)" in a0.description
    assert "预估单段伤≈" in a0.description
    # Expected: 1000 * 2.0 * 1.2(patk) * 0.8(pdef) * (1 + 1.0 wp + 1.0 race + 0.2 combo) = 1920 * 3.2 = 6144
    assert a0.extra["est_damage"] == 6144

    a1 = state.get_action("p1_s0")
    assert a1 is not None
    assert a1.category == "magic"
    assert "魔法" in a1.description
    assert "倍率=1.50x" in a1.description
    assert "★克制弱点(+100%)" in a1.description
    assert a1.extra["weak_point_match"] is True
    # Expected: 800 * 1.5 * 1.1(matk) * 1.0(mdef) * (1 + 1.0 wp + 0.2 combo) = 1320 * 2.2 = 2904
    assert a1.extra["est_damage"] == 2904

    a2 = state.get_action("p1_s1")
    assert a2 is not None
    assert a2.category == "heal"
    assert "回复=30%最大HP(≈2400)" in a2.description


def test_tactical_memory_reflexion_and_overkill_result_feedback(tmp_path: Path):
    from core.memory import TacticalMemory

    bridge_dir = tmp_path / ".autorpg_bridge"
    bridge_dir.mkdir()
    mem_path = tmp_path / "rance10_lessons.json"
    memory = TacticalMemory(path=mem_path, adapter_name="rance10")

    # Battle 1 snapshot with lethal overkill preview + treasure find stats
    tsv = "\n".join(
        [
            "HEADER\t1\t1\t0\t3\t6\t2\t1\t1\t10\t2",
            "ALLY\t5000\t5000\t1200\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t25\t2",
            "ENEMY\t哈尼王\t2000\t4000\t300\t0\t0\t0\t0\t1\t1\t哈尼",
            "SKILL\t0\t0\t兰斯\t1500\t101\t兰斯斩\t2\t1\t1\t100\t0\t0\t斩击\t1\t2\t1\t2.00\t0\t0\t0",
            "END",
        ]
    )
    (bridge_dir / "state.r10").write_bytes((tsv + "\n").encode("gbk"))
    # Ground-truth SceneBattleResult dump: enemy_hp=-3000 (overkill=75%), treasure_pct=65%, missed chest!
    res_tsv = "RESULT\t1\t哈尼王\t0\t1\t-3000\t4000\t65\t0\t450\nEND\n"
    (bridge_dir / "result.r10").write_bytes(res_tsv.encode("gbk"))

    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    assert adapter.attach() is True
    state1 = adapter.read_state()
    assert "连续未掉箱=2场" in state1.extra_context
    assert "可斩杀,超杀+" in state1.get_action("p0_s0").description

    parsed_res = adapter.read_battle_result()
    assert parsed_res is not None
    assert parsed_res["overkill_dmg"] == 3000
    assert parsed_res["overkill_pct"] == 75
    assert parsed_res["treasure_pct"] == 65
    assert parsed_res["got_treasure"] is False
    # Same result seq should not fire twice
    assert adapter.read_battle_result() is None

    class _StubReflexionLLM(_StubReviewLLM):
        def review_battle_with_lesson(self, battle_summary, model, game_rules="", existing_memory=""):
            self.review_calls.append(battle_summary)
            return (
                "评分：B。宝箱率仅65%未掉箱，斩杀回合应先叠连击再打出更高超杀。",
                "global",
                "非Boss战斩杀回合若有富余AP，优先叠连击再用高倍率技收尾冲超杀提高宝箱率。",
                TokenUsage(prompt_tokens=160, completion_tokens=50, total_tokens=210),
            )

    stub_llm = _StubReflexionLLM()
    router = DecisionRouter(RoutingConfig(strategy="fast_llm"), fast_model="deepseek-chat", smart_model="deepseek-chat", llm_client=stub_llm)
    engine = BattleEngine(
        adapter=adapter,
        router=router,
        config=EngineConfig(
            enable_turn_plan=False,
            enable_post_battle_review=True,
            review_only_notable_battles=True,
        ),
        llm_client=stub_llm,
        tactical_memory=memory,
    )
    assert engine.step() is not None
    # Missed treasure with treasure_pct < 85% triggers Reflexion learning review even for grade=1 mob!
    rev = engine.generate_battle_review("victory", battle_result=parsed_res)
    assert rev is not None
    assert "超杀溢伤: 3000 (75%)" in stub_llm.review_calls[0]
    assert rev.learned_lesson is not None and "超杀" in rev.learned_lesson
    assert mem_path.exists()

    # Battle 2: reload memory from disk and verify lesson + empirical enemy stats are injected into prompt!
    memory2 = TacticalMemory(path=mem_path, adapter_name="rance10")
    (bridge_dir / "state.r10").write_bytes((tsv.replace("HEADER\t1\t", "HEADER\t2\t") + "\n").encode("gbk"))
    engine2 = BattleEngine(
        adapter=adapter,
        router=router,
        config=EngineConfig(enable_turn_plan=False),
        llm_client=stub_llm,
        tactical_memory=memory2,
    )
    assert engine2.step() is not None
    ctx2 = stub_llm.seen_extra_contexts[-1]
    assert "实战经验本·全局心得" in ctx2
    assert "超杀提高宝箱率" in ctx2
    assert "历史交手1次" in ctx2
    assert "掉箱0/1次" in ctx2


def test_rance10_quest_map_auto_advance_stops_on_fork_and_party_bonus_optin(tmp_path: Path):
    bridge_dir = tmp_path / ".autorpg_bridge"
    bridge_dir.mkdir()

    # 1. Linear single-path map node (1 selectable choice)
    linear_map = "\n".join(
        [
            "MAP_HEADER\t1\t自由都市探索\t平原入口\t1",
            "SEL\t0\t10\t1\t1\tN02\t前进\t继续深入平原",
            "END",
        ]
    )
    party_tsv = "\n".join(
        [
            "PARTY_HEADER\t1\t2\t2\t1\t8",
            "ADV_ELEM\t1",
            # Real Rance 10 dumps is_enable=0 for all unused toggleable bonuses!
            "PB\t0\t穷追猛打\t1\t0\t0\t0\t全灭后继续追击冲超杀",
            "PB\t1\t攻击强化\t10\t1\t0\t1\t全队攻击+10%",
            "SLOT\t0\tc_rance\t兰斯\t1\t1\t3\t600\t1200",
            "SLOT\t1\t\t\t0\t0\t0\t0\t0",
            "POOL\tc_rance\t兰斯\t1\t1\t3\t600\t1200",
            "PSK\tc_rance\t突击零\t0\t1\t1\t0\t0费物理连击",
            "POOL\tc_sill\t希露\t2\t1\t2\t500\t900",
            "PSK\tc_sill\t火之矢\t1\t1\t1\t0\t炎属性魔法",
            "END",
        ]
    )
    (bridge_dir / "map_state.r10").write_bytes((linear_map + "\n").encode("gbk"))
    (bridge_dir / "party_state.r10").write_bytes((party_tsv + "\n").encode("gbk"))

    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    assert adapter.attach() is True
    router = DecisionRouter(RoutingConfig(strategy="heuristic"), fast_model="deepseek-chat", smart_model="deepseek-chat")
    map_alerts = []
    engine = BattleEngine(
        adapter=adapter,
        router=router,
        config=EngineConfig(enable_auto_map_advance=False, enable_auto_party=False),
        on_map_alert=lambda a: map_alerts.append(a),
    )

    # Default (both checkboxes OFF): party advises without writing party_command.r10, map does NOT auto-click
    p_adv = engine.poll_party_and_bonus()
    assert p_adv is not None and p_adv["applied"] is False
    assert any("穷追猛打" in x for x in p_adv["bonus_changes"])
    assert any("希露" in x for x in p_adv["party_changes"])
    assert not (bridge_dir / "party_command.r10").exists()
    assert engine.poll_quest_map() is None
    assert not (bridge_dir / "map_command.r10").exists()

    # Enable opt-in auto-party & auto-map: applies PartyBonus + fills empty slot ONCE (no ping-pong!), then clicks branch_type=10!
    engine.set_auto_party_enabled(True)
    p_adv2 = engine.poll_party_and_bonus()
    assert p_adv2 is not None and p_adv2["applied"] is True
    # Second poll on the same map_seq MUST NOT loop again!
    assert engine.poll_party_and_bonus() is None
    pcmd_lines = (bridge_dir / "party_command.r10").read_bytes().decode("gbk").splitlines()
    assert pcmd_lines[0] == "1" and pcmd_lines[1] == "2"
    assert pcmd_lines[2:5] == ["1", "0", "1"]       # g_partyBonus.SetUse(1, 0) -> 穷追猛打
    assert pcmd_lines[5:8] == ["2", "1", "c_sill"]  # g_party.SetCardIdAutoWithIndex(1, "c_sill")

    engine.set_auto_map_advance_enabled(True)
    m_res = engine.poll_quest_map()
    assert m_res is not None and m_res["auto_advanced"] is True
    assert (bridge_dir / "map_command.r10").read_text(encoding="ascii").splitlines() == ["1", "10"]
    (bridge_dir / "map_command.r10").unlink()

    # 2. Fork node (2 selectable choices): MUST STOP and emit fork alert, NEVER write map_command.r10!
    fork_map = "\n".join(
        [
            "MAP_HEADER\t2\t自由都市探索\t三岔口\t1",
            "SEL\t0\t1\t1\t1\tN03\t左路\t前往宝箱房间",
            "SEL\t1\t2\t1\t1\tN04\t右路\t直接挑战Boss",
            "END",
        ]
    )
    (bridge_dir / "map_state.r10").write_bytes((fork_map + "\n").encode("gbk"))
    m_fork = engine.poll_quest_map()
    assert m_fork is not None and m_fork["kind"] == "fork" and m_fork["auto_advanced"] is False
    assert len(map_alerts) == 1
    assert not (bridge_dir / "map_command.r10").exists()


def test_rance10_mid_battle_leader_swap_action_and_command(tmp_path: Path):
    bridge_dir = tmp_path / ".autorpg_bridge"
    bridge_dir.mkdir()
    # Boss battle with can_party_change=1 (col 11) and bench healer + fire weakness card
    tsv = "\n".join(
        [
            "HEADER\t20\t4\t1\t3\t8\t3\t0\t6\t15\t4\t1\t0",
            "ALLY\t2500\t8000\t1200\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0",
            "ENEMY\t魔人凯布利斯\t40000\t60000\t1500\t20\t0\t0\t20\t1\t1\t魔人",
            # Slot 0 already used its skill this turn
            "SKILL\t0\t0\t兰斯\t900\t101\t兰斯斩\t2\t0\t1\t100\t0\t1\t斩击\t0\t2\t1\t2.00\t0\t0\t0",
            "BENCH\tLv35 希露\tLv35 希露\t7\t1\t11\t720\t640",
            "BSK\tLv35 希露\t治疗术\t1\t1\t0\t50\t回复50%HP",
            "END",
        ]
    )
    (bridge_dir / "state.r10").write_bytes((tsv + "\n").encode("gbk"))
    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    assert adapter.attach() is True
    state = adapter.read_state()
    assert "战中更换领队已就绪" in state.extra_context
    swap_acts = [a for a in state.available_actions if a.category == "swap"]
    assert len(swap_acts) == 1
    assert swap_acts[0].action_id == "swap_p0_Lv35 希露"
    assert "★克制敌方弱点" in swap_acts[0].description
    assert "★带治疗" in swap_acts[0].description

    # Execute mid-battle swap -> writes kind=4 with GBK card_id
    assert adapter.execute(ActionCommand(reasoning="血线告急换上希露治疗", action_id=swap_acts[0].action_id)) is True
    cmd_lines = (bridge_dir / "command.r10").read_bytes().decode("gbk").splitlines()
    assert cmd_lines == ["20", "4", "0", "Lv35 希露"]


def test_rance10_battle_info_prebattle_start_and_mcp_world_control(tmp_path: Path):
    from core.mcp_service import BattleSessionService

    bridge_dir = tmp_path / ".autorpg_bridge"
    bridge_dir.mkdir()
    bi_tsv = "\n".join(
        [
            "BINFO_HEADER\t3\t魔人凯布利斯\t1\t6\t60000\t60000\t魔人\t1\t1\t7500\t8000",
            "ENEMY_ACT\t1\t901\t烈焰重斩\t全体高伤",
            "END",
        ]
    )
    (bridge_dir / "binfo_state.r10").write_bytes((bi_tsv + "\n").encode("gbk"))

    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    assert adapter.attach() is True
    svc = BattleSessionService()
    svc.attach_existing_adapter(adapter)

    world = svc.observe_world()
    assert world["phase"] == "battle_info"
    assert world["battle_info"]["enemy_name"] == "魔人凯布利斯"
    assert world["battle_info"]["is_boss"] is True
    assert world["battle_info"]["weak_point"] == "炎"

    # By default allow_world_actions=False blocks external MCP world mutations
    blocked = svc.advance_world(
        action="start_battle",
        seq=3,
        party_ops=[[1, 5, "1"]],
        auto_result=True,
        wait_seconds=0.0,
    )
    assert blocked["ok"] is False
    assert "allow_world_actions" in blocked["error"]
    assert not (bridge_dir / "binfo_command.r10").exists()

    # With allow_world_actions=True, advance_world executes normally
    svc_rw = BattleSessionService(allow_world_actions=True)
    svc_rw.attach_existing_adapter(adapter)
    res = svc_rw.advance_world(
        action="start_battle",
        seq=3,
        party_ops=[[1, 5, "1"], [2, 1, "Lv35 希露"]],
        auto_result=True,
        wait_seconds=0.0,
    )
    assert res["ok"] is True
    assert (bridge_dir / "auto_result.flag").exists()
    bcmd = (bridge_dir / "binfo_command.r10").read_bytes().decode("gbk").splitlines()
    assert bcmd == ["3", "1", "2", "1", "5", "1", "2", "1", "Lv35 希露"]


def test_rance10_action_proc_melee_ranged_text_cleanup_and_auto_skip_flag(tmp_path: Path):
    from adapters.rance10.adapter import _strip_r10_tags

    # Inline 'r' linebreak cleanup preserves English text
    assert _strip_r10_tags("魔法(1倍)r\u3000▼燃烧 20%r\u3000对魔法生物") == "魔法(1倍) ▼燃烧 20% 对魔法生物"
    assert _strip_r10_tags("我去侦察过了r这边这条路是安全的") == "我去侦察过了 这边这条路是安全的"
    assert _strip_r10_tags("Normal 100% rate") == "Normal 100% rate"

    bridge_dir = tmp_path / ".autorpg_bridge"
    bridge_dir.mkdir()
    tsv = "\n".join(
        [
            "HEADER\t1\t1\t0\t2\t3\t2\t0\t1\t0\t10\t0\t13",
            "ALLY\t20000\t20000\t5000\t30\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0",
            "ENEMY\t怪物杂兵\t13500\t13500\t1000\t0\t0\t0\t0\t1\t1\t怪物",
            # action_proc=3 -> 物理(近), action_proc=2 -> 物理(远), action_proc=4 -> 魔法
            "SKILL\t0\t0\tLv42 兰斯\t5800\t101\t突击－零－\t0\t1\t1\t100\t0\t0\t攻击(1倍)\t0\t3\t1\t1.00\t0\t0\t0",
            "SKILL\t1\t0\t荷鲁斯 超力\t4200\t102\t远程攻击\t1\t1\t1\t100\t0\t0\t攻击(1倍)(远程)r\u3000命中率 +25%\t5\t2\t1\t1.00\t0\t0\t0",
            "END",
        ]
    )
    (bridge_dir / "state.r10").write_bytes((tsv + "\n").encode("gbk"))
    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    assert adapter.attach() is True
    state = adapter.read_state()
    a0 = next(a for a in state.available_actions if a.action_id == "p0_s0")
    a1 = next(a for a in state.available_actions if a.action_id == "p1_s0")
    assert "物理(近)" in a0.description
    assert "ATK=5800" in a0.description
    assert "物理(远)" in a1.description
    assert "r " not in a1.description and "(远程) 命中率 +25%" in a1.description

    # Opt-in auto_skip_summary.flag lifecycle (OFF by default, removed on pause or close/detach)
    router = DecisionRouter(RoutingConfig(strategy="heuristic"), fast_model="deepseek-chat", smart_model="deepseek-chat")
    engine = BattleEngine(adapter=adapter, router=router, config=EngineConfig())
    assert not (bridge_dir / "auto_skip_summary.flag").exists()
    engine.set_auto_skip_summary_enabled(True)
    assert (bridge_dir / "auto_skip_summary.flag").exists()
    engine.set_paused(True)
    assert not (bridge_dir / "auto_skip_summary.flag").exists()
    engine.set_paused(False)
    assert (bridge_dir / "auto_skip_summary.flag").exists()
    adapter.close()
    assert not (bridge_dir / "auto_skip_summary.flag").exists()


def test_p0_pause_blocks_card_autopick_and_budget_halts_plugin_llm(tmp_path: Path):
    bridge_dir = tmp_path / ".autorpg_bridge"
    bridge_dir.mkdir()
    card_tsv = "\n".join(
        [
            "CARD_HEADER\t7\t1\t0\t12000\t12000\t3\t0\t0\t0",
            "CAND\t0\t希露\t::c種別通用\tRare\tOnFirst\t2\t0\t2\t800\t700\t::c参战",
            "CAND_SKILL\t0\t治疗术\t1\t1\t回复我方50%HP",
            "CAND\t1\t利萨斯士兵\t::c種別通用\tCommon\tNone\t1\t0\t1\t500\t400\t::c参战",
            "END",
        ]
    )
    (bridge_dir / "card_select.r10").write_bytes((card_tsv + "\n").encode("gbk"))

    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    assert adapter.attach() is True
    router = DecisionRouter(RoutingConfig(strategy="heuristic"), fast_model="deepseek-chat", smart_model="deepseek-chat")
    engine = BattleEngine(
        adapter=adapter,
        router=router,
        config=EngineConfig(enable_auto_pick_card=True, max_session_tokens=100),
    )

    # 1. When paused (F8), poll_card_selection MUST NOT write card_command.r10 even if enable_auto_pick_card=True
    engine.set_paused(True)
    adv = engine.poll_card_selection()
    assert adv is not None
    assert adv["auto_picked"] is False
    assert not (bridge_dir / "card_command.r10").exists()

    # 2. Exceeding session token budget halts LLM calls in review & plugin automation
    engine.usage_tracker.record(
        model="deepseek-chat",
        usage=TokenUsage(prompt_tokens=120, completion_tokens=20, total_tokens=140),
    )
    assert engine.check_llm_budget() is False
    assert engine.halt_reason is not None


def test_p0_unique_battle_id_per_encounter_and_plugin_toggle_decoupling(tmp_path: Path):
    bridge_dir = tmp_path / ".autorpg_bridge"
    bridge_dir.mkdir()

    def write_battle(seq: int, turn: int) -> None:
        tsv = "\n".join(
            [
                f"HEADER\t{seq}\t{turn}\t0\t3\t5\t2\t0\t1\t0\t10\t0\t0",
                "ALLY\t10000\t10000\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0",
                "ENEMY\t哈尼\t5000\t5000\t500\t0\t0\t0\t0\t1\t1\t怪物",
                "SKILL\t0\t0\t兰斯\t2000\t101\t突击\t0\t1\t1\t100\t0\t0\t攻击\t0\t3\t1\t1.00\t0\t0\t0",
                "END",
            ]
        )
        (bridge_dir / "state.r10").write_bytes((tsv + "\n").encode("gbk"))

    adapter = Rance10BridgeAdapter(bridge_dir=bridge_dir)
    assert adapter.attach() is True

    # Battle 1 (turn 1 -> turn 2 keeps same battle_id)
    write_battle(seq=1, turn=1)
    s1 = adapter.read_state()
    write_battle(seq=2, turn=2)
    s2 = adapter.read_state()
    assert s1.battle_id == s2.battle_id

    # Leave battle -> enter Battle 2 against the exact same enemy ("哈尼") -> MUST get new battle_id
    (bridge_dir / "state.r10").unlink()
    assert adapter.is_in_battle() is False
    write_battle(seq=3, turn=1)
    s3 = adapter.read_state()
    assert s3.battle_id != s1.battle_id

    # Capability-driven decoupling: MockRPG exposes zero world toggles; Rance10 exposes 4 opt-in toggles
    mock_adapter = MockRPGAdapter(boss_battle=False)
    assert mock_adapter.get_automation_toggles() == []
    r10_toggles = adapter.get_automation_toggles()
    assert [t.key for t in r10_toggles] == [
        "enable_auto_pick_card",
        "enable_auto_map_advance",
        "enable_auto_party",
        "enable_auto_skip_summary",
    ]
    router = DecisionRouter(RoutingConfig(strategy="heuristic"), fast_model="deepseek-chat", smart_model="deepseek-chat")
    engine = BattleEngine(adapter=adapter, router=router, config=EngineConfig())
    engine.set_adapter_toggle("enable_auto_pick_card", True)
    assert engine.config.enable_auto_pick_card is True
    engine.set_adapter_toggle("nonexistent_toggle", True)
    assert not hasattr(engine.config, "nonexistent_toggle")

