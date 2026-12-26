"""AIN v12 Battle & Combat-Loop Hook Patcher for Rance 10 (AliceSoft System 4.3).

Appends observation + dispatch functions to `Rance10.ain` using the engine's
built-in HLLs (`SystemService`, `FileOperation`, `TextFile`, `String`, `Array`)
and installs 16 byte-verified 6-byte trampolines covering the Rance 10 combat &
build loop:
  - In-battle (3):
      1. `SceneBattle@0` -> capture active `SceneBattle` instance
      2. `BattleSkillSelector@SetControlEnable` -> dump full battle state on unlock,
         write IDLE on lock
      3. `view::Update` -> poll `.autorpg_bridge/*.r10` commands and dispatch native
         in-battle skill/defence/end-turn/leader-swap & opt-in build/map commands
  - Post-battle result & treasure card selection (4):
      4. `SceneBattleResult@0` -> capture result scene (overkill %, treasure %, auto-advance)
      5. `SceneGetCard@0` -> capture card-selection scene
      6. `SceneGetCard@Run` -> dump candidate cards & party lineup
      7. `CardPopup@Run` / popup dismiss hook (opt-in when `auto_result.flag` is active)
  - Quest map, PartyBonus & Formation (5):
      8. `SceneQuestMap@0` -> capture map scene
      9. `SceneQuestMap@Update` / node readiness -> dump selectable routes (forks always pause)
     10. `SceneBattleInformation@0` / pre-battle preview -> dump upcoming enemy & Battle Start
     11. `PartyBonus` / `Party` sync hooks -> apply opt-in bonus toggles & leader formation
     12. Mid-battle leader swap (`PartyChange`) support when unlocked
  - Opt-in seen-event skip (4):
     13-15. `SceneSummary` hooks -> strictly dormant unless `auto_skip_summary.flag` exists
     16. `SceneAdv@0` hook -> read-only message skip (`g_已读消息 != 0` & `!g_replayFlag.IsActive`)
         for seen ADV cutscenes without SummaryData or when SummaryMode is OFF, strictly gated
         by `auto_skip_summary.flag` and never skipping unread text or choices.

Safety guarantees:
  - Every trampoline validates exact original bytes before patching.
  - All appended globals use `group_index = -1` (excluded from save files).
  - All existing function/global/string indices and code addresses stay intact.
  - Idempotent: re-patching an already-patched AIN is detected cleanly.
  - All non-battle writes (card pick, map advance, party/bonus, seen-event skip) are
    opt-in and gated by runtime flags / F8 pause state.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from adapters.rance10.ain_parser import (
    AIN_ARRAY,
    AIN_BOOL,
    AIN_FLOAT,
    AIN_INT,
    AIN_STRING,
    AIN_STRUCT,
    AIN_VOID,
    AinFile,
    AinType,
    parse_ain_bytes,
)

# AIN v12 opcodes (verified against nunuhara/libsys4 instructions.h/c & Rance10.ain)
OP_PUSH = 0
OP_POP = 1
OP_REF = 2
OP_NOT = 7
OP_ADD = 9
OP_SUB = 10
OP_LT = 19
OP_GT = 20
OP_LTE = 21
OP_GTE = 22
OP_NOTE = 23
OP_EQUALE = 24
OP_ASSIGN = 25
OP_DUP2 = 41
OP_JUMP = 44
OP_IFZ = 45
OP_IFNZ = 46
OP_RETURN = 47
OP_CALLFUNC = 48
OP_INC = 49
OP_S_PUSH = 65
OP_S_ADD = 67
OP_S_ASSIGN = 68
OP_CALLHLL = 90
OP_PUSHSTRUCTPAGE = 91
OP_CALLMETHOD = 92
OP_FUNC = 97
OP_SWAP = 102
OP_DELETE = 119
OP_A_REF = 121
OP_DUP = 122
OP_SP_INC = 124
OP_ENDFUNC = 126
OP_PUSHGLOBALPAGE = 4
OP_PUSHLOCALPAGE = 5

# Strict whitelist of AIN v12 opcodes permitted in appended AutoRPG bytecode: opcode -> nr_i32_args
ALLOWED_PATCH_OPCODES: Dict[int, int] = {
    OP_PUSH: 1,
    OP_POP: 0,
    OP_REF: 0,
    OP_PUSHGLOBALPAGE: 0,
    OP_PUSHLOCALPAGE: 0,
    OP_NOT: 0,
    OP_ADD: 0,
    OP_SUB: 0,
    OP_LT: 0,
    OP_GT: 0,
    OP_LTE: 0,
    OP_GTE: 0,
    OP_NOTE: 0,
    OP_EQUALE: 0,
    OP_ASSIGN: 0,
    OP_DUP2: 0,
    OP_JUMP: 1,
    OP_IFZ: 1,
    OP_IFNZ: 1,
    OP_RETURN: 0,
    OP_CALLFUNC: 1,
    OP_INC: 0,
    OP_S_PUSH: 1,
    OP_S_ADD: 0,
    OP_S_ASSIGN: 0,
    OP_CALLHLL: 3,
    OP_PUSHSTRUCTPAGE: 0,
    OP_CALLMETHOD: 1,
    OP_FUNC: 1,
    OP_SWAP: 0,
    OP_DELETE: 0,
    OP_A_REF: 0,
    OP_DUP: 0,
    OP_SP_INC: 0,
    OP_ENDFUNC: 1,
}


def verify_patched_code_whitelist(
    appended_code: bytes,
    base_addr: int,
    total_code_len: int,
) -> Dict[str, int]:
    """Decode every instruction in `appended_code` and verify whitelist compliance & jump bounds."""
    pc = 0
    end = len(appended_code)
    insn_count = 0
    func_count = 0
    endfunc_count = 0
    while pc < end:
        if pc + 2 > end:
            raise RuntimeError(f"Truncated opcode at appended offset 0x{pc:x}")
        op = struct.unpack_from("<H", appended_code, pc)[0]
        if op not in ALLOWED_PATCH_OPCODES:
            raise RuntimeError(
                f"Disallowed opcode {op} (0x{op:04x}) at appended addr 0x{base_addr + pc:x}"
            )
        nargs = ALLOWED_PATCH_OPCODES[op]
        step = 2 + 4 * nargs
        if pc + step > end:
            raise RuntimeError(f"Truncated operand for opcode {op} at appended offset 0x{pc:x}")
        if op in (OP_JUMP, OP_IFZ, OP_IFNZ):
            target = struct.unpack_from("<i", appended_code, pc + 2)[0]
            if target < 0 or target >= total_code_len:
                raise RuntimeError(
                    f"Out-of-bounds jump target 0x{target:x} at appended addr 0x{base_addr + pc:x}"
                )
        elif op == OP_FUNC:
            func_count += 1
        elif op == OP_ENDFUNC:
            endfunc_count += 1
        pc += step
        insn_count += 1
    if func_count != endfunc_count:
        raise RuntimeError(
            f"Mismatched FUNC/ENDFUNC count in appended code: {func_count} vs {endfunc_count}"
        )
    return {
        "instructions": insn_count,
        "functions": func_count,
        "bytes": end,
    }


AIN_REF_STRUCT = 21
PATCH_MARKER_FUNC = "AutoRPG_OnAdvSkipFrame"
LEGACY_PATCH_MARKER_FUNCS = (
    "AutoRPG_DumpState",
    "AutoRPG_DumpCardSelect",
    "AutoRPG_FloatToStr",
    "AutoRPG_OnResultFrame",
    "AutoRPG_DumpResult",
    "AutoRPG_OnMapFrame",
    "AutoRPG_OnMapFrameV2",
    "AutoRPG_OnBInfoFrame",
    "AutoRPG_OnPopupFrame",
)


@dataclass
class _VarSpec:
    name: str
    var_type: AinType


class _CodeBuilder:
    """Small label-aware AIN v12 bytecode assembler."""

    def __init__(self, base_addr: int) -> None:
        self.base_addr = base_addr
        self.buf = bytearray()
        self.labels: Dict[str, int] = {}
        self.fixups: List[Tuple[int, str]] = []

    @property
    def pc(self) -> int:
        return self.base_addr + len(self.buf)

    def label(self, name: str) -> int:
        if name in self.labels:
            raise ValueError(f"Duplicate AIN bytecode label: {name}")
        addr = self.pc
        self.labels[name] = addr
        return addr

    def emit(self, op: int, *args: int) -> None:
        self.buf += struct.pack("<H", op)
        for a in args:
            self.buf += struct.pack("<i", a)

    def emit_jump(self, op: int, label_name: str) -> None:
        self.buf += struct.pack("<H", op)
        self.fixups.append((len(self.buf), label_name))
        self.buf += struct.pack("<i", 0)

    def finalize(self) -> bytes:
        for offset, label_name in self.fixups:
            if label_name not in self.labels:
                raise KeyError(f"Unresolved AIN bytecode label: {label_name}")
            struct.pack_into("<i", self.buf, offset, self.labels[label_name])
        return bytes(self.buf)


def _pack_type(t: AinType) -> bytes:
    out = bytearray(struct.pack("<iii", t.data, t.struc, t.rank))
    if t.rank and t.array_type is not None:
        out += _pack_type(t.array_type)
    return bytes(out)


def _pack_local_var(v: _VarSpec, enc: str = "gbk") -> bytes:
    # AIN v12 local var: name, name2 (empty), AinType, has_initval=0
    return v.name.encode(enc) + b"\x00\x00" + _pack_type(v.var_type) + struct.pack("<i", 0)


def _pack_global_var(name: str, vtype: AinType, group_index: int = -1, enc: str = "gbk") -> bytes:
    # AIN v12 global var: name, name2 (empty), AinType, group_index
    return name.encode(enc) + b"\x00\x00" + _pack_type(vtype) + struct.pack("<i", group_index)


def _pack_func_entry(
    address: int,
    name: str,
    ret_type: AinType,
    nr_args: int,
    local_vars: List[_VarSpec],
    enc: str = "gbk",
) -> bytes:
    out = bytearray()
    out += struct.pack("<i", address)
    out += name.encode(enc) + b"\x00"
    out += _pack_type(ret_type)
    out += struct.pack("<iiii", nr_args, len(local_vars), 0, 0)  # is_lambda=0, crc=0
    for lv in local_vars:
        out += _pack_local_var(lv, enc=enc)
    return bytes(out)


class _SymbolTable:
    """Resolves all required Rance 10 AIN symbols dynamically by name."""

    def __init__(self, ain: AinFile) -> None:
        self.ain = ain
        self.struct_idx: Dict[str, int] = {s.name: s.index for s in ain.structures}
        self.struct_by_name = {s.name: s for s in ain.structures}
        self.global_idx: Dict[str, int] = {g.name: g.index for g in ain.globals}
        self.hll_idx: Dict[str, int] = {h.name: h.index for h in ain.hll_libraries}
        self.hll_fn_idx: Dict[Tuple[str, str], int] = {}
        for lib in ain.hll_libraries:
            for fi, fn in enumerate(lib.functions):
                # Keep first overload by default; disambiguate explicitly when needed
                self.hll_fn_idx.setdefault((lib.name, fn.name), fi)

        self.funcs_by_name: Dict[str, List[int]] = {}
        for fn in ain.functions:
            self.funcs_by_name.setdefault(fn.name, []).append(fn.index)

    def st(self, name: str) -> int:
        if name not in self.struct_idx:
            raise ValueError(f"Required Rance 10 struct not found in AIN: {name}")
        return self.struct_idx[name]

    def member(self, struct_name: str, member_name: str) -> int:
        s = self.struct_by_name.get(struct_name)
        if s is None:
            raise ValueError(f"Struct not found: {struct_name}")
        for m in s.members:
            if m.name == member_name:
                return m.index
        raise ValueError(f"Member {struct_name}.{member_name} not found")

    def glob(self, name: str) -> int:
        if name not in self.global_idx:
            raise ValueError(f"Required Rance 10 global not found in AIN: {name}")
        return self.global_idx[name]

    def fn(self, name: str, nr_args: Optional[int] = None, first_arg_type: Optional[int] = None) -> int:
        cands = self.funcs_by_name.get(name, [])
        if not cands:
            raise ValueError(f"Required Rance 10 function not found in AIN: {name}")
        for idx in cands:
            f = self.ain.functions[idx]
            if nr_args is not None and f.nr_args != nr_args:
                continue
            if first_arg_type is not None and (not f.vars or f.vars[0].var_type.data != first_arg_type):
                continue
            return idx
        raise ValueError(f"No matching overload for {name} (nr_args={nr_args}, first_arg_type={first_arg_type})")

    def hll(self, lib_name: str, fn_name: str, nr_args: Optional[int] = None) -> Tuple[int, int]:
        if lib_name not in self.hll_idx:
            raise ValueError(f"Required HLL library not found: {lib_name}")
        li = self.hll_idx[lib_name]
        lib = self.ain.hll_libraries[li]
        for fi, f in enumerate(lib.functions):
            if f.name == fn_name and (nr_args is None or len(f.arg_names) == nr_args):
                return li, fi
        raise ValueError(f"Required HLL function not found: {lib_name}.{fn_name}(nr_args={nr_args})")


def is_battle_hook_installed(plain: bytes) -> bool:
    """Return True if AutoRPG battle hook functions are already present in plain AIN bytes."""
    ain = parse_ain_bytes(plain)
    return any(fn.name == PATCH_MARKER_FUNC for fn in ain.functions)


def patch_rance10_battle_hooks(plain: bytes) -> Tuple[bytes, Dict[str, object]]:
    """Patch plain (decompressed) Rance10.ain bytes with AutoRPG battle hooks.

    Idempotent: if already patched with current version, returns `(plain, {"already_patched": True})`.
    """
    ain = parse_ain_bytes(plain)
    existing_names = {fn.name for fn in ain.functions}
    if PATCH_MARKER_FUNC in existing_names:
        return plain, {"already_patched": True}
    if any(m in existing_names for m in LEGACY_PATCH_MARKER_FUNCS):
        raise ValueError(
            "Rance10.ain contains an older AutoRPG hook version; restore from Rance10.ain.autorpg.bak first."
        )

    sym = _SymbolTable(ain)
    enc = ain.encoding

    # ---- Locate original sections ----
    for sec in ("CODE", "FUNC", "GLOB", "STR0"):
        if sec not in ain.sections:
            raise ValueError(f"Required AIN section missing: {sec}")
    code_sec_start, code_sec_end = ain.sections["CODE"]
    orig_code = bytearray(plain[code_sec_start + 8 : code_sec_end])
    orig_code_len = len(orig_code)

    str0_start, str0_end = ain.sections["STR0"]
    orig_str_count = struct.unpack_from("<i", plain, str0_start + 4)[0]

    # ---- String table additions ----
    added_strings: List[bytes] = []
    str_cache: Dict[str, int] = {}

    def s_idx(text: str) -> int:
        if text not in str_cache:
            str_cache[text] = orig_str_count + len(added_strings)
            added_strings.append(text.encode(enc) + b"\x00")
        return str_cache[text]

    S_EMPTY = s_idx("")
    S_DIR_REL = s_idx(".autorpg_bridge\\")
    S_STATE_TMP = s_idx("state.tmp")
    S_STATE_FILE = s_idx("state.r10")
    S_CMD_FILE = s_idx("command.r10")
    S_TAB = s_idx("\t")
    S_NL = s_idx("\n")
    S_CR = s_idx("\r")
    S_SPACE = s_idx(" ")
    S_HEADER = s_idx("HEADER\t")
    S_ALLY = s_idx("ALLY\t")
    S_ENEMY = s_idx("ENEMY\t")
    S_ENEMY_ACT = s_idx("ENEMY_ACT\t")
    S_BUFF = s_idx("BUFF\t")
    S_DEBUFF = s_idx("DEBUFF\t")
    S_BONUS = s_idx("BONUS\t")
    S_CP_BONUS = s_idx("CP_BONUS\t")
    S_SKILL = s_idx("SKILL\t")
    S_LOG = s_idx("LOG\t")
    S_IDLE = s_idx("IDLE\t")
    S_END = s_idx("END\n")
    S_CARD_TMP = s_idx("card_select.tmp")
    S_CARD_FILE = s_idx("card_select.r10")
    S_CARD_CMD = s_idx("card_command.r10")
    S_CARD_HDR = s_idx("CARD_HEADER\t")
    S_CARD_CAND = s_idx("CAND\t")
    S_CARD_SKILL = s_idx("CAND_SKILL\t")
    S_PARTY_CARD = s_idx("PARTY_CARD\t")
    S_CARD_IDLE = s_idx("CARD_IDLE\t")
    S_AUTO_RES_FLAG = s_idx("auto_result.flag")
    S_AUTO_SKIP_FLAG = s_idx("auto_skip_summary.flag")
    S_RES_TMP = s_idx("result.tmp")
    S_RES_FILE = s_idx("result.r10")
    S_RESULT = s_idx("RESULT\t")
    S_MAP_TMP = s_idx("map_state.tmp")
    S_MAP_FILE = s_idx("map_state.r10")
    S_MAP_CMD = s_idx("map_command.r10")
    S_MAP_HDR = s_idx("MAP_HEADER\t")
    S_MAP_SEL = s_idx("SEL\t")
    S_MAP_IDLE = s_idx("MAP_IDLE\t")
    S_ADV_ELEM = s_idx("ADV_ELEM\t")
    S_PARTY_TMP = s_idx("party_state.tmp")
    S_PARTY_FILE = s_idx("party_state.r10")
    S_PARTY_CMD = s_idx("party_command.r10")
    S_PARTY_HDR = s_idx("PARTY_HEADER\t")
    S_PB = s_idx("PB\t")
    S_SLOT = s_idx("SLOT\t")
    S_POOL = s_idx("POOL\t")
    S_PSK = s_idx("PSK\t")
    S_BENCH = s_idx("BENCH\t")
    S_BSK = s_idx("BSK\t")
    S_BINFO_TMP = s_idx("binfo_state.tmp")
    S_BINFO_FILE = s_idx("binfo_state.r10")
    S_BINFO_CMD = s_idx("binfo_command.r10")
    S_BINFO_HDR = s_idx("BINFO_HEADER\t")
    S_BINFO_IDLE = s_idx("BINFO_IDLE\t")

    # ---- Global table additions (group_index = -1 -> excluded from save data!) ----
    orig_glob_count = len(ain.globals)
    G_BATTLE = orig_glob_count + 0
    G_WAITING = orig_glob_count + 1
    G_SEQ = orig_glob_count + 2
    G_TICK = orig_glob_count + 3
    G_DIR = orig_glob_count + 4
    G_GETCARD = orig_glob_count + 5
    G_CARD_WAIT = orig_glob_count + 6
    G_CARD_SEQ = orig_glob_count + 7
    G_CARD_TICK = orig_glob_count + 8
    G_RESULT = orig_glob_count + 9
    G_RES_TICK = orig_glob_count + 10
    G_RES_SEQ = orig_glob_count + 11
    G_RES_DUMPED = orig_glob_count + 12
    G_QUESTMAP = orig_glob_count + 13
    G_MAP_WAIT = orig_glob_count + 14
    G_MAP_SEQ = orig_glob_count + 15
    G_MAP_TICK = orig_glob_count + 16
    G_BINFO = orig_glob_count + 17
    G_BINFO_WAIT = orig_glob_count + 18
    G_BINFO_SEQ = orig_glob_count + 19
    G_BINFO_TICK = orig_glob_count + 20
    G_NEWCARD = orig_glob_count + 21
    G_NEWCARD_TICK = orig_glob_count + 22
    G_MAPCARD = orig_glob_count + 23
    G_MAPCARD_TICK = orig_glob_count + 24
    G_SUMMARY = orig_glob_count + 25
    G_SUMMARY_TICK = orig_glob_count + 26
    G_ADV = orig_glob_count + 27
    G_ADV_TICK = orig_glob_count + 28
    G_ADV_AUTOSKIP = orig_glob_count + 29
    NUM_ADDED_GLOBALS = 30

    ST_SCENE_BATTLE = sym.st("SceneBattle")
    ST_SCENE_BINFO = sym.st("SceneBattleInformation")
    ST_SCENE_RESULT = sym.st("SceneBattleResult")
    ST_SCENE_GETCARD = sym.st("SceneGetCard")
    ST_SCENE_QUESTMAP = sym.st("SceneQuestMap")
    ST_SCENE_NEWCARD = sym.st("ScenePlayerDetailNewCard")
    ST_SCENE_MAPCARD = sym.st("SceneQuestMapGetCardDialog")
    ST_SCENE_SUMMARY = sym.st("SceneSummary")
    ST_SCENE_ADV = sym.st("SceneAdv")
    ST_QUEST = sym.st("Quest")
    ST_QM_OBJECT = sym.st("QuestMapObject")
    ST_QM_PARAM = sym.st("QuestMapParamAccessor")
    ST_QM_SELECTION = sym.st("QuestMapSelection")
    ST_ORG_CARD_COL = sym.st("OrganizationCardCollection")
    ST_GETCARD_VIEW = sym.st("GetCardView")
    ST_BATTLE_PLAYER = sym.st("BattlePlayer")
    ST_COMMON_STATUS = sym.st("CommonStatus")
    ST_ACTION_POINT = sym.st("ActionPoint")
    ST_BATTLE_ROUND = sym.st("BattleRound")
    ST_ATTACK_COMBO = sym.st("AttackCombo")
    ST_AEGIS_GROUP = sym.st("AegisEffectGroup")
    ST_AEGIS_EFFECT = sym.st("AegisEffect")
    ST_BAD_GROUP = sym.st("BadConditionGroup")
    ST_BAD_COND = sym.st("BadCondition")
    ST_ENEMY_ACT_COL = sym.st("EnemyActionCollection")
    ST_ENEMY_ACT = sym.st("EnemyAction")
    ST_ENEMY_SK_COL = sym.st("EnemySkillActionCollection")
    ST_ENEMY_SK = sym.st("EnemySkillAction")
    ST_PLAYER_SKILL = sym.st("PlayerSkill")
    ST_SKILL_EFFECT_COL = sym.st("PlayerSkillEffectCollection")
    ST_LEADER_CARD = sym.st("LeaderCard")
    ST_PLAYER_CARD = sym.st("PlayerCard")
    ST_PARTY_BONUS = sym.st("PartyBonus")
    ST_CP_BONUS = sym.st("ClearPointBonus")
    ST_SKILL_AP_COST = sym.st("SkillApCost")
    ST_SKILL_COUNTER = sym.st("SkillCounterValueCollection")
    ST_BATTLE_LOG_COL = sym.st("BattleLogCollection")
    ST_BATTLE_LOG_LINE = sym.st("BattleLogLine")
    ST_BATTLE_LOG = sym.st("BattleLog")
    ST_PARTY_CHANGE_ROUND = sym.st("PartyChangeRound")

    added_globals_bytes = b"".join(
        [
            _pack_global_var("g_autorpg_battle", AinType(AIN_REF_STRUCT, ST_SCENE_BATTLE, 0), -1, enc),
            _pack_global_var("g_autorpg_waiting", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_seq", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_tick", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_dir", AinType(AIN_STRING, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_getcard", AinType(AIN_REF_STRUCT, ST_SCENE_GETCARD, 0), -1, enc),
            _pack_global_var("g_autorpg_card_waiting", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_card_seq", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_card_tick", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_result", AinType(AIN_REF_STRUCT, ST_SCENE_RESULT, 0), -1, enc),
            _pack_global_var("g_autorpg_res_tick", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_res_seq", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_res_dumped", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_questmap", AinType(AIN_REF_STRUCT, ST_SCENE_QUESTMAP, 0), -1, enc),
            _pack_global_var("g_autorpg_map_waiting", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_map_seq", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_map_tick", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_binfo", AinType(AIN_REF_STRUCT, ST_SCENE_BINFO, 0), -1, enc),
            _pack_global_var("g_autorpg_binfo_waiting", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_binfo_seq", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_binfo_tick", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_newcard", AinType(AIN_REF_STRUCT, ST_SCENE_NEWCARD, 0), -1, enc),
            _pack_global_var("g_autorpg_newcard_tick", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_mapcard", AinType(AIN_REF_STRUCT, ST_SCENE_MAPCARD, 0), -1, enc),
            _pack_global_var("g_autorpg_mapcard_tick", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_summary", AinType(AIN_REF_STRUCT, ST_SCENE_SUMMARY, 0), -1, enc),
            _pack_global_var("g_autorpg_summary_tick", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_adv", AinType(AIN_REF_STRUCT, ST_SCENE_ADV, 0), -1, enc),
            _pack_global_var("g_autorpg_adv_tick", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_adv_autoskip", AinType(AIN_INT, -1, 0), -1, enc),
        ]
    )

    # ---- Existing symbols ----
    G_PARTY = sym.glob("g_party")
    G_PLAYER_CARD = sym.glob("g_playerCard")
    G_PARTY_BONUS = sym.glob("g_partyBonus")
    G_COMMON_PARAM = sym.glob("g_playerCommonParam")
    G_CP_BONUS = sym.glob("g_clearPointBonus")
    G_ENEMY = sym.glob("g_enemy")
    G_BATTLE_CTX = sym.glob("g_battleContext")
    G_BATTLE_RESULT = sym.glob("g_battleResult")
    G_ADV_MSG_WIN = sym.glob("g_advMessageWindow")
    G_ADV_MODE = sym.glob("g_advMode")
    G_REPLAY_FLAG = sym.glob("g_replayFlag")
    G_MSG_IS_READ = sym.glob("message::detail::g_已读消息")
    G_MSG_WAIT_KEY = sym.glob("message::detail::g_bMessageWaitKey")

    HLL_SYS_GAMEFOLDER = sym.hll("SystemService", "GetGameFolderPath", 0)
    HLL_FO_EXIST = sym.hll("FileOperation", "ExistFile", 1)
    HLL_FO_DELETE = sym.hll("FileOperation", "DeleteFile", 1)
    HLL_FO_COPY = sym.hll("FileOperation", "CopyFile", 2)
    HLL_FO_MKDIR = sym.hll("FileOperation", "CreateFolder", 1)
    HLL_TF_CREATE = sym.hll("TextFile", "Create", 1)
    HLL_TF_CLOSE = sym.hll("TextFile", "Close", 0)
    HLL_TF_WRITE = sym.hll("TextFile", "Write", 1)
    HLL_TF_READALL = sym.hll("TextFile", "ReadAll", 2)
    HLL_STR_INT = sym.hll("String", "Int", 1)
    HLL_STR_EMPTY = sym.hll("String", "Empty", 1)
    HLL_STR_REPLACE = sym.hll("String", "Replace", 3)
    HLL_INT_STRING = sym.hll("Int", "String", 1)
    HLL_FLT_STRING = sym.hll("Float", "String", 2)
    HLL_ARR_FREE = sym.hll("Array", "Free", 1)
    HLL_ARR_NUMOF = sym.hll("Array", "Numof", 1)
    HLL_ARR_AT = sym.hll("Array", "At", 2)

    FN_SPLIT_TOKEN = sym.fn("splitToken", nr_args=4)
    FN_SB_CTOR = sym.fn("SceneBattle@0", nr_args=2)
    FN_SB_INIT2 = sym.fn("SceneBattle@2", nr_args=0)
    FN_SB_ON_CLICK_SKILL = sym.fn("SceneBattle@OnClickSkill", nr_args=2)
    FN_SB_ON_CLICK_DEFENCE = sym.fn("SceneBattle@OnClickDefence", nr_args=0)
    FN_SB_POST_TURN = sym.fn("SceneBattle@ProcessPostPlayerTurn", nr_args=0)
    FN_SEL_SET_CTRL = sym.fn("BattleSkillSelector@SetControlEnable", nr_args=1)
    FN_VIEW_UPDATE = sym.fn("view::Update", nr_args=0)
    FN_VIEW_UPDATE_IMPL = sym.fn("view::detail::View_Update", nr_args=3)
    FN_SS_IS_FINISH = sym.fn("SceneStack@IsFinish::get", nr_args=0)
    FN_SS_IS_ACTIVE = sym.fn("SceneStack@IsActive::get", nr_args=0)

    FN_BC_ROUND = sym.fn("BattleContext@Round::get", nr_args=0)
    FN_BC_AP = sym.fn("BattleContext@Ap::get", nr_args=0)
    FN_BC_COMBO = sym.fn("BattleContext@Combo::get", nr_args=0)
    FN_BC_GET_PLAYER = sym.fn("BattleContext@GetPlayer", nr_args=1)
    FN_BC_LOGS = sym.fn("BattleContext@Logs::get", nr_args=0)
    FN_BC_PARTY_CHG = sym.fn("BattleContext@PartyChangeRound::get", nr_args=0)
    FN_PCR_IS_ENABLE = sym.fn("PartyChangeRound@IsEnable::get", nr_args=0)
    FN_PCR_ROUND = sym.fn("PartyChangeRound@Round::get", nr_args=0)
    FN_PCR_SET_CHANGED = sym.fn("PartyChangeRound@IsChanged::set", nr_args=1)
    FN_SEL_RESET_CARD = sym.fn("BattleSkillSelector@ResetCard", nr_args=0)
    FN_SEL_UPDATE_SEL = sym.fn("BattleSkillSelector@UpdateSelectable", nr_args=0)
    FN_CS_ERASE_HASTE = sym.fn("CardSwitcher::EraseLeaderHastleNotAvailable", nr_args=0)

    FN_ROUND_VAL = sym.fn("BattleRound@Value::get", nr_args=0)
    FN_AP_VAL = sym.fn("ActionPoint@Value::get", nr_args=0)
    FN_AP_MAX = sym.fn("ActionPoint@MaxRecoverPoint::get", nr_args=0)
    FN_AP_RECOV = sym.fn("ActionPoint@GetRecoverPoint", nr_args=0)
    FN_COMBO_VAL = sym.fn("AttackCombo@Value::get", nr_args=0)

    FN_BP_ON_BATTLE_STATUS = sym.fn("BattlePlayer@OnBattleStatus::get", nr_args=0)
    FN_BP_PLAYER_STATUS = sym.fn("BattlePlayer@GetPlayerOnBattleStatus", nr_args=0)
    FN_BP_AEGIS = sym.fn("BattlePlayer@AegisEffects::get", nr_args=0)
    FN_BP_BAD = sym.fn("BattlePlayer@BadConditions::get", nr_args=0)

    FN_AEGIS_COUNT = sym.fn("AegisEffectGroup@GetCount", nr_args=0)
    FN_AEGIS_GET = sym.fn("AegisEffectGroup@GetInstance", nr_args=1, first_arg_type=AIN_INT)
    FN_AE_NAME = sym.fn("AegisEffect@Name::get", nr_args=0)
    FN_AE_DESC = sym.fn("AegisEffect@Desc::get", nr_args=0)
    FN_AE_ROUND = sym.fn("AegisEffect@AliveRound::get", nr_args=0)

    FN_BAD_COUNT = sym.fn("BadConditionGroup@GetCount", nr_args=0)
    FN_BAD_GET = sym.fn("BadConditionGroup@Get", nr_args=1)
    FN_BC_NAME = sym.fn("BadCondition@Name::get", nr_args=0)
    FN_BC_ROUND_GET = sym.fn("BadCondition@Round::get", nr_args=0)

    FN_PARTY_HP = sym.fn("Party@Hp::get", nr_args=0)
    FN_PARTY_TOTAL_HP = sym.fn("Party@TotalHp::get", nr_args=0)
    FN_PARTY_AVAIL_CNT = sym.fn("Party@GetAvailableCount", nr_args=0)
    FN_PARTY_GET_LEADER = sym.fn("Party@GetLeader", nr_args=1)
    FN_PARTY_FIND_CARD = sym.fn("Party@FindIndexFromCardId", nr_args=1)
    FN_PARTY_SET_AUTO = sym.fn("Party@SetCardIdAutoWithIndex", nr_args=2)
    FN_PARTY_SET_AVAIL_CNT = sym.fn("Party@SetAvailableCount", nr_args=1)
    FN_PARTY_RECALC = sym.fn("Party@RecalcStatus", nr_args=0)

    FN_CARD_ID = sym.fn("PlayerCard@Id::get", nr_args=0)
    FN_IS_ORG_CARD = sym.fn("isOrganizableCard", nr_args=1, first_arg_type=AIN_REF_STRUCT)
    FN_IS_ORG_CARD_ID = sym.fn("isOrganizableCard", nr_args=1, first_arg_type=AIN_STRING)

    FN_LEADER_IS_EXIST = sym.fn("LeaderCard@IsExist", nr_args=0)
    FN_LEADER_CARD_ID = sym.fn("LeaderCard@CardId::get", nr_args=0)
    FN_LEADER_CARD_INST = sym.fn("LeaderCard@CardInstance::get", nr_args=0)
    FN_LEADER_STATUS = sym.fn("LeaderCard@Status::get", nr_args=0)
    FN_CS_ATK_GET = sym.fn("CommonStatus@Atk::get", nr_args=0)
    FN_LEADER_SKILLS = sym.fn("LeaderCard@Skills::get", nr_args=0)
    FN_LEADER_SKILL_CNT = sym.fn("LeaderCard@SkillCount::get", nr_args=0)
    FN_SC_IS_USED = sym.fn("SkillCounterValueCollection@IsUsed", nr_args=1)

    FN_CARD_VIEW_NAME = sym.fn("PlayerCard@ViewName::get", nr_args=0)
    FN_CARD_ATK = sym.fn("PlayerCard@Atk::get", nr_args=0)
    FN_CARD_TOTAL_HP = sym.fn("PlayerCard@GetTotalHp", nr_args=0)
    FN_CARD_TOTAL_ATK = sym.fn("PlayerCard@GetTotalAtk", nr_args=0)
    FN_CARD_STAR = sym.fn("PlayerCard@GetStar", nr_args=0)
    FN_CARD_COUNT = sym.fn("PlayerCard@Count::get", nr_args=0)
    FN_CARD_ORG_ID = sym.fn("PlayerCard@OrganizationId::get", nr_args=0)
    FN_CARD_TYPE_STR = sym.fn("PlayerCard@GetTypeString", nr_args=0)
    FN_CARD_EVENT_STR = sym.fn("PlayerCard@GetOnGetEventTypeString", nr_args=0)
    FN_CARD_ELEMENT = sym.fn("PlayerCard@ElementType::get", nr_args=0)
    FN_CARD_SKILLS = sym.fn("PlayerCard@Skills::get", nr_args=0)
    FN_SKILL_COST_AP = sym.fn("PlayerSkill@CostAp::get", nr_args=0)

    FN_SGC_CTOR = sym.fn("SceneGetCard@0", nr_args=4)
    FN_SGC_INIT2 = sym.fn("SceneGetCard@2", nr_args=0)
    FN_SBR_CTOR = sym.fn("SceneBattleResult@0", nr_args=1)
    FN_SBR_INIT2 = sym.fn("SceneBattleResult@2", nr_args=0)
    FN_SBR_ONCLICK = sym.fn("SceneBattleResult@OnClick", nr_args=0)
    FN_SBI_RUN = sym.fn("SceneBattleInformation@Run", nr_args=0)
    FN_BIV_FADEIN = sym.fn("BattleInfoView@FadeIn", nr_args=0)
    FN_BIV_ONCLICK_START_ADD = sym.fn("BattleInfoView@OnClickStartEvent::add", nr_args=1)
    FN_SNC_ADDCLICK = sym.fn("ScenePlayerDetailNewCard@AddClickEvent", nr_args=0)
    FN_SNC_CLOSE = sym.fn("ScenePlayerDetailNewCard@Close", nr_args=0)
    FN_SMC_CTOR = sym.fn("SceneQuestMapGetCardDialog@0", nr_args=2)
    FN_SMC_INIT2 = sym.fn("SceneQuestMapGetCardDialog@2", nr_args=0)
    FN_SMC_CLOSE = sym.fn("SceneQuestMapGetCardDialog@Close", nr_args=0)
    FN_SSUM_CTOR = sym.fn("SceneSummary@0", nr_args=2)
    FN_SSUM_INIT2 = sym.fn("SceneSummary@2", nr_args=0)
    FN_SSUM_EXIT = sym.fn("SceneSummary@Exit", nr_args=1)
    FN_SADV_CTOR = sym.fn("SceneAdv@0", nr_args=6)
    FN_SADV_INIT2 = sym.fn("SceneAdv@2", nr_args=0)
    FN_REPLAY_IS_ACTIVE = sym.fn("ReplayFlag@IsActive::get", nr_args=0)
    FN_MSG_SKIP_PERM = sym.fn("message::detail::IsMessageSkipPermission", nr_args=0)
    FN_MSG_SKIP_GET = sym.fn("message::detail::快进模式确认", nr_args=0)
    FN_MSG_SKIP_SET = sym.fn("message::detail::快进模式设定", nr_args=1)
    FN_MSG_SKIP_UPD = sym.fn("message::detail::快进中フラグ更新", nr_args=0)
    FN_CFG_SKIP_ALL = sym.fn("AFL_Config_GetSkipAllMessage", nr_args=0)
    FN_END_WAIT_CLICK = sym.fn("AFL_Parts_EndWaitForClick", nr_args=1)
    FN_BR_TREASURE = sym.fn("BattleResult@GetTotalPerTreasure", nr_args=0)
    FN_BR_EXP = sym.fn("BattleResult@GetTotalExp", nr_args=0)
    FN_PCP_TREASURE_MISS = sym.fn("PlayerCommonParam@TreasureNotGetCount::get", nr_args=0)
    FN_GCVC_FADEIN = sym.fn("GetCardViewCollection@FadeIn", nr_args=0)
    FN_GCVC_ONCLICK = sym.fn("GetCardViewCollection@OnClick", nr_args=1)
    FN_GCV_SET_SEL = sym.fn("GetCardView@SetSelectable", nr_args=0)
    FN_RARE_STR = sym.fn("RareType@String", nr_args=1)
    FN_GCTYPE_STR = sym.fn("GetCardType@String", nr_args=1)

    FN_SKILL_ID = sym.fn("PlayerSkill@Id::get", nr_args=0)
    FN_SKILL_NAME = sym.fn("PlayerSkill@Name::get", nr_args=0)
    FN_SKILL_DESC = sym.fn("PlayerSkill@Desc::get", nr_args=0)
    FN_SKILL_KIND = sym.fn("PlayerSkill@Kind::get", nr_args=0)
    FN_SKILL_ACTION_PROC = sym.fn("PlayerSkill@ActionProcessType::get", nr_args=0)
    FN_SKILL_IS_ATTACK = sym.fn("PlayerSkill@IsAttack::get", nr_args=0)
    FN_SKILL_HEAL_PCT = sym.fn("PlayerSkill@GetHealPercentage", nr_args=0)
    FN_SKILL_EFFECTS = sym.fn("PlayerSkill@Effects::get", nr_args=0)
    FN_EFF_GET_VALUES = sym.fn("PlayerSkillEffectCollection@GetValues", nr_args=1)
    FN_SKILL_PER = sym.fn("PlayerSkill@PerSkill::get", nr_args=0)
    FN_SKILL_IS_SPECIAL = sym.fn("PlayerSkill@IsSpecial::get", nr_args=0)

    FN_SKILL_ATK_RATIO = sym.fn("SkillAttackRatioCalculator::GetRatio", nr_args=2)
    FN_ENEMY_TYPE_CHECK = sym.fn("EnemyTypeChecker::Check", nr_args=1)

    FN_AP_CALC = sym.fn("SkillApCostCalculator::Calc", nr_args=2, first_arg_type=AIN_INT)
    FN_AP_COST_GET = sym.fn("SkillApCost@Cost::get", nr_args=0)
    FN_SKILL_IS_USABLE = sym.fn("SkillUsingHelper::IsUsable", nr_args=2, first_arg_type=AIN_INT)

    FN_ENEMY_ID = sym.fn("Enemy@Id::get", nr_args=0)
    FN_ENEMY_HP = sym.fn("Enemy@Hp::get", nr_args=0)
    FN_ENEMY_HPMAX = sym.fn("Enemy@HpMax::get", nr_args=0)
    FN_ENEMY_IS_BOSS = sym.fn("Enemy@IsBoss::get", nr_args=0)
    FN_ENEMY_GRADE = sym.fn("Enemy@Grade::get", nr_args=0)
    FN_ENEMY_TYPE = sym.fn("Enemy@Type::get", nr_args=0)
    FN_GET_ENEMY_TYPE_STR = sym.fn("TadaFunc::GetEnemyTypeString", nr_args=1)
    FN_ENEMY_ACTIONS = sym.fn("Enemy@Actions::get", nr_args=0)
    FN_EA_CURRENT = sym.fn("EnemyActionCollection@Current::get", nr_args=0)
    FN_EA_SKILL_ACTS = sym.fn("EnemyAction@SkillActions::get", nr_args=0)
    FN_ESA_COUNT = sym.fn("EnemySkillActionCollection@Count::get", nr_args=0)
    FN_ESA_GET = sym.fn("EnemySkillActionCollection@Get", nr_args=1)
    FN_ESA_AVAIL = sym.fn("EnemySkillAction@IsAvailable::get", nr_args=0)
    FN_ESA_SKILL = sym.fn("EnemySkillAction@Skill::get", nr_args=0)

    FN_PB_COUNT = sym.fn("PartyBonusSwitcher@GetCount", nr_args=0)
    FN_PB_GET = sym.fn("PartyBonusSwitcher@GetRef", nr_args=1)
    FN_PB_GET_PT = sym.fn("PartyBonusSwitcher@GetPoint", nr_args=0)
    FN_PB_AVAIL_PT = sym.fn("PartyBonusSwitcher@GetAvailablePoint", nr_args=0)
    FN_PB_LEADER_CNT = sym.fn("PartyBonusSwitcher@GetLeaderCount", nr_args=0)
    FN_PB_SET_USE = sym.fn("PartyBonusSwitcher@SetUse", nr_args=2)
    FN_PB_IS_USE = sym.fn("PartyBonus@IsUse::get", nr_args=0)
    FN_PB_IS_FIXED = sym.fn("PartyBonus@IsFixed::get", nr_args=0)
    FN_PB_IS_ENABLE = sym.fn("PartyBonus@IsEnable::get", nr_args=0)
    FN_PB_NAME = sym.fn("PartyBonus@GetName", nr_args=0)
    FN_PB_VAL = sym.fn("PartyBonus@Value::get", nr_args=0)
    FN_PB_DESC = sym.fn("PartyBonus@GetDesc", nr_args=0)

    FN_SQM_CTOR = sym.fn("SceneQuestMap@0", nr_args=5)
    FN_SQM_INIT2 = sym.fn("SceneQuestMap@2", nr_args=0)
    FN_SQM_CURR_OBJ = sym.fn("SceneQuestMap@CurrentObject::get", nr_args=0)
    FN_SQM_ONCLICK = sym.fn("SceneQuestMap@OnClickSelection", nr_args=1)
    FN_QMSV_DISABLE_BTN = sym.fn("QuestMapSelectionView@DisableButton", nr_args=0)
    FN_QMO_PARAM = sym.fn("QuestMapObject@Param::get", nr_args=0)
    FN_QMO_TYPE = sym.fn("QuestMapObject@MapObjectType::get", nr_args=0)
    FN_QM_FIND = sym.fn("QuestMap@Find", nr_args=1)
    FN_QMP_PLACENAME = sym.fn("QuestMapParamAccessor@PlaceName::get", nr_args=0)
    FN_QMP_IS_PARTY = sym.fn("QuestMapParamAccessor@IsPartyEnable::get", nr_args=0)
    FN_QMP_GET_DESC = sym.fn("QuestMapParamAccessor@GetDesc", nr_args=0)
    FN_QMS_BRANCH = sym.fn("QuestMapSelection@BranchType::get", nr_args=0)
    FN_QMS_SELTYPE = sym.fn("QuestMapSelection@SelectionType::get", nr_args=0)
    FN_QMS_SELECTABLE = sym.fn("QuestMapSelection@IsSelectable::get", nr_args=0)
    FN_QMS_NEXTNODE = sym.fn("QuestMapSelection@NextNodeId::get", nr_args=0)
    FN_QMS_STORY = sym.fn("QuestMapSelection@Story::get", nr_args=0)
    FN_QMS_PARAM = sym.fn("QuestMapSelection@Param::get", nr_args=0)
    FN_QUEST_NAME = sym.fn("Quest@Name::get", nr_args=0)
    FN_QUEST_ADV_ELEM = sym.fn("Quest@AdvantageElements::get", nr_args=0)

    FN_CPB_BONUS = sym.fn("ClearPointBonusCollection@Bonus::get", nr_args=0)
    FN_CPB_IS_USE = sym.fn("ClearPointBonus@IsUse::get", nr_args=0)
    FN_CPB_NAME = sym.fn("ClearPointBonus@Name::get", nr_args=0)
    FN_CPB_VAL = sym.fn("ClearPointBonus@Value::get", nr_args=0)
    FN_CPB_DESC = sym.fn("ClearPointBonus@Desc::get", nr_args=0)
    FN_BL_TEXT_GET = sym.fn("BattleLog@Text::get", nr_args=0)

    # Struct member offsets (resolved by name)
    M_SB_STACK = sym.member("SceneBattle", "m_sceneStack")
    M_SB_SELECTOR = sym.member("SceneBattle", "m_selector")
    M_PCP_RANK = sym.member("PlayerCommonParam", "<PartyRank>")
    M_PCP_ITEM_STAR = sym.member("PlayerCommonParam", "<ItemStar>")
    M_CS_ATK = sym.member("CommonStatus", "<Atk>")
    M_CS_PATK = sym.member("CommonStatus", "m_AtkPerPhysical")
    M_CS_MATK = sym.member("CommonStatus", "m_AtkPerMagical")
    M_CS_PDEF = sym.member("CommonStatus", "m_DefPerPhysical")
    M_CS_MDEF = sym.member("CommonStatus", "m_DefPerMagical")
    M_CS_AVOID = sym.member("CommonStatus", "m_PerAvoidance")
    M_CS_DECBAD = sym.member("CommonStatus", "m_DecPerBadCondition")
    M_CS_CRIT = sym.member("CommonStatus", "m_PerCritical")
    M_CS_MULTI = sym.member("CommonStatus", "m_PerMultiAttack")
    M_CS_AUTOHEAL = sym.member("CommonStatus", "m_PerAutoHeal")
    M_CS_TREASURE = sym.member("CommonStatus", "m_PerFindTreasure")
    M_CS_ADDHIT = sym.member("CommonStatus", "m_AddPerHit")
    M_EA_WEAK = sym.member("EnemyAction", "WeakPoint")
    M_EA_SHOW_WEAK = sym.member("EnemyAction", "IsShowWeakPoint")
    M_BLC_LINES = sym.member("BattleLogCollection", "m_logLines")
    M_BLL_LOGS = sym.member("BattleLogLine", "Logs")
    M_BL_TEXT = sym.member("BattleLog", "m_text")

    M_SGC_VIEW = sym.member("SceneGetCard", "m_view")
    M_SBR_STACK = sym.member("SceneBattleResult", "m_sceneStack")
    M_SBR_STATE = sym.member("SceneBattleResult", "m_state")
    M_SBR_IS_TREASURE = sym.member("SceneBattleResult", "m_isGetTreasure")
    M_SBI_IS_FINISH = sym.member("SceneBattleInformation", "m_isFinish")
    M_SNC_STACK = sym.member("ScenePlayerDetailNewCard", "m_sceneStack")
    M_SMC_STACK = sym.member("SceneQuestMapGetCardDialog", "m_sceneStack")
    M_SMC_FADEOUT = sym.member("SceneQuestMapGetCardDialog", "m_isFadeOut")
    M_SSUM_STACK = sym.member("SceneSummary", "m_sceneStack")
    M_SADV_STACK = sym.member("SceneAdv", "m_sceneStack")
    M_AM_IS_SKIP = sym.member("AdvModeInfo", "IsSkipMode")
    M_SQM_STACK = sym.member("SceneQuestMap", "m_sceneStack")
    M_SQM_MAP = sym.member("SceneQuestMap", "m_map")
    M_SQM_SELS = sym.member("SceneQuestMap", "m_selections")
    M_SQM_QUEST = sym.member("SceneQuestMap", "m_quest")
    M_PCC_ORG = sym.member("PlayerCardCollection", "m_org")
    M_OCC_CARD = sym.member("OrganizationCardCollection", "m_card")
    M_SGC_BOXTYPE = sym.member("SceneGetCard", "m_cardBoxType")
    M_SGC_STACK = sym.member("SceneGetCard", "m_sceneStack")
    M_SGC_COUNT = sym.member("SceneGetCard", "m_count")
    M_SGC_SELECTED = sym.member("SceneGetCard", "m_selected")
    M_GCVC_VIEWS = sym.member("GetCardViewCollection", "m_cardView")
    M_GCVC_CLICKED = sym.member("GetCardViewCollection", "m_isClicked")
    M_GCV_CARD = sym.member("GetCardView", "m_card")
    M_GCV_RARE = sym.member("GetCardView", "m_rareType")
    M_GCV_TYPE = sym.member("GetCardView", "m_type")

    # ---- New function indices ----
    orig_fn_count = len(ain.functions)
    FN_INT_STR = orig_fn_count + 0
    FN_FLT_STR = orig_fn_count + 1
    FN_CLEAN = orig_fn_count + 2
    FN_ENSURE_DIR = orig_fn_count + 3
    FN_WRITE_IDLE = orig_fn_count + 4
    FN_ON_ENTER = orig_fn_count + 5
    FN_DUMP_STATE = orig_fn_count + 6
    FN_ON_SEL = orig_fn_count + 7
    FN_ON_FRAME = orig_fn_count + 8
    FN_WRITE_CARD_IDLE = orig_fn_count + 9
    FN_ON_CARD_ENTER = orig_fn_count + 10
    FN_DUMP_CARD = orig_fn_count + 11
    FN_ON_CARD_READY = orig_fn_count + 12
    FN_ON_CARD_BUSY = orig_fn_count + 13
    FN_ON_CARD_FRAME = orig_fn_count + 14
    FN_DUMP_RESULT = orig_fn_count + 15
    FN_ON_RES_FRAME = orig_fn_count + 16
    FN_WRITE_MAP_IDLE = orig_fn_count + 17
    FN_DUMP_MAP = orig_fn_count + 18
    FN_DUMP_PARTY = orig_fn_count + 19
    FN_ON_MAP_READY = orig_fn_count + 20
    FN_ON_MAP_BUSY = orig_fn_count + 21
    FN_ON_MAP_FRAME = orig_fn_count + 22
    FN_WRITE_BINFO_IDLE = orig_fn_count + 23
    FN_DUMP_BINFO = orig_fn_count + 24
    FN_ON_BINFO_READY = orig_fn_count + 25
    FN_ON_BINFO_FRAME = orig_fn_count + 26
    FN_ON_POPUP_FRAME = orig_fn_count + 27
    FN_ON_ADV_SKIP_FRAME = orig_fn_count + 28

    cb = _CodeBuilder(base_addr=orig_code_len)

    # ---- Assembly helpers (exact AIN v12 stack/refcount discipline) ----
    def load_g(idx: int) -> None:
        cb.emit(OP_PUSHGLOBALPAGE)
        cb.emit(OP_PUSH, idx)
        cb.emit(OP_REF)

    def store_g_int(idx: int) -> None:
        # expects value on top? No: emit PUSHGLOBALPAGE; PUSH idx; <val>; ASSIGN; POP
        raise NotImplementedError

    def set_g_int(idx: int, val_fn) -> None:
        cb.emit(OP_PUSHGLOBALPAGE)
        cb.emit(OP_PUSH, idx)
        val_fn()
        cb.emit(OP_ASSIGN)
        cb.emit(OP_POP)

    def load_l(idx: int) -> None:
        cb.emit(OP_PUSHLOCALPAGE)
        cb.emit(OP_PUSH, idx)
        cb.emit(OP_REF)

    def set_l_int(idx: int, val_fn) -> None:
        cb.emit(OP_PUSHLOCALPAGE)
        cb.emit(OP_PUSH, idx)
        val_fn()
        cb.emit(OP_ASSIGN)
        cb.emit(OP_POP)

    def set_l_str(idx: int, str_expr_fn) -> None:
        cb.emit(OP_PUSHLOCALPAGE)
        cb.emit(OP_PUSH, idx)
        cb.emit(OP_REF)
        str_expr_fn()
        cb.emit(OP_S_ASSIGN)
        cb.emit(OP_DELETE)

    def set_g_str(idx: int, str_expr_fn) -> None:
        cb.emit(OP_PUSHGLOBALPAGE)
        cb.emit(OP_PUSH, idx)
        cb.emit(OP_REF)
        str_expr_fn()
        cb.emit(OP_S_ASSIGN)
        cb.emit(OP_DELETE)

    def store_owned_ref_l(idx: int, expr_fn) -> None:
        """Store an already-SP_INC'd returned ref struct/array into local[idx] (consumes expr result)."""
        expr_fn()
        cb.emit(OP_PUSHLOCALPAGE)
        cb.emit(OP_PUSH, idx)
        cb.emit(OP_REF)
        cb.emit(OP_DELETE)
        cb.emit(OP_PUSHLOCALPAGE)
        cb.emit(OP_SWAP)
        cb.emit(OP_PUSH, idx)
        cb.emit(OP_SWAP)
        cb.emit(OP_ASSIGN)
        cb.emit(OP_POP)

    def clear_ref_l(idx: int) -> None:
        cb.emit(OP_PUSHLOCALPAGE)
        cb.emit(OP_PUSH, idx)
        cb.emit(OP_DUP2)
        cb.emit(OP_REF)
        cb.emit(OP_DELETE)
        cb.emit(OP_PUSH, -1)
        cb.emit(OP_ASSIGN)
        cb.emit(OP_POP)

    def store_borrowed_ref_g(idx: int, expr_fn) -> None:
        """Assign an existing page ref (e.g. local arg / PUSHSTRUCTPAGE) into global ref struct."""
        cb.emit(OP_PUSHGLOBALPAGE)
        cb.emit(OP_PUSH, idx)
        cb.emit(OP_DUP2)
        cb.emit(OP_REF)
        expr_fn()
        cb.emit(OP_SWAP)
        cb.emit(OP_DELETE)
        cb.emit(OP_ASSIGN)
        cb.emit(OP_SP_INC)

    def clear_ref_g(idx: int) -> None:
        cb.emit(OP_PUSHGLOBALPAGE)
        cb.emit(OP_PUSH, idx)
        cb.emit(OP_DUP2)
        cb.emit(OP_REF)
        cb.emit(OP_DELETE)
        cb.emit(OP_PUSH, -1)
        cb.emit(OP_ASSIGN)
        cb.emit(OP_POP)

    def push_dir_plus(file_str_idx: int) -> None:
        load_g(G_DIR)
        cb.emit(OP_A_REF)
        cb.emit(OP_S_PUSH, file_str_idx)
        cb.emit(OP_S_ADD)

    def tf_write_owned(str_expr_fn) -> None:
        str_expr_fn()
        cb.emit(OP_CALLHLL, HLL_TF_WRITE[0], HLL_TF_WRITE[1], -1)
        cb.emit(OP_POP)

    def tf_write_s(str_idx: int) -> None:
        cb.emit(OP_S_PUSH, str_idx)
        cb.emit(OP_CALLHLL, HLL_TF_WRITE[0], HLL_TF_WRITE[1], -1)
        cb.emit(OP_POP)

    def tf_write_int(int_expr_fn) -> None:
        int_expr_fn()
        cb.emit(OP_CALLFUNC, FN_INT_STR)
        cb.emit(OP_CALLHLL, HLL_TF_WRITE[0], HLL_TF_WRITE[1], -1)
        cb.emit(OP_POP)

    def tf_write_float(float_expr_fn) -> None:
        float_expr_fn()
        cb.emit(OP_CALLFUNC, FN_FLT_STR)
        cb.emit(OP_CALLHLL, HLL_TF_WRITE[0], HLL_TF_WRITE[1], -1)
        cb.emit(OP_POP)

    def tf_write_clean(owned_str_expr_fn) -> None:
        owned_str_expr_fn()
        cb.emit(OP_CALLFUNC, FN_CLEAN)
        cb.emit(OP_CALLHLL, HLL_TF_WRITE[0], HLL_TF_WRITE[1], -1)
        cb.emit(OP_POP)

    def emit_method0_on_l(local_idx: int, fn_id: int) -> None:
        load_l(local_idx)
        cb.emit(OP_PUSH, fn_id)
        cb.emit(OP_CALLMETHOD, 0)

    def emit_method0_on_g(glob_idx: int, fn_id: int) -> None:
        load_g(glob_idx)
        cb.emit(OP_PUSH, fn_id)
        cb.emit(OP_CALLMETHOD, 0)

    def emit_member_on_l(local_idx: int, mem_idx: int) -> None:
        load_l(local_idx)
        cb.emit(OP_PUSH, mem_idx)
        cb.emit(OP_REF)

    func_entries: List[bytes] = []

    # =========================================================================
    # FN 0: AutoRPG_IntToStr(v: int) -> string   (uses native System 4.3 Int.String HLL)
    # =========================================================================
    cb.emit(OP_FUNC, FN_INT_STR)
    addr_int_str = cb.pc
    cb.emit(OP_PUSHLOCALPAGE)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_CALLHLL, HLL_INT_STRING[0], HLL_INT_STRING[1], -1)
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_INT_STR)
    func_entries.append(
        _pack_func_entry(
            addr_int_str,
            "AutoRPG_IntToStr",
            AinType(AIN_STRING, -1, 0),
            1,
            [_VarSpec("v", AinType(AIN_INT, -1, 0))],
            enc,
        )
    )

    # =========================================================================
    # FN 1: AutoRPG_FloatToStr(v: float) -> string (uses native Float.String HLL)
    # =========================================================================
    cb.emit(OP_FUNC, FN_FLT_STR)
    addr_flt_str = cb.pc
    cb.emit(OP_PUSHLOCALPAGE)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_CALLHLL, HLL_FLT_STRING[0], HLL_FLT_STRING[1], -1)
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_FLT_STR)
    func_entries.append(
        _pack_func_entry(
            addr_flt_str,
            "AutoRPG_FloatToStr",
            AinType(AIN_STRING, -1, 0),
            1,
            [_VarSpec("v", AinType(AIN_FLOAT, -1, 0))],
            enc,
        )
    )

    # =========================================================================
    # FN 1: AutoRPG_CleanText(s: string) -> string
    # =========================================================================
    cb.emit(OP_FUNC, FN_CLEAN)
    addr_clean = cb.pc
    for bad_str in (S_CR, S_NL, S_TAB):
        def _repl(bs=bad_str):
            load_l(0)
            cb.emit(OP_S_PUSH, bs)
            cb.emit(OP_S_PUSH, S_SPACE)
            cb.emit(OP_CALLHLL, HLL_STR_REPLACE[0], HLL_STR_REPLACE[1], -1)
        set_l_str(0, _repl)
    load_l(0)
    cb.emit(OP_A_REF)
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_CLEAN)
    func_entries.append(
        _pack_func_entry(
            addr_clean,
            "AutoRPG_CleanText",
            AinType(AIN_STRING, -1, 0),
            1,
            [_VarSpec("s", AinType(AIN_STRING, -1, 0))],
            enc,
        )
    )

    # =========================================================================
    # FN 1: AutoRPG_EnsureDir() -> void
    # =========================================================================
    cb.emit(OP_FUNC, FN_ENSURE_DIR)
    addr_ensure = cb.pc
    load_g(G_DIR)
    cb.emit(OP_CALLHLL, HLL_STR_EMPTY[0], HLL_STR_EMPTY[1], -1)
    cb.emit_jump(OP_IFZ, "ensure_done")
    set_g_str(
        G_DIR,
        lambda: (
            cb.emit(OP_CALLHLL, HLL_SYS_GAMEFOLDER[0], HLL_SYS_GAMEFOLDER[1], -1),
            cb.emit(OP_S_PUSH, S_DIR_REL),
            cb.emit(OP_S_ADD),
        ),
    )
    load_g(G_DIR)
    cb.emit(OP_A_REF)
    cb.emit(OP_CALLHLL, HLL_FO_MKDIR[0], HLL_FO_MKDIR[1], -1)
    cb.emit(OP_POP)
    cb.label("ensure_done")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ENSURE_DIR)
    func_entries.append(
        _pack_func_entry(addr_ensure, "AutoRPG_EnsureDir", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 2: AutoRPG_WriteIdle() -> void
    #   Emits: IDLE\t<seq>\t<in_battle>\nEND\n  (in_battle=1 if SceneBattle still active, else 0)
    # =========================================================================
    cb.emit(OP_FUNC, FN_WRITE_IDLE)
    addr_idle = cb.pc
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_STATE_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "idle_done")
    tf_write_s(S_IDLE)
    tf_write_int(lambda: load_g(G_SEQ))
    tf_write_s(S_TAB)
    load_g(G_BATTLE)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_NOTE)
    cb.emit_jump(OP_IFZ, "idle_not_in_battle")
    tf_write_int(lambda: cb.emit(OP_PUSH, 1))
    cb.emit_jump(OP_JUMP, "idle_flag_done")
    cb.label("idle_not_in_battle")
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    cb.label("idle_flag_done")
    tf_write_s(S_NL)
    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_STATE_FILE)
    push_dir_plus(S_STATE_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)
    cb.label("idle_done")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_WRITE_IDLE)
    func_entries.append(
        _pack_func_entry(addr_idle, "AutoRPG_WriteIdle", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 3: AutoRPG_OnBattleEnter() -> void
    # =========================================================================
    cb.emit(OP_FUNC, FN_ON_ENTER)
    addr_enter = cb.pc
    set_g_int(G_WAITING, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_CMD_FILE)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)
    cb.emit(OP_CALLFUNC, FN_WRITE_IDLE)
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_ENTER)
    func_entries.append(
        _pack_func_entry(
            addr_enter,
            "AutoRPG_OnBattleEnter",
            AinType(AIN_VOID, -1, 0),
            0,
            [],
            enc,
        )
    )

    # =========================================================================
    # FN 4: AutoRPG_DumpState() -> void
    # =========================================================================
    dump_locals = [
        _VarSpec("i", AinType(AIN_INT, -1, 0)),                                         # 0
        _VarSpec("j", AinType(AIN_INT, -1, 0)),                                         # 1
        _VarSpec("n", AinType(AIN_INT, -1, 0)),                                         # 2
        _VarSpec("m", AinType(AIN_INT, -1, 0)),                                         # 3
        _VarSpec("side", AinType(AIN_INT, -1, 0)),                                      # 4
        _VarSpec("r_round", AinType(AIN_REF_STRUCT, ST_BATTLE_ROUND, 0)),               # 5
        _VarSpec("r_ap", AinType(AIN_REF_STRUCT, ST_ACTION_POINT, 0)),                  # 6
        _VarSpec("r_combo", AinType(AIN_REF_STRUCT, ST_ATTACK_COMBO, 0)),               # 7
        _VarSpec("r_bp", AinType(AIN_REF_STRUCT, ST_BATTLE_PLAYER, 0)),                 # 8
        _VarSpec("r_cs", AinType(AIN_REF_STRUCT, ST_COMMON_STATUS, 0)),                 # 9
        _VarSpec("r_aeg", AinType(AIN_REF_STRUCT, ST_AEGIS_GROUP, 0)),                  # 10
        _VarSpec("r_ae", AinType(AIN_REF_STRUCT, ST_AEGIS_EFFECT, 0)),                  # 11
        _VarSpec("r_bcg", AinType(AIN_REF_STRUCT, ST_BAD_GROUP, 0)),                    # 12
        _VarSpec("r_bc", AinType(AIN_REF_STRUCT, ST_BAD_COND, 0)),                      # 13
        _VarSpec("r_eac", AinType(AIN_REF_STRUCT, ST_ENEMY_ACT_COL, 0)),                # 14
        _VarSpec("r_ea", AinType(AIN_REF_STRUCT, ST_ENEMY_ACT, 0)),                     # 15
        _VarSpec("r_esac", AinType(AIN_REF_STRUCT, ST_ENEMY_SK_COL, 0)),                # 16
        _VarSpec("r_esa", AinType(AIN_REF_STRUCT, ST_ENEMY_SK, 0)),                     # 17
        _VarSpec("r_sk", AinType(AIN_REF_STRUCT, ST_PLAYER_SKILL, 0)),                  # 18
        _VarSpec("r_ldr", AinType(AIN_REF_STRUCT, ST_LEADER_CARD, 0)),                  # 19
        _VarSpec("r_card", AinType(AIN_REF_STRUCT, ST_PLAYER_CARD, 0)),                 # 20
        _VarSpec("r_skarr", AinType(80, -1, 1, AinType(AIN_REF_STRUCT, ST_PLAYER_SKILL, 0))),  # 21
        _VarSpec("r_pb", AinType(AIN_REF_STRUCT, ST_PARTY_BONUS, 0)),                   # 22
        _VarSpec("r_cpbarr", AinType(80, -1, 1, AinType(AIN_REF_STRUCT, ST_CP_BONUS, 0))),     # 23
        _VarSpec("r_cpb", AinType(AIN_REF_STRUCT, ST_CP_BONUS, 0)),                     # 24
        _VarSpec("r_apcost", AinType(AIN_REF_STRUCT, ST_SKILL_AP_COST, 0)),             # 25
        _VarSpec("r_sc", AinType(AIN_REF_STRUCT, ST_SKILL_COUNTER, 0)),                 # 26
        _VarSpec("r_logcol", AinType(AIN_REF_STRUCT, ST_BATTLE_LOG_COL, 0)),            # 27
        _VarSpec("tmp_str", AinType(AIN_STRING, -1, 0)),                                # 28
        _VarSpec("r_logline", AinType(AIN_REF_STRUCT, ST_BATTLE_LOG_LINE, 0)),          # 29
        _VarSpec("r_log", AinType(AIN_REF_STRUCT, ST_BATTLE_LOG, 0)),                   # 30
        _VarSpec("r_eff", AinType(AIN_REF_STRUCT, ST_SKILL_EFFECT_COL, 0)),             # 31
        _VarSpec("r_elemarr", AinType(80, -1, 1, AinType(AIN_INT, -1, 0))),             # 32
        _VarSpec("r_pcr", AinType(AIN_REF_STRUCT, ST_PARTY_CHANGE_ROUND, 0)),           # 33
        _VarSpec("r_org", AinType(AIN_REF_STRUCT, ST_ORG_CARD_COL, 0)),                 # 34
        _VarSpec("k", AinType(AIN_INT, -1, 0)),                                         # 35
        _VarSpec("sn", AinType(AIN_INT, -1, 0)),                                        # 36
    ]
    L_I, L_J, L_N, L_M, L_SIDE = 0, 1, 2, 3, 4
    L_ROUND, L_AP, L_COMBO, L_BP, L_CS = 5, 6, 7, 8, 9
    L_AEG, L_AE, L_BCG, L_BC = 10, 11, 12, 13
    L_EAC, L_EA, L_ESAC, L_ESA, L_SK = 14, 15, 16, 17, 18
    L_LDR, L_CARD, L_SKARR, L_PB, L_CPBARR, L_CPB = 19, 20, 21, 22, 23, 24
    L_APCOST, L_SC, L_LOGCOL, L_TMPSTR, L_LOGLINE, L_LOG = 25, 26, 27, 28, 29, 30
    L_EFF, L_ELEMARR, L_PCR, L_ORG, L_K, L_SN = 31, 32, 33, 34, 35, 36

    cb.emit(OP_FUNC, FN_DUMP_STATE)
    addr_dump = cb.pc
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_STATE_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "dump_exit")

    # ---- HEADER ----
    store_owned_ref_l(L_ROUND, lambda: emit_method0_on_g(G_BATTLE_CTX, FN_BC_ROUND))
    store_owned_ref_l(L_AP, lambda: emit_method0_on_g(G_BATTLE_CTX, FN_BC_AP))
    store_owned_ref_l(L_COMBO, lambda: emit_method0_on_g(G_BATTLE_CTX, FN_BC_COMBO))

    tf_write_s(S_HEADER)
    tf_write_int(lambda: load_g(G_SEQ))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_ROUND, FN_ROUND_VAL))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_ENEMY, FN_ENEMY_IS_BOSS))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_AP, FN_AP_VAL))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_AP, FN_AP_MAX))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_AP, FN_AP_RECOV))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_COMBO, FN_COMBO_VAL))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_ENEMY, FN_ENEMY_GRADE))
    tf_write_s(S_TAB)
    tf_write_int(lambda: (load_g(G_COMMON_PARAM), cb.emit(OP_PUSH, M_PCP_RANK), cb.emit(OP_REF)))
    tf_write_s(S_TAB)
    tf_write_int(lambda: (load_g(G_COMMON_PARAM), cb.emit(OP_PUSH, M_PCP_ITEM_STAR), cb.emit(OP_REF)))
    # Mid-battle leader swap status (cols 11..12: can_party_change, party_change_cd)
    store_owned_ref_l(L_PCR, lambda: emit_method0_on_g(G_BATTLE_CTX, FN_BC_PARTY_CHG))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_PCR, FN_PCR_IS_ENABLE))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_PCR, FN_PCR_ROUND))
    tf_write_s(S_NL)
    clear_ref_l(L_ROUND)
    clear_ref_l(L_AP)
    clear_ref_l(L_COMBO)

    # ---- ALLY (party HP + effective on-battle CommonStatus) ----
    store_owned_ref_l(
        L_BP,
        lambda: (load_g(G_BATTLE_CTX), cb.emit(OP_PUSH, FN_BC_GET_PLAYER), cb.emit(OP_PUSH, 0), cb.emit(OP_CALLMETHOD, 1)),
    )
    store_owned_ref_l(L_CS, lambda: emit_method0_on_l(L_BP, FN_BP_PLAYER_STATUS))
    tf_write_s(S_ALLY)
    tf_write_int(lambda: emit_method0_on_g(G_PARTY, FN_PARTY_HP))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_PARTY, FN_PARTY_TOTAL_HP))
    for mem in (
        M_CS_ATK, M_CS_PATK, M_CS_MATK, M_CS_PDEF, M_CS_MDEF,
        M_CS_AVOID, M_CS_DECBAD, M_CS_CRIT, M_CS_MULTI, M_CS_AUTOHEAL, M_CS_ADDHIT,
        M_CS_TREASURE,
    ):
        tf_write_s(S_TAB)
        tf_write_int(lambda m=mem: emit_member_on_l(L_CS, m))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_COMMON_PARAM, FN_PCP_TREASURE_MISS))
    tf_write_s(S_NL)
    clear_ref_l(L_CS)
    clear_ref_l(L_BP)

    # ---- ENEMY (name, HP, effective status, weak point) ----
    store_owned_ref_l(
        L_BP,
        lambda: (load_g(G_BATTLE_CTX), cb.emit(OP_PUSH, FN_BC_GET_PLAYER), cb.emit(OP_PUSH, 1), cb.emit(OP_CALLMETHOD, 1)),
    )
    store_owned_ref_l(L_CS, lambda: emit_method0_on_l(L_BP, FN_BP_ON_BATTLE_STATUS))
    store_owned_ref_l(L_EAC, lambda: emit_method0_on_g(G_ENEMY, FN_ENEMY_ACTIONS))
    store_owned_ref_l(L_EA, lambda: emit_method0_on_l(L_EAC, FN_EA_CURRENT))

    tf_write_s(S_ENEMY)
    tf_write_clean(lambda: emit_method0_on_g(G_ENEMY, FN_ENEMY_ID))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_ENEMY, FN_ENEMY_HP))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_ENEMY, FN_ENEMY_HPMAX))
    for mem in (M_CS_ATK, M_CS_PDEF, M_CS_MDEF, M_CS_AVOID, M_CS_DECBAD):
        tf_write_s(S_TAB)
        tf_write_int(lambda m=mem: emit_member_on_l(L_CS, m))
    tf_write_s(S_TAB)
    # WeakPoint & IsShowWeakPoint (guarded if r_ea == -1)
    load_l(L_EA)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "ea_null_wp")
    tf_write_int(lambda: emit_member_on_l(L_EA, M_EA_WEAK))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_member_on_l(L_EA, M_EA_SHOW_WEAK))
    cb.emit_jump(OP_JUMP, "ea_wp_done")
    cb.label("ea_null_wp")
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    cb.label("ea_wp_done")
    tf_write_s(S_TAB)
    tf_write_clean(
        lambda: (
            emit_method0_on_g(G_ENEMY, FN_ENEMY_TYPE),
            cb.emit(OP_CALLFUNC, FN_GET_ENEMY_TYPE_STR),
        )
    )
    tf_write_s(S_NL)
    clear_ref_l(L_CS)
    clear_ref_l(L_BP)

    # ---- ENEMY_ACT (enemy upcoming intents/skills) ----
    load_l(L_EA)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "enemy_act_done")
    store_owned_ref_l(L_ESAC, lambda: emit_method0_on_l(L_EA, FN_EA_SKILL_ACTS))
    set_l_int(L_N, lambda: emit_method0_on_l(L_ESAC, FN_ESA_COUNT))
    set_l_int(L_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("eact_loop")
    load_l(L_I)
    load_l(L_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "eact_end")
    store_owned_ref_l(
        L_ESA,
        lambda: (load_l(L_ESAC), cb.emit(OP_PUSH, FN_ESA_GET), load_l(L_I), cb.emit(OP_CALLMETHOD, 1)),
    )
    load_l(L_ESA)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "eact_next")
    store_owned_ref_l(L_SK, lambda: emit_method0_on_l(L_ESA, FN_ESA_SKILL))
    load_l(L_SK)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "eact_next")
    tf_write_s(S_ENEMY_ACT)
    tf_write_int(lambda: emit_method0_on_l(L_ESA, FN_ESA_AVAIL))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_SK, FN_SKILL_ID))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(L_SK, FN_SKILL_NAME))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(L_SK, FN_SKILL_DESC))
    tf_write_s(S_NL)
    cb.label("eact_next")
    clear_ref_l(L_SK)
    clear_ref_l(L_ESA)
    set_l_int(L_I, lambda: (load_l(L_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "eact_loop")
    cb.label("eact_end")
    clear_ref_l(L_ESAC)
    cb.label("enemy_act_done")
    clear_ref_l(L_EA)
    clear_ref_l(L_EAC)

    # ---- BUFFS & DEBUFFS for side = 0 (ally) and side = 1 (enemy) ----
    set_l_int(L_SIDE, lambda: cb.emit(OP_PUSH, 0))
    cb.label("side_loop")
    load_l(L_SIDE)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "side_done")

    store_owned_ref_l(
        L_BP,
        lambda: (load_g(G_BATTLE_CTX), cb.emit(OP_PUSH, FN_BC_GET_PLAYER), load_l(L_SIDE), cb.emit(OP_CALLMETHOD, 1)),
    )
    # AegisEffects
    store_owned_ref_l(L_AEG, lambda: emit_method0_on_l(L_BP, FN_BP_AEGIS))
    set_l_int(L_N, lambda: emit_method0_on_l(L_AEG, FN_AEGIS_COUNT))
    set_l_int(L_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("ae_loop")
    load_l(L_I)
    load_l(L_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "ae_end")
    store_owned_ref_l(
        L_AE,
        lambda: (load_l(L_AEG), cb.emit(OP_PUSH, FN_AEGIS_GET), load_l(L_I), cb.emit(OP_CALLMETHOD, 1)),
    )
    load_l(L_AE)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "ae_next")
    tf_write_s(S_BUFF)
    tf_write_int(lambda: load_l(L_SIDE))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(L_AE, FN_AE_NAME))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_AE, FN_AE_ROUND))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(L_AE, FN_AE_DESC))
    tf_write_s(S_NL)
    cb.label("ae_next")
    clear_ref_l(L_AE)
    set_l_int(L_I, lambda: (load_l(L_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "ae_loop")
    cb.label("ae_end")
    clear_ref_l(L_AEG)

    # BadConditions
    store_owned_ref_l(L_BCG, lambda: emit_method0_on_l(L_BP, FN_BP_BAD))
    set_l_int(L_N, lambda: emit_method0_on_l(L_BCG, FN_BAD_COUNT))
    set_l_int(L_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("bc_loop")
    load_l(L_I)
    load_l(L_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "bc_end")
    store_owned_ref_l(
        L_BC,
        lambda: (load_l(L_BCG), cb.emit(OP_PUSH, FN_BAD_GET), load_l(L_I), cb.emit(OP_CALLMETHOD, 1)),
    )
    load_l(L_BC)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "bc_next")
    tf_write_s(S_DEBUFF)
    tf_write_int(lambda: load_l(L_SIDE))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(L_BC, FN_BC_NAME))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_BC, FN_BC_ROUND_GET))
    tf_write_s(S_NL)
    cb.label("bc_next")
    clear_ref_l(L_BC)
    set_l_int(L_I, lambda: (load_l(L_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "bc_loop")
    cb.label("bc_end")
    clear_ref_l(L_BCG)
    clear_ref_l(L_BP)

    set_l_int(L_SIDE, lambda: (load_l(L_SIDE), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "side_loop")
    cb.label("side_done")

    # ---- GLOBAL PARTY BONUSES (g_partyBonus) ----
    set_l_int(L_N, lambda: emit_method0_on_g(G_PARTY_BONUS, FN_PB_COUNT))
    set_l_int(L_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("pb_loop")
    load_l(L_I)
    load_l(L_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "pb_end")
    store_owned_ref_l(
        L_PB,
        lambda: (load_g(G_PARTY_BONUS), cb.emit(OP_PUSH, FN_PB_GET), load_l(L_I), cb.emit(OP_CALLMETHOD, 1)),
    )
    load_l(L_PB)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pb_next")
    emit_method0_on_l(L_PB, FN_PB_IS_USE)
    cb.emit_jump(OP_IFZ, "pb_next")
    tf_write_s(S_BONUS)
    tf_write_clean(lambda: emit_method0_on_l(L_PB, FN_PB_NAME))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_PB, FN_PB_VAL))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(L_PB, FN_PB_DESC))
    tf_write_s(S_NL)
    cb.label("pb_next")
    clear_ref_l(L_PB)
    set_l_int(L_I, lambda: (load_l(L_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "pb_loop")
    cb.label("pb_end")

    # ---- CLEAR POINT BONUSES (g_clearPointBonus) ----
    store_owned_ref_l(L_CPBARR, lambda: emit_method0_on_g(G_CP_BONUS, FN_CPB_BONUS))
    set_l_int(L_N, lambda: (load_l(L_CPBARR), cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_REF_STRUCT)))
    set_l_int(L_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("cpb_loop")
    load_l(L_I)
    load_l(L_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "cpb_end")
    store_owned_ref_l(
        L_CPB,
        lambda: (load_l(L_CPBARR), load_l(L_I), cb.emit(OP_CALLHLL, HLL_ARR_AT[0], HLL_ARR_AT[1], AIN_REF_STRUCT)),
    )
    load_l(L_CPB)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "cpb_next")
    emit_method0_on_l(L_CPB, FN_CPB_IS_USE)
    cb.emit_jump(OP_IFZ, "cpb_next")
    tf_write_s(S_CP_BONUS)
    tf_write_clean(lambda: emit_method0_on_l(L_CPB, FN_CPB_NAME))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_CPB, FN_CPB_VAL))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(L_CPB, FN_CPB_DESC))
    tf_write_s(S_NL)
    cb.label("cpb_next")
    clear_ref_l(L_CPB)
    set_l_int(L_I, lambda: (load_l(L_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "cpb_loop")
    cb.label("cpb_end")
    clear_ref_l(L_CPBARR)

    # ---- PARTY CARDS / SKILLS (Active skills + Support/Passive skills!) ----
    set_l_int(L_N, lambda: emit_method0_on_g(G_PARTY, FN_PARTY_AVAIL_CNT))
    set_l_int(L_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("ldr_loop")
    load_l(L_I)
    load_l(L_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "ldr_end")

    store_owned_ref_l(
        L_LDR,
        lambda: (load_g(G_PARTY), cb.emit(OP_PUSH, FN_PARTY_GET_LEADER), load_l(L_I), cb.emit(OP_CALLMETHOD, 1)),
    )
    load_l(L_LDR)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "ldr_next")
    emit_method0_on_l(L_LDR, FN_LEADER_IS_EXIST)
    cb.emit_jump(OP_IFZ, "ldr_next")

    store_owned_ref_l(L_CARD, lambda: emit_method0_on_l(L_LDR, FN_LEADER_CARD_INST))
    load_l(L_CARD)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "ldr_next")

    # Live in-battle LeaderCard.Status (exact CommonStatus.Atk used by PlayerAttackDamageCalculator!)
    store_owned_ref_l(L_CS, lambda: emit_method0_on_l(L_LDR, FN_LEADER_STATUS))

    store_owned_ref_l(L_SKARR, lambda: emit_method0_on_l(L_LDR, FN_LEADER_SKILLS))
    store_owned_ref_l(L_SC, lambda: emit_method0_on_l(L_LDR, FN_LEADER_SKILL_CNT))
    set_l_int(L_M, lambda: (load_l(L_SKARR), cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_REF_STRUCT)))
    set_l_int(L_J, lambda: cb.emit(OP_PUSH, 0))

    cb.label("sk_loop")
    load_l(L_J)
    load_l(L_M)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "sk_end")

    store_owned_ref_l(
        L_SK,
        lambda: (load_l(L_SKARR), load_l(L_J), cb.emit(OP_CALLHLL, HLL_ARR_AT[0], HLL_ARR_AT[1], AIN_REF_STRUCT)),
    )
    load_l(L_SK)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "sk_next")

    store_owned_ref_l(
        L_APCOST,
        lambda: (load_l(L_I), load_l(L_J), cb.emit(OP_CALLFUNC, FN_AP_CALC)),
    )

    tf_write_s(S_SKILL)
    tf_write_int(lambda: load_l(L_I))
    tf_write_s(S_TAB)
    tf_write_int(lambda: load_l(L_J))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(L_CARD, FN_CARD_VIEW_NAME))
    tf_write_s(S_TAB)
    load_l(L_CS)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "sk_atk_fallback")
    tf_write_int(lambda: emit_method0_on_l(L_CS, FN_CS_ATK_GET))
    cb.emit_jump(OP_JUMP, "sk_atk_done")
    cb.label("sk_atk_fallback")
    tf_write_int(lambda: emit_method0_on_l(L_CARD, FN_CARD_TOTAL_ATK))
    cb.label("sk_atk_done")
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_SK, FN_SKILL_ID))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(L_SK, FN_SKILL_NAME))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_APCOST, FN_AP_COST_GET))
    tf_write_s(S_TAB)
    tf_write_int(lambda: (load_l(L_I), load_l(L_J), cb.emit(OP_CALLFUNC, FN_SKILL_IS_USABLE)))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_SK, FN_SKILL_KIND))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_SK, FN_SKILL_PER))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_SK, FN_SKILL_IS_SPECIAL))
    tf_write_s(S_TAB)
    tf_write_int(lambda: (load_l(L_SC), cb.emit(OP_PUSH, FN_SC_IS_USED), load_l(L_J), cb.emit(OP_CALLMETHOD, 1)))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(L_SK, FN_SKILL_DESC))
    # Extended combat mechanics fields (cols 14..20):
    #   card_element, action_proc_type, is_attack, atk_ratio_float, is_enemy_type_match, heal_pct, skill_element
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_CARD, FN_CARD_ELEMENT))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_SK, FN_SKILL_ACTION_PROC))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_SK, FN_SKILL_IS_ATTACK))
    tf_write_s(S_TAB)
    tf_write_float(
        lambda: (
            cb.emit(OP_PUSH, 0),
            load_l(L_SK),
            cb.emit(OP_CALLFUNC, FN_SKILL_ATK_RATIO),
        )
    )
    tf_write_s(S_TAB)
    tf_write_int(
        lambda: (
            load_l(L_SK),
            cb.emit(OP_CALLFUNC, FN_ENEMY_TYPE_CHECK),
        )
    )
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_SK, FN_SKILL_HEAL_PCT))
    tf_write_s(S_TAB)
    # Skill-level extra element from r_sk.Effects.GetValues(6) (composite element support)
    store_owned_ref_l(L_EFF, lambda: emit_method0_on_l(L_SK, FN_SKILL_EFFECTS))
    load_l(L_EFF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "sk_no_elem")
    store_owned_ref_l(
        L_ELEMARR,
        lambda: (
            load_l(L_EFF),
            cb.emit(OP_PUSH, FN_EFF_GET_VALUES),
            cb.emit(OP_PUSH, 6),
            cb.emit(OP_CALLMETHOD, 1),
        ),
    )
    load_l(L_ELEMARR)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "sk_no_elem")
    load_l(L_ELEMARR)
    cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_INT)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_GT)
    cb.emit_jump(OP_IFZ, "sk_no_elem")
    tf_write_int(lambda: (load_l(L_ELEMARR), cb.emit(OP_PUSH, 0), cb.emit(OP_REF)))
    cb.emit_jump(OP_JUMP, "sk_elem_done")
    cb.label("sk_no_elem")
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    cb.label("sk_elem_done")
    clear_ref_l(L_ELEMARR)
    clear_ref_l(L_EFF)
    tf_write_s(S_NL)

    clear_ref_l(L_APCOST)
    cb.label("sk_next")
    clear_ref_l(L_SK)
    set_l_int(L_J, lambda: (load_l(L_J), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "sk_loop")

    cb.label("sk_end")
    clear_ref_l(L_SC)
    clear_ref_l(L_SKARR)
    cb.label("ldr_next")
    clear_ref_l(L_CS)
    clear_ref_l(L_CARD)
    clear_ref_l(L_LDR)
    set_l_int(L_I, lambda: (load_l(L_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "ldr_loop")
    cb.label("ldr_end")

    # ---- BENCH CARDS (only dumped when mid-battle Leader Swap is currently enabled!) ----
    emit_method0_on_l(L_PCR, FN_PCR_IS_ENABLE)
    cb.emit_jump(OP_IFZ, "bench_done")
    set_l_int(
        L_N,
        lambda: (
            load_g(G_PLAYER_CARD),
            cb.emit(OP_PUSH, M_PCC_ORG),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRUCT),
        ),
    )
    set_l_int(L_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("b_org_loop")
    load_l(L_I)
    load_l(L_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "bench_done")
    store_owned_ref_l(
        L_ORG,
        lambda: (
            load_g(G_PLAYER_CARD),
            cb.emit(OP_PUSH, M_PCC_ORG),
            cb.emit(OP_REF),
            load_l(L_I),
            cb.emit(OP_CALLHLL, HLL_ARR_AT[0], HLL_ARR_AT[1], AIN_STRUCT),
        ),
    )
    load_l(L_ORG)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "b_org_next")
    set_l_int(
        L_M,
        lambda: (
            emit_member_on_l(L_ORG, M_OCC_CARD),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRUCT),
        ),
    )
    set_l_int(L_J, lambda: cb.emit(OP_PUSH, 0))
    cb.label("b_card_loop")
    load_l(L_J)
    load_l(L_M)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "b_org_next")
    store_owned_ref_l(
        L_CARD,
        lambda: (
            emit_member_on_l(L_ORG, M_OCC_CARD),
            load_l(L_J),
            cb.emit(OP_CALLHLL, HLL_ARR_AT[0], HLL_ARR_AT[1], AIN_STRUCT),
        ),
    )
    load_l(L_CARD)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "b_card_next")
    load_l(L_CARD)
    cb.emit(OP_CALLFUNC, FN_IS_ORG_CARD)
    cb.emit_jump(OP_IFZ, "b_card_next")
    # Skip cards already deployed in g_party
    set_l_str(L_TMPSTR, lambda: emit_method0_on_l(L_CARD, FN_CARD_ID))
    load_g(G_PARTY)
    cb.emit(OP_PUSH, FN_PARTY_FIND_CARD)
    load_l(L_TMPSTR)
    cb.emit(OP_A_REF)
    cb.emit(OP_CALLMETHOD, 1)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_NOTE)
    cb.emit_jump(OP_IFNZ, "b_card_next")
    # BENCH\t<card_id>\t<name>\t<org_id>\t<elem>\t<star>\t<atk>\t<hp>\n
    tf_write_s(S_BENCH)
    tf_write_clean(lambda: (load_l(L_TMPSTR), cb.emit(OP_A_REF)))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(L_CARD, FN_CARD_VIEW_NAME))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_CARD, FN_CARD_ORG_ID))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_CARD, FN_CARD_ELEMENT))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_CARD, FN_CARD_STAR))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_CARD, FN_CARD_TOTAL_ATK))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_CARD, FN_CARD_TOTAL_HP))
    tf_write_s(S_NL)
    # Skills on bench card
    store_owned_ref_l(L_SKARR, lambda: emit_method0_on_l(L_CARD, FN_CARD_SKILLS))
    set_l_int(L_SN, lambda: (load_l(L_SKARR), cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_REF_STRUCT)))
    set_l_int(L_K, lambda: cb.emit(OP_PUSH, 0))
    cb.label("b_sk_loop")
    load_l(L_K)
    load_l(L_SN)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "b_sk_end")
    store_owned_ref_l(
        L_SK,
        lambda: (load_l(L_SKARR), load_l(L_K), cb.emit(OP_CALLHLL, HLL_ARR_AT[0], HLL_ARR_AT[1], AIN_REF_STRUCT)),
    )
    load_l(L_SK)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "b_sk_next")
    tf_write_s(S_BSK)
    tf_write_clean(lambda: (load_l(L_TMPSTR), cb.emit(OP_A_REF)))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(L_SK, FN_SKILL_NAME))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_SK, FN_SKILL_COST_AP))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_SK, FN_SKILL_KIND))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_SK, FN_SKILL_IS_ATTACK))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(L_SK, FN_SKILL_HEAL_PCT))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(L_SK, FN_SKILL_DESC))
    tf_write_s(S_NL)
    cb.label("b_sk_next")
    clear_ref_l(L_SK)
    set_l_int(L_K, lambda: (load_l(L_K), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "b_sk_loop")
    cb.label("b_sk_end")
    clear_ref_l(L_SKARR)
    cb.label("b_card_next")
    clear_ref_l(L_CARD)
    set_l_int(L_J, lambda: (load_l(L_J), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "b_card_loop")
    cb.label("b_org_next")
    clear_ref_l(L_ORG)
    set_l_int(L_I, lambda: (load_l(L_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "b_org_loop")
    cb.label("bench_done")
    clear_ref_l(L_PCR)

    # ---- RECENT BATTLE LOGS (last up to 8 lines from g_battleContext.Logs.m_logLines) ----
    store_owned_ref_l(L_LOGCOL, lambda: emit_method0_on_g(G_BATTLE_CTX, FN_BC_LOGS))
    set_l_int(
        L_N,
        lambda: (
            emit_member_on_l(L_LOGCOL, M_BLC_LINES),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRUCT),
        ),
    )
    # start = max(0, n - 8)
    set_l_int(L_I, lambda: (load_l(L_N), cb.emit(OP_PUSH, 8), cb.emit(OP_SUB)))
    load_l(L_I)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "log_loop")
    set_l_int(L_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("log_loop")
    load_l(L_I)
    load_l(L_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "log_end")
    # m_logLines[i] via Array.At (returns ref struct<BattleLogLine>)
    store_owned_ref_l(
        L_LOGLINE,
        lambda: (
            emit_member_on_l(L_LOGCOL, M_BLC_LINES),
            load_l(L_I),
            cb.emit(OP_CALLHLL, HLL_ARR_AT[0], HLL_ARR_AT[1], AIN_STRUCT),
        ),
    )
    load_l(L_LOGLINE)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "log_next")
    set_l_int(
        L_M,
        lambda: (
            emit_member_on_l(L_LOGLINE, M_BLL_LOGS),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRUCT),
        ),
    )
    set_l_int(L_J, lambda: cb.emit(OP_PUSH, 0))
    cb.label("log_inner")
    load_l(L_J)
    load_l(L_M)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "log_next")
    store_owned_ref_l(
        L_LOG,
        lambda: (
            emit_member_on_l(L_LOGLINE, M_BLL_LOGS),
            load_l(L_J),
            cb.emit(OP_CALLHLL, HLL_ARR_AT[0], HLL_ARR_AT[1], AIN_STRUCT),
        ),
    )
    load_l(L_LOG)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "log_inner_next")
    set_l_str(L_TMPSTR, lambda: emit_method0_on_l(L_LOG, FN_BL_TEXT_GET))
    load_l(L_TMPSTR)
    cb.emit(OP_CALLHLL, HLL_STR_EMPTY[0], HLL_STR_EMPTY[1], -1)
    cb.emit_jump(OP_IFNZ, "log_inner_next")
    tf_write_s(S_LOG)
    tf_write_clean(lambda: (load_l(L_TMPSTR), cb.emit(OP_A_REF)))
    tf_write_s(S_NL)
    cb.label("log_inner_next")
    clear_ref_l(L_LOG)
    set_l_int(L_J, lambda: (load_l(L_J), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "log_inner")
    cb.label("log_next")
    clear_ref_l(L_LOGLINE)
    set_l_int(L_I, lambda: (load_l(L_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "log_loop")
    cb.label("log_end")
    clear_ref_l(L_LOGCOL)

    # ---- END SENTINEL + CLOSE + COPY TO state.r10 ----
    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_STATE_FILE)
    push_dir_plus(S_STATE_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)

    cb.label("dump_exit")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_DUMP_STATE)
    func_entries.append(
        _pack_func_entry(addr_dump, "AutoRPG_DumpState", AinType(AIN_VOID, -1, 0), 0, dump_locals, enc)
    )

    # =========================================================================
    # FN 5: AutoRPG_OnSelectorEnable(val: int) -> void
    # =========================================================================
    cb.emit(OP_FUNC, FN_ON_SEL)
    addr_sel = cb.pc
    load_l(0)
    cb.emit_jump(OP_IFNZ, "sel_enable")
    # Disable selector -> idle
    set_g_int(G_WAITING, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_IDLE)
    cb.emit(OP_RETURN)

    cb.label("sel_enable")
    # Only activate when inside a valid SceneBattle with BattleContext & Enemy
    load_g(G_BATTLE)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "sel_done")
    load_g(G_BATTLE_CTX)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "sel_done")
    load_g(G_ENEMY)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "sel_done")

    set_g_int(G_SEQ, lambda: (load_g(G_SEQ), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_CMD_FILE)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)
    cb.emit(OP_CALLFUNC, FN_DUMP_STATE)
    set_g_int(G_WAITING, lambda: cb.emit(OP_PUSH, 1))
    set_g_int(G_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.label("sel_done")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_SEL)
    func_entries.append(
        _pack_func_entry(
            addr_sel,
            "AutoRPG_OnSelectorEnable",
            AinType(AIN_VOID, -1, 0),
            1,
            [_VarSpec("val", AinType(AIN_INT, -1, 0))],
            enc,
        )
    )

    # =========================================================================
    # FN 6: AutoRPG_OnFrame() -> void
    # =========================================================================
    frame_locals = [
        _VarSpec("cmd_text", AinType(AIN_STRING, -1, 0)),                               # 0
        _VarSpec("lines", AinType(AIN_ARRAY, -1, 1, AinType(AIN_STRING, -1, 0))),       # 1
        _VarSpec("c_seq", AinType(AIN_INT, -1, 0)),                                     # 2
        _VarSpec("c_kind", AinType(AIN_INT, -1, 0)),                                    # 3
        _VarSpec("c_pidx", AinType(AIN_INT, -1, 0)),                                    # 4
        _VarSpec("c_sidx", AinType(AIN_INT, -1, 0)),                                    # 5
        _VarSpec("r_ldr", AinType(AIN_REF_STRUCT, ST_LEADER_CARD, 0)),                  # 6
        _VarSpec("r_ap", AinType(AIN_REF_STRUCT, ST_ACTION_POINT, 0)),                  # 7
        _VarSpec("card_id", AinType(AIN_STRING, -1, 0)),                                # 8
        _VarSpec("r_pcr", AinType(AIN_REF_STRUCT, ST_PARTY_CHANGE_ROUND, 0)),           # 9
    ]
    F_TEXT, F_LINES, F_SEQ, F_KIND, F_PIDX, F_SIDX, F_LDR, F_AP, F_CARDID, F_PCR = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9

    cb.emit(OP_FUNC, FN_ON_FRAME)
    addr_frame = cb.pc
    # Fast-path exit outside battle (nanoseconds!)
    load_g(G_BATTLE)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "fr_ret")

    # Detect battle end even while animating (g_autorpg_waiting == 0)
    load_g(G_BATTLE_CTX)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "fr_abort_battle")
    load_g(G_ENEMY)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "fr_abort_battle")
    load_g(G_BATTLE)
    cb.emit(OP_PUSH, M_SB_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_FINISH)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFNZ, "fr_abort_battle")

    # If not awaiting player input (e.g. skill/enemy animation running), return immediately
    load_g(G_WAITING)
    cb.emit_jump(OP_IFZ, "fr_ret")

    # Check m_sceneStack.IsActive -> yield if user opened Menu/Party/Help
    load_g(G_BATTLE)
    cb.emit(OP_PUSH, M_SB_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_ACTIVE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFZ, "fr_ret")

    # Poll every 6 frames (~10 Hz)
    set_g_int(G_TICK, lambda: (load_g(G_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_TICK)
    cb.emit(OP_PUSH, 6)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "fr_ret")
    set_g_int(G_TICK, lambda: cb.emit(OP_PUSH, 0))

    # Check if command.r10 exists
    push_dir_plus(S_CMD_FILE)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "fr_ret")

    # Read command.r10 & delete immediately
    set_l_str(F_TEXT, lambda: cb.emit(OP_S_PUSH, S_EMPTY))
    push_dir_plus(S_CMD_FILE)
    load_l(F_TEXT)
    cb.emit(OP_CALLHLL, HLL_TF_READALL[0], HLL_TF_READALL[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_CMD_FILE)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)

    # Split lines via splitToken(ref lines, text, "\n", 0)
    load_l(F_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_FREE[0], HLL_ARR_FREE[1], AIN_STRING)
    load_l(F_LINES)
    load_l(F_TEXT)
    cb.emit(OP_A_REF)
    cb.emit(OP_S_PUSH, S_NL)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_CALLFUNC, FN_SPLIT_TOKEN)

    # Verify >= 4 lines
    load_l(F_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING)
    cb.emit(OP_PUSH, 4)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "fr_ret")

    # Parse seq, kind, party_idx, skill_idx
    def parse_line_int(dst_local: int, line_idx: int) -> None:
        set_l_int(
            dst_local,
            lambda: (
                load_l(F_LINES),
                cb.emit(OP_PUSH, line_idx),
                cb.emit(OP_REF),
                cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1),
            ),
        )

    parse_line_int(F_SEQ, 0)
    parse_line_int(F_KIND, 1)
    parse_line_int(F_PIDX, 2)
    parse_line_int(F_SIDX, 3)

    # Verify seq matches current g_autorpg_seq
    load_l(F_SEQ)
    load_g(G_SEQ)
    cb.emit(OP_NOTE)
    cb.emit_jump(OP_IFNZ, "fr_ret")

    # Clear waiting + write IDLE BEFORE dispatching action (zero re-entrancy!)
    set_g_int(G_WAITING, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_IDLE)

    # kind == 1 -> Skill
    load_l(F_KIND)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "fr_chk_end")
    # Verify skill is still usable
    load_l(F_PIDX)
    load_l(F_SIDX)
    cb.emit(OP_CALLFUNC, FN_SKILL_IS_USABLE)
    cb.emit_jump(OP_IFZ, "fr_redump")
    store_owned_ref_l(
        F_LDR,
        lambda: (load_g(G_PARTY), cb.emit(OP_PUSH, FN_PARTY_GET_LEADER), load_l(F_PIDX), cb.emit(OP_CALLMETHOD, 1)),
    )
    load_l(F_LDR)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "fr_redump")
    set_l_str(F_CARDID, lambda: emit_method0_on_l(F_LDR, FN_LEADER_CARD_ID))
    clear_ref_l(F_LDR)
    load_g(G_BATTLE)
    cb.emit(OP_PUSH, FN_SB_ON_CLICK_SKILL)
    load_l(F_CARDID)
    cb.emit(OP_A_REF)
    load_l(F_SIDX)
    cb.emit(OP_CALLMETHOD, 2)
    cb.emit(OP_RETURN)

    # kind == 2 -> End Turn
    cb.label("fr_chk_end")
    load_l(F_KIND)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "fr_chk_def")
    load_g(G_BATTLE)
    cb.emit(OP_PUSH, FN_SB_POST_TURN)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit(OP_RETURN)

    # kind == 3 -> Defence (requires AP > 0)
    cb.label("fr_chk_def")
    load_l(F_KIND)
    cb.emit(OP_PUSH, 3)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "fr_chk_swap")
    store_owned_ref_l(F_AP, lambda: emit_method0_on_g(G_BATTLE_CTX, FN_BC_AP))
    emit_method0_on_l(F_AP, FN_AP_VAL)
    clear_ref_l(F_AP)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_GT)
    cb.emit_jump(OP_IFZ, "fr_redump")
    load_g(G_BATTLE)
    cb.emit(OP_PUSH, FN_SB_ON_CLICK_DEFENCE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit(OP_RETURN)

    # kind == 4 -> Mid-Battle Leader Swap (requires PartyChangeRound.IsEnable == 1)
    #   lines[2] = slot_idx, lines[3] = card_id (string)
    cb.label("fr_chk_swap")
    load_l(F_KIND)
    cb.emit(OP_PUSH, 4)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "fr_redump")
    store_owned_ref_l(F_PCR, lambda: emit_method0_on_g(G_BATTLE_CTX, FN_BC_PARTY_CHG))
    emit_method0_on_l(F_PCR, FN_PCR_IS_ENABLE)
    cb.emit_jump(OP_IFZ, "fr_swap_fail")
    set_l_str(
        F_CARDID,
        lambda: (load_l(F_LINES), cb.emit(OP_PUSH, 3), cb.emit(OP_REF), cb.emit(OP_A_REF)),
    )
    load_l(F_CARDID)
    cb.emit(OP_CALLHLL, HLL_STR_EMPTY[0], HLL_STR_EMPTY[1], -1)
    cb.emit_jump(OP_IFNZ, "fr_swap_fail")
    # Guard: verify card_id actually exists and is deployable before SetCardIdAutoWithIndex!
    load_l(F_CARDID)
    cb.emit(OP_A_REF)
    cb.emit(OP_CALLFUNC, FN_IS_ORG_CARD_ID)
    cb.emit_jump(OP_IFZ, "fr_swap_fail")
    # Apply swap identically to CardSwitcher + SceneBattle@OnClickParty
    cb.emit(OP_CALLFUNC, FN_CS_ERASE_HASTE)
    load_g(G_PARTY)
    cb.emit(OP_PUSH, FN_PARTY_SET_AUTO)
    load_l(F_PIDX)
    load_l(F_CARDID)
    cb.emit(OP_A_REF)
    cb.emit(OP_CALLMETHOD, 2)
    emit_method0_on_g(G_PARTY, FN_PARTY_RECALC)
    load_g(G_BATTLE)
    cb.emit(OP_PUSH, M_SB_SELECTOR)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SEL_RESET_CARD)
    cb.emit(OP_CALLMETHOD, 0)
    load_g(G_BATTLE)
    cb.emit(OP_PUSH, M_SB_SELECTOR)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SEL_UPDATE_SEL)
    cb.emit(OP_CALLMETHOD, 0)
    load_l(F_PCR)
    cb.emit(OP_PUSH, FN_PCR_SET_CHANGED)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_CALLMETHOD, 1)
    clear_ref_l(F_PCR)
    # Re-enable selector (also triggers AutoRPG_OnSelectorEnable(1) -> dumps fresh state.r10!)
    load_g(G_BATTLE)
    cb.emit(OP_PUSH, M_SB_SELECTOR)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SEL_SET_CTRL)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_CALLMETHOD, 1)
    cb.emit(OP_RETURN)

    cb.label("fr_swap_fail")
    clear_ref_l(F_PCR)

    # Race / invalid command fallback: bump seq & republish current state
    cb.label("fr_redump")
    clear_ref_l(F_LDR)
    set_g_int(G_SEQ, lambda: (load_g(G_SEQ), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit(OP_CALLFUNC, FN_DUMP_STATE)
    set_g_int(G_WAITING, lambda: cb.emit(OP_PUSH, 1))
    cb.emit(OP_RETURN)

    cb.label("fr_abort_battle")
    set_g_int(G_WAITING, lambda: cb.emit(OP_PUSH, 0))
    clear_ref_g(G_BATTLE)
    cb.emit(OP_CALLFUNC, FN_WRITE_IDLE)
    cb.label("fr_ret")
    cb.emit(OP_CALLFUNC, FN_ON_CARD_FRAME)
    cb.emit(OP_CALLFUNC, FN_ON_RES_FRAME)
    cb.emit(OP_CALLFUNC, FN_ON_MAP_FRAME)
    cb.emit(OP_CALLFUNC, FN_ON_BINFO_FRAME)
    cb.emit(OP_CALLFUNC, FN_ON_POPUP_FRAME)
    cb.emit(OP_CALLFUNC, FN_ON_ADV_SKIP_FRAME)
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_FRAME)
    func_entries.append(
        _pack_func_entry(addr_frame, "AutoRPG_OnFrame", AinType(AIN_VOID, -1, 0), 0, frame_locals, enc)
    )

    # =========================================================================
    # FN 8: AutoRPG_WriteCardIdle() -> void
    # =========================================================================
    cb.emit(OP_FUNC, FN_WRITE_CARD_IDLE)
    addr_card_idle = cb.pc
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_CARD_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "cidle_done")
    tf_write_s(S_CARD_IDLE)
    tf_write_int(lambda: load_g(G_CARD_SEQ))
    tf_write_s(S_NL)
    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_CARD_FILE)
    push_dir_plus(S_CARD_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)
    cb.label("cidle_done")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_WRITE_CARD_IDLE)
    func_entries.append(
        _pack_func_entry(addr_card_idle, "AutoRPG_WriteCardIdle", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 9: AutoRPG_OnCardEnter() -> void
    # =========================================================================
    cb.emit(OP_FUNC, FN_ON_CARD_ENTER)
    addr_card_enter = cb.pc
    set_g_int(G_CARD_WAIT, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_CARD_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_CARD_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)
    cb.emit(OP_CALLFUNC, FN_WRITE_CARD_IDLE)
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_CARD_ENTER)
    func_entries.append(
        _pack_func_entry(addr_card_enter, "AutoRPG_OnCardEnter", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 10: AutoRPG_DumpCardSelect() -> void
    # =========================================================================
    card_dump_locals = [
        _VarSpec("i", AinType(AIN_INT, -1, 0)),                                                 # 0
        _VarSpec("j", AinType(AIN_INT, -1, 0)),                                                 # 1
        _VarSpec("n", AinType(AIN_INT, -1, 0)),                                                 # 2
        _VarSpec("m", AinType(AIN_INT, -1, 0)),                                                 # 3
        _VarSpec("skip", AinType(AIN_INT, -1, 0)),                                              # 4
        _VarSpec("r_cv", AinType(AIN_REF_STRUCT, ST_GETCARD_VIEW, 0)),                          # 5
        _VarSpec("r_card", AinType(AIN_REF_STRUCT, ST_PLAYER_CARD, 0)),                         # 6
        _VarSpec("r_skarr", AinType(80, -1, 1, AinType(AIN_REF_STRUCT, ST_PLAYER_SKILL, 0))),   # 7
        _VarSpec("r_sk", AinType(AIN_REF_STRUCT, ST_PLAYER_SKILL, 0)),                          # 8
        _VarSpec("r_ldr", AinType(AIN_REF_STRUCT, ST_LEADER_CARD, 0)),                          # 9
    ]
    C_I, C_J, C_N, C_M, C_SKIP = 0, 1, 2, 3, 4
    C_CV, C_CARD, C_SKARR, C_SK, C_LDR = 5, 6, 7, 8, 9

    cb.emit(OP_FUNC, FN_DUMP_CARD)
    addr_dump_card = cb.pc
    load_g(G_GETCARD)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "cdump_exit")

    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_CARD_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "cdump_exit")

    # CARD_HEADER\t<seq>\t<remaining_picks>\t<total_picks>\t<box_type>\t<party_rank>\n
    tf_write_s(S_CARD_HDR)
    tf_write_int(lambda: load_g(G_CARD_SEQ))
    tf_write_s(S_TAB)
    tf_write_int(
        lambda: (
            load_g(G_GETCARD),
            cb.emit(OP_PUSH, M_SGC_COUNT),
            cb.emit(OP_REF),
            load_g(G_GETCARD),
            cb.emit(OP_PUSH, M_SGC_SELECTED),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_INT),
            cb.emit(OP_SUB),
        )
    )
    tf_write_s(S_TAB)
    tf_write_int(lambda: (load_g(G_GETCARD), cb.emit(OP_PUSH, M_SGC_COUNT), cb.emit(OP_REF)))
    tf_write_s(S_TAB)
    tf_write_int(lambda: (load_g(G_GETCARD), cb.emit(OP_PUSH, M_SGC_BOXTYPE), cb.emit(OP_REF)))
    tf_write_s(S_TAB)
    tf_write_int(lambda: (load_g(G_COMMON_PARAM), cb.emit(OP_PUSH, M_PCP_RANK), cb.emit(OP_REF)))
    tf_write_s(S_NL)

    # Current party summary so AI understands roster synergy
    set_l_int(C_N, lambda: emit_method0_on_g(G_PARTY, FN_PARTY_AVAIL_CNT))
    set_l_int(C_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("cp_loop")
    load_l(C_I)
    load_l(C_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "cp_end")
    store_owned_ref_l(
        C_LDR,
        lambda: (load_g(G_PARTY), cb.emit(OP_PUSH, FN_PARTY_GET_LEADER), load_l(C_I), cb.emit(OP_CALLMETHOD, 1)),
    )
    load_l(C_LDR)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "cp_next")
    emit_method0_on_l(C_LDR, FN_LEADER_IS_EXIST)
    cb.emit_jump(OP_IFZ, "cp_next")
    store_owned_ref_l(C_CARD, lambda: emit_method0_on_l(C_LDR, FN_LEADER_CARD_INST))
    load_l(C_CARD)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "cp_next")
    tf_write_s(S_PARTY_CARD)
    tf_write_clean(lambda: emit_method0_on_l(C_CARD, FN_CARD_VIEW_NAME))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(C_CARD, FN_CARD_TOTAL_ATK))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(C_CARD, FN_CARD_TOTAL_HP))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(C_CARD, FN_CARD_STAR))
    tf_write_s(S_NL)
    cb.label("cp_next")
    clear_ref_l(C_CARD)
    clear_ref_l(C_LDR)
    set_l_int(C_I, lambda: (load_l(C_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "cp_loop")
    cb.label("cp_end")

    # Candidate cards in g_autorpg_getcard.m_view.m_cardView
    set_l_int(
        C_N,
        lambda: (
            load_g(G_GETCARD),
            cb.emit(OP_PUSH, M_SGC_VIEW),
            cb.emit(OP_REF),
            cb.emit(OP_PUSH, M_GCVC_VIEWS),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRUCT),
        ),
    )
    set_l_int(C_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("cand_loop")
    load_l(C_I)
    load_l(C_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "cand_end")

    # Check if i is already in m_selected (for 2-card pick bonus)
    set_l_int(C_SKIP, lambda: cb.emit(OP_PUSH, 0))
    set_l_int(
        C_M,
        lambda: (
            load_g(G_GETCARD),
            cb.emit(OP_PUSH, M_SGC_SELECTED),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_INT),
        ),
    )
    set_l_int(C_J, lambda: cb.emit(OP_PUSH, 0))
    cb.label("sel_chk_loop")
    load_l(C_J)
    load_l(C_M)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "sel_chk_end")
    load_g(G_GETCARD)
    cb.emit(OP_PUSH, M_SGC_SELECTED)
    cb.emit(OP_REF)
    load_l(C_J)
    cb.emit(OP_REF)
    load_l(C_I)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "sel_chk_next")
    set_l_int(C_SKIP, lambda: cb.emit(OP_PUSH, 1))
    cb.label("sel_chk_next")
    set_l_int(C_J, lambda: (load_l(C_J), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "sel_chk_loop")
    cb.label("sel_chk_end")

    load_l(C_SKIP)
    cb.emit_jump(OP_IFNZ, "cand_next")

    store_owned_ref_l(
        C_CV,
        lambda: (
            load_g(G_GETCARD),
            cb.emit(OP_PUSH, M_SGC_VIEW),
            cb.emit(OP_REF),
            cb.emit(OP_PUSH, M_GCVC_VIEWS),
            cb.emit(OP_REF),
            load_l(C_I),
            cb.emit(OP_CALLHLL, HLL_ARR_AT[0], HLL_ARR_AT[1], AIN_STRUCT),
        ),
    )
    load_l(C_CV)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "cand_next")

    # C_CARD = cv.m_card (borrowed member ref -> SP_INC when storing into local)
    cb.emit(OP_PUSHLOCALPAGE)
    cb.emit(OP_PUSH, C_CARD)
    cb.emit(OP_DUP2)
    cb.emit(OP_REF)
    emit_member_on_l(C_CV, M_GCV_CARD)
    cb.emit(OP_SWAP)
    cb.emit(OP_DELETE)
    cb.emit(OP_ASSIGN)
    cb.emit(OP_SP_INC)

    load_l(C_CARD)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "cand_next")

    # CAND\t<idx>\t<name>\t<type_str>\t<rare_str>\t<get_state_str>\t<star>\t<count>\t<org_id>\t<hp>\t<atk>\t<event_str>\n
    tf_write_s(S_CARD_CAND)
    tf_write_int(lambda: load_l(C_I))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(C_CARD, FN_CARD_VIEW_NAME))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(C_CARD, FN_CARD_TYPE_STR))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: (emit_member_on_l(C_CV, M_GCV_RARE), cb.emit(OP_CALLFUNC, FN_RARE_STR)))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: (emit_member_on_l(C_CV, M_GCV_TYPE), cb.emit(OP_CALLFUNC, FN_GCTYPE_STR)))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(C_CARD, FN_CARD_STAR))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(C_CARD, FN_CARD_COUNT))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(C_CARD, FN_CARD_ORG_ID))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(C_CARD, FN_CARD_TOTAL_HP))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(C_CARD, FN_CARD_TOTAL_ATK))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(C_CARD, FN_CARD_EVENT_STR))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(C_CARD, FN_CARD_ELEMENT))
    tf_write_s(S_NL)

    # Skills on this candidate card
    store_owned_ref_l(C_SKARR, lambda: emit_method0_on_l(C_CARD, FN_CARD_SKILLS))
    set_l_int(C_M, lambda: (load_l(C_SKARR), cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_REF_STRUCT)))
    set_l_int(C_J, lambda: cb.emit(OP_PUSH, 0))
    cb.label("csk_loop")
    load_l(C_J)
    load_l(C_M)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "csk_end")
    store_owned_ref_l(
        C_SK,
        lambda: (load_l(C_SKARR), load_l(C_J), cb.emit(OP_CALLHLL, HLL_ARR_AT[0], HLL_ARR_AT[1], AIN_REF_STRUCT)),
    )
    load_l(C_SK)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "csk_next")
    # CAND_SKILL\t<cand_idx>\t<sk_name>\t<cost_ap>\t<sk_kind>\t<sk_desc>\n
    tf_write_s(S_CARD_SKILL)
    tf_write_int(lambda: load_l(C_I))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(C_SK, FN_SKILL_NAME))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(C_SK, FN_SKILL_COST_AP))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(C_SK, FN_SKILL_KIND))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(C_SK, FN_SKILL_DESC))
    tf_write_s(S_NL)
    cb.label("csk_next")
    clear_ref_l(C_SK)
    set_l_int(C_J, lambda: (load_l(C_J), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "csk_loop")
    cb.label("csk_end")
    clear_ref_l(C_SKARR)

    cb.label("cand_next")
    clear_ref_l(C_CARD)
    clear_ref_l(C_CV)
    set_l_int(C_I, lambda: (load_l(C_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "cand_loop")
    cb.label("cand_end")

    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_CARD_FILE)
    push_dir_plus(S_CARD_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)

    cb.label("cdump_exit")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_DUMP_CARD)
    func_entries.append(
        _pack_func_entry(addr_dump_card, "AutoRPG_DumpCardSelect", AinType(AIN_VOID, -1, 0), 0, card_dump_locals, enc)
    )

    # =========================================================================
    # FN 11: AutoRPG_OnCardReady() -> void
    # =========================================================================
    cb.emit(OP_FUNC, FN_ON_CARD_READY)
    addr_card_ready = cb.pc
    load_g(G_GETCARD)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "cready_done")
    set_g_int(G_CARD_SEQ, lambda: (load_g(G_CARD_SEQ), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_CARD_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)
    cb.emit(OP_CALLFUNC, FN_DUMP_CARD)
    set_g_int(G_CARD_WAIT, lambda: cb.emit(OP_PUSH, 1))
    set_g_int(G_CARD_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.label("cready_done")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_CARD_READY)
    func_entries.append(
        _pack_func_entry(addr_card_ready, "AutoRPG_OnCardReady", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 12: AutoRPG_OnCardBusy() -> void
    # =========================================================================
    cb.emit(OP_FUNC, FN_ON_CARD_BUSY)
    addr_card_busy = cb.pc
    set_g_int(G_CARD_WAIT, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_CARD_IDLE)
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_CARD_BUSY)
    func_entries.append(
        _pack_func_entry(addr_card_busy, "AutoRPG_OnCardBusy", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 13: AutoRPG_OnCardFrame() -> void
    # =========================================================================
    cframe_locals = [
        _VarSpec("cmd_text", AinType(AIN_STRING, -1, 0)),                               # 0
        _VarSpec("lines", AinType(AIN_ARRAY, -1, 1, AinType(AIN_STRING, -1, 0))),       # 1
        _VarSpec("c_seq", AinType(AIN_INT, -1, 0)),                                     # 2
        _VarSpec("c_pick", AinType(AIN_INT, -1, 0)),                                    # 3
        _VarSpec("n_cards", AinType(AIN_INT, -1, 0)),                                   # 4
    ]
    CF_TEXT, CF_LINES, CF_SEQ, CF_PICK, CF_NCARDS = 0, 1, 2, 3, 4

    cb.emit(OP_FUNC, FN_ON_CARD_FRAME)
    addr_card_frame = cb.pc
    load_g(G_GETCARD)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "cfr_ret")

    # Check SceneGetCard.m_sceneStack.IsFinish
    load_g(G_GETCARD)
    cb.emit(OP_PUSH, M_SGC_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_FINISH)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFNZ, "cfr_abort")

    load_g(G_CARD_WAIT)
    cb.emit_jump(OP_IFZ, "cfr_ret")

    # Yield if user opened card detail popup or menu (SceneStack not active)
    load_g(G_GETCARD)
    cb.emit(OP_PUSH, M_SGC_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_ACTIVE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFZ, "cfr_ret")

    # Skip if already clicked
    load_g(G_GETCARD)
    cb.emit(OP_PUSH, M_SGC_VIEW)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, M_GCVC_CLICKED)
    cb.emit(OP_REF)
    cb.emit_jump(OP_IFNZ, "cfr_ret")

    # Poll every 6 frames
    set_g_int(G_CARD_TICK, lambda: (load_g(G_CARD_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_CARD_TICK)
    cb.emit(OP_PUSH, 6)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "cfr_ret")
    set_g_int(G_CARD_TICK, lambda: cb.emit(OP_PUSH, 0))

    push_dir_plus(S_CARD_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "cfr_ret")

    set_l_str(CF_TEXT, lambda: cb.emit(OP_S_PUSH, S_EMPTY))
    push_dir_plus(S_CARD_CMD)
    load_l(CF_TEXT)
    cb.emit(OP_CALLHLL, HLL_TF_READALL[0], HLL_TF_READALL[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_CARD_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)

    load_l(CF_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_FREE[0], HLL_ARR_FREE[1], AIN_STRING)
    load_l(CF_LINES)
    load_l(CF_TEXT)
    cb.emit(OP_A_REF)
    cb.emit(OP_S_PUSH, S_NL)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_CALLFUNC, FN_SPLIT_TOKEN)

    load_l(CF_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "cfr_ret")

    set_l_int(
        CF_SEQ,
        lambda: (load_l(CF_LINES), cb.emit(OP_PUSH, 0), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    set_l_int(
        CF_PICK,
        lambda: (load_l(CF_LINES), cb.emit(OP_PUSH, 1), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )

    load_l(CF_SEQ)
    load_g(G_CARD_SEQ)
    cb.emit(OP_NOTE)
    cb.emit_jump(OP_IFNZ, "cfr_ret")

    set_l_int(
        CF_NCARDS,
        lambda: (
            load_g(G_GETCARD),
            cb.emit(OP_PUSH, M_SGC_VIEW),
            cb.emit(OP_REF),
            cb.emit(OP_PUSH, M_GCVC_VIEWS),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRUCT),
        ),
    )
    load_l(CF_PICK)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "cfr_ret")
    load_l(CF_PICK)
    load_l(CF_NCARDS)
    cb.emit(OP_GTE)
    cb.emit_jump(OP_IFNZ, "cfr_ret")

    set_g_int(G_CARD_WAIT, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_CARD_IDLE)

    # Trigger native GetCardViewCollection@OnClick(pick_index)
    load_g(G_GETCARD)
    cb.emit(OP_PUSH, M_SGC_VIEW)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_GCVC_ONCLICK)
    load_l(CF_PICK)
    cb.emit(OP_CALLMETHOD, 1)
    cb.emit(OP_RETURN)

    cb.label("cfr_abort")
    set_g_int(G_CARD_WAIT, lambda: cb.emit(OP_PUSH, 0))
    clear_ref_g(G_GETCARD)
    cb.emit(OP_CALLFUNC, FN_WRITE_CARD_IDLE)
    cb.label("cfr_ret")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_CARD_FRAME)
    func_entries.append(
        _pack_func_entry(addr_card_frame, "AutoRPG_OnCardFrame", AinType(AIN_VOID, -1, 0), 0, cframe_locals, enc)
    )

    # =========================================================================
    # FN 15: AutoRPG_DumpResult() -> void
    #   Writes post-battle ground-truth feedback (overkill HP, treasure %,
    #   actual treasure drop flag, EXP) into `.autorpg_bridge/result.r10`.
    # =========================================================================
    cb.emit(OP_FUNC, FN_DUMP_RESULT)
    addr_dump_result = cb.pc
    load_g(G_RESULT)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "rdump_exit")

    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_RES_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "rdump_exit")

    # RESULT\t<seq>\t<enemy_name>\t<is_boss>\t<grade>\t<enemy_hp>\t<enemy_hpmax>\t<treasure_pct>\t<got_treasure>\t<exp>\nEND\n
    tf_write_s(S_RESULT)
    tf_write_int(lambda: load_g(G_RES_SEQ))
    tf_write_s(S_TAB)
    load_g(G_ENEMY)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "rdump_no_enemy")
    tf_write_clean(lambda: emit_method0_on_g(G_ENEMY, FN_ENEMY_ID))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_ENEMY, FN_ENEMY_IS_BOSS))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_ENEMY, FN_ENEMY_GRADE))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_ENEMY, FN_ENEMY_HP))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_ENEMY, FN_ENEMY_HPMAX))
    cb.emit_jump(OP_JUMP, "rdump_after_enemy")
    cb.label("rdump_no_enemy")
    tf_write_s(S_EMPTY)
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 1))
    cb.label("rdump_after_enemy")
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_BATTLE_RESULT, FN_BR_TREASURE))
    tf_write_s(S_TAB)
    tf_write_int(lambda: (load_g(G_RESULT), cb.emit(OP_PUSH, M_SBR_IS_TREASURE), cb.emit(OP_REF)))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_BATTLE_RESULT, FN_BR_EXP))
    tf_write_s(S_NL)
    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_RES_FILE)
    push_dir_plus(S_RES_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)
    cb.label("rdump_exit")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_DUMP_RESULT)
    func_entries.append(
        _pack_func_entry(addr_dump_result, "AutoRPG_DumpResult", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 16: AutoRPG_OnResultFrame() -> void
    #   1) Emits post-battle feedback (`result.r10`) once CalcResult completes (m_state >= 1).
    #   2) When opt-in `.autorpg_bridge/auto_result.flag` is present (controlled by
    #      Python when auto-pick-card is enabled & unpaused), advances SceneBattleResult
    #      at m_state == 1 (EXP summary) and m_state == 3 (treasure chest -> SceneGetCard).
    #      Never clicks when a rank-up / story dialog is active (IsActive == 0).
    # =========================================================================
    res_locals = [
        _VarSpec("r_st", AinType(AIN_INT, -1, 0)),  # 0
    ]
    cb.emit(OP_FUNC, FN_ON_RES_FRAME)
    addr_res_frame = cb.pc
    load_g(G_RESULT)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "rfr_ret")

    # If SceneBattleResult finished, release ref
    load_g(G_RESULT)
    cb.emit(OP_PUSH, M_SBR_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_FINISH)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFNZ, "rfr_clear")

    # Read current m_state
    set_l_int(
        0,
        lambda: (
            load_g(G_RESULT),
            cb.emit(OP_PUSH, M_SBR_STATE),
            cb.emit(OP_REF),
        ),
    )

    # Dump result.r10 once when m_state >= 1 (CalcResult has already run!)
    load_g(G_RES_DUMPED)
    cb.emit_jump(OP_IFNZ, "rfr_after_dump")
    load_l(0)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_GTE)
    cb.emit_jump(OP_IFZ, "rfr_after_dump")
    set_g_int(G_RES_DUMPED, lambda: cb.emit(OP_PUSH, 1))
    set_g_int(G_RES_SEQ, lambda: (load_g(G_RES_SEQ), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit(OP_CALLFUNC, FN_DUMP_RESULT)
    cb.label("rfr_after_dump")

    # Yield while any child popup / rank-up / menu is on top of SceneStack
    load_g(G_RESULT)
    cb.emit(OP_PUSH, M_SBR_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_ACTIVE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFZ, "rfr_reset_tick")

    # Only advance at clickable wait states: m_state == 1 (EXP) or m_state == 3 (Treasure)
    load_l(0)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "rfr_clickable")
    load_l(0)
    cb.emit(OP_PUSH, 3)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "rfr_reset_tick")

    cb.label("rfr_clickable")
    # Brief ~0.3s delay (18 frames) so UI settles smoothly
    set_g_int(G_RES_TICK, lambda: (load_g(G_RES_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_RES_TICK)
    cb.emit(OP_PUSH, 18)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "rfr_ret")
    set_g_int(G_RES_TICK, lambda: cb.emit(OP_PUSH, 0))

    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_AUTO_RES_FLAG)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "rfr_ret")

    # Trigger native SceneBattleResult@OnClick()
    load_g(G_RESULT)
    cb.emit(OP_PUSH, FN_SBR_ONCLICK)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit(OP_RETURN)

    cb.label("rfr_clear")
    clear_ref_g(G_RESULT)
    set_g_int(G_RES_DUMPED, lambda: cb.emit(OP_PUSH, 0))
    cb.label("rfr_reset_tick")
    set_g_int(G_RES_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.label("rfr_ret")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_RES_FRAME)
    func_entries.append(
        _pack_func_entry(addr_res_frame, "AutoRPG_OnResultFrame", AinType(AIN_VOID, -1, 0), 0, res_locals, enc)
    )

    # =========================================================================
    # FN 17: AutoRPG_WriteMapIdle() -> void
    # =========================================================================
    cb.emit(OP_FUNC, FN_WRITE_MAP_IDLE)
    addr_map_idle = cb.pc
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_MAP_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "midle_done")
    tf_write_s(S_MAP_IDLE)
    tf_write_int(lambda: load_g(G_MAP_SEQ))
    tf_write_s(S_NL)
    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_MAP_FILE)
    push_dir_plus(S_MAP_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)
    cb.label("midle_done")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_WRITE_MAP_IDLE)
    func_entries.append(
        _pack_func_entry(addr_map_idle, "AutoRPG_WriteMapIdle", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 18: AutoRPG_DumpMapState() -> void
    # =========================================================================
    map_dump_locals = [
        _VarSpec("i", AinType(AIN_INT, -1, 0)),                                 # 0
        _VarSpec("n", AinType(AIN_INT, -1, 0)),                                 # 1
        _VarSpec("r_obj", AinType(AIN_REF_STRUCT, ST_QM_OBJECT, 0)),            # 2
        _VarSpec("r_param", AinType(AIN_REF_STRUCT, ST_QM_PARAM, 0)),           # 3
        _VarSpec("r_sel", AinType(AIN_REF_STRUCT, ST_QM_SELECTION, 0)),         # 4
        _VarSpec("r_sparam", AinType(AIN_REF_STRUCT, ST_QM_PARAM, 0)),          # 5
        _VarSpec("r_nextobj", AinType(AIN_REF_STRUCT, ST_QM_OBJECT, 0)),        # 6
        _VarSpec("next_id", AinType(AIN_STRING, -1, 0)),                        # 7
    ]
    MD_I, MD_N, MD_OBJ, MD_PARAM, MD_SEL, MD_SPARAM, MD_NEXTOBJ, MD_NEXTID = 0, 1, 2, 3, 4, 5, 6, 7

    cb.emit(OP_FUNC, FN_DUMP_MAP)
    addr_dump_map = cb.pc
    load_g(G_QUESTMAP)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "mdump_exit")

    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_MAP_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "mdump_exit")

    # MAP_HEADER\t<seq>\t<quest_name>\t<place_name>\t<is_party_enable>\n
    tf_write_s(S_MAP_HDR)
    tf_write_int(lambda: load_g(G_MAP_SEQ))
    tf_write_s(S_TAB)
    # quest_name (guard m_quest != -1)
    load_g(G_QUESTMAP)
    cb.emit(OP_PUSH, M_SQM_QUEST)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "md_no_qname")
    tf_write_clean(
        lambda: (
            load_g(G_QUESTMAP),
            cb.emit(OP_PUSH, M_SQM_QUEST),
            cb.emit(OP_REF),
            cb.emit(OP_PUSH, FN_QUEST_NAME),
            cb.emit(OP_CALLMETHOD, 0),
        )
    )
    cb.emit_jump(OP_JUMP, "md_qname_done")
    cb.label("md_no_qname")
    tf_write_s(S_EMPTY)
    cb.label("md_qname_done")
    tf_write_s(S_TAB)

    # CurrentObject -> Param -> PlaceName & IsPartyEnable
    store_owned_ref_l(MD_OBJ, lambda: emit_method0_on_g(G_QUESTMAP, FN_SQM_CURR_OBJ))
    load_l(MD_OBJ)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "md_no_obj")
    store_owned_ref_l(MD_PARAM, lambda: emit_method0_on_l(MD_OBJ, FN_QMO_PARAM))
    load_l(MD_PARAM)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "md_no_obj")
    tf_write_clean(lambda: emit_method0_on_l(MD_PARAM, FN_QMP_PLACENAME))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(MD_PARAM, FN_QMP_IS_PARTY))
    cb.emit_jump(OP_JUMP, "md_obj_done")
    cb.label("md_no_obj")
    tf_write_s(S_EMPTY)
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    cb.label("md_obj_done")
    # Party HP / MaxHP (cols 5..6)
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_PARTY, FN_PARTY_HP))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_PARTY, FN_PARTY_TOTAL_HP))
    tf_write_s(S_NL)
    clear_ref_l(MD_PARAM)
    clear_ref_l(MD_OBJ)

    # Iterate g_autorpg_questmap.m_selections
    set_l_int(
        MD_N,
        lambda: (
            load_g(G_QUESTMAP),
            cb.emit(OP_PUSH, M_SQM_SELS),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_REF_STRUCT),
        ),
    )
    set_l_int(MD_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("msel_loop")
    load_l(MD_I)
    load_l(MD_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "msel_end")
    store_owned_ref_l(
        MD_SEL,
        lambda: (
            load_g(G_QUESTMAP),
            cb.emit(OP_PUSH, M_SQM_SELS),
            cb.emit(OP_REF),
            load_l(MD_I),
            cb.emit(OP_CALLHLL, HLL_ARR_AT[0], HLL_ARR_AT[1], AIN_REF_STRUCT),
        ),
    )
    load_l(MD_SEL)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "msel_next")
    # SEL\t<idx>\t<branch_type>\t<sel_type>\t<is_selectable>\t<next_node>\t<story>\t<desc>\n
    tf_write_s(S_MAP_SEL)
    tf_write_int(lambda: load_l(MD_I))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(MD_SEL, FN_QMS_BRANCH))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(MD_SEL, FN_QMS_SELTYPE))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(MD_SEL, FN_QMS_SELECTABLE))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(MD_SEL, FN_QMS_NEXTNODE))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(MD_SEL, FN_QMS_STORY))
    tf_write_s(S_TAB)
    store_owned_ref_l(MD_SPARAM, lambda: emit_method0_on_l(MD_SEL, FN_QMS_PARAM))
    load_l(MD_SPARAM)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "msel_no_desc")
    tf_write_clean(lambda: emit_method0_on_l(MD_SPARAM, FN_QMP_GET_DESC))
    cb.emit_jump(OP_JUMP, "msel_desc_done")
    cb.label("msel_no_desc")
    tf_write_s(S_EMPTY)
    cb.label("msel_desc_done")
    clear_ref_l(MD_SPARAM)
    # Next node object type preview (col 8: e.g. battle / boss / event / treasure)
    tf_write_s(S_TAB)
    set_l_str(MD_NEXTID, lambda: emit_method0_on_l(MD_SEL, FN_QMS_NEXTNODE))
    load_l(MD_NEXTID)
    cb.emit(OP_CALLHLL, HLL_STR_EMPTY[0], HLL_STR_EMPTY[1], -1)
    cb.emit_jump(OP_IFNZ, "msel_no_ntype")
    load_g(G_QUESTMAP)
    cb.emit(OP_PUSH, M_SQM_MAP)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "msel_no_ntype")
    store_owned_ref_l(
        MD_NEXTOBJ,
        lambda: (
            load_g(G_QUESTMAP),
            cb.emit(OP_PUSH, M_SQM_MAP),
            cb.emit(OP_REF),
            cb.emit(OP_PUSH, FN_QM_FIND),
            load_l(MD_NEXTID),
            cb.emit(OP_A_REF),
            cb.emit(OP_CALLMETHOD, 1),
        ),
    )
    load_l(MD_NEXTOBJ)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "msel_no_ntype")
    tf_write_clean(lambda: emit_method0_on_l(MD_NEXTOBJ, FN_QMO_TYPE))
    cb.emit_jump(OP_JUMP, "msel_ntype_done")
    cb.label("msel_no_ntype")
    tf_write_s(S_EMPTY)
    cb.label("msel_ntype_done")
    clear_ref_l(MD_NEXTOBJ)
    tf_write_s(S_NL)
    cb.label("msel_next")
    clear_ref_l(MD_SEL)
    set_l_int(MD_I, lambda: (load_l(MD_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "msel_loop")
    cb.label("msel_end")

    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_MAP_FILE)
    push_dir_plus(S_MAP_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)
    cb.label("mdump_exit")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_DUMP_MAP)
    func_entries.append(
        _pack_func_entry(addr_dump_map, "AutoRPG_DumpMapState", AinType(AIN_VOID, -1, 0), 0, map_dump_locals, enc)
    )

    # =========================================================================
    # FN 19: AutoRPG_DumpPartyState() -> void
    #   Dumps PartyBonuses (with available points), current party slots,
    #   quest advantageous elements, and all deployable cards in g_playerCard.
    # =========================================================================
    party_dump_locals = [
        _VarSpec("i", AinType(AIN_INT, -1, 0)),                                                 # 0
        _VarSpec("j", AinType(AIN_INT, -1, 0)),                                                 # 1
        _VarSpec("k", AinType(AIN_INT, -1, 0)),                                                 # 2
        _VarSpec("n", AinType(AIN_INT, -1, 0)),                                                 # 3
        _VarSpec("m", AinType(AIN_INT, -1, 0)),                                                 # 4
        _VarSpec("s_n", AinType(AIN_INT, -1, 0)),                                               # 5
        _VarSpec("r_pb", AinType(AIN_REF_STRUCT, ST_PARTY_BONUS, 0)),                           # 6
        _VarSpec("r_ldr", AinType(AIN_REF_STRUCT, ST_LEADER_CARD, 0)),                          # 7
        _VarSpec("r_card", AinType(AIN_REF_STRUCT, ST_PLAYER_CARD, 0)),                         # 8
        _VarSpec("r_org", AinType(AIN_REF_STRUCT, ST_ORG_CARD_COL, 0)),                         # 9
        _VarSpec("r_skarr", AinType(80, -1, 1, AinType(AIN_REF_STRUCT, ST_PLAYER_SKILL, 0))),   # 10
        _VarSpec("r_sk", AinType(AIN_REF_STRUCT, ST_PLAYER_SKILL, 0)),                          # 11
        _VarSpec("r_advarr", AinType(80, -1, 1, AinType(AIN_INT, -1, 0))),                      # 12
    ]
    PD_I, PD_J, PD_K, PD_N, PD_M, PD_SN = 0, 1, 2, 3, 4, 5
    PD_PB, PD_LDR, PD_CARD, PD_ORG, PD_SKARR, PD_SK, PD_ADV = 6, 7, 8, 9, 10, 11, 12

    cb.emit(OP_FUNC, FN_DUMP_PARTY)
    addr_dump_party = cb.pc
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_PARTY_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "pdump_exit")

    # PARTY_HEADER\t<seq>\t<avail_slots>\t<bonus_total_pts>\t<bonus_avail_pts>\t<party_rank>\n
    tf_write_s(S_PARTY_HDR)
    tf_write_int(lambda: load_g(G_MAP_SEQ))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_PARTY, FN_PARTY_AVAIL_CNT))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_PARTY_BONUS, FN_PB_GET_PT))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_PARTY_BONUS, FN_PB_AVAIL_PT))
    tf_write_s(S_TAB)
    tf_write_int(lambda: (load_g(G_COMMON_PARAM), cb.emit(OP_PUSH, M_PCP_RANK), cb.emit(OP_REF)))
    tf_write_s(S_NL)

    # Quest AdvantageElements (if in SceneQuestMap with valid m_quest)
    load_g(G_QUESTMAP)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pd_adv_done")
    load_g(G_QUESTMAP)
    cb.emit(OP_PUSH, M_SQM_QUEST)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pd_adv_done")
    store_owned_ref_l(
        PD_ADV,
        lambda: (
            load_g(G_QUESTMAP),
            cb.emit(OP_PUSH, M_SQM_QUEST),
            cb.emit(OP_REF),
            cb.emit(OP_PUSH, FN_QUEST_ADV_ELEM),
            cb.emit(OP_CALLMETHOD, 0),
        ),
    )
    load_l(PD_ADV)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pd_adv_done")
    set_l_int(PD_N, lambda: (load_l(PD_ADV), cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_INT)))
    set_l_int(PD_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("pd_adv_loop")
    load_l(PD_I)
    load_l(PD_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "pd_adv_done")
    tf_write_s(S_ADV_ELEM)
    tf_write_int(lambda: (load_l(PD_ADV), load_l(PD_I), cb.emit(OP_REF)))
    tf_write_s(S_NL)
    set_l_int(PD_I, lambda: (load_l(PD_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "pd_adv_loop")
    cb.label("pd_adv_done")
    clear_ref_l(PD_ADV)

    # All PartyBonuses (PB\t<idx>\t<name>\t<val>\t<is_use>\t<is_fixed>\t<is_enable>\t<desc>\n)
    set_l_int(PD_N, lambda: emit_method0_on_g(G_PARTY_BONUS, FN_PB_COUNT))
    set_l_int(PD_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("pd_pb_loop")
    load_l(PD_I)
    load_l(PD_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "pd_pb_end")
    store_owned_ref_l(
        PD_PB,
        lambda: (load_g(G_PARTY_BONUS), cb.emit(OP_PUSH, FN_PB_GET), load_l(PD_I), cb.emit(OP_CALLMETHOD, 1)),
    )
    load_l(PD_PB)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pd_pb_next")
    tf_write_s(S_PB)
    tf_write_int(lambda: load_l(PD_I))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(PD_PB, FN_PB_NAME))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(PD_PB, FN_PB_VAL))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(PD_PB, FN_PB_IS_USE))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(PD_PB, FN_PB_IS_FIXED))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(PD_PB, FN_PB_IS_ENABLE))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(PD_PB, FN_PB_DESC))
    tf_write_s(S_NL)
    cb.label("pd_pb_next")
    clear_ref_l(PD_PB)
    set_l_int(PD_I, lambda: (load_l(PD_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "pd_pb_loop")
    cb.label("pd_pb_end")

    # Current Party Slots (SLOT\t<slot_idx>\t<card_id>\t<name>\t<org_id>\t<elem>\t<star>\t<atk>\t<hp>\n)
    set_l_int(PD_N, lambda: emit_method0_on_g(G_PARTY, FN_PARTY_AVAIL_CNT))
    set_l_int(PD_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("pd_slot_loop")
    load_l(PD_I)
    load_l(PD_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "pd_slot_end")
    store_owned_ref_l(
        PD_LDR,
        lambda: (load_g(G_PARTY), cb.emit(OP_PUSH, FN_PARTY_GET_LEADER), load_l(PD_I), cb.emit(OP_CALLMETHOD, 1)),
    )
    load_l(PD_LDR)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pd_slot_empty")
    emit_method0_on_l(PD_LDR, FN_LEADER_IS_EXIST)
    cb.emit_jump(OP_IFZ, "pd_slot_empty")
    store_owned_ref_l(PD_CARD, lambda: emit_method0_on_l(PD_LDR, FN_LEADER_CARD_INST))
    load_l(PD_CARD)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pd_slot_empty")
    tf_write_s(S_SLOT)
    tf_write_int(lambda: load_l(PD_I))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(PD_CARD, FN_CARD_ID))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(PD_CARD, FN_CARD_VIEW_NAME))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(PD_CARD, FN_CARD_ORG_ID))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(PD_CARD, FN_CARD_ELEMENT))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(PD_CARD, FN_CARD_STAR))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(PD_CARD, FN_CARD_TOTAL_ATK))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(PD_CARD, FN_CARD_TOTAL_HP))
    tf_write_s(S_NL)
    cb.emit_jump(OP_JUMP, "pd_slot_next")
    cb.label("pd_slot_empty")
    tf_write_s(S_SLOT)
    tf_write_int(lambda: load_l(PD_I))
    tf_write_s(S_TAB)
    tf_write_s(S_EMPTY)
    tf_write_s(S_TAB)
    tf_write_s(S_EMPTY)
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    tf_write_s(S_NL)
    cb.label("pd_slot_next")
    clear_ref_l(PD_CARD)
    clear_ref_l(PD_LDR)
    set_l_int(PD_I, lambda: (load_l(PD_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "pd_slot_loop")
    cb.label("pd_slot_end")

    # Deployable Card Pool across g_playerCard.m_org
    set_l_int(
        PD_N,
        lambda: (
            load_g(G_PLAYER_CARD),
            cb.emit(OP_PUSH, M_PCC_ORG),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRUCT),
        ),
    )
    set_l_int(PD_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("pd_org_loop")
    load_l(PD_I)
    load_l(PD_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "pd_org_end")
    store_owned_ref_l(
        PD_ORG,
        lambda: (
            load_g(G_PLAYER_CARD),
            cb.emit(OP_PUSH, M_PCC_ORG),
            cb.emit(OP_REF),
            load_l(PD_I),
            cb.emit(OP_CALLHLL, HLL_ARR_AT[0], HLL_ARR_AT[1], AIN_STRUCT),
        ),
    )
    load_l(PD_ORG)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pd_org_next")
    set_l_int(
        PD_M,
        lambda: (
            emit_member_on_l(PD_ORG, M_OCC_CARD),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRUCT),
        ),
    )
    set_l_int(PD_J, lambda: cb.emit(OP_PUSH, 0))
    cb.label("pd_card_loop")
    load_l(PD_J)
    load_l(PD_M)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "pd_org_next")
    store_owned_ref_l(
        PD_CARD,
        lambda: (
            emit_member_on_l(PD_ORG, M_OCC_CARD),
            load_l(PD_J),
            cb.emit(OP_CALLHLL, HLL_ARR_AT[0], HLL_ARR_AT[1], AIN_STRUCT),
        ),
    )
    load_l(PD_CARD)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pd_card_next")
    load_l(PD_CARD)
    cb.emit(OP_CALLFUNC, FN_IS_ORG_CARD)
    cb.emit_jump(OP_IFZ, "pd_card_next")

    # POOL\t<card_id>\t<name>\t<org_id>\t<elem>\t<star>\t<atk>\t<hp>\n
    tf_write_s(S_POOL)
    tf_write_clean(lambda: emit_method0_on_l(PD_CARD, FN_CARD_ID))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(PD_CARD, FN_CARD_VIEW_NAME))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(PD_CARD, FN_CARD_ORG_ID))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(PD_CARD, FN_CARD_ELEMENT))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(PD_CARD, FN_CARD_STAR))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(PD_CARD, FN_CARD_TOTAL_ATK))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(PD_CARD, FN_CARD_TOTAL_HP))
    tf_write_s(S_NL)

    # Skills on this pool card
    store_owned_ref_l(PD_SKARR, lambda: emit_method0_on_l(PD_CARD, FN_CARD_SKILLS))
    set_l_int(PD_SN, lambda: (load_l(PD_SKARR), cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_REF_STRUCT)))
    set_l_int(PD_K, lambda: cb.emit(OP_PUSH, 0))
    cb.label("pd_sk_loop")
    load_l(PD_K)
    load_l(PD_SN)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "pd_sk_end")
    store_owned_ref_l(
        PD_SK,
        lambda: (load_l(PD_SKARR), load_l(PD_K), cb.emit(OP_CALLHLL, HLL_ARR_AT[0], HLL_ARR_AT[1], AIN_REF_STRUCT)),
    )
    load_l(PD_SK)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pd_sk_next")
    # PSK\t<card_id>\t<sk_name>\t<cost_ap>\t<kind>\t<is_atk>\t<heal_pct>\t<desc>\n
    tf_write_s(S_PSK)
    tf_write_clean(lambda: emit_method0_on_l(PD_CARD, FN_CARD_ID))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(PD_SK, FN_SKILL_NAME))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(PD_SK, FN_SKILL_COST_AP))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(PD_SK, FN_SKILL_KIND))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(PD_SK, FN_SKILL_IS_ATTACK))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(PD_SK, FN_SKILL_HEAL_PCT))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(PD_SK, FN_SKILL_DESC))
    tf_write_s(S_NL)
    cb.label("pd_sk_next")
    clear_ref_l(PD_SK)
    set_l_int(PD_K, lambda: (load_l(PD_K), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "pd_sk_loop")
    cb.label("pd_sk_end")
    clear_ref_l(PD_SKARR)

    cb.label("pd_card_next")
    clear_ref_l(PD_CARD)
    set_l_int(PD_J, lambda: (load_l(PD_J), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "pd_card_loop")

    cb.label("pd_org_next")
    clear_ref_l(PD_ORG)
    set_l_int(PD_I, lambda: (load_l(PD_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "pd_org_loop")
    cb.label("pd_org_end")

    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_PARTY_FILE)
    push_dir_plus(S_PARTY_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)
    cb.label("pdump_exit")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_DUMP_PARTY)
    func_entries.append(
        _pack_func_entry(addr_dump_party, "AutoRPG_DumpPartyState", AinType(AIN_VOID, -1, 0), 0, party_dump_locals, enc)
    )

    # =========================================================================
    # FN 20: AutoRPG_OnMapReady() -> void
    # =========================================================================
    cb.emit(OP_FUNC, FN_ON_MAP_READY)
    addr_map_ready = cb.pc
    load_g(G_QUESTMAP)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "mready_done")
    set_g_int(G_MAP_SEQ, lambda: (load_g(G_MAP_SEQ), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_MAP_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_PARTY_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)
    cb.emit(OP_CALLFUNC, FN_DUMP_MAP)
    cb.emit(OP_CALLFUNC, FN_DUMP_PARTY)
    set_g_int(G_MAP_WAIT, lambda: cb.emit(OP_PUSH, 1))
    set_g_int(G_MAP_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.label("mready_done")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_MAP_READY)
    func_entries.append(
        _pack_func_entry(addr_map_ready, "AutoRPG_OnMapReady", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 21: AutoRPG_OnMapBusy() -> void
    # =========================================================================
    cb.emit(OP_FUNC, FN_ON_MAP_BUSY)
    addr_map_busy = cb.pc
    set_g_int(G_MAP_WAIT, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_MAP_IDLE)
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_MAP_BUSY)
    func_entries.append(
        _pack_func_entry(addr_map_busy, "AutoRPG_OnMapBusy", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 22: AutoRPG_OnMapFrame() -> void
    #   Polls party_command.r10 (PartyBonus & Party formation updates) and
    #   map_command.r10 (single-path QuestMap auto-advance).
    # =========================================================================
    mframe_locals = [
        _VarSpec("cmd_text", AinType(AIN_STRING, -1, 0)),                               # 0
        _VarSpec("lines", AinType(AIN_ARRAY, -1, 1, AinType(AIN_STRING, -1, 0))),       # 1
        _VarSpec("c_seq", AinType(AIN_INT, -1, 0)),                                     # 2
        _VarSpec("c_arg", AinType(AIN_INT, -1, 0)),                                     # 3
        _VarSpec("n_ops", AinType(AIN_INT, -1, 0)),                                     # 4
        _VarSpec("k", AinType(AIN_INT, -1, 0)),                                         # 5
        _VarSpec("base", AinType(AIN_INT, -1, 0)),                                      # 6
        _VarSpec("op_kind", AinType(AIN_INT, -1, 0)),                                   # 7
        _VarSpec("op_i", AinType(AIN_INT, -1, 0)),                                      # 8
        _VarSpec("op_v", AinType(AIN_INT, -1, 0)),                                      # 9
        _VarSpec("op_s", AinType(AIN_STRING, -1, 0)),                                   # 10
        _VarSpec("n_lines", AinType(AIN_INT, -1, 0)),                                   # 11
    ]
    MF_TEXT, MF_LINES, MF_SEQ, MF_ARG, MF_NOPS, MF_K, MF_BASE = 0, 1, 2, 3, 4, 5, 6
    MF_KIND, MF_OPI, MF_OPV, MF_OPS, MF_NLINES = 7, 8, 9, 10, 11

    cb.emit(OP_FUNC, FN_ON_MAP_FRAME)
    addr_map_frame = cb.pc
    load_g(G_QUESTMAP)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "mfr_ret")

    # Check SceneQuestMap.m_sceneStack.IsFinish
    load_g(G_QUESTMAP)
    cb.emit(OP_PUSH, M_SQM_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_FINISH)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFNZ, "mfr_abort")

    load_g(G_MAP_WAIT)
    cb.emit_jump(OP_IFZ, "mfr_ret")

    # Yield if battle / story / party screen / menu is on top of SceneQuestMap
    load_g(G_QUESTMAP)
    cb.emit(OP_PUSH, M_SQM_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_ACTIVE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFZ, "mfr_ret")

    # Poll every 8 frames (~7.5 Hz)
    set_g_int(G_MAP_TICK, lambda: (load_g(G_MAP_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_MAP_TICK)
    cb.emit(OP_PUSH, 8)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "mfr_ret")
    set_g_int(G_MAP_TICK, lambda: cb.emit(OP_PUSH, 0))

    # --- 1) Check party_command.r10 first (PartyBonus & Party formation) ---
    push_dir_plus(S_PARTY_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "mfr_chk_mapcmd")

    set_l_str(MF_TEXT, lambda: cb.emit(OP_S_PUSH, S_EMPTY))
    push_dir_plus(S_PARTY_CMD)
    load_l(MF_TEXT)
    cb.emit(OP_CALLHLL, HLL_TF_READALL[0], HLL_TF_READALL[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_PARTY_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)

    load_l(MF_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_FREE[0], HLL_ARR_FREE[1], AIN_STRING)
    load_l(MF_LINES)
    load_l(MF_TEXT)
    cb.emit(OP_A_REF)
    cb.emit(OP_S_PUSH, S_NL)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_CALLFUNC, FN_SPLIT_TOKEN)

    set_l_int(MF_NLINES, lambda: (load_l(MF_LINES), cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING)))
    load_l(MF_NLINES)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "mfr_chk_mapcmd")

    set_l_int(
        MF_SEQ,
        lambda: (load_l(MF_LINES), cb.emit(OP_PUSH, 0), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    load_l(MF_SEQ)
    load_g(G_MAP_SEQ)
    cb.emit(OP_NOTE)
    cb.emit_jump(OP_IFNZ, "mfr_chk_mapcmd")

    set_l_int(
        MF_NOPS,
        lambda: (load_l(MF_LINES), cb.emit(OP_PUSH, 1), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    set_l_int(MF_K, lambda: cb.emit(OP_PUSH, 0))
    set_l_int(MF_BASE, lambda: cb.emit(OP_PUSH, 2))
    cb.label("mfr_op_loop")
    load_l(MF_K)
    load_l(MF_NOPS)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "mfr_op_done")
    # Ensure base + 2 < n_lines
    load_l(MF_BASE)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_ADD)
    load_l(MF_NLINES)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "mfr_op_done")

    set_l_int(
        MF_KIND,
        lambda: (load_l(MF_LINES), load_l(MF_BASE), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    set_l_int(
        MF_OPI,
        lambda: (
            load_l(MF_LINES),
            load_l(MF_BASE),
            cb.emit(OP_PUSH, 1),
            cb.emit(OP_ADD),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1),
        ),
    )
    set_l_str(
        MF_OPS,
        lambda: (
            load_l(MF_LINES),
            load_l(MF_BASE),
            cb.emit(OP_PUSH, 2),
            cb.emit(OP_ADD),
            cb.emit(OP_REF),
            cb.emit(OP_A_REF),
        ),
    )

    # op_kind == 1 -> g_partyBonus.SetUse(bool(op_s), op_i)
    load_l(MF_KIND)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "mfr_op_chk2")
    set_l_int(
        MF_OPV,
        lambda: (load_l(MF_OPS), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    load_g(G_PARTY_BONUS)
    cb.emit(OP_PUSH, FN_PB_SET_USE)
    load_l(MF_OPV)
    load_l(MF_OPI)
    cb.emit(OP_CALLMETHOD, 2)
    # Sync party available slot count immediately in case `增加领队格子` was toggled
    load_g(G_PARTY)
    cb.emit(OP_PUSH, FN_PARTY_SET_AVAIL_CNT)
    emit_method0_on_g(G_PARTY_BONUS, FN_PB_LEADER_CNT)
    cb.emit(OP_CALLMETHOD, 1)
    cb.emit_jump(OP_JUMP, "mfr_op_next")

    # op_kind == 2 -> g_party.SetCardIdAutoWithIndex(op_i, op_s) (guarded by isOrganizableCard)
    cb.label("mfr_op_chk2")
    load_l(MF_KIND)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "mfr_op_next")
    load_l(MF_OPS)
    cb.emit(OP_A_REF)
    cb.emit(OP_CALLFUNC, FN_IS_ORG_CARD_ID)
    cb.emit_jump(OP_IFZ, "mfr_op_next")
    load_g(G_PARTY)
    cb.emit(OP_PUSH, FN_PARTY_SET_AUTO)
    load_l(MF_OPI)
    load_l(MF_OPS)
    cb.emit(OP_A_REF)
    cb.emit(OP_CALLMETHOD, 2)

    cb.label("mfr_op_next")
    set_l_int(MF_K, lambda: (load_l(MF_K), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    set_l_int(MF_BASE, lambda: (load_l(MF_BASE), cb.emit(OP_PUSH, 3), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "mfr_op_loop")

    cb.label("mfr_op_done")
    emit_method0_on_g(G_PARTY, FN_PARTY_RECALC)
    cb.emit(OP_CALLFUNC, FN_DUMP_PARTY)
    cb.emit(OP_RETURN)

    # --- 2) Check map_command.r10 (single-path auto-advance) ---
    cb.label("mfr_chk_mapcmd")
    push_dir_plus(S_MAP_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "mfr_ret")

    set_l_str(MF_TEXT, lambda: cb.emit(OP_S_PUSH, S_EMPTY))
    push_dir_plus(S_MAP_CMD)
    load_l(MF_TEXT)
    cb.emit(OP_CALLHLL, HLL_TF_READALL[0], HLL_TF_READALL[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_MAP_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)

    load_l(MF_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_FREE[0], HLL_ARR_FREE[1], AIN_STRING)
    load_l(MF_LINES)
    load_l(MF_TEXT)
    cb.emit(OP_A_REF)
    cb.emit(OP_S_PUSH, S_NL)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_CALLFUNC, FN_SPLIT_TOKEN)

    load_l(MF_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "mfr_ret")

    set_l_int(
        MF_SEQ,
        lambda: (load_l(MF_LINES), cb.emit(OP_PUSH, 0), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    set_l_int(
        MF_ARG,
        lambda: (load_l(MF_LINES), cb.emit(OP_PUSH, 1), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    load_l(MF_SEQ)
    load_g(G_MAP_SEQ)
    cb.emit(OP_NOTE)
    cb.emit_jump(OP_IFNZ, "mfr_ret")

    set_g_int(G_MAP_WAIT, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_MAP_IDLE)
    load_g(G_QUESTMAP)
    cb.emit(OP_PUSH, FN_SQM_ONCLICK)
    load_l(MF_ARG)
    cb.emit(OP_CALLMETHOD, 1)
    cb.emit(OP_RETURN)

    cb.label("mfr_abort")
    set_g_int(G_MAP_WAIT, lambda: cb.emit(OP_PUSH, 0))
    clear_ref_g(G_QUESTMAP)
    cb.emit(OP_CALLFUNC, FN_WRITE_MAP_IDLE)
    cb.label("mfr_ret")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_MAP_FRAME)
    func_entries.append(
        _pack_func_entry(addr_map_frame, "AutoRPG_OnMapFrameV2", AinType(AIN_VOID, -1, 0), 0, mframe_locals, enc)
    )

    # Locate SceneBattleInformation@Run's OnClickStart lambda dynamically via `BattleInfoView@OnClickStartEvent::add`
    sbi_run_addr = ain.functions[FN_SBI_RUN].address
    FN_SBI_START_LAMBDA = -1
    pat_add_start = struct.pack("<Hi", OP_PUSH, FN_BIV_ONCLICK_START_ADD)
    for off in range(sbi_run_addr, min(sbi_run_addr + 400, orig_code_len - 16)):
        if bytes(orig_code[off : off + 6]) == pat_add_start:
            # Expect: PUSHSTRUCTPAGE (2B) + PUSH <lambda_fn_idx> (6B)
            if struct.unpack_from("<H", orig_code, off + 6)[0] == OP_PUSHSTRUCTPAGE and struct.unpack_from("<H", orig_code, off + 8)[0] == OP_PUSH:
                FN_SBI_START_LAMBDA = struct.unpack_from("<i", orig_code, off + 10)[0]
                break
    if FN_SBI_START_LAMBDA == -1:
        raise ValueError("Could not locate SceneBattleInformation OnClickStart lambda")

    # =========================================================================
    # FN 23: AutoRPG_WriteBInfoIdle() -> void
    # =========================================================================
    cb.emit(OP_FUNC, FN_WRITE_BINFO_IDLE)
    addr_bi_idle = cb.pc
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_BINFO_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "biidle_done")
    tf_write_s(S_BINFO_IDLE)
    tf_write_int(lambda: load_g(G_BINFO_SEQ))
    tf_write_s(S_NL)
    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_BINFO_FILE)
    push_dir_plus(S_BINFO_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)
    cb.label("biidle_done")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_WRITE_BINFO_IDLE)
    func_entries.append(
        _pack_func_entry(addr_bi_idle, "AutoRPG_WriteBInfoIdle", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 24: AutoRPG_DumpBInfo() -> void
    #   Dumps pre-battle enemy briefing (exact enemy/Boss, HP, race, weak point,
    #   upcoming skills) into `.autorpg_bridge/binfo_state.r10`.
    # =========================================================================
    bi_locals = [
        _VarSpec("i", AinType(AIN_INT, -1, 0)),                                 # 0
        _VarSpec("n", AinType(AIN_INT, -1, 0)),                                 # 1
        _VarSpec("r_eac", AinType(AIN_REF_STRUCT, ST_ENEMY_ACT_COL, 0)),        # 2
        _VarSpec("r_ea", AinType(AIN_REF_STRUCT, ST_ENEMY_ACT, 0)),             # 3
        _VarSpec("r_esac", AinType(AIN_REF_STRUCT, ST_ENEMY_SK_COL, 0)),        # 4
        _VarSpec("r_esa", AinType(AIN_REF_STRUCT, ST_ENEMY_SK, 0)),             # 5
        _VarSpec("r_sk", AinType(AIN_REF_STRUCT, ST_PLAYER_SKILL, 0)),          # 6
    ]
    BI_I, BI_N, BI_EAC, BI_EA, BI_ESAC, BI_ESA, BI_SK = 0, 1, 2, 3, 4, 5, 6

    cb.emit(OP_FUNC, FN_DUMP_BINFO)
    addr_dump_bi = cb.pc
    load_g(G_BINFO)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "bidump_exit")

    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_BINFO_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "bidump_exit")

    # BINFO_HEADER\t<seq>\t<enemy_name>\t<is_boss>\t<grade>\t<hp>\t<hpmax>\t<enemy_type>\t<wp_id>\t<show_wp>\t<party_hp>\t<party_max_hp>\n
    tf_write_s(S_BINFO_HDR)
    tf_write_int(lambda: load_g(G_BINFO_SEQ))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_g(G_ENEMY, FN_ENEMY_ID))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_ENEMY, FN_ENEMY_IS_BOSS))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_ENEMY, FN_ENEMY_GRADE))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_ENEMY, FN_ENEMY_HP))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_ENEMY, FN_ENEMY_HPMAX))
    tf_write_s(S_TAB)
    tf_write_clean(
        lambda: (
            emit_method0_on_g(G_ENEMY, FN_ENEMY_TYPE),
            cb.emit(OP_CALLFUNC, FN_GET_ENEMY_TYPE_STR),
        )
    )
    tf_write_s(S_TAB)
    store_owned_ref_l(BI_EAC, lambda: emit_method0_on_g(G_ENEMY, FN_ENEMY_ACTIONS))
    store_owned_ref_l(BI_EA, lambda: emit_method0_on_l(BI_EAC, FN_EA_CURRENT))
    load_l(BI_EA)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "bi_null_wp")
    tf_write_int(lambda: emit_member_on_l(BI_EA, M_EA_WEAK))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_member_on_l(BI_EA, M_EA_SHOW_WEAK))
    cb.emit_jump(OP_JUMP, "bi_wp_done")
    cb.label("bi_null_wp")
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    cb.label("bi_wp_done")
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_PARTY, FN_PARTY_HP))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_PARTY, FN_PARTY_TOTAL_HP))
    tf_write_s(S_NL)

    # Upcoming enemy intents
    load_l(BI_EA)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "bi_eact_done")
    store_owned_ref_l(BI_ESAC, lambda: emit_method0_on_l(BI_EA, FN_EA_SKILL_ACTS))
    set_l_int(BI_N, lambda: emit_method0_on_l(BI_ESAC, FN_ESA_COUNT))
    set_l_int(BI_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("bi_eact_loop")
    load_l(BI_I)
    load_l(BI_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "bi_eact_end")
    store_owned_ref_l(
        BI_ESA,
        lambda: (load_l(BI_ESAC), cb.emit(OP_PUSH, FN_ESA_GET), load_l(BI_I), cb.emit(OP_CALLMETHOD, 1)),
    )
    load_l(BI_ESA)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "bi_eact_next")
    store_owned_ref_l(BI_SK, lambda: emit_method0_on_l(BI_ESA, FN_ESA_SKILL))
    load_l(BI_SK)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "bi_eact_next")
    tf_write_s(S_ENEMY_ACT)
    tf_write_int(lambda: emit_method0_on_l(BI_ESA, FN_ESA_AVAIL))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(BI_SK, FN_SKILL_ID))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(BI_SK, FN_SKILL_NAME))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(BI_SK, FN_SKILL_DESC))
    tf_write_s(S_NL)
    cb.label("bi_eact_next")
    clear_ref_l(BI_SK)
    clear_ref_l(BI_ESA)
    set_l_int(BI_I, lambda: (load_l(BI_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "bi_eact_loop")
    cb.label("bi_eact_end")
    clear_ref_l(BI_ESAC)
    cb.label("bi_eact_done")
    clear_ref_l(BI_EA)
    clear_ref_l(BI_EAC)

    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_BINFO_FILE)
    push_dir_plus(S_BINFO_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)
    cb.label("bidump_exit")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_DUMP_BINFO)
    func_entries.append(
        _pack_func_entry(addr_dump_bi, "AutoRPG_DumpBInfo", AinType(AIN_VOID, -1, 0), 0, bi_locals, enc)
    )

    # =========================================================================
    # FN 25: AutoRPG_OnBInfoReady() -> void
    # =========================================================================
    cb.emit(OP_FUNC, FN_ON_BINFO_READY)
    addr_bi_ready = cb.pc
    load_g(G_BINFO)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "biready_done")
    set_g_int(G_BINFO_SEQ, lambda: (load_g(G_BINFO_SEQ), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_BINFO_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)
    cb.emit(OP_CALLFUNC, FN_DUMP_BINFO)
    cb.emit(OP_CALLFUNC, FN_DUMP_PARTY)
    set_g_int(G_BINFO_WAIT, lambda: cb.emit(OP_PUSH, 1))
    set_g_int(G_BINFO_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.label("biready_done")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_BINFO_READY)
    func_entries.append(
        _pack_func_entry(addr_bi_ready, "AutoRPG_OnBInfoReady", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 26: AutoRPG_OnBInfoFrame() -> void
    #   Polls binfo_command.r10 while SceneBattleInformation is waiting:
    #     Line 0: seq
    #     Line 1: start_battle (1 = click Battle Start after ops, 0 = only apply ops)
    #     Line 2: n_ops (0..N, each op is 3 lines: kind, idx_arg, val_str)
    # =========================================================================
    bframe_locals = [
        _VarSpec("cmd_text", AinType(AIN_STRING, -1, 0)),                               # 0
        _VarSpec("lines", AinType(AIN_ARRAY, -1, 1, AinType(AIN_STRING, -1, 0))),       # 1
        _VarSpec("c_seq", AinType(AIN_INT, -1, 0)),                                     # 2
        _VarSpec("c_start", AinType(AIN_INT, -1, 0)),                                   # 3
        _VarSpec("n_ops", AinType(AIN_INT, -1, 0)),                                     # 4
        _VarSpec("k", AinType(AIN_INT, -1, 0)),                                         # 5
        _VarSpec("base", AinType(AIN_INT, -1, 0)),                                      # 6
        _VarSpec("op_kind", AinType(AIN_INT, -1, 0)),                                   # 7
        _VarSpec("op_i", AinType(AIN_INT, -1, 0)),                                      # 8
        _VarSpec("op_v", AinType(AIN_INT, -1, 0)),                                      # 9
        _VarSpec("op_s", AinType(AIN_STRING, -1, 0)),                                   # 10
        _VarSpec("n_lines", AinType(AIN_INT, -1, 0)),                                   # 11
    ]
    BF_TEXT, BF_LINES, BF_SEQ, BF_START, BF_NOPS, BF_K, BF_BASE = 0, 1, 2, 3, 4, 5, 6
    BF_KIND, BF_OPI, BF_OPV, BF_OPS, BF_NLINES = 7, 8, 9, 10, 11

    cb.emit(OP_FUNC, FN_ON_BINFO_FRAME)
    addr_bi_frame = cb.pc
    load_g(G_BINFO)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "bfr_ret")

    # If SceneBattleInformation.m_isFinish == 1, release ref
    load_g(G_BINFO)
    cb.emit(OP_PUSH, M_SBI_IS_FINISH)
    cb.emit(OP_REF)
    cb.emit_jump(OP_IFNZ, "bfr_abort")

    load_g(G_BINFO_WAIT)
    cb.emit_jump(OP_IFZ, "bfr_ret")

    # Wait ~18 frames (~0.3s) for FadeIn animation before polling
    set_g_int(G_BINFO_TICK, lambda: (load_g(G_BINFO_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_BINFO_TICK)
    cb.emit(OP_PUSH, 18)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "bfr_ret")
    set_g_int(G_BINFO_TICK, lambda: cb.emit(OP_PUSH, 12))  # poll every 6 frames thereafter

    push_dir_plus(S_BINFO_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "bfr_ret")

    set_l_str(BF_TEXT, lambda: cb.emit(OP_S_PUSH, S_EMPTY))
    push_dir_plus(S_BINFO_CMD)
    load_l(BF_TEXT)
    cb.emit(OP_CALLHLL, HLL_TF_READALL[0], HLL_TF_READALL[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_BINFO_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)

    load_l(BF_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_FREE[0], HLL_ARR_FREE[1], AIN_STRING)
    load_l(BF_LINES)
    load_l(BF_TEXT)
    cb.emit(OP_A_REF)
    cb.emit(OP_S_PUSH, S_NL)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_CALLFUNC, FN_SPLIT_TOKEN)

    set_l_int(BF_NLINES, lambda: (load_l(BF_LINES), cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING)))
    load_l(BF_NLINES)
    cb.emit(OP_PUSH, 3)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "bfr_ret")

    set_l_int(
        BF_SEQ,
        lambda: (load_l(BF_LINES), cb.emit(OP_PUSH, 0), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    load_l(BF_SEQ)
    load_g(G_BINFO_SEQ)
    cb.emit(OP_NOTE)
    cb.emit_jump(OP_IFNZ, "bfr_ret")

    set_l_int(
        BF_START,
        lambda: (load_l(BF_LINES), cb.emit(OP_PUSH, 1), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    set_l_int(
        BF_NOPS,
        lambda: (load_l(BF_LINES), cb.emit(OP_PUSH, 2), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )

    set_l_int(BF_K, lambda: cb.emit(OP_PUSH, 0))
    set_l_int(BF_BASE, lambda: cb.emit(OP_PUSH, 3))
    cb.label("bfr_op_loop")
    load_l(BF_K)
    load_l(BF_NOPS)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "bfr_op_done")
    load_l(BF_BASE)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_ADD)
    load_l(BF_NLINES)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "bfr_op_done")

    set_l_int(
        BF_KIND,
        lambda: (load_l(BF_LINES), load_l(BF_BASE), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    set_l_int(
        BF_OPI,
        lambda: (
            load_l(BF_LINES),
            load_l(BF_BASE),
            cb.emit(OP_PUSH, 1),
            cb.emit(OP_ADD),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1),
        ),
    )
    set_l_str(
        BF_OPS,
        lambda: (
            load_l(BF_LINES),
            load_l(BF_BASE),
            cb.emit(OP_PUSH, 2),
            cb.emit(OP_ADD),
            cb.emit(OP_REF),
            cb.emit(OP_A_REF),
        ),
    )

    load_l(BF_KIND)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "bfr_op_chk2")
    set_l_int(
        BF_OPV,
        lambda: (load_l(BF_OPS), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    load_g(G_PARTY_BONUS)
    cb.emit(OP_PUSH, FN_PB_SET_USE)
    load_l(BF_OPV)
    load_l(BF_OPI)
    cb.emit(OP_CALLMETHOD, 2)
    # Sync party available slot count immediately in case `增加领队格子` was toggled
    load_g(G_PARTY)
    cb.emit(OP_PUSH, FN_PARTY_SET_AVAIL_CNT)
    emit_method0_on_g(G_PARTY_BONUS, FN_PB_LEADER_CNT)
    cb.emit(OP_CALLMETHOD, 1)
    cb.emit_jump(OP_JUMP, "bfr_op_next")

    cb.label("bfr_op_chk2")
    load_l(BF_KIND)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "bfr_op_next")
    load_l(BF_OPS)
    cb.emit(OP_A_REF)
    cb.emit(OP_CALLFUNC, FN_IS_ORG_CARD_ID)
    cb.emit_jump(OP_IFZ, "bfr_op_next")
    load_g(G_PARTY)
    cb.emit(OP_PUSH, FN_PARTY_SET_AUTO)
    load_l(BF_OPI)
    load_l(BF_OPS)
    cb.emit(OP_A_REF)
    cb.emit(OP_CALLMETHOD, 2)

    cb.label("bfr_op_next")
    set_l_int(BF_K, lambda: (load_l(BF_K), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    set_l_int(BF_BASE, lambda: (load_l(BF_BASE), cb.emit(OP_PUSH, 3), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "bfr_op_loop")

    cb.label("bfr_op_done")
    load_l(BF_NOPS)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_GT)
    cb.emit_jump(OP_IFZ, "bfr_chk_start")
    emit_method0_on_g(G_PARTY, FN_PARTY_RECALC)
    cb.emit(OP_CALLFUNC, FN_DUMP_PARTY)

    cb.label("bfr_chk_start")
    load_l(BF_START)
    cb.emit_jump(OP_IFZ, "bfr_ret")
    set_g_int(G_BINFO_WAIT, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_BINFO_IDLE)
    # Trigger native SceneBattleInformation OnClickStart lambda!
    load_g(G_BINFO)
    cb.emit(OP_PUSH, FN_SBI_START_LAMBDA)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit(OP_RETURN)

    cb.label("bfr_abort")
    set_g_int(G_BINFO_WAIT, lambda: cb.emit(OP_PUSH, 0))
    clear_ref_g(G_BINFO)
    cb.emit(OP_CALLFUNC, FN_WRITE_BINFO_IDLE)
    cb.label("bfr_ret")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_BINFO_FRAME)
    func_entries.append(
        _pack_func_entry(addr_bi_frame, "AutoRPG_OnBInfoFrame", AinType(AIN_VOID, -1, 0), 0, bframe_locals, enc)
    )

    # =========================================================================
    # FN 27: AutoRPG_OnPopupFrame() -> void
    #   Cleanly auto-dismisses non-interactive card popups when `auto_result.flag`
    #   is present (`ScenePlayerDetailNewCard`, `SceneQuestMapGetCardDialog`),
    #   and auto-skips previously seen event summaries (`SceneSummary`) ONLY when
    #   the explicit opt-in `auto_skip_summary.flag` is present.
    # =========================================================================
    cb.emit(OP_FUNC, FN_ON_POPUP_FRAME)
    addr_popup_frame = cb.pc

    # --- 1) ScenePlayerDetailNewCard (new card showcase X close) ---
    load_g(G_NEWCARD)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pf_chk_mapcard")
    load_g(G_NEWCARD_TICK)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "pf_newcard_clear")
    load_g(G_NEWCARD)
    cb.emit(OP_PUSH, M_SNC_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pf_chk_mapcard")
    load_g(G_NEWCARD)
    cb.emit(OP_PUSH, M_SNC_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_FINISH)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFNZ, "pf_newcard_clear")
    load_g(G_NEWCARD)
    cb.emit(OP_PUSH, M_SNC_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_ACTIVE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFZ, "pf_chk_mapcard")
    set_g_int(G_NEWCARD_TICK, lambda: (load_g(G_NEWCARD_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_NEWCARD_TICK)
    cb.emit(OP_PUSH, 22)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "pf_chk_mapcard")
    set_g_int(G_NEWCARD_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_AUTO_RES_FLAG)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "pf_chk_mapcard")
    set_g_int(G_NEWCARD_TICK, lambda: cb.emit(OP_PUSH, -1))
    load_g(G_NEWCARD)
    cb.emit(OP_PUSH, FN_SNC_CLOSE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.label("pf_newcard_clear")
    clear_ref_g(G_NEWCARD)
    set_g_int(G_NEWCARD_TICK, lambda: cb.emit(OP_PUSH, 0))

    # --- 2) SceneQuestMapGetCardDialog (quest map card acquired popup) ---
    cb.label("pf_chk_mapcard")
    load_g(G_MAPCARD)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pf_chk_summary")
    load_g(G_MAPCARD_TICK)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "pf_mapcard_clear")
    load_g(G_MAPCARD)
    cb.emit(OP_PUSH, M_SMC_FADEOUT)
    cb.emit(OP_REF)
    cb.emit_jump(OP_IFNZ, "pf_mapcard_clear")
    load_g(G_MAPCARD)
    cb.emit(OP_PUSH, M_SMC_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pf_chk_summary")
    load_g(G_MAPCARD)
    cb.emit(OP_PUSH, M_SMC_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_FINISH)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFNZ, "pf_mapcard_clear")
    load_g(G_MAPCARD)
    cb.emit(OP_PUSH, M_SMC_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_ACTIVE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFZ, "pf_chk_summary")
    set_g_int(G_MAPCARD_TICK, lambda: (load_g(G_MAPCARD_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_MAPCARD_TICK)
    cb.emit(OP_PUSH, 36)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "pf_chk_summary")
    set_g_int(G_MAPCARD_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_AUTO_RES_FLAG)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "pf_chk_summary")
    set_g_int(G_MAPCARD_TICK, lambda: cb.emit(OP_PUSH, -1))
    load_g(G_MAPCARD)
    cb.emit(OP_PUSH, FN_SMC_CLOSE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.label("pf_mapcard_clear")
    clear_ref_g(G_MAPCARD)
    set_g_int(G_MAPCARD_TICK, lambda: cb.emit(OP_PUSH, 0))

    # --- 3) SceneSummary (previously seen story skip screen; strictly opt-in!) ---
    cb.label("pf_chk_summary")
    load_g(G_SUMMARY)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pf_ret")
    load_g(G_SUMMARY_TICK)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "pf_summary_clear")
    load_g(G_SUMMARY)
    cb.emit(OP_PUSH, M_SSUM_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pf_ret")
    load_g(G_SUMMARY)
    cb.emit(OP_PUSH, M_SSUM_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_FINISH)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFNZ, "pf_summary_clear")
    load_g(G_SUMMARY)
    cb.emit(OP_PUSH, M_SSUM_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_ACTIVE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFZ, "pf_ret")
    set_g_int(G_SUMMARY_TICK, lambda: (load_g(G_SUMMARY_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_SUMMARY_TICK)
    cb.emit(OP_PUSH, 18)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "pf_ret")
    set_g_int(G_SUMMARY_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_AUTO_SKIP_FLAG)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "pf_ret")
    set_g_int(G_SUMMARY_TICK, lambda: cb.emit(OP_PUSH, -1))
    load_g(G_SUMMARY)
    cb.emit(OP_PUSH, FN_SSUM_EXIT)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_CALLMETHOD, 1)
    cb.label("pf_summary_clear")
    clear_ref_g(G_SUMMARY)
    set_g_int(G_SUMMARY_TICK, lambda: cb.emit(OP_PUSH, 0))

    cb.label("pf_ret")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_POPUP_FRAME)
    func_entries.append(
        _pack_func_entry(addr_popup_frame, "AutoRPG_OnPopupFrame", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 28: AutoRPG_OnAdvSkipFrame() -> void
    #   Safely drives native read-only skip inside `SceneAdv@RunAdv` for seen
    #   story cutscenes that bypassed `SceneSummary` (either lacking SummaryData
    #   or with SummaryMode disabled in game config).
    #
    #   7-layer safety invariants:
    #     1. Strictly gated on `auto_skip_summary.flag` (opt-in + F8 pause safe).
    #     2. Only active while `g_advMessageWindow != -1` and `SceneAdv` is the
    #        topmost active scene (`m_sceneStack != -1 && !IsFinish && IsActive`).
    #     3. Never triggers in Replay mode (`!g_replayFlag.IsActive()`).
    #     4. Never triggers during in-ADV choices (`AdvSelection` has wait_key=0).
    #     5. Respects engine `IsMessageSkipPermission()`.
    #     6. Hard per-line read-only lock (`message::detail::g_已读消息 != 0`);
    #        immediately halts on the very first unread line (0-frame latency).
    #     7. If player enabled `AFL_Config_GetSkipAllMessage()`, never enables
    #        global skip mode — instead advances only the verified-read line via
    #        `AFL_Parts_EndWaitForClick(0)`; cleans `g_advMode.IsSkipMode` on exit.
    # =========================================================================
    cb.emit(OP_FUNC, FN_ON_ADV_SKIP_FRAME)
    addr_adv_skip = cb.pc

    # --- A. Outside SceneAdv@RunAdv (`g_advMessageWindow == -1`) ---
    load_g(G_ADV_MSG_WIN)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "adv_in_run")

    # Clean up any skip mode we activated and avoid polluting g_advMode.IsSkipMode
    load_g(G_ADV_AUTOSKIP)
    cb.emit_jump(OP_IFZ, "adv_out_chk_ref")
    set_g_int(G_ADV_AUTOSKIP, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_MSG_SKIP_GET)
    cb.emit_jump(OP_IFZ, "adv_out_clr_mode")
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_CALLFUNC, FN_MSG_SKIP_SET)
    cb.emit(OP_CALLFUNC, FN_MSG_SKIP_UPD)
    cb.label("adv_out_clr_mode")
    load_g(G_ADV_MODE)
    cb.emit(OP_PUSH, M_AM_IS_SKIP)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_ASSIGN)
    cb.emit(OP_POP)

    cb.label("adv_out_chk_ref")
    load_g(G_ADV)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "adv_ret")
    load_g(G_ADV)
    cb.emit(OP_PUSH, M_SADV_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "adv_ret")
    load_g(G_ADV)
    cb.emit(OP_PUSH, M_SADV_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_FINISH)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFZ, "adv_ret")
    clear_ref_g(G_ADV)
    set_g_int(G_ADV_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit_jump(OP_JUMP, "adv_ret")

    # --- B. Inside SceneAdv@RunAdv (`g_advMessageWindow != -1`) ---
    cb.label("adv_in_run")
    # 1) Never auto-skip during Replay mode
    load_g(G_REPLAY_FLAG)
    cb.emit(OP_PUSH, FN_REPLAY_IS_ACTIVE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFNZ, "adv_stop_if_auto")

    # 2) Verify captured SceneAdv & active top SceneStack (yield on menus/save/load/config)
    load_g(G_ADV)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "adv_stop_if_auto")
    load_g(G_ADV)
    cb.emit(OP_PUSH, M_SADV_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "adv_stop_if_auto")
    load_g(G_ADV)
    cb.emit(OP_PUSH, M_SADV_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_FINISH)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFZ, "adv_chk_active")
    clear_ref_g(G_ADV)
    cb.emit_jump(OP_JUMP, "adv_stop_if_auto")

    cb.label("adv_chk_active")
    load_g(G_ADV)
    cb.emit(OP_PUSH, M_SADV_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_ACTIVE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFZ, "adv_stop_if_auto")

    # 3) Respect engine skip permission & strict per-line read flag
    cb.emit(OP_CALLFUNC, FN_MSG_SKIP_PERM)
    cb.emit_jump(OP_IFZ, "adv_stop_if_auto")
    load_g(G_MSG_IS_READ)
    cb.emit_jump(OP_IFZ, "adv_stop_if_auto")

    # 4) Only engage during message click-wait (`g_bMessageWaitKey != 0`);
    #    in-ADV choices (`AdvSelection@Show`) run with `g_bMessageWaitKey == 0`.
    load_g(G_MSG_WAIT_KEY)
    cb.emit_jump(OP_IFZ, "adv_ret")

    # 5) Throttle disk flag probe (every 6 frames when idle, every 12 frames while auto-skipping)
    set_g_int(G_ADV_TICK, lambda: (load_g(G_ADV_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_ADV_AUTOSKIP)
    cb.emit_jump(OP_IFZ, "adv_wait_idle_tick")
    load_g(G_ADV_TICK)
    cb.emit(OP_PUSH, 12)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "adv_reset_tick")
    cb.emit(OP_CALLFUNC, FN_MSG_SKIP_GET)
    cb.emit_jump(OP_IFNZ, "adv_ret")
    cb.emit_jump(OP_JUMP, "adv_reset_tick")

    cb.label("adv_wait_idle_tick")
    load_g(G_ADV_TICK)
    cb.emit(OP_PUSH, 6)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "adv_ret")

    cb.label("adv_reset_tick")
    set_g_int(G_ADV_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_AUTO_SKIP_FLAG)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "adv_stop_if_auto")

    # 6) Safe read-only skip dispatch
    cb.emit(OP_CALLFUNC, FN_CFG_SKIP_ALL)
    cb.emit_jump(OP_IFNZ, "adv_single_line_skip")
    set_g_int(G_ADV_AUTOSKIP, lambda: cb.emit(OP_PUSH, 1))
    cb.emit(OP_CALLFUNC, FN_MSG_SKIP_GET)
    cb.emit_jump(OP_IFNZ, "adv_ret")
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_CALLFUNC, FN_MSG_SKIP_SET)
    cb.emit(OP_CALLFUNC, FN_MSG_SKIP_UPD)
    cb.emit_jump(OP_JUMP, "adv_ret")

    # Fallback when user enabled SkipAllMessage in game config: only advance this verified-read line
    cb.label("adv_single_line_skip")
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_CALLFUNC, FN_END_WAIT_CLICK)
    cb.emit_jump(OP_JUMP, "adv_ret")

    cb.label("adv_stop_if_auto")
    load_g(G_ADV_AUTOSKIP)
    cb.emit_jump(OP_IFZ, "adv_ret")
    set_g_int(G_ADV_AUTOSKIP, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_MSG_SKIP_GET)
    cb.emit_jump(OP_IFZ, "adv_ret")
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_CALLFUNC, FN_MSG_SKIP_SET)
    cb.emit(OP_CALLFUNC, FN_MSG_SKIP_UPD)

    cb.label("adv_ret")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_ADV_SKIP_FRAME)
    func_entries.append(
        _pack_func_entry(addr_adv_skip, PATCH_MARKER_FUNC, AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # THREE 6-BYTE TRAMPOLINES
    # =========================================================================
    # 1. SceneBattle@0 prologue:
    #    orig: PUSHSTRUCTPAGE (2) + PUSH FN_SB_INIT2 (6) + CALLMETHOD 0 (6) = 14 bytes
    #    Patch the exact 6-byte CALLMETHOD 0 at sb0_addr + 8 -> ZERO dead bytes!
    sb0_addr = ain.functions[FN_SB_CTOR].address
    expected_sb0 = (
        struct.pack("<H", OP_PUSHSTRUCTPAGE)
        + struct.pack("<Hi", OP_PUSH, FN_SB_INIT2)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    if bytes(orig_code[sb0_addr : sb0_addr + 14]) != expected_sb0:
        raise ValueError(
            f"Unexpected SceneBattle@0 prologue at 0x{sb0_addr:x}: "
            f"{orig_code[sb0_addr : sb0_addr + 14].hex()}"
        )
    sb0_patch_addr = sb0_addr + 8
    tramp_sb0 = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_BATTLE, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    cb.emit(OP_CALLFUNC, FN_ON_ENTER)
    cb.emit(OP_JUMP, sb0_addr + 14)

    # 2. BattleSkillSelector@SetControlEnable epilogue:
    #    Find `CALLMETHOD 3; RETURN` at the end of SetControlEnable
    sel_addr = ain.functions[FN_SEL_SET_CTRL].address
    sel_patch_addr = -1
    expected_sel_tail = struct.pack("<Hi", OP_CALLMETHOD, 3) + struct.pack("<H", OP_RETURN)
    for off in range(sel_addr, min(sel_addr + 128, orig_code_len - 8)):
        if bytes(orig_code[off : off + 8]) == expected_sel_tail:
            sel_patch_addr = off
            break
    if sel_patch_addr == -1:
        raise ValueError(f"Could not locate SetControlEnable CALLMETHOD 3; RETURN near 0x{sel_addr:x}")
    tramp_sel = cb.pc
    cb.emit(OP_CALLMETHOD, 3)
    load_l(0)
    cb.emit(OP_CALLFUNC, FN_ON_SEL)
    cb.emit(OP_JUMP, sel_patch_addr + 6)

    # 3. view::Update epilogue:
    #    Find `CALLFUNC FN_VIEW_UPDATE_IMPL; RETURN`
    upd_addr = ain.functions[FN_VIEW_UPDATE].address
    upd_patch_addr = -1
    expected_upd_tail = struct.pack("<Hi", OP_CALLFUNC, FN_VIEW_UPDATE_IMPL) + struct.pack("<H", OP_RETURN)
    for off in range(upd_addr, min(upd_addr + 64, orig_code_len - 8)):
        if bytes(orig_code[off : off + 8]) == expected_upd_tail:
            upd_patch_addr = off
            break
    if upd_patch_addr == -1:
        raise ValueError(f"Could not locate view::Update CALLFUNC; RETURN near 0x{upd_addr:x}")
    tramp_upd = cb.pc
    cb.emit(OP_CALLFUNC, FN_VIEW_UPDATE_IMPL)
    cb.emit(OP_CALLFUNC, FN_ON_FRAME)
    cb.emit(OP_JUMP, upd_patch_addr + 6)

    # 4. SceneGetCard@0 prologue (`CALLMETHOD 0` calling SceneGetCard@2 at +8)
    sgc0_addr = ain.functions[FN_SGC_CTOR].address
    expected_sgc0 = (
        struct.pack("<H", OP_PUSHSTRUCTPAGE)
        + struct.pack("<Hi", OP_PUSH, FN_SGC_INIT2)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    if bytes(orig_code[sgc0_addr : sgc0_addr + 14]) != expected_sgc0:
        raise ValueError(f"Unexpected SceneGetCard@0 prologue at 0x{sgc0_addr:x}")
    sgc0_patch_addr = sgc0_addr + 8
    tramp_sgc0 = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_GETCARD, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    cb.emit(OP_CALLFUNC, FN_ON_CARD_ENTER)
    cb.emit(OP_JUMP, sgc0_addr + 14)

    # 5. GetCardViewCollection@<lambda calling GetCardView@SetSelectable> tail
    #    Tail: PUSH -1 (6B); ASSIGN (2B); POP (2B); RETURN (2B)
    expected_tail_neg1 = (
        struct.pack("<Hi", OP_PUSH, -1)
        + struct.pack("<HHH", OP_ASSIGN, OP_POP, OP_RETURN)
    )
    sel_lambda_fn = None
    push_set_sel = struct.pack("<Hi", OP_PUSH, FN_GCV_SET_SEL)
    for fn in ain.functions:
        if fn.name.startswith("GetCardViewCollection@<lambda"):
            chunk = bytes(orig_code[fn.address : min(fn.address + 320, orig_code_len)])
            if push_set_sel in chunk:
                sel_lambda_fn = fn
                break
    if sel_lambda_fn is None:
        raise ValueError("Could not locate GetCardViewCollection SetSelectable lambda")
    c_ready1_patch = -1
    for off in range(sel_lambda_fn.address, min(sel_lambda_fn.address + 320, orig_code_len - 12)):
        if bytes(orig_code[off : off + 12]) == expected_tail_neg1:
            c_ready1_patch = off
            break
    if c_ready1_patch == -1:
        raise ValueError("Could not locate SetSelectable lambda tail PUSH -1; ASSIGN; POP; RETURN")
    tramp_card_ready1 = cb.pc
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_ASSIGN)
    cb.emit(OP_POP)
    cb.emit(OP_CALLFUNC, FN_ON_CARD_READY)
    cb.emit(OP_JUMP, c_ready1_patch + 10)  # original RETURN

    # 6. GetCardViewCollection@FadeIn tail (for 2-card pick bonus)
    fade_addr = ain.functions[FN_GCVC_FADEIN].address
    c_ready2_patch = -1
    for off in range(fade_addr, min(fade_addr + 350, orig_code_len - 12)):
        if bytes(orig_code[off : off + 12]) == expected_tail_neg1:
            c_ready2_patch = off
            break
    if c_ready2_patch == -1:
        raise ValueError("Could not locate GetCardViewCollection@FadeIn tail")
    tramp_card_ready2 = cb.pc
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_ASSIGN)
    cb.emit(OP_POP)
    cb.emit(OP_CALLFUNC, FN_ON_CARD_READY)
    cb.emit(OP_JUMP, c_ready2_patch + 10)  # original RETURN

    # 7. GetCardViewCollection@OnClick tail (`CALLMETHOD 2; RETURN`)
    gcvc_click_addr = ain.functions[FN_GCVC_ONCLICK].address
    expected_click_tail = struct.pack("<Hi", OP_CALLMETHOD, 2) + struct.pack("<H", OP_RETURN)
    c_click_patch = -1
    for off in range(gcvc_click_addr, min(gcvc_click_addr + 450, orig_code_len - 8)):
        if bytes(orig_code[off : off + 8]) == expected_click_tail:
            c_click_patch = off
            break
    if c_click_patch == -1:
        raise ValueError("Could not locate GetCardViewCollection@OnClick tail CALLMETHOD 2; RETURN")
    tramp_card_click = cb.pc
    cb.emit(OP_CALLMETHOD, 2)
    cb.emit(OP_CALLFUNC, FN_ON_CARD_BUSY)
    cb.emit(OP_JUMP, c_click_patch + 6)  # original RETURN

    # 8. SceneBattleResult@0 prologue (`CALLMETHOD 0` calling SceneBattleResult@2 at +8)
    sbr0_addr = ain.functions[FN_SBR_CTOR].address
    expected_sbr0 = (
        struct.pack("<H", OP_PUSHSTRUCTPAGE)
        + struct.pack("<Hi", OP_PUSH, FN_SBR_INIT2)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    if bytes(orig_code[sbr0_addr : sbr0_addr + 14]) != expected_sbr0:
        raise ValueError(f"Unexpected SceneBattleResult@0 prologue at 0x{sbr0_addr:x}")
    sbr0_patch_addr = sbr0_addr + 8
    tramp_sbr0 = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_RESULT, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    set_g_int(G_RES_TICK, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_RES_DUMPED, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_JUMP, sbr0_addr + 14)

    # 9. SceneQuestMap@0 prologue (`CALLMETHOD 0` calling SceneQuestMap@2 at +8)
    sqm0_addr = ain.functions[FN_SQM_CTOR].address
    expected_sqm0 = (
        struct.pack("<H", OP_PUSHSTRUCTPAGE)
        + struct.pack("<Hi", OP_PUSH, FN_SQM_INIT2)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    if bytes(orig_code[sqm0_addr : sqm0_addr + 14]) != expected_sqm0:
        raise ValueError(f"Unexpected SceneQuestMap@0 prologue at 0x{sqm0_addr:x}")
    sqm0_patch_addr = sqm0_addr + 8
    tramp_sqm0 = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_QUESTMAP, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    set_g_int(G_MAP_WAIT, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_MAP_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_MAP_IDLE)
    cb.emit(OP_JUMP, sqm0_addr + 14)

    # 10. SceneQuestMap@<lambda : SceneQuestMap@CreateSelection()...> tail (`CALLMETHOD 1; RETURN`)
    sqm_ready_lambda = None
    for fn in ain.functions:
        if fn.name.startswith("SceneQuestMap@<lambda : SceneQuestMap@CreateSelection"):
            sqm_ready_lambda = fn
            break
    if sqm_ready_lambda is None:
        raise ValueError("Could not locate SceneQuestMap CreateSelection ready lambda")
    expected_sqm_ready_tail = struct.pack("<Hi", OP_CALLMETHOD, 1) + struct.pack("<H", OP_RETURN)
    sqm_ready_patch = -1
    for off in range(sqm_ready_lambda.address, min(sqm_ready_lambda.address + 160, orig_code_len - 8)):
        if bytes(orig_code[off : off + 8]) == expected_sqm_ready_tail:
            sqm_ready_patch = off
            break
    if sqm_ready_patch == -1:
        raise ValueError("Could not locate SceneQuestMap CreateSelection lambda tail CALLMETHOD 1; RETURN")
    tramp_sqm_ready = cb.pc
    cb.emit(OP_CALLMETHOD, 1)
    cb.emit(OP_CALLFUNC, FN_ON_MAP_READY)
    cb.emit(OP_JUMP, sqm_ready_patch + 6)

    # 11. SceneQuestMap@OnClickSelection (`PUSH FN_QMSV_DISABLE_BTN; CALLMETHOD 0`)
    sqm_click_addr = ain.functions[FN_SQM_ONCLICK].address
    expected_sqm_click = (
        struct.pack("<Hi", OP_PUSH, FN_QMSV_DISABLE_BTN)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    sqm_click_patch = -1
    for off in range(sqm_click_addr, min(sqm_click_addr + 120, orig_code_len - 12)):
        if bytes(orig_code[off : off + 12]) == expected_sqm_click:
            sqm_click_patch = off + 6  # exact 6-byte CALLMETHOD 0
            break
    if sqm_click_patch == -1:
        raise ValueError("Could not locate SceneQuestMap@OnClickSelection DisableButton call")
    tramp_sqm_click = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit(OP_CALLFUNC, FN_ON_MAP_BUSY)
    cb.emit(OP_JUMP, sqm_click_patch + 6)

    # 12. SceneBattleInformation@Run (`PUSH FN_BIV_FADEIN; CALLMETHOD 0`)
    expected_sbi_fade = (
        struct.pack("<Hi", OP_PUSH, FN_BIV_FADEIN)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    sbi_patch_addr = -1
    for off in range(sbi_run_addr, min(sbi_run_addr + 160, orig_code_len - 12)):
        if bytes(orig_code[off : off + 12]) == expected_sbi_fade:
            sbi_patch_addr = off + 6  # exact 6-byte CALLMETHOD 0
            break
    if sbi_patch_addr == -1:
        raise ValueError("Could not locate SceneBattleInformation@Run FadeIn call")
    tramp_sbi = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_BINFO, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    cb.emit(OP_CALLFUNC, FN_ON_BINFO_READY)
    cb.emit(OP_JUMP, sbi_patch_addr + 6)

    # 13. ScenePlayerDetailNewCard@<lambda : ScenePlayerDetailNewCard@Run...>
    #     Locate `PUSH FN_SNC_ADDCLICK; CALLMETHOD 0` (fires AFTER RunAdv + FadeInObjects!)
    snc_lambda = None
    expected_snc_addclick = (
        struct.pack("<Hi", OP_PUSH, FN_SNC_ADDCLICK)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    snc_patch_addr = -1
    for fn in ain.functions:
        if fn.name.startswith("ScenePlayerDetailNewCard@<lambda : ScenePlayerDetailNewCard@Run"):
            snc_lambda = fn
            for off in range(fn.address, min(fn.address + 240, orig_code_len - 12)):
                if bytes(orig_code[off : off + 12]) == expected_snc_addclick:
                    snc_patch_addr = off + 6  # exact 6-byte CALLMETHOD 0
                    break
            if snc_patch_addr != -1:
                break
    if snc_lambda is None or snc_patch_addr == -1:
        raise ValueError("Could not locate ScenePlayerDetailNewCard@Run AddClickEvent call")
    tramp_snc = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_NEWCARD, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    set_g_int(G_NEWCARD_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_JUMP, snc_patch_addr + 6)

    # 14. SceneQuestMapGetCardDialog@0 prologue (`CALLMETHOD 0` calling @2 at +8)
    smc0_addr = ain.functions[FN_SMC_CTOR].address
    expected_smc0 = (
        struct.pack("<H", OP_PUSHSTRUCTPAGE)
        + struct.pack("<Hi", OP_PUSH, FN_SMC_INIT2)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    if bytes(orig_code[smc0_addr : smc0_addr + 14]) != expected_smc0:
        raise ValueError(f"Unexpected SceneQuestMapGetCardDialog@0 prologue at 0x{smc0_addr:x}")
    smc0_patch_addr = smc0_addr + 8
    tramp_smc0 = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_MAPCARD, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    set_g_int(G_MAPCARD_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_JUMP, smc0_addr + 14)

    # 15. SceneSummary@0 prologue (`CALLMETHOD 0` calling @2 at +8)
    ssum0_addr = ain.functions[FN_SSUM_CTOR].address
    expected_ssum0 = (
        struct.pack("<H", OP_PUSHSTRUCTPAGE)
        + struct.pack("<Hi", OP_PUSH, FN_SSUM_INIT2)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    if bytes(orig_code[ssum0_addr : ssum0_addr + 14]) != expected_ssum0:
        raise ValueError(f"Unexpected SceneSummary@0 prologue at 0x{ssum0_addr:x}")
    ssum0_patch_addr = ssum0_addr + 8
    tramp_ssum0 = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_SUMMARY, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    set_g_int(G_SUMMARY_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_JUMP, ssum0_addr + 14)

    # 16. SceneAdv@0 prologue (`CALLMETHOD 0` calling @2 at +8)
    sadv0_addr = ain.functions[FN_SADV_CTOR].address
    expected_sadv0 = (
        struct.pack("<H", OP_PUSHSTRUCTPAGE)
        + struct.pack("<Hi", OP_PUSH, FN_SADV_INIT2)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    if bytes(orig_code[sadv0_addr : sadv0_addr + 14]) != expected_sadv0:
        raise ValueError(f"Unexpected SceneAdv@0 prologue at 0x{sadv0_addr:x}")
    sadv0_patch_addr = sadv0_addr + 8
    tramp_sadv0 = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_ADV, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    set_g_int(G_ADV_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_JUMP, sadv0_addr + 14)

    # Finalize appended code & apply all 16 exact 6-byte JUMP patches
    appended_code = cb.finalize()
    struct.pack_into("<Hi", orig_code, sb0_patch_addr, OP_JUMP, tramp_sb0)
    struct.pack_into("<Hi", orig_code, sel_patch_addr, OP_JUMP, tramp_sel)
    struct.pack_into("<Hi", orig_code, upd_patch_addr, OP_JUMP, tramp_upd)
    struct.pack_into("<Hi", orig_code, sgc0_patch_addr, OP_JUMP, tramp_sgc0)
    struct.pack_into("<Hi", orig_code, c_ready1_patch, OP_JUMP, tramp_card_ready1)
    struct.pack_into("<Hi", orig_code, c_ready2_patch, OP_JUMP, tramp_card_ready2)
    struct.pack_into("<Hi", orig_code, c_click_patch, OP_JUMP, tramp_card_click)
    struct.pack_into("<Hi", orig_code, sbr0_patch_addr, OP_JUMP, tramp_sbr0)
    struct.pack_into("<Hi", orig_code, sqm0_patch_addr, OP_JUMP, tramp_sqm0)
    struct.pack_into("<Hi", orig_code, sqm_ready_patch, OP_JUMP, tramp_sqm_ready)
    struct.pack_into("<Hi", orig_code, sqm_click_patch, OP_JUMP, tramp_sqm_click)
    struct.pack_into("<Hi", orig_code, sbi_patch_addr, OP_JUMP, tramp_sbi)
    struct.pack_into("<Hi", orig_code, snc_patch_addr, OP_JUMP, tramp_snc)
    struct.pack_into("<Hi", orig_code, smc0_patch_addr, OP_JUMP, tramp_smc0)
    struct.pack_into("<Hi", orig_code, ssum0_patch_addr, OP_JUMP, tramp_ssum0)
    struct.pack_into("<Hi", orig_code, sadv0_patch_addr, OP_JUMP, tramp_sadv0)
    new_code = bytes(orig_code) + appended_code

    # Strict whitelist bytecode validation on all appended instructions & jump targets
    whitelist_stats = verify_patched_code_whitelist(
        appended_code=appended_code,
        base_addr=orig_code_len,
        total_code_len=len(new_code),
    )

    # ---- Reassemble plain AIN bytes preserving every other section verbatim ----
    func_start, func_end = ain.sections["FUNC"]
    glob_start, glob_end = ain.sections["GLOB"]

    old_fn_cnt = struct.unpack_from("<i", plain, func_start + 4)[0]
    new_func_sec = (
        b"FUNC"
        + struct.pack("<i", old_fn_cnt + len(func_entries))
        + plain[func_start + 8 : func_end]
        + b"".join(func_entries)
    )

    old_glob_cnt = struct.unpack_from("<i", plain, glob_start + 4)[0]
    new_glob_sec = (
        b"GLOB"
        + struct.pack("<i", old_glob_cnt + NUM_ADDED_GLOBALS)
        + plain[glob_start + 8 : glob_end]
        + added_globals_bytes
    )

    new_str0_sec = (
        b"STR0"
        + struct.pack("<i", orig_str_count + len(added_strings))
        + plain[str0_start + 8 : str0_end]
        + b"".join(added_strings)
    )

    new_code_sec = b"CODE" + struct.pack("<I", len(new_code)) + new_code

    # Splice updated sections in ascending offset order
    replacements = sorted(
        [
            (code_sec_start, code_sec_end, new_code_sec),
            (func_start, func_end, new_func_sec),
            (glob_start, glob_end, new_glob_sec),
            (str0_start, str0_end, new_str0_sec),
        ],
        key=lambda x: x[0],
    )
    out = bytearray()
    cursor = 0
    for s_off, e_off, chunk in replacements:
        out += plain[cursor:s_off]
        out += chunk
        cursor = e_off
    out += plain[cursor:]
    patched_plain = bytes(out)

    # Self-verify that the patched AIN parses cleanly end-to-end
    verified = parse_ain_bytes(patched_plain, encoding=enc)
    if len(verified.functions) != old_fn_cnt + len(func_entries):
        raise RuntimeError("Self-verification failed: function count mismatch after patching.")
    if len(verified.globals) != old_glob_cnt + NUM_ADDED_GLOBALS:
        raise RuntimeError("Self-verification failed: global count mismatch after patching.")

    return patched_plain, {
        "already_patched": False,
        "added_functions": len(func_entries),
        "added_globals": NUM_ADDED_GLOBALS,
        "added_strings": len(added_strings),
        "added_code_bytes": len(appended_code),
        "whitelist_verified": whitelist_stats,
        "hooks": {
            "SceneBattle@0": hex(sb0_patch_addr),
            "BattleSkillSelector@SetControlEnable": hex(sel_patch_addr),
            "view::Update": hex(upd_patch_addr),
            "SceneGetCard@0": hex(sgc0_patch_addr),
            "GetCardViewCollection@SetSelectableLambda": hex(c_ready1_patch),
            "GetCardViewCollection@FadeIn": hex(c_ready2_patch),
            "GetCardViewCollection@OnClick": hex(c_click_patch),
            "SceneBattleResult@0": hex(sbr0_patch_addr),
            "SceneQuestMap@0": hex(sqm0_patch_addr),
            "SceneQuestMap@CreateSelectionLambda": hex(sqm_ready_patch),
            "SceneQuestMap@OnClickSelection": hex(sqm_click_patch),
            "SceneBattleInformation@Run": hex(sbi_patch_addr),
            "ScenePlayerDetailNewCard@RunLambda": hex(snc_patch_addr),
            "SceneQuestMapGetCardDialog@0": hex(smc0_patch_addr),
            "SceneSummary@0": hex(ssum0_patch_addr),
            "SceneAdv@0": hex(sadv0_patch_addr),
        },
    }
