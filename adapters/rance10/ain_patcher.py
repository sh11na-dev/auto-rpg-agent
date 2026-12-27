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
PATCH_MARKER_FUNC = "AutoRPG_OnFoodFrame"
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
    "AutoRPG_OnAdvSkipFrame",
    "AutoRPG_OnSaveFrame",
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
    # Phase 1 Autonomy bridge strings (save/load, title, CP, dialog, unread skip)
    S_AUTO_SKIP_UNREAD_FLAG = s_idx("auto_skip_unread.flag")
    S_SAVE_TMP = s_idx("save_slots.tmp")
    S_SAVE_FILE = s_idx("save_slots.r10")
    S_SAVE_CMD = s_idx("save_cmd.r10")
    S_SAVE_HDR = s_idx("SAVE_HEADER\t")
    S_PIPE_SEP = s_idx(" | ")
    S_TITLE_TMP = s_idx("title_state.tmp")
    S_TITLE_FILE = s_idx("title_state.r10")
    S_TITLE_CMD = s_idx("title_cmd.r10")
    S_TITLE_HDR = s_idx("TITLE_HEADER\t")
    S_TITLE_IDLE = s_idx("TITLE_IDLE\t")
    S_CP_TMP = s_idx("cp_state.tmp")
    S_CP_FILE = s_idx("cp_state.r10")
    S_CP_CMD = s_idx("cp_cmd.r10")
    S_CP_HDR = s_idx("CP_HEADER\t")
    S_CP_OPT = s_idx("CP_OPT\t")
    S_CP_IDLE = s_idx("CP_IDLE\t")
    S_DLG_TMP = s_idx("dialog_state.tmp")
    S_DLG_FILE = s_idx("dialog_state.r10")
    S_DLG_CMD = s_idx("dialog_cmd.r10")
    S_DLG_HDR = s_idx("DIALOG_HEADER\t")
    S_DLG_OPT = s_idx("OPT\t")
    S_DLG_IDLE = s_idx("DIALOG_IDLE\t")
    S_DLG_KIND_ADV = s_idx("adv_selection")
    S_DLG_KIND_QADV = s_idx("quest_adv_selection")
    S_DLG_KIND_YESNO = s_idx("yes_no")
    S_YES_LABEL = s_idx("是")
    S_NO_LABEL = s_idx("否")
    # Phase 2 + Phase 3 Strategy / Basecamp / FoodTicket bridge strings
    S_STRAT_TMP = s_idx("strategy_state.tmp")
    S_STRAT_FILE = s_idx("strategy_state.r10")
    S_STRAT_CMD = s_idx("strategy_cmd.r10")
    S_STRAT_HDR = s_idx("STRAT_HEADER\t")
    S_STRAT_COUNTRY = s_idx("COUNTRY\t")
    S_STRAT_QUEST = s_idx("QUEST\t")
    S_STRAT_IDLE = s_idx("STRAT_IDLE\t")
    S_MODE_PREP = s_idx("preparation")
    S_MODE_MISSION = s_idx("mission")
    S_MODE_BASECAMP = s_idx("basecamp")
    S_MODE_QSEL = s_idx("quest_select")
    S_CAT_OTHER = s_idx("其他")
    S_WAR_0 = s_idx("解放")
    S_WAR_1 = s_idx("优势")
    S_WAR_2 = s_idx("胶着")
    S_WAR_3 = s_idx("劣势")
    S_WAR_4 = s_idx("陷落")
    S_FOOD_TMP = s_idx("food_state.tmp")
    S_FOOD_FILE = s_idx("food_state.r10")
    S_FOOD_CMD = s_idx("food_cmd.r10")
    S_FOOD_HDR = s_idx("FOOD_HEADER\t")
    S_FOOD_CARD = s_idx("FCARD\t")
    S_FOOD_IDLE = s_idx("FOOD_IDLE\t")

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
    # Phase 1 Autonomy globals (all group_index = -1)
    G_SAVE_SEQ = orig_glob_count + 30
    G_SAVE_TICK = orig_glob_count + 31
    G_SAVE_LAST_CMD = orig_glob_count + 32
    G_SAVE_BOOT = orig_glob_count + 33
    G_TITLE = orig_glob_count + 34
    G_TITLE_WAIT = orig_glob_count + 35
    G_TITLE_SEQ = orig_glob_count + 36
    G_TITLE_TICK = orig_glob_count + 37
    G_CP = orig_glob_count + 38
    G_CP_WAIT = orig_glob_count + 39
    G_CP_SEQ = orig_glob_count + 40
    G_CP_TICK = orig_glob_count + 41
    G_ADV_QSEL = orig_glob_count + 42
    G_YESNO = orig_glob_count + 43
    G_YESNO_CAPTION = orig_glob_count + 44
    G_DLG_KIND = orig_glob_count + 45
    G_DLG_SEQ = orig_glob_count + 46
    G_DLG_TICK = orig_glob_count + 47
    G_DLG_LAST_CMD = orig_glob_count + 48
    G_ADV_UNREAD_SKIP = orig_glob_count + 49
    G_SAVE_LAST_OP_SEQ = orig_glob_count + 50
    G_SAVE_LAST_OP_OK = orig_glob_count + 51
    G_SAVE_LAST_MAP_SEQ = orig_glob_count + 52
    # Phase 2 + Phase 3 Strategy / Transition / FoodTicket globals (all group_index = -1)
    G_QSEL = orig_glob_count + 53
    G_QLSEL = orig_glob_count + 54
    G_QBASE = orig_glob_count + 55
    G_STRAT_KIND = orig_glob_count + 56
    G_STRAT_WAIT = orig_glob_count + 57
    G_STRAT_SEQ = orig_glob_count + 58
    G_STRAT_TICK = orig_glob_count + 59
    G_STRAT_LAST_CMD = orig_glob_count + 60
    G_STRAT_SAVE_SEQ = orig_glob_count + 61
    G_QCONFIRM = orig_glob_count + 62
    G_QCONFIRM_TICK = orig_glob_count + 63
    G_TURNSTART = orig_glob_count + 64
    G_TURNSTART_TICK = orig_glob_count + 65
    G_QRESULT = orig_glob_count + 66
    G_QRESULT_TICK = orig_glob_count + 67
    G_CARDRANKUP = orig_glob_count + 68
    G_CARDRANKUP_TICK = orig_glob_count + 69
    G_FOOD = orig_glob_count + 70
    G_FOOD_WAIT = orig_glob_count + 71
    G_FOOD_SEQ = orig_glob_count + 72
    G_FOOD_TICK = orig_glob_count + 73
    G_FOOD_LAST_CMD = orig_glob_count + 74
    G_FOOD_CONFIRM = orig_glob_count + 75
    G_FOOD_CONFIRM_TICK = orig_glob_count + 76
    G_FOOD_ENABLED = orig_glob_count + 77
    G_TURNSTART_READY = orig_glob_count + 78
    NUM_ADDED_GLOBALS = 79

    ST_SCENE_BATTLE = sym.st("SceneBattle")
    ST_SCENE_BINFO = sym.st("SceneBattleInformation")
    ST_SCENE_RESULT = sym.st("SceneBattleResult")
    ST_SCENE_GETCARD = sym.st("SceneGetCard")
    ST_SCENE_QUESTMAP = sym.st("SceneQuestMap")
    ST_SCENE_NEWCARD = sym.st("ScenePlayerDetailNewCard")
    ST_SCENE_MAPCARD = sym.st("SceneQuestMapGetCardDialog")
    ST_SCENE_SUMMARY = sym.st("SceneSummary")
    ST_SCENE_ADV = sym.st("SceneAdv")
    ST_SCENE_TITLE = sym.st("SceneTitle")
    ST_SCENE_CP = sym.st("SceneClearPoint")
    ST_CP_BTN = sym.st("ClearPointBonusButton")
    ST_SCENE_ADV_QSEL = sym.st("SceneAdvQuestSelection")
    ST_SCENE_YESNO = sym.st("SceneYesNoDialog")
    ST_SCENE_QSEL = sym.st("SceneQuestSelect")
    ST_SCENE_QLSEL = sym.st("SceneQuestListSelect")
    ST_SCENE_QBASE = sym.st("SceneQuestSelectBaseCamp")
    ST_SCENE_QCONFIRM = sym.st("SceneQuestConfirmDialog")
    ST_SCENE_TURNSTART = sym.st("SceneTurnStart")
    ST_SCENE_QRESULT = sym.st("SceneQuestResult")
    ST_SCENE_CARDRANKUP = sym.st("SceneCardRankUp")
    ST_SCENE_FOOD = sym.st("SceneFoodTicket")
    ST_SCENE_FOOD_CONFIRM = sym.st("SceneFoodTicketConfirmDialog")
    ST_COUNTRY = sym.st("Country")
    ST_SAVE_OBJ_INFO = sym.st("SaveObjectInfo")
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
            _pack_global_var("g_autorpg_save_seq", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_save_tick", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_save_last_cmd", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_save_boot", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_title", AinType(AIN_REF_STRUCT, ST_SCENE_TITLE, 0), -1, enc),
            _pack_global_var("g_autorpg_title_waiting", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_title_seq", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_title_tick", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_cp", AinType(AIN_REF_STRUCT, ST_SCENE_CP, 0), -1, enc),
            _pack_global_var("g_autorpg_cp_waiting", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_cp_seq", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_cp_tick", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_adv_qsel", AinType(AIN_REF_STRUCT, ST_SCENE_ADV_QSEL, 0), -1, enc),
            _pack_global_var("g_autorpg_yesno", AinType(AIN_REF_STRUCT, ST_SCENE_YESNO, 0), -1, enc),
            _pack_global_var("g_autorpg_yesno_caption", AinType(AIN_STRING, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_dlg_kind", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_dlg_seq", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_dlg_tick", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_dlg_last_cmd", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_adv_unread_skip", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_save_last_op_seq", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_save_last_op_ok", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_save_last_map_seq", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_qsel", AinType(AIN_REF_STRUCT, ST_SCENE_QSEL, 0), -1, enc),
            _pack_global_var("g_autorpg_qlsel", AinType(AIN_REF_STRUCT, ST_SCENE_QLSEL, 0), -1, enc),
            _pack_global_var("g_autorpg_qbase", AinType(AIN_REF_STRUCT, ST_SCENE_QBASE, 0), -1, enc),
            _pack_global_var("g_autorpg_strat_kind", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_strat_waiting", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_strat_seq", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_strat_tick", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_strat_last_cmd", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_strat_save_seq", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_qconfirm", AinType(AIN_REF_STRUCT, ST_SCENE_QCONFIRM, 0), -1, enc),
            _pack_global_var("g_autorpg_qconfirm_tick", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_turnstart", AinType(AIN_REF_STRUCT, ST_SCENE_TURNSTART, 0), -1, enc),
            _pack_global_var("g_autorpg_turnstart_tick", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_qresult", AinType(AIN_REF_STRUCT, ST_SCENE_QRESULT, 0), -1, enc),
            _pack_global_var("g_autorpg_qresult_tick", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_cardrankup", AinType(AIN_REF_STRUCT, ST_SCENE_CARDRANKUP, 0), -1, enc),
            _pack_global_var("g_autorpg_cardrankup_tick", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_food", AinType(AIN_REF_STRUCT, ST_SCENE_FOOD, 0), -1, enc),
            _pack_global_var("g_autorpg_food_waiting", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_food_seq", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_food_tick", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_food_last_cmd", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_food_confirm", AinType(AIN_REF_STRUCT, ST_SCENE_FOOD_CONFIRM, 0), -1, enc),
            _pack_global_var("g_autorpg_food_confirm_tick", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_food_enabled", AinType(AIN_INT, -1, 0), -1, enc),
            _pack_global_var("g_autorpg_turnstart_ready", AinType(AIN_INT, -1, 0), -1, enc),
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
    G_GAME_CTX = sym.glob("g_gameContext")
    G_ADV_SEL = sym.glob("g_advSelection")
    G_COUNTRY = sym.glob("g_country")
    G_QUEST_COL = sym.glob("g_questCollection")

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
    FN_SS_EXIT = sym.fn("SceneStack@Exit", nr_args=0)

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
    FN_MSG_FULLSKIP_SET = sym.fn("message::detail::全文快进设定", nr_args=1)
    FN_MSG_FULLSKIP_GET = sym.fn("message::detail::全文快进设定取得", nr_args=0)
    FN_CFG_SKIP_ALL = sym.fn("AFL_Config_GetSkipAllMessage", nr_args=0)
    FN_END_WAIT_CLICK = sym.fn("AFL_Parts_EndWaitForClick", nr_args=1)

    # Phase 1 Autonomy native engine symbols (all verified against Rance10.ain)
    FN_GC_CHAPTER = sym.fn("GameContext@Chapter::get", nr_args=0)
    FN_GC_TURN = sym.fn("GameContext@Turn::get", nr_args=0)
    FN_GC_PHASE = sym.fn("GameContext@Phase::get", nr_args=0)
    FN_GC_CP_CH1 = sym.fn("GameContext@IsUsableClearPointChapter1::get", nr_args=0)
    FN_GAME_CHAPTER_STR = sym.fn("GameChapter@String", nr_args=1)
    FN_GAME_PHASE_STR = sym.fn("GamePhase@String", nr_args=1)

    FN_LS_IS_EXIST = sym.fn("LocalSave::IsExist", nr_args=1)
    FN_LS_EMPTY_IDX = sym.fn("LocalSave::GetEmptyIndex", nr_args=0)
    FN_LS_CREATE_INFO = sym.fn("LocalSave::CreateSaveInfo", nr_args=1)
    FN_LS_SAVE = sym.fn("LocalSave::Save", nr_args=1)
    FN_LS_GET_INFO = sym.fn("LocalSave::GetSaveObjectInfo", nr_args=2)
    FN_SOI_CHAPTER = sym.fn("SaveObjectInfo@GetChapter", nr_args=0)
    FN_SOI_PHASE = sym.fn("SaveObjectInfo@GetPhase", nr_args=0)
    FN_SOI_DATETIME = sym.fn("SaveObjectInfo@GetDateTime", nr_args=0)
    FN_SOI_TURN = sym.fn("SaveObjectInfo@GetTurn", nr_args=0)
    FN_SOI_COMMENT = sym.fn("SaveObjectInfo@GetComment", nr_args=0)
    FN_RESET_LOAD_RUN = sym.fn("ResetLoadManager::Run", nr_args=1)

    FN_STITLE_CTOR = sym.fn("SceneTitle@0", nr_args=1)
    FN_STITLE_INIT2 = sym.fn("SceneTitle@2", nr_args=0)
    FN_STITLE_ONCLICK = sym.fn("SceneTitle@OnClickMenu", nr_args=1)

    FN_SCP_CTOR = sym.fn("SceneClearPoint@0", nr_args=2)
    FN_SCP_INIT2 = sym.fn("SceneClearPoint@2", nr_args=0)
    FN_SCP_CLOSE = sym.fn("SceneClearPoint@Close", nr_args=1)
    FN_SCP_PT_UNUSED = sym.fn("SceneClearPoint@PointUnused::get", nr_args=0)
    FN_SCP_START_TYPE = sym.fn("SceneClearPoint@StartType::get", nr_args=0)
    FN_CPB_IS_USE_SET = sym.fn("ClearPointBonus@IsUse::set", nr_args=1)
    # Locate ClearPointBonusButton toggle lambda dynamically (verifies IsUse::set inside)
    FN_CP_BTN_TOGGLE = -1
    _push_cp_set = struct.pack("<Hi", OP_PUSH, FN_CPB_IS_USE_SET)
    for _fn in ain.functions:
        if _fn.name.startswith("ClearPointBonusButton@<lambda : ClearPointBonusButton@Init"):
            _chunk = bytes(orig_code[_fn.address : min(_fn.address + 256, orig_code_len)])
            if _push_cp_set in _chunk:
                FN_CP_BTN_TOGGLE = _fn.index
                break
    if FN_CP_BTN_TOGGLE == -1:
        raise ValueError("Could not locate ClearPointBonusButton toggle lambda in AIN")

    FN_ADVSEL_ONCLICK = sym.fn("AdvSelection@OnClick", nr_args=1)
    FN_ADV_QSEL_CTOR = sym.fn("SceneAdvQuestSelection@0", nr_args=2)
    FN_ADV_QSEL_INIT2 = sym.fn("SceneAdvQuestSelection@2", nr_args=0)
    FN_ADV_QSEL_ONCLICK = sym.fn("SceneAdvQuestSelection@OnClick", nr_args=1)
    FN_YESNO_CTOR = sym.fn("SceneYesNoDialog@0", nr_args=2)
    FN_YESNO_INIT2 = sym.fn("SceneYesNoDialog@2", nr_args=0)
    FN_YESNO_ONCLICK = sym.fn("SceneYesNoDialog@OnClick", nr_args=1)
    # Phase 2 + Phase 3 Strategy / Country / Basecamp / FoodTicket / Transition symbols (verified against Rance10.ain)
    FN_PCP_HUMAN_CNT = sym.fn("PlayerCommonParam@HumanCount::get", nr_args=0)
    FN_PCP_HUMAN_DEAD = sym.fn("PlayerCommonParam@HumanDead::get", nr_args=0)
    FN_PCP_HUMAN_DEAD_PER = sym.fn("PlayerCommonParam@HumanDeadPer::get", nr_args=0)
    FN_PCP_FOOD_TICKET = sym.fn("PlayerCommonParam@FoodTicket::get", nr_args=0)
    FN_CC_GET_COUNT = sym.fn("CountryCollection@GetCount", nr_args=0)
    FN_CC_GET = sym.fn("CountryCollection@Get", nr_args=1)
    FN_CTRY_NAME = sym.fn("Country@GetName", nr_args=0)
    FN_CTRY_WARSTATE = sym.fn("Country@GetWarState", nr_args=0)
    FN_CTRY_PARMY = sym.fn("Country@GetPlayerArmy", nr_args=0)
    FN_CTRY_EARMY = sym.fn("Country@GetEnemyArmy", nr_args=0)
    FN_CTRY_ADMIRAL_DEAD = sym.fn("Country@AdmiralDeadCount::get", nr_args=0)
    FN_CTRY_IS_DEAD = sym.fn("Country@IsDead", nr_args=0)
    FN_FIND_COUNTRY = sym.fn("findCountryFromId", nr_args=1)
    FN_QC_FIND_STR = sym.fn("QuestCollection@Find", nr_args=1, first_arg_type=AIN_STRING)
    FN_QUEST_ID = sym.fn("Quest@Id::get", nr_args=0)
    FN_QUEST_COUNTRY_ID = sym.fn("Quest@CountryId::get", nr_args=0)
    FN_QUEST_DESC = sym.fn("Quest@Desc::get", nr_args=0)
    FN_FIND_CARD_ID = sym.fn("findPlayerCardFromId", nr_args=1)
    FN_SQS_CTOR = sym.fn("SceneQuestSelect@0", nr_args=2)
    FN_SQS_INIT2 = sym.fn("SceneQuestSelect@2", nr_args=0)
    FN_SQLS_CTOR = sym.fn("SceneQuestListSelect@0", nr_args=4)
    FN_SQLS_INIT2 = sym.fn("SceneQuestListSelect@2", nr_args=0)
    FN_SQLS_ONCLICK = sym.fn("SceneQuestListSelect@OnClickQuestList", nr_args=1)
    FN_SQSBC_CTOR = sym.fn("SceneQuestSelectBaseCamp@0", nr_args=1)
    FN_SQSBC_INIT2 = sym.fn("SceneQuestSelectBaseCamp@2", nr_args=0)
    FN_QLV_ONCLICK = sym.fn("QuestListView@OnClick", nr_args=1)
    FN_SQCD_CTOR = sym.fn("SceneQuestConfirmDialog@0", nr_args=3)
    FN_SQCD_INIT2 = sym.fn("SceneQuestConfirmDialog@2", nr_args=0)
    FN_SQCD_SET_CONFIRM = sym.fn("SceneQuestConfirmDialog@IsConfirm::set", nr_args=1)
    FN_STS_CTOR = sym.fn("SceneTurnStart@0", nr_args=1)
    FN_STS_INIT2 = sym.fn("SceneTurnStart@2", nr_args=0)
    FN_STS_FADEOUT = sym.fn("SceneTurnStart@FadeOut", nr_args=0)
    FN_STS_ON_FADEIN_BTN = sym.fn("SceneTurnStart@OnFadeInButtonFinishEvent", nr_args=0)
    FN_LS_AUTOSAVE = sym.fn("LocalSave::AutoSave", nr_args=1)
    FN_SQR_CTOR = sym.fn("SceneQuestResult@0", nr_args=4)
    FN_SQR_INIT2 = sym.fn("SceneQuestResult@2", nr_args=0)
    FN_SQR_ONCLICK = sym.fn("SceneQuestResult@OnClick", nr_args=0)
    FN_SCRU_CTOR = sym.fn("SceneCardRankUp@0", nr_args=2)
    FN_SCRU_INIT2 = sym.fn("SceneCardRankUp@2", nr_args=0)
    FN_SFT_CTOR = sym.fn("SceneFoodTicket@0", nr_args=1)
    FN_SFT_INIT2 = sym.fn("SceneFoodTicket@2", nr_args=0)
    FN_SFT_FADEOUT = sym.fn("SceneFoodTicket@FadeOut", nr_args=0)
    FN_FTTG_ONCLICK = sym.fn("FoodTicketTargetGroup@OnClickCard", nr_args=1)
    FN_FTTG_SET_ENABLE = sym.fn("FoodTicketTargetGroup@SetEnable", nr_args=1)
    FN_FTTG_ON_FINISH_FADEIN = sym.fn("FoodTicketTargetGroup@OnFinishFadeIn", nr_args=0)
    FN_SFTCD_CTOR = sym.fn("SceneFoodTicketConfirmDialog@0", nr_args=3)
    FN_SFTCD_INIT2 = sym.fn("SceneFoodTicketConfirmDialog@2", nr_args=0)
    FN_SFTCD_ONCLICK = sym.fn("SceneFoodTicketConfirmDialog@OnClickButton", nr_args=1)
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
    M_STITLE_STACK = sym.member("SceneTitle", "m_sceneStack")
    M_SCP_STACK = sym.member("SceneClearPoint", "m_sceneStack")
    M_SCP_BUTTONS = sym.member("SceneClearPoint", "m_buttons")
    M_CPBTN_BONUS = sym.member("ClearPointBonusButton", "m_bonus")
    M_ADVSEL_SELECTION = sym.member("AdvSelection", "m_selection")
    M_ADVSEL_SELECTED = sym.member("AdvSelection", "m_selected")
    M_ADVSEL_BUTTON = sym.member("AdvSelection", "m_button")
    M_ADVQSEL_STACK = sym.member("SceneAdvQuestSelection", "m_sceneStack")
    M_ADVQSEL_VIEW = sym.member("SceneAdvQuestSelection", "m_view")
    M_QMSV_SELS = sym.member("QuestMapSelectionView", "m_selections")
    M_YESNO_STACK = sym.member("SceneYesNoDialog", "m_sceneStack")
    M_SQS_PHASE = sym.member("SceneQuestSelect", "m_phase")
    M_SQS_QUESTIDS = sym.member("SceneQuestSelect", "m_questIds")
    M_SQS_RESULT = sym.member("SceneQuestSelect", "m_result")
    M_SQS_IS_FADEOUT = sym.member("SceneQuestSelect", "m_isFadeOut")
    M_SQS_STACK = sym.member("SceneQuestSelect", "m_sceneStack")
    M_SQLS_RESULT = sym.member("SceneQuestListSelect", "m_result")
    M_SQLS_QUESTIDS = sym.member("SceneQuestListSelect", "m_questIds")
    M_SQLS_STACK = sym.member("SceneQuestListSelect", "m_sceneStack")
    M_SQSBC_QUESTIDS = sym.member("SceneQuestSelectBaseCamp", "m_questIds")
    M_SQSBC_SELECTED = sym.member("SceneQuestSelectBaseCamp", "m_selectedIndex")
    M_SQSBC_QLIST = sym.member("SceneQuestSelectBaseCamp", "m_questList")
    M_SQSBC_STACK = sym.member("SceneQuestSelectBaseCamp", "m_sceneStack")
    M_SQCD_STACK = sym.member("SceneQuestConfirmDialog", "m_sceneStack")
    M_STS_STACK = sym.member("SceneTurnStart", "m_sceneStack")
    M_SQR_STACK = sym.member("SceneQuestResult", "m_sceneStack")
    M_SQR_FADEOUT = sym.member("SceneQuestResult", "m_isFadeOut")
    M_SCRU_STACK = sym.member("SceneCardRankUp", "m_sceneStack")
    M_SFT_CARDIDS = sym.member("SceneFoodTicket", "m_cardIds")
    M_SFT_SELECTOR = sym.member("SceneFoodTicket", "m_selector")
    M_SFT_STACK = sym.member("SceneFoodTicket", "m_sceneStack")
    M_SFTCD_STACK = sym.member("SceneFoodTicketConfirmDialog", "m_sceneStack")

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
    # Phase 1 Autonomy functions (29..40)
    FN_CAN_SAVE_NOW = orig_fn_count + 29
    FN_DUMP_SAVE_SLOTS = orig_fn_count + 30
    FN_WRITE_TITLE_IDLE = orig_fn_count + 31
    FN_DUMP_TITLE = orig_fn_count + 32
    FN_ON_TITLE_FRAME = orig_fn_count + 33
    FN_WRITE_CP_IDLE = orig_fn_count + 34
    FN_DUMP_CP = orig_fn_count + 35
    FN_ON_CP_FRAME = orig_fn_count + 36
    FN_WRITE_DLG_IDLE = orig_fn_count + 37
    FN_DUMP_DLG = orig_fn_count + 38
    FN_ON_DLG_FRAME = orig_fn_count + 39
    FN_ON_SAVE_FRAME = orig_fn_count + 40
    # Phase 2 + Phase 3 Strategy & FoodTicket functions (41..46)
    FN_WRITE_STRAT_IDLE = orig_fn_count + 41
    FN_DUMP_STRAT = orig_fn_count + 42
    FN_ON_STRAT_FRAME = orig_fn_count + 43
    FN_WRITE_FOOD_IDLE = orig_fn_count + 44
    FN_DUMP_FOOD = orig_fn_count + 45
    FN_ON_FOOD_FRAME = orig_fn_count + 46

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
    cb.emit(OP_CALLFUNC, FN_ON_TITLE_FRAME)
    cb.emit(OP_CALLFUNC, FN_ON_CP_FRAME)
    cb.emit(OP_CALLFUNC, FN_ON_DLG_FRAME)
    cb.emit(OP_CALLFUNC, FN_ON_SAVE_FRAME)
    cb.emit(OP_CALLFUNC, FN_ON_STRAT_FRAME)
    cb.emit(OP_CALLFUNC, FN_ON_FOOD_FRAME)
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
    set_g_int(G_SAVE_LAST_MAP_SEQ, lambda: load_g(G_MAP_SEQ))
    cb.emit(OP_CALLFUNC, FN_DUMP_SAVE_SLOTS)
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

    # Auto-refresh save_slots.r10 once whenever SceneQuestMap reaches a new map_seq (throttled; never per-frame)
    load_g(G_MAP_SEQ)
    load_g(G_SAVE_LAST_MAP_SEQ)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "mfr_after_save_sync")
    set_g_int(G_SAVE_LAST_MAP_SEQ, lambda: load_g(G_MAP_SEQ))
    cb.emit(OP_CALLFUNC, FN_DUMP_SAVE_SLOTS)
    cb.label("mfr_after_save_sync")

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
    cb.emit_jump(OP_IFNZ, "pf_chk_qconfirm")
    load_g(G_SUMMARY_TICK)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "pf_summary_clear")
    load_g(G_SUMMARY)
    cb.emit(OP_PUSH, M_SSUM_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pf_chk_qconfirm")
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
    cb.emit_jump(OP_IFZ, "pf_chk_qconfirm")
    set_g_int(G_SUMMARY_TICK, lambda: (load_g(G_SUMMARY_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_SUMMARY_TICK)
    cb.emit(OP_PUSH, 18)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "pf_chk_qconfirm")
    set_g_int(G_SUMMARY_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_AUTO_SKIP_FLAG)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "pf_chk_qconfirm")
    set_g_int(G_SUMMARY_TICK, lambda: cb.emit(OP_PUSH, -1))
    load_g(G_SUMMARY)
    cb.emit(OP_PUSH, FN_SSUM_EXIT)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_CALLMETHOD, 1)
    cb.label("pf_summary_clear")
    clear_ref_g(G_SUMMARY)
    set_g_int(G_SUMMARY_TICK, lambda: cb.emit(OP_PUSH, 0))

    # --- 4) SceneQuestConfirmDialog (confirm quest launch when auto_result.flag is active) ---
    cb.label("pf_chk_qconfirm")
    load_g(G_QCONFIRM)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pf_chk_foodconfirm")
    load_g(G_QCONFIRM_TICK)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "pf_qconfirm_clear")
    load_g(G_QCONFIRM)
    cb.emit(OP_PUSH, M_SQCD_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pf_chk_foodconfirm")
    load_g(G_QCONFIRM)
    cb.emit(OP_PUSH, M_SQCD_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_FINISH)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFNZ, "pf_qconfirm_clear")
    load_g(G_QCONFIRM)
    cb.emit(OP_PUSH, M_SQCD_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_ACTIVE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFZ, "pf_chk_foodconfirm")
    set_g_int(G_QCONFIRM_TICK, lambda: (load_g(G_QCONFIRM_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_QCONFIRM_TICK)
    cb.emit(OP_PUSH, 10)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "pf_chk_foodconfirm")
    set_g_int(G_QCONFIRM_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_AUTO_RES_FLAG)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "pf_chk_foodconfirm")
    set_g_int(G_QCONFIRM_TICK, lambda: cb.emit(OP_PUSH, -1))
    load_g(G_QCONFIRM)
    cb.emit(OP_PUSH, FN_SQCD_SET_CONFIRM)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_CALLMETHOD, 1)
    load_g(G_QCONFIRM)
    cb.emit(OP_PUSH, M_SQCD_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_EXIT)
    cb.emit(OP_CALLMETHOD, 0)
    cb.label("pf_qconfirm_clear")
    clear_ref_g(G_QCONFIRM)
    set_g_int(G_QCONFIRM_TICK, lambda: cb.emit(OP_PUSH, 0))

    # --- 5) SceneFoodTicketConfirmDialog (confirm food ticket when auto_result.flag is active) ---
    cb.label("pf_chk_foodconfirm")
    load_g(G_FOOD_CONFIRM)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pf_chk_turnstart")
    load_g(G_FOOD_CONFIRM_TICK)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "pf_foodconfirm_clear")
    load_g(G_FOOD_CONFIRM)
    cb.emit(OP_PUSH, M_SFTCD_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pf_chk_turnstart")
    load_g(G_FOOD_CONFIRM)
    cb.emit(OP_PUSH, M_SFTCD_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_FINISH)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFNZ, "pf_foodconfirm_clear")
    load_g(G_FOOD_CONFIRM)
    cb.emit(OP_PUSH, M_SFTCD_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_ACTIVE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFZ, "pf_chk_turnstart")
    set_g_int(G_FOOD_CONFIRM_TICK, lambda: (load_g(G_FOOD_CONFIRM_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_FOOD_CONFIRM_TICK)
    cb.emit(OP_PUSH, 10)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "pf_chk_turnstart")
    set_g_int(G_FOOD_CONFIRM_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_AUTO_RES_FLAG)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "pf_chk_turnstart")
    set_g_int(G_FOOD_CONFIRM_TICK, lambda: cb.emit(OP_PUSH, -1))
    load_g(G_FOOD_CONFIRM)
    cb.emit(OP_PUSH, FN_SFTCD_ONCLICK)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_CALLMETHOD, 1)
    cb.label("pf_foodconfirm_clear")
    clear_ref_g(G_FOOD_CONFIRM)
    set_g_int(G_FOOD_CONFIRM_TICK, lambda: cb.emit(OP_PUSH, 0))

    # --- 6) SceneTurnStart (pure turn-transition screen; skip ONLY after OnFadeInButtonFinishEvent AutoSave!) ---
    cb.label("pf_chk_turnstart")
    load_g(G_TURNSTART)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pf_chk_qresult")
    load_g(G_TURNSTART_TICK)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "pf_turnstart_clear")
    load_g(G_TURNSTART)
    cb.emit(OP_PUSH, M_STS_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pf_chk_qresult")
    load_g(G_TURNSTART)
    cb.emit(OP_PUSH, M_STS_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_FINISH)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFNZ, "pf_turnstart_clear")
    load_g(G_TURNSTART)
    cb.emit(OP_PUSH, M_STS_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_ACTIVE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFZ, "pf_chk_qresult")
    # Strict gate: wait until OnFadeInButtonFinishEvent has finished ThumbnailCapture + LocalSave::AutoSave(0)
    load_g(G_TURNSTART_READY)
    cb.emit_jump(OP_IFZ, "pf_chk_qresult")
    set_g_int(G_TURNSTART_TICK, lambda: (load_g(G_TURNSTART_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_TURNSTART_TICK)
    cb.emit(OP_PUSH, 20)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "pf_chk_qresult")
    set_g_int(G_TURNSTART_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_AUTO_RES_FLAG)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFNZ, "pf_turnstart_do")
    push_dir_plus(S_AUTO_SKIP_FLAG)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "pf_chk_qresult")
    cb.label("pf_turnstart_do")
    set_g_int(G_TURNSTART_TICK, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_TURNSTART_READY, lambda: cb.emit(OP_PUSH, 0))
    load_g(G_TURNSTART)
    cb.emit(OP_PUSH, FN_STS_FADEOUT)
    cb.emit(OP_CALLMETHOD, 0)
    cb.label("pf_turnstart_clear")
    clear_ref_g(G_TURNSTART)
    set_g_int(G_TURNSTART_TICK, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_TURNSTART_READY, lambda: cb.emit(OP_PUSH, 0))

    # --- 7) SceneQuestResult (quest clear summary banner; skip when auto_result or auto_skip_summary is active) ---
    cb.label("pf_chk_qresult")
    load_g(G_QRESULT)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pf_chk_cardrankup")
    load_g(G_QRESULT_TICK)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "pf_qresult_clear")
    load_g(G_QRESULT)
    cb.emit(OP_PUSH, M_SQR_FADEOUT)
    cb.emit(OP_REF)
    cb.emit_jump(OP_IFNZ, "pf_qresult_clear")
    load_g(G_QRESULT)
    cb.emit(OP_PUSH, M_SQR_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pf_chk_cardrankup")
    load_g(G_QRESULT)
    cb.emit(OP_PUSH, M_SQR_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_FINISH)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFNZ, "pf_qresult_clear")
    load_g(G_QRESULT)
    cb.emit(OP_PUSH, M_SQR_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_ACTIVE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFZ, "pf_chk_cardrankup")
    set_g_int(G_QRESULT_TICK, lambda: (load_g(G_QRESULT_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_QRESULT_TICK)
    cb.emit(OP_PUSH, 45)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "pf_chk_cardrankup")
    set_g_int(G_QRESULT_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_AUTO_RES_FLAG)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFNZ, "pf_qresult_do")
    push_dir_plus(S_AUTO_SKIP_FLAG)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "pf_chk_cardrankup")
    cb.label("pf_qresult_do")
    set_g_int(G_QRESULT_TICK, lambda: cb.emit(OP_PUSH, -1))
    load_g(G_QRESULT)
    cb.emit(OP_PUSH, FN_SQR_ONCLICK)
    cb.emit(OP_CALLMETHOD, 0)
    cb.label("pf_qresult_clear")
    clear_ref_g(G_QRESULT)
    set_g_int(G_QRESULT_TICK, lambda: cb.emit(OP_PUSH, 0))

    # --- 8) SceneCardRankUp (card rank-up notification; skip when auto_result or auto_skip_summary is active) ---
    cb.label("pf_chk_cardrankup")
    load_g(G_CARDRANKUP)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pf_ret")
    load_g(G_CARDRANKUP_TICK)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "pf_cardrankup_clear")
    load_g(G_CARDRANKUP)
    cb.emit(OP_PUSH, M_SCRU_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "pf_ret")
    load_g(G_CARDRANKUP)
    cb.emit(OP_PUSH, M_SCRU_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_FINISH)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFNZ, "pf_cardrankup_clear")
    load_g(G_CARDRANKUP)
    cb.emit(OP_PUSH, M_SCRU_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_ACTIVE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFZ, "pf_ret")
    set_g_int(G_CARDRANKUP_TICK, lambda: (load_g(G_CARDRANKUP_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_CARDRANKUP_TICK)
    cb.emit(OP_PUSH, 45)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "pf_ret")
    set_g_int(G_CARDRANKUP_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_AUTO_RES_FLAG)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFNZ, "pf_cardrankup_do")
    push_dir_plus(S_AUTO_SKIP_FLAG)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "pf_ret")
    cb.label("pf_cardrankup_do")
    set_g_int(G_CARDRANKUP_TICK, lambda: cb.emit(OP_PUSH, -1))
    load_g(G_CARDRANKUP)
    cb.emit(OP_PUSH, M_SCRU_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_EXIT)
    cb.emit(OP_CALLMETHOD, 0)
    cb.label("pf_cardrankup_clear")
    clear_ref_g(G_CARDRANKUP)
    set_g_int(G_CARDRANKUP_TICK, lambda: cb.emit(OP_PUSH, 0))

    cb.label("pf_ret")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_POPUP_FRAME)
    func_entries.append(
        _pack_func_entry(addr_popup_frame, "AutoRPG_OnPopupFrame", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 28: AutoRPG_OnAdvSkipFrame() -> void
    #   Safely drives native skip inside `SceneAdv@RunAdv`:
    #     - Optional unread skip (`auto_skip_unread.flag`): enables native
    #       `message::detail::全文快进设定(true)` ONLY while in active SceneAdv,
    #       not in Replay mode, not in menus/dialogs, and with NO active choice
    #       (`g_advSelection` empty/hidden); immediately resets `全文快进设定(false)`
    #       upon encountering choices, dialogs, menus, leaving SceneAdv, or flag removal.
    #     - Default seen-only skip (`auto_skip_summary.flag`): strict per-line
    #       read-only lock (`message::detail::g_已读消息 != 0`), completely unaffected
    #       when `auto_skip_unread.flag` is absent.
    # =========================================================================
    cb.emit(OP_FUNC, FN_ON_ADV_SKIP_FRAME)
    addr_adv_skip = cb.pc

    # --- A. Outside SceneAdv@RunAdv (`g_advMessageWindow == -1`) ---
    load_g(G_ADV_MSG_WIN)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "adv_in_run")

    # Reset unread full-skip immediately upon leaving SceneAdv
    load_g(G_ADV_UNREAD_SKIP)
    cb.emit_jump(OP_IFZ, "adv_out_chk_seen")
    set_g_int(G_ADV_UNREAD_SKIP, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_CALLFUNC, FN_MSG_FULLSKIP_SET)

    # Clean up any seen-only skip mode we activated and avoid polluting g_advMode.IsSkipMode
    cb.label("adv_out_chk_seen")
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
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "adv_out_chk_ref")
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
    # 1) Never auto-skip during Replay mode (NULL-guarded)
    load_g(G_REPLAY_FLAG)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "adv_after_replay")
    load_g(G_REPLAY_FLAG)
    cb.emit(OP_PUSH, FN_REPLAY_IS_ACTIVE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFNZ, "adv_stop_if_auto")
    cb.label("adv_after_replay")

    # 2) Verify captured SceneAdv & active top SceneStack (yield on menus/save/load/config/dialogs)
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

    # 2b) 0-frame halt on any active choice or confirmation dialog
    load_g(G_YESNO)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_NOTE)
    cb.emit_jump(OP_IFNZ, "adv_stop_if_auto")
    load_g(G_ADV_QSEL)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_NOTE)
    cb.emit_jump(OP_IFNZ, "adv_stop_if_auto")
    load_g(G_ADV_SEL)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "adv_chk_perm")
    load_g(G_ADV_SEL)
    cb.emit(OP_PUSH, M_ADVSEL_BUTTON)
    cb.emit(OP_REF)
    cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRUCT)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_GT)
    cb.emit_jump(OP_IFNZ, "adv_stop_if_auto")
    load_g(G_ADV_SEL)
    cb.emit(OP_PUSH, M_ADVSEL_SELECTION)
    cb.emit(OP_REF)
    cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_GT)
    cb.emit_jump(OP_IFNZ, "adv_stop_if_auto")

    # 3) Respect engine skip permission
    cb.label("adv_chk_perm")
    cb.emit(OP_CALLFUNC, FN_MSG_SKIP_PERM)
    cb.emit_jump(OP_IFZ, "adv_stop_if_auto")

    # 3b) Opt-in unread skip (`auto_skip_unread.flag`) — throttled probe every 6 frames
    set_g_int(G_ADV_TICK, lambda: (load_g(G_ADV_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_ADV_UNREAD_SKIP)
    cb.emit_jump(OP_IFZ, "adv_unread_probe_idle")
    load_g(G_ADV_TICK)
    cb.emit(OP_PUSH, 6)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "adv_unread_check_disk")
    cb.emit(OP_CALLFUNC, FN_MSG_FULLSKIP_GET)
    cb.emit_jump(OP_IFNZ, "adv_ret")
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_CALLFUNC, FN_MSG_FULLSKIP_SET)
    cb.emit_jump(OP_JUMP, "adv_ret")

    cb.label("adv_unread_probe_idle")
    load_g(G_ADV_TICK)
    cb.emit(OP_PUSH, 6)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "adv_seen_gate")

    cb.label("adv_unread_check_disk")
    set_g_int(G_ADV_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_AUTO_SKIP_UNREAD_FLAG)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "adv_unread_off")
    set_g_int(G_ADV_UNREAD_SKIP, lambda: cb.emit(OP_PUSH, 1))
    cb.emit(OP_CALLFUNC, FN_MSG_FULLSKIP_GET)
    cb.emit_jump(OP_IFNZ, "adv_ret")
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_CALLFUNC, FN_MSG_FULLSKIP_SET)
    cb.emit_jump(OP_JUMP, "adv_ret")

    cb.label("adv_unread_off")
    load_g(G_ADV_UNREAD_SKIP)
    cb.emit_jump(OP_IFZ, "adv_seen_gate_disk")
    set_g_int(G_ADV_UNREAD_SKIP, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_CALLFUNC, FN_MSG_FULLSKIP_SET)

    # 4) Default seen-only skip path (strict per-line read flag + click-wait)
    cb.label("adv_seen_gate_disk")
    load_g(G_MSG_IS_READ)
    cb.emit_jump(OP_IFZ, "adv_stop_seen_only")
    load_g(G_MSG_WAIT_KEY)
    cb.emit_jump(OP_IFZ, "adv_ret")
    cb.emit_jump(OP_JUMP, "adv_reset_tick")

    cb.label("adv_seen_gate")
    load_g(G_MSG_IS_READ)
    cb.emit_jump(OP_IFZ, "adv_stop_seen_only")
    load_g(G_MSG_WAIT_KEY)
    cb.emit_jump(OP_IFZ, "adv_ret")
    load_g(G_ADV_AUTOSKIP)
    cb.emit_jump(OP_IFZ, "adv_ret")
    cb.emit(OP_CALLFUNC, FN_MSG_SKIP_GET)
    cb.emit_jump(OP_IFNZ, "adv_ret")

    cb.label("adv_reset_tick")
    set_g_int(G_ADV_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_AUTO_SKIP_FLAG)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "adv_stop_seen_only")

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
    load_g(G_ADV_UNREAD_SKIP)
    cb.emit_jump(OP_IFZ, "adv_stop_seen_only")
    set_g_int(G_ADV_UNREAD_SKIP, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_CALLFUNC, FN_MSG_FULLSKIP_SET)

    cb.label("adv_stop_seen_only")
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
        _pack_func_entry(addr_adv_skip, "AutoRPG_OnAdvSkipFrame", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 29: AutoRPG_CanSaveNow() -> int (1 if safe to call LocalSave::Save, else 0)
    # =========================================================================
    cb.emit(OP_FUNC, FN_CAN_SAVE_NOW)
    addr_can_save = cb.pc
    for g_block in (
        G_TITLE,
        G_CP,
        G_BATTLE,
        G_RESULT,
        G_GETCARD,
        G_YESNO,
        G_ADV_QSEL,
        G_NEWCARD,
        G_MAPCARD,
        G_SUMMARY,
        G_QCONFIRM,
        G_FOOD_CONFIRM,
        G_TURNSTART,
        G_QRESULT,
        G_CARDRANKUP,
        G_FOOD,
    ):
        load_g(g_block)
        cb.emit(OP_PUSH, -1)
        cb.emit(OP_NOTE)
        cb.emit_jump(OP_IFNZ, "csave_no")

    # Require active in-game phase (GamePhase::None == 0 -> not in playable campaign)
    emit_method0_on_g(G_GAME_CTX, FN_GC_PHASE)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "csave_no")

    # Block during in-ADV selection buttons
    load_g(G_ADV_SEL)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "csave_chk_map")
    load_g(G_ADV_SEL)
    cb.emit(OP_PUSH, M_ADVSEL_BUTTON)
    cb.emit(OP_REF)
    cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRUCT)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_GT)
    cb.emit_jump(OP_IFNZ, "csave_no")

    # If inside SceneQuestMap, require route waiting (not moving/animating between nodes)
    cb.label("csave_chk_map")
    load_g(G_QUESTMAP)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "csave_chk_strat")
    load_g(G_MAP_WAIT)
    cb.emit_jump(OP_IFZ, "csave_no")

    # If inside any strategy/basecamp scene, require settled waiting state (G_STRAT_WAIT != 0)
    cb.label("csave_chk_strat")
    for g_st in (G_QSEL, G_QLSEL, G_QBASE):
        load_g(g_st)
        cb.emit(OP_PUSH, -1)
        cb.emit(OP_NOTE)
        cb.emit_jump(OP_IFNZ, "csave_req_strat_wait")
    cb.emit_jump(OP_JUMP, "csave_chk_adv")
    cb.label("csave_req_strat_wait")
    load_g(G_STRAT_WAIT)
    cb.emit_jump(OP_IFZ, "csave_no")

    # If inside active ADV message run, require stable click-wait (not mid-animation)
    cb.label("csave_chk_adv")
    load_g(G_ADV)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "csave_yes")
    load_g(G_ADV_MSG_WIN)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "csave_yes")
    load_g(G_MSG_WAIT_KEY)
    cb.emit_jump(OP_IFZ, "csave_no")

    cb.label("csave_yes")
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_RETURN)
    cb.label("csave_no")
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_CAN_SAVE_NOW)
    func_entries.append(
        _pack_func_entry(addr_can_save, "AutoRPG_CanSaveNow", AinType(AIN_INT, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 30: AutoRPG_DumpSaveSlots() -> void
    #   Atomically exports `.autorpg_bridge/save_slots.r10`:
    #     SAVE_HEADER\t<seq>\t<can_save>\t<can_load>\t<first_empty_slot>\t<current_turn>\t<current_phase>
    #     SLOT\t<slot_index>\t<exists>\t<title_or_comment>\t<turn>\t<info>
    #     END
    # =========================================================================
    save_dump_locals = [
        _VarSpec("slot", AinType(AIN_INT, -1, 0)),                                # 0
        _VarSpec("empty_cnt", AinType(AIN_INT, -1, 0)),                           # 1
        _VarSpec("can_save", AinType(AIN_INT, -1, 0)),                            # 2
        _VarSpec("can_load", AinType(AIN_INT, -1, 0)),                            # 3
        _VarSpec("r_info", AinType(AIN_REF_STRUCT, ST_SAVE_OBJ_INFO, 0)),         # 4
    ]
    SD_SLOT, SD_EMPTY, SD_CANSAVE, SD_CANLOAD, SD_INFO = 0, 1, 2, 3, 4

    cb.emit(OP_FUNC, FN_DUMP_SAVE_SLOTS)
    addr_dump_save = cb.pc
    # Ensure sentinels are initialized even if first dump happens before AutoRPG_OnSaveFrame
    load_g(G_SAVE_BOOT)
    cb.emit_jump(OP_IFNZ, "sd_boot_ok")
    set_g_int(G_SAVE_BOOT, lambda: cb.emit(OP_PUSH, 1))
    set_g_int(G_SAVE_LAST_CMD, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_DLG_LAST_CMD, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_SAVE_LAST_OP_SEQ, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_SAVE_LAST_OP_OK, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_SAVE_LAST_MAP_SEQ, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_STRAT_LAST_CMD, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_STRAT_SAVE_SEQ, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_FOOD_LAST_CMD, lambda: cb.emit(OP_PUSH, -1))
    cb.label("sd_boot_ok")
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    set_l_int(SD_CANSAVE, lambda: cb.emit(OP_CALLFUNC, FN_CAN_SAVE_NOW))
    set_l_int(SD_CANLOAD, lambda: cb.emit(OP_PUSH, 0))
    load_l(SD_CANSAVE)
    cb.emit_jump(OP_IFNZ, "sd_set_canload")
    load_g(G_TITLE)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_NOTE)
    cb.emit_jump(OP_IFNZ, "sd_set_canload")
    for g_ready in (G_WAITING, G_MAP_WAIT, G_BINFO_WAIT, G_CARD_WAIT, G_STRAT_WAIT, G_FOOD_WAIT):
        load_g(g_ready)
        cb.emit_jump(OP_IFNZ, "sd_set_canload")
    cb.emit_jump(OP_JUMP, "sd_open")
    cb.label("sd_set_canload")
    set_l_int(SD_CANLOAD, lambda: cb.emit(OP_PUSH, 1))

    cb.label("sd_open")
    set_g_int(G_SAVE_SEQ, lambda: (load_g(G_SAVE_SEQ), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    push_dir_plus(S_SAVE_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "sd_exit")

    # SAVE_HEADER\t<seq>\t<can_save>\t<can_load>\t<first_empty_slot>\t<current_turn>\t<current_phase>\t<last_op_seq>\t<last_op_ok>\n
    tf_write_s(S_SAVE_HDR)
    tf_write_int(lambda: load_g(G_SAVE_SEQ))
    tf_write_s(S_TAB)
    tf_write_int(lambda: load_l(SD_CANSAVE))
    tf_write_s(S_TAB)
    tf_write_int(lambda: load_l(SD_CANLOAD))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_CALLFUNC, FN_LS_EMPTY_IDX))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_GAME_CTX, FN_GC_TURN))
    tf_write_s(S_TAB)
    tf_write_clean(
        lambda: (
            emit_method0_on_g(G_GAME_CTX, FN_GC_PHASE),
            cb.emit(OP_CALLFUNC, FN_GAME_PHASE_STR),
        )
    )
    tf_write_s(S_TAB)
    tf_write_int(lambda: load_g(G_SAVE_LAST_OP_SEQ))
    tf_write_s(S_TAB)
    tf_write_int(lambda: load_g(G_SAVE_LAST_OP_OK))
    tf_write_s(S_NL)

    # Allocate a reusable SaveObjectInfo via native LocalSave::CreateSaveInfo(0) (zero OP_NEW needed!)
    store_owned_ref_l(
        SD_INFO,
        lambda: (cb.emit(OP_PUSH, 0), cb.emit(OP_CALLFUNC, FN_LS_CREATE_INFO)),
    )

    def _emit_write_occupied_slot(lbl_prefix: str) -> None:
        tf_write_s(S_SLOT)
        tf_write_int(lambda: load_l(SD_SLOT))
        tf_write_s(S_TAB)
        tf_write_int(lambda: cb.emit(OP_PUSH, 1))
        tf_write_s(S_TAB)
        load_l(SD_INFO)
        cb.emit(OP_PUSH, -1)
        cb.emit(OP_EQUALE)
        cb.emit_jump(OP_IFNZ, f"{lbl_prefix}_noinfo")
        load_l(SD_INFO)
        load_l(SD_SLOT)
        cb.emit(OP_CALLFUNC, FN_LS_GET_INFO)
        cb.emit_jump(OP_IFZ, f"{lbl_prefix}_noinfo")
        tf_write_clean(lambda: emit_method0_on_l(SD_INFO, FN_SOI_COMMENT))
        tf_write_s(S_TAB)
        tf_write_int(lambda: emit_method0_on_l(SD_INFO, FN_SOI_TURN))
        tf_write_s(S_TAB)
        tf_write_clean(
            lambda: (
                emit_method0_on_l(SD_INFO, FN_SOI_CHAPTER),
                cb.emit(OP_CALLFUNC, FN_GAME_CHAPTER_STR),
                cb.emit(OP_S_PUSH, S_PIPE_SEP),
                cb.emit(OP_S_ADD),
                emit_method0_on_l(SD_INFO, FN_SOI_PHASE),
                cb.emit(OP_CALLFUNC, FN_GAME_PHASE_STR),
                cb.emit(OP_S_ADD),
                cb.emit(OP_S_PUSH, S_PIPE_SEP),
                cb.emit(OP_S_ADD),
                emit_method0_on_l(SD_INFO, FN_SOI_DATETIME),
                cb.emit(OP_S_ADD),
            )
        )
        tf_write_s(S_NL)
        cb.emit_jump(OP_JUMP, f"{lbl_prefix}_done")
        cb.label(f"{lbl_prefix}_noinfo")
        tf_write_s(S_EMPTY)
        tf_write_s(S_TAB)
        tf_write_int(lambda: cb.emit(OP_PUSH, 0))
        tf_write_s(S_TAB)
        tf_write_s(S_EMPTY)
        tf_write_s(S_NL)
        cb.label(f"{lbl_prefix}_done")

    # Scan manual save slots 0..998 (all occupied + first 5 empty)
    set_l_int(SD_EMPTY, lambda: cb.emit(OP_PUSH, 0))
    set_l_int(SD_SLOT, lambda: cb.emit(OP_PUSH, 0))
    cb.label("sd_loop")
    load_l(SD_SLOT)
    cb.emit(OP_PUSH, 999)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "sd_auto_start")
    load_l(SD_SLOT)
    cb.emit(OP_CALLFUNC, FN_LS_IS_EXIST)
    cb.emit_jump(OP_IFZ, "sd_chk_empty")
    _emit_write_occupied_slot("sd_occ")
    cb.emit_jump(OP_JUMP, "sd_next")

    cb.label("sd_chk_empty")
    load_l(SD_EMPTY)
    cb.emit(OP_PUSH, 5)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "sd_next")
    set_l_int(SD_EMPTY, lambda: (load_l(SD_EMPTY), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    tf_write_s(S_SLOT)
    tf_write_int(lambda: load_l(SD_SLOT))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    tf_write_s(S_TAB)
    tf_write_s(S_EMPTY)
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    tf_write_s(S_TAB)
    tf_write_s(S_EMPTY)
    tf_write_s(S_NL)

    cb.label("sd_next")
    set_l_int(SD_SLOT, lambda: (load_l(SD_SLOT), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "sd_loop")

    # Also include any occupied Chapter 1 auto-save slots (5000..5009)
    cb.label("sd_auto_start")
    set_l_int(SD_SLOT, lambda: cb.emit(OP_PUSH, 5000))
    cb.label("sd_auto_loop")
    load_l(SD_SLOT)
    cb.emit(OP_PUSH, 5010)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "sd_finish")
    load_l(SD_SLOT)
    cb.emit(OP_CALLFUNC, FN_LS_IS_EXIST)
    cb.emit_jump(OP_IFZ, "sd_auto_next")
    _emit_write_occupied_slot("sd_auto_occ")
    cb.label("sd_auto_next")
    set_l_int(SD_SLOT, lambda: (load_l(SD_SLOT), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "sd_auto_loop")

    cb.label("sd_finish")
    clear_ref_l(SD_INFO)
    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_SAVE_FILE)
    push_dir_plus(S_SAVE_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)

    cb.label("sd_exit")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_DUMP_SAVE_SLOTS)
    func_entries.append(
        _pack_func_entry(addr_dump_save, "AutoRPG_DumpSaveSlots", AinType(AIN_VOID, -1, 0), 0, save_dump_locals, enc)
    )

    # =========================================================================
    # FN 31: AutoRPG_WriteTitleIdle() -> void
    # =========================================================================
    cb.emit(OP_FUNC, FN_WRITE_TITLE_IDLE)
    addr_title_idle = cb.pc
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_TITLE_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "tidle_done")
    tf_write_s(S_TITLE_IDLE)
    tf_write_int(lambda: load_g(G_TITLE_SEQ))
    tf_write_s(S_NL)
    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_TITLE_FILE)
    push_dir_plus(S_TITLE_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)
    cb.label("tidle_done")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_WRITE_TITLE_IDLE)
    func_entries.append(
        _pack_func_entry(addr_title_idle, "AutoRPG_WriteTitleIdle", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 32: AutoRPG_DumpTitleState() -> void
    #   TITLE_HEADER\t<seq>\t<has_cp_bonus>\nEND\n
    # =========================================================================
    cb.emit(OP_FUNC, FN_DUMP_TITLE)
    addr_dump_title = cb.pc
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_TITLE_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "tdump_done")
    tf_write_s(S_TITLE_HDR)
    tf_write_int(lambda: load_g(G_TITLE_SEQ))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_GAME_CTX, FN_GC_CP_CH1))
    tf_write_s(S_NL)
    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_TITLE_FILE)
    push_dir_plus(S_TITLE_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)
    cb.label("tdump_done")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_DUMP_TITLE)
    func_entries.append(
        _pack_func_entry(addr_dump_title, "AutoRPG_DumpTitleState", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 33: AutoRPG_OnTitleFrame() -> void
    #   Handles SceneTitle activation/export + safe OnClickMenu dispatch.
    #   Action codes in title_cmd.r10:
    #     1 -> TitleMenu::Chapter1 (0)
    #     2 -> TitleMenu::Load     (1)
    #     3 -> TitleMenu::Chapter2 (3)
    # =========================================================================
    title_frame_locals = [
        _VarSpec("cmd_text", AinType(AIN_STRING, -1, 0)),                               # 0
        _VarSpec("lines", AinType(AIN_ARRAY, -1, 1, AinType(AIN_STRING, -1, 0))),       # 1
        _VarSpec("c_seq", AinType(AIN_INT, -1, 0)),                                     # 2
        _VarSpec("c_act", AinType(AIN_INT, -1, 0)),                                     # 3
        _VarSpec("menu_id", AinType(AIN_INT, -1, 0)),                                   # 4
    ]
    TF_TEXT, TF_LINES, TF_SEQ, TF_ACT, TF_MENU = 0, 1, 2, 3, 4

    cb.emit(OP_FUNC, FN_ON_TITLE_FRAME)
    addr_title_frame = cb.pc
    load_g(G_TITLE)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "tfr_ret")

    # Guard m_sceneStack != -1
    load_g(G_TITLE)
    cb.emit(OP_PUSH, M_STITLE_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "tfr_ret")

    # If SceneTitle finished, release ref & write TITLE_IDLE
    load_g(G_TITLE)
    cb.emit(OP_PUSH, M_STITLE_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_FINISH)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFNZ, "tfr_abort")

    # If another scene (e.g. SceneLoad or SceneClearPoint) is above SceneTitle, yield & mark IDLE
    load_g(G_TITLE)
    cb.emit(OP_PUSH, M_STITLE_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_ACTIVE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFNZ, "tfr_active")
    load_g(G_TITLE_WAIT)
    cb.emit_jump(OP_IFZ, "tfr_ret")
    set_g_int(G_TITLE_WAIT, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_TITLE_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_TITLE_IDLE)
    cb.emit_jump(OP_JUMP, "tfr_ret")

    cb.label("tfr_active")
    load_g(G_TITLE_WAIT)
    cb.emit_jump(OP_IFNZ, "tfr_poll")

    # Wait 30 frames (~0.5s) on SceneTitle entry/return before publishing title_state.r10 + save_slots.r10
    set_g_int(G_TITLE_TICK, lambda: (load_g(G_TITLE_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_TITLE_TICK)
    cb.emit(OP_PUSH, 30)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "tfr_ret")
    set_g_int(G_TITLE_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_TITLE_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)
    set_g_int(G_TITLE_SEQ, lambda: (load_g(G_TITLE_SEQ), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit(OP_CALLFUNC, FN_DUMP_TITLE)
    cb.emit(OP_CALLFUNC, FN_DUMP_SAVE_SLOTS)
    set_g_int(G_TITLE_WAIT, lambda: cb.emit(OP_PUSH, 1))
    cb.emit_jump(OP_JUMP, "tfr_ret")

    # Poll title_cmd.r10 every 6 frames
    cb.label("tfr_poll")
    set_g_int(G_TITLE_TICK, lambda: (load_g(G_TITLE_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_TITLE_TICK)
    cb.emit(OP_PUSH, 6)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "tfr_ret")
    set_g_int(G_TITLE_TICK, lambda: cb.emit(OP_PUSH, 0))

    push_dir_plus(S_TITLE_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "tfr_ret")

    set_l_str(TF_TEXT, lambda: cb.emit(OP_S_PUSH, S_EMPTY))
    push_dir_plus(S_TITLE_CMD)
    load_l(TF_TEXT)
    cb.emit(OP_CALLHLL, HLL_TF_READALL[0], HLL_TF_READALL[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_TITLE_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)

    load_l(TF_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_FREE[0], HLL_ARR_FREE[1], AIN_STRING)
    load_l(TF_LINES)
    load_l(TF_TEXT)
    cb.emit(OP_A_REF)
    cb.emit(OP_S_PUSH, S_NL)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_CALLFUNC, FN_SPLIT_TOKEN)

    load_l(TF_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "tfr_ret")

    set_l_int(
        TF_SEQ,
        lambda: (load_l(TF_LINES), cb.emit(OP_PUSH, 0), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    set_l_int(
        TF_ACT,
        lambda: (load_l(TF_LINES), cb.emit(OP_PUSH, 1), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    load_l(TF_SEQ)
    load_g(G_TITLE_SEQ)
    cb.emit(OP_NOTE)
    cb.emit_jump(OP_IFNZ, "tfr_ret")

    # Map action_code -> TitleMenu enum (1->0 Chapter1, 2->1 Load, 3->3 Chapter2)
    set_l_int(TF_MENU, lambda: cb.emit(OP_PUSH, -1))
    load_l(TF_ACT)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "tfr_chk_act2")
    set_l_int(TF_MENU, lambda: cb.emit(OP_PUSH, 0))
    cb.emit_jump(OP_JUMP, "tfr_dispatch")
    cb.label("tfr_chk_act2")
    load_l(TF_ACT)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "tfr_chk_act3")
    set_l_int(TF_MENU, lambda: cb.emit(OP_PUSH, 1))
    cb.emit_jump(OP_JUMP, "tfr_dispatch")
    cb.label("tfr_chk_act3")
    load_l(TF_ACT)
    cb.emit(OP_PUSH, 3)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "tfr_ret")
    set_l_int(TF_MENU, lambda: cb.emit(OP_PUSH, 3))

    cb.label("tfr_dispatch")
    set_g_int(G_TITLE_WAIT, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_TITLE_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_TITLE_IDLE)
    load_g(G_TITLE)
    cb.emit(OP_PUSH, FN_STITLE_ONCLICK)
    load_l(TF_MENU)
    cb.emit(OP_CALLMETHOD, 1)
    cb.emit(OP_RETURN)

    cb.label("tfr_abort")
    set_g_int(G_TITLE_WAIT, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_TITLE_TICK, lambda: cb.emit(OP_PUSH, 0))
    clear_ref_g(G_TITLE)
    cb.emit(OP_CALLFUNC, FN_WRITE_TITLE_IDLE)

    cb.label("tfr_ret")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_TITLE_FRAME)
    func_entries.append(
        _pack_func_entry(addr_title_frame, "AutoRPG_OnTitleFrame", AinType(AIN_VOID, -1, 0), 0, title_frame_locals, enc)
    )

    # =========================================================================
    # FN 34: AutoRPG_WriteCpIdle() -> void
    # =========================================================================
    cb.emit(OP_FUNC, FN_WRITE_CP_IDLE)
    addr_cp_idle = cb.pc
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_CP_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "cpidle_done")
    tf_write_s(S_CP_IDLE)
    tf_write_int(lambda: load_g(G_CP_SEQ))
    tf_write_s(S_NL)
    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_CP_FILE)
    push_dir_plus(S_CP_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)
    cb.label("cpidle_done")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_WRITE_CP_IDLE)
    func_entries.append(
        _pack_func_entry(addr_cp_idle, "AutoRPG_WriteCpIdle", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 35: AutoRPG_DumpCpState() -> void
    #   CP_HEADER\t<seq>\t<avail_points>\t<start_type>
    #   CP_OPT\t<index>\t<cost>\t<is_selected>\t<is_enabled>\t<name>\t<desc>
    #   END
    # =========================================================================
    cp_dump_locals = [
        _VarSpec("i", AinType(AIN_INT, -1, 0)),                                                 # 0
        _VarSpec("n", AinType(AIN_INT, -1, 0)),                                                 # 1
        _VarSpec("avail", AinType(AIN_INT, -1, 0)),                                             # 2
        _VarSpec("is_sel", AinType(AIN_INT, -1, 0)),                                            # 3
        _VarSpec("r_arr", AinType(80, -1, 1, AinType(AIN_REF_STRUCT, ST_CP_BONUS, 0))),         # 4
        _VarSpec("r_cpb", AinType(AIN_REF_STRUCT, ST_CP_BONUS, 0)),                             # 5
    ]
    CP_I, CP_N, CP_AVAIL, CP_SEL, CP_ARR, CP_OBJ = 0, 1, 2, 3, 4, 5

    cb.emit(OP_FUNC, FN_DUMP_CP)
    addr_dump_cp = cb.pc
    load_g(G_CP)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "cpdump_exit")

    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_CP_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "cpdump_exit")

    set_l_int(CP_AVAIL, lambda: emit_method0_on_g(G_CP, FN_SCP_PT_UNUSED))
    tf_write_s(S_CP_HDR)
    tf_write_int(lambda: load_g(G_CP_SEQ))
    tf_write_s(S_TAB)
    tf_write_int(lambda: load_l(CP_AVAIL))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_CP, FN_SCP_START_TYPE))
    tf_write_s(S_NL)

    store_owned_ref_l(CP_ARR, lambda: emit_method0_on_g(G_CP_BONUS, FN_CPB_BONUS))
    set_l_int(
        CP_N,
        lambda: (load_l(CP_ARR), cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_REF_STRUCT)),
    )
    set_l_int(CP_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("cpopt_loop")
    load_l(CP_I)
    load_l(CP_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "cpopt_end")
    store_owned_ref_l(
        CP_OBJ,
        lambda: (load_l(CP_ARR), load_l(CP_I), cb.emit(OP_CALLHLL, HLL_ARR_AT[0], HLL_ARR_AT[1], AIN_REF_STRUCT)),
    )
    load_l(CP_OBJ)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "cpopt_next")
    set_l_int(CP_SEL, lambda: emit_method0_on_l(CP_OBJ, FN_CPB_IS_USE))
    tf_write_s(S_CP_OPT)
    tf_write_int(lambda: load_l(CP_I))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 1))  # Every ClearPointBonus costs 1 CP (verified in PointUnused::get)
    tf_write_s(S_TAB)
    tf_write_int(lambda: load_l(CP_SEL))
    tf_write_s(S_TAB)
    # is_enabled = (is_selected != 0 || avail > 0) ? 1 : 0
    load_l(CP_SEL)
    cb.emit_jump(OP_IFNZ, "cpopt_en1")
    load_l(CP_AVAIL)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_GT)
    cb.emit_jump(OP_IFNZ, "cpopt_en1")
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    cb.emit_jump(OP_JUMP, "cpopt_en_done")
    cb.label("cpopt_en1")
    tf_write_int(lambda: cb.emit(OP_PUSH, 1))
    cb.label("cpopt_en_done")
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(CP_OBJ, FN_CPB_NAME))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(CP_OBJ, FN_CPB_DESC))
    tf_write_s(S_NL)
    cb.label("cpopt_next")
    clear_ref_l(CP_OBJ)
    set_l_int(CP_I, lambda: (load_l(CP_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "cpopt_loop")
    cb.label("cpopt_end")
    clear_ref_l(CP_ARR)

    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_CP_FILE)
    push_dir_plus(S_CP_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)

    cb.label("cpdump_exit")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_DUMP_CP)
    func_entries.append(
        _pack_func_entry(addr_dump_cp, "AutoRPG_DumpCpState", AinType(AIN_VOID, -1, 0), 0, cp_dump_locals, enc)
    )

    # =========================================================================
    # FN 36: AutoRPG_OnCpFrame() -> void
    #   Reads cp_cmd.r10:
    #     line 0: <seq>
    #     line 1: <toggle_count>
    #     lines 2 .. 2+toggle_count-1: <index>
    #     line 2+toggle_count: <confirm_flag> (1=Close(false) start, 0=toggle only)
    # =========================================================================
    cp_frame_locals = [
        _VarSpec("cmd_text", AinType(AIN_STRING, -1, 0)),                               # 0
        _VarSpec("lines", AinType(AIN_ARRAY, -1, 1, AinType(AIN_STRING, -1, 0))),       # 1
        _VarSpec("c_seq", AinType(AIN_INT, -1, 0)),                                     # 2
        _VarSpec("t_cnt", AinType(AIN_INT, -1, 0)),                                     # 3
        _VarSpec("k", AinType(AIN_INT, -1, 0)),                                         # 4
        _VarSpec("idx", AinType(AIN_INT, -1, 0)),                                       # 5
        _VarSpec("n_btn", AinType(AIN_INT, -1, 0)),                                     # 6
        _VarSpec("confirm", AinType(AIN_INT, -1, 0)),                                   # 7
        _VarSpec("r_btn", AinType(AIN_REF_STRUCT, ST_CP_BTN, 0)),                       # 8
    ]
    CPF_TEXT, CPF_LINES, CPF_SEQ, CPF_TCNT, CPF_K = 0, 1, 2, 3, 4
    CPF_IDX, CPF_NBTN, CPF_CONF, CPF_BTN = 5, 6, 7, 8

    cb.emit(OP_FUNC, FN_ON_CP_FRAME)
    addr_cp_frame = cb.pc
    load_g(G_CP)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "cpfr_ret")

    load_g(G_CP)
    cb.emit(OP_PUSH, M_SCP_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "cpfr_ret")

    load_g(G_CP)
    cb.emit(OP_PUSH, M_SCP_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_FINISH)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFNZ, "cpfr_abort")

    load_g(G_CP)
    cb.emit(OP_PUSH, M_SCP_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_ACTIVE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFNZ, "cpfr_active")
    load_g(G_CP_WAIT)
    cb.emit_jump(OP_IFZ, "cpfr_ret")
    set_g_int(G_CP_WAIT, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_CP_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_CP_IDLE)
    cb.emit_jump(OP_JUMP, "cpfr_ret")

    cb.label("cpfr_active")
    set_l_int(
        CPF_NBTN,
        lambda: (
            load_g(G_CP),
            cb.emit(OP_PUSH, M_SCP_BUTTONS),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRUCT),
        ),
    )
    load_l(CPF_NBTN)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LTE)
    cb.emit_jump(OP_IFNZ, "cpfr_ret")

    load_g(G_CP_WAIT)
    cb.emit_jump(OP_IFNZ, "cpfr_poll")

    set_g_int(G_CP_TICK, lambda: (load_g(G_CP_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_CP_TICK)
    cb.emit(OP_PUSH, 15)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "cpfr_ret")
    set_g_int(G_CP_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_CP_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)
    set_g_int(G_CP_SEQ, lambda: (load_g(G_CP_SEQ), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit(OP_CALLFUNC, FN_DUMP_CP)
    set_g_int(G_CP_WAIT, lambda: cb.emit(OP_PUSH, 1))
    cb.emit_jump(OP_JUMP, "cpfr_ret")

    cb.label("cpfr_poll")
    set_g_int(G_CP_TICK, lambda: (load_g(G_CP_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_CP_TICK)
    cb.emit(OP_PUSH, 6)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "cpfr_ret")
    set_g_int(G_CP_TICK, lambda: cb.emit(OP_PUSH, 0))

    push_dir_plus(S_CP_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "cpfr_ret")

    set_l_str(CPF_TEXT, lambda: cb.emit(OP_S_PUSH, S_EMPTY))
    push_dir_plus(S_CP_CMD)
    load_l(CPF_TEXT)
    cb.emit(OP_CALLHLL, HLL_TF_READALL[0], HLL_TF_READALL[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_CP_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)

    load_l(CPF_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_FREE[0], HLL_ARR_FREE[1], AIN_STRING)
    load_l(CPF_LINES)
    load_l(CPF_TEXT)
    cb.emit(OP_A_REF)
    cb.emit(OP_S_PUSH, S_NL)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_CALLFUNC, FN_SPLIT_TOKEN)

    load_l(CPF_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING)
    cb.emit(OP_PUSH, 3)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "cpfr_ret")

    set_l_int(
        CPF_SEQ,
        lambda: (load_l(CPF_LINES), cb.emit(OP_PUSH, 0), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    set_l_int(
        CPF_TCNT,
        lambda: (load_l(CPF_LINES), cb.emit(OP_PUSH, 1), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    load_l(CPF_SEQ)
    load_g(G_CP_SEQ)
    cb.emit(OP_NOTE)
    cb.emit_jump(OP_IFNZ, "cpfr_ret")

    load_l(CPF_TCNT)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "cpfr_ret")
    load_l(CPF_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING)
    load_l(CPF_TCNT)
    cb.emit(OP_PUSH, 3)
    cb.emit(OP_ADD)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "cpfr_ret")

    # Apply requested toggles via native ClearPointBonusButton toggle lambda
    set_l_int(CPF_K, lambda: cb.emit(OP_PUSH, 0))
    cb.label("cpfr_tloop")
    load_l(CPF_K)
    load_l(CPF_TCNT)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "cpfr_tdone")
    set_l_int(
        CPF_IDX,
        lambda: (
            load_l(CPF_LINES),
            load_l(CPF_K),
            cb.emit(OP_PUSH, 2),
            cb.emit(OP_ADD),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1),
        ),
    )
    load_l(CPF_IDX)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "cpfr_tnext")
    load_l(CPF_IDX)
    load_l(CPF_NBTN)
    cb.emit(OP_GTE)
    cb.emit_jump(OP_IFNZ, "cpfr_tnext")

    store_owned_ref_l(
        CPF_BTN,
        lambda: (
            load_g(G_CP),
            cb.emit(OP_PUSH, M_SCP_BUTTONS),
            cb.emit(OP_REF),
            load_l(CPF_IDX),
            cb.emit(OP_CALLHLL, HLL_ARR_AT[0], HLL_ARR_AT[1], AIN_STRUCT),
        ),
    )
    load_l(CPF_BTN)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "cpfr_tnext")

    # Guard CP budget: if bonus is currently unselected and PointUnused <= 0, skip
    emit_member_on_l(CPF_BTN, M_CPBTN_BONUS)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "cpfr_tnext")
    emit_member_on_l(CPF_BTN, M_CPBTN_BONUS)
    cb.emit(OP_PUSH, FN_CPB_IS_USE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFNZ, "cpfr_do_toggle")
    emit_method0_on_g(G_CP, FN_SCP_PT_UNUSED)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LTE)
    cb.emit_jump(OP_IFNZ, "cpfr_tnext")

    cb.label("cpfr_do_toggle")
    emit_method0_on_l(CPF_BTN, FN_CP_BTN_TOGGLE)

    cb.label("cpfr_tnext")
    clear_ref_l(CPF_BTN)
    set_l_int(CPF_K, lambda: (load_l(CPF_K), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "cpfr_tloop")

    cb.label("cpfr_tdone")
    set_l_int(
        CPF_CONF,
        lambda: (
            load_l(CPF_LINES),
            load_l(CPF_TCNT),
            cb.emit(OP_PUSH, 2),
            cb.emit(OP_ADD),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1),
        ),
    )
    load_l(CPF_CONF)
    cb.emit_jump(OP_IFZ, "cpfr_redump")

    set_g_int(G_CP_WAIT, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_CP_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_CP_IDLE)
    load_g(G_CP)
    cb.emit(OP_PUSH, FN_SCP_CLOSE)
    cb.emit(OP_PUSH, 0)  # isCancel = false -> confirm & start
    cb.emit(OP_CALLMETHOD, 1)
    cb.emit(OP_RETURN)

    cb.label("cpfr_redump")
    set_g_int(G_CP_SEQ, lambda: (load_g(G_CP_SEQ), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit(OP_CALLFUNC, FN_DUMP_CP)
    cb.emit(OP_RETURN)

    cb.label("cpfr_abort")
    set_g_int(G_CP_WAIT, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_CP_TICK, lambda: cb.emit(OP_PUSH, 0))
    clear_ref_g(G_CP)
    cb.emit(OP_CALLFUNC, FN_WRITE_CP_IDLE)

    cb.label("cpfr_ret")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_CP_FRAME)
    func_entries.append(
        _pack_func_entry(addr_cp_frame, "AutoRPG_OnCpFrame", AinType(AIN_VOID, -1, 0), 0, cp_frame_locals, enc)
    )

    # =========================================================================
    # FN 37: AutoRPG_WriteDialogIdle() -> void
    # =========================================================================
    cb.emit(OP_FUNC, FN_WRITE_DLG_IDLE)
    addr_dlg_idle = cb.pc
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_DLG_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "didle_done")
    tf_write_s(S_DLG_IDLE)
    tf_write_int(lambda: load_g(G_DLG_SEQ))
    tf_write_s(S_NL)
    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_DLG_FILE)
    push_dir_plus(S_DLG_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)
    cb.label("didle_done")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_WRITE_DLG_IDLE)
    func_entries.append(
        _pack_func_entry(addr_dlg_idle, "AutoRPG_WriteDialogIdle", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 38: AutoRPG_DumpDialogState(kind: int) -> void
    #   kind: 1=adv_selection, 2=quest_adv_selection, 3=yes_no
    #   DIALOG_HEADER\t<seq>\t<kind>[\t<caption>]
    #   OPT\t<index>\t<label>
    #   END
    # =========================================================================
    dlg_dump_locals = [
        _VarSpec("kind", AinType(AIN_INT, -1, 0)),                                # 0 (arg)
        _VarSpec("i", AinType(AIN_INT, -1, 0)),                                   # 1
        _VarSpec("n", AinType(AIN_INT, -1, 0)),                                   # 2
        _VarSpec("r_sel", AinType(AIN_REF_STRUCT, ST_QM_SELECTION, 0)),           # 3
        _VarSpec("r_param", AinType(AIN_REF_STRUCT, ST_QM_PARAM, 0)),             # 4
        _VarSpec("lbl", AinType(AIN_STRING, -1, 0)),                              # 5
    ]
    DD_KIND, DD_I, DD_N, DD_SEL, DD_PARAM, DD_LBL = 0, 1, 2, 3, 4, 5

    cb.emit(OP_FUNC, FN_DUMP_DLG)
    addr_dump_dlg = cb.pc
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_DLG_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "ddump_exit")

    # kind == 1: AdvSelection
    load_l(DD_KIND)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "ddump_chk_qadv")
    tf_write_s(S_DLG_HDR)
    tf_write_int(lambda: load_g(G_DLG_SEQ))
    tf_write_s(S_TAB)
    tf_write_s(S_DLG_KIND_ADV)
    tf_write_s(S_NL)
    set_l_int(
        DD_N,
        lambda: (
            load_g(G_ADV_SEL),
            cb.emit(OP_PUSH, M_ADVSEL_SELECTION),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING),
        ),
    )
    set_l_int(DD_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("dd_adv_loop")
    load_l(DD_I)
    load_l(DD_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "ddump_finish")
    tf_write_s(S_DLG_OPT)
    tf_write_int(lambda: load_l(DD_I))
    tf_write_s(S_TAB)
    tf_write_clean(
        lambda: (
            load_g(G_ADV_SEL),
            cb.emit(OP_PUSH, M_ADVSEL_SELECTION),
            cb.emit(OP_REF),
            load_l(DD_I),
            cb.emit(OP_REF),
            cb.emit(OP_A_REF),
        )
    )
    tf_write_s(S_NL)
    set_l_int(DD_I, lambda: (load_l(DD_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "dd_adv_loop")

    # kind == 2: SceneAdvQuestSelection
    cb.label("ddump_chk_qadv")
    load_l(DD_KIND)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "ddump_chk_yesno")
    tf_write_s(S_DLG_HDR)
    tf_write_int(lambda: load_g(G_DLG_SEQ))
    tf_write_s(S_TAB)
    tf_write_s(S_DLG_KIND_QADV)
    tf_write_s(S_NL)
    set_l_int(
        DD_N,
        lambda: (
            load_g(G_ADV_QSEL),
            cb.emit(OP_PUSH, M_ADVQSEL_VIEW),
            cb.emit(OP_REF),
            cb.emit(OP_PUSH, M_QMSV_SELS),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_REF_STRUCT),
        ),
    )
    set_l_int(DD_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("dd_qadv_loop")
    load_l(DD_I)
    load_l(DD_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "ddump_finish")
    store_owned_ref_l(
        DD_SEL,
        lambda: (
            load_g(G_ADV_QSEL),
            cb.emit(OP_PUSH, M_ADVQSEL_VIEW),
            cb.emit(OP_REF),
            cb.emit(OP_PUSH, M_QMSV_SELS),
            cb.emit(OP_REF),
            load_l(DD_I),
            cb.emit(OP_CALLHLL, HLL_ARR_AT[0], HLL_ARR_AT[1], AIN_REF_STRUCT),
        ),
    )
    load_l(DD_SEL)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "dd_qadv_next")
    emit_method0_on_l(DD_SEL, FN_QMS_SELECTABLE)
    cb.emit_jump(OP_IFZ, "dd_qadv_next")

    set_l_str(DD_LBL, lambda: cb.emit(OP_S_PUSH, S_EMPTY))
    store_owned_ref_l(DD_PARAM, lambda: emit_method0_on_l(DD_SEL, FN_QMS_PARAM))
    load_l(DD_PARAM)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "dd_qadv_fallback")
    set_l_str(DD_LBL, lambda: emit_method0_on_l(DD_PARAM, FN_QMP_GET_DESC))
    cb.label("dd_qadv_fallback")
    clear_ref_l(DD_PARAM)
    load_l(DD_LBL)
    cb.emit(OP_CALLHLL, HLL_STR_EMPTY[0], HLL_STR_EMPTY[1], -1)
    cb.emit_jump(OP_IFZ, "dd_qadv_write")
    set_l_str(DD_LBL, lambda: emit_method0_on_l(DD_SEL, FN_QMS_STORY))
    cb.label("dd_qadv_write")
    tf_write_s(S_DLG_OPT)
    tf_write_int(lambda: load_l(DD_I))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: (load_l(DD_LBL), cb.emit(OP_A_REF)))
    tf_write_s(S_NL)
    cb.label("dd_qadv_next")
    clear_ref_l(DD_SEL)
    set_l_int(DD_I, lambda: (load_l(DD_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "dd_qadv_loop")

    # kind == 3: SceneYesNoDialog
    cb.label("ddump_chk_yesno")
    tf_write_s(S_DLG_HDR)
    tf_write_int(lambda: load_g(G_DLG_SEQ))
    tf_write_s(S_TAB)
    tf_write_s(S_DLG_KIND_YESNO)
    tf_write_s(S_TAB)
    tf_write_clean(lambda: (load_g(G_YESNO_CAPTION), cb.emit(OP_A_REF)))
    tf_write_s(S_NL)
    tf_write_s(S_DLG_OPT)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    tf_write_s(S_TAB)
    tf_write_s(S_YES_LABEL)
    tf_write_s(S_NL)
    tf_write_s(S_DLG_OPT)
    tf_write_int(lambda: cb.emit(OP_PUSH, 1))
    tf_write_s(S_TAB)
    tf_write_s(S_NO_LABEL)
    tf_write_s(S_NL)

    cb.label("ddump_finish")
    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_DLG_FILE)
    push_dir_plus(S_DLG_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)
    cb.label("ddump_exit")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_DUMP_DLG)
    func_entries.append(
        _pack_func_entry(addr_dump_dlg, "AutoRPG_DumpDialogState", AinType(AIN_VOID, -1, 0), 1, dlg_dump_locals, enc)
    )

    # =========================================================================
    # FN 39: AutoRPG_OnDialogFrame() -> void
    #   Monitors SceneYesNoDialog, SceneAdvQuestSelection, and g_advSelection.
    #   Exports dialog_state.r10 and dispatches validated dialog_cmd.r10 clicks.
    # =========================================================================
    dlg_frame_locals = [
        _VarSpec("cmd_text", AinType(AIN_STRING, -1, 0)),                               # 0
        _VarSpec("lines", AinType(AIN_ARRAY, -1, 1, AinType(AIN_STRING, -1, 0))),       # 1
        _VarSpec("cur_kind", AinType(AIN_INT, -1, 0)),                                  # 2
        _VarSpec("c_seq", AinType(AIN_INT, -1, 0)),                                     # 3
        _VarSpec("c_opt", AinType(AIN_INT, -1, 0)),                                     # 4
        _VarSpec("n_opts", AinType(AIN_INT, -1, 0)),                                    # 5
        _VarSpec("branch_id", AinType(AIN_INT, -1, 0)),                                 # 6
        _VarSpec("r_sel", AinType(AIN_REF_STRUCT, ST_QM_SELECTION, 0)),                 # 7
    ]
    DF_TEXT, DF_LINES, DF_KIND, DF_SEQ, DF_OPT, DF_NOPTS, DF_BR, DF_SEL = 0, 1, 2, 3, 4, 5, 6, 7

    cb.emit(OP_FUNC, FN_ON_DLG_FRAME)
    addr_dlg_frame = cb.pc
    set_l_int(DF_KIND, lambda: cb.emit(OP_PUSH, 0))

    # Release finished SceneYesNoDialog / SceneAdvQuestSelection refs eagerly
    load_g(G_YESNO)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "dfr_chk_qsel_fin")
    load_g(G_YESNO)
    cb.emit(OP_PUSH, M_YESNO_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "dfr_chk_qsel_fin")
    load_g(G_YESNO)
    cb.emit(OP_PUSH, M_YESNO_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_FINISH)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFZ, "dfr_chk_yesno_act")
    clear_ref_g(G_YESNO)
    cb.emit_jump(OP_JUMP, "dfr_chk_qsel_fin")
    cb.label("dfr_chk_yesno_act")
    load_g(G_YESNO)
    cb.emit(OP_PUSH, M_YESNO_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_ACTIVE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFZ, "dfr_chk_qsel_fin")
    set_l_int(DF_KIND, lambda: cb.emit(OP_PUSH, 3))

    cb.label("dfr_chk_qsel_fin")
    load_g(G_ADV_QSEL)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "dfr_chk_advsel")
    load_g(G_ADV_QSEL)
    cb.emit(OP_PUSH, M_ADVQSEL_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "dfr_chk_advsel")
    load_g(G_ADV_QSEL)
    cb.emit(OP_PUSH, M_ADVQSEL_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_FINISH)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFZ, "dfr_chk_qsel_act")
    clear_ref_g(G_ADV_QSEL)
    cb.emit_jump(OP_JUMP, "dfr_chk_advsel")
    cb.label("dfr_chk_qsel_act")
    load_l(DF_KIND)
    cb.emit_jump(OP_IFNZ, "dfr_chk_advsel")
    load_g(G_ADV_QSEL)
    cb.emit(OP_PUSH, M_ADVQSEL_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_ACTIVE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFZ, "dfr_chk_advsel")
    load_g(G_ADV_QSEL)
    cb.emit(OP_PUSH, M_ADVQSEL_VIEW)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, M_QMSV_SELS)
    cb.emit(OP_REF)
    cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_REF_STRUCT)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_GT)
    cb.emit_jump(OP_IFZ, "dfr_chk_advsel")
    set_l_int(DF_KIND, lambda: cb.emit(OP_PUSH, 2))

    cb.label("dfr_chk_advsel")
    load_l(DF_KIND)
    cb.emit_jump(OP_IFNZ, "dfr_state")
    load_g(G_ADV_SEL)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "dfr_state")
    load_g(G_ADV_SEL)
    cb.emit(OP_PUSH, M_ADVSEL_SELECTED)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_NOTE)
    cb.emit_jump(OP_IFNZ, "dfr_state")
    load_g(G_ADV_SEL)
    cb.emit(OP_PUSH, M_ADVSEL_BUTTON)
    cb.emit(OP_REF)
    cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRUCT)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LTE)
    cb.emit_jump(OP_IFNZ, "dfr_state")
    load_g(G_ADV_SEL)
    cb.emit(OP_PUSH, M_ADVSEL_SELECTION)
    cb.emit(OP_REF)
    cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LTE)
    cb.emit_jump(OP_IFNZ, "dfr_state")
    set_l_int(DF_KIND, lambda: cb.emit(OP_PUSH, 1))

    # State machine
    cb.label("dfr_state")
    load_l(DF_KIND)
    cb.emit_jump(OP_IFNZ, "dfr_has_kind")
    load_g(G_DLG_KIND)
    cb.emit_jump(OP_IFZ, "dfr_ret")
    set_g_int(G_DLG_KIND, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_DLG_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_DLG_IDLE)
    cb.emit_jump(OP_JUMP, "dfr_ret")

    cb.label("dfr_has_kind")
    load_l(DF_KIND)
    load_g(G_DLG_KIND)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "dfr_poll")

    # New dialog appeared: wait 12 frames (~0.2s) for fade-in before dumping
    set_g_int(G_DLG_TICK, lambda: (load_g(G_DLG_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_DLG_TICK)
    cb.emit(OP_PUSH, 12)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "dfr_ret")
    set_g_int(G_DLG_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_DLG_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)
    set_g_int(G_DLG_SEQ, lambda: (load_g(G_DLG_SEQ), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    set_g_int(G_DLG_KIND, lambda: load_l(DF_KIND))
    load_l(DF_KIND)
    cb.emit(OP_CALLFUNC, FN_DUMP_DLG)
    cb.emit_jump(OP_JUMP, "dfr_ret")

    # Poll dialog_cmd.r10 every 6 frames
    cb.label("dfr_poll")
    set_g_int(G_DLG_TICK, lambda: (load_g(G_DLG_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_DLG_TICK)
    cb.emit(OP_PUSH, 6)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "dfr_ret")
    set_g_int(G_DLG_TICK, lambda: cb.emit(OP_PUSH, 0))

    push_dir_plus(S_DLG_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "dfr_ret")

    set_l_str(DF_TEXT, lambda: cb.emit(OP_S_PUSH, S_EMPTY))
    push_dir_plus(S_DLG_CMD)
    load_l(DF_TEXT)
    cb.emit(OP_CALLHLL, HLL_TF_READALL[0], HLL_TF_READALL[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_DLG_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)

    load_l(DF_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_FREE[0], HLL_ARR_FREE[1], AIN_STRING)
    load_l(DF_LINES)
    load_l(DF_TEXT)
    cb.emit(OP_A_REF)
    cb.emit(OP_S_PUSH, S_NL)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_CALLFUNC, FN_SPLIT_TOKEN)

    load_l(DF_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "dfr_ret")

    set_l_int(
        DF_SEQ,
        lambda: (load_l(DF_LINES), cb.emit(OP_PUSH, 0), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    set_l_int(
        DF_OPT,
        lambda: (load_l(DF_LINES), cb.emit(OP_PUSH, 1), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    load_l(DF_SEQ)
    load_g(G_DLG_SEQ)
    cb.emit(OP_NOTE)
    cb.emit_jump(OP_IFNZ, "dfr_ret")
    load_l(DF_SEQ)
    load_g(G_DLG_LAST_CMD)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "dfr_ret")

    # Dispatch according to cur_kind with strict bounds checks
    load_l(DF_KIND)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "dfr_disp_qadv")
    # kind 1: AdvSelection@OnClick(option_index)
    set_l_int(
        DF_NOPTS,
        lambda: (
            load_g(G_ADV_SEL),
            cb.emit(OP_PUSH, M_ADVSEL_SELECTION),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING),
        ),
    )
    load_l(DF_OPT)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "dfr_ret")
    load_l(DF_OPT)
    load_l(DF_NOPTS)
    cb.emit(OP_GTE)
    cb.emit_jump(OP_IFNZ, "dfr_ret")
    set_g_int(G_DLG_LAST_CMD, lambda: load_l(DF_SEQ))
    set_g_int(G_DLG_KIND, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_DLG_IDLE)
    load_g(G_ADV_SEL)
    cb.emit(OP_PUSH, FN_ADVSEL_ONCLICK)
    load_l(DF_OPT)
    cb.emit(OP_CALLMETHOD, 1)
    cb.emit(OP_RETURN)

    cb.label("dfr_disp_qadv")
    load_l(DF_KIND)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "dfr_disp_yesno")
    # kind 2: SceneAdvQuestSelection@OnClick(m_selections[opt].BranchType::get())
    set_l_int(
        DF_NOPTS,
        lambda: (
            load_g(G_ADV_QSEL),
            cb.emit(OP_PUSH, M_ADVQSEL_VIEW),
            cb.emit(OP_REF),
            cb.emit(OP_PUSH, M_QMSV_SELS),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_REF_STRUCT),
        ),
    )
    load_l(DF_OPT)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "dfr_ret")
    load_l(DF_OPT)
    load_l(DF_NOPTS)
    cb.emit(OP_GTE)
    cb.emit_jump(OP_IFNZ, "dfr_ret")
    store_owned_ref_l(
        DF_SEL,
        lambda: (
            load_g(G_ADV_QSEL),
            cb.emit(OP_PUSH, M_ADVQSEL_VIEW),
            cb.emit(OP_REF),
            cb.emit(OP_PUSH, M_QMSV_SELS),
            cb.emit(OP_REF),
            load_l(DF_OPT),
            cb.emit(OP_CALLHLL, HLL_ARR_AT[0], HLL_ARR_AT[1], AIN_REF_STRUCT),
        ),
    )
    load_l(DF_SEL)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "dfr_qadv_fail")
    emit_method0_on_l(DF_SEL, FN_QMS_SELECTABLE)
    cb.emit_jump(OP_IFZ, "dfr_qadv_fail")
    set_l_int(DF_BR, lambda: emit_method0_on_l(DF_SEL, FN_QMS_BRANCH))
    clear_ref_l(DF_SEL)
    set_g_int(G_DLG_LAST_CMD, lambda: load_l(DF_SEQ))
    set_g_int(G_DLG_KIND, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_DLG_IDLE)
    load_g(G_ADV_QSEL)
    cb.emit(OP_PUSH, FN_ADV_QSEL_ONCLICK)
    load_l(DF_BR)
    cb.emit(OP_CALLMETHOD, 1)
    cb.emit(OP_RETURN)
    cb.label("dfr_qadv_fail")
    clear_ref_l(DF_SEL)
    cb.emit_jump(OP_JUMP, "dfr_ret")

    cb.label("dfr_disp_yesno")
    # kind 3: SceneYesNoDialog@OnClick(0=ButtonYes | 1=ButtonNo)
    load_l(DF_OPT)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "dfr_ret")
    load_l(DF_OPT)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_GT)
    cb.emit_jump(OP_IFNZ, "dfr_ret")
    set_g_int(G_DLG_LAST_CMD, lambda: load_l(DF_SEQ))
    set_g_int(G_DLG_KIND, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_DLG_IDLE)
    load_g(G_YESNO)
    cb.emit(OP_PUSH, FN_YESNO_ONCLICK)
    load_l(DF_OPT)
    cb.emit(OP_CALLMETHOD, 1)
    cb.emit(OP_RETURN)

    cb.label("dfr_ret")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_DLG_FRAME)
    func_entries.append(
        _pack_func_entry(addr_dlg_frame, "AutoRPG_OnDialogFrame", AinType(AIN_VOID, -1, 0), 0, dlg_frame_locals, enc)
    )

    # =========================================================================
    # FN 40 (PATCH_MARKER_FUNC): AutoRPG_OnSaveFrame() -> void
    #   Polls `.autorpg_bridge/save_cmd.r10` (3 lines: seq, op[1=save,2=load,3=refresh], slot)
    #   Consumes command file + records seq BEFORE executing so save/load can never double-fire.
    # =========================================================================
    save_frame_locals = [
        _VarSpec("cmd_text", AinType(AIN_STRING, -1, 0)),                               # 0
        _VarSpec("lines", AinType(AIN_ARRAY, -1, 1, AinType(AIN_STRING, -1, 0))),       # 1
        _VarSpec("c_seq", AinType(AIN_INT, -1, 0)),                                     # 2
        _VarSpec("c_op", AinType(AIN_INT, -1, 0)),                                      # 3
        _VarSpec("c_slot", AinType(AIN_INT, -1, 0)),                                    # 4
        _VarSpec("r_info", AinType(AIN_REF_STRUCT, ST_SAVE_OBJ_INFO, 0)),               # 5
    ]
    SF_TEXT, SF_LINES, SF_SEQ, SF_OP, SF_SLOT, SF_INFO = 0, 1, 2, 3, 4, 5

    cb.emit(OP_FUNC, FN_ON_SAVE_FRAME)
    addr_save_frame = cb.pc

    # One-time boot sentinel init so seq=0 is never mistaken for already-consumed
    load_g(G_SAVE_BOOT)
    cb.emit_jump(OP_IFNZ, "sfr_tick")
    set_g_int(G_SAVE_BOOT, lambda: cb.emit(OP_PUSH, 1))
    set_g_int(G_SAVE_LAST_CMD, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_DLG_LAST_CMD, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_SAVE_LAST_OP_SEQ, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_SAVE_LAST_OP_OK, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_SAVE_LAST_MAP_SEQ, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_STRAT_LAST_CMD, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_STRAT_SAVE_SEQ, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_FOOD_LAST_CMD, lambda: cb.emit(OP_PUSH, -1))

    cb.label("sfr_tick")
    set_g_int(G_SAVE_TICK, lambda: (load_g(G_SAVE_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_SAVE_TICK)
    cb.emit(OP_PUSH, 10)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "sfr_ret")
    set_g_int(G_SAVE_TICK, lambda: cb.emit(OP_PUSH, 0))

    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_SAVE_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "sfr_ret")

    # Read & immediately delete save_cmd.r10 before any action
    set_l_str(SF_TEXT, lambda: cb.emit(OP_S_PUSH, S_EMPTY))
    push_dir_plus(S_SAVE_CMD)
    load_l(SF_TEXT)
    cb.emit(OP_CALLHLL, HLL_TF_READALL[0], HLL_TF_READALL[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_SAVE_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)

    load_l(SF_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_FREE[0], HLL_ARR_FREE[1], AIN_STRING)
    load_l(SF_LINES)
    load_l(SF_TEXT)
    cb.emit(OP_A_REF)
    cb.emit(OP_S_PUSH, S_NL)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_CALLFUNC, FN_SPLIT_TOKEN)

    load_l(SF_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING)
    cb.emit(OP_PUSH, 3)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "sfr_ret")

    set_l_int(
        SF_SEQ,
        lambda: (load_l(SF_LINES), cb.emit(OP_PUSH, 0), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    set_l_int(
        SF_OP,
        lambda: (load_l(SF_LINES), cb.emit(OP_PUSH, 1), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    set_l_int(
        SF_SLOT,
        lambda: (load_l(SF_LINES), cb.emit(OP_PUSH, 2), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )

    # Deduplicate by seq so a command can never be replayed
    load_l(SF_SEQ)
    load_g(G_SAVE_LAST_CMD)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "sfr_ret")
    set_g_int(G_SAVE_LAST_CMD, lambda: load_l(SF_SEQ))

    # op == 3 -> refresh save_slots.r10
    load_l(SF_OP)
    cb.emit(OP_PUSH, 3)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "sfr_chk_save")
    cb.emit(OP_CALLFUNC, FN_DUMP_SAVE_SLOTS)
    cb.emit(OP_RETURN)

    # op == 1 -> save to slot (strictly requires can_save == 1 and 0 <= slot < 999)
    cb.label("sfr_chk_save")
    load_l(SF_OP)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "sfr_chk_load")
    set_g_int(G_SAVE_LAST_OP_SEQ, lambda: load_l(SF_SEQ))
    set_g_int(G_SAVE_LAST_OP_OK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_CAN_SAVE_NOW)
    cb.emit_jump(OP_IFZ, "sfr_refresh_and_ret")
    load_l(SF_SLOT)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "sfr_refresh_and_ret")
    load_l(SF_SLOT)
    cb.emit(OP_PUSH, 999)
    cb.emit(OP_GTE)
    cb.emit_jump(OP_IFNZ, "sfr_refresh_and_ret")
    store_owned_ref_l(
        SF_INFO,
        lambda: (load_l(SF_SLOT), cb.emit(OP_CALLFUNC, FN_LS_CREATE_INFO)),
    )
    load_l(SF_INFO)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "sfr_refresh_and_ret")
    # Preserve LocalSave::Save bool return value -> G_SAVE_LAST_OP_OK (1=ok, 0=fail)
    set_g_int(
        G_SAVE_LAST_OP_OK,
        lambda: (load_l(SF_INFO), cb.emit(OP_CALLFUNC, FN_LS_SAVE)),
    )
    clear_ref_l(SF_INFO)
    cb.label("sfr_refresh_and_ret")
    cb.emit(OP_CALLFUNC, FN_DUMP_SAVE_SLOTS)
    cb.emit(OP_RETURN)

    # op == 2 -> load from slot (requires slot >= 0, LocalSave::IsExist(slot) != 0, and safe load point)
    cb.label("sfr_chk_load")
    load_l(SF_OP)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "sfr_ret")
    set_g_int(G_SAVE_LAST_OP_SEQ, lambda: load_l(SF_SEQ))
    set_g_int(G_SAVE_LAST_OP_OK, lambda: cb.emit(OP_PUSH, 0))
    load_l(SF_SLOT)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "sfr_refresh_and_ret")
    load_l(SF_SLOT)
    cb.emit(OP_CALLFUNC, FN_LS_IS_EXIST)
    cb.emit_jump(OP_IFZ, "sfr_refresh_and_ret")
    # Allow ResetLoadManager::Run in SceneTitle or any safe frame
    load_g(G_TITLE)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_NOTE)
    cb.emit_jump(OP_IFNZ, "sfr_do_load")
    cb.emit(OP_CALLFUNC, FN_CAN_SAVE_NOW)
    cb.emit_jump(OP_IFNZ, "sfr_do_load")
    for g_ready in (G_WAITING, G_MAP_WAIT, G_BINFO_WAIT, G_CARD_WAIT, G_STRAT_WAIT, G_FOOD_WAIT):
        load_g(g_ready)
        cb.emit_jump(OP_IFNZ, "sfr_do_load")
    cb.emit_jump(OP_JUMP, "sfr_refresh_and_ret")

    cb.label("sfr_do_load")
    set_g_int(G_SAVE_LAST_OP_OK, lambda: cb.emit(OP_PUSH, 1))
    # Clear all global scene references & wait flags and write IDLE snapshots before system.Reset()
    for g_scene in (
        G_TITLE,
        G_BATTLE,
        G_QUESTMAP,
        G_CP,
        G_ADV,
        G_YESNO,
        G_ADV_QSEL,
        G_RESULT,
        G_GETCARD,
        G_BINFO,
        G_NEWCARD,
        G_MAPCARD,
        G_SUMMARY,
        G_QSEL,
        G_QLSEL,
        G_QBASE,
        G_QCONFIRM,
        G_TURNSTART,
        G_QRESULT,
        G_CARDRANKUP,
        G_FOOD,
        G_FOOD_CONFIRM,
    ):
        clear_ref_g(g_scene)
    for g_flag in (
        G_WAITING,
        G_TITLE_WAIT,
        G_MAP_WAIT,
        G_CP_WAIT,
        G_CARD_WAIT,
        G_BINFO_WAIT,
        G_DLG_KIND,
        G_ADV_AUTOSKIP,
        G_ADV_UNREAD_SKIP,
        G_STRAT_KIND,
        G_STRAT_WAIT,
        G_FOOD_WAIT,
        G_FOOD_ENABLED,
        G_TURNSTART_READY,
    ):
        set_g_int(g_flag, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_IDLE)
    cb.emit(OP_CALLFUNC, FN_WRITE_TITLE_IDLE)
    cb.emit(OP_CALLFUNC, FN_WRITE_MAP_IDLE)
    cb.emit(OP_CALLFUNC, FN_WRITE_CP_IDLE)
    cb.emit(OP_CALLFUNC, FN_WRITE_DLG_IDLE)
    cb.emit(OP_CALLFUNC, FN_WRITE_CARD_IDLE)
    cb.emit(OP_CALLFUNC, FN_WRITE_BINFO_IDLE)
    cb.emit(OP_CALLFUNC, FN_WRITE_STRAT_IDLE)
    cb.emit(OP_CALLFUNC, FN_WRITE_FOOD_IDLE)
    load_l(SF_SLOT)
    cb.emit(OP_CALLFUNC, FN_RESET_LOAD_RUN)
    cb.emit(OP_RETURN)

    cb.label("sfr_ret")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_SAVE_FRAME)
    func_entries.append(
        _pack_func_entry(addr_save_frame, "AutoRPG_OnSaveFrame", AinType(AIN_VOID, -1, 0), 0, save_frame_locals, enc)
    )

    # =========================================================================
    # FN 41: AutoRPG_WriteStratIdle() -> void
    #   Atomically writes `STRAT_IDLE\t<seq>\nEND\n` -> strategy_state.r10
    # =========================================================================
    cb.emit(OP_FUNC, FN_WRITE_STRAT_IDLE)
    addr_strat_idle = cb.pc
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_STRAT_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "stidle_done")
    tf_write_s(S_STRAT_IDLE)
    tf_write_int(lambda: load_g(G_STRAT_SEQ))
    tf_write_s(S_NL)
    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_STRAT_FILE)
    push_dir_plus(S_STRAT_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)
    cb.label("stidle_done")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_WRITE_STRAT_IDLE)
    func_entries.append(
        _pack_func_entry(addr_strat_idle, "AutoRPG_WriteStratIdle", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 42: AutoRPG_DumpStrategyState(kind: int) -> void
    #   kind: 1=SceneQuestSelect, 2=SceneQuestListSelect, 3=SceneQuestSelectBaseCamp
    #   STRAT_HEADER\t<seq>\t1\t<mode>\t<turn>\t<phase_id>\t<phase_name>\t<human_count>\t<human_dead>\t<human_dead_pct>\t<food_ticket>
    #   COUNTRY\t<index>\t<name>\t<war_state>\t<player_army>\t<enemy_army>\t<admiral_dead>\t<is_dead>
    #   QUEST\t<index>\t<quest_id>\t<selectable>\t<is_end_turn>\t<category>\t<name>\t<desc>
    #   END
    # =========================================================================
    strat_dump_locals = [
        _VarSpec("kind", AinType(AIN_INT, -1, 0)),                                      # 0 (arg)
        _VarSpec("i", AinType(AIN_INT, -1, 0)),                                         # 1
        _VarSpec("j", AinType(AIN_INT, -1, 0)),                                         # 2
        _VarSpec("n", AinType(AIN_INT, -1, 0)),                                         # 3
        _VarSpec("m", AinType(AIN_INT, -1, 0)),                                         # 4
        _VarSpec("phase_id", AinType(AIN_INT, -1, 0)),                                  # 5
        _VarSpec("ws", AinType(AIN_INT, -1, 0)),                                        # 6
        _VarSpec("qid_str", AinType(AIN_STRING, -1, 0)),                                # 7
        _VarSpec("desc_str", AinType(AIN_STRING, -1, 0)),                               # 8
        _VarSpec("tmp_str", AinType(AIN_STRING, -1, 0)),                                # 9
        _VarSpec("r_ctry", AinType(AIN_REF_STRUCT, ST_COUNTRY, 0)),                     # 10
        _VarSpec("r_quest", AinType(AIN_REF_STRUCT, ST_QUEST, 0)),                      # 11
        _VarSpec("r_desc", AinType(80, -1, 1, AinType(AIN_STRING, -1, 0))),             # 12
    ]
    ST_KIND, ST_I, ST_J, ST_N, ST_M = 0, 1, 2, 3, 4
    ST_PHASE, ST_WS, ST_QIDSTR, ST_DESC, ST_TMP = 5, 6, 7, 8, 9
    ST_CTRY, ST_QUEST, ST_RDESC = 10, 11, 12

    cb.emit(OP_FUNC, FN_DUMP_STRAT)
    addr_dump_strat = cb.pc
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_STRAT_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "stdump_exit")

    # Resolve phase_id safely (NULL-guarded on g_gameContext)
    set_l_int(ST_PHASE, lambda: cb.emit(OP_PUSH, 0))
    load_g(G_GAME_CTX)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_hdr_write")
    set_l_int(ST_PHASE, lambda: emit_method0_on_g(G_GAME_CTX, FN_GC_PHASE))

    cb.label("std_hdr_write")
    tf_write_s(S_STRAT_HDR)
    tf_write_int(lambda: load_g(G_STRAT_SEQ))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 1))
    tf_write_s(S_TAB)

    # Determine <mode>: preparation | mission | basecamp | quest_select
    load_l(ST_KIND)
    cb.emit(OP_PUSH, 3)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_mode_basecamp")
    # If kind == 1 and G_QSEL != -1, check m_phase (QuestListType: 0=Prep, 1=Mission, 2=Basecamp)
    load_l(ST_KIND)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "std_mode_by_phase")
    load_g(G_QSEL)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_mode_by_phase")
    load_g(G_QSEL)
    cb.emit(OP_PUSH, M_SQS_PHASE)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_mode_prep")
    load_g(G_QSEL)
    cb.emit(OP_PUSH, M_SQS_PHASE)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_mode_mission")
    load_g(G_QSEL)
    cb.emit(OP_PUSH, M_SQS_PHASE)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_mode_basecamp")

    cb.label("std_mode_by_phase")
    # GamePhase: 5=PreparationSelect, 6=Preparation, 8=MissionSelect, 9=Mission, 11=BasecampSelect, 12=Basecamp
    load_l(ST_PHASE)
    cb.emit(OP_PUSH, 5)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_mode_prep")
    load_l(ST_PHASE)
    cb.emit(OP_PUSH, 6)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_mode_prep")
    load_l(ST_PHASE)
    cb.emit(OP_PUSH, 8)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_mode_mission")
    load_l(ST_PHASE)
    cb.emit(OP_PUSH, 9)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_mode_mission")
    load_l(ST_PHASE)
    cb.emit(OP_PUSH, 11)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_mode_basecamp")
    load_l(ST_PHASE)
    cb.emit(OP_PUSH, 12)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_mode_basecamp")
    tf_write_s(S_MODE_QSEL)
    cb.emit_jump(OP_JUMP, "std_mode_done")
    cb.label("std_mode_prep")
    tf_write_s(S_MODE_PREP)
    cb.emit_jump(OP_JUMP, "std_mode_done")
    cb.label("std_mode_mission")
    tf_write_s(S_MODE_MISSION)
    cb.emit_jump(OP_JUMP, "std_mode_done")
    cb.label("std_mode_basecamp")
    tf_write_s(S_MODE_BASECAMP)
    cb.label("std_mode_done")

    # <turn>\t<phase_id>\t<phase_name>
    tf_write_s(S_TAB)
    load_g(G_GAME_CTX)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_turn_zero")
    tf_write_int(lambda: emit_method0_on_g(G_GAME_CTX, FN_GC_TURN))
    cb.emit_jump(OP_JUMP, "std_turn_done")
    cb.label("std_turn_zero")
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    cb.label("std_turn_done")
    tf_write_s(S_TAB)
    tf_write_int(lambda: load_l(ST_PHASE))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: (load_l(ST_PHASE), cb.emit(OP_CALLFUNC, FN_GAME_PHASE_STR)))

    # <human_count>\t<human_dead>\t<human_dead_pct>\t<food_ticket>
    load_g(G_COMMON_PARAM)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_pcp_zero")
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_COMMON_PARAM, FN_PCP_HUMAN_CNT))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_COMMON_PARAM, FN_PCP_HUMAN_DEAD))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_COMMON_PARAM, FN_PCP_HUMAN_DEAD_PER))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_g(G_COMMON_PARAM, FN_PCP_FOOD_TICKET))
    cb.emit_jump(OP_JUMP, "std_pcp_done")
    cb.label("std_pcp_zero")
    for _ in range(4):
        tf_write_s(S_TAB)
        tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    cb.label("std_pcp_done")
    tf_write_s(S_NL)

    # ---- COUNTRY lines (g_country: CountryCollection) ----
    load_g(G_COUNTRY)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_ctry_done")
    set_l_int(ST_N, lambda: emit_method0_on_g(G_COUNTRY, FN_CC_GET_COUNT))
    set_l_int(ST_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("std_ctry_loop")
    load_l(ST_I)
    load_l(ST_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "std_ctry_done")
    store_owned_ref_l(
        ST_CTRY,
        lambda: (load_g(G_COUNTRY), cb.emit(OP_PUSH, FN_CC_GET), load_l(ST_I), cb.emit(OP_CALLMETHOD, 1)),
    )
    load_l(ST_CTRY)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_ctry_next")
    set_l_int(ST_WS, lambda: emit_method0_on_l(ST_CTRY, FN_CTRY_WARSTATE))
    tf_write_s(S_STRAT_COUNTRY)
    tf_write_int(lambda: load_l(ST_I))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(ST_CTRY, FN_CTRY_NAME))
    tf_write_s(S_TAB)
    # Map Country@GetWarState() int (0..4) -> readable war_state string
    for ws_val, ws_str, lbl_nxt in (
        (0, S_WAR_0, "std_ws1"),
        (1, S_WAR_1, "std_ws2"),
        (2, S_WAR_2, "std_ws3"),
        (3, S_WAR_3, "std_ws4"),
        (4, S_WAR_4, "std_ws_fb"),
    ):
        load_l(ST_WS)
        cb.emit(OP_PUSH, ws_val)
        cb.emit(OP_EQUALE)
        cb.emit_jump(OP_IFZ, lbl_nxt)
        tf_write_s(ws_str)
        cb.emit_jump(OP_JUMP, "std_ws_done")
        cb.label(lbl_nxt)
    tf_write_int(lambda: load_l(ST_WS))
    cb.label("std_ws_done")
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(ST_CTRY, FN_CTRY_PARMY))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(ST_CTRY, FN_CTRY_EARMY))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(ST_CTRY, FN_CTRY_ADMIRAL_DEAD))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(ST_CTRY, FN_CTRY_IS_DEAD))
    tf_write_s(S_NL)
    cb.label("std_ctry_next")
    clear_ref_l(ST_CTRY)
    set_l_int(ST_I, lambda: (load_l(ST_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "std_ctry_loop")
    cb.label("std_ctry_done")

    # ---- QUEST lines (m_questIds of active strategy scene) ----
    set_l_int(ST_N, lambda: cb.emit(OP_PUSH, 0))
    load_l(ST_KIND)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "std_qn_chk2")
    load_g(G_QSEL)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_q_done")
    set_l_int(
        ST_N,
        lambda: (
            load_g(G_QSEL),
            cb.emit(OP_PUSH, M_SQS_QUESTIDS),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING),
        ),
    )
    cb.emit_jump(OP_JUMP, "std_q_start")

    cb.label("std_qn_chk2")
    load_l(ST_KIND)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "std_qn_chk3")
    load_g(G_QLSEL)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_q_done")
    set_l_int(
        ST_N,
        lambda: (
            load_g(G_QLSEL),
            cb.emit(OP_PUSH, M_SQLS_QUESTIDS),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING),
        ),
    )
    cb.emit_jump(OP_JUMP, "std_q_start")

    cb.label("std_qn_chk3")
    load_g(G_QBASE)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_q_done")
    set_l_int(
        ST_N,
        lambda: (
            load_g(G_QBASE),
            cb.emit(OP_PUSH, M_SQSBC_QUESTIDS),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING),
        ),
    )

    cb.label("std_q_start")
    set_l_int(ST_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("std_q_loop")
    load_l(ST_I)
    load_l(ST_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "std_q_done")

    # Read qid_str = active_scene.m_questIds[i]
    set_l_str(ST_QIDSTR, lambda: cb.emit(OP_S_PUSH, S_EMPTY))
    load_l(ST_KIND)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "std_qid_chk2")
    set_l_str(
        ST_QIDSTR,
        lambda: (
            load_g(G_QSEL),
            cb.emit(OP_PUSH, M_SQS_QUESTIDS),
            cb.emit(OP_REF),
            load_l(ST_I),
            cb.emit(OP_REF),
            cb.emit(OP_A_REF),
        ),
    )
    cb.emit_jump(OP_JUMP, "std_qid_lookup")

    cb.label("std_qid_chk2")
    load_l(ST_KIND)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "std_qid_chk3")
    set_l_str(
        ST_QIDSTR,
        lambda: (
            load_g(G_QLSEL),
            cb.emit(OP_PUSH, M_SQLS_QUESTIDS),
            cb.emit(OP_REF),
            load_l(ST_I),
            cb.emit(OP_REF),
            cb.emit(OP_A_REF),
        ),
    )
    cb.emit_jump(OP_JUMP, "std_qid_lookup")

    cb.label("std_qid_chk3")
    set_l_str(
        ST_QIDSTR,
        lambda: (
            load_g(G_QBASE),
            cb.emit(OP_PUSH, M_SQSBC_QUESTIDS),
            cb.emit(OP_REF),
            load_l(ST_I),
            cb.emit(OP_REF),
            cb.emit(OP_A_REF),
        ),
    )

    cb.label("std_qid_lookup")
    clear_ref_l(ST_QUEST)
    load_g(G_QUEST_COL)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_q_fallback")
    store_owned_ref_l(
        ST_QUEST,
        lambda: (
            load_g(G_QUEST_COL),
            cb.emit(OP_PUSH, FN_QC_FIND_STR),
            load_l(ST_QIDSTR),
            cb.emit(OP_A_REF),
            cb.emit(OP_CALLMETHOD, 1),
        ),
    )
    load_l(ST_QUEST)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_q_fallback")

    # QUEST\t<index>\t<quest_id>\t<selectable>\t<is_end_turn>\t<category>\t<name>\t<desc>\n
    tf_write_s(S_STRAT_QUEST)
    tf_write_int(lambda: load_l(ST_I))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(ST_QUEST, FN_QUEST_ID))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 1))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    tf_write_s(S_TAB)
    # Category = country name if CountryId resolves via findCountryFromId, else "其他"
    store_owned_ref_l(
        ST_CTRY,
        lambda: (
            emit_method0_on_l(ST_QUEST, FN_QUEST_COUNTRY_ID),
            cb.emit(OP_CALLFUNC, FN_FIND_COUNTRY),
        ),
    )
    load_l(ST_CTRY)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_cat_other")
    tf_write_clean(lambda: emit_method0_on_l(ST_CTRY, FN_CTRY_NAME))
    cb.emit_jump(OP_JUMP, "std_cat_done")
    cb.label("std_cat_other")
    tf_write_s(S_CAT_OTHER)
    cb.label("std_cat_done")
    clear_ref_l(ST_CTRY)
    tf_write_s(S_TAB)
    tf_write_clean(lambda: emit_method0_on_l(ST_QUEST, FN_QUEST_NAME))
    tf_write_s(S_TAB)
    # Concatenate non-empty lines from Quest@Desc::get()
    set_l_str(ST_DESC, lambda: cb.emit(OP_S_PUSH, S_EMPTY))
    store_owned_ref_l(ST_RDESC, lambda: emit_method0_on_l(ST_QUEST, FN_QUEST_DESC))
    load_l(ST_RDESC)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "std_desc_write")
    set_l_int(
        ST_M,
        lambda: (load_l(ST_RDESC), cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING)),
    )
    set_l_int(ST_J, lambda: cb.emit(OP_PUSH, 0))
    cb.label("std_desc_loop")
    load_l(ST_J)
    load_l(ST_M)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "std_desc_write")
    set_l_str(
        ST_TMP,
        lambda: (load_l(ST_RDESC), load_l(ST_J), cb.emit(OP_REF), cb.emit(OP_A_REF)),
    )
    load_l(ST_TMP)
    cb.emit(OP_CALLHLL, HLL_STR_EMPTY[0], HLL_STR_EMPTY[1], -1)
    cb.emit_jump(OP_IFNZ, "std_desc_next")
    load_l(ST_DESC)
    cb.emit(OP_CALLHLL, HLL_STR_EMPTY[0], HLL_STR_EMPTY[1], -1)
    cb.emit_jump(OP_IFNZ, "std_desc_first")
    set_l_str(
        ST_DESC,
        lambda: (
            load_l(ST_DESC),
            cb.emit(OP_A_REF),
            cb.emit(OP_S_PUSH, S_SPACE),
            cb.emit(OP_S_ADD),
            load_l(ST_TMP),
            cb.emit(OP_A_REF),
            cb.emit(OP_S_ADD),
        ),
    )
    cb.emit_jump(OP_JUMP, "std_desc_next")
    cb.label("std_desc_first")
    set_l_str(ST_DESC, lambda: (load_l(ST_TMP), cb.emit(OP_A_REF)))
    cb.label("std_desc_next")
    set_l_int(ST_J, lambda: (load_l(ST_J), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "std_desc_loop")
    cb.label("std_desc_write")
    clear_ref_l(ST_RDESC)
    tf_write_clean(lambda: (load_l(ST_DESC), cb.emit(OP_A_REF)))
    tf_write_s(S_NL)
    cb.emit_jump(OP_JUMP, "std_q_next")

    # Fallback when QuestCollection.Find returned -1
    cb.label("std_q_fallback")
    tf_write_s(S_STRAT_QUEST)
    tf_write_int(lambda: load_l(ST_I))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    tf_write_s(S_TAB)
    tf_write_s(S_CAT_OTHER)
    tf_write_s(S_TAB)
    tf_write_clean(lambda: (load_l(ST_QIDSTR), cb.emit(OP_A_REF)))
    tf_write_s(S_TAB)
    tf_write_s(S_EMPTY)
    tf_write_s(S_NL)

    cb.label("std_q_next")
    clear_ref_l(ST_QUEST)
    set_l_int(ST_I, lambda: (load_l(ST_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "std_q_loop")

    cb.label("std_q_done")
    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_STRAT_FILE)
    push_dir_plus(S_STRAT_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)

    cb.label("stdump_exit")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_DUMP_STRAT)
    func_entries.append(
        _pack_func_entry(addr_dump_strat, "AutoRPG_DumpStrategyState", AinType(AIN_VOID, -1, 0), 1, strat_dump_locals, enc)
    )

    # =========================================================================
    # FN 43: AutoRPG_OnStrategyFrame() -> void
    #   Monitors SceneQuestSelect / SceneQuestListSelect / SceneQuestSelectBaseCamp.
    #   Exports strategy_state.r10, throttles save_slots.r10 refresh on stable entry,
    #   and polls strategy_cmd.r10 (3 lines: seq, quest_index, quest_id).
    # =========================================================================
    strat_frame_locals = [
        _VarSpec("cmd_text", AinType(AIN_STRING, -1, 0)),                               # 0
        _VarSpec("lines", AinType(AIN_ARRAY, -1, 1, AinType(AIN_STRING, -1, 0))),       # 1
        _VarSpec("cur_kind", AinType(AIN_INT, -1, 0)),                                  # 2
        _VarSpec("c_seq", AinType(AIN_INT, -1, 0)),                                     # 3
        _VarSpec("c_idx", AinType(AIN_INT, -1, 0)),                                     # 4
        _VarSpec("c_qid", AinType(AIN_INT, -1, 0)),                                     # 5
        _VarSpec("n_quests", AinType(AIN_INT, -1, 0)),                                  # 6
        _VarSpec("qid_str", AinType(AIN_STRING, -1, 0)),                                # 7
        _VarSpec("r_quest", AinType(AIN_REF_STRUCT, ST_QUEST, 0)),                      # 8
    ]
    STF_TEXT, STF_LINES, STF_KIND, STF_SEQ, STF_IDX = 0, 1, 2, 3, 4
    STF_QID, STF_NQ, STF_QIDSTR, STF_QUEST = 5, 6, 7, 8

    cb.emit(OP_FUNC, FN_ON_STRAT_FRAME)
    addr_strat_frame = cb.pc

    # Ensure boot sentinels initialized even if called before AutoRPG_OnSaveFrame
    load_g(G_SAVE_BOOT)
    cb.emit_jump(OP_IFNZ, "stfr_boot_ok")
    set_g_int(G_SAVE_BOOT, lambda: cb.emit(OP_PUSH, 1))
    set_g_int(G_SAVE_LAST_CMD, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_DLG_LAST_CMD, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_SAVE_LAST_OP_SEQ, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_SAVE_LAST_OP_OK, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_SAVE_LAST_MAP_SEQ, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_STRAT_LAST_CMD, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_STRAT_SAVE_SEQ, lambda: cb.emit(OP_PUSH, -1))
    set_g_int(G_FOOD_LAST_CMD, lambda: cb.emit(OP_PUSH, -1))

    cb.label("stfr_boot_ok")
    set_l_int(STF_KIND, lambda: cb.emit(OP_PUSH, 0))
    set_l_int(STF_NQ, lambda: cb.emit(OP_PUSH, 0))

    # Release finished strategy scene refs & determine active top scene (priority: 2=List > 3=BaseCamp > 1=World)
    for g_sc, m_stk, m_qids, k_val, pfx in (
        (G_QLSEL, M_SQLS_STACK, M_SQLS_QUESTIDS, 2, "stfr_qls"),
        (G_QBASE, M_SQSBC_STACK, M_SQSBC_QUESTIDS, 3, "stfr_qbc"),
        (G_QSEL, M_SQS_STACK, M_SQS_QUESTIDS, 1, "stfr_qsl"),
    ):
        load_g(g_sc)
        cb.emit(OP_PUSH, -1)
        cb.emit(OP_EQUALE)
        cb.emit_jump(OP_IFNZ, f"{pfx}_next")
        load_g(g_sc)
        cb.emit(OP_PUSH, m_stk)
        cb.emit(OP_REF)
        cb.emit(OP_PUSH, -1)
        cb.emit(OP_EQUALE)
        cb.emit_jump(OP_IFNZ, f"{pfx}_next")
        load_g(g_sc)
        cb.emit(OP_PUSH, m_stk)
        cb.emit(OP_REF)
        cb.emit(OP_PUSH, FN_SS_IS_FINISH)
        cb.emit(OP_CALLMETHOD, 0)
        cb.emit_jump(OP_IFZ, f"{pfx}_chk_act")
        clear_ref_g(g_sc)
        cb.emit_jump(OP_JUMP, f"{pfx}_next")
        cb.label(f"{pfx}_chk_act")
        load_l(STF_KIND)
        cb.emit_jump(OP_IFNZ, f"{pfx}_next")
        load_g(g_sc)
        cb.emit(OP_PUSH, m_stk)
        cb.emit(OP_REF)
        cb.emit(OP_PUSH, FN_SS_IS_ACTIVE)
        cb.emit(OP_CALLMETHOD, 0)
        cb.emit_jump(OP_IFZ, f"{pfx}_next")
        # Fade-out / already-selected re-entrancy guards:
        #   - SceneQuestListSelect: require m_result < 0 (initialized to -1; >=0 during 450ms fade-out)
        #   - SceneQuestSelectBaseCamp: require m_selectedIndex < 0 (initialized to -1; >=0 during fade-out)
        #   - SceneQuestSelect: require m_isFadeOut == 0 (m_result defaults to 0 on ctor, so guard m_isFadeOut!)
        if k_val == 2:
            load_g(g_sc)
            cb.emit(OP_PUSH, M_SQLS_RESULT)
            cb.emit(OP_REF)
            cb.emit(OP_PUSH, 0)
            cb.emit(OP_LT)
            cb.emit_jump(OP_IFZ, f"{pfx}_next")
        elif k_val == 3:
            load_g(g_sc)
            cb.emit(OP_PUSH, M_SQSBC_SELECTED)
            cb.emit(OP_REF)
            cb.emit(OP_PUSH, 0)
            cb.emit(OP_LT)
            cb.emit_jump(OP_IFZ, f"{pfx}_next")
        else:
            load_g(g_sc)
            cb.emit(OP_PUSH, M_SQS_IS_FADEOUT)
            cb.emit(OP_REF)
            cb.emit_jump(OP_IFNZ, f"{pfx}_next")
        set_l_int(
            STF_NQ,
            lambda gs=g_sc, mq=m_qids: (
                load_g(gs),
                cb.emit(OP_PUSH, mq),
                cb.emit(OP_REF),
                cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING),
            ),
        )
        load_l(STF_NQ)
        cb.emit(OP_PUSH, 0)
        cb.emit(OP_GT)
        cb.emit_jump(OP_IFZ, f"{pfx}_next")
        set_l_int(STF_KIND, lambda kv=k_val: cb.emit(OP_PUSH, kv))
        cb.label(f"{pfx}_next")

    # State machine
    load_l(STF_KIND)
    cb.emit_jump(OP_IFNZ, "stfr_has_kind")
    load_g(G_STRAT_KIND)
    cb.emit_jump(OP_IFNZ, "stfr_go_idle")
    load_g(G_STRAT_WAIT)
    cb.emit_jump(OP_IFZ, "stfr_ret")
    cb.label("stfr_go_idle")
    set_g_int(G_STRAT_KIND, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_STRAT_WAIT, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_STRAT_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_STRAT_IDLE)
    cb.emit_jump(OP_JUMP, "stfr_ret")

    cb.label("stfr_has_kind")
    load_g(G_STRAT_WAIT)
    cb.emit_jump(OP_IFZ, "stfr_enter_wait")
    load_l(STF_KIND)
    load_g(G_STRAT_KIND)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "stfr_poll")

    # Newly active strategy scene (or switched between world/list): wait 24 frames to stabilize
    cb.label("stfr_enter_wait")
    set_g_int(G_STRAT_TICK, lambda: (load_g(G_STRAT_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_STRAT_TICK)
    cb.emit(OP_PUSH, 24)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "stfr_ret")
    set_g_int(G_STRAT_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_STRAT_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)
    set_g_int(G_STRAT_SEQ, lambda: (load_g(G_STRAT_SEQ), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    set_g_int(G_STRAT_KIND, lambda: load_l(STF_KIND))
    set_g_int(G_STRAT_WAIT, lambda: cb.emit(OP_PUSH, 1))
    load_l(STF_KIND)
    cb.emit(OP_CALLFUNC, FN_DUMP_STRAT)
    # Throttled refresh of save_slots.r10 once per strategy state entry so can_save=1 & current_turn stay fresh
    load_g(G_STRAT_SAVE_SEQ)
    load_g(G_STRAT_SEQ)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "stfr_ret")
    set_g_int(G_STRAT_SAVE_SEQ, lambda: load_g(G_STRAT_SEQ))
    cb.emit(OP_CALLFUNC, FN_DUMP_SAVE_SLOTS)
    cb.emit_jump(OP_JUMP, "stfr_ret")

    # Poll strategy_cmd.r10 every 6 frames
    cb.label("stfr_poll")
    set_g_int(G_STRAT_TICK, lambda: (load_g(G_STRAT_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_STRAT_TICK)
    cb.emit(OP_PUSH, 6)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "stfr_ret")
    set_g_int(G_STRAT_TICK, lambda: cb.emit(OP_PUSH, 0))

    push_dir_plus(S_STRAT_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "stfr_ret")

    # Read & immediately delete strategy_cmd.r10
    set_l_str(STF_TEXT, lambda: cb.emit(OP_S_PUSH, S_EMPTY))
    push_dir_plus(S_STRAT_CMD)
    load_l(STF_TEXT)
    cb.emit(OP_CALLHLL, HLL_TF_READALL[0], HLL_TF_READALL[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_STRAT_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)

    load_l(STF_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_FREE[0], HLL_ARR_FREE[1], AIN_STRING)
    load_l(STF_LINES)
    load_l(STF_TEXT)
    cb.emit(OP_A_REF)
    cb.emit(OP_S_PUSH, S_NL)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_CALLFUNC, FN_SPLIT_TOKEN)

    load_l(STF_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING)
    cb.emit(OP_PUSH, 3)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "stfr_ret")

    set_l_int(
        STF_SEQ,
        lambda: (load_l(STF_LINES), cb.emit(OP_PUSH, 0), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    set_l_int(
        STF_IDX,
        lambda: (load_l(STF_LINES), cb.emit(OP_PUSH, 1), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    set_l_int(
        STF_QID,
        lambda: (load_l(STF_LINES), cb.emit(OP_PUSH, 2), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )

    # Deduplicate monotonically via G_STRAT_LAST_CMD (initialized to -1)
    load_l(STF_SEQ)
    load_g(G_STRAT_LAST_CMD)
    cb.emit(OP_LTE)
    cb.emit_jump(OP_IFNZ, "stfr_ret")
    set_g_int(G_STRAT_LAST_CMD, lambda: load_l(STF_SEQ))

    # Strict bounds guard on quest_index
    load_l(STF_IDX)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "stfr_ret")
    load_l(STF_IDX)
    load_l(STF_NQ)
    cb.emit(OP_GTE)
    cb.emit_jump(OP_IFNZ, "stfr_ret")

    # Fetch m_questIds[c_idx] and validate selectable (+ optional quest_id match if c_qid > 0)
    set_l_str(STF_QIDSTR, lambda: cb.emit(OP_S_PUSH, S_EMPTY))
    load_l(STF_KIND)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "stfr_getq_2")
    set_l_str(
        STF_QIDSTR,
        lambda: (load_g(G_QSEL), cb.emit(OP_PUSH, M_SQS_QUESTIDS), cb.emit(OP_REF), load_l(STF_IDX), cb.emit(OP_REF), cb.emit(OP_A_REF)),
    )
    cb.emit_jump(OP_JUMP, "stfr_chk_quest")
    cb.label("stfr_getq_2")
    load_l(STF_KIND)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "stfr_getq_3")
    set_l_str(
        STF_QIDSTR,
        lambda: (load_g(G_QLSEL), cb.emit(OP_PUSH, M_SQLS_QUESTIDS), cb.emit(OP_REF), load_l(STF_IDX), cb.emit(OP_REF), cb.emit(OP_A_REF)),
    )
    cb.emit_jump(OP_JUMP, "stfr_chk_quest")
    cb.label("stfr_getq_3")
    set_l_str(
        STF_QIDSTR,
        lambda: (load_g(G_QBASE), cb.emit(OP_PUSH, M_SQSBC_QUESTIDS), cb.emit(OP_REF), load_l(STF_IDX), cb.emit(OP_REF), cb.emit(OP_A_REF)),
    )

    cb.label("stfr_chk_quest")
    load_g(G_QUEST_COL)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "stfr_dispatch")
    store_owned_ref_l(
        STF_QUEST,
        lambda: (
            load_g(G_QUEST_COL),
            cb.emit(OP_PUSH, FN_QC_FIND_STR),
            load_l(STF_QIDSTR),
            cb.emit(OP_A_REF),
            cb.emit(OP_CALLMETHOD, 1),
        ),
    )
    load_l(STF_QUEST)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "stfr_invalid_q")
    load_l(STF_QID)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_GT)
    cb.emit_jump(OP_IFZ, "stfr_q_ok")
    emit_method0_on_l(STF_QUEST, FN_QUEST_ID)
    load_l(STF_QID)
    cb.emit(OP_NOTE)
    cb.emit_jump(OP_IFNZ, "stfr_invalid_q")
    cb.label("stfr_q_ok")
    clear_ref_l(STF_QUEST)

    cb.label("stfr_dispatch")
    set_g_int(G_STRAT_WAIT, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_STRAT_KIND, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_STRAT_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_STRAT_IDLE)

    # kind == 1: SceneQuestSelect -> set m_result = c_idx and exit scene stack
    load_l(STF_KIND)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "stfr_disp_2")
    load_g(G_QSEL)
    cb.emit(OP_PUSH, M_SQS_RESULT)
    load_l(STF_IDX)
    cb.emit(OP_ASSIGN)
    cb.emit(OP_POP)
    load_g(G_QSEL)
    cb.emit(OP_PUSH, M_SQS_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_EXIT)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit(OP_RETURN)

    # kind == 2: SceneQuestListSelect -> native OnClickQuestList(c_idx)
    cb.label("stfr_disp_2")
    load_l(STF_KIND)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "stfr_disp_3")
    load_g(G_QLSEL)
    cb.emit(OP_PUSH, FN_SQLS_ONCLICK)
    load_l(STF_IDX)
    cb.emit(OP_CALLMETHOD, 1)
    cb.emit(OP_RETURN)

    # kind == 3: SceneQuestSelectBaseCamp -> native m_questList.OnClick(c_idx)
    cb.label("stfr_disp_3")
    load_g(G_QBASE)
    cb.emit(OP_PUSH, M_SQSBC_QLIST)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "stfr_ret")
    load_g(G_QBASE)
    cb.emit(OP_PUSH, M_SQSBC_QLIST)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_QLV_ONCLICK)
    load_l(STF_IDX)
    cb.emit(OP_CALLMETHOD, 1)
    cb.emit(OP_RETURN)

    cb.label("stfr_invalid_q")
    clear_ref_l(STF_QUEST)

    cb.label("stfr_ret")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_STRAT_FRAME)
    func_entries.append(
        _pack_func_entry(addr_strat_frame, "AutoRPG_OnStrategyFrame", AinType(AIN_VOID, -1, 0), 0, strat_frame_locals, enc)
    )

    # =========================================================================
    # FN 44: AutoRPG_WriteFoodIdle() -> void
    #   Atomically writes `FOOD_IDLE\t<seq>\nEND\n` -> food_state.r10
    # =========================================================================
    cb.emit(OP_FUNC, FN_WRITE_FOOD_IDLE)
    addr_food_idle = cb.pc
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_FOOD_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "fdidle_done")
    tf_write_s(S_FOOD_IDLE)
    tf_write_int(lambda: load_g(G_FOOD_SEQ))
    tf_write_s(S_NL)
    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_FOOD_FILE)
    push_dir_plus(S_FOOD_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)
    cb.label("fdidle_done")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_WRITE_FOOD_IDLE)
    func_entries.append(
        _pack_func_entry(addr_food_idle, "AutoRPG_WriteFoodIdle", AinType(AIN_VOID, -1, 0), 0, [], enc)
    )

    # =========================================================================
    # FN 45: AutoRPG_DumpFoodState() -> void
    #   FOOD_HEADER\t<seq>\t1\t<food_ticket>\t<turn>\t<can_skip>
    #   FCARD\t<index>\t<card_id>\t<name>\t<star>\t<atk>\t<hp>\t<cost>\t<selectable>
    #   END
    # =========================================================================
    food_dump_locals = [
        _VarSpec("i", AinType(AIN_INT, -1, 0)),                                         # 0
        _VarSpec("n", AinType(AIN_INT, -1, 0)),                                         # 1
        _VarSpec("ft", AinType(AIN_INT, -1, 0)),                                        # 2
        _VarSpec("cid", AinType(AIN_STRING, -1, 0)),                                    # 3
        _VarSpec("r_card", AinType(AIN_REF_STRUCT, ST_PLAYER_CARD, 0)),                 # 4
    ]
    FD_I, FD_N, FD_FT, FD_CID, FD_CARD = 0, 1, 2, 3, 4

    cb.emit(OP_FUNC, FN_DUMP_FOOD)
    addr_dump_food = cb.pc
    load_g(G_FOOD)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "fddump_exit")

    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_FOOD_TMP)
    cb.emit(OP_CALLHLL, HLL_TF_CREATE[0], HLL_TF_CREATE[1], -1)
    cb.emit_jump(OP_IFZ, "fddump_exit")

    set_l_int(FD_FT, lambda: cb.emit(OP_PUSH, 0))
    load_g(G_COMMON_PARAM)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "fdd_hdr")
    set_l_int(FD_FT, lambda: emit_method0_on_g(G_COMMON_PARAM, FN_PCP_FOOD_TICKET))

    cb.label("fdd_hdr")
    tf_write_s(S_FOOD_HDR)
    tf_write_int(lambda: load_g(G_FOOD_SEQ))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 1))
    tf_write_s(S_TAB)
    tf_write_int(lambda: load_l(FD_FT))
    tf_write_s(S_TAB)
    load_g(G_GAME_CTX)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "fdd_turn0")
    tf_write_int(lambda: emit_method0_on_g(G_GAME_CTX, FN_GC_TURN))
    cb.emit_jump(OP_JUMP, "fdd_turn_done")
    cb.label("fdd_turn0")
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    cb.label("fdd_turn_done")
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 1))  # can_skip = 1 (SceneFoodTicket always exposes FadeOut exit)
    tf_write_s(S_NL)

    set_l_int(
        FD_N,
        lambda: (
            load_g(G_FOOD),
            cb.emit(OP_PUSH, M_SFT_CARDIDS),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING),
        ),
    )
    set_l_int(FD_I, lambda: cb.emit(OP_PUSH, 0))
    cb.label("fdd_loop")
    load_l(FD_I)
    load_l(FD_N)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFZ, "fdd_done")

    set_l_str(
        FD_CID,
        lambda: (
            load_g(G_FOOD),
            cb.emit(OP_PUSH, M_SFT_CARDIDS),
            cb.emit(OP_REF),
            load_l(FD_I),
            cb.emit(OP_REF),
            cb.emit(OP_A_REF),
        ),
    )
    store_owned_ref_l(
        FD_CARD,
        lambda: (load_l(FD_CID), cb.emit(OP_A_REF), cb.emit(OP_CALLFUNC, FN_FIND_CARD_ID)),
    )
    tf_write_s(S_FOOD_CARD)
    tf_write_int(lambda: load_l(FD_I))
    tf_write_s(S_TAB)
    tf_write_clean(lambda: (load_l(FD_CID), cb.emit(OP_A_REF)))
    tf_write_s(S_TAB)

    load_l(FD_CARD)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "fdd_card_null")
    tf_write_clean(lambda: emit_method0_on_l(FD_CARD, FN_CARD_VIEW_NAME))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(FD_CARD, FN_CARD_STAR))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(FD_CARD, FN_CARD_TOTAL_ATK))
    tf_write_s(S_TAB)
    tf_write_int(lambda: emit_method0_on_l(FD_CARD, FN_CARD_TOTAL_HP))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 1))  # Verified in SceneFoodTicket@OnClickCard: cost is always 1 ticket
    tf_write_s(S_TAB)
    load_l(FD_FT)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_GT)
    cb.emit_jump(OP_IFNZ, "fdd_sel1")
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    cb.emit_jump(OP_JUMP, "fdd_card_eol")
    cb.label("fdd_sel1")
    tf_write_int(lambda: cb.emit(OP_PUSH, 1))
    cb.emit_jump(OP_JUMP, "fdd_card_eol")

    cb.label("fdd_card_null")
    tf_write_clean(lambda: (load_l(FD_CID), cb.emit(OP_A_REF)))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 1))
    tf_write_s(S_TAB)
    tf_write_int(lambda: cb.emit(OP_PUSH, 0))

    cb.label("fdd_card_eol")
    tf_write_s(S_NL)
    clear_ref_l(FD_CARD)
    set_l_int(FD_I, lambda: (load_l(FD_I), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit_jump(OP_JUMP, "fdd_loop")

    cb.label("fdd_done")
    tf_write_s(S_END)
    cb.emit(OP_CALLHLL, HLL_TF_CLOSE[0], HLL_TF_CLOSE[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_FOOD_FILE)
    push_dir_plus(S_FOOD_TMP)
    cb.emit(OP_CALLHLL, HLL_FO_COPY[0], HLL_FO_COPY[1], -1)
    cb.emit(OP_POP)

    cb.label("fddump_exit")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_DUMP_FOOD)
    func_entries.append(
        _pack_func_entry(addr_dump_food, "AutoRPG_DumpFoodState", AinType(AIN_VOID, -1, 0), 0, food_dump_locals, enc)
    )

    # =========================================================================
    # FN 46 (PATCH_MARKER_FUNC): AutoRPG_OnFoodFrame() -> void
    #   Monitors SceneFoodTicket, exports food_state.r10, and polls food_cmd.r10
    #   (3 lines: seq, op[1=pick_card, 2=finish], card_index).
    # =========================================================================
    food_frame_locals = [
        _VarSpec("cmd_text", AinType(AIN_STRING, -1, 0)),                               # 0
        _VarSpec("lines", AinType(AIN_ARRAY, -1, 1, AinType(AIN_STRING, -1, 0))),       # 1
        _VarSpec("c_seq", AinType(AIN_INT, -1, 0)),                                     # 2
        _VarSpec("c_op", AinType(AIN_INT, -1, 0)),                                      # 3
        _VarSpec("c_idx", AinType(AIN_INT, -1, 0)),                                     # 4
        _VarSpec("n_cards", AinType(AIN_INT, -1, 0)),                                   # 5
    ]
    FF_TEXT, FF_LINES, FF_SEQ, FF_OP, FF_IDX, FF_NCARDS = 0, 1, 2, 3, 4, 5

    cb.emit(OP_FUNC, FN_ON_FOOD_FRAME)
    addr_food_frame = cb.pc

    load_g(G_FOOD)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "ffr_ret")

    load_g(G_FOOD)
    cb.emit(OP_PUSH, M_SFT_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "ffr_ret")

    load_g(G_FOOD)
    cb.emit(OP_PUSH, M_SFT_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_FINISH)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFNZ, "ffr_abort")

    load_g(G_FOOD)
    cb.emit(OP_PUSH, M_SFT_STACK)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_SS_IS_ACTIVE)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit_jump(OP_IFZ, "ffr_not_ready")

    # Strict P0 guard: only interactive when FoodTicketTargetGroup is actually enabled
    # (initial fade-in finished via OnFinishFadeIn or post-animation SetEnable(1))
    load_g(G_FOOD_ENABLED)
    cb.emit_jump(OP_IFZ, "ffr_not_ready")

    set_l_int(
        FF_NCARDS,
        lambda: (
            load_g(G_FOOD),
            cb.emit(OP_PUSH, M_SFT_CARDIDS),
            cb.emit(OP_REF),
            cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING),
        ),
    )
    load_l(FF_NCARDS)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_GT)
    cb.emit_jump(OP_IFNZ, "ffr_active")

    cb.label("ffr_not_ready")
    load_g(G_FOOD_WAIT)
    cb.emit_jump(OP_IFZ, "ffr_ret")
    set_g_int(G_FOOD_WAIT, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_FOOD_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_FOOD_IDLE)
    cb.emit_jump(OP_JUMP, "ffr_ret")

    cb.label("ffr_active")

    load_g(G_FOOD_WAIT)
    cb.emit_jump(OP_IFNZ, "ffr_poll")

    set_g_int(G_FOOD_TICK, lambda: (load_g(G_FOOD_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_FOOD_TICK)
    cb.emit(OP_PUSH, 24)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "ffr_ret")
    set_g_int(G_FOOD_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_ENSURE_DIR)
    push_dir_plus(S_FOOD_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)
    set_g_int(G_FOOD_SEQ, lambda: (load_g(G_FOOD_SEQ), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    cb.emit(OP_CALLFUNC, FN_DUMP_FOOD)
    set_g_int(G_FOOD_WAIT, lambda: cb.emit(OP_PUSH, 1))
    cb.emit_jump(OP_JUMP, "ffr_ret")

    cb.label("ffr_poll")
    set_g_int(G_FOOD_TICK, lambda: (load_g(G_FOOD_TICK), cb.emit(OP_PUSH, 1), cb.emit(OP_ADD)))
    load_g(G_FOOD_TICK)
    cb.emit(OP_PUSH, 6)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "ffr_ret")
    set_g_int(G_FOOD_TICK, lambda: cb.emit(OP_PUSH, 0))

    push_dir_plus(S_FOOD_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_EXIST[0], HLL_FO_EXIST[1], -1)
    cb.emit_jump(OP_IFZ, "ffr_ret")

    set_l_str(FF_TEXT, lambda: cb.emit(OP_S_PUSH, S_EMPTY))
    push_dir_plus(S_FOOD_CMD)
    load_l(FF_TEXT)
    cb.emit(OP_CALLHLL, HLL_TF_READALL[0], HLL_TF_READALL[1], -1)
    cb.emit(OP_POP)
    push_dir_plus(S_FOOD_CMD)
    cb.emit(OP_CALLHLL, HLL_FO_DELETE[0], HLL_FO_DELETE[1], -1)
    cb.emit(OP_POP)

    load_l(FF_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_FREE[0], HLL_ARR_FREE[1], AIN_STRING)
    load_l(FF_LINES)
    load_l(FF_TEXT)
    cb.emit(OP_A_REF)
    cb.emit(OP_S_PUSH, S_NL)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_CALLFUNC, FN_SPLIT_TOKEN)

    load_l(FF_LINES)
    cb.emit(OP_CALLHLL, HLL_ARR_NUMOF[0], HLL_ARR_NUMOF[1], AIN_STRING)
    cb.emit(OP_PUSH, 3)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "ffr_ret")

    set_l_int(
        FF_SEQ,
        lambda: (load_l(FF_LINES), cb.emit(OP_PUSH, 0), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    set_l_int(
        FF_OP,
        lambda: (load_l(FF_LINES), cb.emit(OP_PUSH, 1), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )
    set_l_int(
        FF_IDX,
        lambda: (load_l(FF_LINES), cb.emit(OP_PUSH, 2), cb.emit(OP_REF), cb.emit(OP_CALLHLL, HLL_STR_INT[0], HLL_STR_INT[1], -1)),
    )

    # Deduplicate monotonically via G_FOOD_LAST_CMD (initialized to -1)
    load_l(FF_SEQ)
    load_g(G_FOOD_LAST_CMD)
    cb.emit(OP_LTE)
    cb.emit_jump(OP_IFNZ, "ffr_ret")
    set_g_int(G_FOOD_LAST_CMD, lambda: load_l(FF_SEQ))

    # op == 1 -> pick_card (requires FoodTicket > 0 and 0 <= card_index < n_cards)
    load_l(FF_OP)
    cb.emit(OP_PUSH, 1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "ffr_chk_finish")
    load_g(G_COMMON_PARAM)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "ffr_ret")
    emit_method0_on_g(G_COMMON_PARAM, FN_PCP_FOOD_TICKET)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LTE)
    cb.emit_jump(OP_IFNZ, "ffr_ret")
    load_l(FF_IDX)
    cb.emit(OP_PUSH, 0)
    cb.emit(OP_LT)
    cb.emit_jump(OP_IFNZ, "ffr_ret")
    load_l(FF_IDX)
    load_l(FF_NCARDS)
    cb.emit(OP_GTE)
    cb.emit_jump(OP_IFNZ, "ffr_ret")
    load_g(G_FOOD)
    cb.emit(OP_PUSH, M_SFT_SELECTOR)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFNZ, "ffr_ret")
    set_g_int(G_FOOD_WAIT, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_FOOD_TICK, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_FOOD_ENABLED, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_FOOD_IDLE)
    load_g(G_FOOD)
    cb.emit(OP_PUSH, M_SFT_SELECTOR)
    cb.emit(OP_REF)
    cb.emit(OP_PUSH, FN_FTTG_ONCLICK)
    load_l(FF_IDX)
    cb.emit(OP_CALLMETHOD, 1)
    cb.emit(OP_RETURN)

    # op == 2 -> finish / skip food ticket phase via native FadeOut()
    cb.label("ffr_chk_finish")
    load_l(FF_OP)
    cb.emit(OP_PUSH, 2)
    cb.emit(OP_EQUALE)
    cb.emit_jump(OP_IFZ, "ffr_ret")
    set_g_int(G_FOOD_WAIT, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_FOOD_TICK, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_FOOD_ENABLED, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_CALLFUNC, FN_WRITE_FOOD_IDLE)
    load_g(G_FOOD)
    cb.emit(OP_PUSH, FN_SFT_FADEOUT)
    cb.emit(OP_CALLMETHOD, 0)
    cb.emit(OP_RETURN)

    cb.label("ffr_abort")
    set_g_int(G_FOOD_WAIT, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_FOOD_TICK, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_FOOD_ENABLED, lambda: cb.emit(OP_PUSH, 0))
    clear_ref_g(G_FOOD)
    cb.emit(OP_CALLFUNC, FN_WRITE_FOOD_IDLE)

    cb.label("ffr_ret")
    cb.emit(OP_RETURN)
    cb.emit(OP_ENDFUNC, FN_ON_FOOD_FRAME)
    func_entries.append(
        _pack_func_entry(addr_food_frame, PATCH_MARKER_FUNC, AinType(AIN_VOID, -1, 0), 0, food_frame_locals, enc)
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

    # 17. SceneTitle@0 prologue (`CALLMETHOD 0` calling @2 at +8)
    stitle0_addr = ain.functions[FN_STITLE_CTOR].address
    expected_stitle0 = (
        struct.pack("<H", OP_PUSHSTRUCTPAGE)
        + struct.pack("<Hi", OP_PUSH, FN_STITLE_INIT2)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    if bytes(orig_code[stitle0_addr : stitle0_addr + 14]) != expected_stitle0:
        raise ValueError(f"Unexpected SceneTitle@0 prologue at 0x{stitle0_addr:x}")
    stitle0_patch_addr = stitle0_addr + 8
    tramp_stitle0 = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_TITLE, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    set_g_int(G_TITLE_WAIT, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_TITLE_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_JUMP, stitle0_addr + 14)

    # 18. SceneClearPoint@0 prologue (`CALLMETHOD 0` calling @2 at +8)
    scp0_addr = ain.functions[FN_SCP_CTOR].address
    expected_scp0 = (
        struct.pack("<H", OP_PUSHSTRUCTPAGE)
        + struct.pack("<Hi", OP_PUSH, FN_SCP_INIT2)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    if bytes(orig_code[scp0_addr : scp0_addr + 14]) != expected_scp0:
        raise ValueError(f"Unexpected SceneClearPoint@0 prologue at 0x{scp0_addr:x}")
    scp0_patch_addr = scp0_addr + 8
    tramp_scp0 = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_CP, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    set_g_int(G_CP_WAIT, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_CP_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_JUMP, scp0_addr + 14)

    # 19. SceneAdvQuestSelection@0 prologue (`CALLMETHOD 0` calling @2 at +8)
    saqs0_addr = ain.functions[FN_ADV_QSEL_CTOR].address
    expected_saqs0 = (
        struct.pack("<H", OP_PUSHSTRUCTPAGE)
        + struct.pack("<Hi", OP_PUSH, FN_ADV_QSEL_INIT2)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    if bytes(orig_code[saqs0_addr : saqs0_addr + 14]) != expected_saqs0:
        raise ValueError(f"Unexpected SceneAdvQuestSelection@0 prologue at 0x{saqs0_addr:x}")
    saqs0_patch_addr = saqs0_addr + 8
    tramp_saqs0 = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_ADV_QSEL, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    cb.emit(OP_JUMP, saqs0_addr + 14)

    # 20. SceneYesNoDialog@0 prologue (`CALLMETHOD 0` calling @2 at +8; captures local[1] caption)
    syn0_addr = ain.functions[FN_YESNO_CTOR].address
    expected_syn0 = (
        struct.pack("<H", OP_PUSHSTRUCTPAGE)
        + struct.pack("<Hi", OP_PUSH, FN_YESNO_INIT2)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    if bytes(orig_code[syn0_addr : syn0_addr + 14]) != expected_syn0:
        raise ValueError(f"Unexpected SceneYesNoDialog@0 prologue at 0x{syn0_addr:x}")
    syn0_patch_addr = syn0_addr + 8
    tramp_syn0 = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_YESNO, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    set_g_str(G_YESNO_CAPTION, lambda: (load_l(1), cb.emit(OP_A_REF)))
    cb.emit(OP_JUMP, syn0_addr + 14)

    # 21. SceneQuestSelect@0 prologue (`CALLMETHOD 0` calling @2 at +8)
    sqs0_addr = ain.functions[FN_SQS_CTOR].address
    expected_sqs0 = (
        struct.pack("<H", OP_PUSHSTRUCTPAGE)
        + struct.pack("<Hi", OP_PUSH, FN_SQS_INIT2)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    if bytes(orig_code[sqs0_addr : sqs0_addr + 14]) != expected_sqs0:
        raise ValueError(f"Unexpected SceneQuestSelect@0 prologue at 0x{sqs0_addr:x}")
    sqs0_patch_addr = sqs0_addr + 8
    tramp_sqs0 = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_QSEL, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    set_g_int(G_STRAT_WAIT, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_STRAT_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_JUMP, sqs0_addr + 14)

    # 22. SceneQuestListSelect@0 prologue (`CALLMETHOD 0` calling @2 at +8)
    sqls0_addr = ain.functions[FN_SQLS_CTOR].address
    expected_sqls0 = (
        struct.pack("<H", OP_PUSHSTRUCTPAGE)
        + struct.pack("<Hi", OP_PUSH, FN_SQLS_INIT2)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    if bytes(orig_code[sqls0_addr : sqls0_addr + 14]) != expected_sqls0:
        raise ValueError(f"Unexpected SceneQuestListSelect@0 prologue at 0x{sqls0_addr:x}")
    sqls0_patch_addr = sqls0_addr + 8
    tramp_sqls0 = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_QLSEL, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    set_g_int(G_STRAT_WAIT, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_STRAT_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_JUMP, sqls0_addr + 14)

    # 23. SceneQuestSelectBaseCamp@0 prologue (`CALLMETHOD 0` calling @2 at +8)
    sqsbc0_addr = ain.functions[FN_SQSBC_CTOR].address
    expected_sqsbc0 = (
        struct.pack("<H", OP_PUSHSTRUCTPAGE)
        + struct.pack("<Hi", OP_PUSH, FN_SQSBC_INIT2)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    if bytes(orig_code[sqsbc0_addr : sqsbc0_addr + 14]) != expected_sqsbc0:
        raise ValueError(f"Unexpected SceneQuestSelectBaseCamp@0 prologue at 0x{sqsbc0_addr:x}")
    sqsbc0_patch_addr = sqsbc0_addr + 8
    tramp_sqsbc0 = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_QBASE, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    set_g_int(G_STRAT_WAIT, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_STRAT_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_JUMP, sqsbc0_addr + 14)

    # 24. SceneQuestConfirmDialog@0 prologue (`CALLMETHOD 0` calling @2 at +8)
    sqcd0_addr = ain.functions[FN_SQCD_CTOR].address
    expected_sqcd0 = (
        struct.pack("<H", OP_PUSHSTRUCTPAGE)
        + struct.pack("<Hi", OP_PUSH, FN_SQCD_INIT2)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    if bytes(orig_code[sqcd0_addr : sqcd0_addr + 14]) != expected_sqcd0:
        raise ValueError(f"Unexpected SceneQuestConfirmDialog@0 prologue at 0x{sqcd0_addr:x}")
    sqcd0_patch_addr = sqcd0_addr + 8
    tramp_sqcd0 = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_QCONFIRM, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    set_g_int(G_QCONFIRM_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_JUMP, sqcd0_addr + 14)

    # 25. SceneTurnStart@0 prologue (`CALLMETHOD 0` calling @2 at +8)
    sts0_addr = ain.functions[FN_STS_CTOR].address
    expected_sts0 = (
        struct.pack("<H", OP_PUSHSTRUCTPAGE)
        + struct.pack("<Hi", OP_PUSH, FN_STS_INIT2)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    if bytes(orig_code[sts0_addr : sts0_addr + 14]) != expected_sts0:
        raise ValueError(f"Unexpected SceneTurnStart@0 prologue at 0x{sts0_addr:x}")
    sts0_patch_addr = sts0_addr + 8
    tramp_sts0 = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_TURNSTART, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    set_g_int(G_TURNSTART_TICK, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_TURNSTART_READY, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_JUMP, sts0_addr + 14)

    # 26. SceneQuestResult@0 prologue (`CALLMETHOD 0` calling @2 at +8)
    sqr0_addr = ain.functions[FN_SQR_CTOR].address
    expected_sqr0 = (
        struct.pack("<H", OP_PUSHSTRUCTPAGE)
        + struct.pack("<Hi", OP_PUSH, FN_SQR_INIT2)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    if bytes(orig_code[sqr0_addr : sqr0_addr + 14]) != expected_sqr0:
        raise ValueError(f"Unexpected SceneQuestResult@0 prologue at 0x{sqr0_addr:x}")
    sqr0_patch_addr = sqr0_addr + 8
    tramp_sqr0 = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_QRESULT, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    set_g_int(G_QRESULT_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_JUMP, sqr0_addr + 14)

    # 27. SceneCardRankUp@0 prologue (`CALLMETHOD 0` calling @2 at +8)
    scru0_addr = ain.functions[FN_SCRU_CTOR].address
    expected_scru0 = (
        struct.pack("<H", OP_PUSHSTRUCTPAGE)
        + struct.pack("<Hi", OP_PUSH, FN_SCRU_INIT2)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    if bytes(orig_code[scru0_addr : scru0_addr + 14]) != expected_scru0:
        raise ValueError(f"Unexpected SceneCardRankUp@0 prologue at 0x{scru0_addr:x}")
    scru0_patch_addr = scru0_addr + 8
    tramp_scru0 = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_CARDRANKUP, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    set_g_int(G_CARDRANKUP_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_JUMP, scru0_addr + 14)

    # 28. SceneFoodTicket@0 prologue (`CALLMETHOD 0` calling @2 at +8)
    sft0_addr = ain.functions[FN_SFT_CTOR].address
    expected_sft0 = (
        struct.pack("<H", OP_PUSHSTRUCTPAGE)
        + struct.pack("<Hi", OP_PUSH, FN_SFT_INIT2)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    if bytes(orig_code[sft0_addr : sft0_addr + 14]) != expected_sft0:
        raise ValueError(f"Unexpected SceneFoodTicket@0 prologue at 0x{sft0_addr:x}")
    sft0_patch_addr = sft0_addr + 8
    tramp_sft0 = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_FOOD, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    set_g_int(G_FOOD_WAIT, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_FOOD_TICK, lambda: cb.emit(OP_PUSH, 0))
    set_g_int(G_FOOD_ENABLED, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_JUMP, sft0_addr + 14)

    # 29. SceneFoodTicketConfirmDialog@0 prologue (`CALLMETHOD 0` calling @2 at +8)
    sftcd0_addr = ain.functions[FN_SFTCD_CTOR].address
    expected_sftcd0 = (
        struct.pack("<H", OP_PUSHSTRUCTPAGE)
        + struct.pack("<Hi", OP_PUSH, FN_SFTCD_INIT2)
        + struct.pack("<Hi", OP_CALLMETHOD, 0)
    )
    if bytes(orig_code[sftcd0_addr : sftcd0_addr + 14]) != expected_sftcd0:
        raise ValueError(f"Unexpected SceneFoodTicketConfirmDialog@0 prologue at 0x{sftcd0_addr:x}")
    sftcd0_patch_addr = sftcd0_addr + 8
    tramp_sftcd0 = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    store_borrowed_ref_g(G_FOOD_CONFIRM, lambda: cb.emit(OP_PUSHSTRUCTPAGE))
    set_g_int(G_FOOD_CONFIRM_TICK, lambda: cb.emit(OP_PUSH, 0))
    cb.emit(OP_JUMP, sftcd0_addr + 14)

    # 30. FoodTicketTargetGroup@SetEnable tail (`PUSH -1; ASSIGN; POP; RETURN`)
    #     Tracks native selector enabled state in g_autorpg_food_enabled (local[0] val)
    fttg_en_addr = ain.functions[FN_FTTG_SET_ENABLE].address
    fttg_en_patch = -1
    for off in range(fttg_en_addr, min(fttg_en_addr + 520, orig_code_len - 12)):
        if bytes(orig_code[off : off + 12]) == expected_tail_neg1:
            fttg_en_patch = off
            # Keep scanning to match the very last tail right before RETURN
    if fttg_en_patch == -1:
        raise ValueError(f"Could not locate FoodTicketTargetGroup@SetEnable tail near 0x{fttg_en_addr:x}")
    tramp_fttg_en = cb.pc
    cb.emit(OP_PUSH, -1)
    cb.emit(OP_ASSIGN)
    cb.emit(OP_POP)
    set_g_int(G_FOOD_ENABLED, lambda: load_l(0))
    cb.emit(OP_JUMP, fttg_en_patch + 10)  # original RETURN

    # 31. FoodTicketTargetGroup@OnFinishFadeIn tail (`CALLMETHOD 0; RETURN`)
    #     Initial SceneFoodTicket entry enables cards upon FadeInSelector completion without calling SetEnable(1)
    fttg_fin_addr = ain.functions[FN_FTTG_ON_FINISH_FADEIN].address
    expected_cm0_ret = struct.pack("<Hi", OP_CALLMETHOD, 0) + struct.pack("<H", OP_RETURN)
    fttg_fin_patch = -1
    for off in range(fttg_fin_addr, min(fttg_fin_addr + 64, orig_code_len - 8)):
        if bytes(orig_code[off : off + 8]) == expected_cm0_ret:
            fttg_fin_patch = off
    if fttg_fin_patch == -1:
        raise ValueError(f"Could not locate FoodTicketTargetGroup@OnFinishFadeIn tail near 0x{fttg_fin_addr:x}")
    tramp_fttg_fin = cb.pc
    cb.emit(OP_CALLMETHOD, 0)
    set_g_int(G_FOOD_ENABLED, lambda: cb.emit(OP_PUSH, 1))
    cb.emit(OP_JUMP, fttg_fin_patch + 6)  # original RETURN

    # 32. SceneTurnStart@OnFadeInButtonFinishEvent tail (`CALLFUNC LocalSave::AutoSave; RETURN`)
    #     Signals g_autorpg_turnstart_ready = 1 strictly AFTER turn-start auto-save completes
    sts_btn_addr = ain.functions[FN_STS_ON_FADEIN_BTN].address
    expected_sts_btn = struct.pack("<Hi", OP_CALLFUNC, FN_LS_AUTOSAVE) + struct.pack("<H", OP_RETURN)
    sts_btn_patch = -1
    for off in range(sts_btn_addr, min(sts_btn_addr + 48, orig_code_len - 8)):
        if bytes(orig_code[off : off + 8]) == expected_sts_btn:
            sts_btn_patch = off
            break
    if sts_btn_patch == -1:
        raise ValueError(
            f"Could not locate SceneTurnStart@OnFadeInButtonFinishEvent AutoSave; RETURN near 0x{sts_btn_addr:x}"
        )
    tramp_sts_btn = cb.pc
    cb.emit(OP_CALLFUNC, FN_LS_AUTOSAVE)
    set_g_int(G_TURNSTART_READY, lambda: cb.emit(OP_PUSH, 1))
    cb.emit(OP_JUMP, sts_btn_patch + 6)  # original RETURN

    # Finalize appended code & apply all 32 exact 6-byte JUMP patches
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
    struct.pack_into("<Hi", orig_code, stitle0_patch_addr, OP_JUMP, tramp_stitle0)
    struct.pack_into("<Hi", orig_code, scp0_patch_addr, OP_JUMP, tramp_scp0)
    struct.pack_into("<Hi", orig_code, saqs0_patch_addr, OP_JUMP, tramp_saqs0)
    struct.pack_into("<Hi", orig_code, syn0_patch_addr, OP_JUMP, tramp_syn0)
    struct.pack_into("<Hi", orig_code, sqs0_patch_addr, OP_JUMP, tramp_sqs0)
    struct.pack_into("<Hi", orig_code, sqls0_patch_addr, OP_JUMP, tramp_sqls0)
    struct.pack_into("<Hi", orig_code, sqsbc0_patch_addr, OP_JUMP, tramp_sqsbc0)
    struct.pack_into("<Hi", orig_code, sqcd0_patch_addr, OP_JUMP, tramp_sqcd0)
    struct.pack_into("<Hi", orig_code, sts0_patch_addr, OP_JUMP, tramp_sts0)
    struct.pack_into("<Hi", orig_code, sqr0_patch_addr, OP_JUMP, tramp_sqr0)
    struct.pack_into("<Hi", orig_code, scru0_patch_addr, OP_JUMP, tramp_scru0)
    struct.pack_into("<Hi", orig_code, sft0_patch_addr, OP_JUMP, tramp_sft0)
    struct.pack_into("<Hi", orig_code, sftcd0_patch_addr, OP_JUMP, tramp_sftcd0)
    struct.pack_into("<Hi", orig_code, fttg_en_patch, OP_JUMP, tramp_fttg_en)
    struct.pack_into("<Hi", orig_code, fttg_fin_patch, OP_JUMP, tramp_fttg_fin)
    struct.pack_into("<Hi", orig_code, sts_btn_patch, OP_JUMP, tramp_sts_btn)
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
            "SceneTitle@0": hex(stitle0_patch_addr),
            "SceneClearPoint@0": hex(scp0_patch_addr),
            "SceneAdvQuestSelection@0": hex(saqs0_patch_addr),
            "SceneYesNoDialog@0": hex(syn0_patch_addr),
            "SceneQuestSelect@0": hex(sqs0_patch_addr),
            "SceneQuestListSelect@0": hex(sqls0_patch_addr),
            "SceneQuestSelectBaseCamp@0": hex(sqsbc0_patch_addr),
            "SceneQuestConfirmDialog@0": hex(sqcd0_patch_addr),
            "SceneTurnStart@0": hex(sts0_patch_addr),
            "SceneQuestResult@0": hex(sqr0_patch_addr),
            "SceneCardRankUp@0": hex(scru0_patch_addr),
            "SceneFoodTicket@0": hex(sft0_patch_addr),
            "SceneFoodTicketConfirmDialog@0": hex(sftcd0_patch_addr),
            "FoodTicketTargetGroup@SetEnable": hex(fttg_en_patch),
            "FoodTicketTargetGroup@OnFinishFadeIn": hex(fttg_fin_patch),
            "SceneTurnStart@OnFadeInButtonFinishEvent": hex(sts_btn_patch),
        },
    }
