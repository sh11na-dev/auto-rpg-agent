"""Rance 10 adapter supporting both native AIN TSV bridge (`state.r10`/`command.r10`)
and JSON bridge (`state.json`/`command.json` via AutoRPG_R10.dll).
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from adapters.bridge.adapter import FileBridgeAdapter
from core.automation import AdapterToggleSpec, BaseWorldAutomation
from core.protocol import ActionCommand, AvailableAction, BattleState, Entity

if TYPE_CHECKING:
    from core.engine import BattleEngine

_COLOR_TAG_RE = re.compile(r"\{[0-9,\s]*\}")
_R10_LB_LEFT = r"[\u3000-\u9fff\uff00-\uffef\u2013\u2014\u2018-\u201d\u2026\u00b7\)\]\}\%>!~0-9]"
_R10_LB_RIGHT = (
    r"(?:\u3000|[ \t\u3000]*[\u4e00-\u9fff\u3001-\u303f\uff00-\uffef"
    r"\u2013\u2014\u2018-\u201d\u2026▼◆★●■【\[])"
)
_R10_LINEBREAK_RE = re.compile(
    rf"(?:(?<={_R10_LB_LEFT})|(?<=[A-Z]{{2}}))r(?={_R10_LB_RIGHT})"
)
_SKILL_ID_RE = re.compile(r"^p(\d+)_s(\d+)$")
_SWAP_ID_RE = re.compile(r"^swap_p(\d+)_(.+)$")

_ELEMENT_NAMES = {
    0: "无",
    1: "炎",
    2: "冰",
    3: "雷",
    4: "光",
    5: "暗",
    6: "特殊",
}

_ACTION_PROC_NAMES = {
    2: "物理(远)",
    3: "物理(近)",
    4: "魔法",
}


def _strip_r10_tags(text: str) -> str:
    cleaned = _COLOR_TAG_RE.sub("", text)
    cleaned = _R10_LINEBREAK_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("\u3000", " ")
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _decode_r10_bytes(raw: bytes) -> str:
    for enc in ("utf-8", "gbk", "cp932"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("gbk", errors="replace")


def parse_r10_tsv_snapshot(text: str) -> Optional[Dict[str, Any]]:
    """Parse `.autorpg_bridge/state.r10` emitted by the Rance10.ain battle hook."""
    lines = [ln.rstrip("\r") for ln in text.splitlines() if ln.strip()]
    if not lines or lines[-1] != "END":
        return None

    first = lines[0].split("\t")
    if first[0] == "IDLE":
        seq = int(first[1]) if len(first) > 1 and first[1].lstrip("-").isdigit() else 0
        in_battle = (
            int(first[2]) != 0
            if len(first) > 2 and first[2].lstrip("-").isdigit()
            else False
        )
        return {
            "seq": seq,
            "awaiting_input": False,
            "in_battle_animation": in_battle,
            "engine": "rance10_ain",
        }

    if first[0] != "HEADER" or len(first) < 8:
        return None

    def _i(val: str, default: int = 0) -> int:
        try:
            return int(val.strip())
        except (ValueError, AttributeError):
            return default

    def _f(val: str, default: float = 0.0) -> float:
        try:
            return float(val.strip())
        except (ValueError, AttributeError):
            return default

    seq = _i(first[1])
    turn = max(1, _i(first[2], 1))
    is_boss = _i(first[3]) != 0
    ap = _i(first[4])
    max_ap = _i(first[5])
    recover_ap = _i(first[6])
    combo = _i(first[7])
    enemy_grade = _i(first[8]) if len(first) > 8 else 0
    party_rank = _i(first[9]) if len(first) > 9 else 0
    item_star = _i(first[10]) if len(first) > 10 else 0
    can_party_change = (_i(first[11]) != 0) if len(first) > 11 else False
    party_change_cd = _i(first[12]) if len(first) > 12 else 0

    ally_hp, ally_max_hp = 1, 1
    ally_patk, ally_matk = 0, 0
    ally_treasure_pct = 0
    treasure_miss_streak = 0
    ally_stats: List[str] = []
    enemy_name = "敌方单位"
    enemy_type_str = ""
    enemy_hp, enemy_max_hp = 1, 1
    enemy_pdef, enemy_mdef = 0, 0
    enemy_wp_id = 0
    enemy_stats: List[str] = []
    weak_point_str = ""
    enemy_acts: List[str] = []
    ally_buffs: List[str] = []
    enemy_buffs: List[str] = []
    party_bonuses: List[str] = []
    cp_bonuses: List[str] = []
    passive_skills: List[str] = []
    actions: List[AvailableAction] = []
    recent_events: List[str] = []
    slot_info: Dict[int, Dict[str, Any]] = {}
    bench_by_id: Dict[str, Dict[str, Any]] = {}
    bench_order: List[str] = []

    for ln in lines[1:-1]:
        parts = ln.split("\t")
        tag = parts[0]
        if tag == "ALLY" and len(parts) >= 3:
            ally_hp = _i(parts[1])
            ally_max_hp = max(1, _i(parts[2], 1))
            if len(parts) >= 14:
                ally_patk = _i(parts[4])
                ally_matk = _i(parts[5])
                stat_pairs = [
                    ("ATK", _i(parts[3])),
                    ("物攻%", ally_patk),
                    ("魔攻%", ally_matk),
                    ("物防%", _i(parts[6])),
                    ("魔防%", _i(parts[7])),
                    ("回避%", _i(parts[8])),
                    ("异常耐性%", _i(parts[9])),
                    ("暴击%", _i(parts[10])),
                    ("连击%", _i(parts[11])),
                    ("自动回复%", _i(parts[12])),
                    ("命中+", _i(parts[13])),
                ]
                if len(parts) >= 15:
                    ally_treasure_pct = _i(parts[14])
                    if ally_treasure_pct:
                        stat_pairs.append(("寻宝%", ally_treasure_pct))
                if len(parts) >= 16:
                    treasure_miss_streak = _i(parts[15])
                ally_stats = [f"{k}={v}" for k, v in stat_pairs if v != 0]
        elif tag == "ENEMY" and len(parts) >= 4:
            enemy_name = _strip_r10_tags(parts[1]) or "敌方单位"
            enemy_hp = _i(parts[2])
            enemy_max_hp = max(1, _i(parts[3], 1))
            if len(parts) >= 9:
                enemy_pdef = _i(parts[5])
                enemy_mdef = _i(parts[6])
                e_pairs = [
                    ("ATK", _i(parts[4])),
                    ("物防%", enemy_pdef),
                    ("魔防%", enemy_mdef),
                    ("回避%", _i(parts[7])),
                    ("异常耐性%", _i(parts[8])),
                ]
                enemy_stats = [f"{k}={v}" for k, v in e_pairs if v != 0]
            if len(parts) >= 11:
                wp = _i(parts[9])
                show_wp = _i(parts[10]) != 0
                if wp > 0 and show_wp:
                    enemy_wp_id = wp
                    weak_point_str = f"弱点:{_ELEMENT_NAMES.get(wp, str(wp))}属性(+100%伤害)"
            if len(parts) >= 12:
                enemy_type_str = _strip_r10_tags(parts[11])
        elif tag == "ENEMY_ACT" and len(parts) >= 5:
            avail = _i(parts[1]) != 0
            sname = _strip_r10_tags(parts[3])
            sdesc = _strip_r10_tags(parts[4])
            if sname:
                status_tag = "" if avail else "[已封/失效]"
                item = f"{status_tag}{sname}" + (f"({sdesc[:48]})" if sdesc else "")
                enemy_acts.append(item)
        elif tag == "BUFF" and len(parts) >= 5:
            side = _i(parts[1])
            bname = _strip_r10_tags(parts[2])
            rounds = _i(parts[3])
            bdesc = _strip_r10_tags(parts[4])
            label = bname or bdesc[:20] or "支援效果"
            if rounds > 0:
                label = f"{label}({rounds}T)"
            if bdesc and bdesc != bname:
                label = f"{label}:{bdesc[:40]}"
            if side == 0:
                ally_buffs.append(label)
            else:
                enemy_buffs.append(label)
        elif tag == "DEBUFF" and len(parts) >= 4:
            side = _i(parts[1])
            dname = _strip_r10_tags(parts[2]) or "异常"
            rounds = _i(parts[3])
            label = f"[异常]{dname}({rounds}T)" if rounds > 0 else f"[异常]{dname}"
            if side == 0:
                ally_buffs.append(label)
            else:
                enemy_buffs.append(label)
        elif tag == "BONUS" and len(parts) >= 4:
            bname = _strip_r10_tags(parts[1])
            bval = _i(parts[2])
            bdesc = _strip_r10_tags(parts[3])
            if bname:
                party_bonuses.append(f"{bname}({bdesc or bval})")
        elif tag == "CP_BONUS" and len(parts) >= 4:
            bname = _strip_r10_tags(parts[1])
            bval = _i(parts[2])
            bdesc = _strip_r10_tags(parts[3])
            if bname:
                cp_bonuses.append(f"{bname}({bdesc or bval})")
        elif tag == "SKILL" and len(parts) >= 14:
            p_idx = _i(parts[1])
            s_idx = _i(parts[2])
            card_name = _strip_r10_tags(parts[3]) or f"编队{p_idx + 1}"
            card_atk = _i(parts[4])
            sk_id = _i(parts[5])
            sk_name = _strip_r10_tags(parts[6]) or f"技能{sk_id}"
            ap_cost = _i(parts[7])
            usable = _i(parts[8]) != 0
            sk_kind = _i(parts[9])  # 1=Action, 10=Auto, 20=Continual, 30=Status
            per_skill = _i(parts[10])
            is_special = _i(parts[11]) != 0
            is_used = _i(parts[12]) != 0
            sk_desc = _strip_r10_tags(parts[13])

            has_ext = len(parts) >= 20
            card_elem_id = _i(parts[14]) if len(parts) >= 15 else 0
            action_proc = _i(parts[15]) if len(parts) >= 16 else 0
            is_attack_flag = (_i(parts[16]) != 0) if len(parts) >= 17 else None
            atk_ratio = _f(parts[17]) if len(parts) >= 18 else 0.0
            is_enemy_type_match = (_i(parts[18]) != 0) if len(parts) >= 19 else False
            heal_pct = _i(parts[19]) if len(parts) >= 20 else 0
            skill_elem_id = _i(parts[20]) if len(parts) >= 21 else 0

            elem_ids = [e for e in (card_elem_id, skill_elem_id) if e > 0]
            # Preserve order, deduplicate
            uniq_elems = list(dict.fromkeys(elem_ids))
            elem_label = "+".join(_ELEMENT_NAMES.get(e, str(e)) for e in uniq_elems) if uniq_elems else "无"
            wp_match = (enemy_wp_id > 0) and (enemy_wp_id in uniq_elems)

            if sk_kind == 1:
                si = slot_info.setdefault(
                    p_idx,
                    {"name": card_name, "atk": card_atk, "has_usable": False, "wp_match": False},
                )
                if usable:
                    si["has_usable"] = True
                if wp_match:
                    si["wp_match"] = True
                if is_attack_flag is True:
                    cat = "magic" if action_proc == 4 else "attack"
                elif heal_pct > 0:
                    cat = "heal"
                elif is_attack_flag is False:
                    if any(k in sk_desc or k in sk_name for k in ("回复", "治疗", "治愈", "HP")):
                        cat = "heal"
                    elif any(k in sk_desc or k in sk_name for k in ("防御", "护盾", "障壁", "减伤")):
                        cat = "defend"
                    else:
                        cat = "buff"
                else:
                    cat = "buff"
                    if any(k in sk_desc or k in sk_name for k in ("攻击", "伤害", "倍", "斩", "魔法", "矢", "炮", "破", "突")):
                        cat = "attack"
                    elif any(k in sk_desc or k in sk_name for k in ("回复", "治疗", "治愈", "HP")):
                        cat = "heal"
                    elif any(k in sk_desc or k in sk_name for k in ("防御", "护盾", "障壁", "减伤")):
                        cat = "defend"

                extra_desc_parts: List[str] = []
                est_dmg: Optional[int] = None
                if is_attack_flag:
                    proc_lbl = _ACTION_PROC_NAMES.get(action_proc, "攻击")
                    extra_desc_parts.append(proc_lbl)
                    if atk_ratio > 0:
                        extra_desc_parts.append(f"倍率={atk_ratio:.2f}x")
                    extra_desc_parts.append(f"属性={elem_label}")
                    if wp_match:
                        extra_desc_parts.append("★克制弱点(+100%)")
                    if is_enemy_type_match:
                        extra_desc_parts.append("★种族特攻(+100%)")
                    # Pre-compute expected single-hit base damage using Rance 10 formula
                    if card_atk > 0 and atk_ratio > 0:
                        is_mag = action_proc == 4
                        atk_mult = max(0.1, (100 + (ally_matk if is_mag else ally_patk)) / 100.0)
                        def_mult = max(0.05, (100 - (enemy_mdef if is_mag else enemy_pdef)) / 100.0)
                        final_add = (
                            1.0
                            + (1.0 if wp_match else 0.0)
                            + (1.0 if is_enemy_type_match else 0.0)
                            + (combo * 0.10)
                        )
                        est_dmg = max(1, int(round(card_atk * atk_ratio * atk_mult * def_mult * final_add)))
                        if enemy_hp > 0 and est_dmg >= enemy_hp:
                            overkill_extra = est_dmg - enemy_hp
                            ok_pct = int(round(overkill_extra * 100.0 / max(1, enemy_max_hp)))
                            extra_desc_parts.append(f"预估单段伤≈{est_dmg}(可斩杀,超杀+{ok_pct}%)")
                        elif enemy_hp <= 0:
                            ok_pct = int(round(est_dmg * 100.0 / max(1, enemy_max_hp)))
                            extra_desc_parts.append(f"预估单段伤≈{est_dmg}(追击超杀+{ok_pct}%)")
                        else:
                            extra_desc_parts.append(f"预估单段伤≈{est_dmg}")
                elif heal_pct > 0:
                    est_heal = int(round(ally_max_hp * heal_pct / 100.0))
                    extra_desc_parts.append(f"回复={heal_pct}%最大HP(≈{est_heal})")
                elif has_ext and uniq_elems:
                    extra_desc_parts.append(f"属性={elem_label}")

                if sk_desc:
                    extra_desc_parts.append(sk_desc)
                extra_desc_parts.append(f"ATK={card_atk}")
                if per_skill and per_skill != 100:
                    extra_desc_parts.append(f"发动率{per_skill}%")
                if is_special:
                    extra_desc_parts.append("必杀/特殊")
                if is_used:
                    extra_desc_parts.append("本回合已使用")

                actions.append(
                    AvailableAction(
                        action_id=f"p{p_idx}_s{s_idx}",
                        name=f"{card_name}·{sk_name}",
                        category=cat,
                        cost={"AP": ap_cost},
                        remaining_uses=0 if is_used else None,
                        usable=usable,
                        description=" | ".join(extra_desc_parts),
                        valid_targets=[],
                        extra={
                            "party_index": p_idx,
                            "skill_index": s_idx,
                            "skill_id": sk_id,
                            "element": elem_label,
                            "atk_ratio": atk_ratio,
                            "weak_point_match": wp_match,
                            "race_effective": is_enemy_type_match,
                            "est_damage": est_dmg,
                        },
                    )
                )
            else:
                kind_label = {10: "自动", 20: "持续", 30: "被动"}.get(sk_kind, "支援")
                passive_skills.append(
                    f"{card_name}·{sk_name}[{kind_label}]" + (f":{sk_desc[:40]}" if sk_desc else "")
                )
        elif tag == "BENCH" and len(parts) >= 8:
            cid = _strip_r10_tags(parts[1])
            if cid and cid not in bench_by_id:
                bench_by_id[cid] = {
                    "card_id": cid,
                    "name": _strip_r10_tags(parts[2]) or cid,
                    "org_id": _i(parts[3]),
                    "elem_id": _i(parts[4]),
                    "element": _ELEMENT_NAMES.get(_i(parts[4]), "无"),
                    "star": _i(parts[5]),
                    "atk": _i(parts[6]),
                    "hp": _i(parts[7]),
                    "has_heal": False,
                    "skills": [],
                }
                bench_order.append(cid)
        elif tag == "BSK" and len(parts) >= 8:
            cid = _strip_r10_tags(parts[1])
            bc = bench_by_id.get(cid)
            if bc is not None and len(bc["skills"]) < 3:
                sk_n = _strip_r10_tags(parts[2])
                heal_p = _i(parts[6])
                if heal_p > 0:
                    bc["has_heal"] = True
                if sk_n:
                    bc["skills"].append(f"{sk_n}({_i(parts[3])}AP)")
        elif tag == "LOG" and len(parts) >= 2:
            line_txt = _strip_r10_tags(parts[1])
            if line_txt:
                recent_events.append(line_txt)

    # Expose top strategic Mid-Battle Leader Swaps (0 AP) when `更换领队` is ready
    if can_party_change and bench_order and slot_info:
        # Prefer swapping out a slot whose active skills were already spent (or non-weakness lowest ATK)
        best_out_slot = min(
            slot_info.keys(),
            key=lambda idx: (
                1 if slot_info[idx]["has_usable"] else 0,
                1 if slot_info[idx]["wp_match"] else 0,
                slot_info[idx]["atk"],
            ),
        )
        bench_list = [bench_by_id[cid] for cid in bench_order]
        bench_list.sort(
            key=lambda b: (
                1 if (enemy_wp_id > 0 and b["elem_id"] == enemy_wp_id) else 0,
                1 if b["has_heal"] else 0,
                b["star"],
                b["atk"],
            ),
            reverse=True,
        )
        for b in bench_list[:5]:
            wp_tag = " | ★克制敌方弱点" if (enemy_wp_id > 0 and b["elem_id"] == enemy_wp_id) else ""
            heal_tag = " | ★带治疗" if b["has_heal"] else ""
            sk_brief = ", ".join(b["skills"]) if b["skills"] else "无详情"
            actions.append(
                AvailableAction(
                    action_id=f"swap_p{best_out_slot}_{b['card_id']}",
                    name=f"战中换人(槽{best_out_slot + 1}→{b['name']})",
                    category="swap",
                    cost={"AP": 0},
                    usable=True,
                    description=(
                        f"0AP更换领队(替换{slot_info[best_out_slot]['name']}) | 属性={b['element']} ATK={b['atk']} HP={b['hp']}"
                        f"{wp_tag}{heal_tag} | 技能: {sk_brief}"
                    ),
                    valid_targets=[],
                    extra={"swap_slot": best_out_slot, "swap_card_id": b["card_id"]},
                )
            )

    # Always expose native Defence (1 AP) & End Turn
    actions.append(
        AvailableAction(
            action_id="defence",
            name="全军防御",
            category="defend",
            cost={"AP": 1},
            usable=(ap > 0),
            description="消耗 1 AP 发动防御支援状态，降低敌方本回合伤害。",
            valid_targets=[],
        )
    )
    actions.append(
        AvailableAction(
            action_id="end_turn",
            name="结束回合",
            category="end_turn",
            cost={},
            usable=True,
            description="结束我方行动并进入敌方回合（未消耗 AP 可按规则保留/下回合恢复）。",
            valid_targets=[],
        )
    )

    intent_parts = []
    if enemy_type_str:
        intent_parts.append(f"种族:{enemy_type_str}")
    if weak_point_str:
        intent_parts.append(weak_point_str)
    if enemy_acts:
        intent_parts.append("预定行动: " + " / ".join(enemy_acts))
    intent_text = " | ".join(intent_parts) if intent_parts else None

    ctx_parts = []
    if party_rank or item_star or enemy_grade:
        ctx_parts.append(f"部队等级={party_rank}, 装备星级={item_star}, 敌方阶位={enemy_grade}")
    if enemy_hp <= 0:
        cur_ok_dmg = abs(enemy_hp)
        cur_ok_pct = int(round(cur_ok_dmg * 100.0 / max(1, enemy_max_hp)))
        ctx_parts.append(
            f"★全灭追击超杀阶段：敌方已阵亡，当前累计超杀溢伤={cur_ok_dmg}({cur_ok_pct}%)，继续用剩余0费/高伤技能追击可进一步拉高宝箱掉落率！"
        )
    elif not is_boss and (ally_treasure_pct or treasure_miss_streak):
        ctx_parts.append(
            f"寻宝状态：部队寻宝+{ally_treasure_pct}%"
            + (f"，连续未掉箱={treasure_miss_streak}场（本场尽量打出高超杀提升宝箱率）" if treasure_miss_streak else "")
        )
    if ally_stats:
        ctx_parts.append("我方实战面板: " + ", ".join(ally_stats))
    if enemy_stats:
        ctx_parts.append("敌方面板: " + ", ".join(enemy_stats))
    if party_bonuses:
        ctx_parts.append("全局部队加成: " + "; ".join(party_bonuses))
    if cp_bonuses:
        ctx_parts.append("周目CP加成: " + "; ".join(cp_bonuses))
    if passive_skills:
        ctx_parts.append("我方支援/被动技能: " + "; ".join(passive_skills[:14]))
    if can_party_change:
        ctx_parts.append(
            "★战中更换领队已就绪（0AP，不消耗AP，换人后进入冷却）：若Boss战缺治疗/净化、需克制弱点或当前位技能已用完，可用 swap_p* 换上替补主力。"
        )
    elif party_change_cd > 0:
        ctx_parts.append(f"战中更换领队冷却中（剩余 {party_change_cd} 回合）")

    battle_state = BattleState(
        battle_id=f"r10_{enemy_name}",
        turn=turn,
        is_boss_battle=is_boss,
        resources={"AP": ap, "max_AP": max_ap, "AP_recover": recover_ap, "combo": combo},
        allies=[
            Entity(
                id="ally_party",
                name="兰斯军团",
                side="ally",
                hp=ally_hp,
                max_hp=ally_max_hp,
                shield=0,
                buffs=ally_buffs,
            )
        ],
        enemies=[
            Entity(
                id="enemy_0",
                name=enemy_name,
                side="enemy",
                hp=max(0, enemy_hp),
                max_hp=enemy_max_hp,
                shield=0,
                buffs=enemy_buffs,
                intent=intent_text,
                extra={
                    "grade": enemy_grade,
                    "enemy_type": enemy_type_str,
                    "weak_point_id": enemy_wp_id,
                    "raw_hp": enemy_hp,
                },
            )
        ],
        available_actions=actions,
        recent_events=recent_events[-12:],
        extra_context="\n".join(ctx_parts),
    )

    return {
        "seq": seq,
        "awaiting_input": True,
        "engine": "rance10_ain",
        "state": battle_state.model_dump(),
    }


_CARD_TYPE_MAP = {
    "::c種別ＵＲ": "UR",
    "::c種別ｍｏｄ": "MOD",
    "::c種別通用": "角色",
    "::c種別物品": "物品",
}

_CARD_STATE_MAP = {
    "OnFirst": "新卡(首次获得)",
    "Viewed": "未拥有",
    "Have": "已有(升星突破)",
    "Default": "普通",
}

_CARD_EVENT_MAP = {
    "::c参战": "触发参战事件",
    "::c裸体": "触发特殊事件",
}


def parse_r10_card_select_snapshot(text: str) -> Optional[Dict[str, Any]]:
    """Parse `.autorpg_bridge/card_select.r10` emitted by the SceneGetCard hook."""
    lines = [ln.rstrip("\r") for ln in text.splitlines() if ln.strip()]
    if not lines or lines[-1] != "END":
        return None

    first = lines[0].split("\t")
    if first[0] == "CARD_IDLE":
        seq = int(first[1]) if len(first) > 1 and first[1].lstrip("-").isdigit() else 0
        return {"seq": seq, "awaiting_card_pick": False}

    if first[0] != "CARD_HEADER" or len(first) < 6:
        return None

    def _i(val: str, default: int = 0) -> int:
        try:
            return int(val.strip())
        except (ValueError, AttributeError):
            return default

    def _f(val: str, default: float = 0.0) -> float:
        try:
            return float(val.strip())
        except (ValueError, AttributeError):
            return default

    seq = _i(first[1])
    remaining_picks = max(1, _i(first[2], 1))
    total_picks = max(1, _i(first[3], 1))
    box_type = _i(first[4])
    party_rank = _i(first[5])

    party_cards: List[Dict[str, Any]] = []
    candidates_by_idx: Dict[int, Dict[str, Any]] = {}
    candidate_order: List[int] = []

    for ln in lines[1:-1]:
        parts = ln.split("\t")
        tag = parts[0]
        if tag == "PARTY_CARD" and len(parts) >= 5:
            party_cards.append(
                {
                    "name": _strip_r10_tags(parts[1]),
                    "atk": _i(parts[2]),
                    "hp": _i(parts[3]),
                    "star": _i(parts[4]),
                }
            )
        elif tag == "CAND" and len(parts) >= 12:
            idx = _i(parts[1])
            raw_type = _strip_r10_tags(parts[3])
            raw_rare = _strip_r10_tags(parts[4]) or "Normal"
            raw_state = _strip_r10_tags(parts[5])
            raw_ev = _strip_r10_tags(parts[11])
            elem_id = _i(parts[12]) if len(parts) >= 13 else 0
            cand = {
                "index": idx,
                "name": _strip_r10_tags(parts[2]) or f"卡牌#{idx + 1}",
                "card_type": _CARD_TYPE_MAP.get(raw_type, raw_type or "角色"),
                "rare_type": raw_rare,
                "get_state": _CARD_STATE_MAP.get(raw_state, raw_state or "普通"),
                "star": _i(parts[6]),
                "count": _i(parts[7]),
                "org_id": _i(parts[8]),
                "hp": _i(parts[9]),
                "atk": _i(parts[10]),
                "element": _ELEMENT_NAMES.get(elem_id, "无"),
                "on_get_event": _CARD_EVENT_MAP.get(raw_ev, ""),
                "skills": [],
            }
            candidates_by_idx[idx] = cand
            candidate_order.append(idx)
        elif tag == "CAND_SKILL" and len(parts) >= 6:
            c_idx = _i(parts[1])
            cand = candidates_by_idx.get(c_idx)
            if cand is not None:
                sk_name = _strip_r10_tags(parts[2])
                sk_cost = _i(parts[3])
                sk_kind = _i(parts[4])
                sk_desc = _strip_r10_tags(parts[5])
                kind_lbl = {1: "主动", 10: "自动", 20: "持续", 30: "被动"}.get(sk_kind, "技能")
                if sk_name:
                    cand["skills"].append(
                        {
                            "name": sk_name,
                            "cost_ap": sk_cost,
                            "kind": kind_lbl,
                            "desc": sk_desc,
                        }
                    )

    candidates = [candidates_by_idx[i] for i in candidate_order if i in candidates_by_idx]
    if not candidates:
        return None

    return {
        "seq": seq,
        "awaiting_card_pick": True,
        "remaining_picks": remaining_picks,
        "total_picks": total_picks,
        "box_type": box_type,
        "party_rank": party_rank,
        "party_cards": party_cards,
        "candidates": candidates,
    }


def parse_r10_battle_result_snapshot(text: str) -> Optional[Dict[str, Any]]:
    """Parse `.autorpg_bridge/result.r10` emitted by SceneBattleResult."""
    lines = [ln.rstrip("\r") for ln in text.splitlines() if ln.strip()]
    if not lines or lines[-1] != "END":
        return None
    parts = lines[0].split("\t")
    if parts[0] != "RESULT" or len(parts) < 10:
        return None

    def _i(val: str, default: int = 0) -> int:
        try:
            return int(val.strip())
        except (ValueError, AttributeError):
            return default

    enemy_hp = _i(parts[5])
    enemy_max_hp = max(1, _i(parts[6], 1))
    overkill_dmg = max(0, -enemy_hp)
    overkill_pct = int(round(overkill_dmg * 100.0 / enemy_max_hp))
    return {
        "seq": _i(parts[1]),
        "enemy_name": _strip_r10_tags(parts[2]) or "敌方单位",
        "is_boss": _i(parts[3]) != 0,
        "enemy_grade": _i(parts[4]),
        "overkill_dmg": overkill_dmg,
        "enemy_max_hp": enemy_max_hp,
        "overkill_pct": overkill_pct,
        "treasure_pct": _i(parts[7]),
        "got_treasure": _i(parts[8]) != 0,
        "total_exp": _i(parts[9]),
    }


def parse_r10_map_state_snapshot(text: str) -> Optional[Dict[str, Any]]:
    """Parse `.autorpg_bridge/map_state.r10` emitted by SceneQuestMap hooks."""
    lines = [ln.rstrip("\r") for ln in text.splitlines() if ln.strip()]
    if not lines or lines[-1] != "END":
        return None
    first = lines[0].split("\t")
    if first[0] == "MAP_IDLE":
        seq = int(first[1]) if len(first) > 1 and first[1].lstrip("-").isdigit() else 0
        return {"seq": seq, "awaiting_route": False}
    if first[0] != "MAP_HEADER" or len(first) < 5:
        return None

    def _i(val: str, default: int = 0) -> int:
        try:
            return int(val.strip())
        except (ValueError, AttributeError):
            return default

    seq = _i(first[1])
    quest_name = _strip_r10_tags(first[2])
    place_name = _strip_r10_tags(first[3])
    is_party_enable = _i(first[4]) != 0
    party_hp = _i(first[5]) if len(first) >= 6 else 0
    party_max_hp = _i(first[6]) if len(first) >= 7 else 0
    selections: List[Dict[str, Any]] = []
    for ln in lines[1:-1]:
        parts = ln.split("\t")
        if parts[0] == "SEL" and len(parts) >= 8:
            is_sel = _i(parts[4]) != 0
            story = _strip_r10_tags(parts[6])
            desc = _strip_r10_tags(parts[7])
            next_node = _strip_r10_tags(parts[5])
            next_node_type = _strip_r10_tags(parts[8]) if len(parts) >= 9 else ""
            label = desc or story or next_node or f"路线#{_i(parts[1]) + 1}"
            selections.append(
                {
                    "index": _i(parts[1]),
                    "branch_type": _i(parts[2]),
                    "selection_type": _i(parts[3]),
                    "is_selectable": is_sel,
                    "next_node": next_node,
                    "next_node_type": next_node_type,
                    "story": story,
                    "desc": desc,
                    "label": label,
                }
            )
    selectable = [s for s in selections if s["is_selectable"]]
    return {
        "seq": seq,
        "awaiting_route": bool(selectable),
        "quest_name": quest_name,
        "place_name": place_name,
        "is_party_enable": is_party_enable,
        "party_hp": party_hp,
        "party_max_hp": party_max_hp,
        "selections": selections,
        "selectable": selectable,
    }


def parse_r10_party_state_snapshot(text: str) -> Optional[Dict[str, Any]]:
    """Parse `.autorpg_bridge/party_state.r10` (PartyBonus, current slots, deployable card pool)."""
    lines = [ln.rstrip("\r") for ln in text.splitlines() if ln.strip()]
    if not lines or lines[-1] != "END":
        return None
    first = lines[0].split("\t")
    if first[0] != "PARTY_HEADER" or len(first) < 6:
        return None

    def _i(val: str, default: int = 0) -> int:
        try:
            return int(val.strip())
        except (ValueError, AttributeError):
            return default

    seq = _i(first[1])
    avail_slots = _i(first[2])
    bonus_total_pts = _i(first[3])
    bonus_avail_pts = _i(first[4])
    party_rank = _i(first[5])

    adv_elems: List[str] = []
    bonuses: List[Dict[str, Any]] = []
    slots: List[Dict[str, Any]] = []
    pool_by_id: Dict[str, Dict[str, Any]] = {}
    pool_order: List[str] = []

    for ln in lines[1:-1]:
        parts = ln.split("\t")
        tag = parts[0]
        if tag == "ADV_ELEM" and len(parts) >= 2:
            eid = _i(parts[1])
            if eid > 0:
                ename = _ELEMENT_NAMES.get(eid, str(eid))
                if ename not in adv_elems:
                    adv_elems.append(ename)
        elif tag == "PB" and len(parts) >= 8:
            bonuses.append(
                {
                    "index": _i(parts[1]),
                    "name": _strip_r10_tags(parts[2]),
                    "value": _i(parts[3]),
                    "is_use": _i(parts[4]) != 0,
                    "is_fixed": _i(parts[5]) != 0,
                    "is_enable": _i(parts[6]) != 0,
                    "desc": _strip_r10_tags(parts[7]),
                }
            )
        elif tag == "SLOT" and len(parts) >= 9:
            slots.append(
                {
                    "slot_index": _i(parts[1]),
                    "card_id": _strip_r10_tags(parts[2]),
                    "name": _strip_r10_tags(parts[3]),
                    "org_id": _i(parts[4]),
                    "element": _ELEMENT_NAMES.get(_i(parts[5]), "无"),
                    "star": _i(parts[6]),
                    "atk": _i(parts[7]),
                    "hp": _i(parts[8]),
                }
            )
        elif tag == "POOL" and len(parts) >= 8:
            cid = _strip_r10_tags(parts[1])
            if not cid or cid in pool_by_id:
                continue
            card = {
                "card_id": cid,
                "name": _strip_r10_tags(parts[2]),
                "org_id": _i(parts[3]),
                "element": _ELEMENT_NAMES.get(_i(parts[4]), "无"),
                "star": _i(parts[5]),
                "atk": _i(parts[6]),
                "hp": _i(parts[7]),
                "skills": [],
            }
            pool_by_id[cid] = card
            pool_order.append(cid)
        elif tag == "PSK" and len(parts) >= 8:
            cid = _strip_r10_tags(parts[1])
            card = pool_by_id.get(cid)
            if card is not None and len(card["skills"]) < 4:
                sk_name = _strip_r10_tags(parts[2])
                if sk_name:
                    card["skills"].append(
                        {
                            "name": sk_name,
                            "cost_ap": _i(parts[3]),
                            "kind": {1: "主动", 10: "自动", 20: "持续", 30: "被动"}.get(_i(parts[4]), "技能"),
                            "is_attack": _i(parts[5]) != 0,
                            "heal_pct": _i(parts[6]),
                            "desc": _strip_r10_tags(parts[7])[:36],
                        }
                    )

    return {
        "seq": seq,
        "avail_slots": avail_slots,
        "bonus_total_pts": bonus_total_pts,
        "bonus_avail_pts": bonus_avail_pts,
        "party_rank": party_rank,
        "advantage_elements": adv_elems,
        "bonuses": bonuses,
        "slots": slots,
        "pool": [pool_by_id[cid] for cid in pool_order],
    }


def parse_r10_battle_info_snapshot(text: str) -> Optional[Dict[str, Any]]:
    """Parse `.autorpg_bridge/binfo_state.r10` emitted by SceneBattleInformation."""
    lines = [ln.rstrip("\r") for ln in text.splitlines() if ln.strip()]
    if not lines or lines[-1] != "END":
        return None
    first = lines[0].split("\t")
    if first[0] == "BINFO_IDLE":
        seq = int(first[1]) if len(first) > 1 and first[1].lstrip("-").isdigit() else 0
        return {"seq": seq, "awaiting_start": False}
    if first[0] != "BINFO_HEADER" or len(first) < 12:
        return None

    def _i(val: str, default: int = 0) -> int:
        try:
            return int(val.strip())
        except (ValueError, AttributeError):
            return default

    wp = _i(first[8])
    show_wp = _i(first[9]) != 0
    enemy_acts: List[str] = []
    for ln in lines[1:-1]:
        parts = ln.split("\t")
        if parts[0] == "ENEMY_ACT" and len(parts) >= 5:
            sname = _strip_r10_tags(parts[3])
            sdesc = _strip_r10_tags(parts[4])
            if sname:
                enemy_acts.append(f"{sname}({sdesc[:40]})" if sdesc else sname)

    return {
        "seq": _i(first[1]),
        "awaiting_start": True,
        "enemy_name": _strip_r10_tags(first[2]) or "敌方单位",
        "is_boss": _i(first[3]) != 0,
        "grade": _i(first[4]),
        "hp": _i(first[5]),
        "max_hp": max(1, _i(first[6], 1)),
        "enemy_type": _strip_r10_tags(first[7]),
        "weak_point_id": wp if (wp > 0 and show_wp) else 0,
        "weak_point": _ELEMENT_NAMES.get(wp, "") if (wp > 0 and show_wp) else "",
        "party_hp": _i(first[10]),
        "party_max_hp": max(1, _i(first[11], 1)),
        "enemy_actions": enemy_acts,
    }


def parse_r10_title_state_snapshot(text: str) -> Optional[Dict[str, Any]]:
    """Parse `.autorpg_bridge/title_state.r10` emitted by SceneTitle hook."""
    lines = [ln.rstrip("\r") for ln in text.splitlines() if ln.strip()]
    if not lines or lines[-1] != "END":
        return None
    first = lines[0].split("\t")
    if first[0] == "TITLE_IDLE":
        seq = int(first[1]) if len(first) > 1 and first[1].lstrip("-").isdigit() else 0
        return {"seq": seq, "active": False, "awaiting_title": False}
    if first[0] != "TITLE_HEADER" or len(first) < 3:
        return None

    def _i(val: str, default: int = 0) -> int:
        try:
            return int(val.strip())
        except (ValueError, AttributeError):
            return default

    return {
        "seq": _i(first[1]),
        "active": True,
        "awaiting_title": True,
        "has_cp_bonus": _i(first[2]) != 0,
    }


def parse_r10_cp_state_snapshot(text: str) -> Optional[Dict[str, Any]]:
    """Parse `.autorpg_bridge/cp_state.r10` emitted by SceneClearPoint hook."""
    lines = [ln.rstrip("\r") for ln in text.splitlines() if ln.strip()]
    if not lines or lines[-1] != "END":
        return None
    first = lines[0].split("\t")
    if first[0] == "CP_IDLE":
        seq = int(first[1]) if len(first) > 1 and first[1].lstrip("-").isdigit() else 0
        return {"seq": seq, "active": False, "awaiting_cp": False}
    if first[0] != "CP_HEADER" or len(first) < 4:
        return None

    def _i(val: str, default: int = 0) -> int:
        try:
            return int(val.strip())
        except (ValueError, AttributeError):
            return default

    options: List[Dict[str, Any]] = []
    for ln in lines[1:-1]:
        parts = ln.split("\t")
        if parts[0] == "CP_OPT" and len(parts) >= 7:
            sel = _i(parts[3]) != 0
            en = _i(parts[4]) != 0
            options.append(
                {
                    "index": _i(parts[1]),
                    "cost": _i(parts[2], 1),
                    "selected": sel,
                    "enabled": en,
                    "is_selected": sel,
                    "is_enabled": en,
                    "name": _strip_r10_tags(parts[5]),
                    "desc": _strip_r10_tags(parts[6]),
                }
            )

    return {
        "seq": _i(first[1]),
        "active": True,
        "awaiting_cp": True,
        "avail_points": _i(first[2]),
        "start_type": _i(first[3]),
        "options": options,
    }


def parse_r10_save_slots_snapshot(text: str) -> Optional[Dict[str, Any]]:
    """Parse `.autorpg_bridge/save_slots.r10` emitted by AutoRPG_DumpSaveSlots."""
    lines = [ln.rstrip("\r") for ln in text.splitlines() if ln.strip()]
    if not lines or lines[-1] != "END":
        return None
    first = lines[0].split("\t")
    if first[0] != "SAVE_HEADER" or len(first) < 7:
        return None

    def _i(val: str, default: int = 0) -> int:
        try:
            return int(val.strip())
        except (ValueError, AttributeError):
            return default

    last_op_seq = _i(first[7], -1) if len(first) >= 8 else -1
    last_op_ok = _i(first[8], -1) if len(first) >= 9 else -1

    slots: List[Dict[str, Any]] = []
    for ln in lines[1:-1]:
        parts = ln.split("\t")
        if parts[0] == "SLOT" and len(parts) >= 6:
            slot_num = _i(parts[1])
            exists = _i(parts[2]) != 0
            title_txt = _strip_r10_tags(parts[3])
            slots.append(
                {
                    "slot": slot_num,
                    "slot_index": slot_num,
                    "exists": exists,
                    "title": title_txt,
                    "title_or_comment": title_txt,
                    "turn": _i(parts[4]),
                    "info": _strip_r10_tags(parts[5]),
                }
            )

    return {
        "seq": _i(first[1]),
        "can_save": _i(first[2]) != 0,
        "can_load": _i(first[3]) != 0,
        "first_empty_slot": _i(first[4], -1),
        "current_turn": _i(first[5]),
        "current_phase": _strip_r10_tags(first[6]),
        "last_op_seq": last_op_seq,
        "last_op_ok": last_op_ok,
        "slots": slots,
        "occupied_slots": [s for s in slots if s["exists"]],
        "empty_slots": [s["slot_index"] for s in slots if not s["exists"]],
    }


def parse_r10_dialog_state_snapshot(text: str) -> Optional[Dict[str, Any]]:
    """Parse `.autorpg_bridge/dialog_state.r10` emitted by AdvSelection/QuestSelection/YesNo hooks."""
    lines = [ln.rstrip("\r") for ln in text.splitlines() if ln.strip()]
    if not lines or lines[-1] != "END":
        return None
    first = lines[0].split("\t")
    if first[0] == "DIALOG_IDLE":
        seq = int(first[1]) if len(first) > 1 and first[1].lstrip("-").isdigit() else 0
        return {"seq": seq, "active": False, "awaiting_dialog": False}
    if first[0] != "DIALOG_HEADER" or len(first) < 3:
        return None

    def _i(val: str, default: int = 0) -> int:
        try:
            return int(val.strip())
        except (ValueError, AttributeError):
            return default

    kind = first[2].strip()
    if kind not in ("adv_selection", "quest_adv_selection", "yes_no"):
        return None
    caption = _strip_r10_tags(first[3]) if len(first) >= 4 else ""

    options: List[Dict[str, Any]] = []
    for ln in lines[1:-1]:
        parts = ln.split("\t")
        if parts[0] == "OPT" and len(parts) >= 3:
            options.append(
                {
                    "index": _i(parts[1]),
                    "label": _strip_r10_tags(parts[2]),
                }
            )

    return {
        "seq": _i(first[1]),
        "active": True,
        "awaiting_dialog": True,
        "kind": kind,
        "caption": caption,
        "options": options,
    }


def parse_r10_strategy_state_snapshot(raw_bytes: bytes | str) -> Optional[Dict[str, Any]]:
    """Parse `.autorpg_bridge/strategy_state.r10` emitted by strategy/basecamp hooks."""
    text = _decode_r10_bytes(raw_bytes) if isinstance(raw_bytes, (bytes, bytearray)) else str(raw_bytes)
    lines = [ln.rstrip("\r") for ln in text.splitlines() if ln.strip()]
    if not lines or lines[-1] != "END":
        return None
    first = lines[0].split("\t")

    def _i(val: str, default: int = 0) -> int:
        try:
            return int(val.strip())
        except (ValueError, AttributeError):
            return default

    def _f(val: str, default: float = 0.0) -> float:
        try:
            return float(val.strip())
        except (ValueError, AttributeError):
            return default

    if first[0] == "STRAT_IDLE":
        seq = _i(first[1]) if len(first) > 1 else 0
        return {
            "seq": seq,
            "awaiting_strategy": False,
            "active": False,
            "mode": "",
            "turn": 0,
            "phase_id": 0,
            "phase_name": "",
            "human_count": 0,
            "human_dead": 0,
            "human_dead_pct": 0.0,
            "food_ticket": 0,
            "countries": [],
            "quests": [],
        }

    if first[0] != "STRAT_HEADER" or len(first) < 11:
        return None

    active = _i(first[2]) != 0
    mode = first[3].strip()
    if mode not in ("preparation", "mission", "basecamp", "quest_select"):
        mode = mode or "quest_select"

    countries: List[Dict[str, Any]] = []
    quests: List[Dict[str, Any]] = []
    for ln in lines[1:-1]:
        parts = ln.split("\t")
        tag = parts[0]
        if tag == "COUNTRY" and len(parts) >= 8:
            countries.append(
                {
                    "index": _i(parts[1]),
                    "name": _strip_r10_tags(parts[2]),
                    "war_state": _strip_r10_tags(parts[3]),
                    "player_army": _i(parts[4]),
                    "enemy_army": _i(parts[5]),
                    "admiral_dead": _i(parts[6]),
                    "is_dead": _i(parts[7]) != 0,
                }
            )
        elif tag == "QUEST" and len(parts) >= 7:
            desc_raw = parts[7] if len(parts) >= 8 else ""
            quests.append(
                {
                    "index": _i(parts[1]),
                    "quest_id": _i(parts[2]),
                    "selectable": _i(parts[3]) != 0,
                    "is_end_turn": _i(parts[4]) != 0,
                    "category": _strip_r10_tags(parts[5]),
                    "name": _strip_r10_tags(parts[6]),
                    "desc": _strip_r10_tags(desc_raw),
                }
            )

    return {
        "seq": _i(first[1]),
        "awaiting_strategy": active,
        "active": active,
        "mode": mode,
        "turn": _i(first[4]),
        "phase_id": _i(first[5]),
        "phase_name": _strip_r10_tags(first[6]),
        "human_count": _i(first[7]),
        "human_dead": _i(first[8]),
        "human_dead_pct": _f(first[9]),
        "food_ticket": _i(first[10]),
        "countries": countries,
        "quests": quests,
    }


def parse_r10_food_state_snapshot(raw_bytes: bytes | str) -> Optional[Dict[str, Any]]:
    """Parse `.autorpg_bridge/food_state.r10` emitted by SceneFoodTicket hook."""
    text = _decode_r10_bytes(raw_bytes) if isinstance(raw_bytes, (bytes, bytearray)) else str(raw_bytes)
    lines = [ln.rstrip("\r") for ln in text.splitlines() if ln.strip()]
    if not lines or lines[-1] != "END":
        return None
    first = lines[0].split("\t")

    def _i(val: str, default: int = 0) -> int:
        try:
            return int(val.strip())
        except (ValueError, AttributeError):
            return default

    if first[0] == "FOOD_IDLE":
        seq = _i(first[1]) if len(first) > 1 else 0
        return {
            "seq": seq,
            "awaiting_food": False,
            "active": False,
            "food_ticket": 0,
            "turn": 0,
            "can_skip": False,
            "cards": [],
        }

    if first[0] != "FOOD_HEADER" or len(first) < 6:
        return None

    active = _i(first[2]) != 0
    cards: List[Dict[str, Any]] = []
    for ln in lines[1:-1]:
        parts = ln.split("\t")
        if parts[0] == "FCARD" and len(parts) >= 9:
            cards.append(
                {
                    "index": _i(parts[1]),
                    "card_id": _strip_r10_tags(parts[2]),
                    "name": _strip_r10_tags(parts[3]),
                    "star": _i(parts[4]),
                    "atk": _i(parts[5]),
                    "hp": _i(parts[6]),
                    "cost": _i(parts[7], 1),
                    "selectable": _i(parts[8]) != 0,
                }
            )

    return {
        "seq": _i(first[1]),
        "awaiting_food": active,
        "active": active,
        "food_ticket": _i(first[3]),
        "turn": _i(first[4]),
        "can_skip": _i(first[5]) != 0,
        "cards": cards,
    }


class Rance10BridgeAdapter(FileBridgeAdapter):
    """Connects AutoRPG-Agent to a live Rance 10 instance via AIN hook (`state.r10`) or DLL (`state.json`)."""

    name = "rance10"

    def __init__(
        self,
        game_dir: Optional[str | Path] = None,
        bridge_dir: Optional[str | Path] = None,
    ) -> None:
        if bridge_dir is not None:
            resolved_bridge = Path(bridge_dir)
        elif game_dir is not None:
            resolved_bridge = Path(game_dir) / ".autorpg_bridge"
        else:
            resolved_bridge = Path(".autorpg_bridge")
        self.game_dir = Path(game_dir) if game_dir is not None else None
        super().__init__(bridge_dir=resolved_bridge)
        self.r10_state_path = self.bridge_dir / "state.r10"
        self.r10_command_path = self.bridge_dir / "command.r10"
        self.r10_card_state_path = self.bridge_dir / "card_select.r10"
        self.r10_card_command_path = self.bridge_dir / "card_command.r10"
        self.r10_result_path = self.bridge_dir / "result.r10"
        self.r10_auto_result_flag = self.bridge_dir / "auto_result.flag"
        self.r10_auto_skip_flag = self.bridge_dir / "auto_skip_summary.flag"
        self.r10_auto_skip_unread_flag = self.bridge_dir / "auto_skip_unread.flag"
        self.r10_map_state_path = self.bridge_dir / "map_state.r10"
        self.r10_map_command_path = self.bridge_dir / "map_command.r10"
        self.r10_party_state_path = self.bridge_dir / "party_state.r10"
        self.r10_party_command_path = self.bridge_dir / "party_command.r10"
        self.r10_binfo_state_path = self.bridge_dir / "binfo_state.r10"
        self.r10_binfo_command_path = self.bridge_dir / "binfo_command.r10"
        self.r10_title_state_path = self.bridge_dir / "title_state.r10"
        self.r10_title_command_path = self.bridge_dir / "title_cmd.r10"
        self.r10_cp_state_path = self.bridge_dir / "cp_state.r10"
        self.r10_cp_command_path = self.bridge_dir / "cp_cmd.r10"
        self.r10_save_slots_path = self.bridge_dir / "save_slots.r10"
        self.r10_save_command_path = self.bridge_dir / "save_cmd.r10"
        self.r10_dialog_state_path = self.bridge_dir / "dialog_state.r10"
        self.r10_dialog_command_path = self.bridge_dir / "dialog_cmd.r10"
        self.r10_strategy_state_path = self.bridge_dir / "strategy_state.r10"
        self.r10_strategy_command_path = self.bridge_dir / "strategy_cmd.r10"
        self.r10_food_state_path = self.bridge_dir / "food_state.r10"
        self.r10_food_command_path = self.bridge_dir / "food_cmd.r10"
        self._last_result_key: Optional[tuple[int, float]] = None
        self._stale_result_cutoff: float = 0.0
        self._active_mode: str = "json"
        self._in_battle_animation: bool = False
        self._battle_counter: int = 0
        self._was_in_battle: bool = False
        self._last_battle_turn: int = 0
        self._last_save_cmd_seq: int = 0
        self._last_strategy_cmd_seq: int = 0
        self._last_food_cmd_seq: int = 0
        atexit.register(self._cleanup_flags)

    def _cleanup_flags(self) -> None:
        self.set_auto_advance_result(False)
        self.set_auto_skip_summary(False)
        self.set_auto_skip_unread(False)

    def get_automation_toggles(self) -> List[AdapterToggleSpec]:
        from adapters.rance10.world_automation import RANCE10_TOGGLE_SPECS

        return list(RANCE10_TOGGLE_SPECS)

    def create_world_automation(self, engine: "BattleEngine") -> Optional[BaseWorldAutomation]:
        from adapters.rance10.world_automation import Rance10WorldAutomation

        return Rance10WorldAutomation(self)

    def attach(self) -> bool:
        ok = super().attach()
        if ok and self.r10_result_path.exists():
            try:
                mt = self.r10_result_path.stat().st_mtime
                if (time.time() - mt) > 5.0:
                    self._stale_result_cutoff = mt
            except OSError:
                pass
        return ok

    def read_map_state(self) -> Optional[Dict[str, Any]]:
        """Read active SceneQuestMap route selection state if waiting for map input."""
        if not self._attached or not self.r10_map_state_path.exists():
            return None
        try:
            raw = self.r10_map_state_path.read_bytes()
            if not raw.strip():
                return None
            parsed = parse_r10_map_state_snapshot(_decode_r10_bytes(raw))
        except OSError:
            return None
        if not parsed or not parsed.get("awaiting_route"):
            return None
        return parsed

    def execute_map_selection(self, seq: int, branch_type: int) -> bool:
        """Advance a single-path QuestMap route (NEVER called on forks)."""
        if not self._attached:
            return False
        payload = f"{int(seq)}\n{int(branch_type)}\n"
        tmp_path = self.r10_map_command_path.with_suffix(".tmp")
        tmp_path.write_text(payload, encoding="ascii")
        os.replace(tmp_path, self.r10_map_command_path)
        return True

    def read_party_state(self) -> Optional[Dict[str, Any]]:
        """Read latest PartyBonus & Party/CardPool snapshot dumped on QuestMap."""
        if not self._attached or not self.r10_party_state_path.exists():
            return None
        try:
            raw = self.r10_party_state_path.read_bytes()
            if not raw.strip():
                return None
            return parse_r10_party_state_snapshot(_decode_r10_bytes(raw))
        except OSError:
            return None

    def execute_party_ops(self, seq: int, ops: List[tuple[int, int, str]]) -> bool:
        """Send native PartyBonus.SetUse (kind=1) and Party.SetCardIdAutoWithIndex (kind=2) ops."""
        if not self._attached or not ops:
            return False
        lines = [str(int(seq)), str(len(ops))]
        for kind, idx_arg, val_str in ops:
            lines.append(str(int(kind)))
            lines.append(str(int(idx_arg)))
            lines.append(str(val_str).replace("\n", "").replace("\r", ""))
        payload = "\n".join(lines) + "\n"
        tmp_path = self.r10_party_command_path.with_suffix(".tmp")
        # Card IDs in Chinese Rance 10 may contain GBK characters
        tmp_path.write_bytes(payload.encode("gbk", errors="replace"))
        os.replace(tmp_path, self.r10_party_command_path)
        return True

    def read_battle_info(self) -> Optional[Dict[str, Any]]:
        """Read active SceneBattleInformation pre-battle briefing if waiting for Battle Start."""
        if not self._attached or not self.r10_binfo_state_path.exists():
            return None
        try:
            raw = self.r10_binfo_state_path.read_bytes()
            if not raw.strip():
                return None
            parsed = parse_r10_battle_info_snapshot(_decode_r10_bytes(raw))
        except OSError:
            return None
        if not parsed or not parsed.get("awaiting_start"):
            return None
        return parsed

    def execute_battle_start(
        self,
        seq: int,
        start_battle: bool = True,
        ops: Optional[List[tuple[int, int, str]]] = None,
    ) -> bool:
        """Apply optional pre-battle party/bonus ops and/or click Battle Start on SceneBattleInformation."""
        if not self._attached:
            return False
        op_list = list(ops or [])
        lines = [str(int(seq)), "1" if start_battle else "0", str(len(op_list))]
        for kind, idx_arg, val_str in op_list:
            lines.append(str(int(kind)))
            lines.append(str(int(idx_arg)))
            lines.append(str(val_str).replace("\n", "").replace("\r", ""))
        payload = "\n".join(lines) + "\n"
        tmp_path = self.r10_binfo_command_path.with_suffix(".tmp")
        tmp_path.write_bytes(payload.encode("gbk", errors="replace"))
        os.replace(tmp_path, self.r10_binfo_command_path)
        return True

    def read_battle_result(self) -> Optional[Dict[str, Any]]:
        """Read latest post-battle result feedback (overkill %, treasure %, got_treasure) once per battle."""
        if not self._attached or not self.r10_result_path.exists():
            return None
        try:
            mt = self.r10_result_path.stat().st_mtime
            if mt <= self._stale_result_cutoff:
                return None
            raw = self.r10_result_path.read_bytes()
            if not raw.strip():
                return None
            parsed = parse_r10_battle_result_snapshot(_decode_r10_bytes(raw))
        except OSError:
            return None
        if not parsed:
            return None
        key = (int(parsed.get("seq", 0)), mt)
        if key == self._last_result_key:
            return None
        self._last_result_key = key
        return parsed

    def close(self) -> None:
        self._cleanup_flags()
        self._attached = False
        super().close()

    def detach(self) -> None:
        self.close()

    def set_auto_advance_result(self, enabled: bool) -> None:
        """Toggle opt-in auto-click through SceneBattleResult -> SceneGetCard & new-card popups."""
        try:
            if enabled:
                self.bridge_dir.mkdir(parents=True, exist_ok=True)
                if not self.r10_auto_result_flag.exists():
                    self.r10_auto_result_flag.write_text("1\n", encoding="ascii")
            else:
                if self.r10_auto_result_flag.exists():
                    self.r10_auto_result_flag.unlink()
        except OSError:
            pass

    def set_auto_skip_summary(self, enabled: bool) -> None:
        """Toggle opt-in auto-skip for previously seen story events (`SceneSummary@Exit(true)`)."""
        try:
            if enabled:
                self.bridge_dir.mkdir(parents=True, exist_ok=True)
                if not self.r10_auto_skip_flag.exists():
                    self.r10_auto_skip_flag.write_text("1\n", encoding="ascii")
            else:
                if self.r10_auto_skip_flag.exists():
                    self.r10_auto_skip_flag.unlink()
        except OSError:
            pass

    def set_auto_skip_unread(self, enabled: bool) -> bool:
        """Toggle opt-in unread ADV skip (`auto_skip_unread.flag`), stopping at choices/menus."""
        try:
            if enabled:
                self.bridge_dir.mkdir(parents=True, exist_ok=True)
                if not self.r10_auto_skip_unread_flag.exists():
                    self.r10_auto_skip_unread_flag.write_text("1\n", encoding="ascii")
            else:
                if self.r10_auto_skip_unread_flag.exists():
                    self.r10_auto_skip_unread_flag.unlink()
            return True
        except OSError:
            return False

    def read_title_state(self) -> Optional[Dict[str, Any]]:
        """Read active SceneTitle state if currently at the title screen."""
        if not self._attached or not self.r10_title_state_path.exists():
            return None
        try:
            raw = self.r10_title_state_path.read_bytes()
            if not raw.strip():
                return None
            parsed = parse_r10_title_state_snapshot(_decode_r10_bytes(raw))
        except OSError:
            return None
        if not parsed or not parsed.get("active"):
            return None
        return parsed

    def execute_title_action(self, seq: int, action: str) -> bool:
        """Send a SceneTitle menu action (`new_game`/`chapter1`, `load_menu`, `chapter2`)."""
        if not self._attached:
            return False
        action_map = {
            "new_game": 1,
            "chapter1": 1,
            "load_menu": 2,
            "chapter2": 3,
        }
        code = action_map.get(str(action).strip().lower())
        if code is None:
            return False
        payload = f"{int(seq)}\n{code}\n"
        self.bridge_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.r10_title_command_path.with_suffix(".tmp")
        tmp_path.write_text(payload, encoding="ascii")
        os.replace(tmp_path, self.r10_title_command_path)
        return True

    def read_cp_state(self) -> Optional[Dict[str, Any]]:
        """Read active SceneClearPoint (CP bonus / difficulty) state if open."""
        if not self._attached or not self.r10_cp_state_path.exists():
            return None
        try:
            raw = self.r10_cp_state_path.read_bytes()
            if not raw.strip():
                return None
            parsed = parse_r10_cp_state_snapshot(_decode_r10_bytes(raw))
        except OSError:
            return None
        if not parsed or not parsed.get("active"):
            return None
        return parsed

    def execute_cp_ops(
        self,
        seq: int,
        toggle_indices: List[int],
        confirm: bool = True,
    ) -> bool:
        """Toggle SceneClearPoint bonus options and optionally confirm/start the run."""
        if not self._attached:
            return False
        cleaned_indices: List[int] = []
        for idx in toggle_indices:
            if isinstance(idx, bool):
                return False
            try:
                ival = int(idx)
            except (TypeError, ValueError):
                return False
            if ival < 0:
                return False
            cleaned_indices.append(ival)
        lines = [str(int(seq)), str(len(cleaned_indices))]
        lines.extend(str(i) for i in cleaned_indices)
        lines.append("1" if confirm else "0")
        payload = "\n".join(lines) + "\n"
        self.bridge_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.r10_cp_command_path.with_suffix(".tmp")
        tmp_path.write_text(payload, encoding="ascii")
        os.replace(tmp_path, self.r10_cp_command_path)
        return True

    def read_save_slots(self) -> Optional[Dict[str, Any]]:
        """Read latest exported native save-slot summary (`save_slots.r10`)."""
        if not self._attached or not self.r10_save_slots_path.exists():
            return None
        try:
            raw = self.r10_save_slots_path.read_bytes()
            if not raw.strip():
                return None
            return parse_r10_save_slots_snapshot(_decode_r10_bytes(raw))
        except OSError:
            return None

    def execute_save_op(
        self,
        seq: int,
        op: str,
        slot: int,
        *,
        confirmed: bool = False,
    ) -> bool:
        """Send native save/load/refresh command (`save_cmd.r10`).

        Safety gate: `save` and `load` strictly require `confirmed is True` and `slot >= 0`.
        """
        if not self._attached:
            return False
        op_map = {
            "save": 1,
            "load": 2,
            "refresh": 3,
        }
        op_norm = str(op).strip().lower()
        op_code = op_map.get(op_norm)
        if op_code is None:
            return False
        if isinstance(slot, bool):
            return False
        try:
            slot_int = int(slot)
        except (TypeError, ValueError):
            return False
        if op_norm in ("save", "load"):
            if confirmed is not True or slot_int < 0:
                return False
        cmd_seq = max(int(seq), self._last_save_cmd_seq + 1)
        self._last_save_cmd_seq = cmd_seq
        payload = f"{cmd_seq}\n{op_code}\n{slot_int}\n"
        self.bridge_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.r10_save_command_path.with_suffix(".tmp")
        tmp_path.write_text(payload, encoding="ascii")
        os.replace(tmp_path, self.r10_save_command_path)
        return True

    def read_dialog_state(self) -> Optional[Dict[str, Any]]:
        """Read active story choice or confirmation dialog (`dialog_state.r10`)."""
        if not self._attached or not self.r10_dialog_state_path.exists():
            return None
        try:
            raw = self.r10_dialog_state_path.read_bytes()
            if not raw.strip():
                return None
            parsed = parse_r10_dialog_state_snapshot(_decode_r10_bytes(raw))
        except OSError:
            return None
        if not parsed or not parsed.get("active"):
            return None
        return parsed

    def execute_dialog_choice(self, seq: int, option_index: int) -> bool:
        """Send option index to active AdvSelection / SceneAdvQuestSelection / SceneYesNoDialog."""
        if not self._attached:
            return False
        if isinstance(option_index, bool):
            return False
        try:
            idx_int = int(option_index)
        except (TypeError, ValueError):
            return False
        if idx_int < 0:
            return False
        payload = f"{int(seq)}\n{idx_int}\n"
        self.bridge_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.r10_dialog_command_path.with_suffix(".tmp")
        tmp_path.write_text(payload, encoding="ascii")
        os.replace(tmp_path, self.r10_dialog_command_path)
        return True

    def read_strategy_state(self) -> Optional[Dict[str, Any]]:
        """Read active strategy / quest-select / basecamp snapshot (`strategy_state.r10`)."""
        if not self._attached or not self.r10_strategy_state_path.exists():
            return None
        try:
            raw = self.r10_strategy_state_path.read_bytes()
            if not raw.strip():
                return None
            parsed = parse_r10_strategy_state_snapshot(raw)
        except OSError:
            return None
        if not parsed or not parsed.get("active"):
            return None
        return parsed

    def execute_strategy_select(
        self,
        seq: int,
        quest_index: int,
        quest_id: int = 0,
    ) -> bool:
        """Select a quest/basecamp event (`strategy_cmd.r10`) with monotonic cmd_seq replay protection."""
        if not self._attached:
            return False
        if isinstance(quest_index, bool) or isinstance(quest_id, bool):
            return False
        try:
            idx_int = int(quest_index)
            qid_int = int(quest_id)
        except (TypeError, ValueError):
            return False
        if idx_int < 0 or qid_int < 0:
            return False
        cmd_seq = max(int(seq), self._last_strategy_cmd_seq + 1)
        self._last_strategy_cmd_seq = cmd_seq
        payload = f"{cmd_seq}\n{idx_int}\n{qid_int}\n"
        self.bridge_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.r10_strategy_command_path.with_suffix(".tmp")
        tmp_path.write_text(payload, encoding="ascii")
        os.replace(tmp_path, self.r10_strategy_command_path)
        return True

    def read_food_state(self) -> Optional[Dict[str, Any]]:
        """Read active SceneFoodTicket snapshot (`food_state.r10`)."""
        if not self._attached or not self.r10_food_state_path.exists():
            return None
        try:
            raw = self.r10_food_state_path.read_bytes()
            if not raw.strip():
                return None
            parsed = parse_r10_food_state_snapshot(raw)
        except OSError:
            return None
        if not parsed or not parsed.get("active"):
            return None
        return parsed

    def execute_food_action(
        self,
        seq: int,
        op: str,
        card_index: int = -1,
    ) -> bool:
        """Send SceneFoodTicket action (`pick_card` or `finish`) with monotonic cmd_seq replay protection."""
        if not self._attached:
            return False
        op_map = {
            "pick_card": 1,
            "finish": 2,
        }
        op_norm = str(op).strip().lower()
        op_code = op_map.get(op_norm)
        if op_code is None:
            return False
        if isinstance(card_index, bool):
            return False
        try:
            cidx_int = int(card_index)
        except (TypeError, ValueError):
            return False
        if op_norm == "pick_card" and cidx_int < 0:
            return False
        cmd_seq = max(int(seq), self._last_food_cmd_seq + 1)
        self._last_food_cmd_seq = cmd_seq
        payload = f"{cmd_seq}\n{op_code}\n{cidx_int}\n"
        self.bridge_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.r10_food_command_path.with_suffix(".tmp")
        tmp_path.write_text(payload, encoding="ascii")
        os.replace(tmp_path, self.r10_food_command_path)
        return True

    def read_card_select(self) -> Optional[Dict[str, Any]]:
        """Read active post-battle treasure card-selection snapshot if present."""
        if not self._attached or not self.r10_card_state_path.exists():
            return None
        try:
            raw = self.r10_card_state_path.read_bytes()
            if not raw.strip():
                return None
            parsed = parse_r10_card_select_snapshot(_decode_r10_bytes(raw))
        except OSError:
            return None
        if not parsed or not parsed.get("awaiting_card_pick"):
            return None
        return parsed

    def execute_card_pick(self, seq: int, pick_index: int) -> bool:
        """Send an explicit card-selection pick index to Rance 10 (only called when auto-pick is enabled)."""
        if not self._attached:
            return False
        payload = f"{int(seq)}\n{int(pick_index)}\n"
        tmp_path = self.r10_card_command_path.with_suffix(".tmp")
        tmp_path.write_text(payload, encoding="ascii")
        os.replace(tmp_path, self.r10_card_command_path)
        return True

    def is_awaiting_animation(self) -> bool:
        """True while Rance 10 is still inside SceneBattle playing an action/enemy animation."""
        loaded = self._load_envelope()
        if loaded is None:
            return False
        _, payload = loaded
        return bool(payload.get("in_battle_animation", False))

    def _load_envelope(self) -> Optional[tuple[str, Dict[str, Any]]]:
        """Prefer native AIN `state.r10` when present/newer, falling back to `state.json`."""
        if not self._attached:
            return None

        use_r10 = False
        if self.r10_state_path.exists():
            if not self.state_path.exists():
                use_r10 = True
            else:
                try:
                    use_r10 = self.r10_state_path.stat().st_mtime >= self.state_path.stat().st_mtime
                except OSError:
                    use_r10 = True

        if use_r10:
            try:
                raw = self.r10_state_path.read_bytes()
                if not raw.strip():
                    return None
                parsed = parse_r10_tsv_snapshot(_decode_r10_bytes(raw))
                if parsed is None:
                    return None
                self._active_mode = "r10"
                awaiting = bool(parsed.get("awaiting_input", False))
                animating = bool(parsed.get("in_battle_animation", False))
                if not awaiting and not animating:
                    self._was_in_battle = False
                    self._last_battle_turn = 0
                elif awaiting and isinstance(parsed.get("state"), dict):
                    st_dict = parsed["state"]
                    turn_now = int(st_dict.get("turn", 1) or 1)
                    if not self._was_in_battle or (turn_now == 1 and self._last_battle_turn > 1):
                        self._battle_counter += 1
                    self._was_in_battle = True
                    self._last_battle_turn = turn_now
                    base_bid = str(st_dict.get("battle_id") or "r10_battle")
                    st_dict["battle_id"] = f"{base_bid}_{self._battle_counter}"
                return f"r10_seq:{parsed['seq']}", parsed
            except OSError:
                return None

        if not self.state_path.exists():
            return None
        try:
            raw_bytes = self.state_path.read_bytes()
            if not raw_bytes.strip():
                return None
            payload = json.loads(_decode_r10_bytes(raw_bytes))
        except (OSError, json.JSONDecodeError):
            return None

        if not isinstance(payload, dict):
            return None
        self._active_mode = "json"
        if "seq" in payload:
            key = f"seq:{payload['seq']}"
        else:
            key = f"sha:{hashlib.sha256(raw_bytes).hexdigest()}"
        return key, payload

    def execute(self, cmd: ActionCommand) -> bool:
        if not self._attached:
            return False

        if self._active_mode == "r10":
            seq_val = int(self._current_seq) if self._current_seq is not None else 0
            if cmd.action_id == "end_turn":
                payload = f"{seq_val}\n2\n-1\n-1\n"
            elif cmd.action_id == "defence":
                payload = f"{seq_val}\n3\n-1\n-1\n"
            else:
                mswap = _SWAP_ID_RE.match(cmd.action_id)
                if mswap:
                    slot_idx = int(mswap.group(1))
                    card_id = mswap.group(2).replace("\n", "").replace("\r", "")
                    payload = f"{seq_val}\n4\n{slot_idx}\n{card_id}\n"
                else:
                    m = _SKILL_ID_RE.match(cmd.action_id)
                    if not m:
                        return False
                    payload = f"{seq_val}\n1\n{int(m.group(1))}\n{int(m.group(2))}\n"

            tmp_path = self.r10_command_path.with_suffix(".tmp")
            tmp_path.write_bytes(payload.encode("gbk", errors="replace"))
            os.replace(tmp_path, self.r10_command_path)
            self._last_answered_key = self._current_key
            return True

        return super().execute(cmd)

    def supports_turn_plan(self) -> bool:
        """Rance 10 supports multi-action AP turns, so Turn Plan batching saves significant tokens."""
        return True

    def get_game_rules(self) -> str:
        override = super().get_game_rules()
        if override:
            return override
        return (
            "当前游戏为《兰斯10》（Rance 10）回合制卡牌战斗（单敌对阵我方共享 HP 部队），请严格遵守以下核心系统机制与伤害公式：\n"
            "1. 伤害与倍率公式：基础伤害 ≈ 角色ATK × 技能倍率 × (100%+物/魔攻%) × (100%-敌方物/魔防%) × (100%+最终加算区)。"
            "最终加算区按**加算**叠加：弱点属性(+100%)、种族特攻(+100%，不重复叠加)、必杀(+100%)、连击Combo(当前连击数×10%)、异常联动(+100%：燃+炎/冻+冰/电+雷/睡眠中攻击)、弱体(+20%)。"
            "每个攻击技能描述中已给出精确的【物理/魔法、倍率、属性、★克制弱点、★种族特攻、预估单段伤】，请优先参考这些数值（连击技/多段技请结合技能描述的段数综合估算）。\n"
            "2. 技能使用限制：每张角色卡的主动技能每回合通常仅能使用 1 次，使用后本回合即变为不可用（usable=false）。若攻击技能已全部打完仍有剩余 AP，只能视敌方威胁在全军防御（defence，1AP）或结束回合（end_turn，保留 AP）之间抉择。\n"
            "3. AP 积攒与保留：本回合未用完的 AP 会保留到下回合（最高不超过 max_AP）。面对低威胁杂兵或下回合需要高费大招/治疗时，主动结束回合攒 AP 往往比强行消耗 1 AP 更有价值。\n"
            "4. 连击（Combo）顺序：每次攻击命中后 Combo +1（每层 +10% 伤害）。同回合内应先释放 0 费或低费低倍率铺垫技/异常技叠高 Combo，再释放高倍率、克制弱点或种族特攻的主力输出技。\n"
            "5. 物理 vs 魔法抗性：关注敌方面板的物防%/魔防%，敌方高物防时优先用魔法技，高魔防时优先用物理技。\n"
            "6. 短战 vs 长战取舍：1-2 回合能速杀的低威胁杂兵优先直伤爆发，不必浪费 AP 挂燃烧/毒等慢速 DOT；3 回合以上的精英/魔人/Boss 战则应重视破防、减攻、异常状态（毒/燃/休克/封印）与护盾支援。\n"
            "7. 共享 HP 与敌方意图：我方共享总 HP，治疗回复全队血量；随时查看敌方 intent 里的下回合技能、种族与弱点，敌方高伤蓄力回合优先打断/控场或开 defence 减伤。\n"
            "8. 超杀（Overkill）与宝箱掉落率：非 Boss 战中，超出敌方剩余 HP 的溢出伤害（超杀）能显著提高战后宝箱掉落概率！当敌方本回合可被斩杀时，若有未用的 0 费技或富余 AP，优先先叠连击再用最高倍率/弱点克制技收尾打出更高超杀；但切忌为了贪超杀拖到下回合而白挨打。\n"
            "9. 战中更换领队：当开启「更换领队」部队加成且冷却就绪时，动作列表中会出现 0AP 的 swap_p* 换人指令。面对 Boss/强敌若缺治疗净化、需要针对弱点属性或当前角色技能已打完，可灵活战中换人。"
        )
