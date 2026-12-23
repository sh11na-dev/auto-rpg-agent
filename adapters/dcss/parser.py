"""Stateless parser converting a rendered DCSS 100x30 terminal grid into structured BattleState."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from core.protocol import AvailableAction, BattleState, Entity

HUD_COL = 37
LOG_START_ROW = 21

_HP_RE = re.compile(r"Health:\s*(\d+)/(\d+)")
_MP_RE = re.compile(r"Magic:\s*(\d+)/(\d+)")
_AC_STR_RE = re.compile(r"AC:\s*(-?\d+)\s+Str:\s*(\d+)")
_EV_INT_RE = re.compile(r"EV:\s*(-?\d+)\s+Int:\s*(\d+)")
_SH_DEX_RE = re.compile(r"SH:\s*(-?\d+)\s+Dex:\s*(\d+)")
_XL_PLACE_RE = re.compile(r"XL:\s*(\d+)\s+Next:\s*(\d+)%\s+Place:\s*(.+)$")
_TIME_RE = re.compile(r"Time:\s*([0-9]+(?:\.[0-9]+)?)")
_MONSTER_COUNT_RE = re.compile(r"^(\d+)\s+(.+)$")

WOUND_LEVELS: Dict[str, int] = {
    "almost dead": 8,
    "severely wounded": 25,
    "heavily wounded": 45,
    "moderately wounded": 65,
    "lightly wounded": 85,
}

# Known DCSS boss/unique cues (proper nouns / capitalized names in monster pane)
_COMMON_NON_UNIQUE_PREFIXES = (
    "a ",
    "an ",
    "the ",
    "sleeping ",
    "wandering ",
    "confused ",
    "fleeing ",
    "poisoned ",
    "berserk ",
)


_INV_ITEM_RE = re.compile(r"^\s*([a-zA-Z])\s*-\s*(.+)$")
_QTY_RE = re.compile(r"^(?:(\d+)|an?)\s+(.+)$", re.IGNORECASE)

_NON_COMBAT_SCROLL_MARKERS = (
    "identify",
    "enchant",
    "remove curse",
    "acquirement",
    "magic mapping",
    "brand weapon",
    "amnesia",
    "noise",
)


@dataclass
class DCSSInventoryItem:
    slot: str
    kind: str  # "potion" | "scroll"
    raw_name: str
    quantity: int = 1
    identified: bool = True


@dataclass
class DCSSMonster:
    glyph: str
    raw_name: str
    count: int = 1
    estimated_hp_pct: int = 100
    statuses: List[str] = field(default_factory=list)
    is_unique: bool = False


@dataclass
class DCSSSnapshot:
    name_title: str = ""
    species_god: str = ""
    piety_stars: int = 0
    hp: int = 0
    max_hp: int = 0
    mp: int = 0
    max_mp: int = 0
    ac: int = 0
    ev: int = 0
    sh: int = 0
    strength: int = 0
    intelligence: int = 0
    dexterity: int = 0
    xl: int = 1
    next_xp_pct: int = 0
    place: str = "Dungeon:1"
    game_time: float = 0.0
    weapon: str = ""
    statuses: List[str] = field(default_factory=list)
    monsters: List[DCSSMonster] = field(default_factory=list)
    message_log: List[str] = field(default_factory=list)
    is_dead: bool = False
    has_more_prompt: bool = False
    modal_prompt: Optional[str] = None
    in_ability_menu: bool = False
    in_inventory_menu: bool = False


def _clean_log_line(raw: str) -> str:
    text = raw.strip()
    if text.startswith("_"):
        text = text[1:].strip()
    return text


_MONSTER_LINE_RE = re.compile(r"^(\S{1,6})\s{2,}(.+)$")
_PACK_MONSTER_LINE_RE = re.compile(r"^(\S{4,6})\s+(\d+\s+.+)$")


def _match_monster_line(right_pane: str, row_idx: int) -> Optional[tuple[str, str]]:
    """Match a DCSS monster pane line such as 'J   endoplasm' or 'ssss  4 demonic crawlers'."""
    stripped = right_pane.strip()
    if not stripped or row_idx < 12:
        return None
    m = _MONSTER_LINE_RE.match(stripped)
    if m:
        return m.group(1), m.group(2).strip()
    m_pack = _PACK_MONSTER_LINE_RE.match(stripped)
    if m_pack:
        return m_pack.group(1), m_pack.group(2).strip()
    return None


def _parse_monster_line(glyph: str, desc: str) -> DCSSMonster:
    statuses: List[str] = []
    # Extract parenthetical statuses like "(sleeping)", "(wielding a club)", "(poisoned)"
    for paren in re.findall(r"\(([^)]+)\)", desc):
        statuses.append(paren.strip())
    clean_name = re.sub(r"\s*\([^)]*\)", "", desc).strip()

    count = 1
    m_cnt = _MONSTER_COUNT_RE.match(clean_name)
    if m_cnt:
        count = int(m_cnt.group(1))
        clean_name = m_cnt.group(2).strip()

    # In DCSS, unique/named bosses are capitalized (e.g. "Sigmund", "Grinder", "Ijyb")
    is_unique = (
        count == 1
        and bool(clean_name)
        and clean_name[0].isupper()
        and not clean_name.lower().startswith(_COMMON_NON_UNIQUE_PREFIXES)
    )

    return DCSSMonster(
        glyph=glyph,
        raw_name=clean_name,
        count=count,
        estimated_hp_pct=100,
        statuses=statuses,
        is_unique=is_unique,
    )


def _apply_log_wound_estimates(monsters: List[DCSSMonster], log_lines: List[str]) -> None:
    """Update monster estimated HP% from recent DCSS wound descriptions in the combat log."""
    if not monsters or not log_lines:
        return

    for line in log_lines:
        lower = line.lower()
        for phrase, pct in WOUND_LEVELS.items():
            if phrase in lower:
                for mon in monsters:
                    mon_key = mon.raw_name.lower().rstrip("s")
                    if mon_key and mon_key in lower:
                        mon.estimated_hp_pct = min(mon.estimated_hp_pct, pct)
                break


def parse_dcss_screen(lines: List[str]) -> DCSSSnapshot:
    """Parse a 100x30 pyte screen display from DCSS 0.28 into a structured DCSSSnapshot."""
    snap = DCSSSnapshot()
    full_text = "\n".join(lines)
    lower_full = full_text.lower()

    if "you die..." in lower_full or "see you next time" in lower_full or "high scores" in lower_full:
        snap.is_dead = True

    if lines and lines[0].lstrip().startswith("Ability - do what?"):
        snap.in_ability_menu = True
    if lines and lines[0].lstrip().startswith("Inventory:"):
        snap.in_inventory_menu = True

    # Bottom message log (rows 21..29)
    log_lines: List[str] = []
    for row_idx in range(min(LOG_START_ROW, len(lines)), len(lines)):
        cleaned = _clean_log_line(lines[row_idx])
        if not cleaned:
            continue
        log_lines.append(cleaned)
    snap.message_log = log_lines

    # Only the most recent line can represent an active blocking prompt (never match stale scrollback!)
    if log_lines:
        last_lower = log_lines[-1].lower()
        if "--more--" in last_lower:
            snap.has_more_prompt = True
        elif "increase (s)trength" in last_lower:
            snap.modal_prompt = "level_up_stat"
        elif "(y/n)" in last_lower or "[y/n]" in last_lower or "really " in last_lower:
            snap.modal_prompt = "confirm_yn"

    if snap.in_ability_menu or snap.in_inventory_menu:
        return snap

    # Right HUD pane (rows 0..20, col 37+)
    for row_idx in range(min(LOG_START_ROW, len(lines))):
        line = lines[row_idx]
        if len(line) <= HUD_COL:
            continue
        right = line[HUD_COL:].rstrip()
        if not right.strip():
            continue

        stripped = right.strip()
        if row_idx == 0:
            snap.name_title = stripped
        elif row_idx == 1:
            snap.species_god = stripped
            snap.piety_stars = stripped.count("*")
        elif row_idx == 2:
            m = _HP_RE.search(stripped)
            if m:
                snap.hp, snap.max_hp = int(m.group(1)), int(m.group(2))
        elif row_idx == 3:
            m = _MP_RE.search(stripped)
            if m:
                snap.mp, snap.max_mp = int(m.group(1)), int(m.group(2))
        elif row_idx == 4:
            m = _AC_STR_RE.search(stripped)
            if m:
                snap.ac, snap.strength = int(m.group(1)), int(m.group(2))
        elif row_idx == 5:
            m = _EV_INT_RE.search(stripped)
            if m:
                snap.ev, snap.intelligence = int(m.group(1)), int(m.group(2))
        elif row_idx == 6:
            m = _SH_DEX_RE.search(stripped)
            if m:
                snap.sh, snap.dexterity = int(m.group(1)), int(m.group(2))
        elif row_idx == 7:
            m = _XL_PLACE_RE.search(stripped)
            if m:
                snap.xl = int(m.group(1))
                snap.next_xp_pct = int(m.group(2))
                snap.place = m.group(3).strip()
        elif row_idx == 8:
            m = _TIME_RE.search(stripped)
            if m:
                snap.game_time = float(m.group(1))
        elif row_idx == 9:
            snap.weapon = stripped
        elif row_idx == 10:
            # Quiver line; ignore for statuses
            continue
        else:
            # Rows 11..20 contain status effects followed by visible monsters
            matched = _match_monster_line(right, row_idx)
            if matched is not None:
                snap.monsters.append(_parse_monster_line(matched[0], matched[1]))
            else:
                # Status effect tokens on row 11 are space-separated (e.g. "Berserk Regen Will++")
                for tok in stripped.split():
                    if tok and not tok.startswith("Nothing"):
                        snap.statuses.append(tok)

    _apply_log_wound_estimates(snap.monsters, snap.message_log)
    return snap


def parse_dcss_inventory(lines: List[str]) -> List[DCSSInventoryItem]:
    """Parse combat consumables (Potions, Scrolls & Wands) from DCSS's 'i' inventory screen."""
    items: List[DCSSInventoryItem] = []
    section: Optional[str] = None

    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        lower = stripped.lower()
        if lower == "potions":
            section = "potion"
            continue
        if lower == "scrolls":
            section = "scroll"
            continue
        if lower == "wands":
            section = "wand"
            continue
        if not raw.startswith(" ") and not stripped.startswith("Inventory:"):
            section = None
            continue

        if section not in ("potion", "scroll", "wand"):
            continue

        m = _INV_ITEM_RE.match(raw)
        if not m:
            continue
        slot = m.group(1)
        desc = m.group(2).strip()
        desc = re.sub(r"\s*\{[^}]*\}\s*$", "", desc).strip()

        qty = 1
        name_body = desc
        if section == "wand":
            # e.g. "a wand of iceblast (12)"
            m_chg = re.search(r"\((\d+)\)\s*$", desc)
            if m_chg:
                qty = int(m_chg.group(1))
                desc = desc[: m_chg.start()].strip()
            name_body = re.sub(r"^an?\s+", "", desc, flags=re.IGNORECASE).strip()
            identified = "wand of " in name_body.lower()
        else:
            m_qty = _QTY_RE.match(desc)
            if m_qty:
                qty = int(m_qty.group(1)) if m_qty.group(1) else 1
                name_body = m_qty.group(2).strip()
            name_body = re.sub(r"^potions\b", "potion", name_body, flags=re.IGNORECASE)
            name_body = re.sub(r"^scrolls\b", "scroll", name_body, flags=re.IGNORECASE)
            if section == "potion":
                identified = "potion of " in name_body.lower()
            else:
                identified = "scroll of " in name_body.lower() and "labelled " not in name_body.lower()

        items.append(
            DCSSInventoryItem(
                slot=slot,
                kind=section,
                raw_name=name_body,
                quantity=qty,
                identified=identified,
            )
        )

    return items


def _build_consumable_actions(
    inventory: List[DCSSInventoryItem],
    is_berserk: bool,
    is_silenced: bool,
) -> List[AvailableAction]:
    """Convert parsed DCSS potions, scrolls & wands into AvailableAction entries."""
    actions: List[AvailableAction] = []

    for item in inventory:
        lower = item.raw_name.lower()
        if item.kind == "wand":
            if "digging" in lower:
                category = "support"
                power = 1.0
            else:
                category = "magic"
                power = 3.4 if any(k in lower for k in ("iceblast", "acid", "mindburst", "paralysis")) else 2.4
            actions.append(
                AvailableAction(
                    action_id=f"evoke_{item.slot}",
                    name=f"激发 {item.raw_name} ({item.slot})",
                    category=category,
                    cost={"Turn": 1},
                    remaining_uses=item.quantity,
                    usable=(not is_berserk and item.quantity > 0),
                    description="",
                    valid_targets=[],
                    extra={"item_name": item.raw_name, "slot": item.slot, "identified": item.identified, "power": power},
                )
            )
        elif item.kind == "potion":
            if any(k in lower for k in ("curing", "heal wounds")):
                category = "heal"
                extra = {"item_name": item.raw_name, "slot": item.slot, "identified": item.identified, "power": 3.5 if "heal wounds" in lower else 2.2}
            elif any(k in lower for k in ("might", "haste", "berserk rage", "resistance", "lignification", "invisibility")):
                category = "support"
                extra = {
                    "item_name": item.raw_name,
                    "slot": item.slot,
                    "identified": item.identified,
                    "grants_barrier": any(k in lower for k in ("resistance", "lignification")),
                    "grants_attack_buff": any(k in lower for k in ("might", "haste", "berserk rage")),
                    "power": 2.8,
                }
            else:
                category = "other"
                extra = {"item_name": item.raw_name, "slot": item.slot, "identified": item.identified, "power": 0.5}

            desc = "" if item.identified else f"未鉴定药水 ({item.raw_name})：效果未知，仅在极度绝境时尝试。"
            actions.append(
                AvailableAction(
                    action_id=f"quaff_{item.slot}",
                    name=f"饮用 {item.raw_name} ({item.slot})",
                    category=category,
                    cost={"Turn": 1},
                    remaining_uses=item.quantity,
                    usable=(not is_berserk and item.quantity > 0),
                    description=desc,
                    valid_targets=[],
                    extra=extra,
                )
            )
        elif item.kind == "scroll":
            if item.identified and any(m in lower for m in _NON_COMBAT_SCROLL_MARKERS):
                continue

            if any(k in lower for k in ("teleportation", "blinking", "fear", "fog", "summoning", "butterflies")):
                category = "support"
                extra = {
                    "item_name": item.raw_name,
                    "slot": item.slot,
                    "identified": item.identified,
                    "grants_barrier": any(k in lower for k in ("fog", "butterflies", "fear")),
                    "power": 2.6,
                }
            else:
                category = "other"
                extra = {"item_name": item.raw_name, "slot": item.slot, "identified": item.identified, "power": 0.5}

            desc = "" if item.identified else f"未鉴定卷轴 ({item.raw_name})：效果未知，仅在极度绝境时尝试。"
            actions.append(
                AvailableAction(
                    action_id=f"read_{item.slot}",
                    name=f"阅读 {item.raw_name} ({item.slot})",
                    category=category,
                    cost={"Turn": 1},
                    remaining_uses=item.quantity,
                    usable=(not is_berserk and not is_silenced and item.quantity > 0),
                    description=desc,
                    valid_targets=[],
                    extra=extra,
                )
            )

    return actions


def snapshot_to_battle_state(
    snap: DCSSSnapshot,
    battle_id: str,
    turn: int,
    kills: int = 0,
    inventory: Optional[List[DCSSInventoryItem]] = None,
) -> BattleState:
    """Convert a parsed DCSSSnapshot (+ optional inventory) into standard BattleState."""
    ally = Entity(
        id="player",
        name=snap.name_title or "AutoRPG",
        side="ally",
        hp=snap.hp,
        max_hp=max(1, snap.max_hp),
        shield=snap.sh,
        buffs=list(snap.statuses),
        extra={
            "species_god": snap.species_god,
            "ac": snap.ac,
            "ev": snap.ev,
            "xl": snap.xl,
            "place": snap.place,
            "weapon": snap.weapon,
        },
    )

    enemies: List[Entity] = []
    for idx, mon in enumerate(snap.monsters):
        label = f"{mon.count}x {mon.raw_name}" if mon.count > 1 else mon.raw_name
        enemies.append(
            Entity(
                id=f"enemy_{idx}",
                name=label,
                side="enemy",
                hp=mon.estimated_hp_pct,
                max_hp=100,
                buffs=list(mon.statuses),
                intent="Unique Boss!" if mon.is_unique else "Hostile in view",
                extra={"glyph": mon.glyph, "count": mon.count, "is_unique": mon.is_unique},
            )
        )

    is_berserk = any(s.lower() == "berserk" for s in snap.statuses)
    is_silenced = any("sil" in s.lower() for s in snap.statuses)
    is_exhausted = any("-berserk" in s.lower() or "slow" in s.lower() for s in snap.statuses)
    has_regen = any("regen" in s.lower() or "trog" in s.lower() for s in snap.statuses)
    total_enemy_count = sum(m.count for m in snap.monsters)
    is_boss_battle = any(m.is_unique for m in snap.monsters) or total_enemy_count >= 3

    actions: List[AvailableAction] = [
        AvailableAction(
            action_id="melee_tab",
            name="自动近战攻击 (Tab)",
            category="attack",
            cost={"Turn": 1},
            usable=bool(enemies),
            description="",
            valid_targets=[],
            extra={"power": 2.5},
        ),
        AvailableAction(
            action_id="ability_trogs_hand",
            name="特洛格之手 (Trog's Hand)",
            category="heal",
            cost={"Piety": 1},
            usable=(snap.piety_stars >= 2 and not is_berserk and not has_regen),
            description="",
            valid_targets=[],
            extra={"power": 3.0},
        ),
        AvailableAction(
            action_id="ability_berserk",
            name="狂暴 (Berserk)",
            category="support",
            cost={"Piety": 1},
            usable=(snap.piety_stars >= 1 and not is_berserk and not is_exhausted),
            description="",
            valid_targets=[],
            extra={"power": 3.2, "grants_attack_buff": True, "grants_barrier": True},
        ),
        AvailableAction(
            action_id="wait_turn",
            name="原地等待 (.)",
            category="end_turn",
            cost={"Turn": 1},
            usable=True,
            description="",
            valid_targets=[],
            extra={"power": 0.0},
        ),
    ]

    if inventory:
        actions.extend(_build_consumable_actions(inventory, is_berserk=is_berserk, is_silenced=is_silenced))

    extra_context = (
        f"地点: {snap.place} | 等级 XL={snap.xl} (Next {snap.next_xp_pct}%) | "
        f"AC={snap.ac} EV={snap.ev} SH={snap.sh} | 虔诚度={snap.piety_stars}★ | "
        f"已击杀={kills} | 游戏时间={snap.game_time:.1f}"
    )

    return BattleState(
        battle_id=battle_id,
        turn=turn,
        is_boss_battle=is_boss_battle,
        resources={
            "MP": snap.mp,
            "max_MP": snap.max_mp,
            "piety_stars": snap.piety_stars,
            "xl": snap.xl,
        },
        allies=[ally],
        enemies=enemies,
        available_actions=actions,
        recent_events=list(snap.message_log[-8:]),
        extra_context=extra_context,
    )
