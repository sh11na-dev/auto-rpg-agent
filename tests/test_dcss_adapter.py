"""Unit tests for DCSS screen parser and live integration test against /usr/games/crawl."""

from pathlib import Path

import pytest

from adapters.dcss import DCSSAdapter, parse_dcss_inventory, parse_dcss_screen
from adapters.dcss.parser import snapshot_to_battle_state
from core.config import EngineConfig, RoutingConfig
from core.engine import BattleEngine
from core.knowledge import KnowledgeProvider
from core.router import DecisionRouter


def _make_screen(hud_rows: dict[int, str], log_rows: dict[int, str]) -> list[str]:
    lines = [" " * 100 for _ in range(30)]
    for r, text in hud_rows.items():
        lines[r] = (" " * 37 + text).ljust(100)
    for r, text in log_rows.items():
        lines[r] = text.ljust(100)
    return lines


def test_parse_dcss_combat_screen_with_wound_and_berserk():
    screen = _make_screen(
        hud_rows={
            0: "AutoRPG the Chopper",
            1: "Minotaur of Trog **....",
            2: "Health: 14/19     =================-------",
            3: "Magic:  0/0",
            4: "AC:  2            Str: 21",
            5: "EV: 12            Int: 4",
            6: "SH:  0            Dex: 9",
            7: "XL:  2 Next: 45%  Place: Dungeon:1",
            8: "Noise: =--------  Time: 16.3 (1.1)",
            9: "a) +0 hand axe",
            10: "Nothing quivered",
            11: "Berserk",
            13: "J   endoplasm",
            14: "g   goblin (sleeping)",
        },
        log_rows={
            25: " You hit the endoplasm.",
            26: " The endoplasm is moderately wounded.",
            27: "_The endoplasm hits you.",
        },
    )

    snap = parse_dcss_screen(screen)
    assert snap.name_title == "AutoRPG the Chopper"
    assert snap.piety_stars == 2
    assert snap.hp == 14 and snap.max_hp == 19
    assert snap.ac == 2 and snap.ev == 12 and snap.sh == 0
    assert snap.xl == 2 and snap.next_xp_pct == 45
    assert snap.place == "Dungeon:1"
    assert snap.game_time == 16.3
    assert "Berserk" in snap.statuses
    assert len(snap.monsters) == 2
    assert snap.monsters[0].raw_name == "endoplasm"
    assert snap.monsters[0].estimated_hp_pct == 65
    assert snap.monsters[1].raw_name == "goblin"
    assert "sleeping" in snap.monsters[1].statuses

    state = snapshot_to_battle_state(snap, battle_id="dcss_1", turn=3, kills=1)
    assert state.allies[0].hp == 14
    assert len(state.enemies) == 2
    assert state.enemies[0].hp == 65
    # While Berserk is active, Berserk and Trog's Hand must NOT be usable
    assert state.get_action("ability_berserk").usable is False  # type: ignore[union-attr]
    assert state.get_action("ability_trogs_hand").usable is False  # type: ignore[union-attr]
    assert state.get_action("melee_tab").usable is True  # type: ignore[union-attr]


def test_parse_dcss_unique_boss_and_death_detection():
    boss_screen = _make_screen(
        hud_rows={
            0: "AutoRPG the Chopper",
            1: "Minotaur of Trog **....",
            2: "Health: 25/30     ==================----",
            7: "XL:  3 Next: 10%  Place: Dungeon:2",
            8: "Noise: ---------  Time: 120.0 (1.0)",
            13: "@   Sigmund (wielding a +0 scythe)",
        },
        log_rows={
            25: " Sigmund comes into view.",
        },
    )
    snap = parse_dcss_screen(boss_screen)
    assert len(snap.monsters) == 1
    assert snap.monsters[0].is_unique is True
    state = snapshot_to_battle_state(snap, battle_id="dcss_boss", turn=1)
    assert state.is_boss_battle is True
    assert state.get_action("ability_trogs_hand").usable is True  # type: ignore[union-attr]

    dead_screen = _make_screen(hud_rows={}, log_rows={25: " You die..."})
    assert parse_dcss_screen(dead_screen).is_dead is True


def test_parse_dcss_inventory_potions_scrolls_and_codex_enrichment():
    inv_lines = [
        "Inventory: 8/52 slots",
        "Hand Weapons",
        " a - a +0 hand axe (weapon)",
        "Armour",
        " b - a +0 animal skin (worn)",
        "Wands",
        " i - a wand of iceblast (12)",
        "Scrolls",
        " c - a scroll labelled BEIPYI BOORA BIYS",
        " d - 2 scrolls of teleportation",
        " e - a scroll of identify",
        "Potions",
        " f - 3 potions of curing",
        " g - a potion of heal wounds",
    ]
    items = parse_dcss_inventory(inv_lines)
    assert len(items) == 6

    by_slot = {item.slot: item for item in items}
    assert by_slot["i"].kind == "wand" and by_slot["i"].quantity == 12 and by_slot["i"].raw_name == "wand of iceblast"
    assert by_slot["c"].identified is False and by_slot["c"].kind == "scroll"
    assert by_slot["d"].identified is True and by_slot["d"].quantity == 2 and by_slot["d"].raw_name == "scroll of teleportation"
    assert by_slot["f"].identified is True and by_slot["f"].quantity == 3 and by_slot["f"].raw_name == "potion of curing"

    screen = _make_screen(
        hud_rows={
            0: "AutoRPG the Chopper",
            1: "Minotaur of Trog *.....",
            2: "Health: 8/20      ==========--------------",
            7: "XL:  1 Next: 10%  Place: Dungeon:1",
            8: "Noise: ---------  Time: 50.0 (1.0)",
            13: "S   adder",
        },
        log_rows={25: " An adder comes into view."},
    )
    snap = parse_dcss_screen(screen)
    raw_state = snapshot_to_battle_state(snap, battle_id="dcss_inv", turn=1, inventory=items)

    # Non-combat identify scroll should be filtered out in combat
    assert raw_state.get_action("read_e") is None
    assert raw_state.get_action("evoke_i") is not None
    assert raw_state.get_action("quaff_f") is not None
    assert raw_state.get_action("quaff_g") is not None
    assert raw_state.get_action("read_d") is not None
    assert raw_state.get_action("read_c") is not None

    codex_path = Path(__file__).resolve().parent.parent / "adapters" / "dcss" / "codex.json"
    enriched = KnowledgeProvider.from_codex_file(codex_path).enrich_state(raw_state)

    wand_act = enriched.get_action("evoke_i")
    heal_pot = enriched.get_action("quaff_g")
    tele_scroll = enriched.get_action("read_d")
    assert wand_act is not None and "冰爆" in wand_act.description
    assert heal_pot is not None and heal_pot.category == "heal" and "保命大红药" in heal_pot.description
    assert tele_scroll is not None and "随机传送" in tele_scroll.description
    assert "adder" in enriched.extra_context and "剧毒" in enriched.extra_context


def test_parse_dcss_4_glyph_pack_and_multi_status_berserk():
    screen = _make_screen(
        hud_rows={
            0: "AutoRPG the Cleaver",
            1: "Minotaur of Trog ***...",
            2: "Health: 30/127    =====-------------------",
            7: "XL:  8 Next: 10%  Place: Dungeon",
            8: "Noise: =--------  Time: 610.4 (1.0)",
            11: "Berserk Regen Will++",
            13: "ssss  4 demonic crawlers (1 catching breath)",
        },
        log_rows={28: "_The demonic crawler hits you!"},
    )
    snap = parse_dcss_screen(screen)
    assert snap.statuses == ["Berserk", "Regen", "Will++"]
    assert len(snap.monsters) == 1
    assert snap.monsters[0].count == 4
    assert snap.monsters[0].raw_name == "demonic crawlers"

    inv = parse_dcss_inventory(["Inventory: 2/52 slots", "Potions", " d - a potion of heal wounds"])
    state = snapshot_to_battle_state(snap, battle_id="pack_test", turn=1, inventory=inv)
    assert state.is_boss_battle is True
    assert state.get_action("ability_berserk").usable is False  # type: ignore[union-attr]
    assert state.get_action("quaff_d").usable is False  # type: ignore[union-attr]


@pytest.mark.skipif(not Path("/usr/games/crawl").exists(), reason="/usr/games/crawl not installed")
def test_dcss_live_real_game_first_encounter():
    with DCSSAdapter(seed=42) as adapter:
        assert adapter.is_alive()
        assert adapter.advance_to_next_battle() is True
        assert adapter.is_in_battle() is True

        router = DecisionRouter(
            routing_config=RoutingConfig(strategy="heuristic"),
            fast_model="fast",
            smart_model="smart",
        )
        engine = BattleEngine(
            adapter=adapter,
            router=router,
            config=EngineConfig(action_delay_seconds=0.0, poll_interval_seconds=0.0),
        )
        results = engine.run_loop(max_steps=20, wait_when_idle=False, sleep_fn=lambda _: None)
        assert len(results) > 0
        assert adapter.is_alive()
        assert adapter.total_kills >= 1
