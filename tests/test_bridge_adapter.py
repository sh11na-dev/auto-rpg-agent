"""Tests for the generic JSON FileBridgeAdapter protocol."""

import json
from pathlib import Path

from adapters.bridge import FileBridgeAdapter
from core.config import EngineConfig, RoutingConfig
from core.engine import BattleEngine
from core.router import DecisionRouter


def _write_bridge_state(bridge_dir: Path, seq: int, awaiting_input: bool = True) -> None:
    payload = {
        "seq": seq,
        "awaiting_input": awaiting_input,
        "game_rules": "Bridge test rules",
        "state": {
            "battle_id": "bridge_fight_1",
            "turn": seq,
            "is_boss_battle": False,
            "resources": {"AP": 3},
            "allies": [{"id": "p1", "name": "Hero", "side": "ally", "hp": 500, "max_hp": 500}],
            "enemies": [{"id": "e1", "name": "Slime", "side": "enemy", "hp": 200, "max_hp": 200}],
            "available_actions": [
                {
                    "action_id": "basic_hit",
                    "name": "Basic Hit",
                    "category": "attack",
                    "cost": {"AP": 1},
                    "usable": True,
                    "description": "Deal damage",
                    "valid_targets": ["e1"],
                },
                {
                    "action_id": "end_turn",
                    "name": "End Turn",
                    "category": "end_turn",
                    "cost": {"AP": 0},
                    "usable": True,
                    "description": "End turn",
                    "valid_targets": [],
                },
            ],
        },
    }
    (bridge_dir / "state.json").write_text(json.dumps(payload), encoding="utf-8")


def test_file_bridge_roundtrip(tmp_path: Path):
    adapter = FileBridgeAdapter(tmp_path)
    assert adapter.attach()
    assert adapter.is_in_battle() is False

    # Not awaiting input -> stays idle
    _write_bridge_state(tmp_path, seq=1, awaiting_input=False)
    assert adapter.is_in_battle() is False

    # Ready for input -> engine steps once and writes command.json with seq=1
    _write_bridge_state(tmp_path, seq=1, awaiting_input=True)
    assert adapter.is_in_battle() is True

    router = DecisionRouter(RoutingConfig(strategy="heuristic"), "fast", "smart")
    engine = BattleEngine(adapter=adapter, router=router, config=EngineConfig(action_delay_seconds=0.0))

    result = engine.step()
    assert result is not None
    assert result.executed is True
    assert adapter.get_game_rules() == "Bridge test rules"

    cmd_data = json.loads((tmp_path / "command.json").read_text(encoding="utf-8"))
    assert cmd_data["seq"] == 1
    assert cmd_data["action_id"] == "basic_hit"
    assert cmd_data["target_id"] == "e1"

    # Same seq should NOT re-trigger until Mod writes seq=2
    assert adapter.is_in_battle() is False

    _write_bridge_state(tmp_path, seq=2, awaiting_input=True)
    assert adapter.is_in_battle() is True
