"""Tests for core.protocol validation, prompt serialization, and state diffing."""

from core.protocol import ActionCommand, AvailableAction, BattleState, Entity, diff_battle_states


def _sample_state() -> BattleState:
    return BattleState(
        battle_id="b1",
        turn=1,
        is_boss_battle=False,
        resources={"AP": 3, "max_AP": 8, "combo": 0},
        allies=[
            Entity(id="ally_party", name="Party", side="ally", hp=800, max_hp=1000, shield=100, buffs=["军师"])
        ],
        enemies=[
            Entity(id="e1", name="Goblin", side="enemy", hp=300, max_hp=300, shield=50, buffs=["物理壁障"], intent="攻击")
        ],
        available_actions=[
            AvailableAction(
                action_id="slash",
                name="Slash",
                category="attack",
                cost={"AP": 2},
                remaining_uses=3,
                usable=True,
                description="Single target slash",
                valid_targets=["e1"],
            ),
            AvailableAction(
                action_id="ultimate",
                name="Ultimate",
                category="attack",
                cost={"AP": 5},
                remaining_uses=1,
                usable=False,
                description="Costs 5 AP",
                valid_targets=["e1"],
            ),
            AvailableAction(
                action_id="aoe",
                name="Firestorm",
                category="magic",
                cost={"AP": 2},
                remaining_uses=2,
                usable=True,
                description="Hits all enemies",
                valid_targets=[],
            ),
        ],
        screenshot_b64="aGVsbG8=",
    )


def test_validate_command_accepts_legal_single_and_aoe():
    state = _sample_state()
    assert state.validate_command(ActionCommand(reasoning="ok", action_id="slash", target_id="e1")) is None
    assert state.validate_command(ActionCommand(reasoning="ok", action_id="aoe", target_id=None)) is None


def test_validate_command_rejects_illegal_cases():
    state = _sample_state()

    # Unknown action
    err = state.validate_command(ActionCommand(reasoning="x", action_id="unknown", target_id="e1"))
    assert err is not None and "Invalid action_id" in err

    # Unusable action
    err = state.validate_command(ActionCommand(reasoning="x", action_id="ultimate", target_id="e1"))
    assert err is not None and "NOT usable" in err

    # Missing target for single-target skill
    err = state.validate_command(ActionCommand(reasoning="x", action_id="slash", target_id=None))
    assert err is not None and "requires a target_id" in err

    # Wrong target
    err = state.validate_command(ActionCommand(reasoning="x", action_id="slash", target_id="e999"))
    assert err is not None and "Invalid target_id" in err

    # Unexpected target for AoE skill
    err = state.validate_command(ActionCommand(reasoning="x", action_id="aoe", target_id="e1"))
    assert err is not None and "does not take a single target" in err


def test_to_prompt_dict_excludes_raw_base64():
    state = _sample_state()
    prompt_dict = state.to_prompt_dict()
    assert "screenshot_b64" not in prompt_dict
    assert prompt_dict["has_screenshot"] is True


def test_diff_battle_states_synthesizes_pseudo_events():
    prev = _sample_state()
    curr = prev.model_copy(
        deep=True,
        update={
            "turn": 2,
            "allies": [
                Entity(id="ally_party", name="Party", side="ally", hp=900, max_hp=1000, shield=0, buffs=["军师", "中毒"])
            ],
            "enemies": [
                Entity(id="e1", name="Goblin", side="enemy", hp=120, max_hp=300, shield=0, buffs=[], intent="蓄力中")
            ],
        },
    )

    events = diff_battle_states(prev, curr)
    joined = "\n".join(events)
    assert "Turn advanced: T1 -> T2" in joined
    assert "Party recovered +100 HP" in joined
    assert "Party's shield was broken" in joined
    assert "Party gained status: 中毒" in joined
    assert "Goblin took 180 damage" in joined
    assert "Goblin lost status: 物理壁障" in joined
    assert "Goblin intent changed to: 蓄力中" in joined
