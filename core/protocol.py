"""Unified battle state and action command protocol for AutoRPG-Agent."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class Entity(BaseModel):
    """Represents an ally (or shared party unit) or enemy combatant."""

    id: str
    name: str
    side: Literal["ally", "enemy"]
    hp: int
    max_hp: int
    shield: int = 0
    buffs: List[str] = Field(default_factory=list)
    intent: Optional[str] = None
    extra: Dict[str, Any] = Field(default_factory=dict)

    @property
    def is_alive(self) -> bool:
        return self.hp > 0

    @property
    def hp_ratio(self) -> float:
        if self.max_hp <= 0:
            return 0.0
        return max(0.0, min(1.0, self.hp / self.max_hp))


class AvailableAction(BaseModel):
    """Represents a candidate skill or command available in the current turn."""

    action_id: str
    name: str
    category: str = "other"  # attack | magic | heal | support | debuff | end_turn | other
    cost: Dict[str, int] = Field(default_factory=dict)
    remaining_uses: Optional[int] = None
    usable: bool = True
    description: str = ""
    valid_targets: List[str] = Field(default_factory=list)
    extra: Dict[str, Any] = Field(default_factory=dict)


class ActionCommand(BaseModel):
    """Structured decision returned by the router/LLM and executed by an adapter."""

    reasoning: str
    action_id: str
    target_id: Optional[str] = None


class ActionPlan(BaseModel):
    """Multi-step same-turn combo plan to cut LLM calls and turn latency."""

    reasoning: str
    steps: List[ActionCommand] = Field(min_length=1)


class BattleState(BaseModel):
    """Standardized battle snapshot exchanged between adapters and the decision engine."""

    battle_id: str = "default"
    turn: int
    is_boss_battle: bool = False
    resources: Dict[str, int] = Field(default_factory=dict)
    allies: List[Entity]
    enemies: List[Entity]
    available_actions: List[AvailableAction]
    recent_events: List[str] = Field(default_factory=list)
    extra_context: str = ""
    screenshot_b64: Optional[str] = None
    screenshot_mime: str = "image/png"

    def usable_actions(self) -> List[AvailableAction]:
        """Return all actions marked usable in this state."""
        return [action for action in self.available_actions if action.usable]

    def get_action(self, action_id: str) -> Optional[AvailableAction]:
        """Look up an action by its action_id."""
        for action in self.available_actions:
            if action.action_id == action_id:
                return action
        return None

    def validate_command(self, cmd: ActionCommand) -> Optional[str]:
        """Validate an ActionCommand against the current state.

        Returns None when valid, or an actionable error message for LLM retry prompts.
        """
        action = self.get_action(cmd.action_id)
        usable_ids = [a.action_id for a in self.usable_actions()]

        if action is None:
            return (
                f"Invalid action_id '{cmd.action_id}'. "
                f"Must be one of usable action_ids: {usable_ids}."
            )

        if not action.usable:
            return (
                f"Action '{cmd.action_id}' ({action.name}) is currently NOT usable "
                f"(insufficient resource, on cooldown, or out of uses). "
                f"Choose from usable action_ids: {usable_ids}."
            )

        if action.remaining_uses is not None and action.remaining_uses <= 0:
            return (
                f"Action '{cmd.action_id}' ({action.name}) has 0 remaining uses. "
                f"Choose from usable action_ids: {usable_ids}."
            )

        for resource_name, required_amount in action.cost.items():
            if resource_name in self.resources and self.resources[resource_name] < required_amount:
                return (
                    f"Insufficient {resource_name} for '{cmd.action_id}' "
                    f"(needs {required_amount}, available {self.resources[resource_name]}). "
                    f"Choose from usable action_ids: {usable_ids}."
                )

        if action.valid_targets:
            if not cmd.target_id:
                return (
                    f"Action '{cmd.action_id}' ({action.name}) requires a target_id. "
                    f"Valid targets: {action.valid_targets}."
                )
            if cmd.target_id not in action.valid_targets:
                return (
                    f"Invalid target_id '{cmd.target_id}' for action '{cmd.action_id}'. "
                    f"Valid targets: {action.valid_targets}."
                )
        else:
            if cmd.target_id is not None and cmd.target_id != "":
                return (
                    f"Action '{cmd.action_id}' ({action.name}) does not take a single target; "
                    f"set target_id to null."
                )

        return None

    def to_prompt_dict(self, compact: bool = False) -> Dict[str, Any]:
        """Serialize battle state for LLM text prompts, omitting raw base64 images.

        When compact=True, trims empty/default fields and strips long descriptions from
        currently unusable actions to save 30-45% input tokens without losing tactical info.
        """
        if not compact:
            data = self.model_dump(exclude={"screenshot_b64", "screenshot_mime"})
            if self.screenshot_b64:
                data["has_screenshot"] = True
            return data

        def _compact_entity(ent: Entity) -> Dict[str, Any]:
            item: Dict[str, Any] = {
                "id": ent.id,
                "name": ent.name,
                "hp": ent.hp,
                "max_hp": ent.max_hp,
            }
            if ent.shield:
                item["shield"] = ent.shield
            if ent.buffs:
                item["buffs"] = ent.buffs
            if ent.intent:
                item["intent"] = ent.intent
            if ent.extra:
                item["extra"] = ent.extra
            return item

        def _compact_action(act: AvailableAction) -> Dict[str, Any]:
            if not act.usable:
                item: Dict[str, Any] = {
                    "action_id": act.action_id,
                    "name": act.name,
                    "usable": False,
                }
                if act.cost:
                    item["cost"] = act.cost
                if act.remaining_uses is not None:
                    item["remaining_uses"] = act.remaining_uses
                return item

            item = {
                "action_id": act.action_id,
                "name": act.name,
                "category": act.category,
                "usable": True,
            }
            if act.cost:
                item["cost"] = act.cost
            if act.remaining_uses is not None:
                item["remaining_uses"] = act.remaining_uses
            if act.description:
                item["description"] = act.description
            if act.valid_targets:
                item["valid_targets"] = act.valid_targets
            return item

        compact_data: Dict[str, Any] = {
            "turn": self.turn,
            "is_boss_battle": self.is_boss_battle,
            "resources": self.resources,
            "allies": [_compact_entity(a) for a in self.allies],
            "enemies": [_compact_entity(e) for e in self.enemies],
            "available_actions": [_compact_action(a) for a in self.available_actions],
        }
        if self.recent_events:
            compact_data["recent_events"] = self.recent_events
        if self.extra_context:
            compact_data["extra_context"] = self.extra_context
        if self.screenshot_b64:
            compact_data["has_screenshot"] = True
        return compact_data

    def to_prompt_json(self, compact: bool = True) -> str:
        """Render battle state JSON string; compact mode removes indentation whitespace."""
        payload = self.to_prompt_dict(compact=compact)
        if compact:
            return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def state_fingerprint(self) -> str:
        """Stable hash of dynamic battle state for stall / infinite-loop detection."""
        core_snapshot = {
            "battle_id": self.battle_id,
            "turn": self.turn,
            "resources": self.resources,
            "allies": [(a.id, a.hp, a.max_hp, a.shield, a.buffs) for a in self.allies],
            "enemies": [(e.id, e.hp, e.max_hp, e.shield, e.buffs, e.intent) for e in self.enemies],
            "actions": [(a.action_id, a.usable, a.remaining_uses) for a in self.available_actions],
        }
        raw = json.dumps(core_snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def diff_battle_states(prev: Optional[BattleState], curr: BattleState) -> List[str]:
    """Synthesize concise pseudo-combat-log events by diffing consecutive snapshots."""
    if prev is None or prev.battle_id != curr.battle_id:
        return []

    events: List[str] = []

    if curr.turn != prev.turn:
        events.append(f"Turn advanced: T{prev.turn} -> T{curr.turn}")

    prev_entities: Dict[str, Entity] = {e.id: e for e in [*prev.allies, *prev.enemies]}
    curr_entities: Dict[str, Entity] = {e.id: e for e in [*curr.allies, *curr.enemies]}

    for entity_id, curr_ent in curr_entities.items():
        prev_ent = prev_entities.get(entity_id)
        if prev_ent is None:
            events.append(f"{curr_ent.name} ({curr_ent.side}) entered battle (HP {curr_ent.hp}/{curr_ent.max_hp})")
            continue

        hp_delta = curr_ent.hp - prev_ent.hp
        if hp_delta < 0:
            if curr_ent.hp <= 0 and prev_ent.hp > 0:
                events.append(f"{curr_ent.name} took {-hp_delta} damage and was defeated")
            else:
                events.append(
                    f"{curr_ent.name} took {-hp_delta} damage (HP {curr_ent.hp}/{curr_ent.max_hp})"
                )
        elif hp_delta > 0:
            events.append(
                f"{curr_ent.name} recovered +{hp_delta} HP (HP {curr_ent.hp}/{curr_ent.max_hp})"
            )

        shield_delta = curr_ent.shield - prev_ent.shield
        if shield_delta > 0:
            events.append(f"{curr_ent.name} gained +{shield_delta} shield (now {curr_ent.shield})")
        elif shield_delta < 0:
            if curr_ent.shield == 0:
                events.append(f"{curr_ent.name}'s shield was broken")
            else:
                events.append(f"{curr_ent.name}'s shield dropped by {-shield_delta} (now {curr_ent.shield})")

        prev_buffs = set(prev_ent.buffs)
        curr_buffs = set(curr_ent.buffs)
        added_buffs = sorted(curr_buffs - prev_buffs)
        removed_buffs = sorted(prev_buffs - curr_buffs)
        if added_buffs:
            events.append(f"{curr_ent.name} gained status: {', '.join(added_buffs)}")
        if removed_buffs:
            events.append(f"{curr_ent.name} lost status: {', '.join(removed_buffs)}")

        if curr_ent.intent != prev_ent.intent and curr_ent.intent:
            events.append(f"{curr_ent.name} intent changed to: {curr_ent.intent}")

    for entity_id, prev_ent in prev_entities.items():
        if entity_id not in curr_entities:
            events.append(f"{prev_ent.name} left the battlefield")

    return events
