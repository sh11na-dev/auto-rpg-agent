"""Turn-based text RPG battle simulator inspired by Rance 10 mechanics."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from adapters.base import BaseAdapter
from core.protocol import ActionCommand, AvailableAction, BattleState, Entity

CODEX_PATH = Path(__file__).with_name("codex.json")


@dataclass
class _SimEnemy:
    id: str
    name: str
    hp: int
    max_hp: int
    attack: int
    shield: int = 0
    buffs: List[str] = field(default_factory=list)
    is_boss: bool = False
    charging: bool = False
    charge_cycle: int = 2
    turns_since_charge: int = 0

    @property
    def is_alive(self) -> bool:
        return self.hp > 0

    def current_intent(self) -> str:
        if not self.is_alive:
            return "已击破"
        if "麻痹" in self.buffs:
            return "麻痹中（本回合无法行动）"
        if self.charging:
            return f"蓄力中：下回合释放毁灭大招（预计 {int(self.attack * 2.4)} 伤害）"
        if self.is_boss and self.turns_since_charge + 1 >= self.charge_cycle:
            return "准备蓄力大招"
        return f"常规攻击（预计 {self.attack} 伤害）"


class MockRPGAdapter(BaseAdapter):
    """Self-contained Rance 10-style battle simulator for Phase 1 end-to-end verification."""

    name = "mock_rpg"

    def __init__(self, boss_battle: bool = False, codex_path: Optional[Path] = None) -> None:
        self.boss_battle = boss_battle
        self.codex_path = codex_path or CODEX_PATH
        self._codex: Dict[str, Any] = {}
        self._skills_by_id: Dict[str, Dict[str, Any]] = {}

        self.battle_id = "mock_boss_01" if boss_battle else "mock_normal_01"
        self.turn = 1
        self.max_ap = 8
        self.ap = 4 if boss_battle else 3
        self.combo = 0

        # Rance 10-style shared party HP pool
        self.party_max_hp = 1600 if boss_battle else 1200
        self.party_hp = self.party_max_hp
        self.party_shield = 0
        self.party_buffs: List[str] = []

        self._enemies: List[_SimEnemy] = []
        self._remaining_uses: Dict[str, int] = {}
        self._used_this_turn: Dict[str, int] = {}
        self._recent_events: List[str] = []
        self._attached = False
        self.outcome: Literal["ongoing", "victory", "defeat"] = "ongoing"

    def attach(self) -> bool:
        self._codex = json.loads(self.codex_path.read_text(encoding="utf-8"))
        self._skills_by_id = {s["action_id"]: s for s in self._codex["skills"]}
        self._reset_battle()
        self._attached = True
        return True

    def _reset_battle(self) -> None:
        self.turn = 1
        self.ap = 4 if self.boss_battle else 3
        self.combo = 0
        self.party_hp = self.party_max_hp
        self.party_shield = 0
        self.party_buffs = []
        self.outcome = "ongoing"
        self._recent_events = [
            f"战斗开始：{'魔人精英战' if self.boss_battle else '遭遇普通魔物部队'}！"
        ]
        self._remaining_uses = {
            sid: int(spec["max_uses"]) for sid, spec in self._skills_by_id.items()
        }
        self._used_this_turn = {sid: 0 for sid in self._skills_by_id}

        if self.boss_battle:
            self._enemies = [
                _SimEnemy(
                    id="enemy_boss",
                    name="魔人·巴博拉(模拟)",
                    hp=2200,
                    max_hp=2200,
                    attack=320,
                    shield=300,
                    buffs=["物理壁障"],
                    is_boss=True,
                    charging=False,
                    charge_cycle=2,
                    turns_since_charge=1,
                ),
                _SimEnemy(
                    id="enemy_guard",
                    name="魔人亲卫兵",
                    hp=700,
                    max_hp=700,
                    attack=160,
                    shield=120,
                ),
            ]
        else:
            self._enemies = [
                _SimEnemy(
                    id="enemy_goblin",
                    name="重装哥布林",
                    hp=580,
                    max_hp=580,
                    attack=150,
                    shield=100,
                    buffs=["物理壁障"],
                ),
                _SimEnemy(
                    id="enemy_mage",
                    name="魔物术士",
                    hp=460,
                    max_hp=460,
                    attack=170,
                ),
            ]

    def get_game_rules(self) -> str:
        return str(self._codex.get("game_rules", ""))

    def get_codex_path(self) -> Optional[Path]:
        return self.codex_path

    def supports_turn_plan(self) -> bool:
        return True

    def is_in_battle(self) -> bool:
        return self._attached and self.outcome == "ongoing"

    def read_state(self) -> BattleState:
        if not self._attached:
            raise RuntimeError("Adapter must call attach() before read_state().")

        allies = [
            Entity(
                id="ally_party",
                name="兰斯魔人讨伐队(全队共享HP)",
                side="ally",
                hp=self.party_hp,
                max_hp=self.party_max_hp,
                shield=self.party_shield,
                buffs=list(self.party_buffs),
                extra={"combo": self.combo},
            )
        ]

        enemies = [
            Entity(
                id=e.id,
                name=e.name,
                side="enemy",
                hp=e.hp,
                max_hp=e.max_hp,
                shield=e.shield,
                buffs=list(e.buffs),
                intent=e.current_intent(),
                extra={"is_boss": e.is_boss, "charging": e.charging},
            )
            for e in self._enemies
        ]

        alive_enemy_ids = [e.id for e in self._enemies if e.is_alive]
        actions: List[AvailableAction] = []

        for spec in self._codex["skills"]:
            sid = spec["action_id"]
            ap_cost = int(spec["ap_cost"])
            remaining = self._remaining_uses[sid]
            used_now = self._used_this_turn[sid]
            per_turn_limit = int(spec.get("per_turn_limit", 1))
            usable = (
                self.outcome == "ongoing"
                and self.ap >= ap_cost
                and remaining > 0
                and used_now < per_turn_limit
            )
            valid_targets = alive_enemy_ids if spec.get("target_type") == "single_enemy" else []
            if spec.get("target_type") == "single_enemy" and not valid_targets:
                usable = False

            actions.append(
                AvailableAction(
                    action_id=sid,
                    name=spec["name"],
                    category=spec["category"],
                    cost={"AP": ap_cost},
                    remaining_uses=None if sid == "end_turn" else remaining,
                    usable=usable,
                    description=spec["description"],
                    valid_targets=valid_targets,
                    extra=dict(spec.get("extra", {})),
                )
            )

        combo_pct = self.combo * 15
        extra_context = (
            f"当前连击 Combo={self.combo}（攻击伤害 +{combo_pct}%）；"
            f"我方支援状态：{', '.join(self.party_buffs) if self.party_buffs else '无'}。"
        )

        return BattleState(
            battle_id=self.battle_id,
            turn=self.turn,
            is_boss_battle=self.boss_battle,
            resources={"AP": self.ap, "max_AP": self.max_ap, "combo": self.combo},
            allies=allies,
            enemies=enemies,
            available_actions=actions,
            recent_events=list(self._recent_events[-6:]),
            extra_context=extra_context,
        )

    def execute(self, cmd: ActionCommand) -> bool:
        if not self.is_in_battle():
            return False

        state = self.read_state()
        err = state.validate_command(cmd)
        if err is not None:
            self._recent_events.append(f"执行被拒绝：{err}")
            return False

        spec = self._skills_by_id[cmd.action_id]
        ap_cost = int(spec["ap_cost"])

        if cmd.action_id == "end_turn":
            self._recent_events.append(f"[T{self.turn}] 我方结束回合。")
            self._run_enemy_turn()
            return True

        self.ap -= ap_cost
        self._remaining_uses[cmd.action_id] -= 1
        self._used_this_turn[cmd.action_id] += 1

        if cmd.action_id == "skill_tactician":
            if "军师(+25%伤)" not in self.party_buffs:
                self.party_buffs.append("军师(+25%伤)")
            self.combo += 1
            self._recent_events.append(f"施放「{spec['name']}」，获得军师(+25%伤)，Combo={self.combo}。")
        elif cmd.action_id == "skill_barrier":
            if "物理壁障" not in self.party_buffs:
                self.party_buffs.append("物理壁障")
            self.party_shield += 250
            self.combo += 1
            self._recent_events.append(
                f"施放「{spec['name']}」，展开物理壁障并获得 250 护盾（当前护盾 {self.party_shield}）。"
            )
        elif cmd.action_id == "skill_heal":
            heal_amount = int(self.party_max_hp * float(spec.get("heal_ratio", 0.35)))
            before = self.party_hp
            self.party_hp = min(self.party_max_hp, self.party_hp + heal_amount)
            cleared_poison = False
            if "中毒" in self.party_buffs:
                self.party_buffs.remove("中毒")
                cleared_poison = True
            self.combo += 1
            poison_note = "并清除中毒" if cleared_poison else ""
            self._recent_events.append(
                f"施放「{spec['name']}」，恢复 {self.party_hp - before} HP{poison_note}。"
            )
        elif cmd.action_id == "skill_aoe":
            for enemy in self._enemies:
                if enemy.is_alive:
                    dealt = self._apply_damage_to_enemy(
                        enemy,
                        int(spec["base_damage"]),
                        damage_type=str(spec.get("damage_type", "magic")),
                    )
                    self._recent_events.append(
                        f"「{spec['name']}」命中 {enemy.name} 造成 {dealt} 魔法伤害（剩余 HP {enemy.hp}/{enemy.max_hp}）。"
                    )
            self.combo += 1
        else:
            target = self._find_enemy(cmd.target_id)
            assert target is not None
            if spec.get("extra", {}).get("breaks_barrier"):
                broken_parts: List[str] = []
                if target.shield > 0:
                    target.shield = 0
                    broken_parts.append("护盾")
                if "物理壁障" in target.buffs:
                    target.buffs.remove("物理壁障")
                    broken_parts.append("物理壁障")
                if broken_parts:
                    self._recent_events.append(
                        f"「{spec['name']}」击破了 {target.name} 的 {'+'.join(broken_parts)}！"
                    )

            dealt = self._apply_damage_to_enemy(
                target,
                int(spec.get("base_damage", 100)),
                damage_type=str(spec.get("damage_type", "physical")),
            )

            interrupt_note = ""
            if spec.get("extra", {}).get("interrupts") and target.is_alive:
                if "麻痹" not in target.buffs:
                    target.buffs.append("麻痹")
                if target.charging:
                    target.charging = False
                    if "蓄力中" in target.buffs:
                        target.buffs.remove("蓄力中")
                    interrupt_note = "，成功打断蓄力大招并施加麻痹"
                else:
                    interrupt_note = "，施加麻痹"

            self._recent_events.append(
                f"「{spec['name']}」命中 {target.name} 造成 {dealt} 伤害（剩余 HP {target.hp}/{target.max_hp}）{interrupt_note}。"
            )
            self.combo += 1

        self._check_outcome()
        return True

    def _apply_damage_to_enemy(self, enemy: _SimEnemy, base_damage: int, damage_type: str) -> int:
        multiplier = 1.0 + 0.15 * self.combo
        if "军师(+25%伤)" in self.party_buffs:
            multiplier *= 1.25
        damage = int(round(base_damage * multiplier))
        if damage_type == "physical" and "物理壁障" in enemy.buffs:
            damage = max(1, damage // 2)

        remaining = damage
        if enemy.shield > 0:
            absorbed = min(enemy.shield, remaining)
            enemy.shield -= absorbed
            remaining -= absorbed

        enemy.hp = max(0, enemy.hp - remaining)
        if not enemy.is_alive:
            enemy.charging = False
            enemy.buffs.clear()
        return damage

    def _run_enemy_turn(self) -> None:
        barrier_active = "物理壁障" in self.party_buffs

        for enemy in self._enemies:
            if not enemy.is_alive:
                continue

            if "麻痹" in enemy.buffs:
                enemy.buffs.remove("麻痹")
                self._recent_events.append(f"{enemy.name} 因麻痹跳过本回合行动！")
                continue

            if enemy.charging:
                raw_dmg = int(enemy.attack * 2.4)
                enemy.charging = False
                if "蓄力中" in enemy.buffs:
                    enemy.buffs.remove("蓄力中")
                enemy.turns_since_charge = 0
                actual = self._apply_damage_to_party(raw_dmg, barrier_active)
                self._recent_events.append(
                    f"{enemy.name} 释放毁灭大招！我方承受 {actual} 伤害（剩余 HP {self.party_hp}/{self.party_max_hp}）。"
                )
            elif enemy.is_boss and enemy.turns_since_charge + 1 >= enemy.charge_cycle:
                enemy.charging = True
                if "蓄力中" not in enemy.buffs:
                    enemy.buffs.append("蓄力中")
                self._recent_events.append(f"{enemy.name} 开始高能蓄力，下回合将释放毁灭大招！")
            else:
                enemy.turns_since_charge += 1
                actual = self._apply_damage_to_party(enemy.attack, barrier_active)
                poison_note = ""
                if enemy.id in ("enemy_mage", "enemy_boss") and "中毒" not in self.party_buffs and self.turn % 2 == 1:
                    self.party_buffs.append("中毒")
                    poison_note = "，我方陷入中毒"
                self._recent_events.append(
                    f"{enemy.name} 攻击我方造成 {actual} 伤害（剩余 HP {self.party_hp}/{self.party_max_hp}）{poison_note}。"
                )

            if self.party_hp <= 0:
                break

        # Poison DoT tick at end of enemy turn
        if self.party_hp > 0 and "中毒" in self.party_buffs:
            poison_dmg = int(self.party_max_hp * 0.06)
            self.party_hp = max(0, self.party_hp - poison_dmg)
            self._recent_events.append(
                f"中毒发作扣除 {poison_dmg} HP（剩余 HP {self.party_hp}/{self.party_max_hp}）。"
            )

        # Single-turn defensive barrier expires after enemy turn
        if barrier_active and "物理壁障" in self.party_buffs:
            self.party_buffs.remove("物理壁障")

        self._check_outcome()
        if self.outcome == "ongoing":
            self.turn += 1
            base_ap = 4 if self.boss_battle else 3
            self.ap = min(self.max_ap, base_ap + (self.turn - 1) * 2)
            self.combo = 0
            self._used_this_turn = {sid: 0 for sid in self._skills_by_id}

    def _apply_damage_to_party(self, raw_dmg: int, barrier_active: bool) -> int:
        damage = int(round(raw_dmg * 0.4)) if barrier_active else raw_dmg
        if self.party_shield > 0:
            absorbed = min(self.party_shield, damage)
            self.party_shield -= absorbed
            damage -= absorbed
        self.party_hp = max(0, self.party_hp - damage)
        return damage

    def _find_enemy(self, entity_id: Optional[str]) -> Optional[_SimEnemy]:
        for enemy in self._enemies:
            if enemy.id == entity_id:
                return enemy
        return None

    def _check_outcome(self) -> None:
        if all(not e.is_alive for e in self._enemies):
            self.outcome = "victory"
            self._recent_events.append("战斗胜利！所有敌人均已被击败。")
        elif self.party_hp <= 0:
            self.outcome = "defeat"
            self._recent_events.append("战斗失败！我方全队HP归零。")

    def get_fallback_action(self, state: BattleState) -> Optional[ActionCommand]:
        # Prefer safe 0-AP attack, else end_turn
        jab = state.get_action("skill_0ap_jab")
        if jab and jab.usable and jab.valid_targets:
            return ActionCommand(
                reasoning="Safe adapter fallback: use 0-AP jab.",
                action_id=jab.action_id,
                target_id=jab.valid_targets[0],
            )
        end_turn = state.get_action("end_turn")
        if end_turn and end_turn.usable:
            return ActionCommand(
                reasoning="Safe adapter fallback: end turn.",
                action_id="end_turn",
                target_id=None,
            )
        return None
