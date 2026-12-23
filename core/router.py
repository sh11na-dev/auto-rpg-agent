"""Decision routing and fast local heuristic battle policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Literal, Optional, Protocol

from core.config import RoutingConfig
from core.protocol import ActionCommand, AvailableAction, BattleState, Entity

RouteKind = Literal["heuristic", "fast_llm", "smart_llm"]


class LLMDecisionClient(Protocol):
    """Minimal protocol required from an LLM client for routing."""

    def is_configured(self) -> bool:
        ...

    def decide(
        self,
        state: BattleState,
        model: str,
        game_rules: str = "",
        retry_feedback: Optional[List[str]] = None,
    ) -> ActionCommand:
        ...


@dataclass(frozen=True)
class RouteDecision:
    route: RouteKind
    model: Optional[str] = None
    reason: str = ""


class HeuristicPolicy:
    """Fast, zero-token tactical heuristic policy for standard battles and fallback.

    Designed to play turn-based and Rance 10-style AP/Combo/Barrier battles sensibly:
    1. Emergency heal or defensive barrier when party HP is low or boss is charging.
    2. Break enemy barriers or interrupt charging bosses when suitable tools are usable.
    3. Use 0-AP combo builders / buffs before spending AP on high-impact attacks.
    4. Spend AP efficiently (AoE vs multi-target, finish low-HP or charging threats).
    5. End turn cleanly when no productive actions remain.
    """

    CHARGE_KEYWORDS = ("蓄力中", "充能完成", "即将释放", "charging", "ultimate ready")
    BARRIER_KEYWORDS = ("壁障", "护盾", "无效", "减伤", "barrier", "shield", "immune")

    def decide(self, state: BattleState) -> ActionCommand:
        usable = state.usable_actions()
        if not usable:
            raise ValueError("BattleState has no usable actions")

        end_turn_action = self._find_end_turn(usable)
        non_end_actions = [a for a in usable if a.category != "end_turn"]
        if not non_end_actions:
            assert end_turn_action is not None
            return ActionCommand(
                reasoning="No usable combat actions left; ending turn.",
                action_id=end_turn_action.action_id,
                target_id=None,
            )

        alive_enemies = [e for e in state.enemies if e.is_alive]
        alive_allies = [a for a in state.allies if a.is_alive]
        min_ally_ratio = min((a.hp_ratio for a in alive_allies), default=1.0)
        charging_enemies = [e for e in alive_enemies if self._is_charging(e)]
        party_buffs_text = " ".join(b for a in alive_allies for b in a.buffs)
        has_defense_buff = any(k in party_buffs_text.lower() for k in self.BARRIER_KEYWORDS)
        has_attack_buff = any(k in party_buffs_text.lower() for k in ("军师", "增伤", "攻击提升", "atk_up"))

        # 1. Emergency heal when ally/party HP is critical
        if min_ally_ratio < 0.45:
            heal = self._pick_best_action(non_end_actions, categories=("heal",))
            if heal is not None:
                return self._build_command(
                    heal,
                    state,
                    f"Ally HP is low ({min_ally_ratio:.0%}); prioritizing recovery with {heal.name}.",
                )

        # 2. Interrupt / stun actively charging enemy first if available
        if charging_enemies:
            interrupt = self._pick_matching_action(
                non_end_actions,
                predicate=lambda a: (
                    a.category == "debuff"
                    and (
                        bool(a.extra.get("interrupts"))
                        or any(k in (a.name + a.description).lower() for k in ("麻痹", "冲击", "打断", "眩晕", "stun", "interrupt"))
                    )
                    and (not a.valid_targets or any(e.id in a.valid_targets for e in charging_enemies))
                ),
            )
            if interrupt is not None:
                target = self._pick_preferred_target(interrupt, charging_enemies, alive_enemies)
                return ActionCommand(
                    reasoning=f"Interrupting charging enemy with {interrupt.name}.",
                    action_id=interrupt.action_id,
                    target_id=target,
                )

        # 3. Defensive barrier/support when an enemy is charging and we have no barrier up
        if charging_enemies and not has_defense_buff:
            defensive = self._pick_matching_action(
                non_end_actions,
                predicate=lambda a: (
                    a.category == "support"
                    and (
                        bool(a.extra.get("grants_barrier"))
                        or any(k in (a.name + a.description).lower() for k in self.BARRIER_KEYWORDS)
                    )
                ),
            )
            if defensive is not None:
                return self._build_command(
                    defensive,
                    state,
                    f"{charging_enemies[0].name} is charging ({charging_enemies[0].intent}); raising defense with {defensive.name}.",
                )

        # 4. 0-AP combo builders / non-redundant buffs first (only in AP/Combo systems like Rance 10)
        has_ap_system = "AP" in state.resources or "combo" in state.resources
        if has_ap_system:
            free_actions = [
                a
                for a in non_end_actions
                if self._ap_cost(a) == 0
                and a.category in ("support", "debuff", "attack", "magic")
                and not a.extra.get("is_guard")
                and not (a.extra.get("grants_attack_buff") and has_attack_buff)
            ]
            if free_actions:
                free_support = self._pick_matching_action(
                    free_actions,
                    predicate=lambda a: a.category in ("support", "debuff") and not a.extra.get("grants_barrier"),
                )
                chosen_free = free_support or free_actions[0]
                return self._build_command(
                    chosen_free,
                    state,
                    f"Executing 0-AP action {chosen_free.name} first to build combo/advantage.",
                )

        # 5. Break barrier/shield on living enemies (prioritize enemies with damage-reduction barriers / highest max HP)
        shielded_enemies = [e for e in alive_enemies if self._has_barrier(e)]
        if shielded_enemies:
            breaker = self._pick_matching_action(
                non_end_actions,
                predicate=lambda a: (
                    bool(a.extra.get("breaks_barrier"))
                    or any(k in (a.name + a.description).lower() for k in ("破防", "破盾", "解除", "驱散", "break", "dispel"))
                ),
            )
            if breaker is not None:
                valid_shielded = [e for e in shielded_enemies if not breaker.valid_targets or e.id in breaker.valid_targets]
                if valid_shielded:
                    target_entity = max(
                        valid_shielded,
                        key=lambda e: (any("壁障" in b or "barrier" in b.lower() for b in e.buffs), e.max_hp),
                    )
                    return ActionCommand(
                        reasoning=f"Breaking {target_entity.name}'s barrier/shield with {breaker.name}.",
                        action_id=breaker.action_id,
                        target_id=target_entity.id if breaker.valid_targets else None,
                    )

        # 6. Moderate heal when party HP < 65% and charging threat exists
        if min_ally_ratio < 0.65 and charging_enemies:
            heal = self._pick_best_action(non_end_actions, categories=("heal",))
            if heal is not None:
                return self._build_command(
                    heal,
                    state,
                    f"Preparing for incoming heavy attack at {min_ally_ratio:.0%} HP using {heal.name}.",
                )

        # 7. Offensive attack / magic selection
        offensive = [a for a in non_end_actions if a.category in ("attack", "magic")]
        if offensive:
            # Prefer AoE when 2+ enemies are alive
            if len(alive_enemies) >= 2:
                aoe = [a for a in offensive if not a.valid_targets or a.extra.get("is_aoe")]
                if aoe:
                    best_aoe = max(aoe, key=self._offense_score)
                    return self._build_command(
                        best_aoe,
                        state,
                        f"Multiple enemies ({len(alive_enemies)}) active; using AoE skill {best_aoe.name}.",
                    )

            best_atk = max(offensive, key=self._offense_score)
            return self._build_command(
                best_atk,
                state,
                f"Attacking priority target with {best_atk.name}.",
            )

        # 8. End turn rather than wasting barrier/buffs unnecessarily
        if end_turn_action is not None:
            return ActionCommand(
                reasoning="No high-value actions left; ending turn to preserve resources.",
                action_id=end_turn_action.action_id,
                target_id=None,
            )

        fallback = non_end_actions[0]
        return self._build_command(fallback, state, f"Executing remaining usable action {fallback.name}.")

    @staticmethod
    def _ap_cost(action: AvailableAction) -> int:
        return int(action.cost.get("AP", sum(action.cost.values()) if action.cost else 0))

    @classmethod
    def _offense_score(cls, action: AvailableAction) -> tuple[float, int]:
        power = float(action.extra.get("power", 1.0))
        cost = cls._ap_cost(action)
        return (power, cost)

    @classmethod
    def _is_charging(cls, entity: Entity) -> bool:
        if "charging" in entity.extra:
            return bool(entity.extra["charging"])
        text = f"{entity.intent or ''} {' '.join(entity.buffs)}".lower()
        return any(k in text for k in cls.CHARGE_KEYWORDS)

    @classmethod
    def _has_barrier(cls, entity: Entity) -> bool:
        if entity.shield > 0:
            return True
        text = " ".join(entity.buffs).lower()
        return any(k in text for k in cls.BARRIER_KEYWORDS)

    @staticmethod
    def _find_end_turn(actions: List[AvailableAction]) -> Optional[AvailableAction]:
        for action in actions:
            if action.category == "end_turn" or action.action_id in ("end_turn", "pass"):
                return action
        return None

    @staticmethod
    def _pick_best_action(
        actions: List[AvailableAction],
        categories: tuple[str, ...],
    ) -> Optional[AvailableAction]:
        candidates = [a for a in actions if a.category in categories]
        if not candidates:
            return None
        return max(candidates, key=lambda a: float(a.extra.get("power", 1.0)))

    @staticmethod
    def _pick_matching_action(
        actions: List[AvailableAction],
        predicate: Callable[[AvailableAction], bool],
    ) -> Optional[AvailableAction]:
        for action in actions:
            if predicate(action):
                return action
        return None

    def _build_command(self, action: AvailableAction, state: BattleState, reasoning: str) -> ActionCommand:
        target_id: Optional[str] = None
        if action.valid_targets:
            if action.category in ("heal", "support"):
                alive_allies = [a for a in state.allies if a.id in action.valid_targets]
                if alive_allies:
                    lowest_ally = min(alive_allies, key=lambda a: a.hp_ratio)
                    target_id = lowest_ally.id
                else:
                    target_id = action.valid_targets[0]
            else:
                alive_enemies = [e for e in state.enemies if e.is_alive and e.id in action.valid_targets]
                charging = [e for e in alive_enemies if self._is_charging(e)]
                target_id = self._pick_preferred_target(action, charging, alive_enemies)
        return ActionCommand(reasoning=reasoning, action_id=action.action_id, target_id=target_id)

    @staticmethod
    def _pick_preferred_target(
        action: AvailableAction,
        preferred: List[Entity],
        fallback_pool: List[Entity],
    ) -> Optional[str]:
        if not action.valid_targets:
            return None
        valid_preferred = [e for e in preferred if e.id in action.valid_targets]
        if valid_preferred:
            return min(valid_preferred, key=lambda e: e.hp).id
        valid_fallback = [e for e in fallback_pool if e.id in action.valid_targets]
        if valid_fallback:
            # Focus lowest-HP living enemy to eliminate threats faster
            return min(valid_fallback, key=lambda e: e.hp).id
        return action.valid_targets[0]


class DecisionRouter:
    """Routes each battle state to either local heuristic rules or fast/smart LLM."""

    def __init__(
        self,
        routing_config: RoutingConfig,
        fast_model: str,
        smart_model: str,
        llm_client: Optional[LLMDecisionClient] = None,
        heuristic_policy: Optional[HeuristicPolicy] = None,
        allow_heuristic_fallback: bool = True,
    ) -> None:
        self.routing_config = routing_config
        self.fast_model = fast_model
        self.smart_model = smart_model
        self.llm_client = llm_client
        self.heuristic_policy = heuristic_policy or HeuristicPolicy()
        self.allow_heuristic_fallback = allow_heuristic_fallback

    def select_route(self, state: BattleState) -> RouteDecision:
        strategy = self.routing_config.strategy

        if strategy == "heuristic":
            return RouteDecision(route="heuristic", reason="Configured heuristic-only strategy")

        if strategy == "fast_llm":
            desired = RouteDecision(route="fast_llm", model=self.fast_model, reason="Configured fast_llm strategy")
        elif strategy == "smart_llm":
            desired = RouteDecision(route="smart_llm", model=self.smart_model, reason="Configured smart_llm strategy")
        else:
            # auto strategy
            if state.is_boss_battle:
                desired = RouteDecision(
                    route="smart_llm",
                    model=self.smart_model,
                    reason="Boss battle detected -> smart LLM path",
                )
            elif self.routing_config.use_fast_llm_for_normal:
                desired = RouteDecision(
                    route="fast_llm",
                    model=self.fast_model,
                    reason="Normal battle -> fast LLM path",
                )
            else:
                return RouteDecision(
                    route="heuristic",
                    reason="Normal battle -> local heuristic fast path",
                )

        if self.llm_client is None or not self.llm_client.is_configured():
            if self.allow_heuristic_fallback:
                return RouteDecision(
                    route="heuristic",
                    reason=f"{desired.route} requested but LLM is not configured; falling back to local heuristic",
                )
            raise RuntimeError(
                f"Route '{desired.route}' requires a configured LLM client (check API key / config.yaml)."
            )

        return desired
