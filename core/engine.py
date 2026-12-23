"""Core battle execution engine implementing Observe -> Diff -> Enrich -> Plan/Think -> Validate/Retry -> Act."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, List, Optional, Tuple

from adapters.base import BaseAdapter
from core.config import EngineConfig, KnowledgeConfig
from core.knowledge import KnowledgeProvider
from core.protocol import ActionCommand, BattleState, diff_battle_states
from core.router import DecisionRouter, LLMDecisionClient, RouteDecision, RouteKind
from core.usage import TokenUsage, UsageTracker


@dataclass
class StepResult:
    """Outcome summary of a single engine decision-and-execution step."""

    battle_id: str
    turn: int
    route: RouteKind
    model: Optional[str]
    route_reason: str
    command: ActionCommand
    executed: bool
    retries_used: int = 0
    used_fallback: bool = False
    from_plan_queue: bool = False
    usage: Optional[TokenUsage] = None
    cost_usd: float = 0.0
    error: Optional[str] = None


class BattleEngine:
    """Orchestrates polling, state diffing, knowledge enrichment, turn-plan batching, guardrails, and execution."""

    def __init__(
        self,
        adapter: BaseAdapter,
        router: DecisionRouter,
        config: Optional[EngineConfig] = None,
        llm_client: Optional[LLMDecisionClient] = None,
        knowledge_provider: Optional[KnowledgeProvider] = None,
        knowledge_config: Optional[KnowledgeConfig] = None,
        usage_tracker: Optional[UsageTracker] = None,
        on_step: Optional[Callable[[BattleState, StepResult], None]] = None,
    ) -> None:
        self.adapter = adapter
        self.router = router
        self.config = config or EngineConfig()
        self.llm_client = llm_client or router.llm_client
        self.knowledge_provider = (
            knowledge_provider
            if knowledge_provider is not None
            else adapter.get_knowledge_provider(knowledge_config)
        )
        self.usage_tracker = usage_tracker or UsageTracker()
        self.on_step = on_step

        self._prev_state: Optional[BattleState] = None
        self._event_history: List[str] = []
        self._planned_queue: Deque[ActionCommand] = deque()
        self._planned_turn_key: Optional[Tuple[str, int]] = None
        self._planned_route: Optional[RouteDecision] = None
        self._last_fingerprint: Optional[str] = None
        self._stall_count: int = 0
        self.halt_reason: Optional[str] = None
        self._paused: bool = False
        self._stop_requested: bool = False

    @property
    def is_paused(self) -> bool:
        return self._paused

    def set_paused(self, paused: bool) -> None:
        self._paused = paused

    def toggle_pause(self) -> bool:
        self._paused = not self._paused
        return self._paused

    def stop(self) -> None:
        self._stop_requested = True

    def reset_history(self) -> None:
        self._prev_state = None
        self._event_history.clear()
        self._planned_queue.clear()
        self._planned_turn_key = None
        self._planned_route = None
        self._last_fingerprint = None
        self._stall_count = 0
        self.halt_reason = None

    @staticmethod
    def _extract_new_events(prev_events: List[str], curr_events: List[str]) -> List[str]:
        """Extract only newly appended events from an adapter's sliding event window."""
        if not prev_events:
            return list(curr_events)
        max_overlap = min(len(prev_events), len(curr_events))
        for k in range(max_overlap, 0, -1):
            if prev_events[-k:] == curr_events[:k]:
                return list(curr_events[k:])
        return list(curr_events)

    def _merge_events(self, raw_state: BattleState) -> BattleState:
        """Merge adapter-provided events with automatic frame-to-frame diff events."""
        same_battle = self._prev_state is not None and self._prev_state.battle_id == raw_state.battle_id
        if not same_battle:
            self._event_history.clear()

        diff_events = diff_battle_states(self._prev_state, raw_state)
        prev_raw_events = self._prev_state.recent_events if same_battle and self._prev_state else []
        new_adapter_events = self._extract_new_events(prev_raw_events, raw_state.recent_events)

        for event in [*diff_events, *new_adapter_events]:
            clean = event.strip()
            if clean and (not self._event_history or self._event_history[-1] != clean):
                self._event_history.append(clean)

        max_events = self.config.max_recent_events
        if max_events > 0:
            self._event_history = self._event_history[-max_events:]
        else:
            self._event_history.clear()

        return raw_state.model_copy(update={"recent_events": list(self._event_history)})

    def _check_stall(self, raw_state: BattleState) -> Optional[str]:
        """Detect stuck game screens/modals where actions stop mutating battle state."""
        curr_fp = raw_state.state_fingerprint()
        if self._last_fingerprint is not None and curr_fp == self._last_fingerprint:
            self._stall_count += 1
        else:
            self._stall_count = 0

        if self._stall_count >= self.config.max_stalled_steps:
            return (
                f"Stall detected: battle state unchanged for {self._stall_count} consecutive steps "
                "(possible popup/stuck UI). Halting to prevent infinite API loop."
            )
        return None

    def _pop_valid_planned_command(self, state: BattleState) -> Optional[ActionCommand]:
        """Pop the next queued turn-plan step if still legal against live state; otherwise invalidate queue."""
        turn_key = (state.battle_id, state.turn)
        if self._planned_turn_key != turn_key:
            self._planned_queue.clear()
            self._planned_turn_key = None
            self._planned_route = None
            return None

        if not self._planned_queue:
            return None

        candidate = self._planned_queue.popleft()
        if state.validate_command(candidate) is None:
            return candidate

        # Live battle diverged from plan (e.g., target died early) -> discard remainder and re-plan cleanly
        self._planned_queue.clear()
        self._planned_turn_key = None
        self._planned_route = None
        return None

    def _choose_command(
        self,
        state: BattleState,
        route_decision: RouteDecision,
    ) -> Tuple[ActionCommand, int, bool, Optional[TokenUsage], float, Optional[str]]:
        """Produce a validated ActionCommand (optionally queuing remaining same-turn plan steps)."""
        if route_decision.route == "heuristic":
            try:
                cmd = self.router.heuristic_policy.decide(state)
                validation_error = state.validate_command(cmd)
                if validation_error is None:
                    return cmd, 0, False, None, 0.0, None
                return (
                    self._safe_fallback(state, f"Heuristic produced invalid command: {validation_error}"),
                    0,
                    True,
                    None,
                    0.0,
                    validation_error,
                )
            except Exception as err:
                return self._safe_fallback(state, f"Heuristic raised error: {err}"), 0, True, None, 0.0, str(err)

        assert self.llm_client is not None
        assert route_decision.model is not None

        feedback: List[str] = []
        last_error: Optional[str] = None
        max_attempts = 1 + self.config.max_retries
        game_rules = self.adapter.get_game_rules()

        use_turn_plan = (
            self.config.enable_turn_plan
            and self.adapter.supports_turn_plan()
            and callable(getattr(self.llm_client, "decide_plan_with_usage", None))
        )
        decide_with_usage_fn = getattr(self.llm_client, "decide_with_usage", None)

        agg_prompt = 0
        agg_completion = 0
        agg_cached = 0
        agg_estimated = False
        agg_cost = 0.0
        recorded_any_usage = False

        for attempt in range(max_attempts):
            try:
                queued_tail: List[ActionCommand] = []
                call_usage: Optional[TokenUsage] = None

                if use_turn_plan:
                    plan, call_usage = self.llm_client.decide_plan_with_usage(  # type: ignore[attr-defined]
                        state=state,
                        model=route_decision.model,
                        game_rules=game_rules,
                        retry_feedback=feedback if feedback else None,
                        max_plan_steps=self.config.max_plan_steps,
                    )
                    cmd = plan.steps[0]
                    queued_tail = list(plan.steps[1 : self.config.max_plan_steps])
                elif callable(decide_with_usage_fn):
                    cmd, call_usage = decide_with_usage_fn(
                        state=state,
                        model=route_decision.model,
                        game_rules=game_rules,
                        retry_feedback=feedback if feedback else None,
                    )
                else:
                    cmd = self.llm_client.decide(
                        state=state,
                        model=route_decision.model,
                        game_rules=game_rules,
                        retry_feedback=feedback if feedback else None,
                    )

                if call_usage is not None:
                    recorded_any_usage = True
                    agg_prompt += call_usage.prompt_tokens
                    agg_completion += call_usage.completion_tokens
                    agg_cached += call_usage.cached_tokens
                    agg_estimated = agg_estimated or call_usage.estimated
                    agg_cost += self.usage_tracker.record(route_decision.model, call_usage)
            except Exception as err:
                last_error = f"Attempt {attempt + 1} LLM/parse failure: {err}"
                feedback.append(last_error)
                continue

            validation_error = state.validate_command(cmd)
            if validation_error is None:
                if queued_tail:
                    self._planned_queue = deque(queued_tail)
                    self._planned_turn_key = (state.battle_id, state.turn)
                    self._planned_route = route_decision
                total_usage = (
                    TokenUsage(
                        prompt_tokens=agg_prompt,
                        completion_tokens=agg_completion,
                        cached_tokens=agg_cached,
                        total_tokens=agg_prompt + agg_completion,
                        estimated=agg_estimated,
                    )
                    if recorded_any_usage
                    else None
                )
                return cmd, attempt, False, total_usage, agg_cost, None

            last_error = validation_error
            feedback.append(
                f"Attempt {attempt + 1} returned action_id={cmd.action_id!r}, "
                f"target_id={cmd.target_id!r}: {validation_error}"
            )

        total_usage = (
            TokenUsage(
                prompt_tokens=agg_prompt,
                completion_tokens=agg_completion,
                cached_tokens=agg_cached,
                total_tokens=agg_prompt + agg_completion,
                estimated=agg_estimated,
            )
            if recorded_any_usage
            else None
        )
        fallback_cmd = self._safe_fallback(
            state,
            f"LLM failed after {max_attempts} attempts ({last_error}); executing safe fallback.",
        )
        return fallback_cmd, self.config.max_retries, True, total_usage, agg_cost, last_error

    def _safe_fallback(self, state: BattleState, reason: str) -> ActionCommand:
        """Select a guaranteed-legal safe fallback command."""
        adapter_fallback = self.adapter.get_fallback_action(state)
        if adapter_fallback is not None and state.validate_command(adapter_fallback) is None:
            return adapter_fallback.model_copy(
                update={"reasoning": f"[Fallback] {reason} -> {adapter_fallback.reasoning}"}
            )

        try:
            heuristic_cmd = self.router.heuristic_policy.decide(state)
            if state.validate_command(heuristic_cmd) is None:
                return heuristic_cmd.model_copy(
                    update={"reasoning": f"[Fallback] {reason} -> {heuristic_cmd.reasoning}"}
                )
        except Exception:
            pass

        usable = state.usable_actions()
        if not usable:
            raise RuntimeError("No usable actions available in BattleState for fallback.")

        preferred = next(
            (a for a in usable if a.category == "attack"),
            next((a for a in usable if a.category == "end_turn"), usable[0]),
        )
        target_id = preferred.valid_targets[0] if preferred.valid_targets else None
        return ActionCommand(
            reasoning=f"[Fallback] {reason} -> using {preferred.name}.",
            action_id=preferred.action_id,
            target_id=target_id,
        )

    def step(self) -> Optional[StepResult]:
        """Run one Observe -> Guardrails -> Diff/Enrich -> Plan/Think -> Validate -> Act cycle."""
        if not self.adapter.is_in_battle():
            self._planned_queue.clear()
            self._planned_turn_key = None
            return None

        raw_state = self.adapter.read_state()

        # 1. Stall / infinite-loop circuit breaker (before any LLM call)
        stall_msg = self._check_stall(raw_state)
        if stall_msg is not None:
            self.halt_reason = stall_msg
            self._stop_requested = True
            self._planned_queue.clear()
            return None

        enriched_state = self._merge_events(raw_state)
        if self.knowledge_provider is not None:
            enriched_state = self.knowledge_provider.enrich_state(enriched_state)

        # 2. Reuse a still-valid queued Turn Plan step with 0 LLM calls
        queued_cmd = self._pop_valid_planned_command(enriched_state)
        if queued_cmd is not None:
            route_decision = self._planned_route or RouteDecision(
                route="smart_llm" if enriched_state.is_boss_battle else "fast_llm",
                reason="Continuing validated Turn Plan",
            )
            self.usage_tracker.record_plan_reuse()
            cmd = queued_cmd
            retries_used = 0
            used_fallback = False
            from_plan_queue = True
            usage = None
            cost_usd = 0.0
            error = None
        else:
            route_decision = self.router.select_route(enriched_state)

            # 3. Budget circuit breaker (checked before invoking LLM)
            if route_decision.route in ("fast_llm", "smart_llm"):
                budget_msg = self.usage_tracker.check_budget(
                    max_cost_usd=self.config.max_session_cost_usd,
                    max_tokens=self.config.max_session_tokens,
                )
                if budget_msg is not None:
                    self.halt_reason = budget_msg
                    self._stop_requested = True
                    return None

            cmd, retries_used, used_fallback, usage, cost_usd, error = self._choose_command(
                enriched_state, route_decision
            )
            from_plan_queue = False

        executed = self.adapter.execute(cmd)

        action_obj = enriched_state.get_action(cmd.action_id)
        action_label = action_obj.name if action_obj else cmd.action_id
        target_suffix = f" -> {cmd.target_id}" if cmd.target_id else ""
        self._event_history.append(f"[T{enriched_state.turn}] Executed {action_label}{target_suffix}")
        if self.config.max_recent_events > 0:
            self._event_history = self._event_history[-self.config.max_recent_events :]

        self._prev_state = raw_state
        self._last_fingerprint = raw_state.state_fingerprint()

        result = StepResult(
            battle_id=enriched_state.battle_id,
            turn=enriched_state.turn,
            route=route_decision.route,
            model=route_decision.model,
            route_reason=route_decision.reason,
            command=cmd,
            executed=executed,
            retries_used=retries_used,
            used_fallback=used_fallback,
            from_plan_queue=from_plan_queue,
            usage=usage,
            cost_usd=cost_usd,
            error=error,
        )

        if self.on_step is not None:
            self.on_step(enriched_state, result)

        return result

    def run_loop(
        self,
        max_steps: Optional[int] = None,
        wait_when_idle: bool = True,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> List[StepResult]:
        """Continuously run battle steps until stopped, halted by guardrail, max_steps reached, or battle ends."""
        results: List[StepResult] = []
        self._stop_requested = False
        self.halt_reason = None

        while not self._stop_requested:
            if max_steps is not None and len(results) >= max_steps:
                break

            if self._paused:
                if not wait_when_idle:
                    break
                sleep_fn(self.config.poll_interval_seconds)
                continue

            if not self.adapter.is_in_battle():
                if not wait_when_idle:
                    break
                sleep_fn(self.config.poll_interval_seconds)
                continue

            result = self.step()
            if result is not None:
                results.append(result)
                if self.config.action_delay_seconds > 0:
                    sleep_fn(self.config.action_delay_seconds)

        return results
