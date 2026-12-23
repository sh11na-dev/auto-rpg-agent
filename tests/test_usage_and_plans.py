"""Tests for TokenUsage/UsageTracker, compact JSON, Turn Plan batching, budget cap, and stall circuit breaker."""

from types import SimpleNamespace
from typing import List, Optional, Tuple

from adapters.base import BaseAdapter
from adapters.mock_rpg import MockRPGAdapter
from core.config import EngineConfig, LLMConfig, RoutingConfig
from core.engine import BattleEngine
from core.llm_client import OpenAICompatibleLLMClient
from core.protocol import ActionCommand, ActionPlan, AvailableAction, BattleState, Entity
from core.router import DecisionRouter
from core.usage import TokenUsage, UsageTracker, estimate_tokens


class _FakePlanLLM:
    """Fake LLM supporting decide_plan_with_usage and decide_with_usage with explicit TokenUsage."""

    def __init__(self, plans: List[Tuple[ActionPlan, TokenUsage]]) -> None:
        self._plans = list(plans)
        self.plan_calls = 0

    def is_configured(self) -> bool:
        return True

    def decide(self, state: BattleState, model: str, game_rules: str = "", retry_feedback=None) -> ActionCommand:
        plan, _ = self.decide_plan_with_usage(state, model, game_rules, retry_feedback)
        return plan.steps[0]

    def decide_plan_with_usage(
        self,
        state: BattleState,
        model: str,
        game_rules: str = "",
        retry_feedback=None,
        max_plan_steps: int = 6,
    ) -> Tuple[ActionPlan, TokenUsage]:
        self.plan_calls += 1
        return self._plans.pop(0)


class _StuckAdapter(BaseAdapter):
    """Adapter whose execute() never mutates game state (simulating frozen UI / modal popup)."""

    name = "stuck"

    def attach(self) -> bool:
        return True

    def is_in_battle(self) -> bool:
        return True

    def read_state(self) -> BattleState:
        return BattleState(
            battle_id="stuck_1",
            turn=1,
            resources={"AP": 3},
            allies=[Entity(id="a1", name="Hero", side="ally", hp=100, max_hp=100)],
            enemies=[Entity(id="e1", name="Slime", side="enemy", hp=100, max_hp=100)],
            available_actions=[
                AvailableAction(
                    action_id="hit",
                    name="Hit",
                    category="attack",
                    cost={"AP": 1},
                    usable=True,
                    description="Strike",
                    valid_targets=["e1"],
                )
            ],
        )

    def execute(self, cmd: ActionCommand) -> bool:
        return True


def test_compact_prompt_json_significantly_reduces_tokens():
    adapter = MockRPGAdapter(boss_battle=True)
    assert adapter.attach()
    state = adapter.read_state()
    # Mark several skills unusable as happens mid-turn
    mutated_actions = [
        a.model_copy(update={"usable": idx < 3}) for idx, a in enumerate(state.available_actions)
    ]
    mid_state = state.model_copy(update={"available_actions": mutated_actions})

    verbose_json = mid_state.to_prompt_json(compact=False)
    compact_json = mid_state.to_prompt_json(compact=True)

    verbose_tok = estimate_tokens(verbose_json)
    compact_tok = estimate_tokens(compact_json)
    assert compact_tok < verbose_tok * 0.72
    assert '"usable":false' in compact_json


def test_turn_plan_executes_four_steps_with_single_llm_call():
    adapter = MockRPGAdapter(boss_battle=True)
    assert adapter.attach()

    plan_t1 = ActionPlan(
        reasoning="Turn 1 combo: Tactician -> 0AP jab -> break boss barrier -> AoE nuke",
        steps=[
            ActionCommand(reasoning="Buff + combo 1", action_id="skill_tactician", target_id=None),
            ActionCommand(reasoning="0AP combo 2", action_id="skill_0ap_jab", target_id="enemy_guard"),
            ActionCommand(reasoning="Break boss barrier", action_id="skill_breaker", target_id="enemy_boss"),
            ActionCommand(reasoning="AoE burst", action_id="skill_aoe", target_id=None),
        ],
    )
    fake_llm = _FakePlanLLM(
        plans=[(plan_t1, TokenUsage(prompt_tokens=1000, completion_tokens=120, cached_tokens=300))]
    )

    router = DecisionRouter(RoutingConfig(strategy="auto"), "gemini-2.5-flash", "gemini-2.5-pro", llm_client=fake_llm)
    engine = BattleEngine(
        adapter=adapter,
        router=router,
        config=EngineConfig(action_delay_seconds=0.0, enable_turn_plan=True, max_plan_steps=6),
    )

    results = engine.run_loop(max_steps=4, wait_when_idle=False, sleep_fn=lambda _: None)
    assert len(results) == 4
    assert fake_llm.plan_calls == 1
    assert engine.usage_tracker.llm_calls == 1
    assert engine.usage_tracker.plan_steps_reused == 3
    assert results[0].from_plan_queue is False and results[0].usage is not None
    assert all(r.from_plan_queue is True and r.usage is None and r.cost_usd == 0.0 for r in results[1:])
    assert [r.command.action_id for r in results] == [
        "skill_tactician",
        "skill_0ap_jab",
        "skill_breaker",
        "skill_aoe",
    ]


def test_turn_plan_auto_invalidates_and_replans_when_step_becomes_illegal():
    adapter = MockRPGAdapter(boss_battle=True)
    assert adapter.attach()

    # Plan tries to spend 1AP + 2AP + 2AP = 5AP on Turn 1 when only 4AP is available -> step 3 becomes illegal!
    over_budget_plan = ActionPlan(
        reasoning="Over-ambitious plan",
        steps=[
            ActionCommand(reasoning="Break shield (1AP)", action_id="skill_breaker", target_id="enemy_boss"),
            ActionCommand(reasoning="AoE (2AP)", action_id="skill_aoe", target_id=None),
            ActionCommand(reasoning="Needs 2AP but only 1AP left!", action_id="skill_rance_attack", target_id="enemy_boss"),
        ],
    )
    replan = ActionPlan(
        reasoning="Re-planned after step 3 invalidated: end turn cleanly",
        steps=[ActionCommand(reasoning="End turn", action_id="end_turn", target_id=None)],
    )
    fake_llm = _FakePlanLLM(
        plans=[
            (over_budget_plan, TokenUsage(prompt_tokens=900, completion_tokens=90)),
            (replan, TokenUsage(prompt_tokens=920, completion_tokens=40)),
        ]
    )

    router = DecisionRouter(RoutingConfig(strategy="auto"), "gemini-2.5-flash", "gemini-2.5-pro", llm_client=fake_llm)
    engine = BattleEngine(
        adapter=adapter,
        router=router,
        config=EngineConfig(action_delay_seconds=0.0, enable_turn_plan=True),
    )

    results = engine.run_loop(max_steps=3, wait_when_idle=False, sleep_fn=lambda _: None)
    assert len(results) == 3
    assert fake_llm.plan_calls == 2  # Called once for initial plan, once to re-plan when step 3 invalidated
    assert results[2].from_plan_queue is False
    assert results[2].command.action_id == "end_turn"


def test_budget_circuit_breaker_halts_before_overspending():
    adapter = MockRPGAdapter(boss_battle=True)
    assert adapter.attach()

    plan1 = ActionPlan(
        reasoning="Single step",
        steps=[ActionCommand(reasoning="Buff", action_id="skill_tactician", target_id=None)],
    )
    plan2 = ActionPlan(
        reasoning="Should never be called",
        steps=[ActionCommand(reasoning="Jab", action_id="skill_0ap_jab", target_id="enemy_boss")],
    )
    fake_llm = _FakePlanLLM(
        plans=[
            (plan1, TokenUsage(prompt_tokens=1200, completion_tokens=100)),
            (plan2, TokenUsage(prompt_tokens=1200, completion_tokens=100)),
        ]
    )

    router = DecisionRouter(RoutingConfig(strategy="auto"), "gemini-2.5-flash", "gemini-2.5-pro", llm_client=fake_llm)
    engine = BattleEngine(
        adapter=adapter,
        router=router,
        config=EngineConfig(
            action_delay_seconds=0.0,
            max_session_tokens=1000,  # Crossed right after call #1 (1300 >= 1000)
        ),
    )

    results = engine.run_loop(max_steps=5, wait_when_idle=False, sleep_fn=lambda _: None)
    assert len(results) == 1
    assert fake_llm.plan_calls == 1
    assert engine.halt_reason is not None and "budget reached" in engine.halt_reason.lower()


def test_stall_circuit_breaker_halts_on_unchanged_battle_state():
    adapter = _StuckAdapter()
    router = DecisionRouter(RoutingConfig(strategy="heuristic"), "fast", "smart")
    engine = BattleEngine(
        adapter=adapter,
        router=router,
        config=EngineConfig(action_delay_seconds=0.0, max_stalled_steps=3),
    )

    results = engine.run_loop(max_steps=10, wait_when_idle=False, sleep_fn=lambda _: None)
    # Executes step 1 (sets baseline), steps 2 & 3 (stall=1, stall=2), halts on step 4 (stall=3)
    assert len(results) == 3
    assert engine.halt_reason is not None and "stall detected" in engine.halt_reason.lower()


def test_usage_tracker_pricing_with_cached_tokens_and_client_extraction():
    tracker = UsageTracker()
    usage = TokenUsage(prompt_tokens=1_000_000, completion_tokens=100_000, cached_tokens=600_000)
    # gemini-2.5-flash: uncached 0.4M * $0.30 = $0.12; cached 0.6M * $0.075 = $0.045; out 0.1M * $2.50 = $0.25 => $0.415
    cost = tracker.record("gemini-2.5-flash", usage)
    assert abs(cost - 0.415) < 1e-6
    assert "Est. Cost: $0.4150" in tracker.format_summary()

    # Verify OpenAICompatibleLLMClient extracts API usage from response.usage
    adapter = MockRPGAdapter(boss_battle=False)
    adapter.attach()
    state = adapter.read_state()

    class _StubCompletions:
        def parse(self, **kwargs):
            plan = ActionPlan(
                reasoning="Quick combo",
                steps=[ActionCommand(reasoning="Buff", action_id="skill_tactician", target_id=None)],
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(parsed=plan, content=""))],
                usage=SimpleNamespace(
                    prompt_tokens=888,
                    completion_tokens=77,
                    total_tokens=965,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=400),
                ),
            )

    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=_StubCompletions()))
    client = OpenAICompatibleLLMClient(LLMConfig(compact_prompt=True), client=fake_sdk)  # type: ignore[arg-type]
    plan, extracted = client.decide_plan_with_usage(state, model="gemini-2.5-flash")
    assert len(plan.steps) == 1
    assert extracted.prompt_tokens == 888
    assert extracted.completion_tokens == 77
    assert extracted.cached_tokens == 400
    assert extracted.estimated is False
