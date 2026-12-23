"""Tests for tiered routing, LLM retry self-correction, fallback, multimodal messages, and MockRPG E2E."""

from types import SimpleNamespace
from typing import List, Optional

from adapters.mock_rpg import MockRPGAdapter
from core.config import EngineConfig, LLMConfig, RoutingConfig
from core.engine import BattleEngine
from core.llm_client import OpenAICompatibleLLMClient
from core.protocol import ActionCommand, BattleState
from core.router import DecisionRouter


class _FakeLLMClient:
    """Deterministic fake LLM client for testing routing, retries, and fallback."""

    def __init__(self, responses: List[ActionCommand | Exception]) -> None:
        self._responses = list(responses)
        self.calls: List[dict] = []

    def is_configured(self) -> bool:
        return True

    def decide(
        self,
        state: BattleState,
        model: str,
        game_rules: str = "",
        retry_feedback: Optional[List[str]] = None,
    ) -> ActionCommand:
        self.calls.append(
            {
                "turn": state.turn,
                "model": model,
                "game_rules": game_rules,
                "retry_feedback": list(retry_feedback) if retry_feedback else [],
            }
        )
        if not self._responses:
            raise RuntimeError("No more fake LLM responses")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_mock_rpg_normal_battle_end_to_end_victory():
    adapter = MockRPGAdapter(boss_battle=False)
    assert adapter.attach()

    router = DecisionRouter(
        routing_config=RoutingConfig(strategy="auto", use_fast_llm_for_normal=False),
        fast_model="fast-test",
        smart_model="smart-test",
        llm_client=None,
    )
    engine = BattleEngine(
        adapter=adapter,
        router=router,
        config=EngineConfig(action_delay_seconds=0.0, poll_interval_seconds=0.0),
    )

    results = engine.run_loop(max_steps=40, wait_when_idle=False, sleep_fn=lambda _: None)
    assert len(results) > 0
    assert all(r.route == "heuristic" for r in results)
    assert all(r.executed for r in results)
    assert adapter.outcome == "victory"


def test_mock_rpg_boss_battle_heuristic_victory():
    adapter = MockRPGAdapter(boss_battle=True)
    assert adapter.attach()

    router = DecisionRouter(
        routing_config=RoutingConfig(strategy="heuristic"),
        fast_model="fast-test",
        smart_model="smart-test",
        llm_client=None,
    )
    engine = BattleEngine(
        adapter=adapter,
        router=router,
        config=EngineConfig(action_delay_seconds=0.0, poll_interval_seconds=0.0),
    )

    results = engine.run_loop(max_steps=60, wait_when_idle=False, sleep_fn=lambda _: None)
    assert len(results) > 0
    assert adapter.outcome == "victory"


def test_normal_battle_routes_to_fast_llm_by_default():
    adapter = MockRPGAdapter(boss_battle=False)
    assert adapter.attach()

    fake_llm = _FakeLLMClient(
        responses=[
            ActionCommand(reasoning="Build combo first", action_id="skill_tactician", target_id=None),
        ]
    )

    # Default RoutingConfig() now uses fast_llm for normal battles
    router = DecisionRouter(
        routing_config=RoutingConfig(),
        fast_model="fast-model-default",
        smart_model="smart-model-boss",
        llm_client=fake_llm,
    )
    engine = BattleEngine(
        adapter=adapter,
        router=router,
        config=EngineConfig(action_delay_seconds=0.0),
    )

    result = engine.step()
    assert result is not None
    assert result.route == "fast_llm"
    assert result.model == "fast-model-default"
    assert result.executed is True
    assert result.command.action_id == "skill_tactician"


def test_boss_battle_routes_to_smart_llm_and_retries_illegal_commands():
    adapter = MockRPGAdapter(boss_battle=True)
    assert adapter.attach()

    fake_llm = _FakeLLMClient(
        responses=[
            # Attempt 1: non-existent action_id
            ActionCommand(reasoning="bad id", action_id="not_a_skill", target_id="enemy_boss"),
            # Attempt 2: valid single-target action but invalid target_id
            ActionCommand(reasoning="bad target", action_id="skill_breaker", target_id="ghost_enemy"),
            # Attempt 3: valid action + valid target
            ActionCommand(reasoning="corrected!", action_id="skill_breaker", target_id="enemy_boss"),
        ]
    )

    router = DecisionRouter(
        routing_config=RoutingConfig(strategy="auto"),
        fast_model="fast-model-x",
        smart_model="smart-model-y",
        llm_client=fake_llm,
    )
    engine = BattleEngine(
        adapter=adapter,
        router=router,
        config=EngineConfig(max_retries=2, action_delay_seconds=0.0),
    )

    result = engine.step()
    assert result is not None
    assert result.route == "smart_llm"
    assert result.model == "smart-model-y"
    assert result.retries_used == 2
    assert result.used_fallback is False
    assert result.executed is True
    assert result.command.action_id == "skill_breaker"
    assert result.command.target_id == "enemy_boss"

    # Verify retry feedback was actually passed back to the LLM on attempts 2 and 3
    assert len(fake_llm.calls) == 3
    assert len(fake_llm.calls[0]["retry_feedback"]) == 0
    assert len(fake_llm.calls[1]["retry_feedback"]) == 1
    assert "Invalid action_id" in fake_llm.calls[1]["retry_feedback"][0]
    assert len(fake_llm.calls[2]["retry_feedback"]) == 2
    assert "Invalid target_id" in fake_llm.calls[2]["retry_feedback"][1]
    assert "类兰斯10" in fake_llm.calls[0]["game_rules"]


def test_exhausted_retries_trigger_safe_fallback():
    adapter = MockRPGAdapter(boss_battle=True)
    assert adapter.attach()

    fake_llm = _FakeLLMClient(
        responses=[
            ValueError("malformed JSON"),
            ActionCommand(reasoning="bad", action_id="skill_aoe", target_id="enemy_boss"),  # AoE cannot have target
            ActionCommand(reasoning="still bad", action_id="does_not_exist", target_id=None),
        ]
    )

    router = DecisionRouter(
        routing_config=RoutingConfig(strategy="smart_llm"),
        fast_model="fast-model",
        smart_model="smart-model",
        llm_client=fake_llm,
    )
    engine = BattleEngine(
        adapter=adapter,
        router=router,
        config=EngineConfig(max_retries=2, action_delay_seconds=0.0),
    )

    result = engine.step()
    assert result is not None
    assert result.retries_used == 2
    assert result.used_fallback is True
    assert result.executed is True
    assert result.error is not None


def test_llm_client_multimodal_prompt_and_json_mode_fallback():
    adapter = MockRPGAdapter(boss_battle=False)
    adapter.attach()
    state = adapter.read_state().model_copy(update={"screenshot_b64": "iVBORw0KGgo="})

    # Stub OpenAI SDK where .parse() raises a 400 unsupported error, triggering JSON mode fallback
    class _StubCompletions:
        def __init__(self) -> None:
            self.parse_called = False
            self.create_called = False

        def parse(self, **kwargs):
            self.parse_called = True
            raise RuntimeError("400 invalid_request_error: json_schema response_format unsupported")

        def create(self, **kwargs):
            self.create_called = True
            payload = '{"reasoning": "Use 0AP jab first", "action_id": "skill_0ap_jab", "target_id": "enemy_goblin"}'
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=payload))])

    stub_completions = _StubCompletions()
    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=stub_completions))

    llm = OpenAICompatibleLLMClient(LLMConfig(enable_vision=True), client=fake_sdk)  # type: ignore[arg-type]
    messages = llm.build_messages(state, game_rules="Rule A")
    assert isinstance(messages[1]["content"], list)
    assert messages[1]["content"][1]["type"] == "image_url"
    assert "data:image/png;base64,iVBORw0KGgo=" == messages[1]["content"][1]["image_url"]["url"]

    cmd = llm.decide(state, model="test-model")
    assert stub_completions.parse_called is True
    assert stub_completions.create_called is True
    assert cmd.action_id == "skill_0ap_jab"
    assert cmd.target_id == "enemy_goblin"
