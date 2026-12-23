"""Tests for core.knowledge static codex, persistent caching, MediaWiki parsing, and engine wiring."""

import json
from pathlib import Path
from typing import List, Optional

from adapters.mock_rpg import MockRPGAdapter
from core.config import EngineConfig, KnowledgeConfig, RoutingConfig
from core.engine import BattleEngine
from core.knowledge import CodexData, KnowledgeProvider, MediaWikiLookup
from core.protocol import ActionCommand, AvailableAction, BattleState, Entity
from core.router import DecisionRouter


class _FakeWikiBackend:
    def __init__(self, pages: dict[str, str]) -> None:
        self.pages = pages
        self.queries: List[str] = []

    def lookup(self, query: str) -> Optional[str]:
        self.queries.append(query)
        return self.pages.get(query)


def test_static_codex_enriches_actions_enemies_and_statuses():
    codex_path = Path(__file__).resolve().parent.parent / "adapters" / "dcss" / "codex.json"
    provider = KnowledgeProvider.from_codex_file(codex_path)

    state = BattleState(
        battle_id="dcss_test",
        turn=1,
        is_boss_battle=True,
        resources={"piety_stars": 2},
        allies=[Entity(id="player", name="Hero", side="ally", hp=20, max_hp=30, buffs=["Constr"])],
        enemies=[Entity(id="enemy_0", name="Sigmund", side="enemy", hp=100, max_hp=100, extra={"is_unique": True})],
        available_actions=[
            AvailableAction(action_id="melee_tab", name="自动近战", category="attack", description=""),
            AvailableAction(
                action_id="quaff_c",
                name="饮用 potion of curing (c)",
                category="heal",
                description="",
                extra={"item_name": "potion of curing"},
            ),
        ],
    )

    enriched = provider.enrich_state(state)
    melee = enriched.get_action("melee_tab")
    curing = enriched.get_action("quaff_c")
    assert melee is not None and "近战" in melee.description
    assert curing is not None and "中毒" in curing.description
    assert "[图鉴/攻略速查]" in enriched.extra_context
    assert "Sigmund" in enriched.extra_context
    assert "缠绕" in enriched.extra_context


def test_online_wiki_lookup_runs_once_and_persists_to_disk_cache(tmp_path: Path):
    cache_file = tmp_path / "dcss_codex_cache.json"
    fake_wiki = _FakeWikiBackend({"Crazy Yiuf": "A chaotic gnoll wielding a chaos quarterstaff."})

    provider = KnowledgeProvider(
        codex=CodexData(game="dcss"),
        cache_path=cache_file,
        wiki_backend=fake_wiki,
        enable_online_wiki=True,
        online_lookup_boss_only=True,
    )

    state = BattleState(
        battle_id="boss_1",
        turn=1,
        is_boss_battle=True,
        allies=[Entity(id="p", name="Hero", side="ally", hp=30, max_hp=30)],
        enemies=[Entity(id="e0", name="Crazy Yiuf", side="enemy", hp=100, max_hp=100, extra={"is_unique": True})],
        available_actions=[AvailableAction(action_id="hit", name="Hit", description="Hit")],
    )

    enriched1 = provider.enrich_state(state)
    enriched2 = provider.enrich_state(state)

    assert "chaos quarterstaff" in enriched1.extra_context
    assert "chaos quarterstaff" in enriched2.extra_context
    assert fake_wiki.queries == ["Crazy Yiuf"]  # Looked up only once!
    assert cache_file.exists()

    # New provider instance should hit disk cache with zero online queries
    fake_wiki_2 = _FakeWikiBackend({})
    provider2 = KnowledgeProvider(
        codex=CodexData(game="dcss"),
        cache_path=cache_file,
        wiki_backend=fake_wiki_2,
        enable_online_wiki=True,
        online_lookup_boss_only=True,
    )
    enriched3 = provider2.enrich_state(state)
    assert "chaos quarterstaff" in enriched3.extra_context
    assert fake_wiki_2.queries == []


def test_online_wiki_skips_normal_mobs_when_boss_only_enabled():
    fake_wiki = _FakeWikiBackend({"Rat": "A tiny dungeon rat."})
    provider = KnowledgeProvider(
        codex=CodexData(game="dcss"),
        wiki_backend=fake_wiki,
        enable_online_wiki=True,
        online_lookup_boss_only=True,
    )

    normal_state = BattleState(
        battle_id="norm_1",
        turn=1,
        is_boss_battle=False,
        allies=[Entity(id="p", name="Hero", side="ally", hp=20, max_hp=20)],
        enemies=[Entity(id="e0", name="Rat", side="enemy", hp=100, max_hp=100)],
        available_actions=[AvailableAction(action_id="hit", name="Hit", description="Hit")],
    )
    provider.enrich_state(normal_state)
    assert fake_wiki.queries == []


def test_mediawiki_lookup_extracts_and_handles_missing_pages():
    sample_response = json.dumps(
        {
            "query": {
                "pages": {
                    "123": {
                        "pageid": 123,
                        "title": "Sigmund",
                        "extract": "Sigmund is a dangerous early unique.\nHe casts invisibility and confuse.",
                    }
                }
            }
        }
    )
    lookup = MediaWikiLookup(
        api_url="https://example.invalid/api.php",
        max_chars=50,
        opener=lambda url, timeout: sample_response,
    )
    summary = lookup.lookup("Sigmund")
    assert summary is not None
    assert summary.startswith("Sigmund is a dangerous")
    assert len(summary) <= 50

    missing_lookup = MediaWikiLookup(
        api_url="https://example.invalid/api.php",
        opener=lambda url, timeout: json.dumps({"query": {"pages": {"-1": {"missing": ""}}}}),
    )
    assert missing_lookup.lookup("NonExistentMonster") is None


def test_engine_automatically_enriches_state_via_adapter_codex(tmp_path: Path):
    adapter = MockRPGAdapter(boss_battle=True)
    assert adapter.attach()

    captured_states: List[BattleState] = []

    class _CapturingLLM:
        def is_configured(self) -> bool:
            return True

        def decide(self, state: BattleState, model: str, game_rules: str = "", retry_feedback=None) -> ActionCommand:
            captured_states.append(state)
            return ActionCommand(reasoning="break shield", action_id="skill_breaker", target_id="enemy_boss")

    router = DecisionRouter(RoutingConfig(strategy="auto"), "fast", "smart", llm_client=_CapturingLLM())
    engine = BattleEngine(
        adapter=adapter,
        router=router,
        config=EngineConfig(action_delay_seconds=0.0),
        knowledge_config=KnowledgeConfig(enabled=True, cache_dir=str(tmp_path)),
    )

    result = engine.step()
    assert result is not None and result.executed is True
    assert len(captured_states) == 1
    assert "[图鉴/攻略速查]" in captured_states[0].extra_context
    assert "魔人·巴博拉" in captured_states[0].extra_context
    assert "物理壁障" in captured_states[0].extra_context
