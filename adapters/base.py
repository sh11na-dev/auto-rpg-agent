"""Abstract base class for game adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

from core.automation import AdapterToggleSpec, BaseWorldAutomation
from core.config import KnowledgeConfig
from core.knowledge import KnowledgeProvider
from core.protocol import ActionCommand, BattleState

if TYPE_CHECKING:
    from core.engine import BattleEngine


class BaseAdapter(ABC):
    """Contract between a target RPG (mock, bridge, vision, or memory) and the core engine."""

    name: str = "base"

    @abstractmethod
    def attach(self) -> bool:
        """Attach to the target game process, window, log stream, or bridge directory."""

    @abstractmethod
    def is_in_battle(self) -> bool:
        """Return True only when the game is currently awaiting player battle input."""

    @abstractmethod
    def read_state(self) -> BattleState:
        """Capture and normalize the current battle state into BattleState."""

    @abstractmethod
    def execute(self, cmd: ActionCommand) -> bool:
        """Translate a validated ActionCommand into concrete game input."""

    def close(self) -> None:
        """Release resources and clean up any runtime flags/handles on shutdown."""

    def get_automation_toggles(self) -> List[AdapterToggleSpec]:
        """Optional opt-in automation toggles advertised by this adapter to HUD/UI layers."""
        return []

    def create_world_automation(self, engine: "BattleEngine") -> Optional[BaseWorldAutomation]:
        """Optional plugin-owned controller for combat-adjacent build/loot/linear-dungeon loops."""
        return None

    def get_game_rules(self) -> str:
        """Optional game-specific tactical rules injected into the LLM system prompt."""
        return ""

    def get_codex_path(self) -> Optional[Path]:
        """Optional path to a bundled static codex.json for automatic knowledge enrichment."""
        return None

    def get_knowledge_provider(
        self,
        config: Optional[KnowledgeConfig] = None,
    ) -> Optional[KnowledgeProvider]:
        """Build a KnowledgeProvider from get_codex_path() if present and enabled."""
        cfg = config or KnowledgeConfig()
        if not cfg.enabled:
            return None
        codex_path = self.get_codex_path()
        if codex_path is None or not codex_path.exists():
            return None
        return KnowledgeProvider.from_codex_file(
            codex_path=codex_path,
            cache_dir=cfg.cache_dir,
            enable_online_wiki=cfg.enable_online_wiki,
            wiki_timeout_seconds=cfg.wiki_timeout_seconds,
            online_lookup_boss_only=cfg.online_lookup_boss_only,
        )

    def supports_turn_plan(self) -> bool:
        """Return True for games where the player executes multiple actions in one turn without enemy interruption."""
        return False

    def get_fallback_action(self, state: BattleState) -> Optional[ActionCommand]:
        """Optional adapter-defined safe fallback command if decision making fails."""
        return None
