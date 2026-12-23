"""Generic plugin extension interfaces for game-specific build/dungeon automation.

Lightweight adapters (e.g., RPG Maker MV/MZ, MockRPG) do not need to implement this module.
Deep game plugins (e.g., Rance 10 card selection, party/bonus formation, linear dungeon advance)
implement `BaseWorldAutomation` inside their own adapter package, keeping `core/` 100% generic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    from core.engine import BattleEngine


@dataclass(frozen=True)
class AdapterToggleSpec:
    """Declarative opt-in toggle advertised by an adapter for UI/HUD rendering."""

    key: str
    label: str
    color: str = "#8fa3c2"
    default: bool = False


class BaseWorldAutomation(ABC):
    """Optional plugin-owned non-battle combat/build/dungeon automation controller.

    All executions MUST respect `engine.is_paused` (F8 pause contract) and
    `engine.check_llm_budget()` before invoking any LLM or mutating game state.
    """

    @abstractmethod
    def poll_idle(self, engine: "BattleEngine", awaiting_result: bool = False) -> None:
        """Called by BattleEngine.run_loop() when outside battle and `wait_when_idle=True`."""

    def sync_flags(self, engine: "BattleEngine") -> None:
        """Synchronize opt-in adapter flags (e.g., on pause/resume/toggle/exit)."""

    def on_toggle_changed(self, engine: "BattleEngine", key: str, enabled: bool) -> None:
        """Hook called whenever an adapter toggle is flipped at runtime."""

    def on_resumed_from_pause(self, engine: "BattleEngine") -> None:
        """Hook called when transitioning from paused -> running (must NOT overwrite manual edits)."""

    def get_snapshot_extras(self) -> Dict[str, Any]:
        """Return JSON-serializable plugin status cards (e.g., card/party advice, fork alerts) for HUD."""
        return {}

    def reset(self) -> None:
        """Reset transient per-session sequence/fingerprint caches."""
