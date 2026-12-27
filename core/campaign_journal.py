"""Lightweight persistent campaign journal for autonomous playthroughs.

Stores compact per-slot strategic memory under `memory/campaigns/slot_<N>.json`
(git-ignored via `memory/`) and produces bounded prompt summaries for LLM turns.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_JOURNAL_DIR = Path("memory/campaigns")
MAX_RECENT_DECISIONS = 20
MAX_LESSONS = 10


def _now_ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    raw = json.dumps(payload, ensure_ascii=False, indent=2)
    tmp.write_text(raw, encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.03)


def _clean_text(text: Any, max_len: int = 80) -> str:
    clean = re.sub(r"\s+", " ", str(text or "").strip())
    if len(clean) > max_len:
        return clean[: max_len - 1] + "…"
    return clean


@dataclass
class CampaignJournal:
    """Compact persistent state & decision diary for one AI-operated save slot."""

    slot: Optional[int] = None
    started_at: str = field(default_factory=_now_ts)
    updated_at: str = field(default_factory=_now_ts)
    current_turn: int = 0
    difficulty_mode: str = ""
    cp_bonuses: List[str] = field(default_factory=list)
    party_core: str = ""
    recent_decisions: List[Dict[str, str]] = field(default_factory=list)
    lessons: List[str] = field(default_factory=list)
    next_goal: str = ""
    last_human_dead_pct: float = 0.0
    last_countries_summary: str = ""
    last_saved_turn: int = 0
    base_dir: Path = field(default_factory=lambda: DEFAULT_JOURNAL_DIR)

    def __post_init__(self) -> None:
        self.base_dir = Path(self.base_dir)
        if self.slot is not None:
            self.slot = int(self.slot)
        self.current_turn = int(self.current_turn or 0)
        self.cp_bonuses = [str(x).strip() for x in self.cp_bonuses if str(x).strip()]
        self.lessons = [str(x).strip() for x in self.lessons if str(x).strip()][-MAX_LESSONS:]
        self.recent_decisions = list(self.recent_decisions)[-MAX_RECENT_DECISIONS:]
        self.last_human_dead_pct = round(max(0.0, float(self.last_human_dead_pct or 0.0)), 2)
        self.last_countries_summary = _clean_text(self.last_countries_summary, 160)
        self.last_saved_turn = max(0, int(self.last_saved_turn or 0))

    @staticmethod
    def slot_path(slot: int, base_dir: str | Path = DEFAULT_JOURNAL_DIR) -> Path:
        return Path(base_dir) / f"slot_{int(slot)}.json"

    @classmethod
    def exists(cls, slot: int, base_dir: str | Path = DEFAULT_JOURNAL_DIR) -> bool:
        return cls.slot_path(slot, base_dir=base_dir).exists()

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        *,
        base_dir: str | Path = DEFAULT_JOURNAL_DIR,
    ) -> "CampaignJournal":
        raw_slot = data.get("slot")
        slot_val = int(raw_slot) if raw_slot is not None else None
        raw_decisions = data.get("recent_decisions") or []
        decisions: List[Dict[str, str]] = []
        for entry in raw_decisions:
            if not isinstance(entry, dict):
                continue
            decisions.append(
                {
                    "ts": str(entry.get("ts") or ""),
                    "category": str(entry.get("category") or "misc"),
                    "choice": str(entry.get("choice") or ""),
                    "reason": str(entry.get("reason") or ""),
                }
            )
        return cls(
            slot=slot_val,
            started_at=str(data.get("started_at") or _now_ts()),
            updated_at=str(data.get("updated_at") or _now_ts()),
            current_turn=int(data.get("current_turn", 0) or 0),
            difficulty_mode=str(data.get("difficulty_mode") or ""),
            cp_bonuses=[str(x) for x in (data.get("cp_bonuses") or []) if str(x).strip()],
            party_core=str(data.get("party_core") or ""),
            recent_decisions=decisions[-MAX_RECENT_DECISIONS:],
            lessons=[str(x) for x in (data.get("lessons") or []) if str(x).strip()][-MAX_LESSONS:],
            next_goal=str(data.get("next_goal") or ""),
            last_human_dead_pct=float(data.get("last_human_dead_pct", 0.0) or 0.0),
            last_countries_summary=str(data.get("last_countries_summary") or ""),
            last_saved_turn=int(data.get("last_saved_turn", 0) or 0),
            base_dir=Path(base_dir),
        )

    @classmethod
    def load(
        cls,
        slot: int,
        base_dir: str | Path = DEFAULT_JOURNAL_DIR,
    ) -> "CampaignJournal":
        """Load campaign journal for `slot`, or return a fresh bound journal if absent."""
        path = cls.slot_path(slot, base_dir=base_dir)
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    raw.setdefault("slot", int(slot))
                    return cls.from_dict(raw, base_dir=base_dir)
            except (OSError, json.JSONDecodeError):
                pass
        return cls(slot=int(slot), base_dir=Path(base_dir))

    @classmethod
    def find_latest(
        cls,
        base_dir: str | Path = DEFAULT_JOURNAL_DIR,
    ) -> Optional["CampaignJournal"]:
        """Return the most recently updated persisted journal under `base_dir`, if any."""
        root = Path(base_dir)
        if not root.exists():
            return None
        candidates: List[tuple[str, float, CampaignJournal]] = []
        for path in sorted(root.glob("slot_*.json")):
            m = re.fullmatch(r"slot_(\d+)\.json", path.name)
            if not m:
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    continue
                raw.setdefault("slot", int(m.group(1)))
                journal = cls.from_dict(raw, base_dir=root)
                mtime = path.stat().st_mtime
                candidates.append((journal.updated_at, mtime, journal))
            except (OSError, json.JSONDecodeError, ValueError):
                continue
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return candidates[0][2]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slot": self.slot,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "current_turn": self.current_turn,
            "difficulty_mode": self.difficulty_mode,
            "cp_bonuses": list(self.cp_bonuses),
            "party_core": self.party_core,
            "recent_decisions": list(self.recent_decisions[-MAX_RECENT_DECISIONS:]),
            "lessons": list(self.lessons[-MAX_LESSONS:]),
            "next_goal": self.next_goal,
            "last_human_dead_pct": self.last_human_dead_pct,
            "last_countries_summary": self.last_countries_summary,
            "last_saved_turn": self.last_saved_turn,
        }

    def save(self, slot: Optional[int] = None) -> Path:
        """Persist journal atomically to `base_dir/slot_<N>.json`."""
        if slot is not None:
            self.slot = int(slot)
        if self.slot is None or self.slot < 0:
            raise ValueError("CampaignJournal.save() requires a confirmed non-negative slot.")
        self.updated_at = _now_ts()
        path = self.slot_path(self.slot, base_dir=self.base_dir)
        _atomic_write_json(path, self.to_dict())
        return path

    def record_decision(self, category: str, choice: str, reason: str = "") -> None:
        """Append an important campaign decision, keeping the latest 20 entries."""
        entry = {
            "ts": time.strftime("%H:%M:%S"),
            "category": _clean_text(category or "misc", 24),
            "choice": _clean_text(choice, 48),
            "reason": _clean_text(reason, 60),
        }
        self.recent_decisions.append(entry)
        if len(self.recent_decisions) > MAX_RECENT_DECISIONS:
            self.recent_decisions = self.recent_decisions[-MAX_RECENT_DECISIONS:]
        self.updated_at = _now_ts()

    def record_lesson(self, lesson: str) -> None:
        """Record a concise tactical lesson, deduplicating consecutive repeats."""
        clean = _clean_text(lesson, 70)
        if not clean:
            return
        if clean not in self.lessons:
            self.lessons.append(clean)
            if len(self.lessons) > MAX_LESSONS:
                self.lessons = self.lessons[-MAX_LESSONS:]
        self.updated_at = _now_ts()

    def update_progress(
        self,
        *,
        turn: Optional[int] = None,
        difficulty_mode: Optional[str] = None,
        cp_bonuses: Optional[List[str]] = None,
        party_core: Optional[str] = None,
        next_goal: Optional[str] = None,
        lesson: Optional[str] = None,
    ) -> None:
        """Update campaign progress metadata."""
        if turn is not None:
            self.current_turn = max(0, int(turn))
        if difficulty_mode is not None:
            self.difficulty_mode = _clean_text(difficulty_mode, 32)
        if cp_bonuses is not None:
            self.cp_bonuses = [_clean_text(x, 32) for x in cp_bonuses if str(x).strip()]
        if party_core is not None:
            self.party_core = _clean_text(party_core, 100)
        if next_goal is not None:
            self.next_goal = _clean_text(next_goal, 80)
        if lesson:
            self.record_lesson(lesson)
        self.updated_at = _now_ts()

    def update_strategy_snapshot(
        self,
        *,
        turn: Optional[int] = None,
        human_dead_pct: Optional[float] = None,
        countries: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Record latest grand-strategy situation (turn, human casualty %, four-nation status)."""
        if turn is not None:
            self.current_turn = max(0, int(turn))
        if human_dead_pct is not None:
            self.last_human_dead_pct = round(max(0.0, float(human_dead_pct)), 2)
        if countries is not None:
            chunks: List[str] = []
            for idx, item in enumerate(countries):
                if not isinstance(item, dict):
                    continue
                cname = _clean_text(item.get("name") or f"国{item.get('index', idx)}", 12)
                if bool(item.get("is_dead")):
                    chunks.append(f"{cname}(陷落)")
                    continue
                war_state = _clean_text(item.get("war_state") or "", 10)
                p_army = int(item.get("player_army", 0) or 0)
                e_army = int(item.get("enemy_army", 0) or 0)
                adm_dead = int(item.get("admiral_dead", 0) or 0)
                bits: List[str] = []
                if war_state:
                    bits.append(war_state)
                if p_army > 0 or e_army > 0:
                    bits.append(f"{p_army}v{e_army}")
                if adm_dead > 0:
                    bits.append(f"杀魔{adm_dead}")
                chunks.append(f"{cname}({','.join(bits)})" if bits else cname)
            self.last_countries_summary = _clean_text("、".join(chunks), 160)
        self.updated_at = _now_ts()

    def mark_saved_turn(self, turn: int) -> None:
        """Record the strategy turn on which the player last saved."""
        t = max(0, int(turn or 0))
        self.last_saved_turn = t
        if t > self.current_turn:
            self.current_turn = t
        self.updated_at = _now_ts()

    def to_prompt_summary(self, max_chars: int = 520) -> str:
        """Render a bounded, compact strategic summary safe for LLM prompt injection."""
        limit = max(60, int(max_chars))
        parts: List[str] = []

        header_bits: List[str] = []
        if self.slot is not None:
            header_bits.append(f"槽位{self.slot}")
        if self.current_turn > 0:
            header_bits.append(f"T{self.current_turn}")
        if self.difficulty_mode:
            header_bits.append(self.difficulty_mode)
        if header_bits:
            parts.append("周目:" + "/".join(header_bits))

        strat_bits: List[str] = []
        if self.last_human_dead_pct > 0.0:
            strat_bits.append(f"死亡{self.last_human_dead_pct:.1f}%")
        if self.last_countries_summary:
            strat_bits.append(_clean_text(self.last_countries_summary, 110))
        if strat_bits:
            parts.append("局势:" + " ".join(strat_bits))

        if self.next_goal:
            parts.append(f"目标:{_clean_text(self.next_goal, 60)}")
        if self.party_core:
            parts.append(f"主力:{_clean_text(self.party_core, 80)}")
        if self.cp_bonuses:
            cp_text = ",".join(self.cp_bonuses[:6])
            if len(self.cp_bonuses) > 6:
                cp_text += f"等{len(self.cp_bonuses)}项"
            parts.append(f"CP:{_clean_text(cp_text, 80)}")
        if self.lessons:
            lesson_text = ";".join(self.lessons[-2:])
            parts.append(f"教训:{_clean_text(lesson_text, 90)}")
        if self.recent_decisions:
            dec_items: List[str] = []
            for d in self.recent_decisions[-4:]:
                cat = d.get("category", "")
                ch = d.get("choice", "")
                rs = d.get("reason", "")
                item = f"{cat}:{ch}" + (f"({rs})" if rs else "")
                dec_items.append(_clean_text(item, 42))
            parts.append("近期:" + ";".join(dec_items))

        if not parts:
            return "新周目暂无记录"

        summary = " | ".join(parts)
        if len(summary) <= limit:
            return summary
        return summary[: limit - 1] + "…"
