"""Static codex lookup, persistent cache, and optional on-demand Wiki enrichment."""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol, Set

from pydantic import BaseModel, Field

from core.protocol import AvailableAction, BattleState


class CodexData(BaseModel):
    """Structured game knowledge shipped with an adapter or persisted in cache."""

    game: str = "generic"
    wiki_api_url: Optional[str] = None
    skills: Dict[str, str] = Field(default_factory=dict)
    items: Dict[str, str] = Field(default_factory=dict)
    enemies: Dict[str, str] = Field(default_factory=dict)
    statuses: Dict[str, str] = Field(default_factory=dict)


class WikiLookupBackend(Protocol):
    """Pluggable online knowledge lookup backend (e.g. MediaWiki API)."""

    def lookup(self, query: str) -> Optional[str]:
        ...


def normalize_key(text: str) -> str:
    """Normalize names for resilient lookup across counts, punctuation, and case."""
    s = text.strip().lower()
    # Strip leading counts like "2x goblin", "3 potions of ..."
    s = re.sub(r"^\d+\s*x?\s+", "", s)
    # Strip trailing parenthetical annotations like "(模拟)", "(sleeping)"
    s = re.sub(r"\s*[\(（][^\)）]*[\)）]\s*$", "", s)
    # Strip leading English articles
    s = re.sub(r"^(a|an|the)\s+", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


class MediaWikiLookup:
    """Zero-dependency MediaWiki REST/Action API intro extractor with strict timeout."""

    def __init__(
        self,
        api_url: str,
        timeout_seconds: float = 3.0,
        max_chars: int = 320,
        opener: Optional[Callable[..., object]] = None,
    ) -> None:
        self.api_url = api_url
        self.timeout_seconds = timeout_seconds
        self.max_chars = max_chars
        self._opener = opener

    def lookup(self, query: str) -> Optional[str]:
        clean_query = query.strip()
        if not clean_query or not self.api_url:
            return None

        params = urllib.parse.urlencode(
            {
                "action": "query",
                "format": "json",
                "redirects": "1",
                "prop": "extracts",
                "exintro": "1",
                "explaintext": "1",
                "titles": clean_query,
            }
        )
        url = f"{self.api_url}?{params}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "AutoRPG-Agent/0.1 (single-player tactical assistant)"},
        )

        try:
            if self._opener is not None:
                raw_text = self._opener(url, self.timeout_seconds)
                if not isinstance(raw_text, str):
                    return None
                data = json.loads(raw_text)
            else:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            return None

        pages = data.get("query", {}).get("pages", {})
        if not isinstance(pages, dict):
            return None

        for page_id, page in pages.items():
            if str(page_id) == "-1" or not isinstance(page, dict):
                continue
            extract = str(page.get("extract", "")).strip()
            if not extract:
                continue
            compact = re.sub(r"\s+", " ", extract)
            if len(compact) > self.max_chars:
                compact = compact[: self.max_chars - 1].rstrip() + "…"
            return compact
        return None


class KnowledgeProvider:
    """Enriches BattleState with concise on-demand static codex + cached Wiki notes.

    Lookup order:
    1. Adapter-bundled static `codex.json` (0ms, zero network).
    2. Persistent local cache file (`<cache_dir>/<game>.json`).
    3. Optional online Wiki lookup (only once per unknown boss/enemy or item, cached on disk).
    """

    def __init__(
        self,
        codex: Optional[CodexData] = None,
        cache_path: Optional[str | Path] = None,
        wiki_backend: Optional[WikiLookupBackend] = None,
        enable_online_wiki: bool = False,
        online_lookup_boss_only: bool = True,
    ) -> None:
        self.codex = codex or CodexData()
        self.cache_path = Path(cache_path) if cache_path else None
        self.enable_online_wiki = enable_online_wiki
        self.online_lookup_boss_only = online_lookup_boss_only
        self.wiki_backend = wiki_backend

        self._cache = CodexData(game=self.codex.game)
        self._missed_online_queries: Set[str] = set()

        self._static_index = self._build_index(self.codex)
        self._load_cache()
        self._cache_index = self._build_index(self._cache)

    @classmethod
    def from_codex_file(
        cls,
        codex_path: str | Path,
        cache_dir: Optional[str | Path] = None,
        enable_online_wiki: bool = False,
        wiki_timeout_seconds: float = 3.0,
        online_lookup_boss_only: bool = True,
        wiki_backend: Optional[WikiLookupBackend] = None,
    ) -> "KnowledgeProvider":
        path = Path(codex_path)
        raw = json.loads(path.read_text(encoding="utf-8"))

        # Support both dedicated CodexData format and mock_rpg-style skill list format
        if "skills" in raw and isinstance(raw["skills"], list):
            skills_map = {
                str(s["action_id"]): str(s.get("description", ""))
                for s in raw["skills"]
                if isinstance(s, dict) and "action_id" in s
            }
            for s in raw["skills"]:
                if isinstance(s, dict) and s.get("name") and s.get("description"):
                    skills_map.setdefault(str(s["name"]), str(s["description"]))
            codex = CodexData(
                game=str(raw.get("game", path.parent.name)),
                wiki_api_url=raw.get("wiki_api_url"),
                skills=skills_map,
                items=dict(raw.get("items", {})),
                enemies=dict(raw.get("enemies", {})),
                statuses=dict(raw.get("statuses", {})),
            )
        else:
            codex = CodexData.model_validate(raw)

        cache_path = Path(cache_dir) / f"{codex.game}_codex_cache.json" if cache_dir else None
        backend = wiki_backend
        if backend is None and enable_online_wiki and codex.wiki_api_url:
            backend = MediaWikiLookup(codex.wiki_api_url, timeout_seconds=wiki_timeout_seconds)

        return cls(
            codex=codex,
            cache_path=cache_path,
            wiki_backend=backend,
            enable_online_wiki=enable_online_wiki,
            online_lookup_boss_only=online_lookup_boss_only,
        )

    @staticmethod
    def _build_index(data: CodexData) -> Dict[str, Dict[str, str]]:
        return {
            "skills": {normalize_key(k): v for k, v in data.skills.items() if v.strip()},
            "items": {normalize_key(k): v for k, v in data.items.items() if v.strip()},
            "enemies": {normalize_key(k): v for k, v in data.enemies.items() if v.strip()},
            "statuses": {normalize_key(k): v for k, v in data.statuses.items() if v.strip()},
        }

    def _load_cache(self) -> None:
        if self.cache_path is None or not self.cache_path.exists():
            return
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
            self._cache = CodexData.model_validate(raw)
        except Exception:
            self._cache = CodexData(game=self.codex.game)

    def _save_cache(self) -> None:
        if self.cache_path is None:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                self._cache.model_dump_json(indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    def _lookup_local(self, category: str, *keys: str) -> Optional[str]:
        static_map = self._static_index.get(category, {})
        cache_map = self._cache_index.get(category, {})

        for raw_key in keys:
            if not raw_key:
                continue
            norm = normalize_key(raw_key)
            if not norm:
                continue
            if norm in static_map:
                return static_map[norm]
            if norm in cache_map:
                return cache_map[norm]
            # Handle English plural fallback (e.g. "goblins" -> "goblin", "potions of curing" -> "potion of curing")
            singular = re.sub(r"\bpotions\b", "potion", norm)
            singular = re.sub(r"\bscrolls\b", "scroll", singular)
            if singular.endswith("s") and len(singular) > 3:
                singular_no_s = singular[:-1]
            else:
                singular_no_s = singular
            for candidate in (singular, singular_no_s):
                if candidate in static_map:
                    return static_map[candidate]
                if candidate in cache_map:
                    return cache_map[candidate]
        return None

    def _lookup_online_and_cache(self, category: str, raw_key: str) -> Optional[str]:
        if not self.enable_online_wiki or self.wiki_backend is None:
            return None
        norm = normalize_key(raw_key)
        cache_token = f"{category}:{norm}"
        if not norm or cache_token in self._missed_online_queries:
            return None

        summary = self.wiki_backend.lookup(raw_key)
        if not summary:
            self._missed_online_queries.add(cache_token)
            return None

        target_dict: Dict[str, str] = getattr(self._cache, category)
        target_dict[raw_key] = summary
        self._cache_index[category][norm] = summary
        self._save_cache()
        return summary

    def lookup(
        self,
        category: str,
        *keys: str,
        allow_online: bool = False,
    ) -> Optional[str]:
        """Look up knowledge entry from static codex, local cache, and optionally online Wiki."""
        hit = self._lookup_local(category, *keys)
        if hit is not None:
            return hit
        if allow_online and keys:
            return self._lookup_online_and_cache(category, keys[0])
        return None

    def enrich_state(self, state: BattleState) -> BattleState:
        """Return an enriched copy of BattleState with codex descriptions and tactical notes."""
        # 1. Enrich sparse/empty action descriptions from skills/items codex
        updated_actions: List[AvailableAction] = []
        actions_changed = False
        for action in state.available_actions:
            item_name = str(action.extra.get("item_name", ""))
            if not action.description.strip():
                desc = (
                    self.lookup("skills", action.action_id, action.name)
                    or self.lookup(
                        "items",
                        item_name,
                        action.name,
                        allow_online=(self.enable_online_wiki and not self.online_lookup_boss_only),
                    )
                )
                if desc:
                    updated_actions.append(action.model_copy(update={"description": desc}))
                    actions_changed = True
                    continue
            updated_actions.append(action)

        # 2. Collect concise tactical notes ONLY for currently active enemies & statuses
        notes: List[str] = []
        seen_notes: Set[str] = set()

        def _add_note(label: str, text: Optional[str]) -> None:
            if not text:
                return
            entry = f"{label}: {text}"
            if entry not in seen_notes:
                seen_notes.add(entry)
                notes.append(entry)

        for enemy in state.enemies:
            if not enemy.is_alive:
                continue
            allow_online = self.enable_online_wiki and (
                not self.online_lookup_boss_only
                or state.is_boss_battle
                or bool(enemy.extra.get("is_unique"))
                or bool(enemy.extra.get("is_boss"))
            )
            enemy_note = self.lookup("enemies", enemy.name, allow_online=allow_online)
            _add_note(f"敌方[{enemy.name}]", enemy_note)

            for buff in enemy.buffs:
                _add_note(f"状态[{buff}]", self.lookup("statuses", buff))

        for ally in state.allies:
            for buff in ally.buffs:
                _add_note(f"状态[{buff}]", self.lookup("statuses", buff))

        extra_context = state.extra_context
        if notes:
            knowledge_block = "[图鉴/攻略速查]\n" + "\n".join(f"- {n}" for n in notes)
            if knowledge_block not in extra_context:
                extra_context = (
                    f"{extra_context}\n{knowledge_block}" if extra_context.strip() else knowledge_block
                )

        if not actions_changed and extra_context == state.extra_context:
            return state

        return state.model_copy(
            update={
                "available_actions": updated_actions,
                "extra_context": extra_context,
            }
        )
