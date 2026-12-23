"""Persistent cross-battle Tactical Memory (Reflexion) for AutoRPG-Agent.

Stores concise, human-editable lessons learned from post-battle reviews and
real game feedback (e.g., overkill %, treasure drop outcomes, Boss phase
patterns) in two bounded tiers so prompts stay lean:
  - `global_lessons`: reusable system-wide tactical principles (max ~8)
  - `enemy_lessons`: enemy/Boss-specific counterplay notes (max ~3 per enemy)
  - `enemy_stats`: empirical encounter & treasure/overkill counters
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def _normalize_for_dedup(text: str) -> str:
    return re.sub(r"[\s，。！？、；：,.!?;:（）()\[\]【】\"'“”‘’\-·]+", "", text.lower())


def _is_similar_lesson(a: str, b: str) -> bool:
    na = _normalize_for_dedup(a)
    nb = _normalize_for_dedup(b)
    if not na or not nb:
        return False
    if na == nb or na in nb or nb in na:
        return True
    # Character bigram Jaccard similarity (works well for Chinese without tokenizers)
    if len(na) >= 4 and len(nb) >= 4:
        ga = {na[i : i + 2] for i in range(len(na) - 1)}
        gb = {nb[i : i + 2] for i in range(len(nb) - 1)}
        overlap = len(ga & gb) / max(1, len(ga | gb))
        if overlap >= 0.58:
            return True
    return False


class TacticalMemory:
    """Thread-safe, JSON-backed tactical lesson store with automatic deduplication & bounds."""

    def __init__(
        self,
        path: str | Path,
        adapter_name: str = "default",
        max_global_lessons: int = 8,
        max_enemy_lessons: int = 3,
    ) -> None:
        self.path = Path(path)
        self.adapter_name = adapter_name
        self.max_global_lessons = max(1, int(max_global_lessons))
        self.max_enemy_lessons = max(1, int(max_enemy_lessons))
        self._lock = threading.Lock()
        self._data: Dict[str, Any] = {
            "adapter": adapter_name,
            "global_lessons": [],
            "enemy_lessons": {},
            "enemy_stats": {},
        }
        self.load()

    def load(self) -> None:
        with self._lock:
            if not self.path.exists():
                return
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._data["adapter"] = str(raw.get("adapter", self.adapter_name))
                    gl = raw.get("global_lessons")
                    if isinstance(gl, list):
                        self._data["global_lessons"] = [
                            item for item in gl if isinstance(item, dict) and str(item.get("text", "")).strip()
                        ]
                    el = raw.get("enemy_lessons")
                    if isinstance(el, dict):
                        self._data["enemy_lessons"] = {
                            str(k): [
                                item for item in v if isinstance(item, dict) and str(item.get("text", "")).strip()
                            ]
                            for k, v in el.items()
                            if isinstance(v, list)
                        }
                    es = raw.get("enemy_stats")
                    if isinstance(es, dict):
                        self._data["enemy_stats"] = {
                            str(k): dict(v) for k, v in es.items() if isinstance(v, dict)
                        }
            except (OSError, json.JSONDecodeError):
                pass

    def save(self) -> None:
        with self._lock:
            payload = json.dumps(self._data, ensure_ascii=False, indent=2)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            pass

    def record_battle_outcome(
        self,
        enemy_name: str,
        outcome: str = "victory",
        overkill_pct: Optional[int] = None,
        treasure_pct: Optional[int] = None,
        got_treasure: Optional[bool] = None,
    ) -> None:
        key = enemy_name.strip()
        if not key:
            return
        with self._lock:
            stats = self._data["enemy_stats"].setdefault(
                key,
                {
                    "battles": 0,
                    "treasures_got": 0,
                    "treasure_samples": 0,
                    "treasure_total_pct": 0,
                    "overkill_samples": 0,
                    "overkill_total_pct": 0,
                    "last_outcome": outcome,
                },
            )
            stats["battles"] = int(stats.get("battles", 0)) + 1
            stats["last_outcome"] = outcome
            if got_treasure is not None:
                stats["treasure_samples"] = int(stats.get("treasure_samples", 0)) + 1
                if got_treasure:
                    stats["treasures_got"] = int(stats.get("treasures_got", 0)) + 1
            if treasure_pct is not None:
                stats["treasure_total_pct"] = int(stats.get("treasure_total_pct", 0)) + int(treasure_pct)
            if overkill_pct is not None:
                stats["overkill_samples"] = int(stats.get("overkill_samples", 0)) + 1
                stats["overkill_total_pct"] = int(stats.get("overkill_total_pct", 0)) + int(overkill_pct)
        self.save()

    def add_lesson(
        self,
        scope: str,
        text: str,
        enemy_name: str = "",
        pinned: bool = False,
    ) -> bool:
        """Store a concise tactical lesson with similarity dedup & LRU eviction (preserving pinned)."""
        clean = re.sub(r"\s+", " ", (text or "").strip())
        if len(clean) < 6:
            return False
        if len(clean) > 120:
            clean = clean[:119].rstrip() + "…"

        scope_norm = (scope or "none").strip().lower()
        if scope_norm not in ("global", "enemy"):
            return False
        if scope_norm == "enemy" and not enemy_name.strip():
            scope_norm = "global"

        now = time.strftime("%Y-%m-%d %H:%M:%S")
        added = False

        with self._lock:
            if scope_norm == "global":
                bucket = self._data["global_lessons"]
                cap = self.max_global_lessons
            else:
                bucket = self._data["enemy_lessons"].setdefault(enemy_name.strip(), [])
                cap = self.max_enemy_lessons

            for item in bucket:
                if _is_similar_lesson(str(item.get("text", "")), clean):
                    item["hits"] = int(item.get("hits", 1)) + 1
                    item["updated_at"] = now
                    if pinned:
                        item["pinned"] = True
                    # Prefer slightly more informative update if unpinned
                    if not item.get("pinned") and len(clean) > len(str(item.get("text", ""))):
                        item["text"] = clean
                    added = False
                    break
            else:
                bucket.append(
                    {
                        "text": clean,
                        "pinned": bool(pinned),
                        "hits": 1,
                        "updated_at": now,
                    }
                )
                added = True
                # Evict oldest unpinned entries beyond cap
                while len(bucket) > cap:
                    evict_idx = next((i for i, it in enumerate(bucket) if not it.get("pinned")), None)
                    if evict_idx is None:
                        break
                    bucket.pop(evict_idx)

        self.save()
        return added

    def format_for_prompt(self, enemy_names: Optional[List[str]] = None) -> str:
        """Build a compact prompt block injecting learned global & enemy-specific lessons."""
        with self._lock:
            globals_copy = list(self._data.get("global_lessons", []))
            enemy_map = self._data.get("enemy_lessons", {})
            stats_map = self._data.get("enemy_stats", {})

            lines: List[str] = []
            if globals_copy:
                lines.append("【实战经验本·全局心得】")
                for item in globals_copy[-self.max_global_lessons :]:
                    pin = "[置顶]" if item.get("pinned") else ""
                    lines.append(f"- {pin}{item['text']}")

            seen_enemies: set[str] = set()
            for ename in enemy_names or []:
                key = ename.strip()
                if not key or key in seen_enemies:
                    continue
                seen_enemies.add(key)
                elessons = list(enemy_map.get(key, []))
                estats = stats_map.get(key)
                if not elessons and not estats:
                    continue
                hdr = f"【实战经验本·敌方档案({key})】"
                if isinstance(estats, dict) and int(estats.get("battles", 0)) > 0:
                    b = int(estats["battles"])
                    t_samp = int(estats.get("treasure_samples", 0))
                    o_samp = int(estats.get("overkill_samples", 0))
                    stat_bits = [f"历史交手{b}次"]
                    if t_samp > 0:
                        t_got = int(estats.get("treasures_got", 0))
                        avg_tp = int(estats.get("treasure_total_pct", 0)) // t_samp
                        stat_bits.append(f"掉箱{t_got}/{t_samp}次(均宝箱率{avg_tp}%)")
                    if o_samp > 0:
                        avg_ok = int(estats.get("overkill_total_pct", 0)) // o_samp
                        stat_bits.append(f"均超杀{avg_ok}%")
                    hdr += " " + " / ".join(stat_bits)
                lines.append(hdr)
                for item in elessons[-self.max_enemy_lessons :]:
                    pin = "[置顶]" if item.get("pinned") else ""
                    lines.append(f"- {pin}{item['text']}")

            return "\n".join(lines)

    def summary_dict(self) -> Dict[str, Any]:
        with self._lock:
            gl = self._data.get("global_lessons", [])
            el = self._data.get("enemy_lessons", {})
            return {
                "path": str(self.path),
                "global_count": len(gl),
                "enemy_count": sum(len(v) for v in el.values()),
                "enemies_tracked": len(el),
                "recent_global": [it["text"] for it in gl[-3:]],
            }
