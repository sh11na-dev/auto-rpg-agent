"""Core battle execution engine implementing Observe -> Diff -> Enrich -> Plan/Think -> Validate/Retry -> Act."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from adapters.base import BaseAdapter
from core.config import EngineConfig, KnowledgeConfig
from core.knowledge import KnowledgeProvider
from core.memory import TacticalMemory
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


@dataclass
class BattleReview:
    """Post-battle tactical evaluation produced optionally after a battle finishes."""

    battle_id: str
    turns: int
    steps: int
    outcome: str
    summary_text: str
    model: Optional[str] = None
    usage: Optional[TokenUsage] = None
    cost_usd: float = 0.0
    learned_lesson: Optional[str] = None
    battle_result: Optional[Dict[str, Any]] = None


class BattleEngine:
    """Orchestrates polling, state diffing, knowledge enrichment, turn-plan batching, guardrails, directives, and execution."""

    def __init__(
        self,
        adapter: BaseAdapter,
        router: DecisionRouter,
        config: Optional[EngineConfig] = None,
        llm_client: Optional[LLMDecisionClient] = None,
        knowledge_provider: Optional[KnowledgeProvider] = None,
        knowledge_config: Optional[KnowledgeConfig] = None,
        usage_tracker: Optional[UsageTracker] = None,
        tactical_memory: Optional[TacticalMemory] = None,
        on_step: Optional[Callable[[BattleState, StepResult], None]] = None,
        on_review: Optional[Callable[[BattleReview], None]] = None,
        on_card_advice: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_map_alert: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_party_advice: Optional[Callable[[Dict[str, Any]], None]] = None,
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
        self.tactical_memory = tactical_memory
        self.on_step = on_step
        self.on_review = on_review
        self.on_card_advice = on_card_advice
        self.on_map_alert = on_map_alert
        self.on_party_advice = on_party_advice

        self._lock = threading.RLock()
        self._prev_state: Optional[BattleState] = None
        self._last_enriched_state: Optional[BattleState] = None
        self._event_history: List[str] = []
        self._planned_queue: Deque[ActionCommand] = deque()
        self._planned_turn_key: Optional[Tuple[str, int]] = None
        self._planned_route: Optional[RouteDecision] = None
        self._last_fingerprint: Optional[str] = None
        self._stall_count: int = 0
        self.halt_reason: Optional[str] = None
        self._paused: bool = False
        self._single_step_budget: int = 0
        self._stop_requested: bool = False

        # Player interactive tactical directives
        self._persistent_directive: str = ""
        self._one_turn_directives: Deque[str] = deque()

        # Per-battle transcript & post-battle reviews
        self._current_battle_id: Optional[str] = None
        self._battle_steps: List[Dict[str, Any]] = []
        self._battle_start_ally_hp: Optional[int] = None
        self._battle_max_ally_hp: int = 1
        self._battle_min_ally_hp: Optional[int] = None
        self._battle_is_boss: bool = False
        self._battle_max_enemy_grade: int = 0
        self._battle_had_fallback: bool = False
        self._recent_step_feed: Deque[Dict[str, Any]] = deque(maxlen=40)
        self.reviews: List[BattleReview] = []
        self.last_review: Optional[BattleReview] = None
        self.last_card_advice: Optional[Dict[str, Any]] = None
        self._last_advised_card_seq: Optional[int] = None
        self.last_map_alert: Optional[Dict[str, Any]] = None
        self._last_handled_map_seq: Optional[int] = None
        self.last_party_advice: Optional[Dict[str, Any]] = None
        self._last_party_fingerprint: Optional[str] = None
        self._last_party_handled_seq: Optional[int] = None
        self._last_binfo_seq: Optional[int] = None

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def _sync_adapter_auto_result(self) -> None:
        sync_fn = getattr(self.adapter, "set_auto_advance_result", None)
        if callable(sync_fn):
            with self._lock:
                enabled = bool(self.config.enable_auto_pick_card) and (not self._paused)
            sync_fn(enabled)
        skip_fn = getattr(self.adapter, "set_auto_skip_summary", None)
        if callable(skip_fn):
            with self._lock:
                skip_enabled = bool(self.config.enable_auto_skip_summary) and (not self._paused)
            skip_fn(skip_enabled)

    def _on_resumed_from_pause(self) -> None:
        with self._lock:
            if self.config.enable_auto_party and (
                self.last_party_advice is None or not self.last_party_advice.get("applied")
            ):
                self._last_party_handled_seq = None
                self._last_party_fingerprint = None
            if self.config.enable_auto_map_advance and (
                self.last_map_alert is None or self.last_map_alert.get("kind") != "fork"
            ):
                self._last_handled_map_seq = None
                self._last_binfo_seq = None

    def set_paused(self, paused: bool) -> None:
        was_paused = False
        with self._lock:
            was_paused = self._paused
            self._paused = paused
            if paused:
                self._planned_queue.clear()
                self._planned_turn_key = None
        if was_paused and not paused:
            self._on_resumed_from_pause()
        self._sync_adapter_auto_result()

    def toggle_pause(self) -> bool:
        was_paused = False
        with self._lock:
            was_paused = self._paused
            self._paused = not self._paused
            if self._paused:
                self._planned_queue.clear()
                self._planned_turn_key = None
            res = self._paused
        if was_paused and not res:
            self._on_resumed_from_pause()
        self._sync_adapter_auto_result()
        return res

    def request_single_step(self) -> None:
        """Allow exactly one AI decision step while paused (useful during live debugging)."""
        with self._lock:
            self._single_step_budget += 1

    def set_persistent_directive(self, directive: str) -> None:
        """Set or clear a standing tactical instruction applied to all subsequent turns."""
        with self._lock:
            self._persistent_directive = directive.strip()
            self._planned_queue.clear()
            self._planned_turn_key = None

    def enqueue_one_turn_directive(self, directive: str) -> None:
        """Queue a one-shot player instruction for the next AI decision only."""
        clean = directive.strip()
        if not clean:
            return
        with self._lock:
            self._one_turn_directives.append(clean)
            self._planned_queue.clear()
            self._planned_turn_key = None

    def clear_directives(self) -> None:
        with self._lock:
            self._persistent_directive = ""
            self._one_turn_directives.clear()

    def get_directives(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "persistent": self._persistent_directive,
                "one_turn_queue": list(self._one_turn_directives),
            }

    def set_post_battle_review_enabled(self, enabled: bool) -> None:
        with self._lock:
            self.config.enable_post_battle_review = bool(enabled)

    def set_auto_pick_card_enabled(self, enabled: bool) -> None:
        with self._lock:
            self.config.enable_auto_pick_card = bool(enabled)
        self._sync_adapter_auto_result()

    def set_auto_map_advance_enabled(self, enabled: bool) -> None:
        with self._lock:
            self.config.enable_auto_map_advance = bool(enabled)
            if enabled:
                # Allow re-evaluating current single-path map node immediately
                self._last_handled_map_seq = None

    def set_auto_party_enabled(self, enabled: bool) -> None:
        with self._lock:
            self.config.enable_auto_party = bool(enabled)
            if enabled:
                # Allow re-evaluating & applying pending party/bonus recommendations immediately
                self._last_party_fingerprint = None
                self._last_party_handled_seq = None

    def set_auto_skip_summary_enabled(self, enabled: bool) -> None:
        with self._lock:
            self.config.enable_auto_skip_summary = bool(enabled)
        self._sync_adapter_auto_result()

    def poll_party_and_bonus(self) -> Optional[Dict[str, Any]]:
        """Evaluate PartyBonus allocation & Party Formation on QuestMap (at most once per map node)."""
        read_map_fn = getattr(self.adapter, "read_map_state", None)
        read_party_fn = getattr(self.adapter, "read_party_state", None)
        if not callable(read_map_fn) or not callable(read_party_fn):
            return None
        map_snap = read_map_fn()
        if not map_snap or not map_snap.get("is_party_enable"):
            return None
        party_snap = read_party_fn()
        if not party_snap:
            return None

        seq = int(map_snap.get("seq", 0))
        if int(party_snap.get("seq", -1)) != seq:
            return None

        with self._lock:
            # Never loop more than once on the same map node seq!
            if seq == self._last_party_handled_seq:
                return None

        avail_slots = int(party_snap.get("avail_slots", 0))
        bonus_avail_pts = int(party_snap.get("bonus_avail_pts", 0))
        bonuses = party_snap.get("bonuses") or []
        slots = party_snap.get("slots") or []
        pool = party_snap.get("pool") or []
        adv_elems = party_snap.get("advantage_elements") or []
        if not bonuses and not pool:
            return None

        active_bonus_idxs = tuple(b["index"] for b in bonuses if b.get("is_use"))
        cur_slot_ids = tuple(s.get("card_id", "") for s in slots)
        pool_ids = tuple(sorted(c["card_id"] for c in pool))
        deployed_orgs = {int(s["org_id"]) for s in slots if s.get("card_id")}
        unused_orgs_in_pool = {int(c["org_id"]) for c in pool if int(c["org_id"]) not in deployed_orgs}
        has_fillable_empty_slot = any(not s.get("card_id") for s in slots) and bool(unused_orgs_in_pool)

        # Next-node preview & HP health check (so Boss / strong enemy / low HP / new directive ALWAYS re-evaluates!)
        selectable_nodes = map_snap.get("selectable") or []
        next_preview_parts = []
        is_upcoming_boss_or_battle = False
        is_upcoming_boss = False
        for s in selectable_nodes:
            nt = str(s.get("next_node_type", "") or "")
            lbl = str(s.get("label", "") or "")
            combo_txt = f"{nt} {lbl}".lower()
            if any(k in combo_txt for k in ("boss", "魔人", "强敌", "头目", "大怪", "中boss")):
                is_upcoming_boss = True
                is_upcoming_boss_or_battle = True
            elif any(k in combo_txt for k in ("battle", "enemy", "战", "敌", "怪", "魔物")):
                is_upcoming_boss_or_battle = True
            if nt or lbl:
                next_preview_parts.append(f"{lbl}({nt})" if nt else lbl)
        next_preview_str = " / ".join(next_preview_parts)

        party_hp = int(map_snap.get("party_hp", 0) or 0)
        party_max_hp = int(map_snap.get("party_max_hp", 0) or 0)
        low_hp = party_max_hp > 0 and (party_hp / party_max_hp) < 0.75

        with self._lock:
            auto_party = bool(self.config.enable_auto_party) and (not self._paused)
            persistent_dir = self._persistent_directive

        fp = (
            f"{avail_slots}|{bonus_avail_pts}|{active_bonus_idxs}|{tuple(adv_elems)}|"
            f"{pool_ids}|{cur_slot_ids}|{next_preview_str}|{persistent_dir}|{low_hp}"
        )

        # Flexible pre-battle evaluation trigger:
        # Always allow AI to re-spec PartyBonus & Party for Boss/strong enemies, low HP,
        # new directive, unspent bonus points, empty slots, quest change, or newly obtained cards!
        need_reasons: List[str] = []
        if bonus_avail_pts > 0:
            need_reasons.append(f"有{bonus_avail_pts}点未分配部队加成")
        if has_fillable_empty_slot:
            need_reasons.append("有空余出战槽位")
        if is_upcoming_boss:
            need_reasons.append("前方为Boss/强敌战，需评估针对性加成与配队")
        elif is_upcoming_boss_or_battle and self._last_party_fingerprint is not None:
            prev_parts = self._last_party_fingerprint.split("|")
            if len(prev_parts) >= 7 and prev_parts[6] != next_preview_str:
                need_reasons.append("前方遭遇不同类型战斗节点")
        if low_hp:
            need_reasons.append(f"我方当前血线偏低({party_hp}/{party_max_hp})")

        if self._last_party_fingerprint is None:
            if not need_reasons:
                need_reasons.append("首次进入副本评估阵容")
        else:
            prev_parts = self._last_party_fingerprint.split("|")
            if len(prev_parts) >= 8:
                if prev_parts[3] != str(tuple(adv_elems)):
                    need_reasons.append("副本有利属性变化")
                if prev_parts[4] != str(pool_ids):
                    need_reasons.append("卡池新增可用角色")
                if prev_parts[7] != persistent_dir and persistent_dir:
                    need_reasons.append("玩家更新了常驻战术指令")

        if fp == self._last_party_fingerprint or not need_reasons:
            with self._lock:
                self._last_party_fingerprint = fp
                self._last_party_handled_seq = seq
            return None

        with self._lock:
            self._last_party_fingerprint = fp
            self._last_party_handled_seq = seq

        # Cap card pool cleanly per faction (deployed card + top 4 by star/ATK/HP) to keep prompts lean
        deployed_set = {s.get("card_id") for s in slots if s.get("card_id")}
        by_org: Dict[int, List[Dict[str, Any]]] = {}
        for c in pool:
            by_org.setdefault(int(c.get("org_id", 0)), []).append(c)
        shortlisted: List[Dict[str, Any]] = []
        for _org_id, clist in sorted(by_org.items()):
            clist_sorted = sorted(
                clist,
                key=lambda x: (
                    1 if x["card_id"] in deployed_set else 0,
                    1 if x.get("element") in adv_elems else 0,
                    int(x.get("star", 0)),
                    int(x.get("atk", 0)),
                    int(x.get("hp", 0)),
                ),
                reverse=True,
            )
            shortlisted.extend(clist_sorted[:4])

        # In Rance 10, PartyBonus.IsEnable means "currently active (IsUse || IsFixed)", NOT "unlocked".
        # All non-fixed entries in g_partyBonus are toggleable bonuses!
        valid_bonus_indices = [
            int(b["index"]) for b in bonuses if not b.get("is_fixed")
        ]
        valid_card_ids = [c["card_id"] for c in shortlisted]
        card_by_id = {c["card_id"]: c for c in pool}
        bonus_by_idx = {int(b["index"]): b for b in bonuses}

        lines = [
            f"触发战前编队检查原因: {'、'.join(need_reasons)}",
            f"当前副本: {map_snap.get('quest_name', '')} | 地点: {map_snap.get('place_name', '')}",
            f"前方节点预告: {next_preview_str or '未知'}",
            f"副本有利属性: {', '.join(adv_elems) if adv_elems else '无特定'}",
            f"部队等级={party_snap.get('party_rank', 0)} | 当前HP={party_hp}/{party_max_hp if party_max_hp else '?'} | 出战位数={avail_slots} | 部队加成可用点数={bonus_avail_pts}/{party_snap.get('bonus_total_pts', 0)}",
        ]
        if self.tactical_memory is not None:
            mem_ctx = self.tactical_memory.format_for_prompt([])
            if mem_ctx:
                lines.append(mem_ctx)
        if persistent_dir:
            lines.append(f"玩家常驻指令: {persistent_dir}")
        lines.append("全部可配置部队加成:")
        for b in bonuses:
            st_lbl = "固定开启" if b.get("is_fixed") else ("已开启" if b.get("is_use") else "未开启(消耗1点可开)")
            lines.append(f"  - idx={b['index']} | {b['name']} ({st_lbl}) | {b.get('desc') or b.get('value', '')}")
        lines.append("当前出战编队:")
        for s in slots:
            if s.get("card_id"):
                lines.append(
                    f"  - slot={s['slot_index']} | id={s['card_id']} | {s['name']} (势力{s['org_id']} 属性:{s['element']} ★{s['star']} ATK:{s['atk']} HP:{s['hp']})"
                )
            else:
                lines.append(f"  - slot={s['slot_index']} | [空位]")
        lines.append("可编队卡池(按势力分组，每势力限上阵1名队长):")
        for c in shortlisted:
            tag = "[在队]" if c["card_id"] in deployed_set else ""
            sk_s = " ; ".join(
                f"{sk['name']}({sk['cost_ap']}AP)" for sk in (c.get("skills") or [])[:3]
            )
            lines.append(
                f"  - id={c['card_id']} {tag}| {c['name']} (势力{c['org_id']} 属性:{c['element']} ★{c['star']} ATK:{c['atk']} HP:{c['hp']}) | {sk_s}"
            )
        party_ctx = "\n".join(lines)

        en_bonuses: List[int] = []
        dis_bonuses: List[int] = []
        desired_cards: List[str] = []
        reasoning = ""
        cost_usd = 0.0

        advise_party_fn = getattr(self.llm_client, "advise_party_and_bonuses", None) if self.llm_client else None
        if self.llm_client is not None and self.llm_client.is_configured() and callable(advise_party_fn):
            try:
                model_used = self.router.fast_model
                en_bonuses, dis_bonuses, desired_cards, reasoning, usage = advise_party_fn(
                    party_context=party_ctx,
                    valid_bonus_indices=valid_bonus_indices,
                    valid_card_ids=valid_card_ids,
                    avail_slots=avail_slots,
                    bonus_avail_pts=bonus_avail_pts,
                    model=model_used,
                    game_rules=self.adapter.get_game_rules(),
                )
                if usage is not None:
                    cost_usd = self.usage_tracker.record(model_used, usage)
            except Exception as err:
                reasoning = f"（编队/加成分析失败：{err}）"
        else:
            # Offline heuristic fallback: spend available bonus points & fill empty slots
            if bonus_avail_pts > 0:
                unused = [b for b in bonuses if not b.get("is_use") and not b.get("is_fixed")]
                priority_kw = ("领队格子", "人数", "穷追猛打", "追击", "ＡＰ恢复", "物理伤害", "魔法伤害", "ＨＰ增加", "全面", "稀有")
                unused.sort(
                    key=lambda b: next(
                        (len(priority_kw) - i for i, kw in enumerate(priority_kw) if kw in b.get("name", "")),
                        0,
                    ),
                    reverse=True,
                )
                en_bonuses = [int(b["index"]) for b in unused[:bonus_avail_pts]]
            if has_fillable_empty_slot:
                used_orgs = {int(s["org_id"]) for s in slots if s.get("card_id")}
                desired_cards = [s["card_id"] for s in slots if s.get("card_id")]
                for c in sorted(shortlisted, key=lambda x: (int(x["atk"]), int(x["hp"])), reverse=True):
                    if len(desired_cards) >= avail_slots:
                        break
                    oid = int(c["org_id"])
                    if oid not in used_orgs:
                        desired_cards.append(c["card_id"])
                        used_orgs.add(oid)
            reasoning = "离线策略：优先开启空余部队加成并填满可用出战位。"

        # Strictly enforce bonus point budget & 1-leader-per-org rule before emitting ops
        ops: List[Tuple[int, int, str]] = []
        bonus_changes: List[str] = []
        freed = 0
        for bi in dis_bonuses:
            b = bonus_by_idx.get(bi)
            if b and b.get("is_use") and not b.get("is_fixed"):
                ops.append((1, bi, "0"))
                bonus_changes.append(f"关闭[{b['name']}]")
                freed += 1
        budget = bonus_avail_pts + freed
        extra_slots = 0
        for bi in en_bonuses:
            if budget <= 0:
                break
            b = bonus_by_idx.get(bi)
            if b and not b.get("is_use") and not b.get("is_fixed"):
                ops.append((1, bi, "1"))
                bonus_changes.append(f"开启[{b['name']}]")
                budget -= 1
                if any(k in b.get("name", "") for k in ("领队格子", "人数", "出战")):
                    extra_slots += 1

        party_changes: List[str] = []
        if desired_cards:
            target_cap = avail_slots + extra_slots
            # Guard: if LLM only listed newly added cards (fewer than target_cap), merge with existing deployed leaders first!
            seen_orgs: set[int] = set()
            deduped_cards: List[str] = []
            merged_candidates = list(desired_cards)
            if len(desired_cards) < target_cap:
                for s in slots:
                    scid = s.get("card_id", "")
                    if scid and scid not in merged_candidates:
                        merged_candidates.insert(0, scid)
            for cid in merged_candidates:
                c = card_by_id.get(cid)
                if not c:
                    continue
                oid = int(c["org_id"])
                if oid in seen_orgs:
                    continue
                seen_orgs.add(oid)
                deduped_cards.append(cid)
                if len(deduped_cards) >= target_cap:
                    break
            cur_by_slot = {int(s["slot_index"]): s.get("card_id", "") for s in slots}
            for s_idx, cid in enumerate(deduped_cards):
                if cur_by_slot.get(s_idx, "") != cid:
                    ops.append((2, s_idx, cid))
                    party_changes.append(f"槽{s_idx + 1}→{card_by_id[cid]['name']}")

        if not ops and not reasoning:
            return None

        applied = False
        if ops and auto_party:
            exec_party_fn = getattr(self.adapter, "execute_party_ops", None)
            if callable(exec_party_fn):
                applied = bool(exec_party_fn(seq, ops))

        advice = {
            "seq": seq,
            "applied": applied,
            "bonus_changes": bonus_changes,
            "party_changes": party_changes,
            "bonus_avail_pts": bonus_avail_pts,
            "reasoning": reasoning,
            "cost_usd": round(cost_usd, 6),
        }
        with self._lock:
            self.last_party_advice = advice
        if self.on_party_advice is not None and (bonus_changes or party_changes):
            self.on_party_advice(advice)
        return advice

    def poll_quest_map(self) -> Optional[Dict[str, Any]]:
        """Poll SceneQuestMap: auto-advance ONLY single linear paths (when enabled); ALWAYS stop & alert on forks."""
        read_map_fn = getattr(self.adapter, "read_map_state", None)
        if not callable(read_map_fn):
            return None
        map_snap = read_map_fn()
        if not map_snap:
            with self._lock:
                self.last_map_alert = None
            return None

        seq = int(map_snap.get("seq", 0))
        selectable = map_snap.get("selectable") or []
        if not selectable:
            return None

        with self._lock:
            auto_map = bool(self.config.enable_auto_map_advance) and (not self._paused)
            already_handled = seq == self._last_handled_map_seq

        if len(selectable) >= 2:
            # Fork / Branch: NEVER auto-click! Emit prominent request in HUD.
            alert = {
                "seq": seq,
                "kind": "fork",
                "quest_name": map_snap.get("quest_name", ""),
                "place_name": map_snap.get("place_name", ""),
                "options": [s.get("label", f"路线#{i + 1}") for i, s in enumerate(selectable)],
                "auto_advanced": False,
            }
            with self._lock:
                self.last_map_alert = alert
                if already_handled:
                    return None
                self._last_handled_map_seq = seq
            if self.on_map_alert is not None:
                self.on_map_alert(alert)
            return alert

        # Single linear forward path (len(selectable) == 1)
        with self._lock:
            self.last_map_alert = None
        if not auto_map or already_handled:
            return None

        only = selectable[0]
        exec_map_fn = getattr(self.adapter, "execute_map_selection", None)
        if not callable(exec_map_fn):
            return None
        ok = bool(exec_map_fn(seq, int(only["branch_type"])))
        if ok:
            with self._lock:
                self._last_handled_map_seq = seq
            return {
                "seq": seq,
                "kind": "linear",
                "label": only.get("label", "前进"),
                "auto_advanced": True,
            }
        return None

    def poll_battle_info(self) -> Optional[Dict[str, Any]]:
        """Handle SceneBattleInformation pre-battle screen: click Battle Start when auto-map is enabled."""
        read_bi_fn = getattr(self.adapter, "read_battle_info", None)
        if not callable(read_bi_fn):
            return None
        bi_snap = read_bi_fn()
        if not bi_snap:
            return None

        seq = int(bi_snap.get("seq", 0))
        with self._lock:
            if seq == self._last_binfo_seq:
                return None
            auto_map = bool(self.config.enable_auto_map_advance) and (not self._paused)
            if not auto_map:
                return None
            self._last_binfo_seq = seq

        exec_start_fn = getattr(self.adapter, "execute_battle_start", None)
        if not callable(exec_start_fn):
            return None
        ok = bool(exec_start_fn(seq, start_battle=True, ops=None))
        return {
            "seq": seq,
            "enemy_name": bi_snap.get("enemy_name", ""),
            "is_boss": bool(bi_snap.get("is_boss")),
            "started": ok,
        }

    def poll_card_selection(self) -> Optional[Dict[str, Any]]:
        """Poll optional post-battle card selection; always advises, auto-picks ONLY when enabled."""
        read_fn = getattr(self.adapter, "read_card_select", None)
        if not callable(read_fn):
            return None
        card_snap = read_fn()
        if not card_snap:
            return None

        seq = int(card_snap.get("seq", 0))
        with self._lock:
            if seq == self._last_advised_card_seq:
                return None
            self._last_advised_card_seq = seq
            auto_pick_enabled = bool(self.config.enable_auto_pick_card)
            persistent_dir = self._persistent_directive

        candidates = card_snap.get("candidates") or []
        if not candidates:
            return None

        valid_indices = [int(c["index"]) for c in candidates]
        lines = [
            f"战后宝箱选卡（还可选择 {card_snap.get('remaining_picks', 1)}/{card_snap.get('total_picks', 1)} 张，部队等级={card_snap.get('party_rank', 0)}）："
        ]
        party_cards = card_snap.get("party_cards") or []
        if party_cards:
            p_str = " / ".join(f"{p['name']}(★{p['star']} ATK:{p['atk']})" for p in party_cards)
            lines.append(f"当前出战阵容：{p_str}")
        if persistent_dir:
            lines.append(f"玩家常驻偏好：{persistent_dir}")
        lines.append("候选卡牌：")
        for c in candidates:
            sk_parts = []
            for sk in c.get("skills") or []:
                sk_parts.append(f"{sk['name']}[{sk['kind']} {sk['cost_ap']}AP]:{sk['desc'][:36]}")
            sk_str = " ; ".join(sk_parts) if sk_parts else "无技能详情"
            ev_str = f" [{c['on_get_event']}]" if c.get("on_get_event") else ""
            elem_str = f" 属性:{c['element']}" if c.get("element") and c.get("element") != "无" else ""
            lines.append(
                f"  - index={c['index']} | {c['name']} ({c['card_type']} / {c['rare_type']} / {c['get_state']}{ev_str}{elem_str} | "
                f"★{c['star']} 持有{c['count']} | HP:{c['hp']} ATK:{c['atk']}) | 技能: {sk_str}"
            )
        prompt_text = "\n".join(lines)

        rec_idx = valid_indices[0]
        reasoning = ""
        cost_usd = 0.0
        advise_fn = getattr(self.llm_client, "advise_card_pick", None) if self.llm_client else None
        if self.llm_client is not None and self.llm_client.is_configured() and callable(advise_fn):
            try:
                model_used = self.router.fast_model
                rec_idx, reasoning, usage = advise_fn(
                    card_context=prompt_text,
                    valid_indices=valid_indices,
                    model=model_used,
                    game_rules=self.adapter.get_game_rules(),
                )
                if usage is not None:
                    cost_usd = self.usage_tracker.record(model_used, usage)
            except Exception as err:
                reasoning = f"（选卡分析调用失败：{err}）"
        else:
            # Offline heuristic advisor when LLM is not configured
            def _score(c: Dict[str, Any]) -> tuple[int, int, int]:
                rare_s = {"UltraRare": 3, "Rare": 2}.get(str(c.get("rare_type")), 1)
                new_s = 2 if "新卡" in str(c.get("get_state")) else 1
                return (rare_s, new_s, int(c.get("atk", 0)))

            best = max(candidates, key=_score)
            rec_idx = int(best["index"])
            reasoning = f"离线建议：优先考虑 {best['rare_type']} / {best['get_state']}（ATK {best.get('atk', 0)}）。"

        rec_card = next((c for c in candidates if int(c["index"]) == rec_idx), candidates[0])
        auto_picked = False
        if auto_pick_enabled:
            exec_fn = getattr(self.adapter, "execute_card_pick", None)
            if callable(exec_fn):
                auto_picked = bool(exec_fn(seq, rec_idx))

        advice = {
            "seq": seq,
            "recommended_index": rec_idx,
            "recommended_name": rec_card.get("name", f"#{rec_idx + 1}"),
            "reasoning": reasoning,
            "auto_picked": auto_picked,
            "remaining_picks": int(card_snap.get("remaining_picks", 1)),
            "candidates": [
                {
                    "index": int(c["index"]),
                    "name": c.get("name", ""),
                    "rare_type": c.get("rare_type", ""),
                    "get_state": c.get("get_state", ""),
                    "star": int(c.get("star", 0)),
                }
                for c in candidates
            ],
            "cost_usd": round(cost_usd, 6),
        }
        with self._lock:
            self.last_card_advice = advice
        if self.on_card_advice is not None:
            self.on_card_advice(advice)
        return advice

    def stop(self) -> None:
        self._stop_requested = True

    def reset_history(self) -> None:
        with self._lock:
            self._prev_state = None
            self._last_enriched_state = None
            self._event_history.clear()
            self._planned_queue.clear()
            self._planned_turn_key = None
            self._planned_route = None
            self._last_fingerprint = None
            self._stall_count = 0
            self.halt_reason = None
            self._current_battle_id = None
            self._battle_steps.clear()
            self._battle_start_ally_hp = None
            self._battle_max_ally_hp = 1
            self._battle_min_ally_hp = None
            self._battle_is_boss = False
            self._battle_max_enemy_grade = 0
            self._battle_had_fallback = False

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

    def _inject_directives(self, state: BattleState) -> Tuple[BattleState, Optional[str]]:
        """Attach active persistent & one-turn player instructions to BattleState.extra_context."""
        with self._lock:
            persistent = self._persistent_directive
            one_turn = self._one_turn_directives.popleft() if self._one_turn_directives else None

        if not persistent and not one_turn:
            return state, None

        notes: List[str] = []
        if persistent:
            notes.append(f"[玩家常驻战术指令(最高优先级)] {persistent}")
        if one_turn:
            notes.append(f"[玩家本回合临时指令(最高优先级)] {one_turn}")

        prefix = "\n".join(notes)
        merged_extra = f"{prefix}\n{state.extra_context}".strip() if state.extra_context else prefix
        return state.model_copy(update={"extra_context": merged_extra}), one_turn

    def _format_battle_transcript(
        self,
        outcome: str,
        battle_result: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, int, int, str]:
        with self._lock:
            battle_id = self._current_battle_id or "unknown_battle"
            steps = list(self._battle_steps)
            last_state = self._last_enriched_state
            start_hp = self._battle_start_ally_hp
            max_hp = self._battle_max_ally_hp
            min_hp = self._battle_min_ally_hp
            is_boss = self._battle_is_boss
            max_grade = self._battle_max_enemy_grade

        max_turn = max((s["turn"] for s in steps), default=0)
        hp_loss_pct = 0.0
        if start_hp is not None and min_hp is not None and max_hp > 0:
            hp_loss_pct = max(0.0, (start_hp - min_hp) / max_hp * 100.0)
        tier_tag = "Boss/魔人" if is_boss else (f"精英(阶位{max_grade})" if max_grade >= 2 else f"普通(阶位{max_grade})")
        lines = [
            f"战斗编号: {battle_id} | 难度: {tier_tag} | 战果: {outcome} | 总回合: {max_turn} | 总动作步数: {len(steps)} | 期间最大掉血: {hp_loss_pct:.1f}%",
        ]
        if battle_result:
            got_box = "是" if battle_result.get("got_treasure") else "否"
            lines.append(
                f"实测结算反馈 - 超杀溢伤: {battle_result.get('overkill_dmg', 0)} ({battle_result.get('overkill_pct', 0)}%) | "
                f"最终宝箱掉落率: {battle_result.get('treasure_pct', 0)}% | 实际掉箱: {got_box} | 经验: +{battle_result.get('total_exp', 0)}"
            )
        if last_state is not None:
            allies_str = ", ".join(f"{a.name}({a.hp}/{a.max_hp})" for a in last_state.allies)
            enemies_str = ", ".join(f"{e.name}({e.hp}/{e.max_hp})" for e in last_state.enemies)
            lines.append(f"终局快照 - 我方: {allies_str} | 敌方: {enemies_str}")
        lines.append("逐回合关键操作（含当时真实可用动作，供复盘核对）:")
        for s in steps[-24:]:
            target_part = f" -> {s['target_id']}" if s.get("target_id") else ""
            ap_part = f" AP={s['ap_before']}" if s.get("ap_before") is not None else ""
            avail_part = f" | 当时仍可用动作: {s['usable_summary']}" if s.get("usable_summary") else ""
            lines.append(
                f"- T{s['turn']}{ap_part} [{s['route']}] 执行={s['action_name']}{target_part}{avail_part} | 思考: {s['reasoning'][:90]}"
            )
        return "\n".join(lines), max_turn, len(steps), battle_id

    def _should_generate_review(
        self,
        outcome: str,
        battle_result: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Check whether the finished battle meets the configured notability threshold."""
        if not self.config.review_only_notable_battles:
            return True
        with self._lock:
            steps = list(self._battle_steps)
            is_boss = self._battle_is_boss
            max_grade = self._battle_max_enemy_grade
            had_fallback = self._battle_had_fallback
            start_hp = self._battle_start_ally_hp
            min_hp = self._battle_min_ally_hp
            max_hp = self._battle_max_ally_hp

        if not steps:
            return False
        if is_boss or max_grade >= 2 or had_fallback:
            return True
        if str(outcome).lower() in ("defeat", "lose", "lost", "halted"):
            return True
        if battle_result and (not battle_result.get("is_boss")) and (not battle_result.get("got_treasure")):
            if int(battle_result.get("treasure_pct", 100)) < 85:
                return True
        max_turn = max((s["turn"] for s in steps), default=0)
        if max_turn >= self.config.review_min_turns:
            return True
        if start_hp is not None and min_hp is not None and max_hp > 0:
            loss_ratio = max(0.0, (start_hp - min_hp) / max_hp)
            lowest_ratio = min_hp / max_hp
            if loss_ratio >= self.config.review_min_hp_loss_ratio or lowest_ratio <= (1.0 - self.config.review_min_hp_loss_ratio):
                return True
        return False

    def generate_battle_review(
        self,
        outcome: str = "finished",
        force: bool = False,
        battle_result: Optional[Dict[str, Any]] = None,
    ) -> Optional[BattleReview]:
        """Generate a post-battle tactical review & optional Reflexion lesson update."""
        primary_enemy = ""
        with self._lock:
            if self._last_enriched_state and self._last_enriched_state.enemies:
                primary_enemy = self._last_enriched_state.enemies[0].name
        if battle_result and battle_result.get("enemy_name"):
            primary_enemy = str(battle_result["enemy_name"])

        if self.tactical_memory is not None and primary_enemy:
            self.tactical_memory.record_battle_outcome(
                enemy_name=primary_enemy,
                outcome=outcome,
                overkill_pct=battle_result.get("overkill_pct") if battle_result else None,
                treasure_pct=battle_result.get("treasure_pct") if battle_result else None,
                got_treasure=battle_result.get("got_treasure") if battle_result else None,
            )

        if not force and not self._should_generate_review(outcome, battle_result=battle_result):
            with self._lock:
                self._battle_steps.clear()
                self._battle_start_ally_hp = None
                self._battle_min_ally_hp = None
                self._battle_is_boss = False
                self._battle_max_enemy_grade = 0
                self._battle_had_fallback = False
            return None

        transcript, max_turn, total_steps, battle_id = self._format_battle_transcript(
            outcome, battle_result=battle_result
        )
        if total_steps == 0:
            return None

        review_text = ""
        learned_lesson: Optional[str] = None
        model_used: Optional[str] = None
        usage: Optional[TokenUsage] = None
        cost_usd = 0.0

        review_lesson_fn = getattr(self.llm_client, "review_battle_with_lesson", None)
        review_fn = getattr(self.llm_client, "review_battle", None)
        is_configured_fn = getattr(self.llm_client, "is_configured", None)
        llm_ready = (callable(review_lesson_fn) or callable(review_fn)) and (
            not callable(is_configured_fn) or is_configured_fn()
        )

        if llm_ready:
            model_used = self.router.fast_model or self.router.smart_model
            try:
                if self.tactical_memory is not None and callable(review_lesson_fn):
                    existing_mem = self.tactical_memory.format_for_prompt(
                        [primary_enemy] if primary_enemy else []
                    )
                    review_text, l_scope, l_text, usage = review_lesson_fn(
                        battle_summary=transcript,
                        model=model_used,
                        game_rules=self.adapter.get_game_rules(),
                        existing_memory=existing_mem,
                    )
                    if l_scope in ("global", "enemy") and l_text:
                        added = self.tactical_memory.add_lesson(
                            scope=l_scope,
                            text=l_text,
                            enemy_name=primary_enemy,
                        )
                        if added:
                            scope_lbl = "全局" if l_scope == "global" else f"敌方:{primary_enemy}"
                            learned_lesson = f"[{scope_lbl}] {l_text}"
                elif callable(review_fn):
                    review_text, usage = review_fn(
                        battle_summary=transcript,
                        model=model_used,
                        game_rules=self.adapter.get_game_rules(),
                    )
                if usage is not None:
                    cost_usd = self.usage_tracker.record(model_used, usage)
            except Exception as err:
                review_text = f"（战后复盘模型调用失败：{err}）\n{transcript}"
        else:
            review_text = (
                f"【离线复盘】战斗 {battle_id} 结束（{outcome}），共 {max_turn} 回合 / {total_steps} 步动作。"
                "配置 LLM API Key 后可自动生成战术评价与优化建议。"
            )

        review = BattleReview(
            battle_id=battle_id,
            turns=max_turn,
            steps=total_steps,
            outcome=outcome,
            summary_text=review_text,
            model=model_used,
            usage=usage,
            cost_usd=cost_usd,
            learned_lesson=learned_lesson,
            battle_result=battle_result,
        )
        with self._lock:
            self.last_review = review
            self.reviews.append(review)
            self._battle_steps.clear()
            self._battle_start_ally_hp = None
            self._battle_min_ally_hp = None
            self._battle_is_boss = False
            self._battle_max_enemy_grade = 0
            self._battle_had_fallback = False

        if self.on_review is not None:
            self.on_review(review)
        return review

    def get_live_snapshot(self) -> Dict[str, Any]:
        """Return a thread-safe JSON-serializable snapshot for the interactive control console."""
        with self._lock:
            state_dict = (
                self._last_enriched_state.model_dump(exclude={"screenshot_b64"})
                if self._last_enriched_state is not None
                else None
            )
            review_dict = (
                {
                    "battle_id": self.last_review.battle_id,
                    "turns": self.last_review.turns,
                    "steps": self.last_review.steps,
                    "outcome": self.last_review.outcome,
                    "summary_text": self.last_review.summary_text,
                    "model": self.last_review.model,
                    "cost_usd": round(self.last_review.cost_usd, 6),
                    "learned_lesson": self.last_review.learned_lesson,
                    "battle_result": self.last_review.battle_result,
                }
                if self.last_review is not None
                else None
            )
            return {
                "adapter": self.adapter.name,
                "paused": self._paused,
                "halt_reason": self.halt_reason,
                "enable_post_battle_review": self.config.enable_post_battle_review,
                "enable_auto_pick_card": self.config.enable_auto_pick_card,
                "enable_auto_map_advance": self.config.enable_auto_map_advance,
                "enable_auto_party": self.config.enable_auto_party,
                "enable_auto_skip_summary": self.config.enable_auto_skip_summary,
                "directives": {
                    "persistent": self._persistent_directive,
                    "one_turn_queue": list(self._one_turn_directives),
                },
                "state": state_dict,
                "recent_steps": list(self._recent_step_feed),
                "last_review": review_dict,
                "last_card_advice": dict(self.last_card_advice) if self.last_card_advice is not None else None,
                "last_map_alert": dict(self.last_map_alert) if self.last_map_alert is not None else None,
                "last_party_advice": dict(self.last_party_advice) if self.last_party_advice is not None else None,
                "memory_summary": self.tactical_memory.summary_dict() if self.tactical_memory is not None else None,
                "usage_summary": self.usage_tracker.format_summary(),
            }

    def step(self) -> Optional[StepResult]:
        """Run one Observe -> Guardrails -> Diff/Enrich -> Directives -> Plan/Think -> Validate -> Act cycle."""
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

        if self.tactical_memory is not None:
            mem_block = self.tactical_memory.format_for_prompt(
                [e.name for e in enriched_state.enemies]
            )
            if mem_block:
                base_ctx = enriched_state.extra_context.strip()
                merged_ctx = f"{base_ctx}\n{mem_block}" if base_ctx else mem_block
                enriched_state = enriched_state.model_copy(update={"extra_context": merged_ctx})

        enriched_state, consumed_one_turn = self._inject_directives(enriched_state)
        if consumed_one_turn:
            self._planned_queue.clear()
            self._planned_turn_key = None

        with self._lock:
            if self._current_battle_id != enriched_state.battle_id:
                self._current_battle_id = enriched_state.battle_id
                self._battle_steps.clear()
                self._battle_start_ally_hp = None
                self._battle_max_ally_hp = 1
                self._battle_min_ally_hp = None
                self._battle_is_boss = False
                self._battle_max_enemy_grade = 0
                self._battle_had_fallback = False
            self._last_enriched_state = enriched_state
            if enriched_state.is_boss_battle:
                self._battle_is_boss = True
            for e in enriched_state.enemies:
                g = int(e.extra.get("grade", 0) or 0)
                if g > self._battle_max_enemy_grade:
                    self._battle_max_enemy_grade = g
            if enriched_state.allies:
                cur_hp = sum(max(0, a.hp) for a in enriched_state.allies)
                tot_max_hp = max(1, sum(max(1, a.max_hp) for a in enriched_state.allies))
                self._battle_max_ally_hp = max(self._battle_max_ally_hp, tot_max_hp)
                if self._battle_start_ally_hp is None:
                    self._battle_start_ally_hp = cur_hp
                if self._battle_min_ally_hp is None or cur_hp < self._battle_min_ally_hp:
                    self._battle_min_ally_hp = cur_hp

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

        usable_now = enriched_state.usable_actions()
        usable_attacks = [a for a in usable_now if a.category in ("attack", "magic")]
        usable_names = [
            f"{a.name}({a.cost.get('AP', 0)}AP)" if "AP" in a.cost else a.name
            for a in usable_now
            if a.category != "end_turn"
        ]
        if not usable_attacks:
            usable_summary = (
                "无可用攻击技；仅剩: " + (", ".join(usable_names) if usable_names else "仅结束回合")
            )
        else:
            usable_summary = ", ".join(usable_names[:8])

        step_record = {
            "battle_id": enriched_state.battle_id,
            "turn": enriched_state.turn,
            "route": route_decision.route,
            "model": route_decision.model,
            "action_id": cmd.action_id,
            "action_name": action_label,
            "target_id": cmd.target_id,
            "reasoning": cmd.reasoning,
            "ap_before": enriched_state.resources.get("AP"),
            "usable_summary": usable_summary,
            "retries_used": retries_used,
            "used_fallback": used_fallback,
            "from_plan_queue": from_plan_queue,
            "cost_usd": round(cost_usd, 6),
        }
        with self._lock:
            if used_fallback:
                self._battle_had_fallback = True
            self._battle_steps.append(step_record)
            self._recent_step_feed.append(step_record)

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
        active_battle_had_steps = False
        pending_result_since: Optional[float] = None
        read_res_fn = getattr(self.adapter, "read_battle_result", None)
        self._sync_adapter_auto_result()

        try:
            while not self._stop_requested:
                if max_steps is not None and len(results) >= max_steps:
                    break

                in_battle = self.adapter.is_in_battle()
                if not in_battle:
                    animating = bool(getattr(self.adapter, "is_awaiting_animation", lambda: False)())
                    if not animating:
                        # Battle ended (or idle outside battle): clear stale Turn Plan & diff state
                        # so consecutive battles against the same enemy never replay leftover plan steps!
                        self._planned_queue.clear()
                        self._planned_turn_key = None
                        self._planned_route = None
                        self._prev_state = None
                        self._last_fingerprint = None
                        self._stall_count = 0
                    if active_battle_had_steps and not animating:
                        battle_res = read_res_fn() if callable(read_res_fn) else None
                        # Give live adapters a brief grace window (~1.5s) for SceneBattleResult to dump result.r10
                        if (
                            battle_res is None
                            and callable(read_res_fn)
                            and wait_when_idle
                        ):
                            now_t = time.monotonic()
                            if pending_result_since is None:
                                pending_result_since = now_t
                            if (now_t - pending_result_since) < 1.5:
                                self.poll_card_selection()
                                sleep_fn(self.config.poll_interval_seconds)
                                continue
                        pending_result_since = None
                        outcome = str(getattr(self.adapter, "outcome", "finished") or "finished")
                        if self.config.enable_post_battle_review:
                            self.generate_battle_review(outcome=outcome, battle_result=battle_res)
                        elif self.tactical_memory is not None and battle_res:
                            self.tactical_memory.record_battle_outcome(
                                enemy_name=str(battle_res.get("enemy_name", "")),
                                outcome=outcome,
                                overkill_pct=battle_res.get("overkill_pct"),
                                treasure_pct=battle_res.get("treasure_pct"),
                                got_treasure=battle_res.get("got_treasure"),
                            )
                        active_battle_had_steps = False
                    if wait_when_idle:
                        self.poll_card_selection()
                        self.poll_battle_info()
                        party_adv = self.poll_party_and_bonus()
                        # If we just sent party/bonus ops, wait 1 poll tick before advancing map node
                        if not (party_adv and party_adv.get("applied")):
                            self.poll_quest_map()
                    if not wait_when_idle:
                        break
                    sleep_fn(self.config.poll_interval_seconds)
                    continue

                pending_result_since = None

                allow_step = True
                with self._lock:
                    if self._paused:
                        if self._single_step_budget > 0:
                            self._single_step_budget -= 1
                            allow_step = True
                        else:
                            allow_step = False

                if not allow_step:
                    # Keep live HUD updated with current state while paused in battle
                    try:
                        preview = self.adapter.read_state()
                        with self._lock:
                            self._last_enriched_state = preview
                    except Exception:
                        pass
                    if not wait_when_idle:
                        break
                    sleep_fn(self.config.poll_interval_seconds)
                    continue

                result = self.step()
                if result is not None:
                    active_battle_had_steps = True
                    results.append(result)
                    if self.config.action_delay_seconds > 0:
                        sleep_fn(self.config.action_delay_seconds)
        finally:
            sync_fn = getattr(self.adapter, "set_auto_advance_result", None)
            if callable(sync_fn):
                sync_fn(False)
            skip_fn = getattr(self.adapter, "set_auto_skip_summary", None)
            if callable(skip_fn):
                skip_fn(False)

        if active_battle_had_steps and not self.adapter.is_in_battle() and self.config.enable_post_battle_review:
            outcome = str(getattr(self.adapter, "outcome", "finished") or "finished")
            self.generate_battle_review(outcome=outcome)

        return results
