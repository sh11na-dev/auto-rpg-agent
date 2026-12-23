"""Rance 10 plugin-owned combat-adjacent automation (Card Pick, PartyBonus, Formation, Linear Map).

Keeps all Rance 10 specific prompts, faction/leader rules, Boss/enemy previews, and IPC
dispatch strictly inside `adapters/rance10/` so `core/` remains 100% game-agnostic.

Safety invariants:
  1. Every game-mutating action checks `not engine.is_paused` AND its opt-in toggle.
  2. Every LLM advisor call checks `engine.check_llm_budget()` before invoking the API.
  3. Map forks (`len(selectable) >= 2`) NEVER auto-click; they always pause & alert the player.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from core.automation import AdapterToggleSpec, BaseWorldAutomation

if TYPE_CHECKING:
    from adapters.rance10.adapter import Rance10BridgeAdapter
    from core.engine import BattleEngine


RANCE10_TOGGLE_SPECS: List[AdapterToggleSpec] = [
    AdapterToggleSpec(key="enable_auto_pick_card", label="自动选卡", color="#fbbf24", default=False),
    AdapterToggleSpec(key="enable_auto_map_advance", label="自动推图", color="#38bdf8", default=False),
    AdapterToggleSpec(key="enable_auto_party", label="自动配队/加成", color="#34d399", default=False),
    AdapterToggleSpec(key="enable_auto_skip_summary", label="跳已看剧情", color="#8fa3c2", default=False),
]


class _CardPickChoice(BaseModel):
    recommended_index: int
    reasoning: str


class _PartyPlan(BaseModel):
    enable_bonus_indices: List[int] = Field(default_factory=list)
    disable_bonus_indices: List[int] = Field(default_factory=list)
    desired_card_ids: List[str] = Field(default_factory=list)
    reasoning: str


class Rance10WorldAutomation(BaseWorldAutomation):
    """Plugin controller for Rance 10 post-battle card picks, PartyBonus/formation, and linear map."""

    def __init__(self, adapter: "Rance10BridgeAdapter") -> None:
        self.adapter = adapter
        self._lock = threading.RLock()
        self.last_card_advice: Optional[Dict[str, Any]] = None
        self._last_advised_card_seq: Optional[int] = None
        self.last_map_alert: Optional[Dict[str, Any]] = None
        self._last_handled_map_seq: Optional[int] = None
        self.last_party_advice: Optional[Dict[str, Any]] = None
        self._last_party_fp: Optional[Tuple[Any, ...]] = None
        self._last_party_handled_seq: Optional[int] = None
        self._last_binfo_seq: Optional[int] = None

    def reset(self) -> None:
        with self._lock:
            self.last_card_advice = None
            self._last_advised_card_seq = None
            self.last_map_alert = None
            self._last_handled_map_seq = None
            self.last_party_advice = None
            self._last_party_fp = None
            self._last_party_handled_seq = None
            self._last_binfo_seq = None

    def sync_flags(self, engine: "BattleEngine") -> None:
        paused = engine.is_paused
        auto_result = bool(engine.config.enable_auto_pick_card) and (not paused)
        auto_skip = bool(engine.config.enable_auto_skip_summary) and (not paused)
        self.adapter.set_auto_advance_result(auto_result)
        self.adapter.set_auto_skip_summary(auto_skip)

    def on_toggle_changed(self, engine: "BattleEngine", key: str, enabled: bool) -> None:
        if key == "enable_auto_map_advance" and enabled:
            with self._lock:
                self._last_handled_map_seq = None
                self._last_binfo_seq = None
        elif key == "enable_auto_party" and enabled:
            with self._lock:
                self._last_party_fp = None
                self._last_party_handled_seq = None
        self.sync_flags(engine)

    def on_resumed_from_pause(self, engine: "BattleEngine") -> None:
        # Never force-replay stale party/map writes that could overwrite manual player edits while paused.
        self.sync_flags(engine)

    def get_snapshot_extras(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "last_card_advice": dict(self.last_card_advice) if self.last_card_advice is not None else None,
                "last_map_alert": dict(self.last_map_alert) if self.last_map_alert is not None else None,
                "last_party_advice": dict(self.last_party_advice) if self.last_party_advice is not None else None,
            }

    def poll_idle(self, engine: "BattleEngine", awaiting_result: bool = False) -> None:
        if awaiting_result:
            self.poll_card_selection(engine)
            return
        self.poll_card_selection(engine)
        self.poll_battle_info(engine)
        party_adv = self.poll_party_and_bonus(engine)
        # If we just applied party/bonus ops, wait 1 poll tick before advancing map node
        if not (party_adv and party_adv.get("applied")):
            self.poll_quest_map(engine)

    def _can_execute(self, engine: "BattleEngine", flag_enabled: bool) -> bool:
        """Single unified gate: must be opt-in enabled AND not paused (F8 contract)."""
        return bool(flag_enabled) and (not engine.is_paused)

    def poll_party_and_bonus(self, engine: "BattleEngine") -> Optional[Dict[str, Any]]:
        """Evaluate PartyBonus allocation & Party Formation on QuestMap (at most once per map node)."""
        map_snap = self.adapter.read_map_state()
        if not map_snap or not map_snap.get("is_party_enable"):
            return None
        party_snap = self.adapter.read_party_state()
        if not party_snap:
            return None

        seq = int(map_snap.get("seq", 0))
        if int(party_snap.get("seq", -1)) != seq:
            return None

        with self._lock:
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

        auto_party = self._can_execute(engine, engine.config.enable_auto_party)
        persistent_dir = engine.get_directives().get("persistent", "")

        # Structured tuple fingerprint (immune to '|' characters in directives or names)
        fp = (
            avail_slots,
            bonus_avail_pts,
            active_bonus_idxs,
            tuple(adv_elems),
            pool_ids,
            cur_slot_ids,
            next_preview_str,
            persistent_dir,
            low_hp,
        )

        with self._lock:
            prev_fp = self._last_party_fp

        need_reasons: List[str] = []
        if bonus_avail_pts > 0:
            need_reasons.append(f"有{bonus_avail_pts}点未分配部队加成")
        if has_fillable_empty_slot:
            need_reasons.append("有空余出战槽位")
        if is_upcoming_boss:
            need_reasons.append("前方为Boss/强敌战，需评估针对性加成与配队")
        elif is_upcoming_boss_or_battle and prev_fp is not None and prev_fp[6] != next_preview_str:
            need_reasons.append("前方遭遇不同类型战斗节点")
        if low_hp:
            need_reasons.append(f"我方当前血线偏低({party_hp}/{party_max_hp})")

        if prev_fp is None:
            if not need_reasons:
                need_reasons.append("首次进入副本评估阵容")
        else:
            if prev_fp[3] != tuple(adv_elems):
                need_reasons.append("副本有利属性变化")
            if prev_fp[4] != pool_ids:
                need_reasons.append("卡池新增可用角色")
            if prev_fp[7] != persistent_dir and persistent_dir:
                need_reasons.append("玩家更新了常驻战术指令")

        if fp == prev_fp or not need_reasons:
            with self._lock:
                self._last_party_fp = fp
                self._last_party_handled_seq = seq
            return None

        with self._lock:
            self._last_party_fp = fp
            self._last_party_handled_seq = seq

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
        valid_bonus_indices = [int(b["index"]) for b in bonuses if not b.get("is_fixed")]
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
        if engine.tactical_memory is not None:
            mem_ctx = engine.tactical_memory.format_for_prompt([])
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
            sk_s = " ; ".join(f"{sk['name']}({sk['cost_ap']}AP)" for sk in (c.get("skills") or [])[:3])
            lines.append(
                f"  - id={c['card_id']} {tag}| {c['name']} (势力{c['org_id']} 属性:{c['element']} ★{c['star']} ATK:{c['atk']} HP:{c['hp']}) | {sk_s}"
            )
        party_ctx = "\n".join(lines)

        en_bonuses: List[int] = []
        dis_bonuses: List[int] = []
        desired_cards: List[str] = []
        reasoning = ""
        cost_usd = 0.0

        llm = engine.llm_client
        invoke_fn = getattr(llm, "invoke_structured_prompt", None) if llm is not None else None
        legacy_fn = getattr(llm, "advise_party_and_bonuses", None) if llm is not None else None
        is_cfg_fn = getattr(llm, "is_configured", None) if llm is not None else None
        llm_ready = llm is not None and (not callable(is_cfg_fn) or is_cfg_fn()) and (callable(invoke_fn) or callable(legacy_fn))

        if llm_ready and engine.check_llm_budget():
            try:
                model_used = engine.router.fast_model
                if callable(invoke_fn):
                    sys_prompt = (
                        "你是《兰斯 10》战前部队加成与出战编队军师。请结合前方节点类型（普通杂兵 vs Boss/魔人/强敌）、我方血线、副本有利属性与卡池，判断是否需要针对性调整：\n"
                        "0. 针对性调整原则：面对 Boss/魔人/强敌、血线偏低或特殊克制需求时，可以通过 disable_bonus_indices 关闭打杂兵加成，再通过 enable_bonus_indices 换上针对性加成（如『更换领队』『ＨＰ增加』『ＡＰ最大值强化』『ＡＰ恢复强化』『物理/魔法伤害增加』等），并换上对应治疗/净化/控场/弱点主力卡；打普通杂兵够用时留空即可。\n"
                        "1. 部队加成规则：若有未使用点数（bonus_avail_pts > 0），尽量用完；严禁动固定加成。\n"
                        "2. 编队规则：每个势力（org_id）最多只能上阵 1 名队长卡！desired_card_ids 必须填写完整的最终出战阵容列表（包含保留的原队员 + 新加入卡牌，总人数不超过可用出战位）。\n"
                        '3. 严格输出 JSON：{"enable_bonus_indices": [整数], "disable_bonus_indices": [整数], "desired_card_ids": ["卡牌ID", ...], "reasoning": "<1-2句简短中文理由>"}。\n'
                        f"合法可开关加成编号：{valid_bonus_indices}；合法可出战卡牌 ID 必须在提供的卡池中。"
                    )
                    game_rules = self.adapter.get_game_rules()
                    if game_rules:
                        sys_prompt += f"\n背景规则：{game_rules}"
                    parsed, usage = invoke_fn(sys_prompt, party_ctx, _PartyPlan, model_used)
                    valid_bset = set(valid_bonus_indices)
                    valid_cset = set(valid_card_ids)
                    en_bonuses = [i for i in parsed.enable_bonus_indices if i in valid_bset]
                    dis_bonuses = [i for i in parsed.disable_bonus_indices if i in valid_bset and i not in en_bonuses]
                    desired_cards = [c for c in dict.fromkeys(parsed.desired_card_ids) if c in valid_cset][: max(1, avail_slots + 2)]
                    reasoning = parsed.reasoning.strip()
                else:
                    en_bonuses, dis_bonuses, desired_cards, reasoning, usage = legacy_fn(
                        party_context=party_ctx,
                        valid_bonus_indices=valid_bonus_indices,
                        valid_card_ids=valid_card_ids,
                        avail_slots=avail_slots,
                        bonus_avail_pts=bonus_avail_pts,
                        model=model_used,
                        game_rules=self.adapter.get_game_rules(),
                    )
                if usage is not None:
                    cost_usd = engine.usage_tracker.record(model_used, usage)
            except Exception as err:
                reasoning = f"（编队/加成分析失败：{err}）"
        else:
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
        if ops and self._can_execute(engine, engine.config.enable_auto_party):
            applied = bool(self.adapter.execute_party_ops(seq, ops))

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
        if engine.on_party_advice is not None and (bonus_changes or party_changes):
            engine.on_party_advice(advice)
        return advice

    def poll_quest_map(self, engine: "BattleEngine") -> Optional[Dict[str, Any]]:
        """Poll SceneQuestMap: auto-advance ONLY single linear paths (when enabled & unpaused); ALWAYS stop on forks."""
        map_snap = self.adapter.read_map_state()
        if not map_snap:
            with self._lock:
                self.last_map_alert = None
            return None

        seq = int(map_snap.get("seq", 0))
        selectable = map_snap.get("selectable") or []
        if not selectable:
            return None

        with self._lock:
            already_handled = seq == self._last_handled_map_seq
        auto_map = self._can_execute(engine, engine.config.enable_auto_map_advance)

        if len(selectable) >= 2:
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
            if engine.on_map_alert is not None:
                engine.on_map_alert(alert)
            return alert

        with self._lock:
            self.last_map_alert = None
        if not auto_map or already_handled:
            return None

        only = selectable[0]
        ok = bool(self.adapter.execute_map_selection(seq, int(only["branch_type"])))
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

    def poll_battle_info(self, engine: "BattleEngine") -> Optional[Dict[str, Any]]:
        """Handle SceneBattleInformation pre-battle screen: click Battle Start when auto-map is enabled & unpaused."""
        bi_snap = self.adapter.read_battle_info()
        if not bi_snap:
            return None

        seq = int(bi_snap.get("seq", 0))
        with self._lock:
            if seq == self._last_binfo_seq:
                return None
        if not self._can_execute(engine, engine.config.enable_auto_map_advance):
            return None

        with self._lock:
            self._last_binfo_seq = seq

        ok = bool(self.adapter.execute_battle_start(seq, start_battle=True, ops=None))
        return {
            "seq": seq,
            "enemy_name": bi_snap.get("enemy_name", ""),
            "is_boss": bool(bi_snap.get("is_boss")),
            "started": ok,
        }

    def poll_card_selection(self, engine: "BattleEngine") -> Optional[Dict[str, Any]]:
        """Poll post-battle card selection; always advises, auto-picks ONLY when enabled AND not paused."""
        card_snap = self.adapter.read_card_select()
        if not card_snap:
            return None

        seq = int(card_snap.get("seq", 0))
        with self._lock:
            if seq == self._last_advised_card_seq:
                return None
            self._last_advised_card_seq = seq

        # Strictly honor F8 pause contract before auto-picking!
        auto_pick_enabled = self._can_execute(engine, engine.config.enable_auto_pick_card)
        persistent_dir = engine.get_directives().get("persistent", "")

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
            sk_parts = [
                f"{sk['name']}[{sk['kind']} {sk['cost_ap']}AP]:{sk['desc'][:36]}"
                for sk in (c.get("skills") or [])
            ]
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

        llm = engine.llm_client
        invoke_fn = getattr(llm, "invoke_structured_prompt", None) if llm is not None else None
        legacy_fn = getattr(llm, "advise_card_pick", None) if llm is not None else None
        is_cfg_fn = getattr(llm, "is_configured", None) if llm is not None else None
        llm_ready = llm is not None and (not callable(is_cfg_fn) or is_cfg_fn()) and (callable(invoke_fn) or callable(legacy_fn))

        if llm_ready and engine.check_llm_budget():
            try:
                model_used = engine.router.fast_model
                if callable(invoke_fn):
                    sys_prompt = (
                        "你是《兰斯 10》战后宝箱选卡顾问。"
                        "请结合稀有度（UltraRare/Rare > Normal）、是否新卡（首次获得新卡可扩充战术池或触发事件，已有卡可升星提升基础数值）、"
                        "卡牌技能实用性（0费连击、破盾、异常、高倍率输出、回复/支援被动）以及玩家当前阵容与常驻指令，选出最值得拿的一张卡。\n"
                        f"你必须严格输出 JSON 对象 {{\"recommended_index\": <整数>, \"reasoning\": \"<1-2句简短自然的中文理由>\"}}，"
                        f"其中 recommended_index 必须是以下合法候选编号之一：{valid_indices}。"
                    )
                    game_rules = self.adapter.get_game_rules()
                    if game_rules:
                        sys_prompt += f"\n背景规则：{game_rules}"
                    parsed, usage = invoke_fn(sys_prompt, prompt_text, _CardPickChoice, model_used)
                    rec_idx = parsed.recommended_index if parsed.recommended_index in valid_indices else valid_indices[0]
                    reasoning = parsed.reasoning.strip()
                else:
                    rec_idx, reasoning, usage = legacy_fn(
                        card_context=prompt_text,
                        valid_indices=valid_indices,
                        model=model_used,
                        game_rules=self.adapter.get_game_rules(),
                    )
                if usage is not None:
                    cost_usd = engine.usage_tracker.record(model_used, usage)
            except Exception as err:
                reasoning = f"（选卡分析调用失败：{err}）"
        else:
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
            auto_picked = bool(self.adapter.execute_card_pick(seq, rec_idx))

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
        if engine.on_card_advice is not None:
            engine.on_card_advice(advice)
        return advice
