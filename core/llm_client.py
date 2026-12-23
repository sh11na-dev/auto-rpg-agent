"""OpenAI-compatible LLM client with structured outputs, JSON fallback, Turn Plan, usage, and vision."""

from __future__ import annotations

import re
from typing import Any, List, Optional, Tuple, Type, TypeVar

from openai import OpenAI
from pydantic import BaseModel

from core.config import LLMConfig
from core.protocol import ActionCommand, ActionPlan, BattleState
from core.usage import TokenUsage, estimate_tokens

TModel = TypeVar("TModel", bound=BaseModel)

BASE_SYSTEM_PROMPT = """You are AutoRPG-Agent, a tactical AI playing a single-player turn-based RPG strictly within the game's rules.

Your goal is to win efficiently while keeping allies alive and respecting all resource, cooldown, and targeting constraints.

Hard constraints:
1. You MUST pick `action_id` from `available_actions` where `usable` is `true` (and `remaining_uses` is null or > 0).
2. If the chosen action has a non-empty `valid_targets` list, `target_id` MUST be one of those exact IDs.
3. If `valid_targets` is omitted or empty (AoE, self/party buff, auto-target, or end_turn), `target_id` MUST be `null`.
4. Read `recent_events`, enemy `intent`, `buffs`, `shield`, `resources`, and `extra_context` carefully before deciding.
5. Output ONLY valid JSON matching this exact schema:
   {"reasoning": "concise tactical explanation", "action_id": "...", "target_id": null or "..."}
"""

PLAN_SYSTEM_PROMPT = """You are AutoRPG-Agent, a tactical AI playing a single-player turn-based RPG strictly within the game's rules.

Your goal is to plan an optimal ordered sequence of actions for the CURRENT player turn (enemies will not act until this turn ends or `end_turn` is executed).

Hard constraints:
1. Output 1 to {max_steps} consecutive steps in `steps` that can be legally executed in order starting from the current resources and skill limits.
2. Track AP / resource costs and per-turn skill uses across steps (do NOT repeat the same 1-per-turn skill twice, and do NOT exceed available AP).
3. Each step's `action_id` must be currently usable (or remain legal when reached), and `target_id` must match `valid_targets` (or MUST be `null` whenever `valid_targets` is omitted or empty).
4. Include `end_turn` as the final step once AP is spent or no productive actions remain. If an outcome is uncertain (e.g., may kill target early), keep the sequence concise—the engine automatically re-validates every step before executing it.
5. Output ONLY valid JSON matching this exact schema:
   {{"reasoning": "turn-level tactical plan", "steps": [{{"reasoning": "step reason", "action_id": "...", "target_id": null or "..."}}]}}
"""


def _extract_json_object(raw_text: str) -> str:
    """Extract JSON payload even if a model wraps it in markdown fences."""
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _extract_usage(response: Any, prompt_text_fallback: str, output_text_fallback: str) -> TokenUsage:
    """Extract exact token usage from OpenAI-compatible responses, with clean fallback estimation."""
    usage = getattr(response, "usage", None)
    if usage is not None:
        prompt_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tok = int(getattr(usage, "total_tokens", 0) or (prompt_tok + completion_tok))
        cached_tok = 0
        details = getattr(usage, "prompt_tokens_details", None)
        if details is not None:
            cached_tok = int(getattr(details, "cached_tokens", 0) or 0)
        elif hasattr(usage, "prompt_cache_hit_tokens"):
            cached_tok = int(getattr(usage, "prompt_cache_hit_tokens", 0) or 0)
        if prompt_tok or completion_tok or total_tok:
            return TokenUsage(
                prompt_tokens=prompt_tok,
                completion_tokens=completion_tok,
                cached_tokens=cached_tok,
                total_tokens=total_tok,
                estimated=False,
            )

    est_in = estimate_tokens(prompt_text_fallback)
    est_out = estimate_tokens(output_text_fallback)
    return TokenUsage(
        prompt_tokens=est_in,
        completion_tokens=est_out,
        total_tokens=est_in + est_out,
        estimated=True,
    )


class OpenAICompatibleLLMClient:
    """LLM client supporting OpenAI, Gemini (OpenAI endpoint), DeepSeek, and Ollama."""

    def __init__(self, config: LLMConfig, client: Optional[OpenAI] = None) -> None:
        self.config = config
        self._explicit_client = client
        self._client: Optional[OpenAI] = client

    def is_configured(self) -> bool:
        if self._explicit_client is not None:
            return True
        if "localhost" in self.config.base_url or "127.0.0.1" in self.config.base_url:
            return True
        return bool(self.config.resolve_api_key())

    def _get_client(self) -> OpenAI:
        if self._client is None:
            api_key = self.config.resolve_api_key() or "ollama"
            self._client = OpenAI(
                api_key=api_key,
                base_url=self.config.base_url,
                timeout=self.config.timeout_seconds,
            )
        return self._client

    def build_messages(
        self,
        state: BattleState,
        game_rules: str = "",
        retry_feedback: Optional[List[str]] = None,
        plan_mode: bool = False,
        max_plan_steps: int = 6,
    ) -> List[dict[str, Any]]:
        """Construct chat messages using compact JSON and optional battle screenshots."""
        system_prompt = (
            PLAN_SYSTEM_PROMPT.format(max_steps=max_plan_steps)
            if plan_mode
            else BASE_SYSTEM_PROMPT
        )
        if game_rules.strip():
            system_prompt = f"{system_prompt}\nGame-specific rules:\n{game_rules.strip()}\n"
        if self.config.enable_commentary and self.config.commentary_prompt.strip():
            system_prompt = f"{system_prompt}\nCommentary style:\n{self.config.commentary_prompt.strip()}\n"

        state_json = state.to_prompt_json(compact=self.config.compact_prompt)
        user_text_parts = [
            "Current BattleState JSON:",
            state_json,
            (
                f"Return an ActionPlan JSON of 1..{max_plan_steps} ordered steps for this turn."
                if plan_mode
                else "Choose the single best legal action now."
            ),
        ]

        if retry_feedback:
            feedback_lines = "\n".join(f"- {msg}" for msg in retry_feedback)
            user_text_parts.append(
                "\nIMPORTANT: Your previous attempt(s) were rejected for invalid output:\n"
                f"{feedback_lines}\n"
                "Fix the mistake and return strictly legal JSON."
            )

        user_text = "\n\n".join(user_text_parts)

        if self.config.enable_vision and state.screenshot_b64:
            user_content: Any = [
                {"type": "text", "text": user_text},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{state.screenshot_mime};base64,{state.screenshot_b64}",
                    },
                },
            ]
        else:
            user_content = user_text

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    def decide(
        self,
        state: BattleState,
        model: str,
        game_rules: str = "",
        retry_feedback: Optional[List[str]] = None,
    ) -> ActionCommand:
        """Query the configured model and return a single ActionCommand."""
        cmd, _ = self.decide_with_usage(
            state=state,
            model=model,
            game_rules=game_rules,
            retry_feedback=retry_feedback,
        )
        return cmd

    def decide_with_usage(
        self,
        state: BattleState,
        model: str,
        game_rules: str = "",
        retry_feedback: Optional[List[str]] = None,
    ) -> Tuple[ActionCommand, TokenUsage]:
        """Query the configured model and return (ActionCommand, TokenUsage)."""
        messages = self.build_messages(
            state=state,
            game_rules=game_rules,
            retry_feedback=retry_feedback,
            plan_mode=False,
        )
        return self._invoke_structured(model=model, messages=messages, schema_cls=ActionCommand)

    def decide_plan_with_usage(
        self,
        state: BattleState,
        model: str,
        game_rules: str = "",
        retry_feedback: Optional[List[str]] = None,
        max_plan_steps: int = 6,
    ) -> Tuple[ActionPlan, TokenUsage]:
        """Query the configured model for a same-turn multi-step ActionPlan + TokenUsage."""
        messages = self.build_messages(
            state=state,
            game_rules=game_rules,
            retry_feedback=retry_feedback,
            plan_mode=True,
            max_plan_steps=max_plan_steps,
        )
        return self._invoke_structured(model=model, messages=messages, schema_cls=ActionPlan)

    def review_battle(
        self,
        battle_summary: str,
        model: str,
        game_rules: str = "",
    ) -> Tuple[str, TokenUsage]:
        """Generate a concise post-battle tactical debrief and improvement evaluation."""
        client = self._get_client()
        system_text = (
            "你是一名简练犀利且严格尊重游戏规则的 RPG 战后复盘教练。请根据刚结束的战斗记录，用中文给出 3-4 条简短复盘评价：\n"
            "1. 整体表现评分（S/A/B/C）与一句话总结；\n"
            "2. 关键胜负手或亮点操作；\n"
            "3. 资源（AP/MP/道具/血线）或出牌顺序上可优化的失误；\n"
            "4. 下一场类似战斗的战术建议。\n"
            "严格约束：必须以战报中每一步列出的『当时仍可用动作』为事实依据！如果某步已标注无可用攻击技（例如该回合攻击卡已全部用完），"
            "严禁臆造或建议“应该继续进攻”，而应结合留AP到下回合或防御的真实取舍来评价。\n"
            "不要复述原始 JSON，控制在 200 字以内。"
        )
        if game_rules.strip():
            system_text += f"\n\n游戏背景规则：{game_rules.strip()}"
        messages = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": battle_summary},
        ]
        prompt_fallback = self._flatten_messages_text(messages)
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.3,
        )
        text = (response.choices[0].message.content or "").strip()
        usage = _extract_usage(response, prompt_fallback, text)
        return text, usage

    def review_battle_with_lesson(
        self,
        battle_summary: str,
        model: str,
        game_rules: str = "",
        existing_memory: str = "",
    ) -> Tuple[str, str, str, TokenUsage]:
        """Single-call post-battle review + optional concise Reflexion lesson extraction."""
        from typing import Literal as _Literal
        from pydantic import BaseModel as _BaseModel

        class _ReviewAndLesson(_BaseModel):
            review_text: str
            lesson_scope: _Literal["none", "global", "enemy"] = "none"
            lesson_text: str = ""

        system_text = (
            "你是一名简练犀利且严格尊重游戏规则的 RPG 战后复盘教练，同时负责维护跨场『实战经验本』。\n"
            "请根据刚结束的战斗记录与实测结算（含超杀率、宝箱率、是否掉箱等反馈），严格输出 JSON：\n"
            "{\n"
            '  "review_text": "<中文复盘，含评分S/A/B/C、亮点、可优化点、下场建议，200字以内>",\n'
            '  "lesson_scope": "none" | "global" | "enemy",\n'
            '  "lesson_text": "<若本场发现值得长期记住的新规律/Boss对策/超杀与AP教训，浓缩成1句<=55字的实战经验；若无新价值或经验本已有同类内容，则 lesson_scope 填 none 且此处留空>"\n'
            "}\n"
            "严格约束：\n"
            "1. 必须以战报中每一步列出的『当时仍可用动作』和『实测结算』为事实依据；若某步已标注无可用攻击技，严禁臆造“应该继续进攻”。\n"
            "2. 不要把偶然暴击或废话写入经验本；只有可复用规律（如超杀提高宝箱率、Boss特定回合机制、连击/属性克制教训）才提炼为 lesson_text。"
        )
        if game_rules.strip():
            system_text += f"\n\n游戏背景规则：{game_rules.strip()}"
        if existing_memory.strip():
            system_text += f"\n\n当前经验本已有记录（避免重复写入）：\n{existing_memory.strip()}"

        messages = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": battle_summary},
        ]
        parsed, usage = self._invoke_structured(model=model, messages=messages, schema_cls=_ReviewAndLesson)
        return (
            parsed.review_text.strip(),
            parsed.lesson_scope,
            parsed.lesson_text.strip(),
            usage,
        )

    def advise_card_pick(
        self,
        card_context: str,
        valid_indices: List[int],
        model: str,
        game_rules: str = "",
    ) -> Tuple[int, str, TokenUsage]:
        """Recommend the best post-battle reward card index with concise Chinese reasoning."""
        from pydantic import BaseModel as _BaseModel

        class _CardPickChoice(_BaseModel):
            recommended_index: int
            reasoning: str

        sys_prompt = (
            "你是《兰斯 10》战后宝箱选卡顾问。"
            "请结合稀有度（UltraRare/Rare > Normal）、是否新卡（首次获得新卡可扩充战术池或触发事件，已有卡可升星提升基础数值）、"
            "卡牌技能实用性（0费连击、破盾、异常、高倍率输出、回复/支援被动）以及玩家当前阵容与常驻指令，选出最值得拿的一张卡。\n"
            f"你必须严格输出 JSON 对象 {{\"recommended_index\": <整数>, \"reasoning\": \"<1-2句简短自然的中文理由>\"}}，"
            f"其中 recommended_index 必须是以下合法候选编号之一：{valid_indices}。"
        )
        if game_rules:
            sys_prompt += f"\n背景规则：{game_rules}"

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": card_context},
        ]
        parsed, usage = self._invoke_structured(model=model, messages=messages, schema_cls=_CardPickChoice)
        idx = parsed.recommended_index if parsed.recommended_index in valid_indices else valid_indices[0]
        return idx, parsed.reasoning.strip(), usage

    def advise_party_and_bonuses(
        self,
        party_context: str,
        valid_bonus_indices: List[int],
        valid_card_ids: List[str],
        avail_slots: int,
        bonus_avail_pts: int,
        model: str,
        game_rules: str = "",
    ) -> Tuple[List[int], List[int], List[str], str, TokenUsage]:
        """Recommend PartyBonus toggles and optimal Leader card lineup (respecting 1-card-per-faction rule)."""
        from pydantic import BaseModel as _BaseModel, Field as _Field

        class _PartyPlan(_BaseModel):
            enable_bonus_indices: List[int] = _Field(default_factory=list)
            disable_bonus_indices: List[int] = _Field(default_factory=list)
            desired_card_ids: List[str] = _Field(default_factory=list)
            reasoning: str

        sys_prompt = (
            "你是《兰斯 10》战前部队加成与出战编队军师。请结合前方节点类型（普通杂兵 vs Boss/魔人/强敌）、我方血线、副本有利属性与卡池，判断是否需要针对性调整：\n"
            "0. 针对性调整原则：面对 Boss/魔人/强敌、血线偏低或特殊克制需求时，完全可以通过 disable_bonus_indices 关闭打杂兵用的加成（如穷追猛打/EXP强化），再通过 enable_bonus_indices 换上针对性加成（如『更换领队』战中换人、『ＨＰ增加』、『ＡＰ最大值强化』、『ＡＰ恢复强化』、『物理/魔法伤害增加』等），并换上对应的治疗/净化/控场/弱点主力卡！仅当打当前普通杂兵已经完全够用时，才留空表示无需调整。\n"
            "1. 部队加成规则：若有未使用点数（bonus_avail_pts > 0），请把可用点数尽量用完；若需替换已开加成，请同时把要关的编号填进 disable_bonus_indices、要开的填进 enable_bonus_indices（严禁动固定加成）。"
            "仅填写需要新开启的编号到 enable_bonus_indices（最多不超过可用点数 + disable 数量，严禁动固定加成）；不需要调整则留空。\n"
            "2. 编队规则：每个势力（org_id）最多只能上阵 1 名队长卡！desired_card_ids 必须填写**完整的最终出战阵容列表**（包含你想保留的已在队卡牌 + 新加入卡牌，总人数不超过可用出战位），切勿只填新增的那 1-2 张而把原队员漏掉！\n"
            "3. 必须严格输出 JSON 对象："
            '{"enable_bonus_indices": [整数], "disable_bonus_indices": [整数], "desired_card_ids": ["卡牌ID", ...], "reasoning": "<1-2句简短中文理由>"}。\n'
            f"合法可开关加成编号：{valid_bonus_indices}；合法可出战卡牌 ID 必须在提供的卡池中。"
            "若当前编队已很合理无需更换，desired_card_ids 可留空。"
        )
        if game_rules:
            sys_prompt += f"\n背景规则：{game_rules}"

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": party_context},
        ]
        parsed, usage = self._invoke_structured(model=model, messages=messages, schema_cls=_PartyPlan)
        valid_bset = set(valid_bonus_indices)
        valid_cset = set(valid_card_ids)
        en_b = [i for i in parsed.enable_bonus_indices if i in valid_bset]
        dis_b = [i for i in parsed.disable_bonus_indices if i in valid_bset and i not in en_b]
        cards = [c for c in dict.fromkeys(parsed.desired_card_ids) if c in valid_cset][: max(1, avail_slots + 2)]
        return en_b, dis_b, cards, parsed.reasoning.strip(), usage

    def _invoke_structured(
        self,
        model: str,
        messages: List[dict[str, Any]],
        schema_cls: Type[TModel],
    ) -> Tuple[TModel, TokenUsage]:
        client = self._get_client()
        prompt_text_fallback = self._flatten_messages_text(messages)

        parse_fn = getattr(client.chat.completions, "parse", None)
        if parse_fn is None and hasattr(client, "beta"):
            parse_fn = getattr(client.beta.chat.completions, "parse", None)

        if callable(parse_fn):
            try:
                parsed_resp = parse_fn(
                    model=model,
                    messages=messages,
                    temperature=self.config.temperature,
                    response_format=schema_cls,
                )
                msg = parsed_resp.choices[0].message
                parsed = getattr(msg, "parsed", None)
                raw_content = getattr(msg, "content", None) or ""
                if isinstance(parsed, schema_cls):
                    out_fallback = raw_content or parsed.model_dump_json()
                    return parsed, _extract_usage(parsed_resp, prompt_text_fallback, out_fallback)
                if raw_content.strip():
                    result = schema_cls.model_validate_json(_extract_json_object(raw_content))
                    return result, _extract_usage(parsed_resp, prompt_text_fallback, raw_content)
            except Exception as parse_err:
                if self._should_fallback_to_json_mode(parse_err):
                    return self._decide_json_mode(client, model, messages, schema_cls, prompt_text_fallback)
                raise

        return self._decide_json_mode(client, model, messages, schema_cls, prompt_text_fallback)

    def _decide_json_mode(
        self,
        client: OpenAI,
        model: str,
        messages: List[dict[str, Any]],
        schema_cls: Type[TModel],
        prompt_text_fallback: str,
    ) -> Tuple[TModel, TokenUsage]:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=self.config.temperature,
                response_format={"type": "json_object"},
            )
        except Exception as err:
            if self._should_fallback_to_json_mode(err):
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=self.config.temperature,
                )
            else:
                raise

        raw_content = response.choices[0].message.content or ""
        if not raw_content.strip():
            raise ValueError("LLM returned an empty response")
        result = schema_cls.model_validate_json(_extract_json_object(raw_content))
        return result, _extract_usage(response, prompt_text_fallback, raw_content)

    @staticmethod
    def _flatten_messages_text(messages: List[dict[str, Any]]) -> str:
        parts: List[str] = []
        for m in messages:
            content = m.get("content", "")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        parts.append(str(item.get("text", "")))
        return "\n".join(parts)

    @staticmethod
    def _should_fallback_to_json_mode(err: Exception) -> bool:
        msg = str(err).lower()
        fallback_markers = (
            "response_format",
            "json_schema",
            "structured",
            "unsupported",
            "not implemented",
            "invalid_request_error",
            "400",
        )
        return any(marker in msg for marker in fallback_markers)
