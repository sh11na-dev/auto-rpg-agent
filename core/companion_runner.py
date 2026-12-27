"""Lightweight, low-latency local companion runner for AutoRPG-Agent.

Bridges `BattleSessionService(allow_world_actions=True)`, `MCPHudBridge` /
`pet_overlay_ui`, and any OpenAI-compatible LLM (e.g. DeepSeek) over a persistent
HTTPS keep-alive connection for sub-second turn planning, spoken chat/directives,
map fork advice, and treasure card selection.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.campaign_journal import CampaignJournal, DEFAULT_JOURNAL_DIR
from core.config import (
    AppConfig,
    AutomationConfig,
    LLMConfig,
    ResolvedAutomationPolicy,
    load_config,
)
from core.mcp_service import BattleSessionService
from core.pet_overlay_ui import match_spoken_save_confirm
from core.voice import match_spoken_fork_choice

# ---------------------------------------------------------------------------
# Compact System Prompts (< 1 KB each, strict JSON contracts, zero examples)
# ---------------------------------------------------------------------------

_INTENT_SYSTEM_PROMPT = (
    "你是单机RPG实时语音陪玩助手。根据当前游戏状态与玩家原话，判断意图并给出自然简短的中文口语回复。\n"
    "意图枚举：\n"
    "- chat: 闲聊、提问或评价，不改变托管状态。\n"
    "- start: 要求开始托管推图或开打。\n"
    "- resume: 要求解除暂停并继续托管。\n"
    "- pause: 要求暂停托管或稍等。\n"
    "- directive: 给出明确战斗/养成战术指令（需提炼到 directive 字段供下回合优先执行）。\n"
    "- stop: 要求关闭伴游程序或彻底退出。\n"
    "约束：\n"
    "1. 只输出严格JSON：{\"intent\":\"chat|start|pause|resume|directive|stop\",\"reply\":\"15-25字自然口语\",\"directive\":\"\"}。\n"
    "2. 非 directive 时 directive 置为空字符串。\n"
    "3. reply 不得包含Markdown符号或括号舞台说明。"
)

_BATTLE_SYSTEM_PROMPT = (
    "你是单机RPG实时战术伴游AI。基于当前回合战场JSON规划本回合最优连招并口语播报。\n"
    "硬性约束：\n"
    "1. steps 数组仅可包含 usable_skills 中存在的 action_id，可按顺序放1到max_steps步。\n"
    "2. 严格遵守 AP 预算，累计 cost_ap 不得超过 resources.AP；同一技能同回合不得超过 remaining_uses（未注明则最多1次）。\n"
    "3. 若存在 pending_directive，在合法前提下优先满足该玩家指令。\n"
    "4. 优先针对敌方弱点、威胁意图与护盾制定击杀/破防/保命连招；AP用尽或无收益动作时以 end_turn 收尾。\n"
    "5. 只输出严格JSON：{\"steps\":[\"action_id\",...],\"say\":\"15-25字自然口语播报\"}。"
)

_SINGLE_STEP_BATTLE_SYSTEM_PROMPT = (
    "你是单机RPG实时战术伴游AI。为当前行动角色（allies 中 is_active=true）从 usable_skills 中选择1个最优技能或道具并口语播报。\n"
    "硬性约束：\n"
    "1. action_id 必须存在于 usable_skills 中；若该动作存在非空 valid_targets，则 target_id 必须是其中之一，否则置为 null。\n"
    "2. 严格遵守 MP/TP/AP 等资源消耗；队友血量危险或阵亡时优先使用治疗/复活技能并指定对应友方 target_id。\n"
    "3. 若存在 pending_directive，在合法前提下优先满足该玩家指令。\n"
    "4. 只输出严格JSON，包含 steps（仅1个含 action_id 与 target_id 的对象）和 say（15-25字自然口语）两个键。"
)

_FORK_SYSTEM_PROMPT = (
    "你是单机RPG实时路线顾问。遇到地图分岔路时结合当前队伍HP与各路线说明给出推荐并征求玩家确认。\n"
    "硬性约束：\n"
    "1. recommended_index 必须是输入 options 中存在的整数 index。\n"
    "2. reason 控制在15字以内，直指收益或风险。\n"
    "3. say 控制在18-28字，自然口语说出推荐路线与理由并询问玩家确认。\n"
    "4. 只输出严格JSON：{\"recommended_index\":0,\"reason\":\"...\",\"say\":\"...\"}。"
)

_CARD_SYSTEM_PROMPT = (
    "你是单机RPG宝箱选卡顾问。综合候选卡与当前阵容直接决定拿取哪张卡。\n"
    "优先级原则：\n"
    "1. 带非空 on_get_event（触发参战/剧情事件）的卡具有最高优先级。\n"
    "2. 其次综合稀有度、是否新卡、ATK/HP 面板、技能实用度及阵容补缺。\n"
    "硬性约束：\n"
    "1. pick_index 必须是输入 candidates 中存在的整数 index。\n"
    "2. say 控制在15-25字，自然口语说明拿哪张卡及核心原因。\n"
    "3. 只输出严格JSON：{\"pick_index\":0,\"say\":\"...\"}。"
)

_REVIEW_SYSTEM_PROMPT = (
    "你是单机RPG语音陪玩助手。对刚结束的一场硬仗或BOSS战做1句简短自然的战后复盘（15-28字）。\n"
    "只输出严格JSON：{\"say\":\"...\"}，不要使用Markdown。"
)

_AUTONOMOUS_FORK_SYSTEM_PROMPT = (
    "你是单机RPG自主运营AI。结合周目日记摘要、当前队伍状态与各条路线，直接拍板选择收益最高且风险可控的路线。\n"
    "硬性约束：\n"
    "1. chosen_index 必须是输入 options 中存在的整数 index；reason 控制在15字以内。\n"
    "2. say 控制在15-25字，自然口语说明为什么走这条路。\n"
    "3. 只输出严格JSON：{\"chosen_index\":0,\"reason\":\"...\",\"say\":\"...\"}。"
)

_DIALOG_CHOICE_SYSTEM_PROMPT = (
    "你是单机RPG自主运营AI。根据周目日记摘要、弹窗类型与可选项，直接拍板选择最利于当前周目推进的一项。\n"
    "硬性约束：\n"
    "1. option_index 必须是输入 options 中存在的整数 index；reason 控制在15字以内。\n"
    "2. say 控制在15-25字，自然口语说明选了哪项及理由。\n"
    "3. 只输出严格JSON：{\"option_index\":0,\"reason\":\"...\",\"say\":\"...\"}。"
)

_DIALOG_CONFIRM_SYSTEM_PROMPT = (
    "你是单机RPG剧情选项顾问。根据周目日记摘要、弹窗类型与可选项，推荐最合适的一项并征求玩家确认。\n"
    "硬性约束：\n"
    "1. option_index 必须是输入 options 中存在的整数 index；reason 控制在15字以内。\n"
    "2. say 控制在18-28字，自然口语说出推荐项与理由并询问玩家确认。\n"
    "3. 只输出严格JSON，包含 option_index、reason、say 三个键。"
)

_MAP_EXPLORE_SYSTEM_PROMPT = (
    "你是单机RPG大地图自主探索AI。根据当前地图坐标、队伍状态、可达事件/出口与周目目标，决定下一步探索行动。\n"
    "硬性约束：\n"
    "1. explore_action 仅可为 interact_event、move_to 或 recover_heal；若 needs_heal 且 can_heal_out_of_battle 为真则优先 recover_heal。\n"
    "2. 选 interact_event 时 event_id 必须是输入 events 或 exits 中 reachable=true 的整数 event_id，优先探索 visited=false 目标；选 move_to 时给出合法非负整数 x 与 y。\n"
    "3. next_goal 用15字以内概括下一步探索目标；say 用15-25字自然口语说明去向与理由。\n"
    "4. 只输出严格JSON，包含 explore_action、event_id、x、y、next_goal、say 六个键。"
)

_CP_SELECT_SYSTEM_PROMPT = (
    "你是单机RPG周目战略规划AI。结合可用CP点数、开局模式与加成选项，挑出总消耗不超过avail_points且性价比最高的加成组合。\n"
    "硬性约束：\n"
    "1. toggle_indices 仅包含输入 options 中 enabled=true 的整数 index，且净消耗不得超过 avail_points。\n"
    "2. 优先保障开局稳定、关键资源获取与阵容成长收益。\n"
    "3. say 控制在18-28字，自然口语说明本次CP加点思路。\n"
    "4. 只输出严格JSON：{\"toggle_indices\":[0],\"say\":\"...\"}。"
)

_STRATEGY_SELECT_SYSTEM_PROMPT = (
    "你是单机RPG大战略规划AI。结合当前回合、人类死亡率、四国战况、可选任务或据点事件与周目记忆，选择最优一项推进。\n"
    "硬性约束：\n"
    "1. quest_index 必须是输入 quests 中存在的整数 index；若有 pending_directive 且存在合法对应项则优先满足。\n"
    "2. 优先解救濒危或交战国、推进主线与高收益据点事件；仅当无更好可选任务时才选择 is_end_turn 项。\n"
    "3. next_goal 用15字以内概括下一步战略目标；say 用18-28字自然口语解释为何选该任务或据点事件。\n"
    "4. 只输出严格JSON，包含 quest_index（整数）、next_goal（字符串）、say（字符串）三个键。"
)

_FOOD_TICKET_SYSTEM_PROMPT = (
    "你是单机RPG养成规划AI。结合剩余食券、可强化卡牌面板与周目记忆，决定给哪张卡使用食券或结束强化。\n"
    "硬性约束：\n"
    "1. op 仅可为 pick_card 或 finish；选 pick_card 时 card_index 必须是输入 cards 中 cost<=food_ticket 的整数 index。\n"
    "2. 优先投资主力核心输出或高星高攻成长卡；无划算目标时选择 finish。\n"
    "3. say 用15-25字自然口语说明给哪张卡吃食券及理由，或说明为何结束强化。\n"
    "4. 只输出严格JSON，包含 op（字符串）、card_index（整数）、say（字符串）三个键。"
)

# ---------------------------------------------------------------------------
# Fast zero-latency control word tables
# ---------------------------------------------------------------------------

_NEGATION_GUARDS = ("别", "不要", "不用", "先不", "不急", "等等再", "先聊", "不是", "吗", "呢", "?")
_TAIL_STRIP_CHARS = " 　。！!？?，,、~～呀啊吧呢啦嘞嘛哦哈"

_FAST_PAUSE_WORDS = frozenset(
    {
        "暂停",
        "暂停一下",
        "先暂停",
        "先暂停一下",
        "停",
        "停一下",
        "先停",
        "停下",
        "先停下",
        "停一停",
        "停一会儿",
        "等一下",
        "先等等",
        "等会",
        "等会儿",
        "pause",
    }
)
_FAST_START_WORDS = frozenset(
    {"开推", "开始", "开始推图", "出发", "开打", "推图", "动起来", "start"}
)
_FAST_RESUME_WORDS = frozenset(
    {"继续", "继续推图", "继续打", "继续吧", "接着推", "接着打", "恢复", "走吧", "resume"}
)
_FAST_STOP_WORDS = frozenset(
    {"退出", "结束托管", "关掉", "下班", "停止托管", "关闭伴游", "stop", "exit", "quit"}
)
_SAVE_REQUEST_PHRASES = ("存档", "存个档", "存一下档", "保存一下", "保存进度", "帮我存", "先存个档", "存盘")
_LOAD_REQUEST_PHRASES = ("读档", "读个档", "读取存档", "读一下档", "加载存档", "帮我读档")
_MAX_SAVE_SLOT = 999
_DANGEROUS_DIALOG_KEYWORDS = ("覆盖", "删除", "放弃", "结束", "初始化", "重置", "消去", "破弃")
_DIALOG_CANCEL_PHRASES = (
    "取消",
    "算了",
    "我自己点",
    "我自己选",
    "自己点",
    "自己选",
    "先不选",
    "别选",
    "不用选",
    "不用你选",
    "我来点",
)


def _is_op_failed(val: Any) -> bool:
    """Treat both boolean False and integer 0 as explicit engine rejection/failure."""
    return val is False or (isinstance(val, int) and val == 0)

_NORMAL_RARITY = frozenset({"", "normal", "0", "通常", "common", "普通"})
_RARE_RANK = {
    "legend": 5,
    "ssr": 5,
    "ur": 5,
    "gold": 4,
    "金": 4,
    "sr": 4,
    "superrare": 4,
    "rare": 3,
    "银": 3,
    "r": 3,
    "稀有": 3,
    "uncommon": 2,
    "normal": 1,
    "普通": 1,
    "通常": 1,
}


def _extract_json_object(raw_text: str) -> str:
    """Extract a JSON object from raw model text, stripping optional markdown fences."""
    text = (raw_text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        return fence.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _has_proxy_env(scheme: str) -> bool:
    """Check whether proxy environment variables are active for the target scheme."""
    scheme_l = (scheme or "https").lower()
    keys = ["ALL_PROXY", "all_proxy"]
    if scheme_l == "https":
        keys.extend(["HTTPS_PROXY", "https_proxy"])
    elif scheme_l == "http":
        keys.extend(["HTTP_PROXY", "http_proxy"])
    return any(bool(os.environ.get(k, "").strip()) for k in keys)


def _compact_one_line(text: str, max_len: int = 80) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if len(clean) > max_len:
        return clean[: max_len - 1] + "…"
    return clean or "-"


# ---------------------------------------------------------------------------
# Persistent HTTPS Keep-Alive OpenAI-Compatible Client
# ---------------------------------------------------------------------------


class FastLLMClient:
    """Low-latency OpenAI-compatible chat client reusing a persistent HTTPS connection.

    Never logs or exposes API keys in output or error messages.
    Falls back transparently to `urllib.request` when proxy env vars are configured.
    """

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.base_url = (config.base_url or "https://api.openai.com/v1").rstrip("/")
        self.fast_model = config.fast_model
        self.smart_model = config.smart_model or config.fast_model
        self.temperature = float(config.temperature)
        self.timeout_seconds = max(1.0, float(config.timeout_seconds))

        parsed = urllib.parse.urlparse(self.base_url)
        self._scheme = (parsed.scheme or "https").lower()
        self._host = parsed.hostname or ""
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        base_path = parsed.path.rstrip("/")
        if base_path.endswith("/chat/completions"):
            self._endpoint_path = base_path
        else:
            self._endpoint_path = f"{base_path}/chat/completions"
        self._full_url = f"{self._scheme}://{parsed.netloc}{self._endpoint_path}"

        self._lock = threading.Lock()
        self._conn: Optional[http.client.HTTPConnection] = None
        self._ssl_context = ssl.create_default_context() if self._scheme == "https" else None

    def is_configured(self) -> bool:
        if self._host in ("localhost", "127.0.0.1"):
            return True
        return bool(self.config.resolve_api_key())

    def _resolve_headers(self) -> Dict[str, str]:
        api_key = self.config.resolve_api_key()
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Connection": "keep-alive",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _close_conn_locked(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _ensure_conn_locked(self) -> http.client.HTTPConnection:
        if self._conn is None:
            if self._scheme == "https":
                self._conn = http.client.HTTPSConnection(
                    self._host,
                    self._port,
                    timeout=self.timeout_seconds,
                    context=self._ssl_context,
                )
            else:
                self._conn = http.client.HTTPConnection(
                    self._host,
                    self._port,
                    timeout=self.timeout_seconds,
                )
        return self._conn

    def close(self) -> None:
        with self._lock:
            self._close_conn_locked()

    def _post_keepalive(self, body_bytes: bytes) -> Tuple[int, bytes]:
        headers = self._resolve_headers()
        last_err: Optional[Exception] = None
        with self._lock:
            for attempt in range(2):
                conn = self._ensure_conn_locked()
                try:
                    conn.request("POST", self._endpoint_path, body=body_bytes, headers=headers)
                    resp = conn.getresponse()
                    raw = resp.read()
                    status = int(resp.status)
                    if resp.will_close:
                        self._close_conn_locked()
                    return status, raw
                except (http.client.HTTPException, OSError) as err:
                    last_err = err
                    self._close_conn_locked()
                    if attempt == 1:
                        break
        raise RuntimeError(f"LLM HTTPS request failed ({type(last_err).__name__}: {last_err})")

    def _post_via_urllib(self, body_bytes: bytes) -> Tuple[int, bytes]:
        headers = self._resolve_headers()
        req = urllib.request.Request(
            self._full_url,
            data=body_bytes,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                return int(getattr(resp, "status", 200)), resp.read()
        except urllib.error.HTTPError as err:
            raw = err.read() if hasattr(err, "read") else b""
            return int(err.code), raw
        except urllib.error.URLError as err:
            raise RuntimeError(f"LLM proxy request failed ({type(err.reason).__name__})") from None

    def _send_request(self, payload: Dict[str, Any]) -> Tuple[int, bytes]:
        body_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if _has_proxy_env(self._scheme):
            return self._post_via_urllib(body_bytes)
        return self._post_keepalive(body_bytes)

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: int = 256,
        json_mode: bool = True,
    ) -> Tuple[str, int]:
        """Send a chat completion request and return `(content_text, elapsed_ms)`."""
        chosen_model = model or self.fast_model
        temp = self.temperature if temperature is None else float(temperature)
        payload: Dict[str, Any] = {
            "model": chosen_model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": int(max_tokens),
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        t0 = time.perf_counter()
        status, raw = self._send_request(payload)

        # Compatibility fallback: some OpenAI-compatible servers reject response_format=json_object
        if status == 400 and json_mode:
            payload.pop("response_format", None)
            status, raw = self._send_request(payload)

        elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))

        if status < 200 or status >= 300:
            snippet = _compact_one_line(raw.decode("utf-8", errors="replace"), 160)
            raise RuntimeError(f"LLM HTTP {status}: {snippet}")

        data = json.loads(raw.decode("utf-8", errors="replace"))
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("LLM response missing choices.")
        message = choices[0].get("message") or {}
        content = str(message.get("content") or "").strip()
        return content, elapsed_ms

    def chat_json(
        self,
        messages: List[Dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: int = 256,
    ) -> Tuple[Dict[str, Any], int]:
        """Call `chat()` and parse a JSON object from the returned content."""
        content, elapsed_ms = self.chat(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        extracted = _extract_json_object(content)
        parsed = json.loads(extracted)
        if not isinstance(parsed, dict):
            raise ValueError("LLM JSON output is not an object.")
        return parsed, elapsed_ms


# ---------------------------------------------------------------------------
# Battle Plan Sanitizer & Fallback Helper
# ---------------------------------------------------------------------------


def _estimate_skill_score(action: Dict[str, Any]) -> Tuple[int, float, int]:
    """Score a usable non-end_turn skill for safe fallback selection (higher is better)."""
    category = str(action.get("category") or "other").lower()
    desc = str(action.get("description") or "")
    name = str(action.get("name") or "")
    cost = action.get("cost") if isinstance(action.get("cost"), dict) else {}
    cost_ap = int(cost.get("AP", action.get("cost_ap", 0)) or 0)

    cat_priority = {
        "attack": 4,
        "magic": 4,
        "debuff": 2,
        "support": 2,
        "heal": 1,
        "other": 1,
    }.get(category, 1)

    # Extract largest multiplier or damage number hinted in description
    est_power = 0.0
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:倍|x|×|%|伤害|dmg|威)", desc, flags=re.IGNORECASE):
        try:
            val = float(m.group(1))
            if "%" in m.group(0):
                val = val / 100.0
            est_power = max(est_power, val)
        except ValueError:
            pass
    if est_power <= 0.0:
        nums = [int(n) for n in re.findall(r"\d+", desc) if int(n) < 100000]
        if nums:
            est_power = float(max(nums))
    if any(k in name or k in desc for k in ("弱点", "全体", "必杀", "大伤害", "破防")):
        est_power += 50.0

    return (cat_priority, est_power, cost_ap)


def _pick_default_target(action: Dict[str, Any], state: Dict[str, Any]) -> Optional[str]:
    valid_targets = list(action.get("valid_targets") or [])
    if not valid_targets:
        return None
    category = str(action.get("category") or "").lower()
    allies = [a for a in (state.get("allies") or []) if isinstance(a, dict) and a.get("id")]
    ally_map = {str(a["id"]): a for a in allies}
    valid_allies = [ally_map[tid] for tid in valid_targets if tid in ally_map]
    if valid_allies and (category in ("heal", "support") or len(valid_allies) == len(valid_targets)):
        alive_allies = [a for a in valid_allies if int(a.get("hp", 0) or 0) > 0]
        pool = alive_allies or valid_allies
        most_hurt = min(
            pool,
            key=lambda a: (
                int(a.get("hp", 0) or 0) / max(1, int(a.get("max_hp", 1) or 1)),
                int(a.get("hp", 0) or 0),
            ),
        )
        return str(most_hurt["id"])

    enemies = list(state.get("enemies") or [])
    alive_enemy_ids = [str(e.get("id")) for e in enemies if isinstance(e, dict) and int(e.get("hp", 0) or 0) > 0 and e.get("id")]
    for tid in alive_enemy_ids:
        if tid in valid_targets:
            return tid
    return str(valid_targets[0])


def sanitize_battle_steps(
    raw_steps: Any,
    battle_state: Dict[str, Any],
    *,
    max_plan_steps: int = 6,
    allow_append_end_turn: bool = True,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Validate and budget-clamp LLM battle steps; return `(steps, used_fallback)`.

    Hard safety rules:
    1. Reject unknown, unusable, or 0-remaining-use action_ids.
    2. Track cumulative resource costs (AP/MP/TP) so total cost never exceeds current budget.
    3. Prevent mindless repetition of the same skill beyond `remaining_uses` (or 1 when unspecified).
    4. Auto-fill valid `target_id` when required, or force `None` when action takes no single target.
    5. If all steps are invalid or empty, fall back to the highest-priority usable skill (+ `end_turn` only when allowed).
    """
    actions = list(battle_state.get("available_actions") or [])
    usable_map: Dict[str, Dict[str, Any]] = {}
    end_turn_id: Optional[str] = None
    for act in actions:
        if not isinstance(act, dict):
            continue
        aid = str(act.get("action_id") or "").strip()
        if not aid:
            continue
        rem = act.get("remaining_uses")
        if act.get("usable") is True and (rem is None or int(rem) > 0):
            usable_map[aid] = act
            if aid == "end_turn" or str(act.get("category") or "").lower() == "end_turn":
                end_turn_id = aid

    resources = dict(battle_state.get("resources") or {})
    remaining_res: Dict[str, int] = {}
    for k, v in resources.items():
        try:
            remaining_res[str(k)] = int(v)
        except (TypeError, ValueError):
            pass

    # Also seed MP/TP from active ally (RPG Maker MV/MZ actor-level resources) if absent from shared resources
    for al in battle_state.get("allies") or []:
        if not isinstance(al, dict):
            continue
        ex = al.get("extra") if isinstance(al.get("extra"), dict) else {}
        if bool(al.get("is_active", False)) or bool(ex.get("is_active", False)):
            for res_k, field_k in (("MP", "mp"), ("TP", "tp")):
                if res_k not in remaining_res:
                    raw_val = al.get(field_k) if al.get(field_k) is not None else ex.get(field_k)
                    if raw_val is not None and not isinstance(raw_val, bool):
                        try:
                            remaining_res[res_k] = int(raw_val)
                        except (TypeError, ValueError):
                            pass
            break

    def _can_afford(act: Dict[str, Any], res_pool: Dict[str, int]) -> bool:
        cost = act.get("cost") if isinstance(act.get("cost"), dict) else {}
        for rk, rv in cost.items():
            try:
                need = int(rv)
            except (TypeError, ValueError):
                continue
            if rk in res_pool and res_pool[rk] < need:
                return False
        return True

    def _deduct(act: Dict[str, Any], res_pool: Dict[str, int]) -> None:
        cost = act.get("cost") if isinstance(act.get("cost"), dict) else {}
        for rk, rv in cost.items():
            try:
                need = int(rv)
            except (TypeError, ValueError):
                continue
            if rk in res_pool:
                res_pool[rk] = max(0, res_pool[rk] - need)

    def _make_step(act: Dict[str, Any], requested_target: Optional[str] = None) -> Dict[str, Any]:
        valid_targets = list(act.get("valid_targets") or [])
        if valid_targets:
            tid = requested_target if requested_target in valid_targets else _pick_default_target(act, battle_state)
        else:
            tid = None
        return {"action_id": str(act["action_id"]), "target_id": tid}

    sanitized: List[Dict[str, Any]] = []
    used_counts: Dict[str, int] = {}
    if isinstance(raw_steps, list):
        step_list = raw_steps
    elif isinstance(raw_steps, (dict, str)):
        step_list = [raw_steps]
    else:
        step_list = []

    for item in step_list:
        if len(sanitized) >= max(1, int(max_plan_steps)):
            break
        if isinstance(item, str):
            aid = item.strip()
            req_target = None
        elif isinstance(item, dict):
            aid = str(item.get("action_id") or "").strip()
            req_target = item.get("target_id")
            req_target = str(req_target).strip() if req_target else None
        else:
            continue

        act = usable_map.get(aid)
        if act is None:
            continue

        is_end = aid == end_turn_id or str(act.get("category") or "").lower() == "end_turn"
        if is_end:
            sanitized.append(_make_step(act, None))
            break

        rem = act.get("remaining_uses")
        max_uses_this_turn = int(rem) if rem is not None else 1
        if used_counts.get(aid, 0) >= max_uses_this_turn:
            continue

        if not _can_afford(act, remaining_res):
            continue

        _deduct(act, remaining_res)
        used_counts[aid] = used_counts.get(aid, 0) + 1
        sanitized.append(_make_step(act, req_target))

    if sanitized:
        # Append end_turn only when multi-step turn planning is active and no more actions are affordable
        last_aid = sanitized[-1]["action_id"]
        if (
            allow_append_end_turn
            and end_turn_id
            and last_aid != end_turn_id
            and len(sanitized) < max(1, int(max_plan_steps))
        ):
            any_more_affordable = False
            for aid, act in usable_map.items():
                if aid == end_turn_id:
                    continue
                rem = act.get("remaining_uses")
                cap = int(rem) if rem is not None else 1
                if used_counts.get(aid, 0) < cap and _can_afford(act, remaining_res):
                    any_more_affordable = True
                    break
            if not any_more_affordable:
                sanitized.append(_make_step(usable_map[end_turn_id], None))
        return sanitized, False

    # Fallback: pick highest estimated damage affordable skill (+ end_turn only when allowed)
    fallback_steps: List[Dict[str, Any]] = []
    candidates = [
        act
        for aid, act in usable_map.items()
        if aid != end_turn_id and _can_afford(act, remaining_res)
    ]
    if candidates:
        candidates.sort(key=_estimate_skill_score, reverse=True)
        best = candidates[0]
        _deduct(best, remaining_res)
        fallback_steps.append(_make_step(best, None))
    if (
        allow_append_end_turn
        and end_turn_id
        and len(fallback_steps) < max(1, int(max_plan_steps))
    ):
        fallback_steps.append(_make_step(usable_map[end_turn_id], None))
    elif not fallback_steps and end_turn_id:
        fallback_steps.append(_make_step(usable_map[end_turn_id], None))
    return fallback_steps, True


def _fallback_pick_card_index(candidates: List[Dict[str, Any]]) -> int:
    """Heuristic fallback for treasure card picking: event > rarity/new > stats."""
    if not candidates:
        return 0

    def _score(cand: Dict[str, Any]) -> Tuple[int, int, int, int]:
        has_event = 1 if str(cand.get("on_get_event") or "").strip() else 0
        rare_raw = str(cand.get("rare_type") or "").strip().lower()
        rare_score = _RARE_RANK.get(rare_raw, 2 if rare_raw not in _NORMAL_RARITY else 1)
        get_state = str(cand.get("get_state") or "").strip()
        is_new = 1 if ("新" in get_state or "new" in get_state.lower()) else 0
        power = int(cand.get("atk", 0) or 0) * 2 + int(cand.get("hp", 0) or 0) // 10 + int(cand.get("star", 0) or 0) * 50
        return (has_event, rare_score, is_new, power)

    best = max(candidates, key=_score)
    return int(best.get("index", 0))


# ---------------------------------------------------------------------------
# Companion Runner Core
# ---------------------------------------------------------------------------


class CompanionRunner:
    """Resident direct-connect companion agent coordinating HUD, LLM, and game service."""

    def __init__(
        self,
        service: BattleSessionService,
        llm: FastLLMClient,
        config: Optional[AppConfig] = None,
        *,
        start_idle: bool = False,
        poll_interval: float = 0.25,
        sleep_fn: Callable[[float], None] = time.sleep,
        log_fn: Optional[Callable[[str], None]] = None,
        autonomous: Optional[bool] = None,
        journal_dir: str | Path = DEFAULT_JOURNAL_DIR,
        auto_skip_unread: Optional[bool] = None,
        auto_save_prompt: Optional[bool] = None,
        automation_policy: Optional[ResolvedAutomationPolicy] = None,
    ) -> None:
        self.service = service
        self.llm = llm
        self.config = config or service.config
        self.poll_interval = max(0.05, float(poll_interval))
        self._sleep_fn = sleep_fn
        self._log_fn: Callable[[str], None] = log_fn or (lambda line: print(line, flush=True))

        adapter = getattr(service, "_adapter", None)
        has_world_config = adapter is not None and callable(getattr(adapter, "set_world_config", None))
        explicit_cfg_automation = (
            "automation" in self.config.model_fields_set
            or bool(self.config.automation.model_fields_set)
        )

        self._legacy_autonomous_skip_read_only = False
        if automation_policy is not None:
            policy = automation_policy.model_copy()
            if auto_skip_unread is True:
                policy.story_advance = "auto_all"
            elif auto_skip_unread is False and policy.story_advance == "auto_all":
                policy.story_advance = "skip_read_only"
            if auto_save_prompt is not None:
                policy.prompt_save_on_turn_change = bool(auto_save_prompt)
            self._explicit_automation_configured = True
            self._legacy_companion_defaults = False
        elif explicit_cfg_automation:
            auto_cfg = self.config.automation.model_copy()
            if autonomous is True:
                auto_cfg.mode = "autonomous"
            elif autonomous is False and "mode" not in self.config.automation.model_fields_set:
                auto_cfg.mode = "battle_only"
            policy = auto_cfg.resolve_effective()
            if auto_skip_unread is True:
                policy.story_advance = "auto_all"
            elif auto_skip_unread is False and policy.story_advance == "auto_all":
                policy.story_advance = "skip_read_only"
            if auto_save_prompt is not None:
                policy.prompt_save_on_turn_change = bool(auto_save_prompt)
            self._explicit_automation_configured = True
            self._legacy_companion_defaults = False
        elif autonomous is True:
            policy = AutomationConfig(mode="autonomous").resolve_effective()
            if auto_skip_unread is False:
                policy.story_advance = "skip_read_only"
                self._legacy_autonomous_skip_read_only = True
            elif auto_skip_unread is True:
                policy.story_advance = "auto_all"
            if auto_save_prompt is not None:
                policy.prompt_save_on_turn_change = bool(auto_save_prompt)
            self._explicit_automation_configured = True
            self._legacy_companion_defaults = False
        else:
            policy = AutomationConfig(mode="battle_only").resolve_effective()
            if auto_skip_unread is True:
                policy.story_advance = "auto_all"
            if auto_save_prompt is not None:
                policy.prompt_save_on_turn_change = bool(auto_save_prompt)
            self._explicit_automation_configured = False
            if not has_world_config:
                # Backward compatibility for legacy Rance 10 companion mode (`autonomous=False` without explicit policy)
                policy.allow_map_explore = True
                policy.map_fork_policy = "confirm"
                self._legacy_companion_defaults = True
            else:
                self._legacy_companion_defaults = False

        self.policy: ResolvedAutomationPolicy = policy
        self.autonomous: bool = self.policy.mode == "autonomous"
        self.journal_dir: Path = Path(journal_dir)
        self.auto_skip_unread: bool = self.policy.story_advance == "auto_all"
        self.auto_save_prompt: bool = bool(self.policy.prompt_save_on_turn_change)
        self._auto_skip_synced: bool = False
        self._auto_result_synced: bool = False
        self._world_config_synced: bool = False
        self._last_explored_map_id: Optional[int] = None
        self._dismissed_dialog_seq: Optional[int] = None

        self.journal: CampaignJournal = CampaignJournal(slot=None, base_dir=self.journal_dir)
        self._planned_slot: Optional[int] = None
        self.pending_save_confirm: Optional[Dict[str, Any]] = None
        self.pending_dialog_confirm: Optional[Dict[str, Any]] = None
        self._last_save_prompt_key: Optional[Tuple[int, str]] = None
        self._turn_save_prompted: set[int] = set()

        self.running: bool = not bool(start_idle)
        self.paused: bool = False
        self.stopped: bool = False

        self.pending_directive: Optional[str] = None
        self.pending_fork: Optional[Dict[str, Any]] = None
        self._active_battle: Optional[Dict[str, Any]] = None
        self._last_world_phase: str = "idle"
        self._last_logged_idle_phase: str = ""
        self._last_save_slots: Optional[Dict[str, Any]] = None

    # ---- Logging & Bridge Helpers ----

    def _log(
        self,
        event: str,
        *,
        llm_ms: int = 0,
        decision: str = "-",
        say: str = "-",
        status: str = "-",
    ) -> None:
        ts = time.strftime("%H:%M:%S")
        line = (
            f"[{ts}] [{event}] llm={int(llm_ms)}ms | "
            f"决策={_compact_one_line(decision, 72)} | "
            f"播报={_compact_one_line(say, 60)} | "
            f"状态={_compact_one_line(status, 48)}"
        )
        self._log_fn(line)

    def _sync_bridge_pause(self, paused: bool) -> None:
        """Silently keep MCPHudBridge inbox paused flag aligned when toggled by voice/text."""
        bridge = getattr(self.service, "_hud_bridge", None)
        if bridge is None:
            return
        try:
            if hasattr(bridge, "is_paused") and bool(bridge.is_paused()) == bool(paused):
                return
            inbox_path = getattr(bridge, "inbox_path", None)
            load_fn = getattr(bridge, "_load_inbox", None)
            if inbox_path is not None and callable(load_fn):
                inbox = load_fn()
                inbox["paused"] = bool(paused)
                inbox["updated_at"] = time.time()
                from core.mcp_hud_bridge import _atomic_write_json

                _atomic_write_json(inbox_path, inbox)
        except Exception:
            pass

    def _is_rpgmaker_world_adapter(self) -> bool:
        adapter = getattr(self.service, "_adapter", None)
        if adapter is None:
            return False
        if callable(getattr(adapter, "set_world_config", None)):
            return True
        return "rpgmaker" in str(getattr(adapter, "name", "") or "").lower()

    def _min_writable_save_slot(self) -> int:
        """RPG Maker manual save slots are 1-based (slot 0 is MZ autosave); Rance 10 is 0-based."""
        return 1 if self._is_rpgmaker_world_adapter() else 0

    def _effective_save_load_policy(self) -> str:
        """Resolve runtime save/load policy with adapter-aware slot safety guard."""
        sl = self.policy.effective_save_load_policy()
        if sl == "auto_dedicated_slot":
            ded = self.policy.dedicated_save_slot
            if ded is None or isinstance(ded, bool) or int(ded) < self._min_writable_save_slot():
                return "confirm"
        return sl

    def _sync_automation_flags_once(self) -> None:
        adapter = getattr(self.service, "_adapter", None)
        if adapter is None:
            return

        # 1) RPG Maker / unified world_config adapters
        if callable(getattr(adapter, "set_world_config", None)):
            if not self._world_config_synced:
                self._world_config_synced = True
                world_enabled = (
                    self.policy.mode == "autonomous"
                    or self.policy.allow_map_explore
                    or self.policy.story_advance != "manual"
                    or self.policy.story_choices != "manual"
                    or self._effective_save_load_policy() != "disabled"
                )
                try:
                    self.service.advance_world(
                        action="set_world_config",
                        world_enabled=world_enabled,
                        story_advance=self.policy.story_advance,
                        story_choices=self.policy.story_choices,
                        allow_map_explore=self.policy.allow_map_explore,
                        wait_seconds=0.0,
                        wait_for_speech="none",
                    )
                except Exception:
                    pass
            return

        # 2) Rance 10 adapters (`set_auto_skip_unread` / `set_auto_result`)
        story_adv = self.policy.story_advance
        if story_adv == "auto_all":
            if not self._auto_skip_synced:
                self._auto_skip_synced = True
                if callable(getattr(adapter, "set_auto_skip_unread", None)):
                    try:
                        self.service.advance_world(
                            action="set_auto_skip_unread",
                            auto_skip_unread=True,
                            wait_seconds=0.0,
                            wait_for_speech="none",
                        )
                    except Exception:
                        pass
            if not self._auto_result_synced:
                self._auto_result_synced = True
                if callable(getattr(adapter, "set_auto_advance_result", None)) or callable(
                    getattr(adapter, "set_auto_skip_summary", None)
                ):
                    try:
                        self.service.advance_world(
                            action="set_auto_result",
                            auto_result=True,
                            auto_skip_summary=True,
                            wait_seconds=0.0,
                            wait_for_speech="none",
                        )
                    except Exception:
                        pass
        elif story_adv == "skip_read_only":
            if not self._auto_skip_synced:
                self._auto_skip_synced = True
                if callable(getattr(adapter, "set_auto_skip_unread", None)):
                    try:
                        self.service.advance_world(
                            action="set_auto_skip_unread",
                            auto_skip_unread=False,
                            wait_seconds=0.0,
                            wait_for_speech="none",
                        )
                    except Exception:
                        pass
            if not self._auto_result_synced:
                self._auto_result_synced = True
                want_auto_res: Optional[bool] = True if self._legacy_autonomous_skip_read_only else None
                if callable(getattr(adapter, "set_auto_skip_summary", None)) or (
                    want_auto_res is not None and callable(getattr(adapter, "set_auto_advance_result", None))
                ):
                    try:
                        self.service.advance_world(
                            action="set_auto_result",
                            auto_result=want_auto_res,
                            auto_skip_summary=True,
                            wait_seconds=0.0,
                            wait_for_speech="none",
                        )
                    except Exception:
                        pass
        else:
            # story_advance == "manual": actively clear residual auto-skip flags when explicitly configured
            if self._explicit_automation_configured:
                if not self._auto_skip_synced:
                    self._auto_skip_synced = True
                    if callable(getattr(adapter, "set_auto_skip_unread", None)):
                        try:
                            self.service.advance_world(
                                action="set_auto_skip_unread",
                                auto_skip_unread=False,
                                wait_seconds=0.0,
                                wait_for_speech="none",
                            )
                        except Exception:
                            pass
                if not self._auto_result_synced:
                    self._auto_result_synced = True
                    if callable(getattr(adapter, "set_auto_skip_summary", None)):
                        try:
                            self.service.advance_world(
                                action="set_auto_result",
                                auto_result=None,
                                auto_skip_summary=False,
                                wait_seconds=0.0,
                                wait_for_speech="none",
                            )
                        except Exception:
                            pass

    def _sync_auto_skip_unread_once(self) -> None:
        self._sync_automation_flags_once()

    def _save_journal_if_bound(self) -> None:
        if self.journal.slot is not None and self.journal.slot >= 0:
            try:
                self.journal.save()
            except Exception:
                pass

    def announce_startup(self, custom_greeting: str = "") -> Dict[str, Any]:
        """Post initial arrival message to HUD and log startup status."""
        self._sync_auto_skip_unread_once()
        if custom_greeting.strip():
            say = custom_greeting.strip()
        elif not self.running:
            say = "伴游助手已上线！随时可以找我聊天，喊一声开推我就开始帮你推图。"
        elif self.autonomous:
            say = "自主运营模式已上线！路线剧情我来拍板，存取档和开局都会先请你确认。"
        else:
            say = "伴游助手已上线，我来陪你一起推图打怪啦！"
        res = self.service.post_hud_message(
            text=say,
            kind="status",
            title="自主运营上线" if self.autonomous else "伴游上线",
            wait_for_speech="none",
        )
        state_lbl = "待机等指令" if not self.running else ("自主运营中" if self.autonomous else "自动推进中")
        self._log("启动报到", llm_ms=0, decision=state_lbl, say=say, status=state_lbl)
        return res

    # ---- 1. User Message Handling ----

    def _match_fast_control_intent(self, text: str) -> Optional[str]:
        clean = (text or "").strip().lower()
        if not clean or len(clean) > 12:
            return None
        if any(g in clean for g in _NEGATION_GUARDS):
            return None
        norm = clean.strip(_TAIL_STRIP_CHARS)
        if norm in _FAST_PAUSE_WORDS:
            return "pause"
        if norm in _FAST_START_WORDS:
            return "start"
        if norm in _FAST_RESUME_WORDS:
            return "resume"
        if norm in _FAST_STOP_WORDS:
            return "stop"
        return None

    def _match_save_or_load_request(self, text: str) -> Optional[str]:
        clean = (text or "").strip().lower()
        if not clean or len(clean) > 20:
            return None
        if any(g in clean for g in _NEGATION_GUARDS):
            return None
        if any(p in clean for p in _SAVE_REQUEST_PHRASES):
            return "request_save"
        if any(p in clean for p in _LOAD_REQUEST_PHRASES):
            return "request_load"
        return None

    @staticmethod
    def _slot_num(item: Dict[str, Any]) -> Optional[int]:
        raw = item.get("slot") if item.get("slot") is not None else item.get("slot_index")
        if raw is None or isinstance(raw, bool):
            return None
        try:
            return int(raw)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _slot_title(item: Dict[str, Any]) -> str:
        return str(item.get("title") or item.get("title_or_comment") or "").strip()

    @classmethod
    def _find_slot_entry(cls, slot: int, slots_list: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        for s in slots_list:
            if not isinstance(s, dict):
                continue
            s_num = cls._slot_num(s)
            if s_num is not None and s_num == slot:
                return s
        return None

    @classmethod
    def _format_slot_status(cls, slot: int, slots_list: List[Dict[str, Any]]) -> str:
        info = cls._find_slot_entry(slot, slots_list)
        if not info or not info.get("exists"):
            return "空槽"
        bits: List[str] = []
        title = cls._slot_title(info)
        if title:
            bits.append(title)
        turn = int(info.get("turn", 0) or 0)
        if turn > 0:
            bits.append(f"Turn {turn}")
        extra = str(info.get("info") or "").strip()
        if extra and extra not in bits:
            bits.append(extra[:24])
        detail = " / ".join(bits) if bits else "已有存档"
        return f"已有旧档：{detail}"

    def _resolve_save_slots(
        self,
        world: Optional[Dict[str, Any]] = None,
        *,
        need_key: Optional[str] = None,
        allow_refresh: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Fetch fresh save_slots snapshot, calling `refresh_saves` first when missing or ambiguous."""
        if isinstance(world, dict) and isinstance(world.get("save_slots"), dict) and world["save_slots"]:
            snap = dict(world["save_slots"])
            if isinstance(snap.get("slots"), list) and (need_key is None or isinstance(snap.get(need_key), bool)):
                self._last_save_slots = snap
                return snap

        obs = self.service.observe_world(compact=True, wait_seconds=0.0, consume_inbox=False)
        if isinstance(obs, dict) and isinstance(obs.get("save_slots"), dict) and obs["save_slots"]:
            snap = dict(obs["save_slots"])
            if need_key is None or isinstance(snap.get(need_key), bool):
                self._last_save_slots = snap
                return snap

        if allow_refresh:
            try:
                ref_res = self.service.advance_world(
                    action="refresh_saves",
                    seq=0,
                    slot=0,
                    wait_seconds=1.5,
                    wait_for_speech="none",
                )
                ref_world = ref_res.get("world") if isinstance(ref_res, dict) else None
                if isinstance(ref_world, dict) and isinstance(ref_world.get("save_slots"), dict) and ref_world["save_slots"]:
                    snap = dict(ref_world["save_slots"])
                    self._last_save_slots = snap
                    return snap
            except Exception:
                pass
            obs2 = self.service.observe_world(compact=True, wait_seconds=0.0, consume_inbox=False)
            if isinstance(obs2, dict) and isinstance(obs2.get("save_slots"), dict) and obs2["save_slots"]:
                snap = dict(obs2["save_slots"])
                self._last_save_slots = snap
                return snap

        return None

    @classmethod
    def _resolve_first_empty_slot(cls, save_slots: Dict[str, Any], *, min_slot: int = 0) -> int:
        raw_first = save_slots.get("first_empty_slot")
        if raw_first is not None and not isinstance(raw_first, bool) and int(raw_first) >= min_slot:
            return int(raw_first)
        for item in list(save_slots.get("slots") or []):
            if isinstance(item, dict) and not item.get("exists"):
                s_num = cls._slot_num(item)
                if s_num is not None and s_num >= min_slot:
                    return s_num
        return -1

    def request_save_confirmation(
        self,
        *,
        world: Optional[Dict[str, Any]] = None,
        reason: str = "",
    ) -> Dict[str, Any]:
        """Request explicit player confirmation before writing to any save slot (fail-closed)."""
        save_slots = self._resolve_save_slots(world, need_key="can_save", allow_refresh=True)
        if not save_slots:
            say = "暂时没读到存档槽位信息，为安全起见不会盲目存档，请等画面稳定后再试。"
            self.service.post_hud_message(
                text=say,
                kind="alert",
                title="无法读取槽位",
                wait_for_speech="none",
            )
            self._log("存档受限", llm_ms=0, decision="save_slots=None", say=say, status="已拒绝")
            return {"ok": False, "reason": "no_save_slots", "say": say}

        if save_slots.get("can_save") is not True:
            say = "当前画面暂时不能存档，等回到可存档界面再帮你存吧。"
            self.service.post_hud_message(
                text=say,
                kind="alert",
                title="暂不可存档",
                wait_for_speech="none",
            )
            self._log("存档受限", llm_ms=0, decision=f"can_save={save_slots.get('can_save')}", say=say, status="已跳过")
            return {"ok": False, "reason": "cannot_save", "say": say}

        min_slot = self._min_writable_save_slot()
        slots_list = [s for s in (save_slots.get("slots") or []) if isinstance(s, dict)]
        save_seq = int(save_slots.get("seq", 0) or 0)
        first_empty = self._resolve_first_empty_slot(save_slots, min_slot=min_slot)
        if self.journal.slot is not None and min_slot <= self.journal.slot < _MAX_SAVE_SLOT:
            rec_slot = int(self.journal.slot)
            rec_reason = "本轮运营槽位"
        elif self._planned_slot is not None and min_slot <= self._planned_slot < _MAX_SAVE_SLOT:
            rec_slot = int(self._planned_slot)
            rec_reason = "本局预定槽位"
        elif min_slot <= first_empty < _MAX_SAVE_SLOT:
            rec_slot = first_empty
            rec_reason = "首个空槽"
        else:
            existing_manual = [
                s
                for s in slots_list
                if s.get("exists")
                and (self._slot_num(s) is not None)
                and (min_slot <= int(self._slot_num(s)) < _MAX_SAVE_SLOT)  # type: ignore[arg-type]
            ]
            if existing_manual:
                prefix = f"{reason}，" if reason else ""
                say = (
                    f"{prefix}手动槽位已满，请指定要覆盖的槽位（例如说「改存{self._slot_num(existing_manual[0])}号槽」），"
                    "为防误覆盖我不会自动选槽。"
                )
                opts_full: List[Dict[str, Any]] = [
                    {
                        "index": 0,
                        "branch_type": 0,
                        "kind": "save_confirm",
                        "op": "cancel",
                        "slot": None,
                        "label": "暂不存档",
                        "recommended": False,
                    }
                ]
                post_res_full = self.service.post_hud_message(
                    text=say,
                    kind="fork",
                    title="手动槽位已满",
                    fork_options=opts_full,
                    wait_for_speech="finished",
                )
                self.pending_save_confirm = {
                    "mode": "save",
                    "seq": save_seq,
                    "save_seq": save_seq,
                    "options": opts_full,
                    "slots": slots_list,
                    "first_empty_slot": -1,
                    "current_turn": int(save_slots.get("current_turn", 0) or 0),
                    "reason": reason,
                }
                self._log("槽位已满", llm_ms=0, decision="first_empty=-1", say=say, status="等待指定覆盖槽")
                return {
                    "ok": True,
                    "waiting": True,
                    "slots_full": True,
                    "options": opts_full,
                    "say": say,
                    "post_result": post_res_full,
                }
            say = "没有检测到可用的空闲存档槽位，为防误覆盖请先在游戏里清理槽位或明确告知覆盖几号槽。"
            self.service.post_hud_message(text=say, kind="alert", title="无可用空槽", wait_for_speech="none")
            self._log("存档受限", llm_ms=0, decision="no_valid_slot", say=say, status="已拒绝")
            return {"ok": False, "reason": "no_valid_slot", "say": say}

        rec_status = self._format_slot_status(rec_slot, slots_list)
        opts: List[Dict[str, Any]] = [
            {
                "index": 0,
                "branch_type": 0,
                "kind": "save_confirm",
                "op": "save",
                "slot": rec_slot,
                "label": f"存到 {rec_slot} 号槽（{rec_status}）",
                "recommended": True,
                "reason": rec_reason,
            }
        ]
        next_idx = 1
        if first_empty != rec_slot and min_slot <= first_empty < _MAX_SAVE_SLOT:
            empty_status = self._format_slot_status(first_empty, slots_list)
            opts.append(
                {
                    "index": next_idx,
                    "branch_type": next_idx,
                    "kind": "save_confirm",
                    "op": "save",
                    "slot": first_empty,
                    "label": f"改存 {first_empty} 号槽（{empty_status}）",
                    "recommended": False,
                }
            )
            next_idx += 1
        opts.append(
            {
                "index": next_idx,
                "branch_type": next_idx,
                "kind": "save_confirm",
                "op": "cancel",
                "slot": None,
                "label": "暂不存档",
                "recommended": False,
            }
        )

        prefix = f"{reason}，" if reason else ""
        say = f"{prefix}准备存到 {rec_slot} 号槽（{rec_status}），确认存这里吗？也可以说改存几号槽。"
        post_res = self.service.post_hud_message(
            text=say,
            kind="fork",
            title="存档确认",
            fork_options=opts,
            wait_for_speech="finished",
        )
        self.pending_save_confirm = {
            "mode": "save",
            "seq": save_seq,
            "save_seq": save_seq,
            "options": opts,
            "slots": slots_list,
            "first_empty_slot": first_empty,
            "current_turn": int(save_slots.get("current_turn", 0) or 0),
            "reason": reason,
        }
        self._log(
            "存档确认",
            llm_ms=0,
            decision=f"推荐 slot={rec_slot} ({rec_status})",
            say=say,
            status="等待玩家确认",
        )
        return {
            "ok": True,
            "waiting": True,
            "recommended_slot": rec_slot,
            "options": opts,
            "say": say,
            "post_result": post_res,
        }

    def request_load_confirmation(
        self,
        *,
        world: Optional[Dict[str, Any]] = None,
        reason: str = "",
    ) -> Dict[str, Any]:
        """Request explicit player confirmation before loading any save slot (fail-closed)."""
        save_slots = self._resolve_save_slots(world, need_key="can_load", allow_refresh=True)
        if not save_slots:
            say = "暂时没读到存档槽位信息，无法确认要读取哪个槽位，请稍后再试。"
            self.service.post_hud_message(text=say, kind="alert", title="无法读取槽位", wait_for_speech="none")
            return {"ok": False, "reason": "no_save_slots", "say": say}

        if save_slots.get("can_load") is not True:
            say = "当前界面暂时不能读档，等切回可读取界面再试试吧。"
            self.service.post_hud_message(text=say, kind="alert", title="暂不可读档", wait_for_speech="none")
            return {"ok": False, "reason": "cannot_load", "say": say}

        slots_list = [s for s in (save_slots.get("slots") or []) if isinstance(s, dict)]
        existing: List[Tuple[int, Dict[str, Any]]] = []
        for s in slots_list:
            s_num = self._slot_num(s)
            if s.get("exists") and s_num is not None and 0 <= s_num < _MAX_SAVE_SLOT:
                existing.append((s_num, s))
        if not existing:
            say = "目前没有检测到可读取的存档槽位哦。"
            self.service.post_hud_message(text=say, kind="alert", title="暂无存档", wait_for_speech="none")
            return {"ok": False, "reason": "no_existing_saves", "say": say}

        save_seq = int(save_slots.get("seq", 0) or 0)
        latest_j = CampaignJournal.find_latest(self.journal_dir)
        existing_nums = [n for n, _ in existing]
        rec_slot = existing_nums[0]
        if self.journal.slot is not None and self.journal.slot in existing_nums:
            rec_slot = int(self.journal.slot)
        elif latest_j is not None and latest_j.slot is not None and latest_j.slot in existing_nums:
            rec_slot = int(latest_j.slot)

        ordered_slots = [rec_slot] + [n for n in existing_nums if n != rec_slot][:2]
        opts: List[Dict[str, Any]] = []
        for idx, sl in enumerate(ordered_slots):
            st_desc = self._format_slot_status(sl, slots_list)
            opts.append(
                {
                    "index": idx,
                    "branch_type": idx,
                    "kind": "save_confirm",
                    "op": "load",
                    "slot": sl,
                    "label": f"读取 {sl} 号槽（{st_desc}）",
                    "recommended": idx == 0,
                    "reason": "推荐续玩槽位" if idx == 0 else None,
                }
            )
        opts.append(
            {
                "index": len(opts),
                "branch_type": len(opts),
                "kind": "save_confirm",
                "op": "cancel",
                "slot": None,
                "label": "取消读档",
                "recommended": False,
            }
        )
        say = f"准备读取 {rec_slot} 号槽（{self._format_slot_status(rec_slot, slots_list)}），确认读这个档吗？"
        self.service.post_hud_message(
            text=say,
            kind="fork",
            title="读档确认",
            fork_options=opts,
            wait_for_speech="finished",
        )
        self.pending_save_confirm = {
            "mode": "load",
            "seq": save_seq,
            "save_seq": save_seq,
            "options": opts,
            "slots": slots_list,
            "reason": reason,
        }
        self._log("读档确认", llm_ms=0, decision=f"推荐 slot={rec_slot}", say=say, status="等待玩家确认")
        return {"ok": True, "waiting": True, "recommended_slot": rec_slot, "options": opts, "say": say}

    def _reprompt_save_override(
        self,
        *,
        pending: Dict[str, Any],
        target_slot: int,
    ) -> Dict[str, Any]:
        """Require explicit second confirmation before saving to an unoffered slot (especially if occupied)."""
        slots_list = list(pending.get("slots") or [])
        entry = self._find_slot_entry(target_slot, slots_list)
        slot_exists = bool(entry and entry.get("exists"))
        status_desc = self._format_slot_status(target_slot, slots_list)

        opts: List[Dict[str, Any]] = [
            {
                "index": 0,
                "branch_type": 0,
                "kind": "save_confirm",
                "op": "save",
                "slot": target_slot,
                "label": f"确认{'覆盖' if slot_exists else '存到'} {target_slot} 号槽（{status_desc}）",
                "recommended": True,
                "reason": "覆盖已有旧档，请二次确认" if slot_exists else "你指定的目标空槽",
            },
            {
                "index": 1,
                "branch_type": 1,
                "kind": "save_confirm",
                "op": "cancel",
                "slot": None,
                "label": "取消存档",
                "recommended": False,
            },
        ]
        if slot_exists:
            say = f"{target_slot} 号槽{status_desc}，确定要覆盖吗？确认请说存吧或点按钮，取消请说取消。"
            title = "覆盖旧档二次确认"
        else:
            say = f"{target_slot} 号槽目前是空槽，确认存到 {target_slot} 号槽吗？"
            title = "改槽二次确认"

        self.service.post_hud_message(
            text=say,
            kind="fork",
            title=title,
            fork_options=opts,
            wait_for_speech="finished",
        )
        updated = dict(pending)
        updated["options"] = opts
        self.pending_save_confirm = updated
        self._log(
            "改槽复核",
            llm_ms=0,
            decision=f"slot={target_slot} exists={slot_exists}",
            say=say,
            status="等待二次确认",
        )
        return {
            "handled": True,
            "intent": "save_confirm_reprompt",
            "waiting": True,
            "slot": target_slot,
            "exists": slot_exists,
            "say": say,
        }

    def _reprompt_load_override(
        self,
        *,
        pending: Dict[str, Any],
        target_slot: int,
    ) -> Dict[str, Any]:
        """Require explicit second confirmation before loading an unoffered slot (and verify it exists)."""
        slots_list = list(pending.get("slots") or [])
        entry = self._find_slot_entry(target_slot, slots_list)
        if not entry or not entry.get("exists"):
            say = f"未检测到 {target_slot} 号槽的存档，无法读取，请重新指定有效存档槽位。"
            self.service.post_hud_message(
                text=say,
                kind="alert",
                title="目标槽位为空",
                wait_for_speech="none",
            )
            self._log("读档拒绝", llm_ms=0, decision=f"load empty slot={target_slot}", say=say, status="槽位为空")
            return {
                "handled": True,
                "intent": "save_confirm_rejected",
                "error": "load_slot_empty",
                "slot": target_slot,
                "say": say,
            }

        status_desc = self._format_slot_status(target_slot, slots_list)
        opts: List[Dict[str, Any]] = [
            {
                "index": 0,
                "branch_type": 0,
                "kind": "save_confirm",
                "op": "load",
                "slot": target_slot,
                "label": f"确认读取 {target_slot} 号槽（{status_desc}）",
                "recommended": True,
                "reason": "你指定的临时改读槽位，请二次确认",
            },
            {
                "index": 1,
                "branch_type": 1,
                "kind": "save_confirm",
                "op": "cancel",
                "slot": None,
                "label": "取消读档",
                "recommended": False,
            },
        ]
        say = f"准备改读 {target_slot} 号槽（{status_desc}），确定要读取这个存档吗？"
        self.service.post_hud_message(
            text=say,
            kind="fork",
            title="改槽读档二次确认",
            fork_options=opts,
            wait_for_speech="finished",
        )
        updated = dict(pending)
        updated["options"] = opts
        self.pending_save_confirm = updated
        self._log("改槽读档复核", llm_ms=0, decision=f"load slot={target_slot}", say=say, status="等待二次确认")
        return {
            "handled": True,
            "intent": "save_confirm_reprompt",
            "waiting": True,
            "op": "load",
            "slot": target_slot,
            "exists": True,
            "say": say,
        }

    def _execute_save_confirm(
        self,
        *,
        op: str,
        slot: Optional[int],
        label: str,
        source_label: str,
    ) -> Dict[str, Any]:
        assert self.pending_save_confirm is not None
        pending = self.pending_save_confirm

        norm_op = str(op or "").strip().lower()
        title_seq = int(pending.get("seq", 0) or 0)
        save_seq = int(pending.get("save_seq", title_seq) or 0)
        reason = str(pending.get("reason") or "")

        if norm_op == "cancel":
            self.pending_save_confirm = None
            say = "好哒，那这次先不操作，随时叫我！"
            self.service.post_hud_message(text=say, kind="status", title="已取消", wait_for_speech="none")
            self._log("存取档取消", llm_ms=0, decision=f"{source_label} -> cancel", say=say, status="已取消")
            return {"handled": True, "intent": "save_confirm", "op": "cancel"}

        if norm_op not in ("save", "load", "new_game"):
            say = "没听清你的存取档确认指令，为防误操作已取消执行，请重新点击按钮或明确说明。"
            self.service.post_hud_message(text=say, kind="alert", title="确认指令无效", wait_for_speech="none")
            self._log("确认拒绝", llm_ms=0, decision=f"invalid op={norm_op!r}", say=say, status="fail-closed")
            return {"handled": True, "intent": "save_confirm_rejected", "error": f"Unknown save_confirm op '{norm_op}'."}

        if norm_op == "new_game":
            self.pending_save_confirm = None
            min_slot = self._min_writable_save_slot()
            resolved_empty = self._resolve_first_empty_slot(
                {"first_empty_slot": pending.get("first_empty_slot", -1), "slots": pending.get("slots") or []},
                min_slot=min_slot,
            )
            if slot is not None and not isinstance(slot, bool) and min_slot <= int(slot) < _MAX_SAVE_SLOT:
                self._planned_slot = int(slot)
            elif min_slot <= resolved_empty < _MAX_SAVE_SLOT:
                self._planned_slot = resolved_empty
            else:
                self._planned_slot = None
            self.journal = CampaignJournal(slot=None, base_dir=self.journal_dir)
            self._turn_save_prompted.clear()
            self._last_save_prompt_key = None
            slot_hint = f"拟用{self._planned_slot}号槽" if self._planned_slot is not None else "槽位待定"
            self.journal.record_decision("title", "new_game", slot_hint)
            say = (
                f"好嘞，开新档出发！之后默认先推荐存到 {self._planned_slot} 号槽。"
                if self._planned_slot is not None
                else "好嘞，开新档出发！手动槽位已满，稍后存档时再请你指定要覆盖的槽位。"
            )
            if not self.running and not self.paused:
                self.running = True
            res = self.service.advance_world(
                action="title_action",
                seq=title_seq,
                title_action="new_game",
                say=say,
                wait_for_speech="finished",
                wait_seconds=1.5,
            )
            self._log(
                "建档确认",
                llm_ms=0,
                decision=f"{source_label} -> new_game (planned_slot={self._planned_slot})",
                say=say,
                status=f"ok={res.get('ok')}",
            )
            self._drain_world_feedback(res)
            return {
                "handled": True,
                "intent": "save_confirm",
                "op": "new_game",
                "slot": self._planned_slot,
                "result": res,
            }

        # Validate slot range for save/load (strictly 0 <= slot < 999, reject bool)
        if slot is None or isinstance(slot, bool):
            say = "槽位编号无效，请重新选择有效槽位。"
            self.service.post_hud_message(text=say, kind="alert", title="槽位无效", wait_for_speech="none")
            return {"handled": True, "intent": "save_confirm_rejected", "error": "Invalid slot."}
        try:
            target_slot = int(slot)
        except (TypeError, ValueError):
            return {"handled": True, "intent": "save_confirm_rejected", "error": "Invalid slot."}
        if not (0 <= target_slot < _MAX_SAVE_SLOT):
            say = f"槽位 {target_slot} 超出合法范围（0~998），请重新指定有效槽位。"
            self.service.post_hud_message(text=say, kind="alert", title="槽位越界", wait_for_speech="none")
            return {"handled": True, "intent": "save_confirm_rejected", "error": f"Slot out of range: {target_slot}"}

        if norm_op == "load":
            offered_load_slots = {
                int(o["slot"])
                for o in list(pending.get("options") or [])
                if isinstance(o, dict)
                and str(o.get("op") or "").strip().lower() == "load"
                and o.get("slot") is not None
                and not isinstance(o.get("slot"), bool)
            }
            if target_slot not in offered_load_slots:
                return self._reprompt_load_override(pending=pending, target_slot=target_slot)

            self.pending_save_confirm = None
            self.journal = CampaignJournal.load(target_slot, base_dir=self.journal_dir)
            self._planned_slot = target_slot if target_slot >= self._min_writable_save_slot() else None
            self.journal.record_decision("load_game", f"slot_{target_slot}", reason or "玩家确认读档")
            say = f"好嘞，马上读取 {target_slot} 号槽继续咱们的周目！"
            if not self.running and not self.paused:
                self.running = True
            res = self.service.advance_world(
                action="load_game",
                seq=save_seq,
                slot=target_slot,
                confirmed=True,
                say=say,
                wait_for_speech="finished",
                wait_seconds=1.5,
            )
            world_after = res.get("world") if isinstance(res.get("world"), dict) else {}
            slots_after = world_after.get("save_slots") if isinstance(world_after.get("save_slots"), dict) else {}
            op_failed = (
                res.get("ok") is not True
                or _is_op_failed(res.get("last_op_ok"))
                or _is_op_failed(slots_after.get("last_op_ok"))
            )
            if op_failed:
                fail_say = f"读取 {target_slot} 号槽失败了，请检查游戏画面状态后再重试。"
                self.service.post_hud_message(text=fail_say, kind="alert", title="读档失败", wait_for_speech="none")
                self._log("读档失败", llm_ms=0, decision=f"load slot={target_slot}", say=fail_say, status="failed")
                return {
                    "handled": True,
                    "intent": "save_confirm",
                    "op": "load",
                    "ok": False,
                    "slot": target_slot,
                    "result": res,
                }
            self._turn_save_prompted.clear()
            self._last_save_prompt_key = None
            self._save_journal_if_bound()
            self._log(
                "读档执行",
                llm_ms=0,
                decision=f"{source_label} -> load slot={target_slot}",
                say=say,
                status=f"ok={res.get('ok')}",
            )
            self._drain_world_feedback(res)
            return {
                "handled": True,
                "intent": "save_confirm",
                "op": "load",
                "ok": True,
                "slot": target_slot,
                "result": res,
            }

        # norm_op == "save": enforce adapter-specific minimum writable slot (e.g., RPG Maker slot >= 1)
        min_slot = self._min_writable_save_slot()
        if target_slot < min_slot:
            say = (
                "RPG Maker 手动存档从 1 号槽开始，0 号为自动存档不可覆盖，请重新指定 1 号或之后的槽位。"
                if self._is_rpgmaker_world_adapter()
                else f"槽位 {target_slot} 不可写入，请指定 {min_slot} 号或之后的槽位。"
            )
            self.service.post_hud_message(text=say, kind="alert", title="不可写槽位", wait_for_speech="none")
            self._log("存档拒绝", llm_ms=0, decision=f"slot={target_slot} < min_slot={min_slot}", say=say, status="已拒绝")
            return {
                "handled": True,
                "intent": "save_confirm_rejected",
                "error": "slot_below_min_writable",
                "slot": target_slot,
                "say": say,
            }

        # Require second confirmation if slot was NOT among already-offered save options
        offered_save_slots = {
            int(o["slot"])
            for o in list(pending.get("options") or [])
            if isinstance(o, dict)
            and str(o.get("op") or "").strip().lower() == "save"
            and o.get("slot") is not None
            and not isinstance(o.get("slot"), bool)
        }
        if target_slot not in offered_save_slots:
            return self._reprompt_save_override(pending=pending, target_slot=target_slot)

        self.pending_save_confirm = None
        say = f"收到，这就帮你存档到 {target_slot} 号槽！"
        res = self.service.advance_world(
            action="save_game",
            seq=save_seq,
            slot=target_slot,
            confirmed=True,
            say=say,
            wait_for_speech="finished",
            wait_seconds=1.0,
        )
        world_after = res.get("world") if isinstance(res.get("world"), dict) else {}
        slots_after = world_after.get("save_slots") if isinstance(world_after.get("save_slots"), dict) else {}
        save_failed = (
            res.get("ok") is not True
            or _is_op_failed(res.get("last_op_ok"))
            or _is_op_failed(slots_after.get("last_op_ok"))
        )
        if save_failed:
            fail_say = f"存档到 {target_slot} 号槽失败了，周目日记未改动，请确认游戏当前允许存档后重试。"
            self.service.post_hud_message(text=fail_say, kind="alert", title="存档失败", wait_for_speech="none")
            self._log("存档失败", llm_ms=0, decision=f"save slot={target_slot}", say=fail_say, status="failed")
            return {
                "handled": True,
                "intent": "save_confirm",
                "op": "save",
                "ok": False,
                "slot": target_slot,
                "error": "save_failed",
                "result": res,
            }

        self.journal.slot = target_slot
        self._planned_slot = target_slot
        cur_turn = int(pending.get("current_turn", 0) or 0)
        saved_turn = cur_turn if cur_turn > 0 else int(self.journal.current_turn or 0)
        if saved_turn > 0:
            self.journal.update_progress(turn=saved_turn)
            self.journal.mark_saved_turn(saved_turn)
        self.journal.record_decision("save_game", f"slot_{target_slot}", reason or label)
        self.journal.save(slot=target_slot)
        self._log(
            "存档执行",
            llm_ms=0,
            decision=f"{source_label} -> save slot={target_slot}",
            say=say,
            status=f"ok={res.get('ok')}",
        )
        self._drain_world_feedback(res)
        return {
            "handled": True,
            "intent": "save_confirm",
            "op": "save",
            "ok": True,
            "slot": target_slot,
            "result": res,
        }

    def _execute_fork_choice(
        self,
        chosen_opt: Dict[str, Any],
        *,
        source_label: str,
    ) -> Dict[str, Any]:
        assert self.pending_fork is not None
        fork_info = self.pending_fork
        seq = int(fork_info.get("seq", 0))
        bt = int(chosen_opt.get("branch_type", 0))
        lbl = str(chosen_opt.get("label") or f"路线{bt}")
        say = f"好嘞，走{lbl}！"
        self.pending_fork = None

        if not self.running and not self.paused:
            self.running = True

        res = self.service.advance_world(
            action="advance_map",
            seq=seq,
            branch_type=bt,
            say=say,
            wait_for_speech="finished",
            fast_forward_max_tiles=15,
        )
        world_after = res.get("world") if isinstance(res.get("world"), dict) else {}
        next_phase = str(world_after.get("phase") or "-")
        self._log(
            "分岔确认",
            llm_ms=0,
            decision=f"{source_label} -> branch_type={bt}({lbl})",
            say=say,
            status=f"ok={res.get('ok')} -> {next_phase}",
        )
        self._drain_world_feedback(res)
        return {"handled": True, "intent": "fork_choice", "branch_type": bt, "result": res}

    def _drain_world_feedback(self, action_result: Dict[str, Any]) -> None:
        """Consume any user_messages or hud_paused piggybacked inside an advance_world response."""
        world_after = action_result.get("world") if isinstance(action_result.get("world"), dict) else {}
        if not world_after:
            return
        if world_after.get("hud_paused"):
            self.paused = True
        for umsg in list(world_after.get("user_messages") or []):
            if self.stopped:
                break
            self.handle_user_message(umsg)

    def handle_user_message(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        """Classify and immediately respond to a voice/text/button user message."""
        kind = str(msg.get("kind") or "directive").strip().lower()
        text = str(msg.get("text") or "").strip()

        # 0. Direct HUD pause/resume button events (0ms)
        if kind == "pause":
            self.paused = True
            self._log("用户暂停", llm_ms=0, decision="pause(按钮)", say="-", status="已暂停")
            return {"handled": True, "intent": "pause"}
        if kind == "resume":
            self.paused = False
            self.running = True
            self._log("用户继续", llm_ms=0, decision="resume(按钮)", say="-", status="自动推进中")
            return {"handled": True, "intent": "resume"}

        # 0.5. Zero-latency save/load/title confirmation (strict fail-closed on missing/invalid op)
        if self.pending_save_confirm is not None:
            sc_opts: List[Dict[str, Any]] = list(self.pending_save_confirm.get("options") or [])
            if kind == "save_confirm":
                req_op = str(msg.get("op") or "").strip().lower()
                req_slot = msg.get("slot")
                if req_op not in ("save", "load", "new_game", "cancel"):
                    say = "收到的存取档确认缺少明确操作类型，为防误操作已拒绝执行，请重新点选按钮或明确说明。"
                    self.service.post_hud_message(
                        text=say,
                        kind="alert",
                        title="确认无效",
                        wait_for_speech="none",
                    )
                    self._log("确认拒绝", llm_ms=0, decision=f"missing_or_invalid_op={req_op!r}", say=say, status="fail-closed")
                    return {"handled": True, "intent": "save_confirm_rejected", "error": "missing_or_invalid_op"}
                parsed_slot: Optional[int] = None
                if req_slot is not None and not isinstance(req_slot, bool):
                    try:
                        parsed_slot = int(req_slot)
                    except (TypeError, ValueError):
                        parsed_slot = None
                return self._execute_save_confirm(
                    op=req_op,
                    slot=parsed_slot,
                    label=text,
                    source_label="HUD点选",
                )

            matched_sc = match_spoken_save_confirm(text, sc_opts)
            if matched_sc is not None:
                m_op = str(matched_sc.get("op") or "").strip().lower()
                m_slot = matched_sc.get("slot")
                m_lbl = str(matched_sc.get("label") or text)
                return self._execute_save_confirm(
                    op=m_op,
                    slot=int(m_slot) if (m_slot is not None and not isinstance(m_slot, bool)) else None,
                    label=m_lbl,
                    source_label="语音直认",
                )

        # 0.7. Dialog manual/confirm choice (cancel guard + button click or spoken match)
        if self.pending_dialog_confirm is not None:
            dlg_seq = int(self.pending_dialog_confirm.get("seq", 0) or 0)
            dlg_opts: List[Dict[str, Any]] = list(self.pending_dialog_confirm.get("options") or [])
            req_op_dlg = str(msg.get("op") or "").strip().lower()
            req_bt_dlg = msg.get("branch_type")
            norm_cancel_text = text.strip(_TAIL_STRIP_CHARS)
            is_cancel_click = req_op_dlg == "cancel" or (
                kind == "fork_choice"
                and req_bt_dlg is not None
                and not isinstance(req_bt_dlg, bool)
                and int(req_bt_dlg) < 0
            )
            is_cancel_speech = bool(norm_cancel_text) and any(
                p in norm_cancel_text for p in _DIALOG_CANCEL_PHRASES
            )
            if is_cancel_click or is_cancel_speech:
                self.pending_dialog_confirm = None
                self._dismissed_dialog_seq = dlg_seq
                say_cancel = "好的，那这个选项留给你自己在游戏里点！"
                self.service.post_hud_message(
                    text=say_cancel,
                    kind="status",
                    title="交由玩家手点",
                    fork_options=[],
                    wait_for_speech="none",
                )
                self._log("剧情取消", llm_ms=0, decision=f"cancel seq={dlg_seq}", say=say_cancel, status="玩家手点")
                return {"handled": True, "intent": "dialog_confirm_cancelled", "seq": dlg_seq}

            selectable_dlg_opts = [
                o for o in dlg_opts if str(o.get("op") or "").strip().lower() != "cancel" and int(o.get("index", 0)) >= 0
            ]
            chosen_dlg: Optional[Dict[str, Any]] = None
            if kind == "fork_choice":
                if req_bt_dlg is not None and not isinstance(req_bt_dlg, bool):
                    chosen_dlg = next(
                        (o for o in selectable_dlg_opts if int(o.get("branch_type", -1)) == int(req_bt_dlg)),
                        None,
                    )
            if chosen_dlg is None:
                chosen_dlg = match_spoken_fork_choice(text, selectable_dlg_opts)
            if chosen_dlg is not None:
                is_dangerous = bool(self.pending_dialog_confirm.get("dangerous", True))
                opt_idx = int(chosen_dlg.get("index", chosen_dlg.get("branch_type", 0)))
                lbl = str(chosen_dlg.get("label") or f"选项{opt_idx}").replace(" (推荐)", "").strip()
                self.pending_dialog_confirm = None
                say = (
                    f"好嘞，高危弹窗按你说的选「{lbl}」！"
                    if is_dangerous
                    else f"好嘞，按你说的选「{lbl}」！"
                )
                res = self.service.advance_world(
                    action="dialog_choice",
                    seq=dlg_seq,
                    option_index=opt_idx,
                    say=say,
                    wait_for_speech="finished",
                )
                self.journal.record_decision(
                    "dialog_choice",
                    lbl,
                    "高危弹窗玩家确认" if is_dangerous else "剧情选项玩家确认",
                )
                self._save_journal_if_bound()
                self._log(
                    "高危确认" if is_dangerous else "剧情确认",
                    llm_ms=0,
                    decision=f"option_index={opt_idx}({lbl})",
                    say=say,
                    status=f"ok={res.get('ok')}",
                )
                self._drain_world_feedback(res)
                return {"handled": True, "intent": "dialog_confirm", "option_index": opt_idx, "result": res}

        # 1. Zero-latency fork confirmation (button click or spoken match)
        if self.pending_fork is not None:
            fork_opts: List[Dict[str, Any]] = list(self.pending_fork.get("options") or [])
            if kind == "fork_choice":
                req_bt = msg.get("branch_type")
                chosen = None
                if req_bt is not None:
                    for opt in fork_opts:
                        if int(opt.get("branch_type", -1)) == int(req_bt):
                            chosen = opt
                            break
                if chosen is None:
                    chosen = match_spoken_fork_choice(text, fork_opts)
                if chosen is None and fork_opts:
                    chosen = fork_opts[0]
                if chosen is not None:
                    return self._execute_fork_choice(chosen, source_label="HUD点选")

            matched = match_spoken_fork_choice(text, fork_opts)
            if matched is not None:
                return self._execute_fork_choice(matched, source_label="语音直认")

        # 1.5. Zero-latency explicit save / load voice requests
        sl_req = self._match_save_or_load_request(text)
        if sl_req in ("request_save", "request_load"):
            if self._effective_save_load_policy() == "disabled":
                say = "当前模式已关闭自动存取档，请直接在游戏内手动操作，或开启确认存档策略。"
                self.service.post_hud_message(
                    text=say,
                    kind="alert",
                    title="存取档已禁用",
                    wait_for_speech="none",
                )
                self._log("存取档禁用", llm_ms=0, decision=sl_req, say=say, status="disabled")
                return {"handled": True, "intent": sl_req, "detail": {"ok": False, "reason": "save_load_disabled"}}
            if sl_req == "request_save":
                detail = self.request_save_confirmation(reason="收到你的存档要求")
                return {"handled": True, "intent": "request_save", "detail": detail}
            detail = self.request_load_confirmation(reason="收到你的读档要求")
            return {"handled": True, "intent": "request_load", "detail": detail}

        # 2. Zero-latency unambiguous control words
        fast_intent = self._match_fast_control_intent(text)
        if fast_intent is not None:
            return self._apply_user_intent(
                intent=fast_intent,
                raw_text=text,
                reply="",
                directive="",
                llm_ms=0,
            )

        # 3. LLM intent classification + natural spoken reply
        ctx = {
            "phase": self._last_world_phase,
            "running": self.running,
            "paused": self.paused,
            "waiting_fork": self.pending_fork is not None,
            "user_text": text,
        }
        messages = [
            {"role": "system", "content": _INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))},
        ]
        llm_ms = 0
        try:
            parsed, llm_ms = self.llm.chat_json(
                messages,
                model=self.llm.fast_model,
                max_tokens=160,
            )
            intent = str(parsed.get("intent") or "chat").strip().lower()
            if intent not in ("chat", "start", "pause", "resume", "directive", "stop"):
                intent = "chat"
            reply = str(parsed.get("reply") or "").strip()
            directive = str(parsed.get("directive") or "").strip()
        except Exception as err:
            intent = "chat"
            reply = "收到啦，刚才网络稍微抖了一下，你再说一遍试试~"
            directive = ""
            self._log(
                "消息兜底",
                llm_ms=llm_ms,
                decision=f"LLM异常:{type(err).__name__}",
                say=reply,
                status=self._mode_status_label(),
            )
            self.service.post_hud_message(
                text=reply,
                kind="commentary",
                title="陪玩回复",
                wait_for_speech="none",
            )
            return {"handled": True, "intent": "chat", "reply": reply, "error": str(err)}

        return self._apply_user_intent(
            intent=intent,
            raw_text=text,
            reply=reply,
            directive=directive,
            llm_ms=llm_ms,
        )

    def _mode_status_label(self) -> str:
        if self.stopped:
            return "已停止"
        if self.paused:
            return "已暂停"
        if not self.running:
            return "待机中"
        if self.pending_save_confirm is not None:
            return "等待存取档确认"
        if self.pending_fork is not None:
            return "等待分岔确认"
        return "自主运营中" if self.autonomous else "自动推进中"

    def _apply_user_intent(
        self,
        *,
        intent: str,
        raw_text: str,
        reply: str,
        directive: str,
        llm_ms: int,
    ) -> Dict[str, Any]:
        if intent == "chat":
            say = reply or "我在听呢，随时吩咐！"
            self.service.post_hud_message(
                text=say,
                kind="commentary",
                title="陪玩回复",
                wait_for_speech="none",
            )
            self._log("语音闲聊", llm_ms=llm_ms, decision="chat", say=say, status=self._mode_status_label())
            return {"handled": True, "intent": "chat", "reply": say}

        if intent in ("start", "resume"):
            self.running = True
            self.paused = False
            self._sync_bridge_pause(False)
            say = reply or ("收到，立刻开推！" if intent == "start" else "好嘞，继续推进！")
            self.service.post_hud_message(
                text=say,
                kind="status",
                title="开始推图" if intent == "start" else "继续推图",
                wait_for_speech="none",
            )
            self._log("控制指令", llm_ms=llm_ms, decision=intent, say=say, status=self._mode_status_label())
            return {"handled": True, "intent": intent, "reply": say}

        if intent == "pause":
            self.paused = True
            self._sync_bridge_pause(True)
            say = reply or "好的，先暂停托管，等你叫我再继续。"
            self.service.post_hud_message(
                text=say,
                kind="status",
                title="已暂停",
                wait_for_speech="none",
            )
            self._log("控制指令", llm_ms=llm_ms, decision="pause", say=say, status=self._mode_status_label())
            return {"handled": True, "intent": "pause", "reply": say}

        if intent == "directive":
            saved = directive or raw_text
            self.pending_directive = saved
            if self.autonomous or self.policy.allow_map_explore:
                self.journal.update_progress(next_goal=saved)
                self.journal.record_decision("goal", saved, "玩家语音下达目标")
                self._save_journal_if_bound()
            say = reply or "收到战术指令，下回合我优先照办！"
            self.service.post_hud_message(
                text=say,
                kind="commentary",
                title="战术指令",
                wait_for_speech="none",
            )
            self._log(
                "战术指令",
                llm_ms=llm_ms,
                decision=f"directive={saved}",
                say=say,
                status=self._mode_status_label(),
            )
            return {"handled": True, "intent": "directive", "directive": saved, "reply": say}

        # stop
        self.stopped = True
        self.running = False
        say = reply or "好的，那我先下线休息啦，下次再一起玩！"
        self.service.post_hud_message(
            text=say,
            kind="status",
            title="伴游结束",
            wait_for_speech="finished",
        )
        self._log("退出伴游", llm_ms=llm_ms, decision="stop", say=say, status="已停止")
        return {"handled": True, "intent": "stop", "reply": say}

    # ---- 2. Battle Turn Planning ----

    def _build_compact_battle_payload(
        self,
        state: Dict[str, Any],
        *,
        supports_turn_plan: bool = True,
    ) -> Dict[str, Any]:
        resources = state.get("resources") if isinstance(state.get("resources"), dict) else {}
        compact_res: Dict[str, Any] = {}
        for key in ("AP", "max_AP", "combo"):
            if key in resources:
                compact_res[key] = resources[key]
        for k, v in resources.items():
            if k not in compact_res and v:
                compact_res[k] = v

        compact_enemies: List[Dict[str, Any]] = []
        for en in state.get("enemies") or []:
            if not isinstance(en, dict):
                continue
            item: Dict[str, Any] = {
                "id": en.get("id"),
                "name": en.get("name"),
                "hp": en.get("hp"),
                "max_hp": en.get("max_hp"),
            }
            if en.get("shield"):
                item["shield"] = en["shield"]
            if en.get("buffs"):
                item["buffs"] = en["buffs"]
            if en.get("intent"):
                item["intent"] = en["intent"]
            extra = en.get("extra") if isinstance(en.get("extra"), dict) else {}
            for ek in ("weak_point", "weakness", "race", "enemy_type", "element", "is_boss"):
                if extra.get(ek):
                    item[ek] = extra[ek]
            compact_enemies.append(item)

        compact_allies: List[Dict[str, Any]] = []
        for al in state.get("allies") or []:
            if not isinstance(al, dict):
                continue
            extra = al.get("extra") if isinstance(al.get("extra"), dict) else {}
            item = {
                "name": al.get("name"),
                "hp": al.get("hp"),
                "max_hp": al.get("max_hp"),
            }
            if al.get("id"):
                item["id"] = al["id"]
            if "is_active" in al or "is_active" in extra:
                item["is_active"] = bool(al["is_active"] if "is_active" in al else extra.get("is_active"))
            for rk in ("mp", "max_mp", "tp", "max_tp"):
                val = al.get(rk) if rk in al else extra.get(rk)
                if val is not None:
                    item[rk] = val
            if al.get("shield"):
                item["shield"] = al["shield"]
            if al.get("buffs"):
                item["buffs"] = al["buffs"]
            if extra.get("party_bonuses"):
                item["party_bonuses"] = extra["party_bonuses"]
            compact_allies.append(item)

        usable_skills: List[Dict[str, Any]] = []
        for act in state.get("available_actions") or []:
            if not isinstance(act, dict) or not act.get("usable"):
                continue
            rem = act.get("remaining_uses")
            if rem is not None and int(rem) <= 0:
                continue
            cost = act.get("cost") if isinstance(act.get("cost"), dict) else {}
            sk: Dict[str, Any] = {
                "action_id": act.get("action_id"),
                "name": act.get("name"),
                "cost_ap": int(cost.get("AP", 0) or 0),
            }
            if cost:
                sk["cost"] = dict(cost)
            if act.get("category"):
                sk["category"] = act["category"]
            if rem is not None:
                sk["remaining_uses"] = int(rem)
            if act.get("valid_targets"):
                sk["valid_targets"] = act["valid_targets"]
            desc = str(act.get("description") or "").strip()
            if desc:
                sk["description"] = desc[:80]
            usable_skills.append(sk)

        payload: Dict[str, Any] = {
            "turn": int(state.get("turn", 1) or 1),
            "is_boss": bool(state.get("is_boss_battle", False)),
            "max_steps": int(self.config.engine.max_plan_steps) if supports_turn_plan else 1,
            "resources": compact_res,
            "enemies": compact_enemies,
            "allies": compact_allies,
            "usable_skills": usable_skills,
        }
        if not supports_turn_plan:
            payload["supports_turn_plan"] = False
        extra_ctx = str(state.get("extra_context") or "").strip()
        if extra_ctx:
            payload["party_notes"] = extra_ctx[:220]
        if self.pending_directive:
            payload["pending_directive"] = self.pending_directive
        if self.autonomous:
            j_note = self.journal.to_prompt_summary(max_chars=220)
            if j_note and j_note != "新周目暂无记录":
                payload["campaign_note"] = j_note
        return payload

    def _update_battle_tracker(self, state: Dict[str, Any]) -> None:
        allies = list(state.get("allies") or [])
        enemies = list(state.get("enemies") or [])
        cur_hp = sum(int(a.get("hp", 0) or 0) for a in allies if isinstance(a, dict))
        max_hp = max(1, sum(int(a.get("max_hp", 0) or 0) for a in allies if isinstance(a, dict)))
        enemy_name = str(enemies[0].get("name") or "敌人") if enemies and isinstance(enemies[0], dict) else "敌人"
        is_boss = bool(state.get("is_boss_battle", False))
        turn = int(state.get("turn", 1) or 1)

        if self._active_battle is None:
            self._active_battle = {
                "enemy_name": enemy_name,
                "is_boss": is_boss,
                "start_hp": cur_hp,
                "min_hp": cur_hp,
                "last_hp": cur_hp,
                "max_hp": max_hp,
                "turns": turn,
            }
        else:
            self._active_battle["enemy_name"] = enemy_name or self._active_battle.get("enemy_name", "敌人")
            self._active_battle["is_boss"] = bool(self._active_battle.get("is_boss")) or is_boss
            self._active_battle["last_hp"] = cur_hp
            self._active_battle["min_hp"] = min(int(self._active_battle.get("min_hp", cur_hp)), cur_hp)
            self._active_battle["max_hp"] = max(int(self._active_battle.get("max_hp", 1)), max_hp)
            self._active_battle["turns"] = max(int(self._active_battle.get("turns", 1)), turn)

    def plan_battle_turn(
        self,
        battle_state: Dict[str, Any],
        *,
        supports_turn_plan: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Plan and execute a battle turn (or single actor action when supports_turn_plan=False)."""
        self._update_battle_tracker(battle_state)
        if supports_turn_plan is None:
            adapter = getattr(self.service, "_adapter", None)
            stp_fn = getattr(adapter, "supports_turn_plan", None) if adapter is not None else None
            supports_turn_plan = bool(stp_fn()) if callable(stp_fn) else True
        else:
            supports_turn_plan = bool(supports_turn_plan)

        compact = self._build_compact_battle_payload(
            battle_state,
            supports_turn_plan=supports_turn_plan,
        )
        is_boss = bool(compact["is_boss"])
        chosen_model = self.llm.smart_model if is_boss else self.llm.fast_model
        sys_prompt = _BATTLE_SYSTEM_PROMPT if supports_turn_plan else _SINGLE_STEP_BATTLE_SYSTEM_PROMPT

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": json.dumps(compact, ensure_ascii=False, separators=(",", ":"))},
        ]

        llm_ms = 0
        raw_steps: Any = []
        say = ""
        llm_error: Optional[str] = None
        try:
            parsed, llm_ms = self.llm.chat_json(
                messages,
                model=chosen_model,
                max_tokens=220,
            )
            if parsed.get("steps") is not None:
                raw_steps = parsed.get("steps") or []
            elif parsed.get("action_id"):
                raw_steps = [{"action_id": parsed.get("action_id"), "target_id": parsed.get("target_id")}]
            else:
                raw_steps = []
            say = str(parsed.get("say") or "").strip()
        except Exception as err:
            llm_error = f"{type(err).__name__}: {err}"

        step_cap = int(self.config.engine.max_plan_steps) if supports_turn_plan else 1
        steps, used_fallback = sanitize_battle_steps(
            raw_steps,
            battle_state,
            max_plan_steps=step_cap,
            allow_append_end_turn=supports_turn_plan,
        )

        if not steps:
            self._log(
                "战斗无动作",
                llm_ms=llm_ms,
                decision="无可用动作",
                say="-",
                status=f"T{compact['turn']}",
            )
            return {"ok": False, "steps": [], "used_fallback": used_fallback, "error": llm_error}

        if not say:
            first_id = steps[0]["action_id"]
            if used_fallback:
                say = "先打一轮主力技能压血线！" if first_id != "end_turn" else "这回合AP用完了，直接过回合。"
            else:
                say = f"第{compact['turn']}回合直接连招出手！"

        exec_res = self.service.execute_turn_plan(
            steps=steps,
            reasoning=say,
            wait_for_speech="started",
            compact=True,
        )

        if self.pending_directive and exec_res.get("steps_executed", 0) > 0:
            self.pending_directive = None

        step_chain = "->".join(s["action_id"] for s in steps)
        tag = "兜底" if used_fallback else ("BOSS" if is_boss else "连招")
        self._log(
            f"战斗T{compact['turn']}",
            llm_ms=llm_ms,
            decision=f"[{tag}] {step_chain}",
            say=say,
            status=f"执行{exec_res.get('steps_executed', 0)}/{len(steps)}步 model={chosen_model}",
        )

        # Handle any user messages piggybacked on execute_turn_plan response
        for umsg in list(exec_res.get("user_messages") or []):
            self.handle_user_message(umsg)
        if exec_res.get("hud_paused"):
            self.paused = True

        return {
            "ok": bool(exec_res.get("ok")),
            "steps": steps,
            "say": say,
            "used_fallback": used_fallback,
            "llm_ms": llm_ms,
            "model": chosen_model,
            "result": exec_res,
        }

    # ---- 3. Map Fork Advisor & Autonomous Campaign Handlers ----

    def choose_autonomous_map_fork(self, world: Dict[str, Any]) -> Dict[str, Any]:
        """Autonomously pick a map fork route using campaign journal context, speak reason, and advance."""
        ms = world.get("map") if isinstance(world.get("map"), dict) else {}
        selectable = [s for s in (ms.get("selectable") or []) if isinstance(s, dict)]
        seq = int(ms.get("seq", 0) or 0)
        if len(selectable) < 2:
            return {"ok": False, "skipped": True, "reason": "not_a_fork"}

        compact_opts: List[Dict[str, Any]] = []
        for idx, opt in enumerate(selectable):
            compact_opts.append(
                {
                    "index": int(opt.get("index", idx)),
                    "branch_type": int(opt.get("branch_type", idx)),
                    "label": str(opt.get("label") or opt.get("desc") or f"路线{idx + 1}"),
                    "desc": str(opt.get("desc") or "")[:60],
                    "story": str(opt.get("story") or "")[:60],
                    "next_node_type": str(opt.get("next_node_type") or ""),
                }
            )

        ctx = {
            "quest_name": str(ms.get("quest_name") or ""),
            "place_name": str(ms.get("place_name") or ""),
            "party_hp": int(ms.get("party_hp", 0) or 0),
            "party_max_hp": int(ms.get("party_max_hp", 0) or 0),
            "journal": self.journal.to_prompt_summary(max_chars=360),
            "options": compact_opts,
        }
        messages = [
            {"role": "system", "content": _AUTONOMOUS_FORK_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))},
        ]

        llm_ms = 0
        chosen_raw_idx: Optional[int] = None
        reason = ""
        say = ""
        try:
            parsed, llm_ms = self.llm.chat_json(
                messages,
                model=self.llm.fast_model,
                max_tokens=160,
            )
            if parsed.get("chosen_index") is not None:
                chosen_raw_idx = int(parsed["chosen_index"])
            elif parsed.get("recommended_index") is not None:
                chosen_raw_idx = int(parsed["recommended_index"])
            reason = str(parsed.get("reason") or "").strip()[:24]
            say = str(parsed.get("say") or "").strip()
        except Exception:
            pass

        chosen_pos = 0
        if chosen_raw_idx is not None:
            matched_pos = next(
                (i for i, o in enumerate(compact_opts) if int(o["index"]) == chosen_raw_idx),
                None,
            )
            if matched_pos is not None:
                chosen_pos = matched_pos
            elif 0 <= chosen_raw_idx < len(compact_opts):
                chosen_pos = chosen_raw_idx

        chosen_opt = compact_opts[chosen_pos]
        if not reason:
            reason = "路线收益更稳妥"
        if not say:
            say = f"我决定走{chosen_opt['label']}，{reason}，直接推进啦！"

        bt = int(chosen_opt["branch_type"])
        res = self.service.advance_world(
            action="advance_map",
            seq=seq,
            branch_type=bt,
            say=say,
            wait_for_speech="finished",
            fast_forward_max_tiles=15,
        )
        self.journal.record_decision("map_fork", chosen_opt["label"], reason)
        self._save_journal_if_bound()
        world_after = res.get("world") if isinstance(res.get("world"), dict) else {}
        self._log(
            "自主选路",
            llm_ms=llm_ms,
            decision=f"branch_type={bt}({chosen_opt['label']}) | {reason}",
            say=say,
            status=f"ok={res.get('ok')} -> {world_after.get('phase', '-')}",
        )
        self._drain_world_feedback(res)
        return {
            "ok": bool(res.get("ok")),
            "autonomous": True,
            "chosen": chosen_opt,
            "branch_type": bt,
            "reason": reason,
            "say": say,
            "llm_ms": llm_ms,
            "result": res,
        }

    def _auto_save_dedicated_slot(
        self,
        *,
        world: Optional[Dict[str, Any]] = None,
        reason: str = "",
    ) -> Dict[str, Any]:
        """Auto-save ONLY to the explicitly configured dedicated slot; downgrade to confirm if invalid."""
        if self._effective_save_load_policy() != "auto_dedicated_slot":
            return self.request_save_confirmation(world=world, reason=reason)

        target_slot = int(self.policy.dedicated_save_slot)  # type: ignore[arg-type]
        save_slots = self._resolve_save_slots(world, need_key="can_save", allow_refresh=True)
        if not save_slots or save_slots.get("can_save") is not True:
            return {"ok": False, "reason": "cannot_save"}

        save_seq = int(save_slots.get("seq", 0) or 0)
        cur_turn = int(save_slots.get("current_turn", 0) or 0)
        prefix = f"{reason}，" if reason else ""
        say = f"{prefix}已自动为你存档到专属 {target_slot} 号槽！"
        res = self.service.advance_world(
            action="save_game",
            seq=save_seq,
            slot=target_slot,
            confirmed=True,
            say=say,
            wait_for_speech="finished",
            wait_seconds=1.0,
        )
        world_after = res.get("world") if isinstance(res.get("world"), dict) else {}
        slots_after = world_after.get("save_slots") if isinstance(world_after.get("save_slots"), dict) else {}
        save_failed = (
            res.get("ok") is not True
            or _is_op_failed(res.get("last_op_ok"))
            or _is_op_failed(slots_after.get("last_op_ok"))
        )
        if save_failed:
            self._log("专属存档失败", llm_ms=0, decision=f"slot={target_slot}", say=say, status="failed")
            return {"ok": False, "slot": target_slot, "error": "save_failed", "result": res}

        self.journal.slot = target_slot
        self._planned_slot = target_slot
        saved_turn = cur_turn if cur_turn > 0 else int(self.journal.current_turn or 0)
        if saved_turn > 0:
            self.journal.update_progress(turn=saved_turn)
            self.journal.mark_saved_turn(saved_turn)
        self.journal.record_decision("save_game", f"slot_{target_slot}", reason or "专属槽位自动存档")
        self.journal.save(slot=target_slot)
        self._log("专属存档", llm_ms=0, decision=f"auto slot={target_slot}", say=say, status="ok")
        self._drain_world_feedback(res)
        return {"ok": True, "auto_saved": True, "slot": target_slot, "say": say, "result": res}

    def handle_dialog_choice(self, world: Dict[str, Any]) -> Dict[str, Any]:
        """Handle story dialogs according to `self.policy.story_choices` (manual / confirm / auto)."""
        choice_policy = self.policy.story_choices
        if choice_policy == "manual":
            return {"ok": True, "waiting": True, "policy": "manual"}

        ds = world.get("dialog") if isinstance(world.get("dialog"), dict) else {}
        options = [o for o in (ds.get("options") or []) if isinstance(o, dict)]
        seq = int(ds.get("seq", 0) or 0)
        if not options:
            return {"ok": False, "error": "no_dialog_options"}

        if self._dismissed_dialog_seq is not None and self._dismissed_dialog_seq == seq:
            return {"ok": True, "waiting": True, "cancelled_by_user": True, "seq": seq}

        dlg_kind = str(ds.get("kind") or "dialog").strip().lower()
        caption = str(ds.get("caption") or "").strip()

        compact_opts = [
            {
                "index": int(o.get("index", i)),
                "label": str(o.get("label") or f"选项{i + 1}")[:60],
            }
            for i, o in enumerate(options)
        ]

        # Confirm mode: advise via LLM, preserve original game option order, and include cancel path
        if choice_policy == "confirm":
            if (
                self.pending_dialog_confirm is not None
                and int(self.pending_dialog_confirm.get("seq", -1)) == seq
            ):
                return {"ok": True, "waiting": True, "policy": "confirm", "seq": seq}

            ctx_c: Dict[str, Any] = {
                "kind": dlg_kind,
                "journal": self.journal.to_prompt_summary(max_chars=360),
                "options": compact_opts,
            }
            if caption:
                ctx_c["caption"] = caption[:120]
            messages_c = [
                {"role": "system", "content": _DIALOG_CONFIRM_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(ctx_c, ensure_ascii=False, separators=(",", ":"))},
            ]
            llm_ms_c = 0
            raw_idx_c: Optional[int] = None
            reason_c = ""
            say_c = ""
            try:
                parsed_c, llm_ms_c = self.llm.chat_json(
                    messages_c,
                    model=self.llm.fast_model,
                    max_tokens=160,
                )
                if parsed_c.get("option_index") is not None:
                    raw_idx_c = int(parsed_c["option_index"])
                elif parsed_c.get("recommended_index") is not None:
                    raw_idx_c = int(parsed_c["recommended_index"])
                reason_c = str(parsed_c.get("reason") or "").strip()[:24]
                say_c = str(parsed_c.get("say") or "").strip()
            except Exception:
                pass

            rec_pos_c = 0
            if raw_idx_c is not None:
                m_pos = next((i for i, o in enumerate(compact_opts) if int(o["index"]) == raw_idx_c), None)
                if m_pos is not None:
                    rec_pos_c = m_pos
                elif 0 <= raw_idx_c < len(compact_opts):
                    rec_pos_c = raw_idx_c

            rec_opt_c = compact_opts[rec_pos_c]
            if not reason_c:
                reason_c = "更贴合当前剧情推进"
            if not say_c:
                say_c = f"这里有剧情选项，我建议选第{rec_pos_c + 1}项「{rec_opt_c['label']}」，{reason_c}，听我的吗？也可以说取消自己点。"

            # Keep original game option order so spoken "选1/选2" always matches on-screen order
            hud_opts_c: List[Dict[str, Any]] = []
            for i, o in enumerate(compact_opts):
                is_rec = i == rec_pos_c
                entry: Dict[str, Any] = {
                    "index": o["index"],
                    "branch_type": o["index"],
                    "label": f"{o['label']} (推荐)" if is_rec else o["label"],
                    "kind": "dialog_confirm",
                    "recommended": is_rec,
                }
                if is_rec:
                    entry["reason"] = reason_c
                hud_opts_c.append(entry)
            hud_opts_c.append(
                {
                    "index": -1,
                    "branch_type": -1,
                    "label": "先不选（我自己点）",
                    "kind": "dialog_confirm",
                    "op": "cancel",
                    "recommended": False,
                }
            )

            post_res_c = self.service.post_hud_message(
                text=say_c,
                kind="fork",
                title="剧情选项确认",
                fork_options=hud_opts_c,
                wait_for_speech="finished",
            )
            self.pending_dialog_confirm = {
                "seq": seq,
                "kind": dlg_kind,
                "caption": caption,
                "dangerous": False,
                "options": hud_opts_c,
            }
            self._log(
                "剧情建议",
                llm_ms=llm_ms_c,
                decision=f"推荐 option_index={rec_opt_c['index']}({rec_opt_c['label']}) | {reason_c}",
                say=say_c,
                status="等待玩家确认",
            )
            return {
                "ok": True,
                "waiting": True,
                "policy": "confirm",
                "seq": seq,
                "recommended": hud_opts_c[rec_pos_c],
                "options": hud_opts_c,
                "say": say_c,
                "llm_ms": llm_ms_c,
                "post_result": post_res_c,
            }

        # Auto mode: dangerous yes_no dialog guard still escalates to player confirmation
        if dlg_kind == "yes_no" and any(kw in caption for kw in _DANGEROUS_DIALOG_KEYWORDS):
            if (
                self.pending_dialog_confirm is not None
                and int(self.pending_dialog_confirm.get("seq", -1)) == seq
            ):
                return {"ok": True, "waiting": True, "dangerous": True, "seq": seq}

            hud_opts: List[Dict[str, Any]] = [
                {
                    "index": o["index"],
                    "branch_type": o["index"],
                    "label": o["label"],
                    "kind": "dialog_confirm",
                    "recommended": False,
                }
                for o in compact_opts
            ]
            say = f"遇到高危确认弹窗「{caption[:40]}」，我不敢擅自替你点，请你确认选哪一项？"
            post_res = self.service.post_hud_message(
                text=say,
                kind="fork",
                title="高危弹窗确认",
                fork_options=hud_opts,
                wait_for_speech="finished",
            )
            self.pending_dialog_confirm = {
                "seq": seq,
                "kind": dlg_kind,
                "caption": caption,
                "dangerous": True,
                "options": hud_opts,
            }
            self._log(
                "高危拦截",
                llm_ms=0,
                decision=f"yes_no caption={caption[:40]}",
                say=say,
                status="转人工确认",
            )
            return {
                "ok": True,
                "waiting": True,
                "dangerous": True,
                "seq": seq,
                "caption": caption,
                "options": hud_opts,
                "post_result": post_res,
            }

        ctx: Dict[str, Any] = {
            "kind": dlg_kind,
            "journal": self.journal.to_prompt_summary(max_chars=360),
            "options": compact_opts,
        }
        if caption:
            ctx["caption"] = caption[:120]
        messages = [
            {"role": "system", "content": _DIALOG_CHOICE_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))},
        ]

        llm_ms = 0
        raw_idx: Optional[int] = None
        reason = ""
        say = ""
        try:
            parsed, llm_ms = self.llm.chat_json(
                messages,
                model=self.llm.fast_model,
                max_tokens=150,
            )
            if parsed.get("option_index") is not None:
                raw_idx = int(parsed["option_index"])
            reason = str(parsed.get("reason") or "").strip()[:24]
            say = str(parsed.get("say") or "").strip()
        except Exception:
            pass

        chosen = compact_opts[0]
        if raw_idx is not None:
            matched = next((o for o in compact_opts if int(o["index"]) == raw_idx), None)
            if matched is not None:
                chosen = matched
            elif 0 <= raw_idx < len(compact_opts):
                chosen = compact_opts[raw_idx]

        if not reason:
            reason = "顺应当前周目节奏"
        if not say:
            say = f"这里我选{chosen['label']}，{reason}。"

        opt_idx = int(chosen["index"])
        res = self.service.advance_world(
            action="dialog_choice",
            seq=seq,
            option_index=opt_idx,
            say=say,
            wait_for_speech="finished",
        )
        self.journal.record_decision("dialog_choice", chosen["label"], reason)
        self._save_journal_if_bound()
        world_after = res.get("world") if isinstance(res.get("world"), dict) else {}
        self._log(
            "剧情拍板",
            llm_ms=llm_ms,
            decision=f"option_index={opt_idx}({chosen['label']}) | {reason}",
            say=say,
            status=f"ok={res.get('ok')} -> {world_after.get('phase', '-')}",
        )
        self._drain_world_feedback(res)
        return {
            "ok": bool(res.get("ok")),
            "option_index": opt_idx,
            "chosen": chosen,
            "reason": reason,
            "say": say,
            "llm_ms": llm_ms,
            "result": res,
        }

    def handle_title_screen(self, world: Dict[str, Any]) -> Dict[str, Any]:
        """Handle title screen according to `save_load_policy` (disabled / confirm / auto_dedicated_slot)."""
        sl_policy = self._effective_save_load_policy()
        if sl_policy == "disabled":
            return {"ok": True, "waiting": True, "policy": "disabled"}

        ts = world.get("title") if isinstance(world.get("title"), dict) else {}
        title_seq = int(ts.get("seq", 0) or 0)

        # Auto dedicated slot mode: strictly operates ONLY on the configured dedicated slot
        if sl_policy == "auto_dedicated_slot":
            ded_slot = int(self.policy.dedicated_save_slot)  # type: ignore[arg-type]
            save_slots = self._resolve_save_slots(world, allow_refresh=True) or {}
            slots_list = [s for s in (save_slots.get("slots") or []) if isinstance(s, dict)]
            save_seq = int(save_slots.get("seq", 0) or 0)
            entry = self._find_slot_entry(ded_slot, slots_list)
            if entry and entry.get("exists") and save_slots.get("can_load") is True:
                self.journal = CampaignJournal.load(ded_slot, base_dir=self.journal_dir)
                self._planned_slot = ded_slot
                say = f"检测到专属 {ded_slot} 号存档，自动读档继续冒险！"
                res = self.service.advance_world(
                    action="load_game",
                    seq=save_seq,
                    slot=ded_slot,
                    confirmed=True,
                    say=say,
                    wait_for_speech="finished",
                    wait_seconds=1.5,
                )
                self._turn_save_prompted.clear()
                self._last_save_prompt_key = None
                self._log("标题自读", llm_ms=0, decision=f"load dedicated slot={ded_slot}", say=say, status=f"ok={res.get('ok')}")
                self._drain_world_feedback(res)
                return {"ok": bool(res.get("ok")), "op": "load", "slot": ded_slot, "auto": True, "result": res}

            self._planned_slot = ded_slot
            self.journal = CampaignJournal(slot=None, base_dir=self.journal_dir)
            self._turn_save_prompted.clear()
            self._last_save_prompt_key = None
            say = f"专属 {ded_slot} 号槽目前为空，自动开新档出发！"
            res = self.service.advance_world(
                action="title_action",
                seq=title_seq,
                title_action="new_game",
                say=say,
                wait_for_speech="finished",
                wait_seconds=1.5,
            )
            self._log("标题自开", llm_ms=0, decision=f"new_game dedicated slot={ded_slot}", say=say, status=f"ok={res.get('ok')}")
            self._drain_world_feedback(res)
            return {"ok": bool(res.get("ok")), "op": "new_game", "slot": ded_slot, "auto": True, "result": res}

        if (
            self.pending_save_confirm is not None
            and self.pending_save_confirm.get("mode") == "title"
            and int(self.pending_save_confirm.get("seq", -1)) == title_seq
        ):
            return {"ok": True, "waiting": True, "seq": title_seq}

        min_slot = self._min_writable_save_slot()
        save_slots = self._resolve_save_slots(world, allow_refresh=True) or {}
        slots_list = [s for s in (save_slots.get("slots") or []) if isinstance(s, dict)]
        save_seq = int(save_slots.get("seq", 0) or 0)
        first_empty = self._resolve_first_empty_slot(save_slots, min_slot=min_slot)

        slot_map: Dict[int, Dict[str, Any]] = {}
        for s in slots_list:
            s_num = self._slot_num(s)
            if s_num is not None and 0 <= s_num < _MAX_SAVE_SLOT:
                slot_map[s_num] = s

        latest_j = CampaignJournal.find_latest(self.journal_dir)
        resumable_slot: Optional[int] = None
        if latest_j is not None and latest_j.slot is not None:
            info = slot_map.get(int(latest_j.slot))
            if info and info.get("exists"):
                resumable_slot = int(latest_j.slot)

        new_game_slot: Optional[int] = first_empty if min_slot <= first_empty < _MAX_SAVE_SLOT else None
        new_game_label = (
            f"从头开新档（拟用 {new_game_slot} 号空槽）"
            if new_game_slot is not None
            else "从头开新档（手动槽位已满，存档时请指定覆盖槽位）"
        )

        opts: List[Dict[str, Any]] = []
        if resumable_slot is not None:
            status_desc = self._format_slot_status(resumable_slot, slots_list)
            opts.append(
                {
                    "index": 0,
                    "branch_type": 0,
                    "kind": "save_confirm",
                    "op": "load",
                    "slot": resumable_slot,
                    "label": f"续玩 {resumable_slot} 号槽（{status_desc}）",
                    "recommended": True,
                    "reason": "上次AI周目日记对应存档",
                }
            )
            opts.append(
                {
                    "index": 1,
                    "branch_type": 1,
                    "kind": "save_confirm",
                    "op": "new_game",
                    "slot": new_game_slot,
                    "label": new_game_label,
                    "recommended": False,
                }
            )
            opts.append(
                {
                    "index": 2,
                    "branch_type": 2,
                    "kind": "save_confirm",
                    "op": "cancel",
                    "slot": None,
                    "label": "先不操作",
                    "recommended": False,
                }
            )
            say = (
                f"回到标题界面啦！检测到上次 AI 周目的 {resumable_slot} 号存档还在，"
                f"推荐直接续玩，也可以选择{new_game_label}，听你的吗？"
            )
        else:
            opts.append(
                {
                    "index": 0,
                    "branch_type": 0,
                    "kind": "save_confirm",
                    "op": "new_game",
                    "slot": new_game_slot,
                    "label": new_game_label,
                    "recommended": True,
                    "reason": "全新周目开局",
                }
            )
            next_idx = 1
            existing_other_num = next(
                (s_num for s_num, s in slot_map.items() if s.get("exists")),
                None,
            )
            if existing_other_num is not None:
                opts.append(
                    {
                        "index": next_idx,
                        "branch_type": next_idx,
                        "kind": "save_confirm",
                        "op": "load",
                        "slot": existing_other_num,
                        "label": f"读取 {existing_other_num} 号槽（{self._format_slot_status(existing_other_num, slots_list)}）",
                        "recommended": False,
                    }
                )
                next_idx += 1
            opts.append(
                {
                    "index": next_idx,
                    "branch_type": next_idx,
                    "kind": "save_confirm",
                    "op": "cancel",
                    "slot": None,
                    "label": "先不操作",
                    "recommended": False,
                }
            )
            say = (
                f"已在标题界面！推荐开新档并预留 {new_game_slot} 号空槽保存，确认现在开局吗？"
                if new_game_slot is not None
                else "已在标题界面！推荐从头开新档，确认现在开局吗？"
            )

        post_res = self.service.post_hud_message(
            text=say,
            kind="fork",
            title="建档 / 读档确认",
            fork_options=opts,
            wait_for_speech="finished",
        )
        self.pending_save_confirm = {
            "mode": "title",
            "seq": title_seq,
            "save_seq": save_seq,
            "options": opts,
            "slots": slots_list,
            "first_empty_slot": first_empty,
        }
        self._log(
            "标题确认",
            llm_ms=0,
            decision=f"推荐 {opts[0]['op']} slot={opts[0]['slot']}",
            say=say,
            status="等待玩家确认",
        )
        return {
            "ok": True,
            "waiting": True,
            "seq": title_seq,
            "recommended": opts[0],
            "options": opts,
            "say": say,
            "post_result": post_res,
        }

    def handle_cp_select(self, world: Dict[str, Any]) -> Dict[str, Any]:
        """Use smart_model to select cost-effective CP bonuses within budget and record to journal."""
        cp = world.get("cp_state") if isinstance(world.get("cp_state"), dict) else {}
        seq = int(cp.get("seq", 0) or 0)
        avail_points = max(0, int(cp.get("avail_points", 0) or 0))
        start_type = int(cp.get("start_type", 0) or 0)
        raw_options = [o for o in (cp.get("options") or []) if isinstance(o, dict)]

        opt_map: Dict[int, Dict[str, Any]] = {}
        compact_opts: List[Dict[str, Any]] = []
        for i, o in enumerate(raw_options):
            idx = int(o.get("index", i))
            item = {
                "index": idx,
                "cost": max(0, int(o.get("cost", 0) or 0)),
                "selected": bool(o["is_selected"] if "is_selected" in o else o.get("selected", False)),
                "enabled": bool(o["is_enabled"] if "is_enabled" in o else o.get("enabled", True)),
                "name": str(o.get("name") or f"CP加成{idx}")[:40],
                "desc": str(o.get("desc") or "")[:60],
            }
            opt_map[idx] = item
            compact_opts.append(item)

        ctx = {
            "avail_points": avail_points,
            "start_type": start_type,
            "journal": self.journal.to_prompt_summary(max_chars=300),
            "options": compact_opts,
        }
        messages = [
            {"role": "system", "content": _CP_SELECT_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))},
        ]

        llm_ms = 0
        raw_toggles: List[int] = []
        say = ""
        used_fallback = False
        try:
            parsed, llm_ms = self.llm.chat_json(
                messages,
                model=self.llm.smart_model,
                max_tokens=220,
            )
            if isinstance(parsed.get("toggle_indices"), list):
                raw_toggles = [int(x) for x in parsed["toggle_indices"]]
            say = str(parsed.get("say") or "").strip()
        except Exception:
            used_fallback = True

        # Budget-safe validation of requested toggles
        valid_toggles: List[int] = []
        seen: set[int] = set()
        remaining = avail_points
        selected_state: Dict[int, bool] = {idx: bool(o["selected"]) for idx, o in opt_map.items()}

        for idx in raw_toggles:
            if idx in seen or idx not in opt_map:
                continue
            opt = opt_map[idx]
            if not opt["enabled"]:
                continue
            cost = int(opt["cost"])
            if selected_state[idx]:
                # Toggling off refunds cost
                selected_state[idx] = False
                remaining += cost
                valid_toggles.append(idx)
                seen.add(idx)
            elif cost <= remaining:
                selected_state[idx] = True
                remaining -= cost
                valid_toggles.append(idx)
                seen.add(idx)

        # Heuristic fallback if LLM failed and nothing was picked despite affordable enabled options
        if used_fallback and not valid_toggles:
            affordable = [
                o
                for o in compact_opts
                if o["enabled"] and not selected_state[o["index"]] and o["cost"] <= remaining
            ]
            affordable.sort(key=lambda o: (-int(o["cost"]), int(o["index"])))
            for opt in affordable:
                if opt["cost"] <= remaining:
                    selected_state[opt["index"]] = True
                    remaining -= int(opt["cost"])
                    valid_toggles.append(int(opt["index"]))

        final_names = [opt_map[idx]["name"] for idx, sel in selected_state.items() if sel and idx in opt_map]
        if not say:
            if final_names:
                say = f"周目CP我挑了{'、'.join(final_names[:3])}，性价比最高，准备开局！"
            else:
                say = "当前可用CP点直接确认开局，咱们出发！"

        res = self.service.advance_world(
            action="cp_select",
            seq=seq,
            toggle_indices=valid_toggles,
            confirm=True,
            say=say,
            wait_for_speech="finished",
        )
        self.journal.update_progress(cp_bonuses=final_names)
        self.journal.record_decision("cp_select", ",".join(final_names) or "无加成", f"剩{remaining}CP")
        self._save_journal_if_bound()

        self._log(
            "CP加点",
            llm_ms=llm_ms,
            decision=f"toggles={valid_toggles} names={final_names} model={self.llm.smart_model}",
            say=say,
            status=f"ok={res.get('ok')}",
        )
        self._drain_world_feedback(res)
        return {
            "ok": bool(res.get("ok")),
            "toggle_indices": valid_toggles,
            "selected_bonuses": final_names,
            "model": self.llm.smart_model,
            "say": say,
            "llm_ms": llm_ms,
            "result": res,
        }

    def handle_strategy_select(self, world: Dict[str, Any]) -> Dict[str, Any]:
        """Use smart_model to plan grand-strategy preparation, mission, or basecamp selection."""
        if not self.policy.allow_strategy_select:
            return {"ok": True, "waiting": True, "autonomous": False}

        strat = world.get("strategy") if isinstance(world.get("strategy"), dict) else {}
        seq = int(strat.get("seq", 0) or 0)
        mode = str(strat.get("mode") or "quest_select").strip().lower()
        turn = max(0, int(strat.get("turn", 0) or 0))
        human_dead_pct = round(max(0.0, float(strat.get("human_dead_pct", 0.0) or 0.0)), 2)
        food_ticket = max(0, int(strat.get("food_ticket", 0) or 0))
        countries = [c for c in (strat.get("countries") or []) if isinstance(c, dict)]
        all_quests = [q for q in (strat.get("quests") or []) if isinstance(q, dict)]

        self.journal.update_strategy_snapshot(
            turn=turn if turn > 0 else None,
            human_dead_pct=human_dead_pct,
            countries=countries,
        )

        # New-turn save confirmation / dedicated-slot save (once per turn)
        sl_policy = self._effective_save_load_policy()
        save_slots = world.get("save_slots") if isinstance(world.get("save_slots"), dict) else None
        if (
            self.policy.prompt_save_on_turn_change
            and sl_policy != "disabled"
            and turn >= 2
            and turn > int(self.journal.last_saved_turn or 0)
            and turn not in self._turn_save_prompted
            and self.pending_save_confirm is None
            and isinstance(save_slots, dict)
            and save_slots.get("can_save") is True
        ):
            self._turn_save_prompted.add(turn)
            if sl_policy == "auto_dedicated_slot":
                self._auto_save_dedicated_slot(world=world, reason=f"进入第{turn}回合大战略阶段")
            else:
                save_detail = self.request_save_confirmation(
                    world=world,
                    reason=f"进入第{turn}回合大战略阶段",
                )
                if save_detail.get("ok") and save_detail.get("waiting"):
                    if self.pending_save_confirm is not None:
                        prev_turn = int(self.pending_save_confirm.get("current_turn", 0) or 0)
                        if turn > prev_turn:
                            self.pending_save_confirm["current_turn"] = turn
                    return {
                        "ok": True,
                        "waiting": True,
                        "save_prompted": True,
                        "turn": turn,
                        "detail": save_detail,
                    }

        selectable_quests = [q for q in all_quests if bool(q.get("selectable"))]
        if not selectable_quests:
            return {
                "ok": False,
                "waiting": True,
                "error": "no_selectable_quests",
                "mode": mode,
                "turn": turn,
            }

        compact_countries: List[Dict[str, Any]] = []
        for idx, c in enumerate(countries):
            compact_countries.append(
                {
                    "index": int(c.get("index", idx)),
                    "name": str(c.get("name") or f"国家{idx}")[:24],
                    "war_state": str(c.get("war_state") or "")[:20],
                    "player_army": int(c.get("player_army", 0) or 0),
                    "enemy_army": int(c.get("enemy_army", 0) or 0),
                    "admiral_dead": int(c.get("admiral_dead", 0) or 0),
                    "is_dead": bool(c.get("is_dead", False)),
                }
            )

        compact_quests: List[Dict[str, Any]] = []
        quest_by_index: Dict[int, Dict[str, Any]] = {}
        for idx, q in enumerate(selectable_quests):
            q_idx = int(q.get("index", idx))
            item = {
                "index": q_idx,
                "quest_id": int(q.get("quest_id", 0) or 0),
                "is_end_turn": bool(q.get("is_end_turn", False)),
                "category": str(q.get("category") or "")[:24],
                "name": str(q.get("name") or f"任务{q_idx}")[:48],
                "desc": str(q.get("desc") or "")[:80],
            }
            compact_quests.append(item)
            quest_by_index[q_idx] = item

        ctx: Dict[str, Any] = {
            "mode": mode,
            "turn": turn,
            "human_dead_pct": human_dead_pct,
            "food_ticket": food_ticket,
            "countries": compact_countries,
            "quests": compact_quests,
            "journal_summary": self.journal.to_prompt_summary(max_chars=520),
        }
        if self.pending_directive:
            ctx["pending_directive"] = self.pending_directive

        messages = [
            {"role": "system", "content": _STRATEGY_SELECT_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))},
        ]

        llm_ms = 0
        chosen: Optional[Dict[str, Any]] = None
        next_goal = ""
        say = ""
        used_fallback = False
        try:
            parsed, llm_ms = self.llm.chat_json(
                messages,
                model=self.llm.smart_model,
                max_tokens=220,
            )
            raw_q_idx = parsed.get("quest_index")
            if raw_q_idx is not None and not isinstance(raw_q_idx, bool):
                try:
                    cand_idx = int(raw_q_idx)
                    if cand_idx in quest_by_index:
                        chosen = quest_by_index[cand_idx]
                except (TypeError, ValueError):
                    pass
            next_goal = str(parsed.get("next_goal") or "").strip()[:60]
            say = str(parsed.get("say") or "").strip()
        except Exception:
            used_fallback = True

        # Hard safety fallback: first non-end-turn selectable quest, else first end-turn item
        if chosen is None:
            used_fallback = True
            say = ""
            non_end = [q for q in compact_quests if not q["is_end_turn"]]
            chosen = non_end[0] if non_end else compact_quests[0]

        if not say:
            if mode == "basecamp":
                say = f"据点阶段先触发「{chosen['name']}」，稳步补强实力和局势！"
            elif chosen["is_end_turn"]:
                say = f"本回合可办事项已妥，选择「{chosen['name']}」进入下一阶段。"
            else:
                say = f"第{turn}回合优先执行「{chosen['name']}」，争取把战局主动权抓在手里！"

        want_skip_summary = self.policy.story_advance in ("skip_read_only", "auto_all")
        res = self.service.advance_world(
            action="select_quest",
            seq=seq,
            quest_index=int(chosen["index"]),
            quest_id=int(chosen["quest_id"]),
            auto_result=True,
            auto_skip_summary=want_skip_summary,
            say=say,
            wait_for_speech="finished",
            wait_seconds=4.0,
        )

        self.journal.update_strategy_snapshot(
            turn=turn if turn > 0 else None,
            human_dead_pct=human_dead_pct,
            countries=countries,
        )
        if next_goal:
            self.journal.update_progress(next_goal=next_goal)
        decision_cat = "basecamp" if mode == "basecamp" else f"strategy_{mode}"
        self.journal.record_decision(
            decision_cat,
            chosen["name"],
            next_goal or chosen["category"] or mode,
        )
        self._save_journal_if_bound()
        if self.pending_directive and res.get("ok"):
            self.pending_directive = None

        world_after = res.get("world") if isinstance(res.get("world"), dict) else {}
        log_tag = "据点事件" if mode == "basecamp" else "战略选关"
        fallback_tag = "[兜底] " if used_fallback else ""
        self._log(
            log_tag,
            llm_ms=llm_ms,
            decision=f"{fallback_tag}T{turn}({mode}) q={chosen['index']}/{chosen['quest_id']}({chosen['name']})",
            say=say,
            status=f"ok={res.get('ok')} -> {world_after.get('phase', '-')} model={self.llm.smart_model}",
        )
        self._drain_world_feedback(res)
        return {
            "ok": bool(res.get("ok")),
            "mode": mode,
            "turn": turn,
            "quest_index": int(chosen["index"]),
            "quest_id": int(chosen["quest_id"]),
            "chosen": chosen,
            "next_goal": next_goal,
            "say": say,
            "used_fallback": used_fallback,
            "model": self.llm.smart_model,
            "llm_ms": llm_ms,
            "result": res,
        }

    def handle_food_ticket(self, world: Dict[str, Any]) -> Dict[str, Any]:
        """Use smart_model to spend food tickets on high-value cards, or finish immediately when empty."""
        if not self.policy.allow_growth_and_camp:
            return {"ok": True, "waiting": True, "autonomous": False}

        fd = world.get("food") if isinstance(world.get("food"), dict) else {}
        seq = int(fd.get("seq", 0) or 0)
        food_ticket = max(0, int(fd.get("food_ticket", 0) or 0))
        turn = max(0, int(fd.get("turn", 0) or 0))
        can_skip = bool(fd.get("can_skip", True))
        all_cards = [c for c in (fd.get("cards") or []) if isinstance(c, dict)]

        selectable_cards: List[Dict[str, Any]] = []
        card_by_index: Dict[int, Dict[str, Any]] = {}
        for idx, c in enumerate(all_cards):
            if not bool(c.get("selectable")):
                continue
            c_idx = int(c.get("index", idx))
            item = {
                "index": c_idx,
                "card_id": str(c.get("card_id") or ""),
                "name": str(c.get("name") or f"卡牌{c_idx}")[:36],
                "star": int(c.get("star", 0) or 0),
                "atk": int(c.get("atk", 0) or 0),
                "hp": int(c.get("hp", 0) or 0),
                "cost": max(0, int(c.get("cost", 0) or 0)),
            }
            selectable_cards.append(item)
            card_by_index[c_idx] = item

        affordable_cards = [c for c in selectable_cards if c["cost"] <= food_ticket]

        # Fast path: no tickets or no selectable/affordable cards -> finish directly without wasting an LLM call
        want_skip_summary = self.policy.story_advance in ("skip_read_only", "auto_all")
        if food_ticket <= 0 or not selectable_cards or not affordable_cards:
            say = (
                "食券已经用完啦，结束强化继续推进！"
                if food_ticket <= 0
                else "当前没有可消费食券强化的卡牌，直接结束养成阶段。"
            )
            res = self.service.advance_world(
                action="food_action",
                seq=seq,
                food_op="finish",
                card_index=-1,
                auto_result=True,
                auto_skip_summary=want_skip_summary,
                say=say,
                wait_for_speech="finished",
                wait_seconds=3.0,
            )
            self.journal.record_decision("food_ticket", "finish", f"余券{food_ticket}")
            self._save_journal_if_bound()
            world_after = res.get("world") if isinstance(res.get("world"), dict) else {}
            self._log(
                "食券养成",
                llm_ms=0,
                decision=f"finish(快捷结束/余券{food_ticket})",
                say=say,
                status=f"ok={res.get('ok')} -> {world_after.get('phase', '-')}",
            )
            self._drain_world_feedback(res)
            return {
                "ok": bool(res.get("ok")),
                "op": "finish",
                "card_index": -1,
                "say": say,
                "used_llm": False,
                "used_fallback": False,
                "llm_ms": 0,
                "result": res,
            }

        ctx: Dict[str, Any] = {
            "turn": turn,
            "food_ticket": food_ticket,
            "can_skip": can_skip,
            "cards": selectable_cards,
            "journal_summary": self.journal.to_prompt_summary(max_chars=420),
        }
        messages = [
            {"role": "system", "content": _FOOD_TICKET_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))},
        ]

        llm_ms = 0
        raw_op = ""
        raw_card_idx: Any = None
        say = ""
        used_fallback = False
        try:
            parsed, llm_ms = self.llm.chat_json(
                messages,
                model=self.llm.smart_model,
                max_tokens=180,
            )
            raw_op = str(parsed.get("op") or "").strip().lower()
            raw_card_idx = parsed.get("card_index")
            say = str(parsed.get("say") or "").strip()
        except Exception:
            used_fallback = True

        final_op = "finish"
        chosen_card: Optional[Dict[str, Any]] = None
        if raw_op == "finish" and can_skip:
            final_op = "finish"
        elif raw_op == "pick_card" and raw_card_idx is not None and not isinstance(raw_card_idx, bool):
            try:
                cand_idx = int(raw_card_idx)
                cand = card_by_index.get(cand_idx)
                if cand is not None and cand["cost"] <= food_ticket:
                    final_op = "pick_card"
                    chosen_card = cand
                else:
                    used_fallback = True
            except (TypeError, ValueError):
                used_fallback = True
        else:
            used_fallback = True

        if used_fallback:
            say = ""
            if affordable_cards:
                chosen_card = max(
                    affordable_cards,
                    key=lambda c: (int(c["atk"]), int(c["star"]), int(c["hp"]), -int(c["index"])),
                )
                final_op = "pick_card"
            else:
                final_op = "finish"
                chosen_card = None

        final_card_idx = int(chosen_card["index"]) if (final_op == "pick_card" and chosen_card is not None) else -1
        if not say:
            if final_op == "pick_card" and chosen_card is not None:
                say = f"把食券喂给{chosen_card['name']}，进一步拉高主力战力！"
            else:
                say = "先保留剩余食券，结束本轮强化继续推进。"

        res = self.service.advance_world(
            action="food_action",
            seq=seq,
            food_op=final_op,
            card_index=final_card_idx,
            auto_result=True,
            auto_skip_summary=want_skip_summary,
            say=say,
            wait_for_speech="finished",
            wait_seconds=3.0,
        )

        if final_op == "pick_card" and chosen_card is not None:
            rem_ticket = max(0, food_ticket - int(chosen_card["cost"]))
            self.journal.record_decision(
                "food_ticket",
                f"强化{chosen_card['name']}",
                f"耗{chosen_card['cost']}券/余{rem_ticket}",
            )
            dec_text = f"{'[兜底] ' if used_fallback else ''}pick_card={final_card_idx}({chosen_card['name']} cost={chosen_card['cost']})"
        else:
            self.journal.record_decision("food_ticket", "finish", f"余券{food_ticket}")
            dec_text = f"{'[兜底] ' if used_fallback else ''}finish(余券{food_ticket})"
        self._save_journal_if_bound()

        world_after = res.get("world") if isinstance(res.get("world"), dict) else {}
        self._log(
            "食券养成",
            llm_ms=llm_ms,
            decision=dec_text,
            say=say,
            status=f"ok={res.get('ok')} -> {world_after.get('phase', '-')} model={self.llm.smart_model}",
        )
        self._drain_world_feedback(res)
        return {
            "ok": bool(res.get("ok")),
            "op": final_op,
            "card_index": final_card_idx,
            "chosen": chosen_card,
            "say": say,
            "used_llm": True,
            "used_fallback": used_fallback,
            "model": self.llm.smart_model,
            "llm_ms": llm_ms,
            "result": res,
        }

    # ---- 3a. RPG Maker Overworld / Map Exploration ----

    def handle_map_explore(self, world: Dict[str, Any]) -> Dict[str, Any]:
        """Autonomously explore RPG Maker maps (interact_event / move_to / recover_heal)."""
        if not self.policy.allow_map_explore:
            return {"ok": True, "waiting": True, "policy": "disabled"}

        me = world.get("map_explore") if isinstance(world.get("map_explore"), dict) else {}
        seq = int(me.get("seq", 0) or 0)
        map_id = int(me.get("map_id", 0) or 0)
        map_name = str(me.get("map_name") or f"地图#{map_id}")
        player_x = int(me.get("player_x", 0) or 0)
        player_y = int(me.get("player_y", 0) or 0)
        gold = int(me.get("gold", 0) or 0)
        needs_heal = bool(me.get("needs_heal", False))
        can_heal = bool(me.get("can_heal_out_of_battle", False))

        raw_events = [e for e in (me.get("events") or []) if isinstance(e, dict)]
        raw_exits = [e for e in (me.get("exits") or []) if isinstance(e, dict)]

        reachable_events: List[Dict[str, Any]] = []
        reachable_exits: List[Dict[str, Any]] = []
        reachable_by_id: Dict[int, Dict[str, Any]] = {}

        for ev in raw_events:
            if not bool(ev.get("reachable", False)):
                continue
            eid = int(ev.get("event_id", 0) or 0)
            if eid <= 0:
                continue
            item = {
                "event_id": eid,
                "name": str(ev.get("name") or f"事件#{eid}")[:40],
                "x": int(ev.get("x", 0) or 0),
                "y": int(ev.get("y", 0) or 0),
                "distance": int(ev.get("distance", 0) or 0),
                "trigger": int(ev.get("trigger", 0) or 0),
                "tags": [str(t)[:20] for t in (ev.get("tags") or [])[:6]],
                "visited": bool(ev.get("visited", False)),
            }
            reachable_events.append(item)
            reachable_by_id[eid] = item

        for ex in raw_exits:
            if not bool(ex.get("reachable", False)):
                continue
            eid = int(ex.get("event_id", 0) or 0)
            if eid <= 0:
                continue
            item = {
                "event_id": eid,
                "name": str(ex.get("name") or f"出口#{eid}")[:40],
                "x": int(ex.get("x", 0) or 0),
                "y": int(ex.get("y", 0) or 0),
                "distance": int(ex.get("distance", 0) or 0),
                "target_map_id": int(ex.get("target_map_id", 0) or 0),
                "visited": bool(ex.get("visited", False)),
            }
            reachable_exits.append(item)
            reachable_by_id.setdefault(eid, item)

        if not reachable_events and not reachable_exits and not (needs_heal and can_heal):
            return {
                "ok": False,
                "waiting": True,
                "error": "no_reachable_target",
                "map_id": map_id,
                "map_name": map_name,
            }

        compact_party = [p for p in (me.get("party") or [])[:6] if isinstance(p, dict)]
        recent_dialog = [str(line)[:80] for line in (me.get("recent_dialog") or [])[-5:]]

        ctx: Dict[str, Any] = {
            "map_id": map_id,
            "map_name": map_name,
            "player_x": player_x,
            "player_y": player_y,
            "gold": gold,
            "needs_heal": needs_heal,
            "can_heal_out_of_battle": can_heal,
            "party": compact_party,
            "recent_dialog": recent_dialog,
            "events": reachable_events[:16],
            "exits": reachable_exits[:12],
            "journal_summary": self.journal.to_prompt_summary(max_chars=360),
        }
        if self.pending_directive:
            ctx["pending_directive"] = self.pending_directive

        is_new_map = self._last_explored_map_id != map_id
        chosen_model = self.llm.smart_model if (is_new_map or self.pending_directive) else self.llm.fast_model

        messages = [
            {"role": "system", "content": _MAP_EXPLORE_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))},
        ]

        llm_ms = 0
        raw_action = ""
        raw_event_id: Any = 0
        raw_x: Any = -1
        raw_y: Any = -1
        next_goal = ""
        say = ""
        used_fallback = False

        try:
            parsed, llm_ms = self.llm.chat_json(
                messages,
                model=chosen_model,
                max_tokens=200,
            )
            raw_action = str(parsed.get("explore_action") or "").strip()
            raw_event_id = parsed.get("event_id", 0)
            raw_x = parsed.get("x", -1)
            raw_y = parsed.get("y", -1)
            next_goal = str(parsed.get("next_goal") or "").strip()[:60]
            say = str(parsed.get("say") or "").strip()
        except Exception:
            used_fallback = True

        # Strict hard validation
        final_action: Optional[str] = None
        final_event_id = 0
        final_x = -1
        final_y = -1

        if not used_fallback:
            if raw_action == "interact_event":
                if not isinstance(raw_event_id, bool):
                    try:
                        cand_eid = int(raw_event_id)
                        if cand_eid in reachable_by_id:
                            final_action = "interact_event"
                            final_event_id = cand_eid
                    except (TypeError, ValueError):
                        pass
            elif raw_action == "recover_heal":
                if can_heal:
                    final_action = "recover_heal"
            elif raw_action == "move_to":
                if not isinstance(raw_x, bool) and not isinstance(raw_y, bool):
                    try:
                        cx = int(raw_x)
                        cy = int(raw_y)
                        if cx >= 0 and cy >= 0:
                            final_action = "move_to"
                            final_x = cx
                            final_y = cy
                    except (TypeError, ValueError):
                        pass

        # Safe fallback: heal if needed & available -> nearest unvisited event -> nearest unvisited exit -> any reachable
        if final_action is None:
            used_fallback = True
            say = ""
            if needs_heal and can_heal:
                final_action = "recover_heal"
            else:
                unvisited_events = [e for e in reachable_events if not e["visited"]]
                unvisited_exits = [e for e in reachable_exits if not e["visited"]]
                pool = unvisited_events or unvisited_exits or reachable_events or reachable_exits
                if not pool:
                    return {
                        "ok": False,
                        "waiting": True,
                        "error": "no_reachable_target",
                        "map_id": map_id,
                        "map_name": map_name,
                    }
                best_target = min(pool, key=lambda item: (int(item["distance"]), int(item["event_id"])))
                final_action = "interact_event"
                final_event_id = int(best_target["event_id"])

        target_obj = reachable_by_id.get(final_event_id) if final_action == "interact_event" else None
        if not say:
            if final_action == "recover_heal":
                say = "队伍血线有点低，先在战外回一口血稳住状态！"
            elif final_action == "interact_event" and target_obj is not None:
                say = f"先去查看「{target_obj['name']}」，推进{map_name}探索！"
            else:
                say = f"先移动到({final_x},{final_y})探探前方的路！"

        res = self.service.advance_world(
            action="explore_map",
            seq=seq,
            explore_action=final_action,
            event_id=final_event_id,
            x=final_x,
            y=final_y,
            say=say,
            wait_for_speech="finished",
            wait_seconds=2.5,
        )

        self._last_explored_map_id = map_id
        if next_goal:
            self.journal.update_progress(next_goal=next_goal)
        if final_action == "recover_heal":
            choice_lbl = "recover_heal"
            dec_detail = f"map={map_name}({map_id}) recover_heal"
        elif final_action == "interact_event":
            tname = target_obj["name"] if target_obj else f"ev#{final_event_id}"
            choice_lbl = f"{tname}(#{final_event_id})"
            dec_detail = f"map={map_name}({map_id}) interact_event={final_event_id}({tname})"
        else:
            choice_lbl = f"move_to({final_x},{final_y})"
            dec_detail = f"map={map_name}({map_id}) move_to=({final_x},{final_y})"

        self.journal.record_decision("map_explore", choice_lbl, next_goal or map_name)
        self._save_journal_if_bound()
        if self.pending_directive and res.get("ok"):
            self.pending_directive = None

        world_after = res.get("world") if isinstance(res.get("world"), dict) else {}
        fb_tag = "[兜底] " if used_fallback else ""
        self._log(
            "地图探索",
            llm_ms=llm_ms,
            decision=f"{fb_tag}{dec_detail}",
            say=say,
            status=f"ok={res.get('ok')} -> {world_after.get('phase', '-')} model={chosen_model}",
        )
        self._drain_world_feedback(res)
        return {
            "ok": bool(res.get("ok")),
            "explore_action": final_action,
            "event_id": final_event_id,
            "x": final_x,
            "y": final_y,
            "next_goal": next_goal,
            "say": say,
            "used_fallback": used_fallback,
            "model": chosen_model,
            "llm_ms": llm_ms,
            "result": res,
        }

    # ---- 3b. Map Fork Advisor (Non-autonomous: NEVER auto-picks) ----

    def advise_map_fork(self, world: Dict[str, Any]) -> Dict[str, Any]:
        """Recommend a map fork route and wait for explicit player confirmation."""
        ms = world.get("map") if isinstance(world.get("map"), dict) else {}
        selectable = [s for s in (ms.get("selectable") or []) if isinstance(s, dict)]
        seq = int(ms.get("seq", 0) or 0)
        if len(selectable) < 2:
            return {"ok": False, "skipped": True, "reason": "not_a_fork"}

        bt_set = {int(s.get("branch_type", i)) for i, s in enumerate(selectable)}
        if (
            self.pending_fork is not None
            and int(self.pending_fork.get("seq", -1)) == seq
            and self.pending_fork.get("branch_types") == bt_set
        ):
            return {"ok": True, "waiting": True, "seq": seq}

        compact_opts: List[Dict[str, Any]] = []
        for idx, opt in enumerate(selectable):
            compact_opts.append(
                {
                    "index": int(opt.get("index", idx)),
                    "branch_type": int(opt.get("branch_type", idx)),
                    "label": str(opt.get("label") or opt.get("desc") or f"路线{idx + 1}"),
                    "desc": str(opt.get("desc") or "")[:60],
                    "story": str(opt.get("story") or "")[:60],
                    "next_node_type": str(opt.get("next_node_type") or ""),
                }
            )

        ctx = {
            "quest_name": str(ms.get("quest_name") or ""),
            "place_name": str(ms.get("place_name") or ""),
            "party_hp": int(ms.get("party_hp", 0) or 0),
            "party_max_hp": int(ms.get("party_max_hp", 0) or 0),
            "options": compact_opts,
        }
        messages = [
            {"role": "system", "content": _FORK_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))},
        ]

        llm_ms = 0
        rec_raw_idx: Optional[int] = None
        reason = ""
        say = ""
        try:
            parsed, llm_ms = self.llm.chat_json(
                messages,
                model=self.llm.fast_model,
                max_tokens=160,
            )
            if parsed.get("recommended_index") is not None:
                rec_raw_idx = int(parsed["recommended_index"])
            reason = str(parsed.get("reason") or "").strip()[:20]
            say = str(parsed.get("say") or "").strip()
        except Exception:
            pass

        # Resolve recommended option cleanly by matching `index` field or positional index
        rec_pos = 0
        if rec_raw_idx is not None:
            matched_pos = next(
                (i for i, o in enumerate(compact_opts) if int(o["index"]) == rec_raw_idx),
                None,
            )
            if matched_pos is not None:
                rec_pos = matched_pos
            elif 0 <= rec_raw_idx < len(compact_opts):
                rec_pos = rec_raw_idx

        rec_opt = compact_opts[rec_pos]
        if not reason:
            reason = "路线收益更稳妥"
        if not say:
            say = f"前面有岔路，我推荐走{rec_opt['label']}，{reason}，听我的吗？"

        # Place recommended option first for HUD button emphasis
        ordered_opts: List[Dict[str, Any]] = [
            {
                "index": rec_opt["index"],
                "branch_type": rec_opt["branch_type"],
                "label": rec_opt["label"],
                "kind": "map_fork",
                "recommended": True,
                "reason": reason,
            }
        ]
        for i, opt in enumerate(compact_opts):
            if i == rec_pos:
                continue
            ordered_opts.append(
                {
                    "index": opt["index"],
                    "branch_type": opt["branch_type"],
                    "label": opt["label"],
                    "kind": "map_fork",
                    "recommended": False,
                }
            )

        post_res = self.service.post_hud_message(
            text=say,
            kind="fork",
            title="路线确认",
            fork_options=ordered_opts,
            wait_for_speech="finished",
        )
        self.pending_fork = {
            "seq": seq,
            "quest_name": ctx["quest_name"],
            "options": ordered_opts,
            "branch_types": bt_set,
        }
        self._log(
            "分岔建议",
            llm_ms=llm_ms,
            decision=f"推荐 branch_type={rec_opt['branch_type']}({rec_opt['label']}) | {reason}",
            say=say,
            status="等待玩家确认",
        )
        return {
            "ok": True,
            "waiting": True,
            "seq": seq,
            "recommended": ordered_opts[0],
            "fork_options": ordered_opts,
            "say": say,
            "llm_ms": llm_ms,
            "post_result": post_res,
        }

    # ---- 4. Treasure Card Selection (Direct Pick + Speak Reason) ----

    def pick_treasure_card(self, world: Dict[str, Any]) -> Dict[str, Any]:
        """Pick the best treasure card immediately (including rare/event chests) and explain why."""
        cs = world.get("card_select") if isinstance(world.get("card_select"), dict) else {}
        candidates = [c for c in (cs.get("candidates") or []) if isinstance(c, dict)]
        seq = int(cs.get("seq", 0) or 0)
        if not candidates:
            return {"ok": False, "error": "no_candidates"}

        valid_indices = [int(c.get("index", i)) for i, c in enumerate(candidates)]
        compact_cands: List[Dict[str, Any]] = []
        for i, c in enumerate(candidates):
            skills_brief = []
            for sk in list(c.get("skills") or [])[:3]:
                if isinstance(sk, dict):
                    skills_brief.append(
                        f"{sk.get('name', '')}({sk.get('cost_ap', 0)}AP:{str(sk.get('desc') or '')[:24]})"
                    )
            compact_cands.append(
                {
                    "index": int(c.get("index", i)),
                    "name": str(c.get("name") or f"卡牌{i + 1}"),
                    "type": str(c.get("card_type") or ""),
                    "rare": str(c.get("rare_type") or "Normal"),
                    "state": str(c.get("get_state") or ""),
                    "star": int(c.get("star", 0) or 0),
                    "hp": int(c.get("hp", 0) or 0),
                    "atk": int(c.get("atk", 0) or 0),
                    "element": str(c.get("element") or ""),
                    "on_get_event": str(c.get("on_get_event") or ""),
                    "skills": skills_brief,
                }
            )

        party_brief = [
            f"{p.get('name', '')}(ATK{p.get('atk', 0)}/★{p.get('star', 0)})"
            for p in list(cs.get("party_cards") or [])[:8]
            if isinstance(p, dict)
        ]
        ctx = {
            "remaining_picks": int(cs.get("remaining_picks", 1) or 1),
            "total_picks": int(cs.get("total_picks", 1) or 1),
            "is_rare_or_event": bool(cs.get("is_rare_or_event_chest", False)),
            "party_cards": party_brief,
            "candidates": compact_cands,
        }
        messages = [
            {"role": "system", "content": _CARD_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))},
        ]

        llm_ms = 0
        pick_idx: Optional[int] = None
        say = ""
        try:
            parsed, llm_ms = self.llm.chat_json(
                messages,
                model=self.llm.fast_model,
                max_tokens=150,
            )
            if parsed.get("pick_index") is not None:
                cand_idx = int(parsed["pick_index"])
                if cand_idx in valid_indices:
                    pick_idx = cand_idx
            say = str(parsed.get("say") or "").strip()
        except Exception:
            pass

        used_fallback = False
        if pick_idx is None:
            pick_idx = _fallback_pick_card_index(candidates)
            used_fallback = True

        chosen = next((c for c in compact_cands if c["index"] == pick_idx), compact_cands[0])
        if not say:
            if chosen["on_get_event"]:
                say = f"拿{chosen['name']}，能触发{chosen['on_get_event']}事件太赚了！"
            else:
                say = f"直接拿{chosen['name']}，面板和技能对当前阵容最实用！"

        res = self.service.advance_world(
            action="pick_card",
            seq=seq,
            pick_index=pick_idx,
            say=say,
            wait_for_speech="finished",
            fast_forward_max_tiles=15,
        )
        if self.autonomous:
            self.journal.record_decision("pick_card", chosen["name"], chosen["on_get_event"] or chosen["rare"])
            self._save_journal_if_bound()
        world_after = res.get("world") if isinstance(res.get("world"), dict) else {}
        tag = "兜底选卡" if used_fallback else "宝箱选卡"
        self._log(
            tag,
            llm_ms=llm_ms,
            decision=f"pick_index={pick_idx}({chosen['name']})",
            say=say,
            status=f"ok={res.get('ok')} -> {world_after.get('phase', '-')}",
        )
        self._drain_world_feedback(res)
        return {
            "ok": bool(res.get("ok")),
            "pick_index": pick_idx,
            "chosen": chosen,
            "say": say,
            "used_fallback": used_fallback,
            "llm_ms": llm_ms,
            "result": res,
        }

    # ---- 5. Pre-battle, Linear Map & Post-battle Review ----

    def _start_pre_battle(self, world: Dict[str, Any]) -> Dict[str, Any]:
        bi = world.get("battle_info") if isinstance(world.get("battle_info"), dict) else {}
        seq = int(bi.get("seq", 0) or 0)
        enemy_name = str(bi.get("enemy_name") or "敌人")
        is_boss = bool(bi.get("is_boss", False))
        weak = str(bi.get("weak_point") or "").strip()
        party_hp = int(bi.get("party_hp", 0) or 0)
        party_max_hp = max(1, int(bi.get("party_max_hp", 1) or 1))

        self._active_battle = {
            "enemy_name": enemy_name,
            "is_boss": is_boss,
            "start_hp": party_hp,
            "min_hp": party_hp,
            "last_hp": party_hp,
            "max_hp": party_max_hp,
            "turns": 1,
        }

        weak_hint = f"，弱点是{weak}" if weak else ""
        if is_boss:
            say = f"前方BOSS{enemy_name}{weak_hint}，打起精神准备开战！"
        else:
            say = f"遇到{enemy_name}{weak_hint}，直接开打拿下！"

        res = self.service.advance_world(
            action="start_battle",
            seq=seq,
            say=say,
            wait_for_speech="finished",
            wait_seconds=6.0,
        )
        world_after = res.get("world") if isinstance(res.get("world"), dict) else {}
        self._log(
            "战前开打",
            llm_ms=0,
            decision=f"start_battle seq={seq} ({enemy_name})",
            say=say,
            status=f"ok={res.get('ok')} -> {world_after.get('phase', '-')}",
        )
        self._drain_world_feedback(res)
        return res

    def _advance_linear_map(self, world: Dict[str, Any]) -> Dict[str, Any]:
        ms = world.get("map") if isinstance(world.get("map"), dict) else {}
        quest_name = str(ms.get("quest_name") or "")
        want_skip_summary = (
            True
            if self._legacy_companion_defaults
            else self.policy.story_advance in ("skip_read_only", "auto_all")
        )
        res = self.service.advance_world(
            action="fast_forward",
            auto_result=True,
            auto_skip_summary=want_skip_summary,
            fast_forward_max_tiles=15,
            wait_for_speech="none",
        )
        cnt = int(res.get("fast_forward_count", 0) or 0)
        stop_reason = str(res.get("fast_forward_stop_reason") or "-")
        world_after = res.get("world") if isinstance(res.get("world"), dict) else {}
        self._log(
            "直线推图",
            llm_ms=0,
            decision=f"fast_forward {cnt}格 ({quest_name})",
            say="-",
            status=f"停在 {world_after.get('phase', '-')} ({stop_reason})",
        )
        self._drain_world_feedback(res)
        return res

    def _maybe_post_battle_review(self, world: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Post a single concise review ONLY on BOSS victory or >25% HP loss."""
        tracker = self._active_battle
        self._active_battle = None
        if not tracker:
            return None

        # Refresh final HP from map/battle_info if available, else use tracked last_hp
        end_hp = int(tracker.get("last_hp", 0))
        max_hp = max(1, int(tracker.get("max_hp", 1)))
        if isinstance(world.get("map"), dict) and world["map"].get("party_max_hp"):
            end_hp = int(world["map"].get("party_hp", end_hp))
            max_hp = max(max_hp, int(world["map"].get("party_max_hp", max_hp)))
        elif isinstance(world.get("battle_info"), dict) and world["battle_info"].get("party_max_hp"):
            end_hp = int(world["battle_info"].get("party_hp", end_hp))
            max_hp = max(max_hp, int(world["battle_info"].get("party_max_hp", max_hp)))

        start_hp = int(tracker.get("start_hp", end_hp))
        min_hp = min(int(tracker.get("min_hp", end_hp)), end_hp)
        loss_ratio = max(0.0, (start_hp - min_hp) / max(1, max_hp))
        is_boss = bool(tracker.get("is_boss", False))
        br = world.get("battle_result") if isinstance(world.get("battle_result"), dict) else {}
        if br.get("is_boss"):
            is_boss = True

        if not is_boss and loss_ratio <= 0.25:
            return None

        enemy_name = str(br.get("enemy_name") or tracker.get("enemy_name") or "强敌")
        ctx = {
            "enemy_name": enemy_name,
            "is_boss": is_boss,
            "turns": int(tracker.get("turns", 1)),
            "hp_loss_pct": int(round(loss_ratio * 100)),
            "remaining_hp": end_hp,
            "max_hp": max_hp,
            "overkill_pct": int(br.get("overkill_pct", 0) or 0),
        }
        messages = [
            {"role": "system", "content": _REVIEW_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))},
        ]

        llm_ms = 0
        say = ""
        try:
            parsed, llm_ms = self.llm.chat_json(
                messages,
                model=self.llm.fast_model,
                max_tokens=100,
            )
            say = str(parsed.get("say") or "").strip()
        except Exception:
            pass

        if not say:
            if is_boss:
                say = f"漂亮，{enemy_name}拿下啦，接下来注意稳住血线！"
            else:
                say = f"刚才打{enemy_name}掉了{ctx['hp_loss_pct']}%血，后面记得留点恢复或减伤。"

        res = self.service.post_hud_message(
            text=say,
            kind="review",
            title="战后复盘",
            wait_for_speech="none",
        )
        if self.autonomous:
            if ctx["hp_loss_pct"] > 25:
                self.journal.record_lesson(f"打{enemy_name}掉血{ctx['hp_loss_pct']}%，注意留恢复/减伤")
            if is_boss:
                self.journal.record_decision("boss_victory", enemy_name, f"T{ctx['turns']}拿下")
            self._save_journal_if_bound()
        self._log(
            "战后复盘",
            llm_ms=llm_ms,
            decision=f"boss={is_boss} loss={ctx['hp_loss_pct']}%",
            say=say,
            status="已播报",
        )
        return res

    # ---- 6. Main Loop Step & Forever Runner ----

    def step_once(self) -> Dict[str, Any]:
        """Execute one reactive tick of the companion runner."""
        # 1. Always drain user inbox first for immediate chat / pause / save / fork confirmation
        poll_res = self.service.poll_hud_messages(wait_seconds=0.0, mark_read=True)
        msgs = list(poll_res.get("messages") or [])
        had_resume_or_start = False
        for msg in msgs:
            out = self.handle_user_message(msg)
            if out.get("intent") in ("start", "resume"):
                had_resume_or_start = True
            if self.stopped:
                return {"action": "stopped"}
            if out.get("intent") in (
                "fork_choice",
                "save_confirm",
                "save_confirm_reprompt",
                "save_confirm_rejected",
                "dialog_confirm",
                "dialog_confirm_cancelled",
                "request_save",
                "request_load",
            ):
                return {"action": str(out["intent"]), "detail": out}

        self._sync_auto_skip_unread_once()

        if poll_res.get("paused") and not had_resume_or_start:
            self.paused = True

        if self.stopped:
            return {"action": "stopped"}

        if self.paused:
            return {"action": "paused"}

        if not self.running:
            return {"action": "idle_waiting"}

        # If waiting on player confirmation for save/load/title, never bypass or advance
        if self.pending_save_confirm is not None and self.pending_save_confirm.get("mode") in ("save", "load"):
            return {"action": "waiting_save_confirm", "detail": {"waiting": True}}

        # 2. Observe current game world
        world = self.service.observe_world(compact=True, wait_seconds=0.0, consume_inbox=True)
        if isinstance(world.get("save_slots"), dict):
            self._last_save_slots = dict(world["save_slots"])
            cur_turn = int(world["save_slots"].get("current_turn", 0) or 0)
            if self.autonomous and cur_turn > 0 and cur_turn != self.journal.current_turn:
                self.journal.update_progress(turn=cur_turn)

        inline_msgs = list(world.get("user_messages") or [])
        if inline_msgs:
            for msg in inline_msgs:
                out = self.handle_user_message(msg)
                if self.stopped:
                    return {"action": "stopped"}
                if out.get("intent") in (
                    "fork_choice",
                    "save_confirm",
                    "save_confirm_reprompt",
                    "save_confirm_rejected",
                    "dialog_confirm",
                    "dialog_confirm_cancelled",
                    "request_save",
                    "request_load",
                ):
                    return {"action": str(out["intent"]), "detail": out}
            if self.paused or not self.running:
                return {"action": "paused" if self.paused else "idle_waiting"}

        if world.get("hud_paused"):
            self.paused = True
            return {"action": "paused"}

        if not world.get("ok"):
            self._log(
                "观测异常",
                llm_ms=0,
                decision="-",
                say="-",
                status=str(world.get("error") or "observe_failed"),
            )
            return {"action": "error", "error": world.get("error")}

        phase = str(world.get("phase") or "idle")
        self._last_world_phase = phase

        # Clear stale pending_fork / title confirm / dialog confirm if player navigated away
        if self.pending_fork is not None and phase != "quest_map_fork":
            self.pending_fork = None
        if self.pending_dialog_confirm is not None and phase != "dialog_choice":
            self.pending_dialog_confirm = None
        if self._dismissed_dialog_seq is not None and phase != "dialog_choice":
            self._dismissed_dialog_seq = None
        if (
            self.pending_save_confirm is not None
            and self.pending_save_confirm.get("mode") == "title"
            and phase != "title"
        ):
            self.pending_save_confirm = None

        # Post-battle review hook when exiting battle into a settled non-animating phase
        finished_boss_name: Optional[str] = None
        if self._active_battle is not None and phase not in ("battle", "animating"):
            if bool(self._active_battle.get("is_boss")):
                finished_boss_name = str(self._active_battle.get("enemy_name") or "BOSS")
            self._maybe_post_battle_review(world)

        # Offer save confirmation or auto-save to dedicated slot after defeating a BOSS
        sl_policy = self._effective_save_load_policy()
        if (
            self.policy.prompt_save_after_boss
            and sl_policy != "disabled"
            and finished_boss_name
            and self.pending_save_confirm is None
            and isinstance(world.get("save_slots"), dict)
            and world["save_slots"].get("can_save") is True
        ):
            prompt_key = (int(world["save_slots"].get("current_turn", 0) or 0), finished_boss_name)
            if prompt_key != self._last_save_prompt_key:
                self._last_save_prompt_key = prompt_key
                if sl_policy == "auto_dedicated_slot":
                    detail = self._auto_save_dedicated_slot(world=world, reason=f"刚拿下{finished_boss_name}")
                    return {"action": "auto_save", "detail": detail}
                detail = self.request_save_confirmation(world=world, reason=f"刚拿下{finished_boss_name}")
                return {"action": "request_save", "detail": detail}

        strict_battle_only = (
            self.policy.mode == "battle_only"
            and not self._legacy_companion_defaults
            and not self.policy.allow_map_explore
            and not self.policy.allow_growth_and_camp
        )

        if phase == "battle":
            self._last_logged_idle_phase = ""
            detail = self.plan_battle_turn(
                world.get("state") or {},
                supports_turn_plan=world.get("supports_turn_plan"),
            )
            return {"action": "battle_turn", "detail": detail}

        if phase == "dialog_choice":
            self._last_logged_idle_phase = ""
            if self.policy.story_choices != "manual":
                detail = self.handle_dialog_choice(world)
                return {"action": "dialog_choice", "detail": detail}
            return {"action": "dialog_choice", "detail": {"waiting": True}}

        if phase == "cp_select":
            self._last_logged_idle_phase = ""
            if self.policy.allow_growth_and_camp:
                detail = self.handle_cp_select(world)
                return {"action": "cp_select", "detail": detail}
            return {"action": "cp_select", "detail": {"waiting": True}}

        if phase == "title":
            self._last_logged_idle_phase = ""
            if sl_policy != "disabled":
                detail = self.handle_title_screen(world)
                return {"action": "title", "detail": detail}
            return {"action": "title", "detail": {"waiting": True}}

        if phase == "food_ticket":
            self._last_logged_idle_phase = ""
            if self.policy.allow_growth_and_camp:
                detail = self.handle_food_ticket(world)
                return {"action": "food_ticket", "detail": detail}
            return {"action": "food_ticket", "detail": {"waiting": True}}

        if phase == "strategy_select":
            self._last_logged_idle_phase = ""
            if self.policy.allow_strategy_select:
                detail = self.handle_strategy_select(world)
                return {"action": "strategy_select", "detail": detail}
            return {"action": "strategy_select", "detail": {"waiting": True}}

        if phase == "map_explore":
            self._last_logged_idle_phase = ""
            if self.policy.allow_map_explore:
                detail = self.handle_map_explore(world)
                return {"action": "map_explore", "detail": detail}
            return {"action": "map_explore", "detail": {"waiting": True}}

        if phase == "quest_map_fork":
            self._last_logged_idle_phase = ""
            fork_policy = self.policy.map_fork_policy
            if fork_policy == "auto":
                detail = self.choose_autonomous_map_fork(world)
                return {"action": "map_fork", "detail": detail}
            if fork_policy == "confirm":
                detail = self.advise_map_fork(world)
                return {"action": "map_fork", "detail": detail}
            return {"action": "map_fork", "detail": {"waiting": True}}

        if phase == "card_select":
            self._last_logged_idle_phase = ""
            if self._legacy_companion_defaults or self.policy.allow_growth_and_camp:
                detail = self.pick_treasure_card(world)
                return {"action": "pick_card", "detail": detail}
            return {"action": "card_select", "detail": {"waiting": True}}

        if phase == "quest_map":
            self._last_logged_idle_phase = ""
            if self.policy.allow_map_explore:
                detail = self._advance_linear_map(world)
                return {"action": "fast_forward", "detail": detail}
            return {"action": "quest_map", "detail": {"waiting": True}}

        if phase == "battle_info":
            self._last_logged_idle_phase = ""
            if strict_battle_only:
                return {"action": "battle_info", "detail": {"waiting": True}}
            detail = self._start_pre_battle(world)
            return {"action": "start_battle", "detail": detail}

        if phase == "battle_result":
            self._last_logged_idle_phase = ""
            if strict_battle_only:
                return {"action": "battle_result", "detail": {"waiting": True}}
            detail = self.service.advance_world(
                action="set_auto_result",
                auto_result=True,
                wait_seconds=0.5,
                wait_for_speech="none",
            )
            return {"action": "battle_result", "detail": detail}

        if phase != self._last_logged_idle_phase:
            self._last_logged_idle_phase = phase
            self._log("等待画面", llm_ms=0, decision="-", say="-", status=f"phase={phase}")
        return {"action": phase}

    def run_forever(self, *, max_ticks: Optional[int] = None) -> int:
        """Run the resident companion loop until stopped by user or KeyboardInterrupt."""
        ticks = 0
        try:
            while not self.stopped:
                res = self.step_once()
                ticks += 1
                if max_ticks is not None and ticks >= max_ticks:
                    break
                if self.stopped:
                    break
                act = res.get("action")
                detail = res.get("detail") if isinstance(res.get("detail"), dict) else {}
                if (
                    act
                    in (
                        "idle_waiting",
                        "paused",
                        "idle",
                        "animating",
                        "error",
                        "waiting_save_confirm",
                        "save_confirm_reprompt",
                        "save_confirm_rejected",
                    )
                    or detail.get("ok") is False
                    or (
                        act
                        in (
                            "map_fork",
                            "title",
                            "request_save",
                            "request_load",
                            "dialog_choice",
                            "cp_select",
                            "strategy_select",
                            "food_ticket",
                            "map_explore",
                            "quest_map",
                            "card_select",
                            "battle_info",
                            "battle_result",
                        )
                        and detail.get("waiting")
                    )
                ):
                    self._sleep_fn(self.poll_interval)
        except KeyboardInterrupt:
            self._log("手动中断", llm_ms=0, decision="KeyboardInterrupt", say="-", status="优雅退出")
        return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


class _ExplicitBoolFlagAction(argparse.Action):
    """Store a boolean flag while recording whether the user explicitly passed it on CLI."""

    def __init__(self, option_strings: List[str], dest: str, const: bool, default: Any = None, help: Optional[str] = None) -> None:
        super().__init__(option_strings=option_strings, dest=dest, nargs=0, const=const, default=default, help=help)

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: Optional[str] = None,
    ) -> None:
        setattr(namespace, self.dest, bool(self.const))
        setattr(namespace, f"_{self.dest}_explicit", True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m core.companion_runner",
        description="AutoRPG-Agent low-latency local companion runner.",
    )
    parser.add_argument(
        "--adapter",
        default="rance10",
        choices=("rance10", "mock_rpg", "bridge", "rpgmaker", "dcss"),
        help="Target game adapter (default: rance10).",
    )
    parser.add_argument(
        "--game-dir",
        default=None,
        help="Game installation directory (e.g. Rance 10 folder).",
    )
    parser.add_argument(
        "--bridge-dir",
        default="./bridge_io",
        help="Bridge directory when --game-dir is not set.",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml).",
    )
    parser.add_argument(
        "--start-idle",
        action="store_true",
        help="Announce arrival and stay idle until the player says start/go.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=0.25,
        help="Loop polling interval in seconds (default: 0.25).",
    )
    parser.add_argument(
        "--greeting",
        default="",
        help="Optional custom startup greeting.",
    )
    parser.add_argument(
        "--autonomous",
        action="store_true",
        help="Enable autonomous campaign mode (alias for --mode autonomous).",
    )
    parser.add_argument(
        "--mode",
        choices=("battle_only", "autonomous"),
        default=None,
        help="Automation mode preset: battle_only (combat only) or autonomous (full exploration/campaign).",
    )
    parser.add_argument(
        "--story-advance",
        dest="story_advance",
        choices=("manual", "skip_read_only", "auto_all"),
        default=None,
        help="Fine-grained story text advance policy (overrides mode preset).",
    )
    parser.add_argument(
        "--story-choices",
        dest="story_choices",
        choices=("manual", "confirm", "auto"),
        default=None,
        help="Fine-grained story/dialog choice policy (overrides mode preset).",
    )
    parser.add_argument(
        "--save-policy",
        dest="save_policy",
        choices=("disabled", "confirm", "auto_dedicated_slot"),
        default=None,
        help="Fine-grained save/load & title policy (overrides mode preset).",
    )
    parser.add_argument(
        "--journal-dir",
        default=str(DEFAULT_JOURNAL_DIR),
        help="Directory for per-slot campaign journals (default: memory/campaigns).",
    )
    parser.add_argument(
        "--auto-skip-unread",
        dest="auto_skip_unread",
        action="store_true",
        default=None,
        help="Enable auto-skip unread story text (default: enabled in --autonomous mode).",
    )
    parser.add_argument(
        "--no-auto-skip-unread",
        dest="auto_skip_unread",
        action="store_false",
        help="Explicitly disable auto-skip unread story text.",
    )
    parser.add_argument(
        "--auto-save-prompt",
        dest="auto_save_prompt",
        action=_ExplicitBoolFlagAction,
        const=True,
        default=True,
        help="Explicitly enable new-turn save confirmation prompts (overrides config.yaml).",
    )
    parser.add_argument(
        "--no-auto-save-prompt",
        dest="auto_save_prompt",
        action=_ExplicitBoolFlagAction,
        const=False,
        help="Explicitly disable new-turn save confirmation prompts (overrides config.yaml).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg_path = Path(args.config)
    cfg = load_config(cfg_path) if cfg_path.exists() else AppConfig()

    llm = FastLLMClient(cfg.llm)
    if not llm.is_configured():
        print(
            "[ERROR] LLM API key is not configured. Check config.yaml or the configured api_key_env.",
            file=sys.stderr,
            flush=True,
        )
        return 2

    service = BattleSessionService(config=cfg, allow_world_actions=True)
    attach_res = service.attach_game(
        adapter=args.adapter,
        game_dir=args.game_dir,
        bridge_dir=args.bridge_dir,
    )
    if not attach_res.get("ok"):
        print(f"[ERROR] Failed to attach game: {attach_res.get('error')}", file=sys.stderr, flush=True)
        llm.close()
        return 1

    auto_cfg = cfg.automation.model_copy()
    has_explicit_cli_policy = any(
        val is not None
        for val in (args.mode, args.story_advance, args.story_choices, args.save_policy)
    )
    if args.mode is not None:
        auto_cfg.mode = args.mode
    elif args.autonomous:
        auto_cfg.mode = "autonomous"
    if args.story_advance is not None:
        auto_cfg.story_advance = args.story_advance
    if args.story_choices is not None:
        auto_cfg.story_choices = args.story_choices
    if args.save_policy is not None:
        auto_cfg.save_load_policy = args.save_policy

    explicit_policy: Optional[ResolvedAutomationPolicy] = None
    if has_explicit_cli_policy or args.autonomous or (
        "automation" in cfg.model_fields_set or bool(cfg.automation.model_fields_set)
    ):
        explicit_policy = auto_cfg.resolve_effective()

    explicit_auto_save_prompt: Optional[bool] = (
        bool(args.auto_save_prompt) if getattr(args, "_auto_save_prompt_explicit", False) else None
    )

    runner = CompanionRunner(
        service=service,
        llm=llm,
        config=cfg,
        start_idle=bool(args.start_idle),
        poll_interval=args.poll_interval,
        autonomous=True if args.autonomous else None,
        journal_dir=args.journal_dir,
        auto_skip_unread=args.auto_skip_unread,
        auto_save_prompt=explicit_auto_save_prompt,
        automation_policy=explicit_policy,
    )
    try:
        runner._log(
            "引擎就绪",
            llm_ms=0,
            decision=f"adapter={args.adapter} fast={llm.fast_model} smart={llm.smart_model}",
            say="-",
            status=(
                f"host={llm._host} start_idle={bool(args.start_idle)} "
                f"mode={runner.policy.mode} story={runner.policy.story_advance}/{runner.policy.story_choices} "
                f"explore={runner.policy.allow_map_explore} save={runner._effective_save_load_policy()}"
            ),
        )
        runner.announce_startup(custom_greeting=args.greeting)
        return runner.run_forever()
    finally:
        llm.close()
        service.detach_game()


if __name__ == "__main__":
    raise SystemExit(main())
