"""Voice I/O engine for the AutoRPG Desktop Pet: Fish Audio TTS (+ edge-tts fallback) & local SenseVoiceSmall STT.

- TTS:
  - Primary: Fish Audio REST API (`POST https://api.fish.audio/v1/tts`) using `reference_id`
    (default: `d43a973ef6784a8183959c0d115feb7f`, 元气少女音) over a persistent HTTPS Keep-Alive pool.
  - Fallback: `edge-tts` (`zh-CN-XiaoyiNeural`) when no Fish Audio API key is configured
    or if Fish Audio is temporarily unreachable.
  - Sentence-chunked streaming synthesis with an ordered short queue (no AI self-interruption;
    only explicit user barge-in / mute / close interrupts playback).
- STT:
  - Local offline `sherpa-onnx` SenseVoiceSmall (int8 ONNX, ~0.2s on CPU, zero PyTorch).
  - Automatic one-time model download into `.cache/stt/` on first use.
  - Punctuation/noise filtering, RPG/Rance 10 homophone normalization, and spoken fork/recommendation matching.
"""

from __future__ import annotations

import asyncio
import http.client
import inspect
import json
import os
import re
import socket
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from core.config import VoiceConfig

SENSEVOICE_MODEL_NAME = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
SENSEVOICE_BASE_URLS = (
    f"https://huggingface.co/csukuangfj/{SENSEVOICE_MODEL_NAME}/resolve/main",
    f"https://hf-mirror.com/csukuangfj/{SENSEVOICE_MODEL_NAME}/resolve/main",
    f"https://modelscope.cn/models/csukuangfj/{SENSEVOICE_MODEL_NAME}/resolve/master",
)

_DECOR_RE = re.compile(r"[✦★☆◆◇●■▲▼❓💬🎤🔊🔇※\*`#>\[\]]+")
_URL_RE = re.compile(r"https?://\S+")
_SPACE_RE = re.compile(r"\s+")
_PUNCT_ONLY_RE = re.compile(
    r"[\s。，、！？!?,.;:：；…·~～\-—–_\"'“”‘’()（）\[\]【】「」『』《》<>\/\\|@#\$%\^&\*\+=`]+"
)
_STRONG_SPLIT_RE = re.compile(r"([^。！？!?；;]+[。！？!?；;]*)")
_WEAK_SPLIT_RE = re.compile(r"([^，,、]+[，,、]*)")

_RECOMMENDED_PHRASES: Tuple[str, ...] = (
    "听你的",
    "按你推荐",
    "按你说的",
    "就推荐",
    "选推荐",
    "走推荐",
    "推荐的",
    "都听你的",
)
_EXACT_CONFIRM_TOKENS = frozenset(
    {
        "好",
        "好的",
        "好啊",
        "好呀",
        "好哒",
        "好吧",
        "好嘞",
        "行",
        "行啊",
        "行吧",
        "可以",
        "可以的",
        "可以啊",
        "可以吧",
        "同意",
        "确认",
        "没问题",
        "就这个",
        "就它",
        "就选这个",
        "就选它",
        "走吧",
        "嗯",
        "嗯嗯",
        "嗯好",
        "嗯好的",
        "ok",
        "yes",
    }
)
_CONFIRM_TAIL_PARTICLES = "吧啊呀哒的咯啦嘛喔哦"
_CLAUSE_SPLIT_RE = re.compile(r"[\s。，、！？!?,.;:：；…·~～\-—]+")
_CLAUSE_NEGATION_TOKENS: Tuple[str, ...] = (
    "不要",
    "别",
    "不",
    "算了",
    "拒绝",
    "排除",
    "非",
)
_CONFIRM_BLOCK_TOKENS: Tuple[str, ...] = (
    "不",
    "别",
    "没",
    "吗",
    "呢",
    "？",
    "?",
    "先",
    "等",
    "改",
    "算了",
    "中",
    "另外",
    "换",
    "左",
    "右",
    "1",
    "2",
    "3",
    "一",
    "二",
    "三",
)
_RECONNECTABLE_HTTP_ERRORS = (
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
    http.client.CannotSendRequest,
    http.client.ResponseNotReady,
    ConnectionResetError,
    BrokenPipeError,
    ConnectionAbortedError,
)

_RPG_HOMOPHONES: Tuple[Tuple[str, str], ...] = (
    ("蓝试实", "兰斯10"),
    ("兰斯实", "兰斯10"),
    ("开退", "开推"),
    ("兰丝", "兰斯"),
    ("蓝斯", "兰斯"),
    ("西露", "希露"),
    ("熙露", "希露"),
    ("西路", "希露"),
    ("希路", "希露"),
    ("米拉库路", "米拉库露"),
    ("米拉库鲁", "米拉库露"),
    ("米拉苦露", "米拉库露"),
    ("佳奈美", "加奈美"),
    ("加耐美", "加奈美"),
    ("荷尔曼", "赫尔曼"),
    ("贺尔曼", "赫尔曼"),
    ("穷追猛达", "穷追猛打"),
    ("穷追猛搭", "穷追猛打"),
    ("火之使", "火之矢"),
    ("火之石", "火之矢"),
    ("突击零", "突击－零－"),
    ("埃皮", "AP"),
)


def clean_text_for_speech(text: str, max_chars: int = 90) -> str:
    """Distill HUD commentary/alert text into a concise, natural spoken utterance."""
    if not text:
        return ""
    s = _URL_RE.sub("", text)
    s = _DECOR_RE.sub("", s)
    s = s.replace("\r", " ").replace("\n", "，")
    s = _SPACE_RE.sub(" ", s).strip(" ，。、:：-")
    if not s:
        return ""
    if len(s) <= max_chars:
        return s
    # Trim cleanly at the nearest sentence boundary if available
    cut = s[:max_chars]
    for sep in ("。", "！", "？", "!", "?", "；", "，"):
        idx = cut.rfind(sep)
        if idx >= max_chars // 2:
            return cut[: idx + 1]
    return cut + "。"


def split_speech_sentences(
    text: str,
    first_max_chars: int = 24,
    max_chars: int = 90,
) -> List[str]:
    """Split cleaned speech text into 1-3 short chunks with a fast first sentence (<= first_max_chars)."""
    cleaned = clean_text_for_speech(text, max_chars=max_chars)
    if not cleaned:
        return []
    first_cap = max(8, int(first_max_chars))
    if len(cleaned) <= first_cap:
        return [cleaned]

    strong_parts = [p.strip() for p in _STRONG_SPLIT_RE.findall(cleaned) if p and p.strip()]
    if not strong_parts:
        return [cleaned]

    first_seg = strong_parts[0]
    rest_parts = strong_parts[1:]

    if len(first_seg) <= first_cap:
        first_chunk = first_seg
    else:
        weak_parts = [p.strip() for p in _WEAK_SPLIT_RE.findall(first_seg) if p and p.strip()]
        if len(weak_parts) >= 2 and len(weak_parts[0]) <= first_cap:
            acc = weak_parts[0]
            consumed = 1
            # Keep first chunk short for fast time-to-first-audio; only merge if very tiny (< 6 chars)
            while consumed < len(weak_parts) and len(acc) < 6 and len(acc) + len(weak_parts[consumed]) <= first_cap:
                acc += weak_parts[consumed]
                consumed += 1
            first_chunk = acc
            leftover = "".join(weak_parts[consumed:]).strip()
            if leftover:
                rest_parts = [leftover, *rest_parts]
        else:
            # Try splitting on whitespace within [6, first_cap], otherwise hard cut at first_cap
            cut_pos = first_seg.rfind(" ", 6, first_cap + 1)
            if cut_pos >= 6:
                first_chunk = first_seg[:cut_pos].strip()
                leftover = first_seg[cut_pos:].strip()
            else:
                first_chunk = first_seg[:first_cap].strip()
                leftover = first_seg[first_cap:].strip()
            if leftover:
                rest_parts = [leftover, *rest_parts]

    chunks: List[str] = [first_chunk] if first_chunk else []
    rest_parts = [p for p in rest_parts if p]
    if not rest_parts:
        return chunks

    rest_joined = "".join(rest_parts)
    if len(rest_parts) == 1:
        if len(rest_joined) <= max(36, first_cap + 12):
            chunks.append(rest_joined)
        else:
            weak_rest = [p.strip() for p in _WEAK_SPLIT_RE.findall(rest_joined) if p and p.strip()]
            if len(weak_rest) >= 2:
                half = len(rest_joined) // 2
                c2, c3 = "", ""
                for idx, wp in enumerate(weak_rest):
                    if not c2 or (len(c2) < half and idx < len(weak_rest) - 1):
                        c2 += wp
                    else:
                        c3 += wp
                if c2:
                    chunks.append(c2)
                if c3:
                    chunks.append(c3)
            else:
                chunks.append(rest_joined)
        return chunks[:3]

    if len(rest_joined) <= 32:
        chunks.append(rest_joined)
        return chunks[:3]

    # Pack remaining segments into 2 balanced chunks so total chunks <= 3
    half = len(rest_joined) // 2
    chunk2 = ""
    chunk3 = ""
    for idx, seg in enumerate(rest_parts):
        if not chunk2 or (len(chunk2) < half and idx < len(rest_parts) - 1):
            chunk2 += seg
        else:
            chunk3 += seg
    if chunk2:
        chunks.append(chunk2)
    if chunk3:
        chunks.append(chunk3)
    return chunks[:3]


def is_meaningful_transcript(text: str) -> bool:
    """Return True if transcript contains non-whitespace, non-punctuation semantic content."""
    if not text:
        return False
    stripped = _PUNCT_ONLY_RE.sub("", str(text))
    return bool(stripped)


def normalize_rpg_transcript(text: str) -> str:
    """Apply lightweight Chinese homophone cleanup for common Rance 10 / RPG terms."""
    out = (text or "").strip()
    for wrong, right in _RPG_HOMOPHONES:
        if wrong in out:
            out = out.replace(wrong, right)
    return out


def _clause_is_negated(clause: str) -> bool:
    return any(tok in clause for tok in _CLAUSE_NEGATION_TOKENS)


def match_spoken_fork_choice(
    text: str,
    fork_options: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Match a spoken route/card choice, explicit recommendation pick, or natural confirmation."""
    if not text or not fork_options:
        return None
    s = text.strip().lower()
    clauses = [c for c in _CLAUSE_SPLIT_RE.split(s) if c]
    if not clauses:
        return None

    non_negated_clauses = [c for c in clauses if not _clause_is_negated(c)]

    # 1. Explicit recommendation phrases ("听你的" / "按你推荐" / "推荐的" ...)
    #    Ignore negated or interrogative clauses (e.g. "不听你的，走左边" falls through to step 2 for "走左边").
    for clause in non_negated_clauses:
        if any(q in clause for q in ("吗", "呢")):
            continue
        if any(phrase in clause for phrase in _RECOMMENDED_PHRASES):
            for opt in fork_options:
                if opt.get("recommended") is True:
                    return opt
            return fork_options[0]

    # 2. Explicit option index / direction choices on non-negated clauses ("走左边", "选2", "第二个" ...)
    idx_patterns: List[Tuple[int, Tuple[str, ...]]] = [
        (0, ("选1", "走1", "第一", "选一", "走一", "1号", "一号", "左边", "左路", "第一个")),
        (1, ("选2", "走2", "第二", "选二", "走二", "2号", "二号", "右边", "右路", "第二个")),
        (2, ("选3", "走3", "第三", "选三", "走三", "3号", "三号", "第三个")),
    ]
    for clause in non_negated_clauses:
        for idx, pats in idx_patterns:
            if idx < len(fork_options) and any(p in clause for p in pats):
                return fork_options[idx]
        if clause in ("1", "一"):
            return fork_options[0]
        if clause in ("2", "二") and len(fork_options) >= 2:
            return fork_options[1]
        if clause in ("3", "三") and len(fork_options) >= 3:
            return fork_options[2]

    # 3. Natural confirm-before-act replies ("好的", "好", "行", "可以", "同意", "确认", "没问题", "就这个", "走吧")
    #    Strict whole-utterance exact confirmation only when an option is explicitly marked `recommended=True`,
    #    and never when questions, hesitations, negations, or alternative directives are present.
    recommended_opt = next((opt for opt in fork_options if opt.get("recommended") is True), None)
    if recommended_opt is not None and 1 <= len(clauses) <= 2:
        s_without_meiwenti = s.replace("没问题", "")
        if not any(tok in s_without_meiwenti for tok in _CONFIRM_BLOCK_TOKENS):
            all_confirm = True
            for clause in clauses:
                norm_c = clause if clause in _EXACT_CONFIRM_TOKENS else clause.rstrip(_CONFIRM_TAIL_PARTICLES)
                if norm_c not in _EXACT_CONFIRM_TOKENS:
                    all_confirm = False
                    break
            if all_confirm:
                return recommended_opt

    # 4. Substring match against option label keywords (non-negated clauses only)
    for clause in non_negated_clauses:
        if len(clause) < 2:
            continue
        for opt in fork_options:
            lbl = str(opt.get("label") or "").strip().lower()
            if lbl and clause in lbl:
                return opt
    return None


def _has_proxy_env(scheme: str) -> bool:
    scheme_l = (scheme or "").lower()
    candidates = ["ALL_PROXY", "all_proxy"]
    if scheme_l == "https":
        candidates.extend(["HTTPS_PROXY", "https_proxy"])
    elif scheme_l == "http":
        candidates.extend(["HTTP_PROXY", "http_proxy"])
    return any(bool(os.environ.get(name, "").strip()) for name in candidates)


class _FishKeepAlivePool:
    """Thread-safe persistent HTTP/HTTPS keep-alive connection pool for Fish Audio TTS."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._conns: Dict[Tuple[str, str, int], http.client.HTTPConnection] = {}

    def _get_or_create(self, scheme: str, host: str, port: int, timeout: float) -> http.client.HTTPConnection:
        key = (scheme, host, port)
        conn = self._conns.get(key)
        if conn is not None:
            conn.timeout = timeout
            return conn
        if scheme == "https":
            conn = http.client.HTTPSConnection(host, port=port, timeout=timeout)
        else:
            conn = http.client.HTTPConnection(host, port=port, timeout=timeout)
        self._conns[key] = conn
        return conn

    def _evict(self, key: Tuple[str, str, int]) -> None:
        conn = self._conns.pop(key, None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def post(
        self,
        url: str,
        payload: bytes,
        *,
        headers: Dict[str, str],
        timeout: float = 8.0,
    ) -> bytes:
        parsed = urllib.parse.urlparse(url)
        scheme = (parsed.scheme or "https").lower()
        host = parsed.hostname or ""
        port = parsed.port or (443 if scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        key = (scheme, host, port)

        req_headers = dict(headers)
        req_headers["Connection"] = "keep-alive"
        req_headers["Content-Length"] = str(len(payload))

        with self._lock:
            last_err: Optional[Exception] = None
            for attempt in range(2):
                conn = self._get_or_create(scheme, host, port, timeout)
                try:
                    conn.request("POST", path, body=payload, headers=req_headers)
                    resp = conn.getresponse()
                    body = resp.read()
                    status = int(resp.status)
                    reason = str(resp.reason or "")
                    if resp.will_close or status >= 400:
                        self._evict(key)
                    if status != 200:
                        raise RuntimeError(f"Fish Audio HTTP {status}: {reason}")
                    return body
                except (TimeoutError, socket.timeout):
                    # Do not retry timeouts; evict and fail fast so fallback triggers promptly
                    self._evict(key)
                    raise
                except _RECONNECTABLE_HTTP_ERRORS as err:
                    self._evict(key)
                    last_err = err
                    if attempt == 0:
                        continue
                    raise
                except (http.client.HTTPException, OSError):
                    self._evict(key)
                    raise
            assert last_err is not None
            raise last_err

    def close_all(self) -> None:
        with self._lock:
            for key in list(self._conns.keys()):
                self._evict(key)


_FISH_KEEPALIVE_POOL = _FishKeepAlivePool()


def synthesize_fish_audio(
    text: str,
    *,
    api_key: str,
    reference_id: str,
    model: str = "s1",
    base_url: str = "https://api.fish.audio/v1/tts",
    timeout: float = 8.0,
) -> bytes:
    """Call Fish Audio REST API v1 `/v1/tts` via persistent HTTPS keep-alive (with proxy fallback)."""
    payload = json.dumps(
        {
            "text": text,
            "reference_id": reference_id,
            "format": "mp3",
            "latency": "balanced",
        },
        ensure_ascii=False,
    ).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "model": model,
        "User-Agent": "AutoRPG-Agent/1.0",
        "Connection": "keep-alive",
    }
    parsed = urllib.parse.urlparse(base_url)
    if (
        parsed.scheme in ("http", "https")
        and parsed.hostname
        and not _has_proxy_env(parsed.scheme)
    ):
        return _FISH_KEEPALIVE_POOL.post(base_url, payload, headers=headers, timeout=timeout)

    req = urllib.request.Request(
        base_url,
        data=payload,
        method="POST",
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def synthesize_edge_tts(text: str, *, voice: str = "zh-CN-XiaoyiNeural") -> bytes:
    """Synthesize speech via free Microsoft Edge Neural TTS and return MP3 bytes."""
    import edge_tts

    async def _run() -> bytes:
        comm = edge_tts.Communicate(text, voice=voice)
        chunks: List[bytes] = []
        async for chunk in comm.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                chunks.append(chunk["data"])
        return b"".join(chunks)

    return asyncio.run(_run())


@dataclass
class _SpeechJob:
    msg_id: int
    kind: str
    chunks: List[str]
    generation: int


def _invoke_audio_ready_compat(
    callback: Callable[..., None],
    audio_path: Path,
    backend: str,
    msg_id: int,
    is_last_chunk: bool,
) -> None:
    """Invoke `on_audio_ready` supporting both new 4-arg and legacy 2-arg/3-arg callbacks."""
    try:
        sig = inspect.signature(callback)
        params = list(sig.parameters.values())
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        pos_count = sum(
            1
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
    except (TypeError, ValueError):
        has_varargs = False
        pos_count = 4

    if has_varargs or pos_count >= 4:
        callback(audio_path, backend, msg_id, is_last_chunk)
    elif pos_count == 3:
        callback(audio_path, backend, msg_id)
    else:
        callback(audio_path, backend)


class VoiceSynthesizer:
    """Background sentence-pipelined TTS synthesizer with ordered short queue & automatic fallback."""

    MAX_QUEUED_JOBS = 3
    HARD_MAX_QUEUED_JOBS = 8

    def __init__(
        self,
        config: Optional[VoiceConfig] = None,
        on_audio_ready: Optional[Callable[..., None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
        on_msg_skipped: Optional[Callable[[int, str], None]] = None,
    ) -> None:
        self.config = config or VoiceConfig()
        self.on_audio_ready = on_audio_ready
        self.on_status = on_status
        self.on_msg_skipped = on_msg_skipped

        self._cache_dir = Path(tempfile.gettempdir()) / "autorpg_voice_tts"
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._queue: deque[_SpeechJob] = deque()
        self._generation: int = 0
        self._stopped = False
        self._counter = 0
        self._worker = threading.Thread(target=self._loop, name="autorpg-tts", daemon=True)
        self._worker.start()

    @property
    def active_provider_label(self) -> str:
        prov = self.config.tts_provider
        has_fish = bool(self.config.resolve_fish_api_key())
        if prov == "fish_audio" or (prov == "auto" and has_fish):
            return "Fish Audio (元气少女音)"
        return f"Edge TTS ({self.config.edge_tts_voice})"

    def speak(self, text: str, msg_id: int = 0, *, kind: str = "commentary") -> bool:
        """Enqueue a new spoken line into the ordered short queue without interrupting active AI speech."""
        if not self.config.enabled:
            return False
        first_max = int(getattr(self.config, "tts_first_sentence_max_chars", 24) or 24)
        chunks = split_speech_sentences(
            text,
            first_max_chars=first_max,
            max_chars=self.config.tts_max_chars,
        )
        if not chunks:
            return False

        dropped_ids: List[int] = []
        with self._lock:
            # Prevent unbounded backlog: if > MAX_QUEUED_JOBS, drop oldest unsynthesized status item first
            while len(self._queue) >= self.MAX_QUEUED_JOBS:
                dropped_idx: Optional[int] = None
                for i, existing in enumerate(self._queue):
                    if existing.kind == "status":
                        dropped_idx = i
                        break
                if dropped_idx is not None:
                    q_list = list(self._queue)
                    removed = q_list.pop(dropped_idx)
                    self._queue = deque(q_list)
                    if removed.msg_id > 0:
                        dropped_ids.append(removed.msg_id)
                elif len(self._queue) >= self.HARD_MAX_QUEUED_JOBS:
                    removed = self._queue.popleft()
                    if removed.msg_id > 0:
                        dropped_ids.append(removed.msg_id)
                else:
                    break

            self._queue.append(
                _SpeechJob(
                    msg_id=int(msg_id),
                    kind=str(kind or "commentary"),
                    chunks=chunks,
                    generation=self._generation,
                )
            )
            self._event.set()

        if callable(self.on_msg_skipped):
            for did in dropped_ids:
                self.on_msg_skipped(did, "queue_overflow")
        return True

    def interrupt(self) -> None:
        """Clear pending synthesis queue and invalidate in-flight audio (user barge-in / mute / close)."""
        with self._lock:
            self._generation += 1
            self._queue.clear()

    def cancel_pending(self) -> None:
        """Backward-compatible alias for `interrupt()`."""
        self.interrupt()

    def close(self) -> None:
        self._stopped = True
        self.interrupt()
        self._event.set()
        _FISH_KEEPALIVE_POOL.close_all()

    def _synthesize_bytes(self, text: str) -> Tuple[bytes, str]:
        prov = self.config.tts_provider
        fish_key = self.config.resolve_fish_api_key()
        if prov in ("fish_audio", "auto") and fish_key:
            try:
                audio = synthesize_fish_audio(
                    text,
                    api_key=fish_key,
                    reference_id=self.config.fish_audio_reference_id,
                    model=self.config.fish_audio_model,
                    base_url=self.config.fish_audio_base_url,
                )
                if audio:
                    return audio, "fish_audio"
            except Exception as err:
                if prov == "fish_audio":
                    raise
                if callable(self.on_status):
                    self.on_status(f"Fish Audio 暂不可用，已回退 Edge TTS ({err})")

        audio = synthesize_edge_tts(text, voice=self.config.edge_tts_voice)
        return audio, "edge_tts"

    def _loop(self) -> None:
        while not self._stopped:
            self._event.wait(timeout=0.5)
            self._event.clear()
            while not self._stopped:
                with self._lock:
                    job = self._queue.popleft() if self._queue else None
                if job is None:
                    break

                emitted_last = False
                for idx, chunk in enumerate(job.chunks):
                    with self._lock:
                        if job.generation != self._generation or self._stopped:
                            emitted_last = True
                            break
                    is_last = idx == len(job.chunks) - 1
                    try:
                        audio_bytes, backend = self._synthesize_bytes(chunk)
                        if not audio_bytes:
                            continue
                        with self._lock:
                            if job.generation != self._generation or self._stopped:
                                emitted_last = True
                                break
                            self._counter += 1
                            out_path = self._cache_dir / f"tts_{os.getpid()}_{self._counter % 48}.mp3"
                        out_path.write_bytes(audio_bytes)
                        if callable(self.on_audio_ready):
                            _invoke_audio_ready_compat(
                                self.on_audio_ready,
                                out_path,
                                backend,
                                job.msg_id,
                                is_last,
                            )
                        if is_last:
                            emitted_last = True
                    except Exception as err:
                        if callable(self.on_status):
                            self.on_status(f"语音合成失败: {err}")
                if not emitted_last and job.msg_id > 0 and callable(self.on_msg_skipped):
                    self.on_msg_skipped(job.msg_id, "synthesis_failed")


class SenseVoiceSTT:
    """Offline local Chinese/Multilingual STT using sherpa-onnx SenseVoiceSmall (int8 ONNX)."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        language: str = "zh",
        num_threads: int = 4,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.language = language
        self.num_threads = num_threads
        self.on_status = on_status
        self._lock = threading.Lock()
        self._recognizer: Any = None

    def _find_model_files(self) -> Optional[Tuple[Path, Path]]:
        if not self.model_dir.exists():
            return None
        tokens = self.model_dir / "tokens.txt"
        if not tokens.exists():
            return None
        for cand in ("model.int8.onnx", "model.onnx"):
            m = self.model_dir / cand
            if m.exists() and m.stat().st_size > 1_000_000:
                return m, tokens
        return None

    def is_model_ready(self) -> bool:
        return self._find_model_files() is not None

    def ensure_model_downloaded(self) -> Tuple[Path, Path]:
        found = self._find_model_files()
        if found is not None:
            return found

        self.model_dir.mkdir(parents=True, exist_ok=True)
        last_err: Optional[Exception] = None
        for base_url in SENSEVOICE_BASE_URLS:
            try:
                if callable(self.on_status):
                    self.on_status("首次语音识别：正在下载 SenseVoiceSmall 中文模型 (int8)…")
                for fname in ("tokens.txt", "model.int8.onnx"):
                    dst = self.model_dir / fname
                    if dst.exists() and dst.stat().st_size > (10_000 if fname == "tokens.txt" else 1_000_000):
                        continue
                    req = urllib.request.Request(f"{base_url}/{fname}", headers={"User-Agent": "AutoRPG-Agent/1.0"})
                    with urllib.request.urlopen(req, timeout=45) as resp:
                        tmp = dst.with_suffix(dst.suffix + ".part")
                        with open(tmp, "wb") as fh:
                            while True:
                                buf = resp.read(262144)
                                if not buf:
                                    break
                                fh.write(buf)
                        os.replace(tmp, dst)
                found = self._find_model_files()
                if found is not None:
                    if callable(self.on_status):
                        self.on_status("SenseVoiceSmall 本地中文语音模型就绪！")
                    return found
            except Exception as err:
                last_err = err
                continue
        raise RuntimeError(f"Failed to download SenseVoiceSmall model: {last_err}")

    def _ensure_loaded(self) -> Any:
        with self._lock:
            if self._recognizer is not None:
                return self._recognizer
            model_path, tokens_path = self.ensure_model_downloaded()
            import sherpa_onnx

            self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model_path),
                tokens=str(tokens_path),
                language=self.language,
                use_itn=True,
                num_threads=self.num_threads,
                provider="cpu",
            )
            return self._recognizer

    def transcribe_pcm16(self, pcm16_bytes: bytes, sample_rate: int = 16000) -> str:
        """Transcribe 16-bit signed mono PCM audio bytes into normalized Chinese text."""
        if not pcm16_bytes or len(pcm16_bytes) < 3200:  # < 0.1s at 16kHz mono
            return ""
        samples = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        rec = self._ensure_loaded()
        stream = rec.create_stream()
        stream.accept_waveform(sample_rate, samples)
        rec.decode_stream(stream)
        raw_text = str(getattr(stream.result, "text", "") or "").strip()
        return normalize_rpg_transcript(raw_text)
