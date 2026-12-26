"""Voice I/O engine for the AutoRPG Desktop Pet: Fish Audio TTS (+ edge-tts fallback) & local SenseVoiceSmall STT.

- TTS:
  - Primary: Fish Audio REST API (`POST https://api.fish.audio/v1/tts`) using `reference_id`
    (default: `d43a973ef6784a8183959c0d115feb7f`, 元气少女音).
  - Fallback: `edge-tts` (`zh-CN-XiaoyiNeural`) when no Fish Audio API key is configured
    or if Fish Audio is temporarily unreachable.
  - Superseding latest-only queue so speech never lags behind live gameplay.
- STT:
  - Local offline `sherpa-onnx` SenseVoiceSmall (int8 ONNX, ~0.2s on CPU, zero PyTorch).
  - Automatic one-time model download into `.cache/stt/` on first use.
  - Lightweight RPG/Rance 10 homophone normalization + spoken fork-choice matching.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from core.config import VoiceConfig

SENSEVOICE_MODEL_NAME = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
SENSEVOICE_DOWNLOAD_URLS = (
    f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{SENSEVOICE_MODEL_NAME}.tar.bz2",
    f"https://hf-mirror.com/csukuangfj/{SENSEVOICE_MODEL_NAME}/resolve/main/{SENSEVOICE_MODEL_NAME}.tar.bz2",
)

_DECOR_RE = re.compile(r"[✦★☆◆◇●■▲▼❓💬🎤🔊🔇※\*`#>\[\]]+")
_URL_RE = re.compile(r"https?://\S+")
_SPACE_RE = re.compile(r"\s+")

_RPG_HOMOPHONES: Tuple[Tuple[str, str], ...] = (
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


def normalize_rpg_transcript(text: str) -> str:
    """Apply lightweight Chinese homophone cleanup for common Rance 10 / RPG terms."""
    out = (text or "").strip()
    for wrong, right in _RPG_HOMOPHONES:
        if wrong in out:
            out = out.replace(wrong, right)
    return out


def match_spoken_fork_choice(
    text: str,
    fork_options: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """If the user spoke a route choice (e.g. '走1', '选第二个', '走右边') during a fork, match it."""
    if not text or not fork_options:
        return None
    s = text.strip().lower()
    idx_patterns: List[Tuple[int, Tuple[str, ...]]] = [
        (0, ("选1", "走1", "第一", "选一", "走一", "1号", "一号", "左边", "左路", "第一个")),
        (1, ("选2", "走2", "第二", "选二", "走二", "2号", "二号", "右边", "右路", "第二个")),
        (2, ("选3", "走3", "第三", "选三", "走三", "3号", "三号", "第三个")),
    ]
    for idx, pats in idx_patterns:
        if idx < len(fork_options) and any(p in s for p in pats):
            return fork_options[idx]
    if s in ("1", "一"):
        return fork_options[0]
    if s in ("2", "二") and len(fork_options) >= 2:
        return fork_options[1]
    if s in ("3", "三") and len(fork_options) >= 3:
        return fork_options[2]
    # Substring match against option label keywords
    for opt in fork_options:
        lbl = str(opt.get("label") or "").strip().lower()
        if lbl and len(s) >= 2 and s in lbl:
            return opt
    return None


def synthesize_fish_audio(
    text: str,
    *,
    api_key: str,
    reference_id: str,
    model: str = "s1",
    base_url: str = "https://api.fish.audio/v1/tts",
    timeout: float = 20.0,
) -> bytes:
    """Call Fish Audio REST API v1 `/v1/tts` and return MP3 bytes."""
    payload = json.dumps(
        {
            "text": text,
            "reference_id": reference_id,
            "format": "mp3",
            "latency": "balanced",
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        base_url,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "model": model,
            "User-Agent": "AutoRPG-Agent/1.0",
        },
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


class VoiceSynthesizer:
    """Background latest-only TTS synthesizer supporting Fish Audio + automatic edge-tts fallback."""

    def __init__(
        self,
        config: Optional[VoiceConfig] = None,
        on_audio_ready: Optional[Callable[[Path, str], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = config or VoiceConfig()
        self.on_audio_ready = on_audio_ready
        self.on_status = on_status

        self._cache_dir = Path(tempfile.gettempdir()) / "autorpg_voice_tts"
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._pending_text: Optional[str] = None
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

    def speak(self, text: str) -> bool:
        """Queue a new spoken line, superseding any older unsynthesized utterance."""
        if not self.config.enabled:
            return False
        spoken = clean_text_for_speech(text, max_chars=self.config.tts_max_chars)
        if not spoken:
            return False
        with self._lock:
            self._generation += 1
            self._pending_text = spoken
            self._event.set()
        return True

    def cancel_pending(self) -> None:
        """Invalidate any in-flight or queued TTS synthesis (used on barge-in / mute)."""
        with self._lock:
            self._generation += 1
            self._pending_text = None

    def close(self) -> None:
        self._stopped = True
        self.cancel_pending()
        self._event.set()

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
                    text = self._pending_text
                    gen = self._generation
                    self._pending_text = None
                if not text:
                    break
                try:
                    audio_bytes, backend = self._synthesize_bytes(text)
                    if not audio_bytes:
                        continue
                    with self._lock:
                        if gen != self._generation or self._stopped:
                            continue
                        self._counter += 1
                        out_path = self._cache_dir / f"tts_{os.getpid()}_{self._counter % 8}.mp3"
                    out_path.write_bytes(audio_bytes)
                    if callable(self.on_audio_ready):
                        self.on_audio_ready(out_path, backend)
                except Exception as err:
                    if callable(self.on_status):
                        self.on_status(f"语音合成失败: {err}")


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

        parent = self.model_dir.parent
        parent.mkdir(parents=True, exist_ok=True)
        archive_path = parent / f"{SENSEVOICE_MODEL_NAME}.tar.bz2"

        last_err: Optional[Exception] = None
        for url in SENSEVOICE_DOWNLOAD_URLS:
            try:
                if callable(self.on_status):
                    self.on_status("首次语音识别：正在下载 SenseVoiceSmall 本地中文模型 (~155MB)…")
                req = urllib.request.Request(url, headers={"User-Agent": "AutoRPG-Agent/1.0"})
                with urllib.request.urlopen(req, timeout=180) as resp:
                    tmp_arch = archive_path.with_suffix(".part")
                    with open(tmp_arch, "wb") as fh:
                        while True:
                            buf = resp.read(262144)
                            if not buf:
                                break
                            fh.write(buf)
                    os.replace(tmp_arch, archive_path)
                if callable(self.on_status):
                    self.on_status("正在解压 SenseVoiceSmall 模型…")
                with tarfile.open(archive_path, "r:bz2") as tf:
                    tf.extractall(path=parent)
                archive_path.unlink(missing_ok=True)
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
