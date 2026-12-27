"""Configuration schema and YAML/environment loader."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field


class LLMConfig(BaseModel):
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    api_key: str = ""
    timeout_seconds: float = 30.0
    temperature: float = 0.2
    fast_model: str = "gpt-4o-mini"
    smart_model: str = "gpt-4o"
    enable_vision: bool = True
    compact_prompt: bool = True
    enable_commentary: bool = True
    commentary_prompt: str = (
        "在 reasoning 中用简短自然的中文口语同步说明本步判断与当下局势感受（控制在 1-2 句内）。"
    )

    def resolve_api_key(self) -> str:
        """Resolve API key from explicit config or configured environment variable."""
        if self.api_key and not self.api_key.startswith("${"):
            return self.api_key.strip()
        if self.api_key_env:
            return os.environ.get(self.api_key_env, "").strip()
        return ""


class RoutingConfig(BaseModel):
    strategy: Literal["auto", "heuristic", "fast_llm", "smart_llm"] = "auto"
    use_fast_llm_for_normal: bool = True


class EngineConfig(BaseModel):
    poll_interval_seconds: float = Field(default=0.2, ge=0.0)
    action_delay_seconds: float = Field(default=0.3, ge=0.0)
    max_retries: int = Field(default=2, ge=0, le=5)
    max_recent_events: int = Field(default=12, ge=0, le=100)
    enable_turn_plan: bool = True
    max_plan_steps: int = Field(default=6, ge=1, le=12)
    max_stalled_steps: int = Field(default=3, ge=1, le=20)
    max_session_tokens: Optional[int] = Field(default=None, ge=100)
    max_session_cost_usd: Optional[float] = Field(default=1.0, gt=0.0)
    enable_post_battle_review: bool = False
    # Smart review filtering: when True, skip LLM review for easy low-loss trash mob fights
    review_only_notable_battles: bool = False
    review_min_hp_loss_ratio: float = Field(default=0.25, ge=0.0, le=1.0)
    review_min_turns: int = Field(default=3, ge=1, le=20)
    # Post-battle card selection: False = read-only advisor in HUD (default); True = auto-click selected card
    enable_auto_pick_card: bool = False
    # Quest map linear auto-advance: False = off (default); True = auto-click single-path routes, ALWAYS stop on forks
    enable_auto_map_advance: bool = False
    # Party bonus & formation management: False = read-only recommendation in HUD (default); True = auto-apply changes
    enable_auto_party: bool = False
    # Opt-in auto-skip for already-seen story summary screens (`SceneSummary`); strictly OFF by default
    enable_auto_skip_summary: bool = False
    # Persistent cross-battle Reflexion tactical memory (learns from battle reviews & overkill/treasure feedback)
    enable_tactical_memory: bool = True
    tactical_memory_dir: str = "memory"
    max_global_lessons: int = Field(default=8, ge=1, le=20)
    max_enemy_lessons: int = Field(default=3, ge=1, le=10)


class RuntimeConfig(BaseModel):
    hotkey: str = "f8"
    default_adapter: str = "mock_rpg"
    enable_overlay: bool = False
    overlay_alpha: float = Field(default=0.86, ge=0.35, le=1.0)
    enable_console: bool = False
    console_port: int = Field(default=8780, ge=1, le=65535)


class KnowledgeConfig(BaseModel):
    enabled: bool = True
    enable_online_wiki: bool = False
    online_lookup_boss_only: bool = True
    wiki_timeout_seconds: float = Field(default=3.0, ge=0.5, le=15.0)
    cache_dir: str = ".cache/codex"


class VoiceConfig(BaseModel):
    enabled: bool = True
    tts_provider: Literal["auto", "fish_audio", "edge_tts"] = "auto"
    fish_audio_api_key: Optional[str] = None
    fish_audio_api_key_env: str = "FISH_API_KEY"
    fish_audio_reference_id: str = "d43a973ef6784a8183959c0d115feb7f"
    fish_audio_model: str = "s1"
    fish_audio_base_url: str = "https://api.fish.audio/v1/tts"
    edge_tts_voice: str = "zh-CN-XiaoyiNeural"
    tts_volume: float = Field(default=0.85, ge=0.0, le=1.0)
    tts_max_chars: int = Field(default=90, ge=15, le=300)
    tts_first_sentence_max_chars: int = Field(default=24, ge=8, le=60)
    stt_enabled: bool = True
    ptt_hotkey: str = "right ctrl"
    stt_model_dir: str = ".cache/stt/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
    stt_language: str = "zh"

    def resolve_fish_api_key(self, *, check_registry: bool = True) -> Optional[str]:
        if self.fish_audio_api_key and self.fish_audio_api_key.strip():
            return self.fish_audio_api_key.strip()
        env_names = list(dict.fromkeys([self.fish_audio_api_key_env, "FISH_API_KEY", "FISH_AUDIO_API_KEY"]))
        for name in env_names:
            val = os.environ.get(name, "").strip()
            if val:
                return val
        if check_registry and os.name == "nt":
            try:
                import winreg

                for root, subkey in (
                    (winreg.HKEY_CURRENT_USER, r"Environment"),
                    (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
                ):
                    try:
                        with winreg.OpenKey(root, subkey) as k:
                            for name in env_names:
                                try:
                                    val, _ = winreg.QueryValueEx(k, name)
                                    sval = str(val).strip()
                                    if sval:
                                        return sval
                                except FileNotFoundError:
                                    continue
                    except OSError:
                        continue
            except Exception:
                pass
        return None


class AutomationConfig(BaseModel):
    """Cross-engine automation mode and fine-grained story/exploration/save switches."""

    mode: Literal["battle_only", "autonomous"] = "battle_only"
    story_advance: Optional[Literal["manual", "skip_read_only", "auto_all"]] = None
    story_choices: Optional[Literal["manual", "confirm", "auto"]] = None
    allow_map_explore: Optional[bool] = None
    map_fork_policy: Optional[Literal["manual", "confirm", "auto"]] = None
    allow_strategy_select: Optional[bool] = None
    allow_growth_and_camp: Optional[bool] = None
    allow_party_management: Optional[bool] = None
    save_load_policy: Optional[Literal["disabled", "confirm", "auto_dedicated_slot"]] = None
    dedicated_save_slot: Optional[int] = None
    prompt_save_on_turn_change: bool = True
    prompt_save_after_boss: bool = True

    def resolve_effective(self) -> "ResolvedAutomationPolicy":
        """Resolve mode presets and apply explicit non-None fine-grained overrides."""
        if self.mode == "autonomous":
            d_story_advance: Literal["manual", "skip_read_only", "auto_all"] = "auto_all"
            d_story_choices: Literal["manual", "confirm", "auto"] = "auto"
            d_allow_map_explore = True
            d_map_fork_policy: Literal["manual", "confirm", "auto"] = "auto"
            d_allow_strategy_select = True
            d_allow_growth_and_camp = True
            d_allow_party_management = True
            d_save_load_policy: Literal["disabled", "confirm", "auto_dedicated_slot"] = "confirm"
        else:
            d_story_advance = "manual"
            d_story_choices = "manual"
            d_allow_map_explore = False
            d_map_fork_policy = "manual"
            d_allow_strategy_select = False
            d_allow_growth_and_camp = False
            d_allow_party_management = False
            d_save_load_policy = "disabled"

        save_policy = (
            self.save_load_policy if self.save_load_policy is not None else d_save_load_policy
        )
        ded_slot = self.dedicated_save_slot
        if save_policy == "auto_dedicated_slot" and not _is_valid_save_slot(ded_slot):
            save_policy = "confirm"

        return ResolvedAutomationPolicy(
            mode=self.mode,
            story_advance=self.story_advance if self.story_advance is not None else d_story_advance,
            story_choices=self.story_choices if self.story_choices is not None else d_story_choices,
            allow_map_explore=(
                self.allow_map_explore if self.allow_map_explore is not None else d_allow_map_explore
            ),
            map_fork_policy=(
                self.map_fork_policy if self.map_fork_policy is not None else d_map_fork_policy
            ),
            allow_strategy_select=(
                self.allow_strategy_select
                if self.allow_strategy_select is not None
                else d_allow_strategy_select
            ),
            allow_growth_and_camp=(
                self.allow_growth_and_camp
                if self.allow_growth_and_camp is not None
                else d_allow_growth_and_camp
            ),
            allow_party_management=(
                self.allow_party_management
                if self.allow_party_management is not None
                else d_allow_party_management
            ),
            save_load_policy=save_policy,
            dedicated_save_slot=ded_slot,
            prompt_save_on_turn_change=bool(self.prompt_save_on_turn_change),
            prompt_save_after_boss=bool(self.prompt_save_after_boss),
        )


def _is_valid_save_slot(slot: Optional[int]) -> bool:
    return slot is not None and not isinstance(slot, bool) and isinstance(slot, int) and 0 <= slot < 999


class ResolvedAutomationPolicy(BaseModel):
    """Fully resolved, concrete automation policy with no None preset fields."""

    mode: Literal["battle_only", "autonomous"] = "battle_only"
    story_advance: Literal["manual", "skip_read_only", "auto_all"] = "manual"
    story_choices: Literal["manual", "confirm", "auto"] = "manual"
    allow_map_explore: bool = False
    map_fork_policy: Literal["manual", "confirm", "auto"] = "manual"
    allow_strategy_select: bool = False
    allow_growth_and_camp: bool = False
    allow_party_management: bool = False
    save_load_policy: Literal["disabled", "confirm", "auto_dedicated_slot"] = "disabled"
    dedicated_save_slot: Optional[int] = None
    prompt_save_on_turn_change: bool = True
    prompt_save_after_boss: bool = True

    def effective_save_load_policy(self) -> Literal["disabled", "confirm", "auto_dedicated_slot"]:
        """Return safe runtime save/load policy, downgrading invalid dedicated slot to confirm."""
        if self.save_load_policy == "auto_dedicated_slot" and not _is_valid_save_slot(
            self.dedicated_save_slot
        ):
            return "confirm"
        return self.save_load_policy


class AppConfig(BaseModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    engine: EngineConfig = Field(default_factory=EngineConfig)
    knowledge: KnowledgeConfig = Field(default_factory=KnowledgeConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    automation: AutomationConfig = Field(default_factory=AutomationConfig)


def load_config(path: Optional[str | Path] = None) -> AppConfig:
    """Load AppConfig from a YAML file, falling back to defaults if absent."""
    if path is None:
        default_path = Path("config.yaml")
        if not default_path.exists():
            return AppConfig()
        path = default_path

    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {cfg_path}")

    return AppConfig.model_validate(raw)
