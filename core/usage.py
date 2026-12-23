"""Token usage tracking, cost estimation, and session budget enforcement."""

from __future__ import annotations

from typing import Dict, Optional

from pydantic import BaseModel, Field


class TokenUsage(BaseModel):
    """Token counts for a single LLM call (exact from API usage or estimated)."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False

    def model_post_init(self, __context: object) -> None:
        if self.total_tokens == 0 and (self.prompt_tokens or self.completion_tokens):
            self.total_tokens = self.prompt_tokens + self.completion_tokens


class ModelPricing(BaseModel):
    """Per-1M-token USD rates for approximate live session cost estimation."""

    input_per_1m: float
    output_per_1m: float
    cached_input_per_1m: Optional[float] = None


# Approximate public API pricing (USD per 1M tokens) for live user visibility.
# Users can override via config.yaml or custom pricing dict.
DEFAULT_MODEL_PRICING: Dict[str, ModelPricing] = {
    "gemini-2.5-flash": ModelPricing(input_per_1m=0.30, output_per_1m=2.50, cached_input_per_1m=0.075),
    "gemini-2.5-flash-lite": ModelPricing(input_per_1m=0.10, output_per_1m=0.40, cached_input_per_1m=0.025),
    "gemini-2.5-pro": ModelPricing(input_per_1m=1.25, output_per_1m=10.00, cached_input_per_1m=0.31),
    "deepseek-chat": ModelPricing(input_per_1m=0.27, output_per_1m=1.10, cached_input_per_1m=0.07),
    "deepseek-reasoner": ModelPricing(input_per_1m=0.55, output_per_1m=2.19, cached_input_per_1m=0.14),
    "gpt-4o-mini": ModelPricing(input_per_1m=0.15, output_per_1m=0.60, cached_input_per_1m=0.075),
    "gpt-4o": ModelPricing(input_per_1m=2.50, output_per_1m=10.00, cached_input_per_1m=1.25),
}

FALLBACK_PRICING = ModelPricing(input_per_1m=0.50, output_per_1m=2.00, cached_input_per_1m=0.125)


def estimate_tokens(text: str) -> int:
    """Blended ASCII/CJK token estimator used when a backend omits usage metadata."""
    if not text:
        return 0
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    non_ascii_chars = len(text) - ascii_chars
    return max(1, int(round(ascii_chars / 3.8 + non_ascii_chars / 1.4)))


class UsageTracker:
    """Tracks cumulative LLM calls, token usage, estimated cost, and budget limits."""

    def __init__(self, pricing_overrides: Optional[Dict[str, ModelPricing]] = None) -> None:
        self._pricing: Dict[str, ModelPricing] = dict(DEFAULT_MODEL_PRICING)
        if pricing_overrides:
            self._pricing.update(pricing_overrides)

        self.llm_calls: int = 0
        self.plan_steps_reused: int = 0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.cached_tokens: int = 0
        self.total_tokens: int = 0
        self.estimated_cost_usd: float = 0.0
        self.calls_by_model: Dict[str, int] = {}

    def resolve_pricing(self, model: str) -> ModelPricing:
        lower = model.strip().lower()
        if lower in self._pricing:
            return self._pricing[lower]
        # Prefix/substring match for versioned model names (e.g. "gpt-4o-mini-2024-07-18")
        for key in sorted(self._pricing.keys(), key=len, reverse=True):
            if key in lower:
                return self._pricing[key]
        return FALLBACK_PRICING

    def calculate_cost(self, model: str, usage: TokenUsage) -> float:
        pricing = self.resolve_pricing(model)
        cached = min(usage.cached_tokens, usage.prompt_tokens)
        uncached_prompt = max(0, usage.prompt_tokens - cached)
        cached_rate = (
            pricing.cached_input_per_1m
            if pricing.cached_input_per_1m is not None
            else pricing.input_per_1m
        )
        cost = (
            (uncached_prompt / 1_000_000.0) * pricing.input_per_1m
            + (cached / 1_000_000.0) * cached_rate
            + (usage.completion_tokens / 1_000_000.0) * pricing.output_per_1m
        )
        return cost

    def record(self, model: str, usage: TokenUsage) -> float:
        cost = self.calculate_cost(model, usage)
        self.llm_calls += 1
        self.prompt_tokens += usage.prompt_tokens
        self.completion_tokens += usage.completion_tokens
        self.cached_tokens += usage.cached_tokens
        self.total_tokens += usage.total_tokens
        self.estimated_cost_usd += cost
        self.calls_by_model[model] = self.calls_by_model.get(model, 0) + 1
        return cost

    def record_plan_reuse(self) -> None:
        self.plan_steps_reused += 1

    def check_budget(
        self,
        max_cost_usd: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Optional[str]:
        """Return a human-readable halt reason if any configured budget limit is exceeded."""
        if max_tokens is not None and self.total_tokens >= max_tokens:
            return (
                f"Session token budget reached ({self.total_tokens:,} >= {max_tokens:,} tokens). "
                "Pausing to prevent runaway API spend."
            )
        if max_cost_usd is not None and self.estimated_cost_usd >= max_cost_usd:
            return (
                f"Session cost budget reached (${self.estimated_cost_usd:.4f} >= ${max_cost_usd:.4f}). "
                "Pausing to prevent runaway API spend."
            )
        return None

    def format_summary(self) -> str:
        cache_part = f", cached {self.cached_tokens:,}" if self.cached_tokens else ""
        plan_part = f" | Plan Reused: {self.plan_steps_reused}" if self.plan_steps_reused else ""
        return (
            f"LLM Calls: {self.llm_calls}{plan_part} | "
            f"Tokens: {self.total_tokens:,} (in {self.prompt_tokens:,}{cache_part} / out {self.completion_tokens:,}) | "
            f"Est. Cost: ${self.estimated_cost_usd:.4f}"
        )
