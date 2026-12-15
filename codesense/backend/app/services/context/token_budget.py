"""
Adaptive TokenBudgetManager with per-model context window profiles and surplus redistribution.

Allocates token budgets across:
- `system`, `guardrails`, `ltm`, `stm_summary`, `stm_turns`, `graph_context`,
  `retrieved_chunks`, and `output_reserve`.
Any unused tokens from non-chunk sections are redistributed into `retrieved_chunks`,
while guaranteeing the sum of all budgets never exceeds the model's `context_window`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional


class TokenCounter:
    """Pluggable token estimator: uses `tiktoken` if installed, else deterministic char/4 heuristic."""

    def __init__(self, encoding_name: str = "cl100k_base", *, use_tiktoken: bool = True):
        self._encoder = None
        if use_tiktoken:
            try:
                import tiktoken  # type: ignore

                self._encoder = tiktoken.get_encoding(encoding_name)
            except Exception:
                self._encoder = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._encoder is not None:
            return len(self._encoder.encode(text))
        return max(1, math.ceil(len(text) / 4.0))


@dataclass(frozen=True)
class ModelProfile:
    name: str
    context_window: int
    output_reserve: int


DEFAULT_MODEL_PROFILES: Dict[str, ModelProfile] = {
    "gemini-3-flash-preview": ModelProfile("gemini-3-flash-preview", context_window=65536, output_reserve=4096),
    "gemini-2.5-flash": ModelProfile("gemini-2.5-flash", context_window=65536, output_reserve=4096),
    "gemini": ModelProfile("gemini", context_window=65536, output_reserve=4096),
    "llama-3.3-70b-versatile": ModelProfile("llama-3.3-70b-versatile", context_window=32768, output_reserve=2048),
    "gpt-4o-mini": ModelProfile("gpt-4o-mini", context_window=65536, output_reserve=2048),
    "claude-3-5-sonnet": ModelProfile("claude-3-5-sonnet", context_window=65536, output_reserve=4096),
    "claude": ModelProfile("claude", context_window=65536, output_reserve=4096),
    "ollama": ModelProfile("ollama", context_window=8192, output_reserve=1024),
    "offline": ModelProfile("offline", context_window=8192, output_reserve=1024),
}

# Proportional caps for non-output sections (sum = 1.0 of input budget)
SECTION_SHARES: Dict[str, float] = {
    "system": 0.08,
    "guardrails": 0.04,
    "ltm": 0.05,
    "stm_summary": 0.06,
    "stm_turns": 0.12,
    "graph_context": 0.12,
    "retrieved_chunks": 0.53,
}


@dataclass
class TokenBudgetAllocation:
    model_name: str
    context_window: int
    output_reserve: int
    system: int
    guardrails: int
    ltm: int
    stm_summary: int
    stm_turns: int
    graph_context: int
    retrieved_chunks: int
    redistributed_surplus: int = 0
    details: Dict[str, int] = field(default_factory=dict)

    @property
    def total_allocated(self) -> int:
        return (
            self.output_reserve
            + self.system
            + self.guardrails
            + self.ltm
            + self.stm_summary
            + self.stm_turns
            + self.graph_context
            + self.retrieved_chunks
        )

    def as_dict(self) -> Dict[str, int]:
        return {
            "context_window": self.context_window,
            "output_reserve": self.output_reserve,
            "system": self.system,
            "guardrails": self.guardrails,
            "ltm": self.ltm,
            "stm_summary": self.stm_summary,
            "stm_turns": self.stm_turns,
            "graph_context": self.graph_context,
            "retrieved_chunks": self.retrieved_chunks,
            "redistributed_surplus": self.redistributed_surplus,
            "total_allocated": self.total_allocated,
        }


class TokenBudgetManager:
    """Computes token budgets per prompt section for any configured LLM model profile."""

    def __init__(
        self,
        counter: Optional[TokenCounter] = None,
        profiles: Optional[Dict[str, ModelProfile]] = None,
    ):
        self.counter = counter or TokenCounter()
        self.profiles = dict(DEFAULT_MODEL_PROFILES)
        if profiles:
            self.profiles.update(profiles)

    def get_profile(self, model_name: str) -> ModelProfile:
        key = (model_name or "offline").strip().lower()
        for name, profile in self.profiles.items():
            if name.lower() == key:
                return profile
        if "gemini" in key:
            return self.profiles["gemini-2.5-flash"]
        if "claude" in key:
            return self.profiles["claude-3-5-sonnet"]
        if "gpt-4" in key:
            return self.profiles["gpt-4o-mini"]
        if "llama" in key:
            return self.profiles["llama-3.3-70b-versatile"]
        if "ollama" in key or "qwen" in key:
            return self.profiles["ollama"]
        return self.profiles["offline"]

    def count_tokens(self, text: str) -> int:
        return self.counter.count(text)

    def allocate(
        self,
        model_name: str,
        *,
        actual_usage: Optional[Dict[str, int]] = None,
        context_window_override: Optional[int] = None,
    ) -> TokenBudgetAllocation:
        """
        Compute section budgets.
        If `actual_usage` provides token counts for fixed sections (`system`, `guardrails`, `ltm`,
        `stm_summary`, `stm_turns`, `graph_context`), any unused tokens below their nominal caps
        are redistributed directly to `retrieved_chunks`.
        """
        profile = self.get_profile(model_name)
        window = max(256, context_window_override or profile.context_window)
        output_reserve = min(profile.output_reserve, max(64, window // 4))
        input_budget = window - output_reserve

        nominal: Dict[str, int] = {
            sec: int(input_budget * share) for sec, share in SECTION_SHARES.items()
        }
        # Give any integer rounding remainder to retrieved_chunks
        rounding_remainder = input_budget - sum(nominal.values())
        nominal["retrieved_chunks"] += rounding_remainder

        usage = actual_usage or {}
        surplus = 0
        final_caps = dict(nominal)
        for sec in ("system", "guardrails", "ltm", "stm_summary", "stm_turns", "graph_context"):
            if sec in usage:
                used = max(0, min(int(usage[sec]), nominal[sec]))
                surplus += nominal[sec] - used
                final_caps[sec] = used

        final_caps["retrieved_chunks"] += surplus

        # Final invariant safety clamp: total_allocated <= window
        overflow = (output_reserve + sum(final_caps.values())) - window
        if overflow > 0:
            final_caps["retrieved_chunks"] = max(0, final_caps["retrieved_chunks"] - overflow)

        return TokenBudgetAllocation(
            model_name=profile.name,
            context_window=window,
            output_reserve=output_reserve,
            system=final_caps["system"],
            guardrails=final_caps["guardrails"],
            ltm=final_caps["ltm"],
            stm_summary=final_caps["stm_summary"],
            stm_turns=final_caps["stm_turns"],
            graph_context=final_caps["graph_context"],
            retrieved_chunks=final_caps["retrieved_chunks"],
            redistributed_surplus=surplus,
            details=final_caps,
        )
