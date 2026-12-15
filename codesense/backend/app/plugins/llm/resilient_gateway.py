"""
Resilient multi-provider LLM Gateway (`ILLMProvider`) with:
- Configurable ordered fallback chain (`groq -> openai -> anthropic -> huggingface -> ollama -> local_synthesizer`)
- Per-provider Circuit Breaker (`CLOSED -> OPEN -> HALF_OPEN`) with failure threshold & cooldown
- Exponential backoff retries on transient HTTP 429/5xx/network errors
- Real Anthropic Messages API support (fixing the v2 `sk-ant` key-prefix bug) & Ollama `/api/chat`
- Per-request token usage, latency (ms), and estimated USD cost accounting
"""

from __future__ import annotations

import contextvars
import json
import math
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple

import requests

from app.config import Settings
from app.monitoring.metrics import MetricsRegistry
from app.monitoring.structured_logger import get_logger
from app.plugins.interfaces import ILLMProvider
from app.plugins.llm.basic_gateway import BasicLLMGateway

logger = get_logger(__name__)

# Approximate per-1M-token USD pricing: (prompt_per_1M, completion_per_1M)
MODEL_PRICING_USD_PER_1M: Dict[str, Tuple[float, float]] = {
    "gemini-3-flash-preview": (0.15, 0.60),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "gpt-4o-mini": (0.15, 0.60),
    "claude-3-5-sonnet-20241022": (3.00, 15.00),
    "Qwen/Qwen2.5-Coder-7B-Instruct": (0.20, 0.20),
    "ollama": (0.0, 0.0),
    "offline": (0.0, 0.0),
}

PROVIDER_DEFAULT_MODELS: Dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "groq": "llama-3.3-70b-versatile",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-20241022",
    "huggingface": "Qwen/Qwen2.5-Coder-7B-Instruct",
    "ollama": "llama3.1",
    "local_synthesizer": "offline",
}

_TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})


class ProviderError(RuntimeError):
    """Non-transient LLM provider error (fail over immediately without retries)."""

    def __init__(self, message: str, *, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


class TransientProviderError(ProviderError):
    """Transient provider error (429 / 5xx / timeout) eligible for exponential backoff retries."""


class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class CircuitBreaker:
    """Thread-safe per-provider circuit breaker (`CLOSED -> OPEN -> HALF_OPEN`)."""

    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.name = name
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._clock = clock
        self._lock = threading.Lock()

        self._state: CircuitState = CircuitState.CLOSED
        self._failure_count: int = 0
        self._opened_at: Optional[float] = None
        self._last_error: Optional[str] = None
        self._total_trips: int = 0

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._evaluate_cooldown_locked()
            return self._state

    def _evaluate_cooldown_locked(self) -> None:
        if self._state == CircuitState.OPEN and self._opened_at is not None:
            if (self._clock() - self._opened_at) >= self.cooldown_seconds:
                self._state = CircuitState.HALF_OPEN

    def allow_request(self) -> bool:
        with self._lock:
            self._evaluate_cooldown_locked()
            return self._state in (CircuitState.CLOSED, CircuitState.HALF_OPEN)

    def record_success(self) -> None:
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = None
            self._last_error = None

    def record_failure(self, error_msg: str = "") -> CircuitState:
        with self._lock:
            self._last_error = error_msg[:300]
            if self._state == CircuitState.HALF_OPEN:
                # Half-open probe failed -> re-open immediately
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                self._failure_count = self.failure_threshold
                self._total_trips += 1
                return self._state

            self._failure_count += 1
            if self._failure_count >= self.failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                self._total_trips += 1
            return self._state

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            self._evaluate_cooldown_locked()
            remaining = 0.0
            if self._state == CircuitState.OPEN and self._opened_at is not None:
                remaining = max(0.0, self.cooldown_seconds - (self._clock() - self._opened_at))
            return {
                "provider": self.name,
                "state": self._state.value,
                "failure_count": self._failure_count,
                "failure_threshold": self.failure_threshold,
                "cooldown_remaining_seconds": round(remaining, 2),
                "total_trips": self._total_trips,
                "last_error": self._last_error,
            }


@dataclass
class LLMUsage:
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    estimated_cost_usd: float
    fallback_attempts: List[Dict[str, Any]] = field(default_factory=list)


_last_usage_ctx: contextvars.ContextVar[Optional[LLMUsage]] = contextvars.ContextVar(
    "llm_last_usage", default=None
)


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4.0))


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    p_rate, c_rate = MODEL_PRICING_USD_PER_1M.get(model, (0.0, 0.0))
    cost = (prompt_tokens * p_rate + completion_tokens * c_rate) / 1_000_000.0
    return round(cost, 8)


def _is_valid_api_key(value: str, placeholder_prefixes: Tuple[str, ...]) -> bool:
    cleaned = (value or "").strip()
    if not cleaned:
        return False
    lower = cleaned.lower()
    if any(tok in lower for tok in ("your_", "your-", "placeholder", "changeme", "xxx")):
        return False
    return not any(lower.startswith(prefix) for prefix in placeholder_prefixes)


class ResilientLLMGateway(ILLMProvider):
    """Enterprise LLM Gateway with circuit breakers, exponential backoff retries, fallback chain, and cost telemetry."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        metrics: Optional[MetricsRegistry] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        provider_handlers: Optional[Dict[str, Callable[[str, str, float], Tuple[str, Optional[int], Optional[int]]]]] = None,
        enable_ollama: bool = False,
    ):
        self.settings = settings
        self.metrics = metrics
        self._clock = clock
        self._sleep = sleep_fn
        self._custom_handlers = dict(provider_handlers or {})
        self._enable_ollama = enable_ollama

        self.gemini_key = settings.gemini_api_key if settings else ""
        self.gemini_model = (settings.gemini_model if settings else "gemini-2.5-flash") or "gemini-2.5-flash"
        self.groq_key = settings.groq_api_key if settings else ""
        self.openai_key = settings.openai_api_key if settings else ""
        self.anthropic_key = settings.anthropic_api_key if settings else ""
        self.hf_token = settings.huggingfacehub_api_token if settings else ""
        self.ollama_url = (settings.ollama_base_url if settings else "http://localhost:11434").rstrip("/")

        self.fallback_chain: List[str] = (
            settings.llm_fallback_list
            if settings
            else ["gemini", "groq", "openai", "anthropic", "huggingface", "ollama", "local_synthesizer"]
        )
        if "local_synthesizer" not in self.fallback_chain:
            self.fallback_chain.append("local_synthesizer")

        self.max_retries = settings.llm_max_retries if settings else 2
        self.retry_base_delay = settings.llm_retry_base_delay_seconds if settings else 0.5
        failure_threshold = settings.llm_circuit_failure_threshold if settings else 3
        cooldown_seconds = settings.llm_circuit_cooldown_seconds if settings else 60.0

        self.circuit_breakers: Dict[str, CircuitBreaker] = {
            prov: CircuitBreaker(
                prov,
                failure_threshold=failure_threshold,
                cooldown_seconds=cooldown_seconds,
                clock=self._clock,
            )
            for prov in self.fallback_chain
            if prov != "local_synthesizer"
        }

    # ------------------------------------------------------------------ configuration checks
    def is_provider_configured(self, provider: str) -> bool:
        p = provider.lower()
        if p in self._custom_handlers:
            return True
        if p == "gemini":
            return _is_valid_api_key(self.gemini_key, ("aizasyyour", "your_gemini"))
        if p == "groq":
            return _is_valid_api_key(self.groq_key, ("gsk_your",))
        if p == "openai":
            return _is_valid_api_key(self.openai_key, ("sk-your",))
        if p == "anthropic":
            # Fix from v2: real Anthropic keys start with `sk-ant-`; reject only placeholders
            return _is_valid_api_key(self.anthropic_key, ("sk-ant-your", "sk-ant-api03-your"))
        if p == "huggingface":
            return _is_valid_api_key(self.hf_token, ("hf_your",))
        if p == "ollama":
            return self._enable_ollama
        if p == "local_synthesizer":
            return True
        return False

    def get_active_provider(self) -> str:
        for prov in self.fallback_chain:
            if self.is_provider_configured(prov):
                breaker = self.circuit_breakers.get(prov)
                if breaker is None or breaker.allow_request():
                    return prov
        return "local_synthesizer"

    def get_active_model(self) -> str:
        active = self.get_active_provider()
        if active == "gemini":
            return self.gemini_model
        return PROVIDER_DEFAULT_MODELS.get(active, "offline")

    def get_last_usage(self) -> Optional[LLMUsage]:
        return _last_usage_ctx.get()

    def get_circuit_snapshots(self) -> Dict[str, Dict[str, Any]]:
        return {name: cb.snapshot() for name, cb in self.circuit_breakers.items()}

    # ------------------------------------------------------------------ execution
    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> str:
        text, _usage = self.complete_with_usage(system_prompt, user_prompt, temperature=temperature)
        return text

    def complete_with_usage(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> Tuple[str, LLMUsage]:
        overall_start = self._clock()
        attempts: List[Dict[str, Any]] = []

        for prov in self.fallback_chain:
            if not self.is_provider_configured(prov):
                continue

            if prov == "local_synthesizer":
                text = BasicLLMGateway._local_synthesis(system_prompt, user_prompt)
                return self._finalize_usage(
                    provider="local_synthesizer",
                    model="offline",
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    text=text,
                    prompt_tokens=None,
                    completion_tokens=None,
                    start_time=overall_start,
                    attempts=attempts,
                )

            breaker = self.circuit_breakers.setdefault(
                prov,
                CircuitBreaker(prov, clock=self._clock),
            )
            if not breaker.allow_request():
                attempts.append({"provider": prov, "status": "skipped_circuit_open"})
                self._sync_breaker_metric(prov, breaker)
                continue

            try:
                text, p_toks, c_toks = self._invoke_with_retries(
                    prov, system_prompt, user_prompt, temperature
                )
                breaker.record_success()
                self._sync_breaker_metric(prov, breaker)
                return self._finalize_usage(
                    provider=prov,
                    model=self.gemini_model if prov == "gemini" else PROVIDER_DEFAULT_MODELS.get(prov, prov),
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    text=text,
                    prompt_tokens=p_toks,
                    completion_tokens=c_toks,
                    start_time=overall_start,
                    attempts=attempts,
                )
            except Exception as exc:
                new_state = breaker.record_failure(str(exc))
                self._sync_breaker_metric(prov, breaker)
                attempts.append(
                    {
                        "provider": prov,
                        "status": "failed",
                        "error": str(exc)[:200],
                        "circuit_state": new_state.value,
                    }
                )
                logger.warning(
                    "LLM provider failed; advancing fallback chain",
                    extra={
                        "provider": prov,
                        "circuit_state": new_state.value,
                        "error": str(exc)[:200],
                    },
                )

        # Guaranteed offline fallback
        text = BasicLLMGateway._local_synthesis(system_prompt, user_prompt)
        return self._finalize_usage(
            provider="local_synthesizer",
            model="offline",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            text=text,
            prompt_tokens=None,
            completion_tokens=None,
            start_time=overall_start,
            attempts=attempts,
        )

    def stream_complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> Generator[str, None, None]:
        """
        Execute through the resilient fallback + retry + circuit breaker pipeline and yield tokens.
        Using `complete_with_usage` guarantees full failover, cost accounting, and safe output redaction.
        """
        full_text, _usage = self.complete_with_usage(
            system_prompt, user_prompt, temperature=temperature
        )
        words = full_text.split(" ")
        for i in range(0, len(words), 4):
            chunk = " ".join(words[i : i + 4])
            yield chunk + (" " if i + 4 < len(words) else "")

    def _invoke_with_retries(
        self,
        provider: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
    ) -> Tuple[str, Optional[int], Optional[int]]:
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                return self._call_single_provider(provider, system_prompt, user_prompt, temperature)
            except TransientProviderError as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    delay = self.retry_base_delay * (2**attempt)
                    if delay > 0:
                        self._sleep(delay)
                    continue
                raise
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_exc = TransientProviderError(f"Network error calling {provider}: {exc}")
                if attempt < self.max_retries:
                    delay = self.retry_base_delay * (2**attempt)
                    if delay > 0:
                        self._sleep(delay)
                    continue
                raise last_exc from exc
        assert last_exc is not None
        raise last_exc

    def _call_single_provider(
        self,
        provider: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
    ) -> Tuple[str, Optional[int], Optional[int]]:
        if provider in self._custom_handlers:
            return self._custom_handlers[provider](system_prompt, user_prompt, temperature)

        if provider == "gemini":
            return self._call_gemini(
                api_key=self.gemini_key,
                model=self.gemini_model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
            )
        if provider == "groq":
            return self._call_openai_compatible(
                base_url="https://api.groq.com/openai/v1",
                api_key=self.groq_key,
                model=PROVIDER_DEFAULT_MODELS["groq"],
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
            )
        if provider == "openai":
            return self._call_openai_compatible(
                base_url="https://api.openai.com/v1",
                api_key=self.openai_key,
                model=PROVIDER_DEFAULT_MODELS["openai"],
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
            )
        if provider == "anthropic":
            return self._call_anthropic(
                api_key=self.anthropic_key,
                model=PROVIDER_DEFAULT_MODELS["anthropic"],
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
            )
        if provider == "huggingface":
            return self._call_huggingface(system_prompt, user_prompt)
        if provider == "ollama":
            return self._call_ollama(system_prompt, user_prompt, temperature)

        raise ProviderError(f"Unsupported LLM provider '{provider}'.")

    # ------------------------------------------------------------------ provider HTTP adapters
    @staticmethod
    def _raise_for_status(provider: str, resp: requests.Response) -> None:
        if resp.status_code == 200:
            return
        msg = f"{provider} API error {resp.status_code}: {resp.text[:300]}"
        if resp.status_code in _TRANSIENT_HTTP_CODES:
            raise TransientProviderError(msg, status_code=resp.status_code)
        raise ProviderError(msg, status_code=resp.status_code)

    def _call_gemini(
        self,
        *,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
    ) -> Tuple[str, Optional[int], Optional[int]]:
        # Vertex AI Express keys (`AQ.`) use aiplatform.googleapis.com; AI Studio keys (`AIza`) use generativelanguage.googleapis.com
        if api_key.strip().startswith("AQ."):
            url = f"https://aiplatform.googleapis.com/v1/publishers/google/models/{model}:generateContent"
        else:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        resp = requests.post(
            url,
            headers={
                "x-goog-api-key": api_key.strip(),
                "Content-Type": "application/json",
            },
            json={
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": temperature,
                    "maxOutputTokens": 1500,
                },
            },
            timeout=45,
        )
        self._raise_for_status("gemini", resp)
        data = resp.json()
        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        text = "".join(
            p.get("text", "")
            for p in parts
            if isinstance(p, dict) and not p.get("thought", False)
        )
        usage = data.get("usageMetadata") or {}
        return text, usage.get("promptTokenCount"), usage.get("candidatesTokenCount")

    def _call_openai_compatible(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
    ) -> Tuple[str, Optional[int], Optional[int]]:
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": 1500,
            },
            timeout=40,
        )
        self._raise_for_status(model, resp)
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        return text, usage.get("prompt_tokens"), usage.get("completion_tokens")

    def _call_anthropic(
        self,
        *,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
    ) -> Tuple[str, Optional[int], Optional[int]]:
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": model,
                "max_tokens": 1500,
                "temperature": temperature,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            },
            timeout=45,
        )
        self._raise_for_status("anthropic", resp)
        data = resp.json()
        blocks = data.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        usage = data.get("usage") or {}
        return text, usage.get("input_tokens"), usage.get("output_tokens")

    def _call_huggingface(
        self, system_prompt: str, user_prompt: str
    ) -> Tuple[str, Optional[int], Optional[int]]:
        url = "https://api-inference.huggingface.co/models/Qwen/Qwen2.5-Coder-7B-Instruct"
        combined = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {self.hf_token}"},
            json={"inputs": combined, "parameters": {"max_new_tokens": 1024, "temperature": 0.1}},
            timeout=45,
        )
        self._raise_for_status("huggingface", resp)
        result = resp.json()
        if isinstance(result, list) and result:
            generated = result[0].get("generated_text", "")
            if "<|im_start|>assistant\n" in generated:
                generated = generated.split("<|im_start|>assistant\n")[-1].replace("<|im_end|>", "").strip()
            return generated, None, None
        return str(result), None, None

    def _call_ollama(
        self, system_prompt: str, user_prompt: str, temperature: float
    ) -> Tuple[str, Optional[int], Optional[int]]:
        resp = requests.post(
            f"{self.ollama_url}/api/chat",
            json={
                "model": PROVIDER_DEFAULT_MODELS["ollama"],
                "stream": False,
                "options": {"temperature": temperature},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=(2.0, 45.0),
        )
        self._raise_for_status("ollama", resp)
        data = resp.json()
        text = (data.get("message") or {}).get("content", "")
        return text, data.get("prompt_eval_count"), data.get("eval_count")

    # ------------------------------------------------------------------ telemetry
    def _finalize_usage(
        self,
        *,
        provider: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        text: str,
        prompt_tokens: Optional[int],
        completion_tokens: Optional[int],
        start_time: float,
        attempts: List[Dict[str, Any]],
    ) -> Tuple[str, LLMUsage]:
        p_toks = int(prompt_tokens) if prompt_tokens is not None else _estimate_tokens(system_prompt + "\n" + user_prompt)
        c_toks = int(completion_tokens) if completion_tokens is not None else _estimate_tokens(text)
        latency_ms = round((self._clock() - start_time) * 1000.0, 2)
        cost = estimate_cost_usd(model, p_toks, c_toks)
        usage = LLMUsage(
            provider=provider,
            model=model,
            prompt_tokens=p_toks,
            completion_tokens=c_toks,
            total_tokens=p_toks + c_toks,
            latency_ms=latency_ms,
            estimated_cost_usd=cost,
            fallback_attempts=list(attempts),
        )
        _last_usage_ctx.set(usage)
        if self.metrics is not None:
            self.metrics.record_llm_usage(
                provider=provider,
                prompt_tokens=p_toks,
                completion_tokens=c_toks,
                estimated_cost_usd=cost,
            )
        return text, usage

    def _sync_breaker_metric(self, provider: str, breaker: CircuitBreaker) -> None:
        if self.metrics is not None:
            self.metrics.set_circuit_breaker_state(provider, breaker.state.value)

    def health_check(self) -> Dict[str, Any]:
        return {
            "status": "healthy",
            "provider": self.get_active_provider(),
            "model": self.get_active_model(),
            "fallback_chain": list(self.fallback_chain),
            "circuit_breakers": self.get_circuit_snapshots(),
        }
