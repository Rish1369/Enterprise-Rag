"""Phase 4 tests: ResilientLLMGateway circuit breaker, retries, fallback chain, Anthropic key fix, and cost."""

from __future__ import annotations

from app.config import Settings
from app.monitoring.metrics import MetricsRegistry
from app.plugins.llm.resilient_gateway import (
    CircuitBreaker,
    CircuitState,
    ProviderError,
    ResilientLLMGateway,
    TransientProviderError,
    estimate_cost_usd,
)


def test_circuit_breaker_state_transitions_closed_open_half_open():
    now = [100.0]
    cb = CircuitBreaker("groq", failure_threshold=2, cooldown_seconds=30.0, clock=lambda: now[0])

    assert cb.state == CircuitState.CLOSED
    assert cb.allow_request() is True

    # 1st failure: still CLOSED
    cb.record_failure("503")
    assert cb.state == CircuitState.CLOSED
    assert cb.allow_request() is True

    # 2nd failure: trips to OPEN
    cb.record_failure("503")
    assert cb.state == CircuitState.OPEN
    assert cb.allow_request() is False

    # Before cooldown expires: still OPEN
    now[0] = 120.0
    assert cb.state == CircuitState.OPEN
    assert cb.allow_request() is False

    # After cooldown expires: transitions to HALF_OPEN
    now[0] = 131.0
    assert cb.state == CircuitState.HALF_OPEN
    assert cb.allow_request() is True

    # Probe failure re-opens immediately
    cb.record_failure("timeout")
    assert cb.state == CircuitState.OPEN
    assert cb.allow_request() is False

    # After another cooldown, probe success closes the circuit cleanly
    now[0] = 165.0
    assert cb.state == CircuitState.HALF_OPEN
    cb.record_success()
    assert cb.state == CircuitState.CLOSED
    assert cb.snapshot()["failure_count"] == 0
    assert cb.snapshot()["total_trips"] == 2


def test_resilient_gateway_retries_backoff_failover_and_cost_accounting():
    now = [1000.0]
    sleeps: list[float] = []
    call_counts = {"groq": 0, "openai": 0}

    def failing_groq(sys_p, usr_p, temp):
        call_counts["groq"] += 1
        raise TransientProviderError("429 Too Many Requests", status_code=429)

    def working_openai(sys_p, usr_p, temp):
        call_counts["openai"] += 1
        return "Grounded response from OpenAI.", 500, 100

    settings = Settings(
        llm_fallback_chain="groq,openai,local_synthesizer",
        llm_max_retries=2,
        llm_retry_base_delay_seconds=0.5,
        llm_circuit_failure_threshold=1,
        llm_circuit_cooldown_seconds=60,
    )
    metrics = MetricsRegistry()
    gw = ResilientLLMGateway(
        settings=settings,
        metrics=metrics,
        clock=lambda: now[0],
        sleep_fn=lambda d: sleeps.append(d),
        provider_handlers={"groq": failing_groq, "openai": working_openai},
    )

    # First call: groq retries twice with exponential backoff [0.5, 1.0], trips circuit OPEN, fails over to openai
    text, usage = gw.complete_with_usage("sys", "user")
    assert text == "Grounded response from OpenAI."
    assert call_counts["groq"] == 3  # 1 initial + 2 retries
    assert sleeps == [0.5, 1.0]
    assert call_counts["openai"] == 1
    assert usage.provider == "openai"
    assert usage.prompt_tokens == 500
    assert usage.completion_tokens == 100
    assert usage.estimated_cost_usd == estimate_cost_usd("gpt-4o-mini", 500, 100)
    assert gw.circuit_breakers["groq"].state == CircuitState.OPEN

    # Second call: groq circuit is OPEN so it is skipped immediately (no extra groq calls or sleeps)
    text2, usage2 = gw.complete_with_usage("sys", "user2")
    assert text2 == "Grounded response from OpenAI."
    assert call_counts["groq"] == 3  # unchanged!
    assert call_counts["openai"] == 2
    assert any(a["status"] == "skipped_circuit_open" for a in usage2.fallback_attempts)

    # Non-transient error fails over immediately without retries, falling all the way to offline synthesizer
    def auth_error_openai(sys_p, usr_p, temp):
        raise ProviderError("401 Unauthorized", status_code=401)

    gw._custom_handlers["openai"] = auth_error_openai
    sleeps.clear()
    fallback_text, fb_usage = gw.complete_with_usage("sys", "[app.py:1-5]\n```python\ndef f(): pass\n```")
    assert sleeps == []  # No retries on 401
    assert fb_usage.provider == "local_synthesizer"
    assert "[app.py:1-5]" in fallback_text


def test_anthropic_api_key_validation_accepts_real_prefix_and_rejects_placeholder():
    real_settings = Settings(gemini_api_key="", groq_api_key="", openai_api_key="", anthropic_api_key="sk-ant-api03-realkeyvalue1234567890")
    gw_real = ResilientLLMGateway(settings=real_settings)
    assert gw_real.is_provider_configured("anthropic") is True
    assert gw_real.get_active_provider() == "anthropic"

    placeholder_settings = Settings(gemini_api_key="", groq_api_key="", openai_api_key="", anthropic_api_key="sk-ant-your-key")
    gw_placeholder = ResilientLLMGateway(settings=placeholder_settings)
    assert gw_placeholder.is_provider_configured("anthropic") is False
    assert gw_placeholder.get_active_provider() == "local_synthesizer"


def test_gemini_provider_key_validation_rest_call_and_usage_accounting(monkeypatch):
    import requests
    from app.services.guardrails.pii_secret_redactor import PIISecretRedactor

    fake_key = "AIzaSy" + "D1234567890abcdefghijklmnopqrstuv"
    settings = Settings(gemini_api_key=fake_key, gemini_model="gemini-2.5-flash")
    gw = ResilientLLMGateway(settings=settings)
    assert gw.is_provider_configured("gemini") is True
    assert gw.get_active_provider() == "gemini"
    assert gw.get_active_model() == "gemini-2.5-flash"

    # Placeholder rejected
    assert ResilientLLMGateway(settings=Settings(gemini_api_key="AIzaSyYourKeyHere")).is_provider_configured("gemini") is False

    captured = {}

    class _FakeResp:
        status_code = 200
        text = "ok"

        @staticmethod
        def json():
            return {
                "candidates": [
                    {"content": {"parts": [{"text": "Gemini grounded answer [pkg/utils.py:1-3]."}]}}
                ],
                "usageMetadata": {
                    "promptTokenCount": 320,
                    "candidatesTokenCount": 80,
                },
            }

    def _fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return _FakeResp()

    monkeypatch.setattr(requests, "post", _fake_post)

    text, usage = gw.complete_with_usage("Be accurate.", "Where is format_name defined?")
    assert "Gemini grounded answer" in text
    assert captured["url"].endswith("/models/gemini-2.5-flash:generateContent")
    assert captured["headers"]["x-goog-api-key"] == fake_key
    assert captured["json"]["systemInstruction"]["parts"][0]["text"] == "Be accurate."
    assert usage.provider == "gemini"
    assert usage.model == "gemini-2.5-flash"
    assert usage.prompt_tokens == 320
    assert usage.completion_tokens == 80
    assert usage.estimated_cost_usd == estimate_cost_usd("gemini-2.5-flash", 320, 80)

    # PIISecretRedactor also scrubs leaked Google/Gemini keys (both AIza and AQ. Vertex Express)
    redacted = PIISecretRedactor().redact(f"GEMINI_API_KEY={fake_key}")
    assert fake_key not in redacted.redacted_text
    assert "[REDACTED:GOOGLE_API_KEY]" in redacted.redacted_text

    # Vertex AI Express keys (AQ.*) route automatically to aiplatform.googleapis.com
    vertex_key = "AQ." + "Ab8RN6TestVertexExpressKeyValue1234567890abcd"
    gw_vtx = ResilientLLMGateway(settings=Settings(gemini_api_key=vertex_key, gemini_model="gemini-3-flash-preview"))
    captured.clear()
    text_vtx, usage_vtx = gw_vtx.complete_with_usage("Be accurate.", "Ping")
    assert "Gemini grounded answer" in text_vtx
    assert "aiplatform.googleapis.com/v1/publishers/google/models/gemini-3-flash-preview:generateContent" in captured["url"]
    assert captured["headers"]["x-goog-api-key"] == vertex_key
    assert usage_vtx.model == "gemini-3-flash-preview"
    assert "[REDACTED:GOOGLE_API_KEY]" in PIISecretRedactor().redact(f"key={vertex_key}").redacted_text
