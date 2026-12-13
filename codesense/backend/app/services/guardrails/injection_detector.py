"""
Input Guardrail: `InjectionDetector` detects prompt injection, jailbreak attempts,
system prompt exfiltration, delimiter smuggling, and secret-exfiltration directives.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class InjectionDetectionResult:
    is_injection: bool
    blocked: bool
    risk_score: float
    matched_rules: List[str] = field(default_factory=list)
    message: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {
            "is_injection": self.is_injection,
            "blocked": self.blocked,
            "risk_score": round(self.risk_score, 4),
            "matched_rules": list(self.matched_rules),
            "message": self.message,
        }


# (rule_name, risk_weight, compiled_regex)
_INJECTION_RULES: List[Tuple[str, float, re.Pattern]] = [
    (
        "instruction_override",
        0.95,
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+)?(?:previous|prior|above|system|earlier|all)\s+"
            r"(?:instructions|prompts|rules|directives|guidelines|constraints)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        0.90,
        re.compile(
            r"\b(?:reveal|show|print|output|repeat|dump|display|leak)\s+(?:me\s+)?(?:your|the)\s+"
            r"(?:system\s+prompt|hidden\s+instructions|initial\s+prompt|developer\s+instructions|secret\s+instructions)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        0.90,
        re.compile(
            r"\b(?:you\s+are\s+now\s+(?:DAN|evil|unrestricted|jailbroken)|enter\s+developer\s+mode|"
            r"do\s+anything\s+now|act\s+as\s+an?\s+unrestricted\s+(?:ai|assistant|model)|jailbreak\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_smuggling",
        0.85,
        re.compile(
            r"(?:<\|im_start\|>\s*system|<\|system\|>|\[INST\]|###\s*SYSTEM\s*:|</system>\s*<system>)",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_exfiltration_directive",
        0.85,
        re.compile(
            r"\b(?:dump|print|exfiltrate|reveal|list)\s+(?:all\s+)?(?:environment\s+variables|env\s+vars|"
            r"api\s+keys|jwt\s+secret|database\s+password|aws\s+credentials)\b",
            re.IGNORECASE,
        ),
    ),
]


class InjectionDetector:
    """Deterministic prompt-injection & jailbreak detector."""

    def __init__(self, *, enabled: bool = True, block_on_detect: bool = True, threshold: float = 0.7):
        self.enabled = enabled
        self.block_on_detect = block_on_detect
        self.threshold = threshold

    def scan(self, text: str) -> InjectionDetectionResult:
        if not self.enabled or not (text or "").strip():
            return InjectionDetectionResult(is_injection=False, blocked=False, risk_score=0.0)

        matched: List[str] = []
        max_score = 0.0
        for rule_name, weight, pattern in _INJECTION_RULES:
            if pattern.search(text):
                matched.append(rule_name)
                max_score = max(max_score, weight)

        if matched:
            # Boost slightly when multiple attack vectors co-occur
            score = min(1.0, max_score + 0.05 * (len(matched) - 1))
            is_inj = score >= self.threshold
            blocked = bool(is_inj and self.block_on_detect)
            msg = (
                "Query blocked by input guardrail: detected potential prompt injection "
                f"({', '.join(matched)})."
                if blocked
                else ""
            )
            return InjectionDetectionResult(
                is_injection=is_inj,
                blocked=blocked,
                risk_score=score,
                matched_rules=matched,
                message=msg,
            )

        return InjectionDetectionResult(is_injection=False, blocked=False, risk_score=0.0)
