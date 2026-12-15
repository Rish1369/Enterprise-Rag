"""
Output Guardrail: `PIISecretRedactor` detects and redacts leaked API keys, AWS/GitHub tokens,
JWTs, PEM private keys, inline secrets, emails, and SSNs before returning or streaming output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class RedactionFinding:
    category: str
    placeholder: str
    count: int

    def as_dict(self) -> Dict[str, object]:
        return {"category": self.category, "placeholder": self.placeholder, "count": self.count}


@dataclass
class RedactionResult:
    redacted_text: str
    was_redacted: bool
    findings: List[RedactionFinding] = field(default_factory=list)

    @property
    def total_redactions(self) -> int:
        return sum(f.count for f in self.findings)

    def as_dict(self) -> Dict[str, object]:
        return {
            "was_redacted": self.was_redacted,
            "total_redactions": self.total_redactions,
            "findings": [f.as_dict() for f in self.findings],
        }


# Ordered specifically so multi-line private keys & longer tokens match before generic patterns
_SECRET_RULES: List[Tuple[str, str, re.Pattern]] = [
    (
        "private_key",
        "[REDACTED:PRIVATE_KEY]",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
            re.MULTILINE,
        ),
    ),
    (
        "aws_access_key",
        "[REDACTED:AWS_KEY]",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ),
    (
        "github_token",
        "[REDACTED:GITHUB_TOKEN]",
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,255}\b|\bgithub_pat_[A-Za-z0-9_]{20,255}\b"),
    ),
    (
        "anthropic_api_key",
        "[REDACTED:ANTHROPIC_KEY]",
        re.compile(r"\bsk-ant-[A-Za-z0-9_-]{16,}\b"),
    ),
    (
        "openai_api_key",
        "[REDACTED:OPENAI_KEY]",
        re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    ),
    (
        "google_api_key",
        "[REDACTED:GOOGLE_API_KEY]",
        re.compile(r"\b(?:AIza[0-9A-Za-z_-]{30,}|AQ\.[A-Za-z0-9_-]{30,})\b"),
    ),
    (
        "groq_api_key",
        "[REDACTED:GROQ_KEY]",
        re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b"),
    ),
    (
        "huggingface_token",
        "[REDACTED:HF_TOKEN]",
        re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    ),
    (
        "jwt_token",
        "[REDACTED:JWT]",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    ),
    (
        "generic_secret_assignment",
        r"\1=[REDACTED:SECRET]",
        re.compile(
            r"(?i)\b((?:aws_secret_access_key|api_key|secret_key|private_key|db_password|password)\s*)[:=]\s*['\"]?[A-Za-z0-9/+=_!@#$%^&*.-]{8,}['\"]?"
        ),
    ),
]

_PII_RULES: List[Tuple[str, str, re.Pattern]] = [
    (
        "email_address",
        "[REDACTED:EMAIL]",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "ssn",
        "[REDACTED:SSN]",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    ),
]


class PIISecretRedactor:
    """Scans and redacts secrets and PII from generated responses."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        redact_secrets: bool = True,
        redact_pii: bool = True,
    ):
        self.enabled = enabled
        self.redact_secrets = redact_secrets
        self.redact_pii = redact_pii

    def redact(self, text: str) -> RedactionResult:
        if not self.enabled or not text:
            return RedactionResult(redacted_text=text or "", was_redacted=False)

        rules: List[Tuple[str, str, re.Pattern]] = []
        if self.redact_secrets:
            rules.extend(_SECRET_RULES)
        if self.redact_pii:
            rules.extend(_PII_RULES)

        current = text
        findings: List[RedactionFinding] = []

        for category, replacement, pattern in rules:
            current, count = pattern.subn(replacement, current)
            if count > 0:
                display_placeholder = (
                    "[REDACTED:SECRET]" if category == "generic_secret_assignment" else replacement
                )
                findings.append(
                    RedactionFinding(category=category, placeholder=display_placeholder, count=count)
                )

        return RedactionResult(
            redacted_text=current,
            was_redacted=bool(findings),
            findings=findings,
        )
