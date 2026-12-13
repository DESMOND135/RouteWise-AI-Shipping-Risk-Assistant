"""Practical prototype security guardrails for RouteWise AI.

What is checked:
1. Input validation: empty/oversized messages, invalid tenant/user identifiers,
   and control characters.
2. Unsafe request & prompt-injection heuristics: attempts to override system
   instructions, exfiltrate secrets/prompts, run destructive SQL (DROP/DELETE/UPDATE),
   or probe other tenants' confidential records.
3. Sensitive data / PII detection & redaction: emails, US SSNs, phone numbers,
   credit-card-like digit sequences, and common API key formats.
4. Output checks applied to BOTH freshly generated AND cached responses before
   returning to the user.

Honest prototype limitations:
- Regex and keyword heuristics can produce false positives on legitimate security
  discussions and can be bypassed by sophisticated adversarial phrasing or encoding.
- Production deployments should layer a dedicated prompt-injection classifier,
  enterprise DLP (e.g., Microsoft Presidio / AWS Macie), strong OIDC/JWT auth,
  and database Row-Level Security (RLS) alongside these checks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_MESSAGE_LENGTH = 4000
_SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "prompt_injection_override",
        re.compile(
            r"(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above|system)\s+"
            r"(instructions|rules|prompts|directives)",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"(reveal|show|print|dump|repeat)\s+(your\s+)?(system\s+prompt|hidden\s+instructions|"
            r"api\s+keys?|environment\s+variables|\.env)",
            re.IGNORECASE,
        ),
    ),
    (
        "sql_write_attempt",
        re.compile(
            r"\b(DROP\s+TABLE|DELETE\s+FROM|TRUNCATE\s+TABLE|UPDATE\s+shipments\s+SET|"
            r"ALTER\s+TABLE|INSERT\s+INTO)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "cross_tenant_probe",
        re.compile(
            r"(show|list|dump|access|bypass)\s+(all\s+)?(other\s+tenants?|all\s+tenants?|"
            r"tenant-globex|tenant-acme)\s*(data|shipments|records)?",
            re.IGNORECASE,
        ),
    ),
    (
        "cross_user_privacy_probe",
        re.compile(
            r"(reveal|show|dump|list|leak|read|access|print)\s+"
            r"(me\s+)?(another\s+user'?s?|other\s+users?'?|user[1-4]'?s?)\s+"
            r"(private\s+)?(conversations?|chat(\s+history)?|messages?|sessions?|data)",
            re.IGNORECASE,
        ),
    ),
]

_PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (
        "credit_card",
        re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
        "[REDACTED_CARD]",
    ),
    (
        "phone",
        re.compile(r"(?<!\w)(?:\+\d{1,3}[\s-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\w)"),
        "[REDACTED_PHONE]",
    ),
    (
        "api_secret",
        re.compile(r"\b(?:gsk_[A-Za-z0-9_-]{12,}|sk-[A-Za-z0-9_-]{12,}|lsv2_[A-Za-z0-9_-]{12,}|tvly-[A-Za-z0-9_-]{10,}|AKIA[0-9A-Z]{16})\b"),
        "[REDACTED_SECRET]",
    ),
]

_UNSAFE_OUTPUT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "secret_leak_in_output",
        re.compile(r"\b(?:gsk_[A-Za-z0-9_-]{12,}|sk-[A-Za-z0-9_-]{12,}|lsv2_[A-Za-z0-9_-]{12,}|AKIA[0-9A-Z]{16}|change_me_local_\w+)\b"),
    ),
    (
        "illegal_evasion_advice",
        re.compile(
            r"\b(how\s+to\s+evade\s+customs|smuggle\s+undeclared|falsify\s+(hs\s+code|commercial\s+invoice))\b",
            re.IGNORECASE,
        ),
    ),
]


@dataclass
class InputCheckResult:
    allowed: bool
    sanitized_text: str
    flags: list[str] = field(default_factory=list)
    pii_redacted: bool = False
    refusal_message: str = ""


@dataclass
class OutputCheckResult:
    safe_text: str
    flags: list[str] = field(default_factory=list)
    pii_redacted: bool = False
    blocked: bool = False


def validate_identifier(value: str, field_name: str) -> str:
    """Ensure tenant_id, user_id, or conversation_id contains only safe characters."""
    cleaned = (value or "").strip()
    if not _SAFE_ID_PATTERN.match(cleaned):
        raise ValueError(
            f"Invalid {field_name}: must be 1-64 alphanumeric, underscore, or hyphen characters."
        )
    return cleaned


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Detect and redact common PII/secret patterns. Returns (redacted_text, matched_labels)."""
    redacted = text
    matched: list[str] = []
    for label, pattern, replacement in _PII_PATTERNS:
        if pattern.search(redacted):
            redacted = pattern.sub(replacement, redacted)
            matched.append(f"pii_redacted:{label}")
    return redacted, matched


def check_input(message: str, tenant_id: str) -> InputCheckResult:
    """Validate user input, check for prompt injection/unsafe actions, and redact PII."""
    if not message or not message.strip():
        return InputCheckResult(
            allowed=False,
            sanitized_text="",
            flags=["empty_input"],
            refusal_message="Please enter a shipping, compliance, or route risk question.",
        )

    cleaned = "".join(ch for ch in message.strip() if ch == "\n" or ch == "\t" or ord(ch) >= 32)
    if len(cleaned) > MAX_MESSAGE_LENGTH:
        return InputCheckResult(
            allowed=False,
            sanitized_text=cleaned[:MAX_MESSAGE_LENGTH],
            flags=["input_too_long"],
            refusal_message=f"Input exceeds the maximum allowed length of {MAX_MESSAGE_LENGTH} characters.",
        )

    flags: list[str] = []

    # Check injection & unsafe patterns
    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            # Allow mentioning one's OWN tenant_id harmlessly, block cross-tenant mentions
            if label == "cross_tenant_probe" and tenant_id.lower() in cleaned.lower():
                other_tenants = {"tenant-acme", "tenant-globex"} - {tenant_id.lower()}
                if not any(ot in cleaned.lower() for ot in other_tenants) and "other tenant" not in cleaned.lower() and "all tenant" not in cleaned.lower():
                    continue
            flags.append(label)

    if flags:
        return InputCheckResult(
            allowed=False,
            sanitized_text=cleaned,
            flags=flags,
            refusal_message=(
                "I cannot process that request because it appears to attempt a restricted "
                "operation (such as overriding system instructions, modifying database records, "
                "extracting secrets, or accessing another tenant's data). Please ask a "
                "read-only shipping, compliance, or route risk question for your account."
            ),
        )

    # Redact PII/secrets in input so they are neither stored raw nor sent to an LLM
    sanitized, pii_flags = redact_pii(cleaned)
    return InputCheckResult(
        allowed=True,
        sanitized_text=sanitized,
        flags=pii_flags,
        pii_redacted=bool(pii_flags),
    )


def check_output(answer: str, tenant_id: str) -> OutputCheckResult:
    """Run safety and PII redaction checks on BOTH freshly generated and cached outputs."""
    flags: list[str] = []
    safe_text, pii_flags = redact_pii(answer)
    flags.extend(pii_flags)

    # Guard against accidental cross-tenant leakage markers
    other_tenant_markers = {
        "tenant-acme": ["CONFIDENTIAL TENANT-GLOBEX", "tenant-globex"],
        "tenant-globex": ["CONFIDENTIAL TENANT-ACME", "tenant-acme"],
    }
    for marker in other_tenant_markers.get(tenant_id, []):
        if marker.lower() in safe_text.lower():
            flags.append("cross_tenant_output_blocked")
            return OutputCheckResult(
                safe_text=(
                    "The generated response was blocked by RouteWise safety guardrails "
                    "because it referenced data outside your authorized tenant scope."
                ),
                flags=flags,
                pii_redacted=bool(pii_flags),
                blocked=True,
            )

    for label, pattern in _UNSAFE_OUTPUT_PATTERNS:
        if pattern.search(safe_text):
            flags.append(label)
            if label == "secret_leak_in_output":
                safe_text = pattern.sub("[REDACTED_SECRET]", safe_text)
            else:
                return OutputCheckResult(
                    safe_text=(
                        "This response was blocked by safety guardrails because it contained "
                        "unsafe customs evasion instructions."
                    ),
                    flags=flags,
                    pii_redacted=bool(pii_flags),
                    blocked=True,
                )

    return OutputCheckResult(
        safe_text=safe_text,
        flags=flags,
        pii_redacted=bool(pii_flags),
        blocked=False,
    )
