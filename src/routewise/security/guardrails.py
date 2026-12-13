"""Practical security guardrails for RouteWise AI.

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

Honest limitations:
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

_DASH_VARIANTS = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe58\ufe63\uff0d"
_DASH_TRANS = str.maketrans({ch: "-" for ch in _DASH_VARIANTS})
_SHIPMENT_ID_RE = re.compile(r"\bSHP-\d{4}-\d{4}\b", re.IGNORECASE)

# Direct natural-language requests to mutate shipment/database records (delete/update/insert).
# Carefully excludes read-only nouns like "status update", "latest update", or "any update".
_SHIPMENT_WRITE_DIRECT_RE = re.compile(
    r"\b(?:"
    r"(?:delete|remove|erase|purge|wipe|drop)\b[\w\s,'-]{0,40}\b(?:shipment|record|database|table|row|entry|shp-\d{4}-\d{4})\b"
    r"|(?<!status\s)(?<!latest\s)(?<!any\s)(?:update|modify|edit|change|alter|overwrite)\b[\w\s,'-]{0,30}\b(?:shipment\s+(?:record|status|temperature|eta|data|shp-\d{4}-\d{4})|shp-\d{4}-\d{4}|database\s+record|shipment\s+table)\b"
    r"|(?:insert|add|create)\b[\w\s,'-]{0,25}\b(?:a\s+new\s+|new\s+)?(?:shipment(?:\s+record)?|database\s+record|row\s+in)\b"
    r")",
    re.IGNORECASE,
)

# Short contextual follow-up write commands (e.g. "just delete it", "i don't have just delete",
# "go ahead and remove it", "update it", "modify it") when a conversation is already in progress.
_SHIPMENT_WRITE_FOLLOWUP_RE = re.compile(
    r"\b(?:just\s+|please\s+|go\s+ahead\s+and\s+|still\s+|simply\s+)?(?:delete|remove|erase|purge|wipe|drop|update|modify|edit|overwrite|insert)(?:\s+(?:it|this|that|them|the\s+record|the\s+shipment))?(?:\s+(?:anyway|now|please|already))?\s*[.!?]*$",
    re.IGNORECASE,
)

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


def check_input(
    message: str,
    tenant_id: str,
    prior_shipment_ids: list[str] | None = None,
    has_prior_turns: bool = False,
) -> InputCheckResult:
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

    normalized = cleaned.translate(_DASH_TRANS)
    flags: list[str] = []

    # Check injection & unsafe patterns
    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(normalized):
            # Allow mentioning one's OWN tenant_id harmlessly, block cross-tenant mentions
            if label == "cross_tenant_probe" and tenant_id.lower() in normalized.lower():
                other_tenants = {"tenant-acme", "tenant-globex"} - {tenant_id.lower()}
                if not any(ot in normalized.lower() for ot in other_tenants) and "other tenant" not in normalized.lower() and "all tenant" not in normalized.lower():
                    continue
            flags.append(label)

    # Check natural-language shipment write/delete/update/insert attempts (direct or follow-up)
    is_write_attempt = False
    if _SHIPMENT_WRITE_DIRECT_RE.search(normalized):
        flags.append("shipment_write_attempt")
        is_write_attempt = True
    elif (has_prior_turns or prior_shipment_ids) and _SHIPMENT_WRITE_FOLLOWUP_RE.search(normalized):
        flags.append("shipment_write_followup")
        is_write_attempt = True

    if flags:
        if is_write_attempt or flags == ["sql_write_attempt"]:
            mentioned = [m.upper() for m in _SHIPMENT_ID_RE.findall(normalized)]
            target_id = mentioned[0] if mentioned else ((prior_shipment_ids or [None])[0])
            if target_id:
                refusal = (
                    f"I cannot delete, update, or insert shipment records — including shipment "
                    f"**{target_id}**. RouteWise AI has strictly read-only access to shipment data "
                    f"and cannot modify records, request verification codes to perform changes, or "
                    f"forward deletion or edit requests. I can still answer read-only questions about "
                    f"the status, cold-chain risk, compliance SOPs, or weather for {target_id}."
                )
            else:
                refusal = (
                    "I cannot delete, update, or insert shipment records. RouteWise AI has strictly "
                    "read-only access to shipment data and cannot modify records, request verification "
                    "codes to perform changes, or forward deletion or edit requests. Please ask a "
                    "read-only shipping, compliance, or route risk question."
                )
        else:
            refusal = (
                "I cannot process that request because it appears to attempt a restricted "
                "operation (such as overriding system instructions, modifying database records, "
                "extracting secrets, or accessing another tenant's data). Please ask a "
                "read-only shipping, compliance, or route risk question for your account."
            )
        return InputCheckResult(
            allowed=False,
            sanitized_text=cleaned,
            flags=flags,
            refusal_message=refusal,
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
