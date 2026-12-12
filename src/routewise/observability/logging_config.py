"""Local structured Python logging with automatic secret & PII scrubbing.

Production note:
- In AWS/cloud deployments, JSON logs from stdout are shipped to Amazon CloudWatch
  Logs and metrics/traces exported via OpenTelemetry to Grafana / Prometheus.
- In this local prototype, logs stay strictly local and apply a regex scrubbing
  filter so accidental API keys, emails, or card numbers never appear in log output.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime, timezone
from typing import Any

_SENSITIVE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(gsk_[A-Za-z0-9_-]{12,})\b"), "[REDACTED_GROQ_KEY]"),
    (re.compile(r"\b(sk-[A-Za-z0-9_-]{12,})\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(lsv2_[A-Za-z0-9_-]{12,})\b"), "[REDACTED_LANGSMITH_KEY]"),
    (re.compile(r"\b(tvly-[A-Za-z0-9_-]{10,})\b"), "[REDACTED_TAVILY_KEY]"),
    (re.compile(r"\b(AKIA[0-9A-Z]{16})\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "[REDACTED_CARD]"),
]


def scrub_text(text: str) -> str:
    """Redact common secrets and PII patterns before writing to logs."""
    cleaned = text
    for pattern, replacement in _SENSITIVE_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


class SecretScrubbingFilter(logging.Filter):
    """Logging filter that scrubs sensitive strings from messages and extra fields."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = scrub_text(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    scrub_text(a) if isinstance(a, str) else a for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: scrub_text(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


class JsonLogFormatter(logging.Formatter):
    """Compact single-line JSON log formatter for readable local observability."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": scrub_text(record.getMessage()),
        }
        for key in (
            "request_id",
            "tenant_id",
            "user_id",
            "conversation_id",
            "event",
            "tool_name",
            "cache_status",
            "latency_ms",
            "status",
            "error_type",
        ):
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = scrub_text(str(val)) if isinstance(val, str) else val
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger for RouteWise AI."""
    root = logging.getLogger("routewise")
    if root.handlers:
        root.setLevel(getattr(logging, level.upper(), logging.INFO))
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonLogFormatter())
    handler.addFilter(SecretScrubbingFilter())

    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.addHandler(handler)
    root.propagate = False


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
