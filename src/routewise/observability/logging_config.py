"""Structured Python logging (stdout + local rotating file) with secret & PII scrubbing.

Design:
- Always writes single-line JSON logs to `stdout` (`StreamHandler(sys.stdout)`), so you
  see live logs in your local terminal AND in Render Logs when deployed online.
- When running locally (`APP_ENV=local`, or `LOG_TO_FILE=true`), automatically creates the
  `logs/` directory (gitignored) and writes rotating logs to `logs/routewise.log` using
  `RotatingFileHandler` (`maxBytes=5 MB`, `backupCount=3`) so files stay bounded.
- In hosted deployments (`APP_ENV=production` on Render), file logging defaults to `False`
  so logs go cleanly to container `stdout` for Render's log collector.
- Every handler attaches `SecretScrubbingFilter` so accidental API keys, JWT tokens,
  database credentials, emails, SSNs, and card numbers are redacted before output.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

_SENSITIVE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(gsk_[A-Za-z0-9_-]{12,})\b"), "[REDACTED_GROQ_KEY]"),
    (re.compile(r"\b(sk-[A-Za-z0-9_-]{12,})\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(lsv2_[A-Za-z0-9_-]{12,})\b"), "[REDACTED_LANGSMITH_KEY]"),
    (re.compile(r"\b(tvly-[A-Za-z0-9_-]{10,})\b"), "[REDACTED_TAVILY_KEY]"),
    (re.compile(r"\b(re_[A-Za-z0-9_-]{16,})\b"), "[REDACTED_RESEND_KEY]"),
    (re.compile(r"\b(glc_[A-Za-z0-9_=-]{16,})\b"), "[REDACTED_GRAFANA_TOKEN]"),
    (re.compile(r"\b(AKIA[0-9A-Z]{16})\b"), "[REDACTED_AWS_KEY]"),
    (
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
        "[REDACTED_JWT]",
    ),
    (
        re.compile(r"((?:postgres(?:ql)?|redis(?:s)?):\/\/)[^:\s]+:[^@\s]+@"),
        r"\1[REDACTED_DB_CREDENTIALS]@",
    ),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    (re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "[REDACTED_CARD]"),
]


def scrub_text(text: str) -> str:
    """Redact common secrets, JWTs, DB URLs, and PII patterns before writing to logs."""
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
    """Compact single-line JSON log formatter for readable local and cloud observability."""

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


def configure_logging(
    level: str = "INFO",
    log_to_file: bool = False,
    log_file_path: str | Path | None = None,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 3,
) -> Path | None:
    """Configure root `routewise` logger with stdout + optional rotating local file handler.

    Returns the resolved log file `Path` when file logging is active, else `None`.
    """
    root = logging.getLogger("routewise")
    target_level = getattr(logging, (level or "INFO").upper(), logging.INFO)
    root.setLevel(target_level)
    root.propagate = False

    # 1. Ensure exactly one stdout StreamHandler (exclude RotatingFileHandler subclass!)
    has_stdout = any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, RotatingFileHandler)
        for h in root.handlers
    )
    if not has_stdout:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(JsonLogFormatter())
        stream_handler.addFilter(SecretScrubbingFilter())
        root.addHandler(stream_handler)

    # 2. Manage optional local RotatingFileHandler cleanly (closing stale file handles)
    resolved_target = Path(log_file_path).resolve() if (log_to_file and log_file_path) else None
    existing_file_handlers = [h for h in root.handlers if isinstance(h, RotatingFileHandler)]

    for fh in existing_file_handlers:
        if resolved_target is None or Path(fh.baseFilename).resolve() != resolved_target:
            root.removeHandler(fh)
            fh.close()

    if resolved_target is not None:
        already_attached = any(
            isinstance(h, RotatingFileHandler)
            and Path(h.baseFilename).resolve() == resolved_target
            for h in root.handlers
        )
        if not already_attached:
            resolved_target.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                filename=str(resolved_target),
                maxBytes=int(max_bytes),
                backupCount=int(backup_count),
                encoding="utf-8",
            )
            file_handler.setFormatter(JsonLogFormatter())
            file_handler.addFilter(SecretScrubbingFilter())
            root.addHandler(file_handler)

    return resolved_target


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
