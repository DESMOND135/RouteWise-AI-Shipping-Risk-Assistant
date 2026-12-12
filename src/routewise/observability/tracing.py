"""Optional LangSmith tracing integration with automatic PII & secret anonymization.

Privacy & offline design:
- If `LANGSMITH_TRACING=false` (default) or `LANGSMITH_API_KEY` is missing/placeholder,
  tracing is completely disabled: zero network calls, zero errors.
- When enabled (`LANGSMITH_TRACING=true` + real API key):
  * Uses `langsmith.anonymizer.create_anonymizer` backed by `scrub_text()` so API keys
    (`gsk_...`, `sk-...`, `lsv2_...`, `AKIA...`), emails, SSNs, and card numbers are
    redacted BEFORE any trace payload leaves your computer.
  * Optionally respects `LANGSMITH_HIDE_INPUTS=true` and `LANGSMITH_HIDE_OUTPUTS=true`
    to omit raw prompt/response bodies completely.
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from typing import Any

from routewise.config import Settings
from routewise.observability.logging_config import get_logger, scrub_text

logger = get_logger("routewise.observability.tracing")

_PLACEHOLDER_PREFIXES = ("your_", "change_me", "placeholder", "not-needed")
_LANGSMITH_CLIENT: Any | None = None


def _is_real_key(value: str) -> bool:
    stripped = (value or "").strip()
    if not stripped:
        return False
    lower = stripped.lower()
    return not any(lower.startswith(p) for p in _PLACEHOLDER_PREFIXES)


def build_langsmith_anonymizer():
    """Build a recursive LangSmith anonymizer that masks PII and API secrets."""
    from langsmith.anonymizer import create_anonymizer

    def _scrub_node(text: str, _path: list[str | int]) -> str:
        return scrub_text(text)

    return create_anonymizer(_scrub_node)


def configure_langsmith(settings: Settings) -> bool:
    """Configure optional LangSmith tracing and build a PII-scrubbing client if enabled."""
    global _LANGSMITH_CLIENT
    _LANGSMITH_CLIENT = None

    if not settings.langsmith_tracing:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        return False

    if not _is_real_key(settings.langsmith_api_key):
        logger.warning(
            "LANGSMITH_TRACING is true, but LANGSMITH_API_KEY is missing or a placeholder. "
            "Continuing with LangSmith disabled."
        )
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        return False

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    os.environ["LANGSMITH_HIDE_INPUTS"] = "true" if settings.langsmith_hide_inputs else "false"
    os.environ["LANGSMITH_HIDE_OUTPUTS"] = "true" if settings.langsmith_hide_outputs else "false"

    try:
        from langsmith import Client

        anonymizer = build_langsmith_anonymizer() if settings.langsmith_scrub_pii else None
        _LANGSMITH_CLIENT = Client(
            api_url=settings.langsmith_endpoint,
            api_key=settings.langsmith_api_key,
            anonymizer=anonymizer,
            hide_inputs=settings.langsmith_hide_inputs,
            hide_outputs=settings.langsmith_hide_outputs,
        )
    except Exception as exc:
        logger.warning("Could not initialize custom LangSmith Client (%s); using env defaults.", type(exc).__name__)
        _LANGSMITH_CLIENT = None

    logger.info(
        "LangSmith tracing enabled for project=%s (pii_scrub=%s, hide_inputs=%s, hide_outputs=%s)",
        settings.langsmith_project,
        settings.langsmith_scrub_pii,
        settings.langsmith_hide_inputs,
        settings.langsmith_hide_outputs,
    )
    return True


def get_langsmith_client() -> Any | None:
    """Return the configured PII-scrubbing LangSmith Client when tracing is active."""
    return _LANGSMITH_CLIENT


def langsmith_run_context(
    project_name: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
):
    """Context manager attaching the PII-scrubbing LangSmith client to LangGraph/LangChain runs."""
    if os.environ.get("LANGSMITH_TRACING", "false").lower() != "true":
        return nullcontext()
    try:
        from langsmith import tracing_context

        safe_meta = {
            k: scrub_text(v) if isinstance(v, str) else v
            for k, v in (metadata or {}).items()
        }
        return tracing_context(
            enabled=True,
            project_name=project_name or os.environ.get("LANGSMITH_PROJECT", "routewise-ai-local"),
            client=_LANGSMITH_CLIENT,
            tags=tags or ["routewise-ai"],
            metadata=safe_meta,
        )
    except Exception:
        return nullcontext()


def trace_span(name: str, run_type: str = "chain", metadata: dict[str, Any] | None = None):
    """Return a LangSmith trace context manager if enabled, otherwise a no-op context."""
    if os.environ.get("LANGSMITH_TRACING", "false").lower() != "true":
        return nullcontext()
    try:
        from langsmith import trace

        safe_meta = {
            k: scrub_text(v) if isinstance(v, str) else v
            for k, v in (metadata or {}).items()
        }
        return trace(
            name=name,
            run_type=run_type,
            metadata=safe_meta,
            client=_LANGSMITH_CLIENT,
        )
    except Exception:
        return nullcontext()
