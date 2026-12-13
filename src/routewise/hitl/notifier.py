"""Email notifier for Human-in-the-Loop (HITL) review escalations.

Supports three zero-cost modes via `EMAIL_PROVIDER`:
1. `simulated` (default): Writes a clearly labelled simulated email entry to
   `.routewise_local/simulated_emails.jsonl` (gitignored) so you can test the
   full reviewer link + one-time approval token flow locally with zero SMTP setup.
2. `smtp`: Sends a real email via standard STARTTLS SMTP (e.g., Gmail's free
   `smtp.gmail.com:587` using a Gmail App Password — no paid email provider required).
   NOTE: Render FREE web services block outbound SMTP ports, so use `resend` there.
3. `resend`: Sends a real email through the Resend HTTPS API (port 443). Resend's
   free plan works without a domain when sending from `onboarding@resend.dev` to
   the email address that owns the Resend account.

Privacy & security rules enforced on every notification email:
- NEVER includes API keys, passwords, raw shipment cargo/financial values, or PII.
- Only includes: `review_id`, sanitized high-level escalation reason summaries,
  direct local review URL containing the one-time approval token, and instructions.
- If email delivery fails (missing SMTP creds, wrong password, offline network),
  catches the error safely without crashing the user's chat request and returns
  `status="FAILED"` with a sanitized error description.
"""

from __future__ import annotations

import json
import re
import smtplib
from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import EmailMessage
from urllib.parse import urlencode

from routewise.config import Settings
from routewise.observability.logging_config import get_logger, scrub_text

logger = get_logger("routewise.hitl.notifier")

_PLACEHOLDER_PREFIXES = ("your_", "change_me", "placeholder")
_SHIPMENT_DETAIL_RE = re.compile(r"\bSHP-\d{4}-\d{4}\b", re.IGNORECASE)
_USD_AMOUNT_RE = re.compile(r"USD\s*[\d,]+(?:\.\d+)?", re.IGNORECASE)


def _is_configured_value(value: str) -> bool:
    s = (value or "").strip()
    if not s:
        return False
    low = s.lower()
    return not any(low.startswith(p) for p in _PLACEHOLDER_PREFIXES)


def sanitize_email_reason(reason: str) -> str:
    """Strip shipment IDs, exact dollar amounts, and any PII/secrets before emailing."""
    cleaned = scrub_text(reason)
    cleaned = _SHIPMENT_DETAIL_RE.sub("[SHIPMENT_ID_IN_PORTAL]", cleaned)
    cleaned = _USD_AMOUNT_RE.sub("[AMOUNT_ABOVE_THRESHOLD]", cleaned)
    return cleaned


@dataclass
class EmailDeliveryResult:
    status: str  # SENT | SIMULATED | FAILED | SKIPPED
    recipient_masked: str
    review_url: str
    error: str = ""


def _mask_email(addr: str) -> str:
    if "@" not in addr:
        return "[unconfigured]"
    local, domain = addr.split("@", 1)
    prefix = local[:2] if len(local) >= 2 else local[:1]
    return f"{prefix}***@{domain}"


class ReviewEmailNotifier:
    """Sends or simulates reviewer email alerts without leaking secrets or sensitive cargo data."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def build_review_url(self, review_id: str, tenant_id: str, approval_token: str) -> str:
        base = self.settings.frontend_base_url.rstrip("/")
        qs = urlencode({"review_id": review_id, "tenant_id": tenant_id, "token": approval_token})
        return f"{base}/?{qs}"

    def notify_reviewer(
        self,
        review_id: str,
        tenant_id: str,
        reasons: list[str],
        approval_token: str,
    ) -> EmailDeliveryResult:
        review_url = self.build_review_url(review_id, tenant_id, approval_token)
        recipient = (self.settings.reviewer_email or "").strip()

        if not _is_configured_value(recipient) or "@" not in recipient:
            logger.warning(
                "HITL review %s created, but REVIEWER_EMAIL is not configured; email skipped.",
                review_id,
            )
            return EmailDeliveryResult(
                status="SKIPPED",
                recipient_masked="[unconfigured]",
                review_url=review_url,
                error="REVIEWER_EMAIL is not configured on the server (.env locally / Render Environment online)",
            )

        safe_reasons = [sanitize_email_reason(r) for r in reasons]
        subject = f"[RouteWise AI] Human Review Required: {review_id}"
        body = (
            "A RouteWise AI shipping risk assessment requires human compliance review.\n\n"
            f"Review ID : {review_id}\n"
            f"Workspace : {tenant_id}\n"
            "Reasons   :\n"
            + "\n".join(f"  - {r}" for r in safe_reasons)
            + "\n\n"
            "How to review and approve/reject:\n"
            f"1. Open the protected review page: {review_url}\n"
            "2. Inspect the full assessment inside the local RouteWise portal.\n"
            "3. Approve or Reject using the one-time approval token embedded in the link.\n\n"
            "Security notice: Sensitive shipment figures, cargo specifics, and credentials "
            "are intentionally omitted from this email notification. This local environment "
            "uses fictional sample data.\n"
        )

        if self.settings.email_provider == "simulated":
            return self._write_simulated_email(
                recipient=recipient,
                subject=subject,
                body=body,
                review_id=review_id,
                tenant_id=tenant_id,
                review_url=review_url,
                approval_token=approval_token,
            )

        if self.settings.email_provider == "resend":
            return self._send_resend_email(
                recipient=recipient,
                subject=subject,
                body=body,
                review_id=review_id,
                review_url=review_url,
            )

        return self._send_smtp_email(
            recipient=recipient,
            subject=subject,
            body=body,
            review_id=review_id,
            review_url=review_url,
        )

    def _send_resend_email(
        self,
        recipient: str,
        subject: str,
        body: str,
        review_id: str,
        review_url: str,
    ) -> EmailDeliveryResult:
        """Send via Resend's HTTPS API. SENT only when Resend returns 2xx with an email id."""
        api_key = (self.settings.resend_api_key or "").strip()
        if not _is_configured_value(api_key):
            msg = "RESEND_API_KEY is not configured on the server."
            logger.warning("HITL Resend email failed for %s: %s", review_id, msg)
            return EmailDeliveryResult(
                status="FAILED", recipient_masked=_mask_email(recipient), review_url=review_url, error=msg
            )
        try:
            import httpx

            resp = httpx.post(
                "https://api.resend.com/emails",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "from": self.settings.resend_from_email,
                    "to": [recipient],
                    "subject": subject,
                    "text": body,
                },
                timeout=15,
            )
        except Exception as exc:
            err = scrub_text(f"Resend delivery error ({type(exc).__name__})")
            logger.error("HITL Resend email failed for review_id=%s: %s", review_id, err)
            return EmailDeliveryResult(
                status="FAILED", recipient_masked=_mask_email(recipient), review_url=review_url, error=err
            )

        if 200 <= resp.status_code < 300 and (resp.json() or {}).get("id"):
            logger.info(
                "Resend API accepted HITL email for review_id=%s to=%s",
                review_id,
                _mask_email(recipient),
                extra={"event": "hitl_email_sent"},
            )
            return EmailDeliveryResult(
                status="SENT", recipient_masked=_mask_email(recipient), review_url=review_url
            )

        # Resend error bodies contain a message but never our key; still scrub defensively.
        try:
            detail = str((resp.json() or {}).get("message", ""))[:200]
        except Exception:
            detail = ""
        err = scrub_text(f"Resend rejected the email (HTTP {resp.status_code}): {detail}".strip())
        logger.error("HITL Resend email rejected for review_id=%s: %s", review_id, err)
        return EmailDeliveryResult(
            status="FAILED", recipient_masked=_mask_email(recipient), review_url=review_url, error=err
        )

    def _write_simulated_email(
        self,
        recipient: str,
        subject: str,
        body: str,
        review_id: str,
        tenant_id: str,
        review_url: str,
        approval_token: str,
    ) -> EmailDeliveryResult:
        outbox_path = self.settings.resolved_simulated_email_path()
        outbox_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "delivery_mode": "SIMULATED",
            "review_id": review_id,
            "tenant_id": tenant_id,
            "to": recipient,
            "subject": subject,
            "body": body,
            "review_url": review_url,
            "approval_token": approval_token,
        }
        with outbox_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

        logger.info(
            "Simulated HITL reviewer email logged for review_id=%s to=%s",
            review_id,
            _mask_email(recipient),
            extra={"event": "hitl_email_simulated"},
        )
        return EmailDeliveryResult(
            status="SIMULATED",
            recipient_masked=_mask_email(recipient),
            review_url=review_url,
        )

    def _send_smtp_email(
        self,
        recipient: str,
        subject: str,
        body: str,
        review_id: str,
        review_url: str,
    ) -> EmailDeliveryResult:
        username = (self.settings.smtp_username or "").strip()
        password = (self.settings.smtp_password or "").strip()
        sender = (self.settings.smtp_from_email or username).strip()

        if not _is_configured_value(username) or not _is_configured_value(password):
            msg = "SMTP credentials (SMTP_USERNAME / SMTP_PASSWORD) are not configured on the server."
            logger.warning("HITL SMTP email failed for %s: %s", review_id, msg)
            return EmailDeliveryResult(
                status="FAILED",
                recipient_masked=_mask_email(recipient),
                review_url=review_url,
                error=msg,
            )

        email_msg = EmailMessage()
        email_msg["Subject"] = subject
        email_msg["From"] = sender
        email_msg["To"] = recipient
        email_msg.set_content(body)

        try:
            with smtplib.SMTP(self.settings.smtp_host, self.settings.smtp_port, timeout=15) as server:
                server.ehlo()
                if self.settings.smtp_use_tls:
                    server.starttls()
                    server.ehlo()
                server.login(username, password)
                refused = server.send_message(email_msg)
            if refused:
                msg = f"SMTP server refused recipient ({len(refused)} refused)."
                logger.error("HITL SMTP recipient refused for review_id=%s: %s", review_id, msg)
                return EmailDeliveryResult(
                    status="FAILED",
                    recipient_masked=_mask_email(recipient),
                    review_url=review_url,
                    error=msg,
                )
            logger.info(
                "SMTP server accepted HITL email for review_id=%s to=%s via %s:%s",
                review_id,
                _mask_email(recipient),
                self.settings.smtp_host,
                self.settings.smtp_port,
                extra={"event": "hitl_email_sent"},
            )
            return EmailDeliveryResult(
                status="SENT",
                recipient_masked=_mask_email(recipient),
                review_url=review_url,
            )
        except Exception as exc:
            err = scrub_text(f"SMTP delivery error ({type(exc).__name__})")
            logger.error(
                "HITL SMTP email failed for review_id=%s: %s",
                review_id,
                err,
                extra={"event": "hitl_email_failed", "error_type": type(exc).__name__},
            )
            return EmailDeliveryResult(
                status="FAILED",
                recipient_masked=_mask_email(recipient),
                review_url=review_url,
                error=err,
            )

    def list_simulated_emails(self, limit: int = 20) -> list[dict]:
        """Read recent simulated outbox messages for local end-to-end testing."""
        outbox_path = self.settings.resolved_simulated_email_path()
        if not outbox_path.exists():
            return []
        lines = outbox_path.read_text(encoding="utf-8").splitlines()
        entries: list[dict] = []
        for line in reversed(lines):
            if not line.strip():
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            if len(entries) >= limit:
                break
        return entries
