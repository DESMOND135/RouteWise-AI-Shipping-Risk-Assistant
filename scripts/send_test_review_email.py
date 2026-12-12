"""Send one test Human-in-the-Loop reviewer email using the local `.env` configuration.

Reports honestly whether the SMTP server accepted the message (does NOT claim inbox
delivery beyond SMTP acceptance), or clearly reports if `EMAIL_PROVIDER=simulated`
or SMTP credentials are missing/rejected.

Usage:
    python scripts/send_test_review_email.py
"""

from __future__ import annotations

import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from routewise.config import Settings
from routewise.hitl.notifier import ReviewEmailNotifier


def main() -> None:
    settings = Settings()
    notifier = ReviewEmailNotifier(settings)
    test_review_id = f"rev-test-{secrets.token_hex(4)}"
    test_token = secrets.token_urlsafe(16)

    result = notifier.notify_reviewer(
        review_id=test_review_id,
        tenant_id="tenant-acme",
        reasons=[
            "FICTIONAL TEST ALERT: Chilled Pasteurized Whole Milk reefer temperature excursion check"
        ],
        approval_token=test_token,
    )

    print("=== RouteWise AI Reviewer Email Test ===")
    print(f"Configured EMAIL_PROVIDER : {settings.email_provider}")
    print(f"Configured SMTP_HOST      : {settings.smtp_host}:{settings.smtp_port} (TLS={settings.smtp_use_tls})")
    print(f"Configured REVIEWER_EMAIL : {result.recipient_masked}")
    print(f"Result Status             : {result.status}")
    if result.status == "SENT":
        print(
            "Outcome                   : SMTP server ACCEPTED the test notification for handoff. "
            "(Please check your inbox/spam folder to confirm end-to-end delivery.)"
        )
    elif result.status == "SIMULATED":
        print(
            "Outcome                   : SIMULATED ONLY — no real email was sent. "
            "Set EMAIL_PROVIDER=smtp, SMTP_USERNAME, SMTP_PASSWORD (App Password), and "
            "SMTP_FROM_EMAIL in your local .env, then re-run this script."
        )
    else:
        print(f"Outcome                   : NOT SENT ({result.error})")
        sys.exit(1)


if __name__ == "__main__":
    main()
