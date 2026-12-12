"""End-to-end tests for token-protected Human-in-the-Loop (HITL) review & email alerts."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from routewise.api.routes import create_app
from routewise.config import Settings


def test_hitl_full_approval_and_rejection_lifecycle_with_token_protection(api_client):
    # 1. Trigger a review via fictional high-value chilled milk excursion + storm shipment SHP-2026-1001
    r1 = api_client.post(
        "/api/v1/chat",
        json={
            "message": "Assess cold-chain risk, weather, and compliance SOPs for milk shipment SHP-2026-1001.",
            "tenant_id": "tenant-acme",
            "user_id": "alice-ops",
            "bypass_cache": True,
        },
    )
    assert r1.status_code == 200
    hitl = r1.json()["hitl"]
    assert hitl["requires_review"] is True
    rev_id = hitl["review_id"]
    assert rev_id.startswith("rev-")
    assert hitl["email_status"] == "SIMULATED"

    # 2. Verify simulated reviewer email contains review ID + URL, and NO sensitive shipment figures
    outbox = api_client.get("/api/v1/reviews/simulated-emails?tenant_id=tenant-acme").json()
    mail = next(m for m in outbox["emails"] if m["review_id"] == rev_id)
    assert rev_id in mail["body"]
    assert mail["review_url"] in mail["body"]
    assert "SHP-2026-1001" not in mail["body"]
    assert "285,000" not in mail["body"]
    token = mail["approval_token"]

    # 3. While PENDING_REVIEW, public status hides the unapproved draft answer
    pub_pending = api_client.get(f"/api/v1/reviews/{rev_id}/status?tenant_id=tenant-acme").json()
    assert pub_pending["status"] == "PENDING_REVIEW"
    assert pub_pending["approved_answer"] is None

    # 4. Guessing a review ID with a wrong token is blocked (403) on inspect & decision
    bad_inspect = api_client.get(
        f"/api/v1/reviews/{rev_id}/inspect?tenant_id=tenant-acme",
        headers={"X-Reviewer-Token": "guessed-bad-token-9999"},
    )
    assert bad_inspect.status_code == 403

    bad_decide = api_client.post(
        f"/api/v1/reviews/{rev_id}/decision?tenant_id=tenant-acme",
        json={"decision": "APPROVED", "approval_token": "guessed-bad-token-9999"},
    )
    assert bad_decide.status_code == 403

    # 5. Valid token allows inspection and approval; public status then releases approved answer
    good_inspect = api_client.get(
        f"/api/v1/reviews/{rev_id}/inspect?tenant_id=tenant-acme",
        headers={"X-Reviewer-Token": token},
    )
    assert good_inspect.status_code == 200
    assert good_inspect.json()["review_id"] == rev_id

    approved = api_client.post(
        f"/api/v1/reviews/{rev_id}/decision?tenant_id=tenant-acme",
        json={
            "decision": "APPROVED",
            "approval_token": token,
            "reviewer_note": "Confirmed milk thermograph audit and Rotterdam storm plan.",
        },
    )
    assert approved.status_code == 200
    assert approved.json()["status"] == "APPROVED"

    pub_approved = api_client.get(f"/api/v1/reviews/{rev_id}/status?tenant_id=tenant-acme").json()
    assert pub_approved["status"] == "APPROVED"
    assert pub_approved["approved_answer"] is not None
    assert "SHP-2026-1001" in pub_approved["approved_answer"]
    assert "Confirmed milk thermograph" in pub_approved["reviewer_note"]

    # 6. Replaying the token after a decision is blocked (409 Conflict)
    replay = api_client.post(
        f"/api/v1/reviews/{rev_id}/decision?tenant_id=tenant-acme",
        json={"decision": "REJECTED", "approval_token": token},
    )
    assert replay.status_code == 409


def test_hitl_rejected_review_keeps_draft_hidden(api_client):
    r = api_client.post(
        "/api/v1/chat",
        json={
            "message": "Check shipment SHP-2026-1002 status and customs hold.",
            "tenant_id": "tenant-acme",
            "user_id": "alice-ops",
            "bypass_cache": True,
        },
    )
    assert r.status_code == 200
    rev_id = r.json()["hitl"]["review_id"]
    outbox = api_client.get("/api/v1/reviews/simulated-emails?tenant_id=tenant-acme").json()
    token = next(m["approval_token"] for m in outbox["emails"] if m["review_id"] == rev_id)

    rej = api_client.post(
        f"/api/v1/reviews/{rev_id}/decision?tenant_id=tenant-acme",
        json={
            "decision": "REJECTED",
            "approval_token": token,
            "reviewer_note": "Needs updated veterinary health certificate from dairy plant first.",
        },
    )
    assert rej.status_code == 200
    pub = api_client.get(f"/api/v1/reviews/{rev_id}/status?tenant_id=tenant-acme").json()
    assert pub["status"] == "REJECTED"
    assert pub["approved_answer"] is None
    assert "veterinary" in pub["reviewer_note"]


def test_hitl_smtp_failure_is_graceful_and_preserves_review_item(tmp_path: Path):
    """If SMTP cannot send (missing credentials), chat still succeeds and review stays PENDING_REVIEW."""
    import json

    creds_json = tmp_path / "creds.json"
    settings = Settings(
        app_env="local",
        storage_backend="sqlite",
        sqlite_db_path=str(tmp_path / "smtp_fail.db"),
        vector_store_backend="local",
        local_vector_index_path=str(tmp_path / "smtp_fail_vec.json"),
        cache_backend="memory",
        llm_provider="demo",
        langsmith_tracing=False,
        reviewer_email="reviewer-test@example.invalid",
        email_provider="smtp",
        smtp_username="your_smtp_sender_email_here",
        smtp_password="your_smtp_app_password_here",
        local_auth_required=True,
        local_creds_json_path=str(creds_json),
        local_creds_txt_path=str(tmp_path / "creds.txt"),
    )
    app = create_app(settings=settings, auto_bootstrap=True)
    with TestClient(app) as client:
        creds = json.loads(creds_json.read_text(encoding="utf-8"))
        tok = client.post(
            "/api/v1/auth/login",
            json={"username": "user1", "password": creds["user1"]},
        ).json()["session_token"]
        resp = client.post(
            "/api/v1/chat",
            json={"message": "Assess risk and weather for shipment SHP-2026-1001."},
            headers={"Authorization": f"Bearer {tok}"},
        )
        assert resp.status_code == 200
        hitl = resp.json()["hitl"]
        assert hitl["requires_review"] is True
        assert hitl["status"] == "PENDING_REVIEW"
        assert hitl["email_status"] == "FAILED"
        assert "SMTP credentials" in hitl["email_error"]

        # Public status endpoint also exposes honest email_status and email_error (never claims SENT)
        pub = client.get(
            f"/api/v1/reviews/{hitl['review_id']}/status",
            headers={"Authorization": f"Bearer {tok}"},
        )
        assert pub.status_code == 200
        assert pub.json()["email_status"] == "FAILED"
        assert "SMTP credentials" in pub.json()["email_error"]
