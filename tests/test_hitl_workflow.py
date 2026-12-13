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

    # 2. Ordinary demo user (user1) is blocked (403) from reviewer outbox & review queue
    assert api_client.get("/api/v1/reviews?tenant_id=tenant-acme").status_code == 403
    assert api_client.get("/api/v1/reviews/simulated-emails?tenant_id=tenant-acme").status_code == 403

    # Authorized admin retrieves the simulated reviewer email (NO sensitive shipment figures)
    outbox = api_client.get(
        "/api/v1/reviews/simulated-emails?tenant_id=tenant-acme",
        headers=api_client.admin_headers,
    ).json()
    mail = next(m for m in outbox["emails"] if m["review_id"] == rev_id)
    assert rev_id in mail["body"]
    assert mail["review_url"] in mail["body"]
    assert "SHP-2026-1001" not in mail["body"]
    assert "285,000" not in mail["body"]
    token = mail["approval_token"]

    # 3. While PENDING_REVIEW, owning user's public status hides the unapproved draft answer
    pub_pending = api_client.get(f"/api/v1/reviews/{rev_id}/status?tenant_id=tenant-acme").json()
    assert pub_pending["status"] == "PENDING_REVIEW"
    assert pub_pending["approved_answer"] is None

    # 4a. Unauthenticated caller WITH the valid link token is rejected (401) — link alone is not enough
    unauth_inspect = api_client.get(
        f"/api/v1/reviews/{rev_id}/inspect?tenant_id=tenant-acme",
        headers={"Authorization": "", "X-Reviewer-Token": token},
    )
    assert unauth_inspect.status_code == 401
    unauth_decide = api_client.post(
        f"/api/v1/reviews/{rev_id}/decision?tenant_id=tenant-acme",
        headers={"Authorization": ""},
        json={"decision": "APPROVED", "approval_token": token},
    )
    assert unauth_decide.status_code == 401

    # 4b. Ordinary demo user (user1) WITH the valid link token is rejected (403)
    user_inspect = api_client.get(
        f"/api/v1/reviews/{rev_id}/inspect?tenant_id=tenant-acme",
        headers={"X-Reviewer-Token": token},
    )
    assert user_inspect.status_code == 403
    user_decide = api_client.post(
        f"/api/v1/reviews/{rev_id}/decision?tenant_id=tenant-acme",
        json={"decision": "APPROVED", "approval_token": token},
    )
    assert user_decide.status_code == 403

    # 4c. Guessing a review ID with a wrong token is blocked (403) even for admin
    bad_inspect = api_client.get(
        f"/api/v1/reviews/{rev_id}/inspect?tenant_id=tenant-acme",
        headers={**api_client.admin_headers, "X-Reviewer-Token": "guessed-bad-token-9999"},
    )
    assert bad_inspect.status_code == 403

    bad_decide = api_client.post(
        f"/api/v1/reviews/{rev_id}/decision?tenant_id=tenant-acme",
        headers=api_client.admin_headers,
        json={"decision": "APPROVED", "approval_token": "guessed-bad-token-9999"},
    )
    assert bad_decide.status_code == 403

    # 5. Authorized admin + valid token allows inspection and approval; records decided_by & decided_at
    good_inspect = api_client.get(
        f"/api/v1/reviews/{rev_id}/inspect?tenant_id=tenant-acme",
        headers={**api_client.admin_headers, "X-Reviewer-Token": token},
    )
    assert good_inspect.status_code == 200
    assert good_inspect.json()["review_id"] == rev_id

    approved = api_client.post(
        f"/api/v1/reviews/{rev_id}/decision?tenant_id=tenant-acme",
        headers=api_client.admin_headers,
        json={
            "decision": "APPROVED",
            "approval_token": token,
            "reviewer_note": "Confirmed milk thermograph audit and Rotterdam storm plan.",
        },
    )
    assert approved.status_code == 200
    assert approved.json()["status"] == "APPROVED"
    assert approved.json()["decided_by"] == "admin"
    assert approved.json()["decided_at"] != ""

    # Owning user (user1) sees APPROVED + approved answer + who decided
    pub_approved = api_client.get(f"/api/v1/reviews/{rev_id}/status?tenant_id=tenant-acme").json()
    assert pub_approved["status"] == "APPROVED"
    assert pub_approved["approved_answer"] is not None
    assert "SHP-2026-1001" in pub_approved["approved_answer"]
    assert "Confirmed milk thermograph" in pub_approved["reviewer_note"]
    assert pub_approved["decided_by"] == "admin"
    assert pub_approved["decided_at"] != ""

    # Another demo user (user2) cannot read user1's review status or approved answer (404)
    u2_login = api_client.post(
        "/api/v1/auth/login",
        json={"username": "user2", "password": api_client.dev_passwords["user2"]},
    )
    u2_hdr = {"Authorization": f"Bearer {u2_login.json()['session_token']}"}
    assert api_client.get(f"/api/v1/reviews/{rev_id}/status", headers=u2_hdr).status_code == 404

    # 6. Replaying the token after a decision is blocked (409 Conflict)
    replay = api_client.post(
        f"/api/v1/reviews/{rev_id}/decision?tenant_id=tenant-acme",
        headers=api_client.admin_headers,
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
    outbox = api_client.get(
        "/api/v1/reviews/simulated-emails?tenant_id=tenant-acme",
        headers=api_client.admin_headers,
    ).json()
    token = next(m["approval_token"] for m in outbox["emails"] if m["review_id"] == rev_id)

    rej = api_client.post(
        f"/api/v1/reviews/{rev_id}/decision?tenant_id=tenant-acme",
        headers=api_client.admin_headers,
        json={
            "decision": "REJECTED",
            "approval_token": token,
            "reviewer_note": "Needs updated veterinary health certificate from dairy plant first.",
        },
    )
    assert rej.status_code == 200
    assert rej.json()["decided_by"] == "admin"
    assert rej.json()["decided_at"] != ""
    pub = api_client.get(f"/api/v1/reviews/{rev_id}/status?tenant_id=tenant-acme").json()
    assert pub["status"] == "REJECTED"
    assert pub["approved_answer"] is None
    assert "veterinary" in pub["reviewer_note"]
    assert pub["decided_by"] == "admin"


def test_extra_trusted_reviewer_account_can_approve_without_admin_password(tmp_path: Path):
    """Adding EXTRA_REVIEWERS_JSON creates a separate reviewer account with role='reviewer'."""
    settings = Settings(
        app_env="local",
        storage_backend="sqlite",
        sqlite_db_path=str(tmp_path / "extra_rev.db"),
        vector_store_backend="local",
        local_vector_index_path=str(tmp_path / "extra_rev_idx.json"),
        cache_backend="memory",
        llm_provider="demo",
        weather_provider="mock",
        web_search_provider="mock",
        email_provider="simulated",
        reviewer_email="ntifang@gmail.com",
        simulated_email_log_path=str(tmp_path / "sim_extra.jsonl"),
        local_creds_json_path=str(tmp_path / "creds.json"),
        local_creds_txt_path=str(tmp_path / "creds.txt"),
        local_jwt_secret_path=str(tmp_path / "jwt.key"),
        extra_reviewers_json='{"reviewer2": "TrustedRev-Unique-99!"}',
    )
    app = create_app(settings=settings, auto_bootstrap=True)
    with TestClient(app) as client:
        import json

        creds = json.loads((tmp_path / "creds.json").read_text(encoding="utf-8"))
        u1 = client.post("/api/v1/auth/login", json={"username": "user1", "password": creds["user1"]})
        u1_hdr = {"Authorization": f"Bearer {u1.json()['session_token']}"}
        chat = client.post(
            "/api/v1/chat",
            headers=u1_hdr,
            json={"message": "Assess milk shipment SHP-2026-1001 cold-chain risk.", "bypass_cache": True},
        )
        rev_id = chat.json()["hitl"]["review_id"]

        rev_login = client.post(
            "/api/v1/auth/login",
            json={"username": "reviewer2", "password": "TrustedRev-Unique-99!"},
        )
        assert rev_login.status_code == 200
        assert rev_login.json()["user"]["role"] == "reviewer"
        rev_hdr = {"Authorization": f"Bearer {rev_login.json()['session_token']}"}

        outbox = client.get("/api/v1/reviews/simulated-emails", headers=rev_hdr).json()
        tok = next(m["approval_token"] for m in outbox["emails"] if m["review_id"] == rev_id)

        dec = client.post(
            f"/api/v1/reviews/{rev_id}/decision?tenant_id=tenant-acme",
            headers=rev_hdr,
            json={"decision": "APPROVED", "approval_token": tok, "reviewer_note": "Verified by reviewer2."},
        )
        assert dec.status_code == 200
        assert dec.json()["decided_by"] == "reviewer2"
        assert dec.json()["decided_at"] != ""


def test_admin_portal_decision_for_user2_without_user2_password(api_client):
    """Admin can find and decide user2's pending review via /admin-decision; ordinary users are blocked."""
    u2 = api_client.post(
        "/api/v1/auth/login",
        json={"username": "user2", "password": api_client.dev_passwords["user2"]},
    )
    u2_hdr = {"Authorization": f"Bearer {u2.json()['session_token']}"}
    u3 = api_client.post(
        "/api/v1/auth/login",
        json={"username": "user3", "password": api_client.dev_passwords["user3"]},
    )
    u3_hdr = {"Authorization": f"Bearer {u3.json()['session_token']}"}

    # 1. user2 triggers pending human review (SHP-2026-1003)
    chat = api_client.post(
        "/api/v1/chat",
        headers=u2_hdr,
        json={
            "message": "Assess the cold-chain risk, compliance SOP rules, and port weather for yoghurt shipment SHP-2026-1003.",
            "bypass_cache": True,
        },
    )
    assert chat.status_code == 200
    rev_id = chat.json()["hitl"]["review_id"]
    assert rev_id

    # 2. Unauthenticated -> 401; ordinary users (user2 & user3) -> 403
    assert api_client.post(
        f"/api/v1/reviews/{rev_id}/admin-decision?tenant_id=tenant-acme",
        headers={"Authorization": ""},
        json={"decision": "APPROVED"},
    ).status_code == 401
    assert api_client.post(
        f"/api/v1/reviews/{rev_id}/admin-decision?tenant_id=tenant-acme",
        headers=u2_hdr,
        json={"decision": "APPROVED"},
    ).status_code == 403
    assert api_client.post(
        f"/api/v1/reviews/{rev_id}/admin-decision?tenant_id=tenant-acme",
        headers=u3_hdr,
        json={"decision": "APPROVED"},
    ).status_code == 403

    # 3. Admin finds user2's pending review in GET /api/v1/reviews and approves it
    revs = api_client.get("/api/v1/reviews", headers=api_client.admin_headers).json()
    match = next(r for r in revs if r["review_id"] == rev_id)
    assert match["user_id"] == "user2"
    assert match["status"] == "PENDING_REVIEW"

    dec = api_client.post(
        f"/api/v1/reviews/{rev_id}/admin-decision?tenant_id=tenant-acme",
        headers=api_client.admin_headers,
        json={"decision": "APPROVED", "reviewer_note": "Approved from Admin Review Portal."},
    )
    assert dec.status_code == 200
    assert dec.json()["status"] == "APPROVED"
    assert dec.json()["decided_by"] == "admin"
    assert dec.json()["decided_at"] != ""

    # 4. Replay blocked (409)
    assert api_client.post(
        f"/api/v1/reviews/{rev_id}/admin-decision?tenant_id=tenant-acme",
        headers=api_client.admin_headers,
        json={"decision": "REJECTED"},
    ).status_code == 409

    # 5. user2 sees APPROVED + approved answer; user3 is denied (404)
    pub_u2 = api_client.get(f"/api/v1/reviews/{rev_id}/status", headers=u2_hdr).json()
    assert pub_u2["status"] == "APPROVED"
    assert pub_u2["approved_answer"] is not None
    assert "SHP-2026-1003" in pub_u2["approved_answer"]
    assert pub_u2["decided_by"] == "admin"
    assert api_client.get(f"/api/v1/reviews/{rev_id}/status", headers=u3_hdr).status_code == 404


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
