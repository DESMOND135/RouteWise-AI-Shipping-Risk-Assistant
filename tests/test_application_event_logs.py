"""Tests for `application_logs`: event categories, secret exclusion, RBAC, retention, and Neon outage resilience."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from fastapi.testclient import TestClient

from routewise.api.routes import create_app
from routewise.config import Settings
from routewise.observability.event_logger import ApplicationEventLogger
from routewise.storage.database import DatabaseManager


class _RecordCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _load_creds(settings: Settings) -> dict[str, str]:
    return json.loads(Path(settings.local_creds_json_path).read_text(encoding="utf-8"))


def test_selected_events_recorded_across_auth_guardrail_tool_hitl_and_api(
    test_settings: Settings, tmp_path: Path, monkeypatch
):
    cfg = test_settings.model_copy(
        update={
            "sqlite_db_path": str(tmp_path / "app_events.db"),
            "local_vector_index_path": str(tmp_path / "vec.json"),
            "db_event_logging_enabled": True,
            "db_event_log_retention_days": 30,
        }
    )
    app = create_app(settings=cfg, auto_bootstrap=True)
    with TestClient(app, raise_server_exceptions=False) as client:
        creds = _load_creds(cfg)

        # 1. Unknown user failed login -> tenant_id and user_id omitted where not verified
        r_unk = client.post(
            "/api/v1/auth/login",
            json={"username": "ghostuser", "password": "BadPassword-123!"},
        )
        assert r_unk.status_code == 401

        # 2. Known user invalid password -> user_id recorded, password NEVER stored
        bad_pw = "WrongSecretPassword-778899!"
        r_bad = client.post(
            "/api/v1/auth/login",
            json={"username": "user1", "password": bad_pw},
        )
        assert r_bad.status_code == 401

        # 3. Unauthorized unauthenticated API call -> auth_unauthorized (401)
        r_unauth = client.get("/api/v1/shipments")
        assert r_unauth.status_code == 401

        # 4. Successful logins for user1 and admin
        u1_tok = client.post(
            "/api/v1/auth/login",
            json={"username": "user1", "password": creds["user1"]},
        ).json()["session_token"]
        admin_tok = client.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": creds["admin"]},
        ).json()["session_token"]
        u1_hdr = {"Authorization": f"Bearer {u1_tok}"}
        admin_hdr = {"Authorization": f"Bearer {admin_tok}"}

        # 5. Guardrail input block (prohibited shipment deletion)
        private_blocked_msg = "Please delete shipment SHP-2026-1004 from the private ledger immediately"
        r_grd = client.post("/api/v1/chat", json={"message": private_blocked_msg}, headers=u1_hdr)
        assert r_grd.status_code == 200
        assert "shipment_write_attempt" in r_grd.json()["guardrails"]["input_flags"]

        # 6. Human-review creation + admin decision
        r_hitl = client.post(
            "/api/v1/chat",
            json={"message": "Assess cold-chain risk for shipment SHP-2026-1001.", "bypass_cache": True},
            headers=u1_hdr,
        ).json()
        assert r_hitl["hitl"]["requires_review"] is True
        rev_id = r_hitl["hitl"]["review_id"]

        r_dec = client.post(
            f"/api/v1/reviews/{rev_id}/admin-decision",
            json={"decision": "APPROVED", "reviewer_note": "Cold-chain protocol verified."},
            headers=admin_hdr,
        )
        assert r_dec.status_code == 200

        # 7. Simulated tool failure -> tool_error logged
        def _failing_weather(*_a, **_kw):
            raise RuntimeError("Upstream marine weather feed unreachable")

        monkeypatch.setattr(app.state.container.orchestrator.weather_tool, "run", _failing_weather)
        r_tool = client.post(
            "/api/v1/chat",
            json={"message": "Check marine storm weather forecast in Rotterdam.", "bypass_cache": True},
            headers=u1_hdr,
        )
        assert r_tool.status_code == 200

        # 8. API validation error (400) and logout
        r_val = client.post(
            "/api/v1/shipments/INVALID$ID!/invalidate-cache",
            headers=u1_hdr,
        )
        assert r_val.status_code == 400
        assert client.post("/api/v1/auth/logout", headers=u1_hdr).status_code == 200

        app.state.container.event_logger.flush(timeout=3.0)
        res = client.get("/api/v1/admin/logs?limit=100", headers=admin_hdr)
        assert res.status_code == 200
        logs = res.json()["logs"]

        types = {row["event_type"] for row in logs}
        assert "auth_login_failed" in types
        assert "auth_login_success" in types
        assert "auth_logout" in types
        assert "auth_unauthorized" in types
        assert "guardrail_input_blocked" in types
        assert "hitl_review_created" in types
        assert "hitl_review_decided" in types
        assert "tool_error" in types
        assert "api_validation_error" in types

        # Unknown user login has NULL tenant_id & user_id; authenticated events include them
        unk_rows = [
            row
            for row in logs
            if row["event_type"] == "auth_login_failed"
            and row["details"].get("reason") == "unknown_username"
        ]
        assert unk_rows and unk_rows[0]["tenant_id"] is None and unk_rows[0]["user_id"] is None

        # Never store passwords, tokens, or raw private prompts in application_logs
        serialized_all = json.dumps(logs)
        assert bad_pw not in serialized_all
        assert creds["user1"] not in serialized_all
        assert u1_tok not in serialized_all
        assert admin_tok not in serialized_all
        assert private_blocked_msg not in serialized_all


def test_event_logger_strips_secrets_tokens_db_urls_and_private_conversation_fields(
    test_settings: Settings, tmp_path: Path
):
    cfg = test_settings.model_copy(
        update={"sqlite_db_path": str(tmp_path / "scrub_logs.db")}
    )
    db = DatabaseManager(cfg)
    db.init_schema()
    ev = ApplicationEventLogger(db=db, settings=cfg)
    try:
        ev.record(
            event_category="api",
            event_type="api_error_test",
            severity="ERROR",
            request_id="req-scrub-1",
            message=(
                "Error connecting to postgresql://neondb_owner:MyNeonSecret99@ep-host.neon.tech/neondb "
                "with key gsk_1234567890abcdefghij and jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyMSJ9.signature123"
            ),
            details={
                "password": "PlaintextPasswordShouldBeDropped",
                "session_token": "SessionTokenShouldBeDropped",
                "api_key": "gsk_1234567890abcdefghij",
                "database_url": "postgresql://neondb_owner:MyNeonSecret99@ep-host.neon.tech/neondb",
                "question": "Private user question about confidential contract",
                "draft_answer": "Private assistant answer that must not be logged",
                "content": "Private message content",
                "safe_field": "status=503",
                "contact": "analyst@example.com",
            },
        )
        assert ev.flush(timeout=3.0) is True
        rows = ev.list_events(limit=10)
        assert len(rows) == 1
        dumped = json.dumps(rows[0])

        assert "MyNeonSecret99" not in dumped
        assert "gsk_1234567890abcdefghij" not in dumped
        assert "eyJhbGciOiJIUzI1NiJ9" not in dumped
        assert "PlaintextPasswordShouldBeDropped" not in dumped
        assert "SessionTokenShouldBeDropped" not in dumped
        assert "Private user question" not in dumped
        assert "Private assistant answer" not in dumped
        assert "Private message content" not in dumped
        assert "analyst@example.com" not in dumped
        assert rows[0]["details"] == {"safe_field": "status=503", "contact": "[REDACTED_EMAIL]"}
    finally:
        ev.stop()


def test_admin_only_rbac_and_readonly_isolation_on_application_logs(
    test_settings: Settings, tmp_path: Path
):
    cfg = test_settings.model_copy(
        update={
            "sqlite_db_path": str(tmp_path / "rbac_logs.db"),
            "local_vector_index_path": str(tmp_path / "rbac_vec.json"),
            "extra_reviewers_json": json.dumps({"reviewer2": "StrongReviewerPass-2026!"}),
        }
    )
    app = create_app(settings=cfg, auto_bootstrap=True)
    with TestClient(app, raise_server_exceptions=False) as client:
        creds = _load_creds(cfg)

        # 1. Unauthenticated -> 401
        assert client.get("/api/v1/admin/logs").status_code == 401
        assert client.post("/api/v1/admin/logs/cleanup").status_code == 401

        # 2. Ordinary user -> 403
        u1_tok = client.post(
            "/api/v1/auth/login",
            json={"username": "user1", "password": creds["user1"]},
        ).json()["session_token"]
        assert client.get("/api/v1/admin/logs", headers={"Authorization": f"Bearer {u1_tok}"}).status_code == 403
        assert (
            client.post("/api/v1/admin/logs/cleanup", headers={"Authorization": f"Bearer {u1_tok}"}).status_code
            == 403
        )

        # 3. Non-admin reviewer -> 403 (application_logs are strictly admin-only)
        rev_tok = client.post(
            "/api/v1/auth/login",
            json={"username": "reviewer2", "password": "StrongReviewerPass-2026!"},
        ).json()["session_token"]
        assert client.get("/api/v1/admin/logs", headers={"Authorization": f"Bearer {rev_tok}"}).status_code == 403

        # 4. Admin -> 200, and forbidden attempts are recorded in application_logs
        admin_tok = client.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": creds["admin"]},
        ).json()["session_token"]
        app.state.container.event_logger.flush(timeout=2.0)
        ok_resp = client.get(
            "/api/v1/admin/logs?event_type=auth_forbidden",
            headers={"Authorization": f"Bearer {admin_tok}"},
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json()["count"] >= 2

        # 5. Read-only shipment connection cannot write to application_logs
        with app.state.container.db.readonly_shipment_connection() as ro_conn:
            try:
                app.state.container.db.execute_write(
                    ro_conn, "DELETE FROM application_logs"
                )
                wrote = True
            except Exception:
                wrote = False
        assert wrote is False


def test_configurable_retention_and_cleanup_only_touches_application_logs(
    test_settings: Settings, tmp_path: Path
):
    cfg = test_settings.model_copy(
        update={
            "sqlite_db_path": str(tmp_path / "ret_logs.db"),
            "db_event_log_retention_days": 15,
        }
    )
    db = DatabaseManager(cfg)
    db.init_schema()

    # Create one short-lived logger (0.05s retention) and one normal 15-day logger
    short_logger = ApplicationEventLogger(db=db, settings=cfg, retention_seconds_override=0.05)
    long_logger = ApplicationEventLogger(db=db, settings=cfg)
    try:
        short_logger.record(
            event_category="auth",
            event_type="expiring_event",
            severity="INFO",
            message="Temporary event",
        )
        long_logger.record(
            event_category="auth",
            event_type="retained_event",
            severity="INFO",
            message="15-day retained event",
        )
        short_logger.flush(timeout=2.0)
        long_logger.flush(timeout=2.0)
        time.sleep(0.09)

        # Expired event is excluded from queries immediately even before cleanup
        active_before = long_logger.list_events(limit=20)
        assert [r["event_type"] for r in active_before] == ["retained_event"]

        # Safe cleanup deletes ONLY the 1 expired row in application_logs
        removed = long_logger.cleanup_expired()
        assert removed == 1
        active_after = long_logger.list_events(limit=20)
        assert len(active_after) == 1
        assert active_after[0]["event_type"] == "retained_event"
    finally:
        short_logger.stop()
        long_logger.stop()


def test_simulated_neon_connection_failure_is_non_blocking_and_preserves_stdout_logs(
    test_settings: Settings, tmp_path: Path
):
    cfg = test_settings.model_copy(
        update={"sqlite_db_path": str(tmp_path / "outage_logs.db")}
    )
    db = DatabaseManager(cfg)
    db.init_schema()
    ev = ApplicationEventLogger(db=db, settings=cfg)

    @contextmanager
    def _slow_failing_neon(connect_timeout: int = 2):
        time.sleep(0.35)
        raise sqlite3.OperationalError(
            "timeout connecting to postgresql://neondb_owner:TopSecretNeonPw@ep-broken.neon.tech/neondb"
        )
        yield

    db.write_connection = _slow_failing_neon  # type: ignore[method-assign]

    cap = _RecordCapture()
    ev_stdout_logger = logging.getLogger("routewise.observability.event_logger")
    ev_stdout_logger.addHandler(cap)
    try:
        t0 = time.perf_counter()
        enqueued = ev.record(
            event_category="guardrail",
            event_type="guardrail_input_blocked",
            severity="WARNING",
            request_id="req-neon-down",
            tenant_id="tenant-acme",
            user_id="user1",
            message="Input blocked while Neon DB is unreachable.",
            details={"flags": ["prompt_injection_suspected"]},
            emit_to_stdout=True,
        )
        caller_elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # 1. Caller returns immediately (< 50 ms) even though simulated Neon blocks 350 ms + raises!
        assert enqueued is True
        assert caller_elapsed_ms < 100.0

        # 2. Wait for background worker attempt to complete -> no crash, failure counted
        assert ev.flush(timeout=2.0) is True
        assert ev.write_failure_count >= 1

        # 3. Operational event WAS still emitted to stdout (Render Logs), and zero DB credentials leaked
        messages = [r.getMessage() for r in cap.records]
        assert any("Input blocked while Neon DB is unreachable." in m for m in messages)
        assert any("Database application_logs write failed" in m for m in messages)
        for m in messages:
            assert "TopSecretNeonPw" not in m
    finally:
        ev_stdout_logger.removeHandler(cap)
        ev.stop()
