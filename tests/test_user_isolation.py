"""End-to-end tests for local-dev 4-user login, server-side sessions, and strict conversation isolation.

Verifies:
1. All 4 fictional accounts (`user1`, `user2`, `user3`, `user4`) have distinct passwords
   stored as salted PBKDF2 hashes (not plaintext) in `local_users`.
2. Wrong passwords and unauthenticated requests are rejected (`HTTP 401`).
3. Backend verifies the server-side session token and IGNORES spoofed `user_id`/`tenant_id`
   supplied in the request body or query parameters.
4. Full 4-user isolation sequence (API + Streamlit UI `AppTest`):
   - `user1` logs in and asks Q1.
   - Log out -> `user2` logs in: `user1`'s chat MUST NOT be visible (empty chat) -> asks Q2.
   - Repeat for `user3` (asks Q3) and `user4` (asks Q4, in `tenant-globex`).
   - Log back in as each of `user1`, `user2`, `user3`, `user4` and confirm ONLY their own
     saved conversation appears.
   - `user2` attempting to access `user1`'s `conversation_id` via GET, POST /chat, or
     POST /chat/stream is explicitly DENIED (`HTTP 403 Forbidden`).
   - Logged-out session token is revoked and rejected (`HTTP 401`).
"""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch
from urllib.parse import urlparse

import httpx
from streamlit.testing.v1 import AppTest


def _login(client, username: str, password: str) -> str:
    resp = client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": password},
        headers={"Authorization": ""},
    )
    assert resp.status_code == 200, f"Login failed for {username}: {resp.text}"
    return resp.json()["session_token"]


def test_local_auth_passwords_hashed_and_invalid_logins_rejected(api_client, container):
    creds = api_client.dev_passwords
    # Separate admin + 4 demo users exist with 5 distinct test passwords
    assert set(creds.keys()) == {"admin", "user1", "user2", "user3", "user4"}
    assert len(set(creds.values())) == 5

    # Passwords must NEVER be stored in plaintext in the database
    with container.db.write_connection() as conn:
        rows = container.db.execute_fetchall(
            conn, "SELECT username, password_salt, password_hash FROM local_users"
        )
    assert len(rows) == 5
    for r in rows:
        assert r["password_salt"]
        assert r["password_hash"] != creds.get(r["username"])
        assert len(r["password_hash"]) == 64  # SHA-256 PBKDF2 hex digest

    # Wrong password rejected (401) for every account
    for uname in ("user1", "user2", "user3", "user4"):
        bad = api_client.post(
            "/api/v1/auth/login",
            json={"username": uname, "password": "definitely-wrong-password"},
            headers={"Authorization": ""},
        )
        assert bad.status_code == 401

    # Unauthenticated access to chat & conversations rejected (401)
    unauth_chat = api_client.post(
        "/api/v1/chat",
        json={"message": "Hello", "user_id": "user1", "tenant_id": "tenant-acme"},
        headers={"Authorization": ""},
    )
    assert unauth_chat.status_code == 401

    unauth_convs = api_client.get(
        "/api/v1/conversations",
        params={"user_id": "user1", "tenant_id": "tenant-acme"},
        headers={"Authorization": ""},
    )
    assert unauth_convs.status_code == 401


def test_four_users_full_api_isolation_spoof_rejection_and_logout(api_client):
    creds = api_client.dev_passwords
    prompts = {
        "user1": ("Check Pasteurized Whole Milk shipment SHP-2026-1001 status.", "SHP-2026-1001"),
        "user2": ("Check Greek Strained Yoghurt shipment SHP-2026-1003 status.", "SHP-2026-1003"),
        "user3": ("Check UHT Whole Milk shipment SHP-2026-1005 status.", "SHP-2026-1005"),
        "user4": ("Check Fresh Mozzarella Cheese shipment SHP-2026-2001 status.", "SHP-2026-2001"),
    }

    tokens: dict[str, str] = {}
    conv_ids: dict[str, str] = {}

    # Sequentially sign in as user1 -> user2 -> user3 -> user4
    for uname, (question, expected_marker) in prompts.items():
        tok = _login(api_client, uname, creds[uname])
        tokens[uname] = tok
        hdrs = {"Authorization": f"Bearer {tok}"}

        # Before asking anything, this user has NO visible conversations
        empty_list = api_client.get("/api/v1/conversations", headers=hdrs).json()
        assert empty_list == []

        # Ask this user's question (even if frontend tries to spoof user_id="user1", backend ignores it!)
        r = api_client.post(
            "/api/v1/chat",
            json={
                "message": question,
                "user_id": "user1",
                "tenant_id": "tenant-acme",
            },
            headers=hdrs,
        )
        assert r.status_code == 200
        body = r.json()
        conv_ids[uname] = body["conversation_id"]
        assert expected_marker in body["answer"]

    # Confirm all 4 users have distinct conversation IDs and ONLY see their own conversation
    assert len(set(conv_ids.values())) == 4
    for uname, (_, expected_marker) in prompts.items():
        hdrs = {"Authorization": f"Bearer {tokens[uname]}"}
        convs = api_client.get("/api/v1/conversations", headers=hdrs).json()
        assert [c["conversation_id"] for c in convs] == [conv_ids[uname]]

        detail = api_client.get(f"/api/v1/conversations/{conv_ids[uname]}", headers=hdrs)
        assert detail.status_code == 200
        assert detail.json()["user_id"] == uname
        msgs = [m["content"] for m in detail.json()["messages"]]
        assert any(expected_marker in m for m in msgs)
        for other_u, (_, other_marker) in prompts.items():
            if other_u != uname:
                assert all(other_marker not in m for m in msgs)

    # User 2 attempting to access User 1's conversation by ID MUST be denied (403 Forbidden)
    u2_hdrs = {"Authorization": f"Bearer {tokens['user2']}"}
    assert (
        api_client.get(
            f"/api/v1/conversations/{conv_ids['user1']}",
            params={"user_id": "user1", "tenant_id": "tenant-acme"},
            headers=u2_hdrs,
        ).status_code
        == 403
    )
    assert (
        api_client.post(
            "/api/v1/chat",
            json={
                "message": "Follow up on user1 chat",
                "conversation_id": conv_ids["user1"],
                "user_id": "user1",
                "tenant_id": "tenant-acme",
            },
            headers=u2_hdrs,
        ).status_code
        == 403
    )
    assert (
        api_client.post(
            "/api/v1/chat/stream",
            json={
                "message": "Stream hijack attempt",
                "conversation_id": conv_ids["user1"],
                "user_id": "user1",
                "tenant_id": "tenant-acme",
            },
            headers=u2_hdrs,
        ).status_code
        == 403
    )

    # Semantic cache must NOT leak user1's cached answer to user2
    r_u2_same_q = api_client.post(
        "/api/v1/chat",
        json={"message": prompts["user1"][0]},
        headers=u2_hdrs,
    )
    assert r_u2_same_q.status_code == 200
    assert r_u2_same_q.json()["cache_status"] == "MISS"

    # Logging out revokes user1's JWT so subsequent calls return 401
    u1_hdrs = {"Authorization": f"Bearer {tokens['user1']}"}
    lo = api_client.post("/api/v1/auth/logout", headers=u1_hdrs)
    assert lo.status_code == 200
    assert lo.json()["session_revoked"] is True
    assert api_client.get("/api/v1/auth/me", headers=u1_hdrs).status_code == 401
    assert api_client.get("/api/v1/conversations", headers=u1_hdrs).status_code == 401


def test_jwt_expiry_tampered_signature_and_production_mode_safety(tmp_path):
    """Verify expired JWTs, tampered JWTs, fail-fast missing secret, and hidden dev endpoints."""
    import json
    from datetime import timedelta

    import pytest
    from fastapi.testclient import TestClient

    from routewise.api.routes import create_app
    from routewise.config import Settings

    # 1. Production mode without JWT_SECRET_KEY must fail fast
    bad_prod = Settings(
        app_env="production",
        storage_backend="sqlite",
        sqlite_db_path=str(tmp_path / "bad_prod.db"),
        vector_store_backend="local",
        local_vector_index_path=str(tmp_path / "bad_prod_vec.json"),
        jwt_secret_key="",
    )
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
        with TestClient(create_app(settings=bad_prod, auto_bootstrap=True)):
            pass

    # 2. Production mode with explicit JWT_SECRET_KEY + DEMO_USER_PASSWORDS_JSON works cleanly
    demo_pws = {
        "user1": "DemoOnline-U1-9a4f!",
        "user2": "DemoOnline-U2-7c2b!",
        "user3": "DemoOnline-U3-5e8d!",
        "user4": "DemoOnline-U4-3f1a!",
    }
    prod_settings = Settings(
        app_env="production",
        storage_backend="sqlite",
        sqlite_db_path=str(tmp_path / "prod.db"),
        vector_store_backend="local",
        local_vector_index_path=str(tmp_path / "prod_vec.json"),
        cache_backend="memory",
        llm_provider="demo",
        langsmith_tracing=False,
        jwt_secret_key="a" * 48,
        jwt_expire_minutes=60,
        demo_user_passwords_json=json.dumps(demo_pws),
        local_creds_txt_path=str(tmp_path / "should_not_exist.txt"),
    )
    app = create_app(settings=prod_settings, auto_bootstrap=True)
    with TestClient(app) as client:
        # Must NOT write local credentials file or expose /auth/dev-accounts in production
        assert not (tmp_path / "should_not_exist.txt").exists()
        assert client.get("/api/v1/auth/dev-accounts").status_code == 404

        # Login returns a valid 3-part HS256 JWT + roles (user1/user2=user, admin=admin)
        r1 = client.post("/api/v1/auth/login", json={"username": "user1", "password": demo_pws["user1"]})
        assert r1.status_code == 200
        tok1 = r1.json()["session_token"]
        assert tok1.count(".") == 2
        assert r1.json()["user"]["role"] == "user"

        r2 = client.post("/api/v1/auth/login", json={"username": "user2", "password": demo_pws["user2"]})
        assert r2.status_code == 200
        assert r2.json()["user"]["role"] == "user"

        # Tampered JWT signature is rejected (401)
        tampered = tok1[:-4] + ("AAAA" if not tok1.endswith("AAAA") else "BBBB")
        assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tampered}"}).status_code == 401

        # Expired JWT is rejected (401 with explicit expiration message)
        expired_tok, _ = app.state.container.auth_service._issue_jwt(
            username="user1",
            display_name="User 1",
            tenant_id="tenant-acme",
            role="admin",
            expires_delta=timedelta(seconds=-5),
        )
        exp_resp = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {expired_tok}"})
        assert exp_resp.status_code == 401
        assert "expired" in exp_resp.json()["detail"].lower()


def test_streamlit_ui_four_user_login_logout_and_strict_chat_isolation(api_client):
    """Test Streamlit UI login gate, wrong password, and 4-user chat isolation via AppTest."""
    creds = api_client.dev_passwords

    class _FakeStreamResp:
        def __init__(self, status_code: int, lines: list[str]) -> None:
            self.status_code = status_code
            self._lines = lines

        def iter_lines(self):
            return iter(self._lines)

    class _FakeHttpxClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url: str, params=None, headers=None):
            path = urlparse(url).path
            return api_client.get(path, params=params, headers=headers or {"Authorization": ""})

        def post(self, url: str, json=None, params=None, headers=None):
            path = urlparse(url).path
            return api_client.post(
                path, json=json, params=params, headers=headers or {"Authorization": ""}
            )

        @contextmanager
        def stream(self, method: str, url: str, json=None, params=None, headers=None):
            path = urlparse(url).path
            with api_client.stream(
                method, path, json=json, params=params, headers=headers or {"Authorization": ""}
            ) as resp:
                lines = list(resp.iter_lines())
                yield _FakeStreamResp(resp.status_code, lines)

    def _ui_login(at: AppTest, username: str, password: str) -> None:
        # Pick user in dropdown, enter username & password, then click Sign In
        picker = at.selectbox(key="login_user_picker")
        matching_opt = next(opt for opt in picker.options if opt.startswith(f"{username} "))
        picker.select(matching_opt).run()
        at.text_input(key=f"login_username_{username}").set_value(username).run()
        at.text_input(key=f"login_password_{username}").set_value(password).run()
        at.button[0].click().run()

    # Streamlit 1.45 AppTest's ChatInput.set_value() emits StringTriggerValue without
    # `file_uploader_state` when `st.chat_input(..., accept_file="multiple")` is used.
    from streamlit.elements.widgets import chat as _st_chat

    _orig_deserialize = _st_chat.ChatInputSerde.deserialize

    def _compat_deserialize(self, ui_value, widget_id=""):
        if (
            self.accept_files
            and ui_value is not None
            and ui_value.HasField("data")
            and not hasattr(ui_value, "file_uploader_state")
        ):
            return _st_chat.ChatInputValue(text=ui_value.data, files=[])
        return _orig_deserialize(self, ui_value, widget_id)

    with (
        patch.object(httpx, "Client", _FakeHttpxClient),
        patch.object(_st_chat.ChatInputSerde, "deserialize", _compat_deserialize),
    ):
        at = AppTest.from_file("app.py", default_timeout=20)
        at.run()
        assert not at.exception
        # Before login, chatbot is NOT open
        assert at.session_state["auth_session"] is None
        assert len(at.chat_input) == 0

        # Incorrect password is rejected and keeps chatbot locked
        _ui_login(at, "user1", "wrong-password-123")
        assert at.session_state["auth_session"] is None
        assert len(at.chat_input) == 0
        assert any("Invalid username or password" in e.value for e in at.error)

        user_prompts = [
            ("user1", "tenant-acme", "Check Cultured Salted Butter shipment SHP-2026-1004.", "SHP-2026-1004"),
            ("user2", "tenant-acme", "Check UHT Whole Milk shipment SHP-2026-1005.", "SHP-2026-1005"),
            ("user3", "tenant-acme", "Check Aged Gouda Cheese shipment SHP-2026-1002.", "SHP-2026-1002"),
            ("user4", "tenant-globex", "Check Fresh Mozzarella Cheese shipment SHP-2026-2001.", "SHP-2026-2001"),
        ]

        # Each of the 4 users logs in -> sees EMPTY chat -> asks a distinct question -> logs out
        for uname, tenant, question, marker in user_prompts:
            _ui_login(at, uname, creds[uname])
            assert not at.exception
            assert at.session_state["auth_session"]["username"] == uname
            assert at.session_state["messages"] == []
            assert at.session_state["conversation_id"] is None

            at.chat_input[0].set_value(question).run()
            assert not at.exception
            msgs = [m["content"] for m in at.session_state["messages"]]
            assert len(msgs) == 2
            assert any(marker in m for m in msgs)

            # Log out -> clears all visible messages and returns to login gate
            at.sidebar.button(key=f"logout_{tenant}_{uname}").click().run()
            assert not at.exception
            assert at.session_state["auth_session"] is None
            assert at.session_state["messages"] == []
            assert at.session_state["conversation_id"] is None

        # Log back into each of the 4 accounts and confirm ONLY their own saved chat restores
        for uname, tenant, _, expected_marker in user_prompts:
            _ui_login(at, uname, creds[uname])
            assert not at.exception
            restored = [m["content"] for m in at.session_state["messages"]]
            assert len(restored) == 2
            assert any(expected_marker in m for m in restored)
            for other_u, _, _, other_marker in user_prompts:
                if other_u != uname:
                    assert all(other_marker not in m for m in restored)

            at.sidebar.button(key=f"logout_{tenant}_{uname}").click().run()
            assert not at.exception
