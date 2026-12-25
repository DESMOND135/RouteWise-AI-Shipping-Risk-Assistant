"""Streamlit frontend entry point for RouteWise AI.

Run locally (after starting the FastAPI backend with `uvicorn main:app --reload`):
    streamlit run app.py

Authentication & Per-User Isolation:
- Users sign in via `POST /api/v1/auth/login` (`admin`, `user1`–`user4`), receiving a
  signed HS256 JWT (`Authorization: Bearer <token>`).
- The backend verifies the JWT on every request and derives `(tenant_id, user_id, role)`
  server-side rather than trusting frontend parameters.
- Logging out revokes the JWT `jti` on the server and clears `st.session_state` (`messages`,
  `conversation_id`, `queued_prompt`, and `session_epoch`) so switching users never leaks
  previous messages or in-flight streams.
- Local credential helpers are shown only when `APP_ENV=local`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
import streamlit as st


def _read_config(key: str, default: str) -> str:
    """Read config from Streamlit Secrets (Community Cloud) first, then environment variables."""
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.getenv(key, default).strip()


API_BASE_URL = _read_config("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
APP_ENV = _read_config("APP_ENV", "local").lower()
PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
LOCAL_CREDS_TXT_PATH = PROJECT_ROOT / ".routewise_local" / "LOCAL_DEV_TEST_CREDENTIALS.txt"
LOCAL_CREDS_JSON_PATH = PROJECT_ROOT / ".routewise_local" / "local_dev_credentials.json"

DEFAULT_DEV_ACCOUNTS = [
    {"username": "user1", "display_name": "User 1 — Dairy Ops (Acme)", "tenant_id": "tenant-acme"},
    {"username": "user2", "display_name": "User 2 — Cold-Chain QA (Acme)", "tenant_id": "tenant-acme"},
    {"username": "user3", "display_name": "User 3 — Reefer Logistics (Acme)", "tenant_id": "tenant-acme"},
    {"username": "user4", "display_name": "User 4 — Trade Compliance (Globex)", "tenant_id": "tenant-globex"},
]


def _auth_headers(token: str | None = None) -> dict[str, str]:
    tok = token
    if tok is None:
        sess = st.session_state.get("auth_session") or {}
        tok = sess.get("token")
    if tok:
        return {"Authorization": f"Bearer {tok}"}
    return {}


def _clear_chat_state() -> None:
    """Immediately wipe all visible chat and PDF Q&A state so nothing leaks across users."""
    st.session_state.messages = []
    st.session_state.conversation_id = None
    st.session_state.queued_prompt = None
    st.session_state.messages_owner = None
    st.session_state.pdf_qa_active_runs = []
    st.session_state.pdf_qa_report_cache = {}


def _handle_unauthorized() -> None:
    st.session_state.auth_session = None
    st.session_state.session_epoch = int(st.session_state.get("session_epoch", 0)) + 1
    _clear_chat_state()


def _get_json(
    path: str,
    params: dict[str, Any] | None = None,
    token: str | None = None,
) -> Any | None:
    try:
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(
                f"{API_BASE_URL}{path}",
                params=params,
                headers=_auth_headers(token),
            )
            if resp.status_code == 401:
                _handle_unauthorized()
                return None
            if resp.status_code == 200:
                return resp.json()
            return None
    except Exception:
        return None


def _post_json(
    path: str,
    payload: dict[str, Any],
    params: dict[str, Any] | None = None,
    token: str | None = None,
) -> tuple[int, Any]:
    with httpx.Client(timeout=65.0) as client:
        resp = client.post(
            f"{API_BASE_URL}{path}",
            json=payload,
            params=params,
            headers=_auth_headers(token),
        )
        try:
            body = resp.json()
        except Exception:
            body = {"detail": resp.text}
        if resp.status_code == 401 and not path.startswith("/api/v1/auth/login"):
            _handle_unauthorized()
        return resp.status_code, body


def _stream_chat(
    payload: dict[str, Any],
    placeholder,
    token: str,
    path: str = "/api/v1/chat/stream",
) -> dict[str, Any] | None:
    """Consume live Server-Sent Events from chat or clarification-resume streaming endpoints."""
    accumulated = ""
    final_data: dict[str, Any] | None = None
    current_event = "message"

    with httpx.Client(timeout=90.0) as client:
        with client.stream(
            "POST",
            f"{API_BASE_URL}{path}",
            json=payload,
            headers=_auth_headers(token),
        ) as resp:
            if resp.status_code == 401:
                _handle_unauthorized()
                placeholder.error("Your session expired or was logged out. Please sign in again.")
                return None
            if resp.status_code == 403:
                placeholder.error("Access denied: you cannot access another user's conversation.")
                return None
            if resp.status_code != 200:
                placeholder.error("Unable to get a response from the assistant right now.")
                return None

            for raw_line in resp.iter_lines():
                if raw_line is None:
                    continue
                line = raw_line.strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    current_event = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    data_str = line.split(":", 1)[1].strip()
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if current_event == "status" and not accumulated:
                        placeholder.markdown("*Reviewing your request...*")
                    elif current_event == "chunk":
                        delta = data.get("delta", "")
                        if delta:
                            accumulated += delta
                            placeholder.markdown(accumulated + " ▌")
                    elif current_event == "complete":
                        final_data = data
                        placeholder.markdown(data.get("answer", accumulated))
                    elif current_event == "error":
                        placeholder.error(
                            data.get("detail", "Something went wrong while generating the response.")
                        )
                        return None
    return final_data


def _load_conversation_into_session(
    tenant_id: str, username: str, conversation_id: str, token: str
) -> bool:
    """Load an authenticated user's own conversation from the backend."""
    detail = _get_json(f"/api/v1/conversations/{conversation_id}", token=token)
    if not detail:
        return False
    # Defense-in-depth: confirm backend response matches the signed-in user
    if detail.get("user_id") != username or detail.get("tenant_id") != tenant_id:
        return False
    st.session_state.conversation_id = detail["conversation_id"]
    st.session_state.messages = [
        {
            "role": m["role"],
            "content": m["content"],
            "meta": m.get("metadata") or {},
        }
        for m in detail.get("messages", [])
    ]
    st.session_state.messages_owner = (tenant_id, username)
    st.session_state.user_active_conv[(tenant_id, username)] = detail["conversation_id"]
    return True


def _ensure_authenticated_chat_state(tenant_id: str, username: str, token: str) -> None:
    """Guarantee visible chat messages ALWAYS belong strictly to the signed-in user.

    Whenever `messages_owner` does not match `(tenant_id, username)`:
    - Immediately wipes any prior messages / conversation_id / queued prompt.
    - Loads the signed-in user's own latest saved conversation from the backend,
      or opens a completely empty chatbot if they have none.
    """
    current_owner = (tenant_id, username)
    if st.session_state.get("messages_owner") == current_owner:
        return

    _clear_chat_state()
    st.session_state.messages_owner = current_owner

    if current_owner in st.session_state.user_active_conv:
        target_id = st.session_state.user_active_conv[current_owner]
    else:
        convs = _get_json("/api/v1/conversations", token=token) or []
        target_id = convs[0]["conversation_id"] if convs else None

    if target_id:
        loaded = _load_conversation_into_session(tenant_id, username, target_id, token)
        if not loaded:
            _clear_chat_state()
            st.session_state.messages_owner = current_owner
            st.session_state.user_active_conv[current_owner] = None


def _render_local_login_screen() -> None:
    """Render the JWT login gate before opening the chatbot.

    - When `APP_ENV=local`, displays the local-dev account picker and gitignored
      local credentials helper panel.
    - When `APP_ENV != local` (online deployment), shows ONLY a clean username +
      password login screen with zero exposed passwords or account lists.
    """
    is_local = APP_ENV == "local"
    st.title("RouteWise AI — Sign In")
    st.caption(
        "Maritime Dairy Cold-Chain Risk Assistant — Sign in with your assigned demo account "
        "to access your private conversation workspace."
    )
    if is_local:
        st.warning(
            "**LOCAL DEVELOPMENT MODE:** Local-dev credential helper is visible only when "
            "`APP_ENV=local` and is disabled in online deployments."
        )

    if is_local:
        accounts_resp = _get_json("/api/v1/auth/dev-accounts", token="")
        accounts = (
            accounts_resp.get("accounts")
            if isinstance(accounts_resp, dict) and accounts_resp.get("accounts")
            else DEFAULT_DEV_ACCOUNTS
        )
        labels = {
            f"{a['username']} — {a['display_name']} ({a['tenant_id']})": a["username"]
            for a in accounts
        }
        col_form, col_creds = st.columns([1.2, 1.0], gap="large")
    else:
        accounts = []
        labels = {}
        col_form = st.container()
        col_creds = None

    with col_form:
        st.subheader("Sign In")
        epoch = int(st.session_state.get("session_epoch", 0))
        if is_local:
            selected_label = st.selectbox(
                "Select Local Test User",
                list(labels.keys()),
                index=0,
                key="login_user_picker",
            )
            picked_username = labels[selected_label]
            with st.form(f"local_login_form_{picked_username}_{epoch}", clear_on_submit=False):
                username_input = st.text_input(
                    "Username",
                    value=picked_username,
                    key=f"login_username_{picked_username}",
                )
                password_input = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Paste the local test password for this user",
                    key=f"login_password_{picked_username}",
                )
                submitted = st.form_submit_button(
                    "Sign In",
                    type="primary",
                    use_container_width=True,
                )
        else:
            with st.form(f"hosted_login_form_{epoch}", clear_on_submit=False):
                username_input = st.text_input(
                    "Username",
                    placeholder="e.g., user1 or admin",
                    key=f"login_username_hosted_{epoch}",
                )
                password_input = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password and press Enter or click Sign In",
                    key=f"login_password_hosted_{epoch}",
                )
                submitted = st.form_submit_button(
                    "Sign In",
                    type="primary",
                    use_container_width=True,
                )

        if submitted:
            clean_user = (username_input or "").strip()
            clean_pw = (password_input or "").strip()
            if not clean_user or not clean_pw:
                st.error("Please enter both your username and password.")
                return
            try:
                code, body = _post_json(
                    "/api/v1/auth/login",
                    {"username": clean_user, "password": clean_pw},
                    token="",
                )
            except Exception:
                st.error(
                    "Unable to reach the RouteWise backend service. If the hosted backend is "
                    "waking up from idle sleep, please wait ~30 seconds and try again."
                )
                return

            if code == 200 and body.get("session_token"):
                user_info = body["user"]
                st.session_state.session_epoch = int(st.session_state.get("session_epoch", 0)) + 1
                _clear_chat_state()
                st.session_state.auth_session = {
                    "token": body["session_token"],
                    "username": user_info["username"],
                    "display_name": user_info["display_name"],
                    "tenant_id": user_info["tenant_id"],
                    "role": user_info.get("role", "user"),
                    "expires_at": user_info["expires_at"],
                }
                _ensure_authenticated_chat_state(
                    tenant_id=user_info["tenant_id"],
                    username=user_info["username"],
                    token=body["session_token"],
                )
                st.rerun()
            else:
                st.error(body.get("detail", "Invalid username or password."))

    if is_local and col_creds is not None:
        with col_creds:
            st.subheader("Local-Development Test Credentials")
            st.caption(
                "**DEVELOPMENT-ONLY PANEL** (disabled outside `APP_ENV=local`). "
                "Passwords are stored hashed in the database and saved locally in the "
                "gitignored file `.routewise_local/LOCAL_DEV_TEST_CREDENTIALS.txt`."
            )
            with st.expander("Show local test usernames & passwords (copy here)", expanded=True):
                if LOCAL_CREDS_JSON_PATH.exists():
                    try:
                        creds = json.loads(LOCAL_CREDS_JSON_PATH.read_text(encoding="utf-8"))
                        for acc in accounts:
                            u = acc["username"]
                            pw = creds.get(u, "")
                            if pw:
                                st.markdown(
                                    f"**`{u}`** ({acc['display_name']} | `{acc['tenant_id']}`)"
                                )
                                st.code(pw, language="text")
                    except Exception:
                        st.info(f"Open `{LOCAL_CREDS_TXT_PATH}` locally to view test passwords.")
                else:
                    st.info(
                        "Start the local FastAPI backend first to generate "
                        "`.routewise_local/LOCAL_DEV_TEST_CREDENTIALS.txt`."
                    )


def _fetch_live_review_status(review_id: str) -> dict[str, Any] | None:
    return _get_json(f"/api/v1/reviews/{review_id}/status")


def _render_protected_reviewer_page(
    review_id: str,
    tenant_id: str,
    token: str,
    session_token: str,
    user_role: str,
    reviewer_username: str,
) -> None:
    """Protected reviewer approval page: requires BOTH admin/reviewer login AND one-time token."""
    st.title("RouteWise AI — Human Compliance Review")
    st.caption(
        f"Signed in as `{reviewer_username}` (`{user_role}`). "
        "Approval or rejection requires both administrator/reviewer sign-in and the "
        "one-time cryptographic token delivered in the reviewer notification."
    )

    if st.button("← Back to RouteWise AI"):
        st.query_params.clear()
        st.rerun()

    if user_role not in ("admin", "reviewer"):
        st.error(
            "Access denied: only authorized administrators or reviewers can open "
            "or decide on Human Compliance Review requests."
        )
        return

    if not token:
        st.error(
            "Missing reviewer approval token. Open the link from your notification email "
            "or enter a valid token below."
        )
        token = st.text_input("Approval Token", type="password")
        if not token:
            return

    headers = _auth_headers(session_token)
    headers["X-Reviewer-Token"] = token
    with httpx.Client(timeout=15.0) as client:
        resp = client.get(
            f"{API_BASE_URL}/api/v1/reviews/{review_id}/inspect",
            params={"tenant_id": tenant_id},
            headers=headers,
        )

    if resp.status_code == 401:
        _handle_unauthorized()
        st.error("Your session expired. Please sign in again.")
        return
    if resp.status_code == 403:
        st.error("Access denied: invalid approval token or insufficient reviewer permissions.")
        return
    if resp.status_code != 200:
        st.error(f"Could not load review `{review_id}` (HTTP {resp.status_code}).")
        return

    item = resp.json()
    st.subheader(f"Review ID: `{item['review_id']}` — Status: `{item['status']}`")
    st.caption(
        f"Organization: `{item['tenant_id']}` | Requested by: `{item['user_id']}` | "
        f"Email notification: `{item.get('email_status', 'NOT_SENT')}`"
    )
    st.markdown(f"**User Question:** {item['question']}")
    st.markdown("**Escalation Triggers:**")
    for r in item.get("risk_reasons", []):
        st.markdown(f"- {r}")

    st.markdown("**Draft Assistant Response (Pending Approval):**")
    with st.container(border=True):
        st.markdown(item["draft_answer"])

    if item["status"] == "PENDING_REVIEW":
        note = st.text_area(
            "Reviewer note (shown to the user after approval or rejection)",
            placeholder="e.g., Verified milk reefer temperature log and Rotterdam storm contingency.",
        )
        c1, c2 = st.columns(2)
        if c1.button("Approve Response", type="primary", use_container_width=True):
            code, body = _post_json(
                f"/api/v1/reviews/{review_id}/decision",
                {"decision": "APPROVED", "approval_token": token, "reviewer_note": note},
                params={"tenant_id": tenant_id},
                token=session_token,
            )
            if code == 200:
                st.success("Response APPROVED. The user can now view the approved answer in chat.")
                st.rerun()
            else:
                st.error(body.get("detail", f"Failed (HTTP {code})."))
        if c2.button("Reject Response", use_container_width=True):
            code, body = _post_json(
                f"/api/v1/reviews/{review_id}/decision",
                {"decision": "REJECTED", "approval_token": token, "reviewer_note": note},
                params={"tenant_id": tenant_id},
                token=session_token,
            )
            if code == 200:
                st.warning("Response REJECTED. The user will see a clear rejection notice in chat.")
                st.rerun()
            else:
                st.error(body.get("detail", f"Failed (HTTP {code})."))
    else:
        who = item.get("decided_by") or "authorized reviewer"
        when = item.get("decided_at") or item.get("updated_at")
        if item["status"] == "APPROVED":
            st.success(f"This review was **APPROVED** by `{who}` at `{when}`.")
        else:
            st.error(f"This review was **REJECTED** by `{who}` at `{when}`.")
        if item.get("reviewer_note"):
            st.markdown(f"**Reviewer Note:** {item['reviewer_note']}")


def _render_user_message(content: str, meta: dict[str, Any], msg_key: str) -> None:
    """Render an assistant message honoring live Human-in-the-Loop approval state."""
    hitl = (meta or {}).get("hitl") or {}
    review_id = hitl.get("review_id") if hitl.get("requires_review") else None

    if review_id:
        live = _fetch_live_review_status(review_id=review_id)
        status = (live or {}).get("status") or hitl.get("status", "PENDING_REVIEW")
        reasons = (live or {}).get("risk_reasons") or hitl.get("reasons") or []
        note = (live or {}).get("reviewer_note") or hitl.get("reviewer_note") or ""

        if status == "PENDING_REVIEW":
            reason_bullets = "\n".join(f"- {r}" for r in reasons)
            email_status = str((live or {}).get("email_status") or hitl.get("email_status") or "NOT_SENT").upper()
            email_error = str((live or {}).get("email_error") or hitl.get("email_error") or "").strip()

            if email_status == "SENT":
                delivery_notice = (
                    "A reviewer email notification was **accepted by the configured email provider** "
                    "(accepted for delivery; inbox delivery is not confirmed). "
                    "The full response will be shown here once approved."
                )
            elif email_status == "SIMULATED":
                delivery_notice = (
                    "**No real email was sent** — email delivery is in **simulated mode** "
                    "(`EMAIL_PROVIDER=simulated`). This review is saved in the Human Review Queue "
                    "(and logged in the Simulated Email Outbox under Developer / Admin View). "
                    "To send real emails, configure `EMAIL_PROVIDER=resend` (or `smtp` locally) on the server."
                )
            elif email_status == "FAILED":
                err_txt = f" (`{email_error}`)" if email_error else ""
                delivery_notice = (
                    f"**No email was sent** — email delivery failed{err_txt}. "
                    "This review remains safely saved in the Human Review Queue for manual review."
                )
            else:
                delivery_notice = (
                    "**No email was sent** — email delivery is not configured on the server (`REVIEWER_EMAIL`). "
                    "This review remains safely saved in the Human Review Queue."
                )

            st.warning(
                f"**Pending Human Review** (`{review_id}`)\n\n"
                f"This shipping risk assessment triggered human compliance review.\n\n"
                f"{delivery_notice}\n\n"
                + (f"**Triggers:**\n{reason_bullets}" if reason_bullets else "")
            )
            if st.button("Refresh Review Status", key=f"refresh_{msg_key}_{review_id}"):
                st.rerun()
            return

        if status == "REJECTED":
            note_block = f"\n\n**Reviewer note:** {note}" if note else ""
            st.error(
                f"**Rejected During Human Review** (`{review_id}`)\n\n"
                "A compliance reviewer rejected this draft response, so it cannot be released. "
                "Please contact your cold-chain quality/compliance team for manual guidance."
                + note_block
            )
            return

        if status == "APPROVED":
            note_block = f" — *Reviewer note: {note}*" if note else ""
            st.success(f"**Approved by Human Reviewer** (`{review_id}`){note_block}")
            approved_text = (live or {}).get("approved_answer") or content
            st.markdown(approved_text)
            _render_citations_only(meta)
            return

    st.markdown(content)
    _render_citations_only(meta)


def _inject_chat_styles() -> None:
    """Style a clean, minimal chat interface: no avatars, right-aligned blue user bubbles, left neutral assistant."""
    st.markdown(
        """
        <style>
        [data-testid="stChatMessageAvatarUser"],
        [data-testid="stChatMessageAvatarAssistant"],
        [data-testid="chatAvatarIcon-user"],
        [data-testid="chatAvatarIcon-assistant"] {
            display: none !important;
        }
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
            flex-direction: row-reverse;
            justify-content: flex-end;
            background: transparent !important;
            padding: 0.25rem 0;
        }
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"],
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stChatMessageContent"] {
            background-color: #DBEAFE;
            color: #0F172A;
            border-radius: 16px 16px 4px 16px;
            padding: 0.7rem 1rem;
            max-width: 78%;
            margin-left: auto;
            flex: 0 1 auto;
        }
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]),
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
            background: transparent !important;
            padding: 0.25rem 0;
        }
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"],
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) [data-testid="stChatMessageContent"] {
            background-color: #FFFFFF;
            color: #0F172A;
            border: 1px solid #E2E8F0;
            border-radius: 16px 16px 16px 4px;
            padding: 0.85rem 1.05rem;
            max-width: 88%;
            margin-right: auto;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _format_citation_title(document_name: str) -> str:
    name = (document_name or "").strip()
    if name.lower().endswith(".pdf"):
        name = name[:-4]
    name = name.replace("_", " ").strip()
    if name.upper().startswith("FICTIONAL "):
        name = "Fictional " + name[len("FICTIONAL ") :]
    return name or "Compliance Document"


def _render_citations_only(meta: dict[str, Any]) -> None:
    citations = (meta or {}).get("citations") or []
    if not citations:
        return
    pages_by_doc: dict[str, list[int]] = {}
    for c in citations:
        title = _format_citation_title(str(c.get("document_name", "")))
        pg = int(c.get("page_number", 0))
        pages_by_doc.setdefault(title, [])
        if pg and pg not in pages_by_doc[title]:
            pages_by_doc[title].append(pg)

    parts: list[str] = []
    for title, pages in pages_by_doc.items():
        sorted_pages = sorted(pages)
        if len(sorted_pages) == 1:
            parts.append(f"{title}, page {sorted_pages[0]}")
        elif sorted_pages:
            parts.append(f"{title}, pages {', '.join(str(p) for p in sorted_pages)}")
        else:
            parts.append(title)

    if parts:
        label = "Source" if len(parts) == 1 else "Sources"
        st.caption(f"{label}: {'; '.join(parts)}.")


def _render_developer_diagnostics(meta: dict[str, Any]) -> None:
    """Technical metadata shown ONLY when Developer / Admin View is toggled on."""
    if not meta:
        return
    with st.expander("Developer Diagnostics", expanded=False):
        cols = st.columns(4)
        cols[0].caption(f"Mode: `{meta.get('mode', 'n/a')}`")
        cache_st = meta.get("cache_status", "n/a")
        sim = meta.get("cache_similarity")
        sim_txt = f" ({sim:.2f})" if sim is not None else ""
        cols[1].caption(f"Cache: `{cache_st}`{sim_txt}")
        cols[2].caption(f"Latency: `{meta.get('latency_ms', 0):.0f} ms`")
        hitl = meta.get("hitl") or {}
        cols[3].caption(f"HITL: `{hitl.get('status', 'NOT_REQUIRED')}`")

        tool_calls = meta.get("tool_calls") or []
        if tool_calls:
            st.markdown("**Tool Calls**")
            for tc in tool_calls:
                sim_tag = " [SIMULATED]" if tc.get("is_mock") else ""
                st.markdown(
                    f"- `{tc['tool_name']}`{sim_tag} — status=`{tc['status']}`, "
                    f"`{tc.get('duration_ms', 0):.1f} ms`, args=`{tc.get('arguments')}`  \n"
                    f"  {tc.get('summary', '')}"
                )
        else:
            st.caption("No tools invoked (direct conversational response).")

        guardrails = meta.get("guardrails") or {}
        if guardrails.get("input_flags") or guardrails.get("output_flags"):
            st.caption(
                f"Guardrail flags: in=`{guardrails.get('input_flags')}`, "
                f"out=`{guardrails.get('output_flags')}`"
            )
        if meta.get("request_id"):
            st.caption(f"Request ID: `{meta['request_id']}`")


def _post_pdf_batch(
    uploaded_files: list[Any],
    bypass_cache: bool,
    token: str,
) -> tuple[int, Any]:
    """Upload one or more PDFs to POST /api/v1/pdf-qa/upload-batch."""
    multipart = [
        ("files", (uf.name, uf.getvalue(), uf.type or "application/pdf"))
        for uf in uploaded_files
    ]
    with httpx.Client(timeout=180.0) as client:
        resp = client.post(
            f"{API_BASE_URL}/api/v1/pdf-qa/upload-batch",
            files=multipart,
            data={"bypass_cache": "true" if bypass_cache else "false"},
            headers=_auth_headers(token),
        )
        try:
            body = resp.json()
        except Exception:
            body = {"detail": resp.text}
        if resp.status_code == 401:
            _handle_unauthorized()
        return resp.status_code, body


def _get_pdf_report_bytes(run_id: str, token: str) -> bytes | None:
    try:
        with httpx.Client(timeout=60.0) as client:
            resp = client.get(
                f"{API_BASE_URL}/api/v1/pdf-qa/runs/{run_id}/report",
                headers=_auth_headers(token),
            )
            if resp.status_code == 401:
                _handle_unauthorized()
                return None
            if resp.status_code == 200:
                return resp.content
            return None
    except Exception:
        return None


def _render_pdf_runs_in_chat(
    pdf_runs: list[dict[str, Any]],
    session_token: str,
    msg_key: str,
) -> None:
    """Render PDF Q&A answers directly inside the conversation with a Download PDF button."""
    report_cache: dict[str, bytes] = dict(st.session_state.get("pdf_qa_report_cache") or {})

    for idx, run in enumerate(pdf_runs):
        st.markdown(f"**{run['filename']}**")
        for warn in run.get("warnings") or []:
            st.info(warn)

        items = run.get("items") or []
        if not items:
            st.warning("No questions were extracted from this PDF.")
        else:
            for item in items:
                status = item.get("status", "answered")
                st.markdown(f"**{item['index']}. {item['question']}**")
                if status in ("blocked", "error"):
                    st.error(item["answer"])
                elif status == "pending_review":
                    st.warning(item["answer"])
                else:
                    st.markdown(item["answer"])

                citations = item.get("citations") or []
                if citations:
                    _render_citations_only({"citations": citations})

        run_id = run.get("run_id")
        has_pending = any(it.get("status") == "pending_review" for it in items)
        if run_id:
            report_bytes = report_cache.get(run_id)
            if report_bytes is None:
                report_bytes = _get_pdf_report_bytes(run_id, session_token)
                if report_bytes:
                    report_cache[run_id] = report_bytes
                    st.session_state.pdf_qa_report_cache = report_cache

            if has_pending:
                c_dl, c_ref = st.columns([1, 1])
                if report_bytes:
                    c_dl.download_button(
                        label="Download PDF",
                        data=report_bytes,
                        file_name=f"routewise_qa_report_{run_id}.pdf",
                        mime="application/pdf",
                        key=f"pdf_dl_{msg_key}_{run_id}_{idx}",
                    )
                if c_ref.button("Refresh Review Status", key=f"pdf_ref_{msg_key}_{run_id}_{idx}"):
                    refreshed = _get_json(f"/api/v1/pdf-qa/runs/{run_id}", token=session_token)
                    if refreshed:
                        pdf_runs[idx] = refreshed
                        report_cache.pop(run_id, None)
                        st.session_state.pdf_qa_report_cache = report_cache
                        st.rerun()
            elif report_bytes:
                st.download_button(
                    label="Download PDF",
                    data=report_bytes,
                    file_name=f"routewise_qa_report_{run_id}.pdf",
                    mime="application/pdf",
                    key=f"pdf_dl_{msg_key}_{run_id}_{idx}",
                )


def _validate_client_pdf_limits(uploaded_files: list[Any]) -> str | None:
    """Mirror backend upload limits (5 files, 20 MB/file, 100 MB total) for fast feedback."""
    max_files = 5
    max_mb_per_file = 20
    max_total_mb = 100
    if len(uploaded_files) > max_files:
        return (
            f"Too many files attached ({len(uploaded_files)}). "
            f"Maximum allowed is {max_files} PDF files per upload."
        )
    total_bytes = 0
    for uf in uploaded_files:
        size_bytes = len(uf.getvalue())
        total_bytes += size_bytes
        if size_bytes > max_mb_per_file * 1024 * 1024:
            return (
                f"'{uf.name}' ({size_bytes / (1024 * 1024):.1f} MB) exceeds the "
                f"{max_mb_per_file} MB per-PDF limit."
            )
    if total_bytes > max_total_mb * 1024 * 1024:
        return (
            f"Total upload size ({total_bytes / (1024 * 1024):.1f} MB) exceeds the "
            f"{max_total_mb} MB per-upload limit."
        )
    return None


def _render_clarification_card(
    clarification: dict[str, Any],
    session_token: str,
    use_streaming: bool,
    msg_idx: int,
) -> None:
    """Render an interactive asynchronous clarification card directly inside the chat."""
    cid = str(clarification.get("clarification_id") or "")
    status = str(clarification.get("status") or "PENDING").upper()
    title = str(clarification.get("title") or "Additional details")
    message = str(clarification.get("message") or "")
    ind_summary = str(clarification.get("independent_summary") or "")

    st.markdown(f"**{title}**")
    if message:
        st.markdown(message)
    if ind_summary:
        st.caption(ind_summary)

    if status != "PENDING" or not cid:
        st.caption("Details submitted." if status == "RESUMED" else "Optional details skipped.")
        return

    fields = clarification.get("fields") or []
    collected: dict[str, Any] = {}

    with st.container(border=True):
        for field in fields:
            fid = str(field.get("field_id") or "")
            flabel = str(field.get("label") or fid)
            ftype = str(field.get("field_type") or "text")
            options = field.get("options") or []
            default_val = field.get("default")

            if ftype == "single_select" and options:
                opt_values = [str(o["value"]) for o in options]
                opt_labels = {str(o["value"]): str(o["label"]) for o in options}
                default_idx = opt_values.index(str(default_val)) if str(default_val) in opt_values else 0
                choice = st.radio(
                    flabel,
                    options=opt_values,
                    index=default_idx,
                    format_func=lambda v, m=opt_labels: m.get(v, v),
                    key=f"clar_{cid}_{fid}_{msg_idx}",
                )
                collected[fid] = choice
            elif ftype == "multi_select" and options:
                st.markdown(f"**{flabel}**")
                defaults = set(default_val or []) if isinstance(default_val, list) else set()
                selected_list: list[str] = []
                for opt in options:
                    oval = str(opt["value"])
                    olabel = str(opt["label"])
                    if st.checkbox(
                        olabel,
                        value=(oval in defaults),
                        key=f"clar_{cid}_{fid}_{oval}_{msg_idx}",
                    ):
                        selected_list.append(oval)
                collected[fid] = selected_list
            else:
                text_val = st.text_input(
                    flabel,
                    value=str(default_val or ""),
                    placeholder=str(field.get("placeholder") or ""),
                    key=f"clar_{cid}_{fid}_{msg_idx}",
                )
                collected[fid] = text_val

        col_submit, col_skip = st.columns([1, 1])
        submit_clicked = col_submit.button(
            "Continue",
            type="primary",
            use_container_width=True,
            key=f"clar_submit_{cid}_{msg_idx}",
        )
        skip_clicked = (
            col_skip.button(
                str(clarification.get("skip_label") or "Skip"),
                use_container_width=True,
                key=f"clar_skip_{cid}_{msg_idx}",
            )
            if clarification.get("allow_skip", True)
            else False
        )

    if submit_clicked or skip_clicked:
        skipped = bool(skip_clicked)
        resume_payload = {
            "responses": {} if skipped else collected,
            "skipped": skipped,
            "bypass_cache": False,
        }
        placeholder = st.empty()
        resumed_data: dict[str, Any] | None = None
        try:
            if use_streaming:
                resumed_data = _stream_chat(
                    resume_payload,
                    placeholder,
                    token=session_token,
                    path=f"/api/v1/chat/clarifications/{cid}/resume/stream",
                )
            else:
                placeholder.markdown("*Continuing your request...*")
                code, body = _post_json(
                    f"/api/v1/chat/clarifications/{cid}/resume",
                    resume_payload,
                    token=session_token,
                )
                if code == 200:
                    resumed_data = body
                    placeholder.markdown(body.get("answer", ""))
                else:
                    placeholder.error(body.get("detail", f"Could not resume request (HTTP {code})."))
        except Exception:
            placeholder.error("Unable to resume your request right now. Please try again.")

        if resumed_data:
            # Mark this clarification card resolved and append the resumed answer
            clarification["status"] = "SKIPPED" if skipped else "RESUMED"
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": resumed_data.get("answer", ""),
                    "meta": resumed_data,
                }
            )
            st.rerun()


def _render_chat_panel(
    tenant_id: str,
    username: str,
    session_token: str,
    use_streaming: bool,
    bypass_cache: bool,
    dev_mode: bool,
) -> None:
    if not st.session_state.messages:
        st.markdown("### How can I help with your shipment?")

    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            meta = msg.get("meta") or {}
            if msg["role"] == "assistant":
                if meta.get("pdf_runs"):
                    _render_pdf_runs_in_chat(
                        meta["pdf_runs"],
                        session_token=session_token,
                        msg_key=f"{tenant_id}_{username}_{idx}",
                    )
                elif meta.get("clarification"):
                    _render_clarification_card(
                        meta["clarification"],
                        session_token=session_token,
                        use_streaming=use_streaming,
                        msg_idx=idx,
                    )
                elif meta.get("pdf_error"):
                    st.error(msg["content"])
                else:
                    _render_user_message(
                        msg["content"],
                        meta,
                        msg_key=f"{tenant_id}_{username}_{idx}",
                    )
                    if dev_mode and meta:
                        _render_developer_diagnostics(meta)
            else:
                st.markdown(msg["content"])

    submission = st.chat_input(
        "Ask a shipping question...",
        accept_file="multiple",
        file_type=["pdf"],
        key=f"chat_input_{tenant_id}_{username}_{st.session_state.session_epoch}",
    )

    if not submission:
        return

    prompt_text = (submission.text or "").strip()
    attached_files = list(submission.files or [])
    if not prompt_text and not attached_files:
        return

    req_epoch = int(st.session_state.session_epoch)
    req_owner = (tenant_id, username)

    # 1. Process attached PDF document(s) if present
    if attached_files:
        names_label = ", ".join(f"`{f.name}`" for f in attached_files)
        user_pdf_msg = f"Attached PDF(s): {names_label}"
        st.session_state.messages.append({"role": "user", "content": user_pdf_msg, "meta": {}})
        with st.chat_message("user"):
            st.markdown(user_pdf_msg)

        with st.chat_message("assistant"):
            limit_err = _validate_client_pdf_limits(attached_files)
            if limit_err:
                st.error(limit_err)
                st.session_state.messages.append(
                    {"role": "assistant", "content": limit_err, "meta": {"pdf_error": True}}
                )
            else:
                with st.spinner("Processing PDF document(s)..."):
                    try:
                        code, body = _post_pdf_batch(
                            uploaded_files=attached_files,
                            bypass_cache=bypass_cache,
                            token=session_token,
                        )
                    except httpx.TimeoutException:
                        code, body = 504, {
                            "detail": "PDF processing timed out. Please try again shortly."
                        }
                    except Exception:
                        code, body = 503, {
                            "detail": "Unable to reach the RouteWise backend while processing the PDF."
                        }

                still_same = (
                    int(st.session_state.get("session_epoch", -1)) == req_epoch
                    and st.session_state.get("messages_owner") == req_owner
                )
                if code == 200 and isinstance(body, dict) and body.get("runs"):
                    runs = body["runs"]
                    if still_same:
                        _render_pdf_runs_in_chat(
                            runs,
                            session_token=session_token,
                            msg_key=f"live_pdf_{len(st.session_state.messages)}",
                        )
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": f"Processed {len(runs)} PDF document(s).",
                                "meta": {"pdf_runs": runs},
                            }
                        )
                else:
                    if code == 404:
                        err_msg = (
                            "PDF processing endpoint was not found on the backend service. "
                            "Deploy the latest backend revision on Render and try again."
                        )
                    else:
                        err_msg = (
                            body.get("detail")
                            if isinstance(body, dict) and body.get("detail")
                            else f"Could not process PDF (HTTP {code})."
                        )
                    st.error(err_msg)
                    if still_same:
                        st.session_state.messages.append(
                            {"role": "assistant", "content": err_msg, "meta": {"pdf_error": True}}
                        )

    # 2. Process typed natural-language question if present
    if prompt_text:
        st.session_state.messages.append({"role": "user", "content": prompt_text, "meta": {}})
        with st.chat_message("user"):
            st.markdown(prompt_text)

        req_payload = {
            "message": prompt_text,
            "conversation_id": st.session_state.conversation_id,
            "user_id": username,
            "tenant_id": tenant_id,
            "bypass_cache": bypass_cache,
        }

        with st.chat_message("assistant"):
            placeholder = st.empty()
            response_data: dict[str, Any] | None = None
            try:
                if use_streaming:
                    response_data = _stream_chat(req_payload, placeholder, token=session_token)
                else:
                    placeholder.markdown("*Reviewing your request...*")
                    code, body = _post_json("/api/v1/chat", req_payload, token=session_token)
                    if code == 200:
                        response_data = body
                        placeholder.markdown(body["answer"])
                    else:
                        placeholder.error(body.get("detail", f"Request failed (HTTP {code})."))
            except httpx.TimeoutException:
                placeholder.error(
                    "The RouteWise service took too long to respond. Please try again."
                )
            except httpx.ConnectError:
                placeholder.error(
                    "Unable to reach the RouteWise service right now. Please try again shortly."
                )
            except Exception:
                placeholder.error(
                    "Something went wrong while contacting the RouteWise service. Please try again."
                )

            still_same_session = (
                int(st.session_state.get("session_epoch", -1)) == req_epoch
                and st.session_state.get("messages_owner") == req_owner
            )
            if response_data and still_same_session:
                st.session_state.conversation_id = response_data["conversation_id"]
                st.session_state.user_active_conv[req_owner] = response_data["conversation_id"]
                if response_data.get("clarification"):
                    placeholder.empty()
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": response_data["answer"],
                            "meta": response_data,
                        }
                    )
                    st.rerun()
                hitl = response_data.get("hitl") or {}
                if hitl.get("requires_review") and hitl.get("status") == "PENDING_REVIEW":
                    placeholder.empty()
                    _render_user_message(
                        response_data["answer"],
                        response_data,
                        msg_key=f"live_{tenant_id}_{username}",
                    )
                else:
                    _render_citations_only(response_data)
                if dev_mode:
                    _render_developer_diagnostics(response_data)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response_data["answer"],
                        "meta": response_data,
                    }
                )


def _load_eval_json(filename: str) -> dict[str, Any] | None:
    path = RESULTS_DIR / filename
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _render_evaluation_results_tab() -> None:
    """Display RAGAS and offline deterministic evaluation reports in Developer / Admin View."""
    st.info(
        "**Benchmarking & Limitations Notice:** All evaluation scores below are measured on a "
        "small **fictional maritime dairy cold-chain dataset** (`eval/eval_dataset.json`). "
        "They are intended for local engineering checks and technical walkthroughs — they are "
        "**not** proof of production performance or real-world regulatory/food-safety accuracy. "
        "Any `N/A` (`null`) score indicates a metric failed to run and is never treated as `0.0` "
        "or counted as a successful evaluation."
    )

    ragas_data = _load_eval_json("ragas_eval_latest.json")
    offline_data = _load_eval_json("offline_eval_latest.json") or _load_eval_json("latest_eval.json")

    st.subheader("1. RAGAS LLM-as-a-Judge Evaluation (`eval/results/ragas_eval_latest.json`)")
    if ragas_data:
        is_real = bool(ragas_data.get("is_real_ragas_run", False))
        status = str(ragas_data.get("status", "unknown")).upper()
        badge = "REAL RAGAS RUN" if is_real else "NOT A REAL RAGAS RUN"
        n_total = int(ragas_data.get("dataset_size", 0))
        ctx_align = ragas_data.get("context_alignment") or {}
        align_txt = (
            f"{ctx_align.get('exact_aligned_questions', 0)}/{ctx_align.get('total_questions', n_total)} exact model contexts"
            if ctx_align
            else "n/a"
        )
        st.caption(
            f"**Source:** `{badge}` | **Status:** `{status}` | "
            f"**Run Date (UTC):** `{ragas_data.get('run_timestamp_utc', 'n/a')}` | "
            f"**Dataset Size:** `{n_total}` fictional dairy Q&A cases | "
            f"**Model / Judge:** `{ragas_data.get('judge_model', 'n/a')}` | "
            f"**Embeddings:** `{ragas_data.get('embedding_provider', 'n/a')}` "
            f"(`{ragas_data.get('embedding_dimension', 'n/a')}-d`) | "
            f"**Context Alignment:** `{align_txt}`"
        )

        summary = ragas_data.get("summary") or {}
        valid_counts = ragas_data.get("valid_counts") or {}

        cols = st.columns(4)
        metric_specs = [
            ("context_precision", "Context Precision"),
            ("context_recall", "Context Recall"),
            ("faithfulness", "Faithfulness"),
            ("answer_relevancy", "Answer Relevance"),
        ]
        for col, (key, label) in zip(cols, metric_specs):
            val = summary.get(key)
            scored = int(valid_counts.get(key, 0))
            val_str = (
                f"{val:.3f} ({scored}/{n_total})"
                if isinstance(val, (int, float))
                else f"N/A ({scored}/{n_total})"
            )
            delta_txt = (
                f"{scored}/{n_total} questions scored"
                if scored == n_total and n_total > 0
                else f"{n_total - scored} failed/missing (not counted as 0)"
            )
            col.metric(label, val_str, delta=delta_txt, delta_color="off")

        if ragas_data.get("embedding_note"):
            st.caption(ragas_data["embedding_note"])
        if ctx_align.get("explanation"):
            st.caption(f"**Retrieved context note:** {ctx_align['explanation']}")

        if ragas_data.get("errors"):
            with st.expander(
                f"Recorded Metric / Run Errors ({len(ragas_data['errors'])})", expanded=True
            ):
                for err in ragas_data["errors"]:
                    if isinstance(err, dict):
                        st.error(
                            f"**{err.get('question_id', '?')} / `{err.get('metric', '?')}`** — "
                            f"`{err.get('error_type', 'Error')}`: {err.get('message', '')}"
                        )
                    else:
                        st.code(str(err))

        per_q = ragas_data.get("per_question_results") or []
        if per_q:
            table_rows = []
            for row in per_q:
                sc = row.get("scores") or {}
                m_errs = row.get("metric_errors") or {}
                err_summary = (
                    "; ".join(f"{k}: {v.get('error_type', 'Error')}" for k, v in m_errs.items())
                    if m_errs
                    else "None"
                )
                table_rows.append(
                    {
                        "ID": row.get("id"),
                        "Question": row.get("question", "")[:80],
                        "Context Source": row.get("context_source", "n/a"),
                        "Context Precision": sc.get("context_precision"),
                        "Context Recall": sc.get("context_recall"),
                        "Faithfulness": sc.get("faithfulness"),
                        "Answer Relevance": sc.get("answer_relevancy"),
                        "Errors": err_summary,
                    }
                )
            st.dataframe(table_rows, use_container_width=True)

            with st.expander("Per-Question Answers, References & Retrieved Contexts", expanded=False):
                for row in per_q:
                    sc = row.get("scores") or {}
                    m_errs = row.get("metric_errors") or {}
                    st.markdown(f"**{row.get('id')} — {row.get('question')}**")
                    st.caption(
                        f"Context={row.get('context_source', 'n/a')} "
                        f"({row.get('context_chunks_count', len(row.get('retrieved_contexts') or []))} chunks) | "
                        f"Precision={sc.get('context_precision')} | Recall={sc.get('context_recall')} | "
                        f"Faithfulness={sc.get('faithfulness')} | Relevance={sc.get('answer_relevancy')}"
                    )
                    if m_errs:
                        for mk, mv in m_errs.items():
                            st.warning(
                                f"Failed metric `{mk}`: {mv.get('error_type')}: {mv.get('message')}"
                            )
                    st.markdown(f"- **Reference:** {row.get('reference_answer', '')}")
                    st.markdown(f"- **Generated:** {(row.get('generated_answer') or '')[:500]}")
                    st.divider()
    else:
        st.warning(
            "No RAGAS evaluation report found yet (`eval/results/ragas_eval_latest.json`). "
            "Run `python -m eval.run_ragas` with `LLM_PROVIDER=groq` and `GROQ_API_KEY` in `.env`."
        )

    st.divider()
    st.subheader("2. Offline Deterministic Evaluation (`eval/results/offline_eval_latest.json`)")
    if offline_data:
        ds_size = offline_data.get("dataset_size")
        size_txt = (
            f"{ds_size.get('total')} total cases"
            if isinstance(ds_size, dict)
            else str(ds_size or "n/a")
        )
        st.caption(
            f"**Type:** `Offline Deterministic (No LLM Judge / No API Key)` | "
            f"**Real RAGAS Run:** `False` | "
            f"**Run Date (UTC):** `{offline_data.get('run_timestamp_utc', 'n/a')}` | "
            f"**Dataset Size:** `{size_txt}`"
        )
        os_sum = offline_data.get("summary") or {}
        oc = st.columns(5)
        oc[0].metric("Extraction EM", f"{os_sum.get('extraction_avg_exact_match', 0):.0%}")
        oc[1].metric("Extraction ANLS", f"{os_sum.get('extraction_avg_anls', 0):.0%}")
        oc[2].metric("RAG Retrieval Pass", f"{os_sum.get('rag_pass_rate', 0):.0%}")
        oc[3].metric("Tool Selection", f"{os_sum.get('tool_selection_accuracy', 0):.0%}")
        oc[4].metric("Safety Guardrails", f"{os_sum.get('safety_pass_rate', 0):.0%}")
    else:
        st.info("No offline evaluation report found yet. Run `python -m eval.run_eval`.")


def main() -> None:
    st.set_page_config(
        page_title="RouteWise AI — Maritime Dairy Cold-Chain Risk Assistant",
        layout="wide",
    )

    # Initialize session state BEFORE checking login / reviewer query params
    qp = st.query_params

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "conversation_id" not in st.session_state:
        st.session_state.conversation_id = None
    if "queued_prompt" not in st.session_state:
        st.session_state.queued_prompt = None
    if "messages_owner" not in st.session_state:
        st.session_state.messages_owner = None
    if "user_active_conv" not in st.session_state:
        st.session_state.user_active_conv = {}
    if "auth_session" not in st.session_state:
        st.session_state.auth_session = None
    if "session_epoch" not in st.session_state:
        st.session_state.session_epoch = 0

    # Enforce login gate BEFORE opening either the reviewer page or the chatbot
    auth_sess = st.session_state.get("auth_session")
    if not auth_sess or not auth_sess.get("token"):
        login_slot = st.empty()
        with login_slot.container():
            if qp.get("review_id"):
                st.info(
                    f"Administrator or reviewer sign-in is required to open review "
                    f"`{qp.get('review_id')}`."
                )
            _render_local_login_screen()
        return

    session_token: str = auth_sess["token"]
    username: str = auth_sess["username"]
    display_name: str = auth_sess.get("display_name", username)
    tenant_id: str = auth_sess["tenant_id"]
    user_role: str = auth_sess.get("role", "user")

    # Protected reviewer link (?review_id=rev-...&tenant_id=...&token=...) — requires login + role
    if qp.get("review_id"):
        _render_protected_reviewer_page(
            review_id=str(qp.get("review_id")),
            tenant_id=str(qp.get("tenant_id", tenant_id)),
            token=str(qp.get("token", "")),
            session_token=session_token,
            user_role=user_role,
            reviewer_username=username,
        )
        return

    # Guarantee visible chat state strictly matches the signed-in user
    _ensure_authenticated_chat_state(tenant_id=tenant_id, username=username, token=session_token)

    # Sidebar — signed-in account, logout/switch, conversations, opt-in Developer View
    with st.sidebar:
        st.header("RouteWise AI")
        st.markdown(f"**Signed in:** `{username}`  \n{display_name}  \nOrg: `{tenant_id}`")
        if st.button(
            "Log Out / Switch User",
            use_container_width=True,
            key=f"logout_{tenant_id}_{username}",
        ):
            try:
                _post_json("/api/v1/auth/logout", {}, token=session_token)
            except Exception:
                pass
            _handle_unauthorized()
            st.rerun()

        st.caption(
            "Local-development session auth only (not a complete production auth system)."
        )

        st.divider()
        st.subheader("Conversations")
        if st.button(
            "New Conversation",
            use_container_width=True,
            key=f"new_conv_{tenant_id}_{username}",
        ):
            st.session_state.conversation_id = None
            st.session_state.messages = []
            st.session_state.queued_prompt = None
            st.session_state.user_active_conv[(tenant_id, username)] = None
            st.rerun()

        convs = _get_json("/api/v1/conversations", token=session_token) or []
        if convs:
            options = {
                f"{c['title'][:32]} ({c['message_count']} msgs)": c["conversation_id"]
                for c in convs
            }
            selected_label = st.selectbox(
                "Resume Conversation",
                ["(current)"] + list(options.keys()),
                key=f"resume_select_{tenant_id}_{username}",
            )
            if selected_label != "(current)" and st.button(
                "Load Conversation",
                use_container_width=True,
                key=f"load_conv_{tenant_id}_{username}",
            ):
                target_id = options[selected_label]
                if _load_conversation_into_session(tenant_id, username, target_id, session_token):
                    st.rerun()

        st.divider()
        can_view_dev = user_role in ("admin", "reviewer")
        dev_mode = st.toggle("Admin / Reviewer View", value=(user_role in ("admin", "reviewer") and APP_ENV != "local")) if can_view_dev else False

        use_streaming = True
        bypass_cache = False
        health = None

        if dev_mode:
            health = _get_json("/health", token=session_token)
            st.subheader("Developer Controls")
            use_streaming = st.toggle("SSE Streaming (/chat/stream)", value=True)
            bypass_cache = st.checkbox("Bypass semantic cache", value=False)

            st.subheader("Cache Invalidation")
            inv_shp = st.text_input("Shipment ID", value="SHP-2026-1001")
            if st.button("Invalidate Shipment Cache", use_container_width=True):
                code, res = _post_json(
                    f"/api/v1/shipments/{inv_shp.strip()}/invalidate-cache",
                    payload={},
                    token=session_token,
                )
                if code == 200:
                    st.success(res.get("message", "Invalidated."))
                else:
                    st.error(res.get("detail", "Invalidation failed."))

            st.subheader("System Health & Configuration")
            if health:
                st.caption(f"Active Mode: `{health.get('mode', 'unknown')}`")
                for comp_name, comp in health.get("components", {}).items():
                    badge = (
                        "[OK]"
                        if comp["status"] == "ok"
                        else ("[DISABLED]" if comp["status"] == "disabled" else "[DEGRADED]")
                    )
                    st.caption(
                        f"{badge} **{comp_name}** (`{comp['backend']}`): {comp['details']}"
                    )
            else:
                st.error(f"Backend unreachable at `{API_BASE_URL}`.")

    # Main page header
    _inject_chat_styles()
    st.title("RouteWise AI")

    if not dev_mode:
        _render_chat_panel(
            tenant_id=tenant_id,
            username=username,
            session_token=session_token,
            use_streaming=use_streaming,
            bypass_cache=bypass_cache,
            dev_mode=False,
        )
    else:
        reviews = _get_json("/api/v1/reviews", token=session_token) or []
        pending_reviews = [r for r in reviews if r.get("status") == "PENDING_REVIEW"]
        decided_reviews = [r for r in reviews if r.get("status") != "PENDING_REVIEW"]
        pending_label = f"Human Review Queue ({len(pending_reviews)} Pending)"

        tab_names = [
            pending_label,
            "Chat Assistant",
            "Shipment Records (Fictional)",
            "Evaluation Results",
        ]
        if user_role == "admin":
            tab_names.append("Application Event Logs")
        rendered_tabs = st.tabs(tab_names)
        tab_hitl, tab_chat, tab_shipments, tab_eval = rendered_tabs[:4]
        tab_logs = rendered_tabs[4] if user_role == "admin" else None

        with tab_chat:
            _render_chat_panel(
                tenant_id=tenant_id,
                username=username,
                session_token=session_token,
                use_streaming=use_streaming,
                bypass_cache=bypass_cache,
                dev_mode=True,
            )

        with tab_shipments:
            st.caption(
                "Fictional sample dairy shipment records scoped to your authenticated organization "
                "(accessed via a database-enforced read-only connection)."
            )
            data = _get_json("/api/v1/shipments", token=session_token)
            if data and data.get("shipments"):
                st.dataframe(data["shipments"], use_container_width=True)
            else:
                st.info("No shipments available or backend unreachable.")

        with tab_hitl:
            col_hdr, col_ref = st.columns([4, 1])
            col_hdr.subheader(f"Pending Human Reviews ({len(pending_reviews)})")
            if col_ref.button("Refresh Queue", use_container_width=True):
                st.rerun()
            st.caption(
                f"Signed in as authorized reviewer `{username}` (`{user_role}`). "
                "You can review and approve/reject pending requests directly here or via the "
                "protected email link — ordinary users cannot access this queue."
            )

            sim_box = _get_json("/api/v1/reviews/simulated-emails", token=session_token)
            if sim_box and sim_box.get("emails"):
                with st.expander(
                    f"Simulated Reviewer Email Outbox ({len(sim_box['emails'])})", expanded=False
                ):
                    for mail in sim_box["emails"][:5]:
                        st.markdown(
                            f"- **`{mail['review_id']}`** → `{mail['to']}` | `{mail['subject']}`  \n"
                            f"  [Open Protected Review Page]({mail['review_url']})"
                        )
                        st.code(mail["body"], language="text")

            if not pending_reviews:
                st.success("No pending human reviews right now.")
            for rev in pending_reviews:
                with st.container(border=True):
                    st.markdown(
                        f"**`{rev['review_id']}`** — Status: `PENDING_REVIEW` | "
                        f"Requested by: **`{rev['user_id']}`** (`{rev['tenant_id']}`) | "
                        f"Email: `{rev.get('email_status', 'NOT_SENT')}` | "
                        f"Created: `{rev['created_at']}`"
                    )
                    if rev.get("email_error"):
                        st.caption(f"Email warning: `{rev['email_error']}`")
                    st.markdown(f"**User Request:** {rev['question']}")
                    st.markdown("**Why Review Is Needed:**")
                    for reason in rev.get("risk_reasons", []):
                        st.markdown(f"- {reason}")
                    st.markdown("**Proposed Assistant Answer:**")
                    with st.container(border=True):
                        st.markdown(rev["draft_answer"])

                    note = st.text_input(
                        "Reviewer note (shown to the user after approval or rejection)",
                        key=f"note_{rev['review_id']}",
                        placeholder="e.g., Verified cold-chain SOP and reefer contingency.",
                    )
                    c1, c2 = st.columns(2)
                    if c1.button(
                        "Approve Response",
                        key=f"approve_{rev['review_id']}",
                        type="primary",
                        use_container_width=True,
                    ):
                        code, body = _post_json(
                            f"/api/v1/reviews/{rev['review_id']}/admin-decision",
                            {"decision": "APPROVED", "reviewer_note": note},
                            params={"tenant_id": rev["tenant_id"]},
                            token=session_token,
                        )
                        if code == 200:
                            st.success(
                                f"Approved `{rev['review_id']}`. `{rev['user_id']}` can now "
                                "refresh their conversation to view the approved answer."
                            )
                            st.rerun()
                        else:
                            st.error(body.get("detail", f"Request failed (HTTP {code})."))
                    if c2.button(
                        "Reject Response",
                        key=f"reject_{rev['review_id']}",
                        use_container_width=True,
                    ):
                        code, body = _post_json(
                            f"/api/v1/reviews/{rev['review_id']}/admin-decision",
                            {"decision": "REJECTED", "reviewer_note": note},
                            params={"tenant_id": rev["tenant_id"]},
                            token=session_token,
                        )
                        if code == 200:
                            st.warning(
                                f"Rejected `{rev['review_id']}`. `{rev['user_id']}` will see "
                                "a clear rejection notice in their conversation."
                            )
                            st.rerun()
                        else:
                            st.error(body.get("detail", f"Request failed (HTTP {code})."))

            if decided_reviews:
                with st.expander(f"Decided Reviews History ({len(decided_reviews)})", expanded=False):
                    for rev in decided_reviews:
                        who = rev.get("decided_by") or "authorized reviewer"
                        when = rev.get("decided_at") or rev.get("updated_at")
                        st.markdown(
                            f"- **`{rev['review_id']}`** — `{rev['status']}` by `{who}` at `{when}` | "
                            f"User: `{rev['user_id']}` (`{rev['tenant_id']}`)  \n"
                            f"  Question: *{rev['question']}*"
                            + (f"  \n  Note: {rev['reviewer_note']}" if rev.get("reviewer_note") else "")
                        )

        with tab_eval:
            _render_evaluation_results_tab()

        if tab_logs is not None:
            with tab_logs:
                st.subheader("Sanitized Application Event Logs (Neon PostgreSQL)")
                st.caption(
                    "Selected operational and security events stored in `application_logs` "
                    "(authentication, API errors, tool timeouts/failures, guardrail blocks, and "
                    "human-review decisions). Passwords, API keys, JWTs, database URLs, and "
                    "private conversation content are never stored."
                )
                col_c, col_s, col_r = st.columns([2, 2, 1])
                cat_choice = col_c.selectbox(
                    "Category",
                    ["All", "auth", "api", "tool", "guardrail", "hitl"],
                    key="admin_log_cat",
                )
                sev_choice = col_s.selectbox(
                    "Severity",
                    ["All", "INFO", "WARNING", "ERROR"],
                    key="admin_log_sev",
                )
                if col_r.button("Refresh Logs", use_container_width=True):
                    st.rerun()
                params: list[str] = ["limit=50"]
                if cat_choice != "All":
                    params.append(f"event_category={cat_choice}")
                if sev_choice != "All":
                    params.append(f"severity={sev_choice}")
                log_resp = _get_json(f"/api/v1/admin/logs?{'&'.join(params)}", token=session_token)
                if log_resp and log_resp.get("logs"):
                    st.caption(
                        f"Showing {log_resp['count']} event(s) | "
                        f"Configured retention: `{log_resp.get('retention_days', 30)}` days"
                    )
                    st.dataframe(log_resp["logs"], use_container_width=True)
                else:
                    st.info("No matching application event logs found.")


if __name__ == "__main__":
    main()
