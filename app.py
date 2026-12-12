"""Streamlit frontend entry point for RouteWise AI.

Run locally (after starting the FastAPI backend with `uvicorn main:app --reload`):
    streamlit run app.py

UI design:
- Ordinary user view (default): Clean chatbot with visible SSE response streaming,
  document citations when compliance sources are used, and a clear alert when
  human review is recommended. Technical/debugging details (model name, cache
  status, latency, tool calls, router fallback, LangSmith status, health) are
  hidden from ordinary users.
- Developer / Admin View (sidebar toggle, off by default): Exposes diagnostics,
  streaming vs. non-streaming toggle, cache invalidation, system health,
  fictional shipment records table, and the local human-review queue.
"""

from __future__ import annotations

import json
import os
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

TENANT_USERS = {
    "tenant-acme": ["alice-ops", "bob-logistics"],
    "tenant-globex": ["carol-trade"],
}

SAMPLE_PROMPTS = [
    "Assess risk, weather, and compliance requirements for shipment SHP-2026-1001.",
    "Why is shipment SHP-2026-1002 on customs hold and how do we resolve it?",
    "What documents are needed for UN3480 lithium-ion batteries entering Rotterdam?",
    "What is the latest maritime advisory on Red Sea and Cape of Good Hope rerouting?",
]


def _get_json(path: str, params: dict[str, Any] | None = None) -> Any | None:
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{API_BASE_URL}{path}", params=params)
            if resp.status_code == 200:
                return resp.json()
            return None
    except Exception:
        return None


def _post_json(
    path: str, payload: dict[str, Any], params: dict[str, Any] | None = None
) -> tuple[int, Any]:
    with httpx.Client(timeout=45.0) as client:
        resp = client.post(f"{API_BASE_URL}{path}", json=payload, params=params)
        try:
            body = resp.json()
        except Exception:
            body = {"detail": resp.text}
        return resp.status_code, body


def _stream_chat(payload: dict[str, Any], placeholder) -> dict[str, Any] | None:
    """Consume live Server-Sent Events from POST /api/v1/chat/stream and render tokens gradually."""
    accumulated = ""
    final_data: dict[str, Any] | None = None
    current_event = "message"

    with httpx.Client(timeout=60.0) as client:
        with client.stream("POST", f"{API_BASE_URL}/api/v1/chat/stream", json=payload) as resp:
            if resp.status_code != 200:
                placeholder.error("Unable to get a response from the assistant right now.")
                return None

            for raw_line in resp.iter_lines():
                if raw_line is None:
                    continue
                line = raw_line.strip()
                if not line:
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


def _render_user_message_extras(meta: dict[str, Any]) -> None:
    """Render clean user-facing citations and human-review alerts only."""
    if not meta:
        return

    hitl = meta.get("hitl") or {}
    if hitl.get("requires_review"):
        reasons = hitl.get("reasons") or []
        reason_text = " ".join(f"• {r}" for r in reasons)
        st.warning(
            "**Human Review Recommended:** A trade compliance or operations specialist "
            "should review this assessment before taking action.\n\n"
            + (reason_text if reason_text else "")
        )

    citations = meta.get("citations") or []
    if citations:
        # Deduplicate citations by (document_name, page_number) for clean display
        seen: set[tuple[str, int]] = set()
        unique_citations: list[dict[str, Any]] = []
        for c in citations:
            key = (c.get("document_name", ""), int(c.get("page_number", 0)))
            if key not in seen:
                seen.add(key)
                unique_citations.append(c)

        with st.expander(f"Sources ({len(unique_citations)})", expanded=False):
            for c in unique_citations:
                st.markdown(
                    f"- **{c['document_name']}**, Page {c['page_number']}  \n"
                    f"  > {c['excerpt']}..."
                )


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


def _render_chat_panel(
    tenant_id: str,
    user_id: str,
    use_streaming: bool,
    bypass_cache: bool,
    dev_mode: bool,
) -> None:
    if not st.session_state.messages:
        st.markdown(
            "Ask about your shipments, customs and compliance rules, port weather, or maritime advisories."
        )
        cols = st.columns(2)
        for idx, prompt_text in enumerate(SAMPLE_PROMPTS):
            if cols[idx % 2].button(prompt_text, key=f"sample_{idx}", use_container_width=True):
                st.session_state.queued_prompt = prompt_text

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("meta"):
                _render_user_message_extras(msg["meta"])
                if dev_mode:
                    _render_developer_diagnostics(msg["meta"])

    user_input = st.chat_input(
        "Ask about a shipment, compliance documents, port weather, or maritime advisories..."
    )
    prompt = user_input or st.session_state.queued_prompt
    st.session_state.queued_prompt = None

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt, "meta": {}})
        with st.chat_message("user"):
            st.markdown(prompt)

        req_payload = {
            "message": prompt,
            "conversation_id": st.session_state.conversation_id,
            "user_id": user_id,
            "tenant_id": tenant_id,
            "bypass_cache": bypass_cache,
        }

        with st.chat_message("assistant"):
            placeholder = st.empty()
            response_data: dict[str, Any] | None = None
            try:
                if use_streaming:
                    response_data = _stream_chat(req_payload, placeholder)
                else:
                    placeholder.markdown("*Reviewing your request...*")
                    code, body = _post_json("/api/v1/chat", req_payload)
                    if code == 200:
                        response_data = body
                        placeholder.markdown(body["answer"])
                    else:
                        placeholder.error(body.get("detail", f"Request failed (HTTP {code})."))
            except Exception:
                placeholder.error(
                    "Unable to reach the RouteWise service. Please verify the local backend is running."
                )

            if response_data:
                st.session_state.conversation_id = response_data["conversation_id"]
                _render_user_message_extras(response_data)
                if dev_mode:
                    _render_developer_diagnostics(response_data)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response_data["answer"],
                        "meta": response_data,
                    }
                )


def main() -> None:
    st.set_page_config(
        page_title="RouteWise AI — International Shipping Risk Assistant",
        page_icon="🚢",
        layout="wide",
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "conversation_id" not in st.session_state:
        st.session_state.conversation_id = None
    if "queued_prompt" not in st.session_state:
        st.session_state.queued_prompt = None

    # Sidebar — clean user navigation + opt-in Developer / Admin View
    with st.sidebar:
        st.header("RouteWise AI")
        tenant_id = st.selectbox("Organization", list(TENANT_USERS.keys()), index=0)
        user_id = st.selectbox("User", TENANT_USERS[tenant_id], index=0)

        st.divider()
        st.subheader("Conversations")
        if st.button("New Conversation", use_container_width=True):
            st.session_state.conversation_id = None
            st.session_state.messages = []
            st.rerun()

        convs = (
            _get_json("/api/v1/conversations", {"tenant_id": tenant_id, "user_id": user_id}) or []
        )
        if convs:
            options = {
                f"{c['title'][:32]} ({c['message_count']} msgs)": c["conversation_id"]
                for c in convs
            }
            selected_label = st.selectbox(
                "Resume Conversation", ["(current)"] + list(options.keys())
            )
            if selected_label != "(current)" and st.button(
                "Load Conversation", use_container_width=True
            ):
                target_id = options[selected_label]
                detail = _get_json(
                    f"/api/v1/conversations/{target_id}",
                    {"tenant_id": tenant_id, "user_id": user_id},
                )
                if detail:
                    st.session_state.conversation_id = detail["conversation_id"]
                    st.session_state.messages = [
                        {
                            "role": m["role"],
                            "content": m["content"],
                            "meta": m.get("metadata") or {},
                        }
                        for m in detail.get("messages", [])
                    ]
                    st.rerun()

        st.divider()
        dev_mode = st.toggle("Developer / Admin View", value=False)

        # Default transport settings for ordinary users
        use_streaming = True
        bypass_cache = False
        health = None

        if dev_mode:
            health = _get_json("/health")
            st.subheader("Developer Controls")
            use_streaming = st.toggle("SSE Streaming (/chat/stream)", value=True)
            bypass_cache = st.checkbox("Bypass semantic cache", value=False)

            st.caption(
                "Simplified local development auth (organization/user selector). "
                "Production deployments should verify JWT/OIDC tokens."
            )

            st.subheader("Cache Invalidation")
            inv_shp = st.text_input("Shipment ID", value="SHP-2026-1001")
            if st.button("Invalidate Shipment Cache", use_container_width=True):
                code, res = _post_json(
                    f"/api/v1/shipments/{inv_shp.strip()}/invalidate-cache",
                    payload={},
                    params={"tenant_id": tenant_id},
                )
                if code == 200:
                    st.success(res.get("message", "Invalidated."))
                else:
                    st.error(res.get("detail", "Invalidation failed."))

            st.subheader("System Health & Configuration")
            if health:
                st.caption(f"Active Mode: `{health.get('mode', 'unknown')}`")
                for comp_name, comp in health.get("components", {}).items():
                    icon = (
                        "✅"
                        if comp["status"] == "ok"
                        else ("⚪" if comp["status"] == "disabled" else "⚠️")
                    )
                    st.caption(
                        f"{icon} **{comp_name}** (`{comp['backend']}`): {comp['details']}"
                    )
            else:
                st.error(f"Backend unreachable at `{API_BASE_URL}`.")

    # Main page header (clean, professional, concise sample-data disclosure)
    st.title("RouteWise AI")
    st.caption(
        "International Shipping Risk Assistant — Note: Shipment records, compliance guides, "
        "and weather/advisory feeds in this local environment use fictional sample data and "
        "should not be treated as real-world shipping or legal advice."
    )

    if not dev_mode:
        _render_chat_panel(
            tenant_id=tenant_id,
            user_id=user_id,
            use_streaming=use_streaming,
            bypass_cache=bypass_cache,
            dev_mode=False,
        )
    else:
        tab_chat, tab_shipments, tab_hitl = st.tabs(
            ["Chat Assistant", "Shipment Records (Fictional)", "Human Review Queue (Admin)"]
        )

        with tab_chat:
            st.caption(
                f"Organization: `{tenant_id}` | User: `{user_id}` | "
                f"Conversation: `{st.session_state.conversation_id or 'new'}`"
            )
            _render_chat_panel(
                tenant_id=tenant_id,
                user_id=user_id,
                use_streaming=use_streaming,
                bypass_cache=bypass_cache,
                dev_mode=True,
            )

        with tab_shipments:
            st.caption(
                "Fictional sample shipment records scoped to the selected organization "
                "(accessed via a database-enforced read-only connection)."
            )
            data = _get_json("/api/v1/shipments", {"tenant_id": tenant_id})
            if data and data.get("shipments"):
                st.dataframe(data["shipments"], use_container_width=True)
            else:
                st.info("No shipments available or backend unreachable.")

        with tab_hitl:
            st.info(
                "Local review queue placeholder for flagged high-risk or low-confidence responses. "
                "A full approval workflow (RBAC, notifications, SLAs) is not implemented."
            )
            reviews = _get_json("/api/v1/reviews", {"tenant_id": tenant_id}) or []
            if not reviews:
                st.info("No flagged responses pending review for this organization.")
            for rev in reviews:
                with st.container(border=True):
                    st.markdown(
                        f"**`{rev['review_id']}`** — Status: `{rev['status']}` | "
                        f"User: `{rev['user_id']}` | Conv: `{rev['conversation_id']}`"
                    )
                    st.markdown(f"**Question:** {rev['question']}")
                    st.markdown("**Triggers:** " + "; ".join(rev.get("risk_reasons", [])))
                    with st.expander("View Draft Answer"):
                        st.markdown(rev["draft_answer"])
                    if rev["status"] == "PENDING_REVIEW":
                        note = st.text_input("Reviewer note", key=f"note_{rev['review_id']}")
                        c1, c2 = st.columns(2)
                        if c1.button("Approve", key=f"approve_{rev['review_id']}"):
                            _post_json(
                                f"/api/v1/reviews/{rev['review_id']}/decision",
                                {"decision": "APPROVED", "reviewer_note": note},
                                params={"tenant_id": tenant_id},
                            )
                            st.rerun()
                        if c2.button("Reject", key=f"reject_{rev['review_id']}"):
                            _post_json(
                                f"/api/v1/reviews/{rev['review_id']}/decision",
                                {"decision": "REJECTED", "reviewer_note": note},
                                params={"tenant_id": tenant_id},
                            )
                            st.rerun()
                    elif rev.get("reviewer_note"):
                        st.caption(f"Reviewer note: {rev['reviewer_note']}")


if __name__ == "__main__":
    main()
