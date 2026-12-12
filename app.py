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
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
RESULTS_DIR = Path(__file__).resolve().parent / "eval" / "results"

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


def _fetch_live_review_status(tenant_id: str, review_id: str) -> dict[str, Any] | None:
    return _get_json(f"/api/v1/reviews/{review_id}/status", {"tenant_id": tenant_id})


def _render_protected_reviewer_page(review_id: str, tenant_id: str, token: str) -> None:
    """Dedicated token-protected reviewer approval page opened via email link."""
    st.title("RouteWise AI — Human Compliance Review")
    st.caption(
        "Protected review portal. Approval or rejection requires the cryptographic one-time "
        "token delivered in the reviewer email notification."
    )

    if st.button("← Back to Chat Assistant"):
        st.query_params.clear()
        st.rerun()

    if not token:
        st.error(
            "Missing reviewer approval token. Open the link from your notification email "
            "or enter a valid token below."
        )
        token = st.text_input("Approval Token", type="password")
        if not token:
            return

    with httpx.Client(timeout=15.0) as client:
        resp = client.get(
            f"{API_BASE_URL}/api/v1/reviews/{review_id}/inspect",
            params={"tenant_id": tenant_id},
            headers={"X-Reviewer-Token": token},
        )

    if resp.status_code == 403:
        st.error("Access denied: invalid or expired approval token for this review ID.")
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
            placeholder="e.g., Verified UN 38.3 summary and North Sea storm contingency.",
        )
        c1, c2 = st.columns(2)
        if c1.button("Approve Response", type="primary", use_container_width=True):
            code, body = _post_json(
                f"/api/v1/reviews/{review_id}/decision",
                {"decision": "APPROVED", "approval_token": token, "reviewer_note": note},
                params={"tenant_id": tenant_id},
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
            )
            if code == 200:
                st.warning("Response REJECTED. The user will see a clear rejection notice in chat.")
                st.rerun()
            else:
                st.error(body.get("detail", f"Failed (HTTP {code})."))
    else:
        if item["status"] == "APPROVED":
            st.success(f"This review was **APPROVED** at `{item['updated_at']}`.")
        else:
            st.error(f"This review was **REJECTED** at `{item['updated_at']}`.")
        if item.get("reviewer_note"):
            st.markdown(f"**Reviewer Note:** {item['reviewer_note']}")


def _render_user_message(content: str, meta: dict[str, Any], tenant_id: str, msg_key: str) -> None:
    """Render an assistant message honoring live Human-in-the-Loop approval state."""
    hitl = (meta or {}).get("hitl") or {}
    review_id = hitl.get("review_id") if hitl.get("requires_review") else None

    if review_id:
        live = _fetch_live_review_status(tenant_id=tenant_id, review_id=review_id)
        status = (live or {}).get("status") or hitl.get("status", "PENDING_REVIEW")
        reasons = (live or {}).get("risk_reasons") or hitl.get("reasons") or []
        note = (live or {}).get("reviewer_note") or hitl.get("reviewer_note") or ""

        if status == "PENDING_REVIEW":
            reason_bullets = "\n".join(f"- {r}" for r in reasons)
            st.warning(
                f"**Pending Human Review** (`{review_id}`)\n\n"
                "This shipping risk assessment triggered human compliance review and has been "
                "sent to a reviewer. The full response will be shown here once approved.\n\n"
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
                "Please contact your trade compliance team for manual guidance."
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


def _render_citations_only(meta: dict[str, Any]) -> None:
    citations = (meta or {}).get("citations") or []
    if not citations:
        return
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

    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                _render_user_message(
                    msg["content"],
                    msg.get("meta") or {},
                    tenant_id=tenant_id,
                    msg_key=str(idx),
                )
                if dev_mode and msg.get("meta"):
                    _render_developer_diagnostics(msg["meta"])
            else:
                st.markdown(msg["content"])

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
                hitl = response_data.get("hitl") or {}
                if hitl.get("requires_review") and hitl.get("status") == "PENDING_REVIEW":
                    # Gate unapproved high-risk drafts behind human approval in chat
                    placeholder.empty()
                    _render_user_message(
                        response_data["answer"],
                        response_data,
                        tenant_id=tenant_id,
                        msg_key="live",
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
        "**Benchmarking Notice:** All evaluation scores below are measured on a small "
        "**fictional** compliance and shipping dataset (`eval/eval_dataset.json`). "
        "They are intended for local quality tracking and technical walkthroughs, not "
        "production regulatory certification."
    )

    ragas_data = _load_eval_json("ragas_eval_latest.json")
    offline_data = _load_eval_json("offline_eval_latest.json") or _load_eval_json("latest_eval.json")

    st.subheader("1. RAGAS LLM-as-a-Judge Evaluation (`eval/results/ragas_eval_latest.json`)")
    if ragas_data:
        is_real = bool(ragas_data.get("is_real_ragas_run", False))
        status = str(ragas_data.get("status", "unknown")).upper()
        badge = "REAL RAGAS RUN" if is_real else "NOT A REAL RAGAS RUN"
        st.caption(
            f"**Source:** `{badge}` | **Status:** `{status}` | "
            f"**Run Date (UTC):** `{ragas_data.get('run_timestamp_utc', 'n/a')}` | "
            f"**Dataset Size:** `{ragas_data.get('dataset_size', 0)}` fictional grounded Q&A cases | "
            f"**Model / Judge:** `{ragas_data.get('judge_model', 'n/a')}` | "
            f"**Embeddings:** `{ragas_data.get('embedding_provider', 'n/a')}` "
            f"(`{ragas_data.get('embedding_dimension', 'n/a')}-d`)"
        )

        summary = ragas_data.get("summary") or {}
        valid_counts = ragas_data.get("valid_counts") or {}
        n_total = int(ragas_data.get("dataset_size", 0))

        cols = st.columns(4)
        metric_specs = [
            ("context_precision", "Context Precision"),
            ("context_recall", "Context Recall"),
            ("faithfulness", "Faithfulness"),
            ("answer_relevancy", "Answer Relevance"),
        ]
        for col, (key, label) in zip(cols, metric_specs):
            val = summary.get(key)
            val_str = f"{val:.3f}" if isinstance(val, (int, float)) else "N/A"
            scored = valid_counts.get(key, 0)
            col.metric(label, val_str, delta=f"{scored}/{n_total} scored", delta_color="off")

        if ragas_data.get("embedding_note"):
            st.caption(ragas_data["embedding_note"])

        if ragas_data.get("errors"):
            with st.expander(f"Run Warnings / Errors ({len(ragas_data['errors'])})", expanded=False):
                for err in ragas_data["errors"]:
                    st.code(str(err))

        per_q = ragas_data.get("per_question_results") or []
        if per_q:
            table_rows = []
            for row in per_q:
                sc = row.get("scores") or {}
                table_rows.append(
                    {
                        "ID": row.get("id"),
                        "Question": row.get("question", "")[:90],
                        "Context Precision": sc.get("context_precision"),
                        "Context Recall": sc.get("context_recall"),
                        "Faithfulness": sc.get("faithfulness"),
                        "Answer Relevance": sc.get("answer_relevancy"),
                    }
                )
            st.dataframe(table_rows, use_container_width=True)

            with st.expander("Per-Question Answers, References & Retrieved Contexts", expanded=False):
                for row in per_q:
                    sc = row.get("scores") or {}
                    st.markdown(f"**{row.get('id')} — {row.get('question')}**")
                    st.caption(
                        f"Precision={sc.get('context_precision')} | Recall={sc.get('context_recall')} | "
                        f"Faithfulness={sc.get('faithfulness')} | Relevance={sc.get('answer_relevancy')}"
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
        page_title="RouteWise AI — International Shipping Risk Assistant",
        page_icon="🚢",
        layout="wide",
    )

    # Direct token-protected reviewer link (?review_id=rev-...&tenant_id=...&token=...)
    qp = st.query_params
    if qp.get("review_id"):
        _render_protected_reviewer_page(
            review_id=str(qp.get("review_id")),
            tenant_id=str(qp.get("tenant_id", "tenant-acme")),
            token=str(qp.get("token", "")),
        )
        return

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
        tab_chat, tab_shipments, tab_hitl, tab_eval = st.tabs(
            [
                "Chat Assistant",
                "Shipment Records (Fictional)",
                "Human Review Queue (Admin)",
                "Evaluation Results",
            ]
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
                "Token-protected local review queue. Approving or rejecting requires the "
                "one-time cryptographic approval token sent to the configured `REVIEWER_EMAIL` "
                "(or logged to the Simulated Email Outbox below when `EMAIL_PROVIDER=simulated`)."
            )

            sim_box = _get_json("/api/v1/reviews/simulated-emails", {"tenant_id": tenant_id})
            if sim_box and sim_box.get("emails"):
                with st.expander(
                    f"Simulated Reviewer Email Outbox ({len(sim_box['emails'])})", expanded=False
                ):
                    st.caption(
                        "Local simulation (`EMAIL_PROVIDER=simulated`). Switch to `EMAIL_PROVIDER=smtp` "
                        "in `.env` with a Gmail App Password to send real emails."
                    )
                    for mail in sim_box["emails"][:5]:
                        st.markdown(
                            f"- **`{mail['review_id']}`** → `{mail['to']}` | `{mail['subject']}`  \n"
                            f"  [Open Protected Review Page]({mail['review_url']})"
                        )
                        st.code(mail["body"], language="text")

            reviews = _get_json("/api/v1/reviews", {"tenant_id": tenant_id}) or []
            if not reviews:
                st.info("No flagged responses pending review for this organization.")
            for rev in reviews:
                with st.container(border=True):
                    st.markdown(
                        f"**`{rev['review_id']}`** — Status: `{rev['status']}` | "
                        f"Email: `{rev.get('email_status', 'NOT_SENT')}` | "
                        f"User: `{rev['user_id']}` | Conv: `{rev['conversation_id']}`"
                    )
                    if rev.get("email_error"):
                        st.caption(f"Email warning: `{rev['email_error']}`")
                    st.markdown(f"**Question:** {rev['question']}")
                    st.markdown("**Triggers:** " + "; ".join(rev.get("risk_reasons", [])))
                    with st.expander("View Draft Answer"):
                        st.markdown(rev["draft_answer"])
                    if rev["status"] == "PENDING_REVIEW":
                        tok = st.text_input(
                            "One-time Approval Token (from reviewer email)",
                            type="password",
                            key=f"tok_{rev['review_id']}",
                        )
                        note = st.text_input("Reviewer note", key=f"note_{rev['review_id']}")
                        c1, c2 = st.columns(2)
                        if c1.button("Approve", key=f"approve_{rev['review_id']}"):
                            code, body = _post_json(
                                f"/api/v1/reviews/{rev['review_id']}/decision",
                                {
                                    "decision": "APPROVED",
                                    "approval_token": tok,
                                    "reviewer_note": note,
                                },
                                params={"tenant_id": tenant_id},
                            )
                            if code == 200:
                                st.success("Approved.")
                                st.rerun()
                            else:
                                st.error(body.get("detail", f"Rejected request (HTTP {code})."))
                        if c2.button("Reject", key=f"reject_{rev['review_id']}"):
                            code, body = _post_json(
                                f"/api/v1/reviews/{rev['review_id']}/decision",
                                {
                                    "decision": "REJECTED",
                                    "approval_token": tok,
                                    "reviewer_note": note,
                                },
                                params={"tenant_id": tenant_id},
                            )
                            if code == 200:
                                st.warning("Rejected.")
                                st.rerun()
                            else:
                                st.error(body.get("detail", f"Rejected request (HTTP {code})."))
                    elif rev.get("reviewer_note"):
                        st.caption(f"Reviewer note: {rev['reviewer_note']}")

        with tab_eval:
            _render_evaluation_results_tab()


if __name__ == "__main__":
    main()
