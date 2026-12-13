"""Integration tests for FastAPI endpoints: health, chat, SSE streaming, conversations, cache, HITL."""

from __future__ import annotations


def test_health_endpoint(api_client):
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["mode"] == "demo"
    assert body["components"]["database"]["status"] == "ok"
    assert body["components"]["vector_store"]["status"] == "ok"


def test_chat_and_cache_hit_and_invalidation(api_client):
    payload = {
        "message": "Summarize status and risk for shipment SHP-2026-1001.",
        "tenant_id": "tenant-acme",
        "user_id": "alice-ops",
    }
    r1 = api_client.post("/api/v1/chat", json=payload)
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["cache_status"] == "MISS"
    assert "SHP-2026-1001" in d1["referenced_shipment_ids"]

    # New conversation with same standalone question -> semantic cache HIT
    r2 = api_client.post("/api/v1/chat", json=payload)
    assert r2.status_code == 200
    assert r2.json()["cache_status"] == "HIT"

    # Invalidate shipment cache -> next query must MISS
    inv = api_client.post("/api/v1/shipments/SHP-2026-1001/invalidate-cache?tenant_id=tenant-acme")
    assert inv.status_code == 200
    assert inv.json()["invalidated_cache_entries"] >= 1

    r3 = api_client.post("/api/v1/chat", json=payload)
    assert r3.status_code == 200
    assert r3.json()["cache_status"] == "MISS"


def test_sse_streaming_endpoint(api_client):
    payload = {
        "message": "How do operations teams resolve a HOLD_VET_CERT_MISSING customs hold on Aged Gouda Cheese?",
        "tenant_id": "tenant-acme",
        "user_id": "alice-ops",
    }
    with api_client.stream("POST", "/api/v1/chat/stream", json=payload) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        body = "".join(resp.iter_text())
    assert "event: status" in body
    assert "event: tool_trace" in body
    assert "event: chunk" in body
    assert "event: complete" in body
    assert "Veterinary" in body or "veterinary" in body


def test_conversation_list_and_resume_and_hitl_decision(api_client):
    chat_resp = api_client.post(
        "/api/v1/chat",
        json={
            "message": "Assess risk and weather for shipment SHP-2026-1001.",
            "tenant_id": "tenant-acme",
            "user_id": "alice-ops",
        },
    ).json()
    conv_id = chat_resp["conversation_id"]

    convs = api_client.get("/api/v1/conversations?tenant_id=tenant-acme&user_id=alice-ops").json()
    assert any(c["conversation_id"] == conv_id for c in convs)

    detail = api_client.get(
        f"/api/v1/conversations/{conv_id}?tenant_id=tenant-acme&user_id=alice-ops"
    ).json()
    assert detail["conversation_id"] == conv_id
    assert len(detail["messages"]) == 2
    assert detail["agent_state"]["turn_count"] == 1

    # Ordinary demo user (user1) must NOT access admin review queue (403)
    assert api_client.get("/api/v1/reviews?tenant_id=tenant-acme").status_code == 403

    # Authorized admin sees pending review for milk cold-chain excursion + storm SHP-2026-1001
    reviews = api_client.get(
        "/api/v1/reviews?tenant_id=tenant-acme", headers=api_client.admin_headers
    ).json()
    assert len(reviews) >= 1
    rev_id = reviews[0]["review_id"]

    # Guessing review_id without valid token must be rejected (403) even for admin
    bad_dec = api_client.post(
        f"/api/v1/reviews/{rev_id}/decision?tenant_id=tenant-acme",
        headers=api_client.admin_headers,
        json={
            "decision": "APPROVED",
            "approval_token": "wrong-guessed-token-1234",
            "reviewer_note": "Unauthorized guess",
        },
    )
    assert bad_dec.status_code == 403

    # Fetch the one-time approval token from the simulated reviewer email outbox (admin only)
    sim_box = api_client.get(
        "/api/v1/reviews/simulated-emails?tenant_id=tenant-acme", headers=api_client.admin_headers
    ).json()
    mail = next(m for m in sim_box["emails"] if m["review_id"] == rev_id)
    decided = api_client.post(
        f"/api/v1/reviews/{rev_id}/decision?tenant_id=tenant-acme",
        headers=api_client.admin_headers,
        json={
            "decision": "APPROVED",
            "approval_token": mail["approval_token"],
            "reviewer_note": "Verified milk reefer temperature log & Rotterdam contingency.",
        },
    )
    assert decided.status_code == 200
    assert decided.json()["status"] == "APPROVED"
    assert decided.json()["decided_by"] == "admin"
    assert decided.json()["decided_at"] != ""


def test_safe_400_on_invalid_conversation_identifier(api_client):
    resp = api_client.post(
        "/api/v1/chat",
        json={"message": "Hello", "conversation_id": "bad;conv!"},
    )
    assert resp.status_code == 400
    assert "Invalid conversation_id" in resp.json()["detail"]
