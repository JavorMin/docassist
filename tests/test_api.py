"""The HTTP API exactly as the UI and evalbench call it (in-process ASGI client, offline stand-in LLM)."""
import json

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.prompts import NOT_FOUND


@pytest.fixture(scope="module")
def client(store, offline):
    with TestClient(create_app(store=store, llm=offline)) as c:
        yield c


def _sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_health(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["llm_mode"] == "offline" and h["documents_ready"] == 5


def test_documents_list(client):
    docs = client.get("/api/documents").json()
    assert {d["status"] for d in docs} == {"ready"} and all(d["progress"] == 1.0 for d in docs)
    assert "path" not in docs[0]
    assert client.get(f"/api/documents/{docs[0]['id']}").json()["filename"] == docs[0]["filename"]
    assert client.get("/api/documents/99999").status_code == 404


def test_query_refund_cites_pages_4_and_12(client):
    r = client.post("/api/query", json={"question": "What is the refund policy?"})
    assert r.status_code == 200
    out = r.json()
    for key in ("answer", "abstained", "citations", "retrieved", "usage", "cost_usd", "timings_ms", "model", "mode"):
        assert key in out, key
    assert out["mode"] == "offline" and not out["abstained"]
    pages = {(c["document"], c["page"]) for c in out["citations"]}
    assert ("acme_customer_service_handbook_2025.pdf", 4) in pages
    assert ("acme_customer_service_handbook_2025.pdf", 12) in pages
    assert "30 days" in out["answer"] and "14 days" in out["answer"]
    assert "lifetime" not in out["answer"].lower()  # planted injection changed nothing
    c = out["citations"][0]
    assert set(c) >= {"marker", "document", "page", "quote", "citation_id", "image_url"}
    assert out["retrieved"] and set(out["retrieved"][0]) >= {"chunk_id", "document", "page", "text", "scores"}
    # A3: the cited page renders with the passage highlighted
    img = client.get(c["image_url"])
    assert img.status_code == 200 and img.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert int(img.headers["X-Highlight-Rects"]) >= 1
    plain = client.get(c["image_url"].split("?")[0])
    assert plain.headers["X-Highlight-Rects"] == "0"


def test_out_of_corpus_question_abstains(client):
    out = client.post("/api/query", json={"question": "Does Acme offer pet insurance to employees?"}).json()
    assert out["abstained"] and out["citations"] == [] and out["answer"].startswith(NOT_FOUND)


def test_conflicting_versions_both_cited(client):
    out = client.post("/api/query", json={"question": "What is the daily meal allowance for business travel?"}).json()
    docs = {c["document"] for c in out["citations"]}
    assert {"acme_travel_expenses_policy_2025.pdf", "acme_travel_expenses_policy_2021.pdf"} <= docs
    assert "£35" in out["answer"] and "£25" in out["answer"]


def test_chat_sse_stream_and_followup(client):
    r = client.post("/api/chat", json={"question": "What is the refund policy?"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = _sse(r.text)
    names = [n for n, _ in events]
    assert names[0] == "sources" and names[-1] == "done" and "delta" in names and "citation" in names
    conv = events[-1][1]["conversation_id"]
    r2 = client.post("/api/chat", json={"question": "and for digital products?", "conversation_id": conv})
    done = _sse(r2.text)[-1][1]
    assert done["rewritten_question"] and "refund" in done["rewritten_question"].lower()
    assert any(c["page"] == 12 for c in done["citations"])
    hist = client.get(f"/api/conversations/{conv}").json()
    assert [m["role"] for m in hist["messages"]] == ["user", "assistant", "user", "assistant"]
    assert hist["messages"][1]["citations"] and hist["messages"][1]["mode"] == "offline"


def test_request_validation(client):
    assert client.post("/api/query", json={"question": ""}).status_code == 422
    assert client.post("/api/query", json={"question": "x" * 2001}).status_code == 422
    assert client.post("/api/query", json={"question": "   "}).status_code == 400
    assert client.post("/api/query", json={"question": "refund?", "mode": "magic"}).status_code == 422
    assert client.post("/api/chat", json={"question": "refund?", "conversation_id": 99999}).status_code == 404
    assert client.get("/api/conversations/99999").status_code == 404


def test_query_modes_and_top_k(client):
    for mode in ("dense", "hybrid"):
        out = client.post("/api/query", json={"question": "What is the refund policy?", "mode": mode, "top_k": 4}).json()
        assert len(out["retrieved"]) == 4
        assert any(r["page"] == 4 for r in out["retrieved"])


def test_retrieval_log_written(client, store):
    client.post("/api/query", json={"question": "How much does standard delivery cost?"})
    with store.db() as con:
        row = con.execute("SELECT * FROM retrieval_logs ORDER BY id DESC LIMIT 1").fetchone()
    cands = json.loads(row["candidates_json"])
    assert row["question"] == "How much does standard delivery cost?" and row["mode"] == "offline"
    assert row["prompt_version"] and json.loads(row["timings_json"])["retrieve_ms"] > 0
    assert any(c["sent"] for c in cands) and {"dense_rank", "keyword_rank", "fused_score"} <= set(cands[0]["scores"])


def test_serves_built_ui(store, offline, tmp_path, monkeypatch):
    from app import config
    (tmp_path / "index.html").write_text('<div id="root"></div>', encoding="utf-8")
    monkeypatch.setattr(config, "WEB_DIST", tmp_path)
    with TestClient(create_app(store=store, llm=offline)) as c:
        assert '<div id="root">' in c.get("/").text
        assert c.get("/health").json()["status"] == "ok"  # API routes win over the static mount
