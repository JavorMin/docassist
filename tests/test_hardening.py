"""P7: one test per failure-handling row of the plan (section 12)."""
import time

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app import config, embed, index
from app.answer import OfflineLLM, run_turn
from app.main import create_app
from app.parse import PdfWriter

FACT = "The Leeds depot closes at 17:00 on Fridays and opens again at 07:00 on Monday morning."
FILLER = "The team keeps the shared records up to date and reviews open questions with the people involved. " * 4


def small_pdf(fact: str = FACT, pages: int = 3, blank_first: bool = False) -> bytes:
    w = PdfWriter(header="Test Co | Depot handbook")
    for i in range(pages):
        w.new_page()
        if blank_first and i == 0:
            w.page.draw_rect(pymupdf.Rect(100, 100, 400, 400), color=(0, 0, 0), fill=(0.8, 0.8, 0.8))  # "scan": no text
            continue
        w.add("h2", f"Section {i + 1}")
        w.add("body", fact if i == pages - 1 else FILLER)
    return w.tobytes()


def wait_ready(client, doc_id, timeout=120) -> dict:
    t = time.time()
    while time.time() - t < timeout:
        d = client.get(f"/api/documents/{doc_id}").json()
        if d["status"] in ("ready", "failed"):
            return d
        time.sleep(0.2)
    raise AssertionError("ingestion did not finish")


@pytest.fixture()
def app_client(empty_store):
    with TestClient(create_app(store=empty_store, llm=OfflineLLM(empty_store))) as c:
        yield c


def _upload(client, name, data, mime="application/octet-stream"):
    return client.post("/api/documents", files=[("files", (name, data, mime))])


def test_bad_uploads_rejected_and_nothing_half_ingested(app_client, empty_store, monkeypatch):
    enc = pymupdf.open(stream=small_pdf(), filetype="pdf").tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="o", user_pw="u")
    cases = [
        ("tool.exe", b"MZ\x90\x00", 415, "unsupported file type"),
        ("fake.pdf", b"hello, I am not a PDF at all", 400, "magic bytes"),
        ("locked.pdf", enc, 400, "encrypted"),
        ("empty.txt", b"", 400, "empty"),
        ("latin1.txt", "caf\xe9 ".encode("latin-1") * 40, 400, "UTF-8"),
        ("tiny.md", b"# hi", 400, "almost no text"),
        ("cyrillic.txt", ("Здравей, това е тестов документ. " * 5).encode(), 400, "Latin-1"),
    ]
    for name, data, status, msg in cases:
        r = _upload(app_client, name, data)
        assert r.status_code == status, (name, r.text)
        assert msg in r.json()["detail"], (name, r.json())
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 1000)
    r = _upload(app_client, "big.pdf", small_pdf())
    assert r.status_code == 413 and "larger than" in r.json()["detail"]
    assert app_client.get("/api/documents").json() == []
    assert list(empty_store.uploads.iterdir()) == []


def test_upload_dedupe_progress_and_scanned_page_warning(app_client):
    data = small_pdf(blank_first=True)
    r = _upload(app_client, "depot handbook.pdf", data, "application/pdf")
    assert r.status_code == 202
    doc = r.json()["documents"][0]
    assert doc["status"] == "queued" and not doc["duplicate"]
    d = wait_ready(app_client, doc["id"])
    assert d["status"] == "ready" and d["progress"] == 1.0 and d["n_pages"] == 3
    assert d["no_text_pages"] == 1  # flagged, but the document is still usable:
    out = app_client.post("/api/query", json={"question": "When does the Leeds depot close on Fridays?"}).json()
    assert any(c["page"] == 3 for c in out["citations"]) and "17:00" in out["answer"]
    again = _upload(app_client, "copy.pdf", data, "application/pdf").json()["documents"][0]
    assert again["duplicate"] and again["id"] == doc["id"]
    assert len(app_client.get("/api/documents").json()) == 1


def test_text_and_markdown_upload(app_client):
    md = ("# Depot FAQ\n\n" + FACT + "\n\n" + FILLER).encode()
    r = _upload(app_client, "faq.md", md, "text/markdown")
    d = wait_ready(app_client, r.json()["documents"][0]["id"])
    assert d["status"] == "ready" and d["mime"] == "text/markdown"
    out = app_client.post("/api/query", json={"question": "When does the Leeds depot close on Fridays?"}).json()
    img = app_client.get(out["citations"][0]["image_url"])
    assert img.status_code == 200 and int(img.headers["X-Highlight-Rects"]) >= 1


def test_embedding_failure_marks_failed_then_retry(app_client, empty_store, monkeypatch):
    def boom(texts, batch_size=32):
        raise RuntimeError("embedding backend unavailable")

    monkeypatch.setattr(embed, "passages", boom)
    doc = _upload(app_client, "a.pdf", small_pdf(), "application/pdf").json()["documents"][0]
    d = wait_ready(app_client, doc["id"])
    assert d["status"] == "failed" and "embedding backend unavailable" in d["error"]
    with empty_store.db() as con:  # partial rows removed so a retry is clean
        assert con.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0
        assert con.execute("SELECT count(*) FROM pages").fetchone()[0] == 0
        assert con.execute("SELECT count(*) FROM chunks_fts").fetchone()[0] == 0
    assert empty_store.qdrant.count(index.COLLECTION).count == 0
    monkeypatch.undo()
    assert app_client.post(f"/api/documents/{doc['id']}/retry").status_code == 202
    assert wait_ready(app_client, doc["id"])["status"] == "ready"
    assert app_client.post(f"/api/documents/{doc['id']}/retry").status_code == 409  # only failed docs


def test_delete_removes_everything(app_client, empty_store):
    doc = _upload(app_client, "a.pdf", small_pdf(), "application/pdf").json()["documents"][0]
    wait_ready(app_client, doc["id"])
    assert app_client.delete(f"/api/documents/{doc['id']}").json() == {"deleted": doc["id"]}
    with empty_store.db() as con:
        for table in ("documents", "pages", "chunks", "chunks_fts"):
            assert con.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0, table
    assert empty_store.qdrant.count(index.COLLECTION).count == 0
    assert list(empty_store.uploads.iterdir()) == []
    assert app_client.delete(f"/api/documents/{doc['id']}").status_code == 404


class SpyLLM(OfflineLLM):
    calls = 0

    def answer(self, question, chunks):
        SpyLLM.calls += 1
        yield from super().answer(question, chunks)


def test_gate_never_calls_llm_without_context(store):
    spy = SpyLLM(store)
    done = list(run_turn(store, spy, "Who is the chief executive of Acme Supplies Ltd?"))[-1][1]
    assert done["abstained"] and SpyLLM.calls == 0
    assert "Closest sections" in done["answer"]  # suggestions instead of an invented answer


def test_client_disconnect_persists_partial_answer(store, offline):
    gen = run_turn(store, offline, "What is the refund policy?")
    assert next(gen)[0] == "sources"
    name, data = next(gen)
    assert name == "delta"
    gen.close()  # what Starlette does when the browser goes away
    with store.db() as con:
        msg = con.execute("SELECT * FROM messages WHERE role='assistant' ORDER BY id DESC LIMIT 1").fetchone()
        log = con.execute("SELECT * FROM retrieval_logs WHERE message_id=?", (msg["id"],)).fetchone()
    assert msg["content"] == data["text"].strip() and log is not None


def test_index_mismatch_refuses_to_query(app_client, empty_store):
    doc = _upload(app_client, "a.pdf", small_pdf(), "application/pdf").json()["documents"][0]
    wait_ready(app_client, doc["id"])
    with empty_store.db() as con:
        con.execute("UPDATE settings SET value='some/other-model' WHERE key='embedding_model'")
    r = app_client.post("/api/query", json={"question": "When does the depot close?"})
    assert r.status_code == 409 and "Re-embed" in r.json()["detail"]
    assert index.reindex(empty_store) > 0
    assert app_client.post("/api/query", json={"question": "When does the depot close?"}).status_code == 200


def test_demo_guard_rate_limit_and_budget(app_client, empty_store, monkeypatch):
    doc = _upload(app_client, "a.pdf", small_pdf(), "application/pdf").json()["documents"][0]
    wait_ready(app_client, doc["id"])
    monkeypatch.setattr(config, "DEMO_GUARD", True)
    monkeypatch.setattr(config, "DEMO_RATE_PER_IP_PER_HOUR", 2)
    q = {"question": "When does the depot close?"}
    assert [app_client.post("/api/query", json=q).status_code for _ in range(3)] == [200, 200, 429]
    monkeypatch.setattr(config, "DEMO_RATE_PER_IP_PER_HOUR", 100)
    with empty_store.db() as con:
        con.execute("INSERT INTO retrieval_logs(question, candidates_json, timings_json, cost_usd) VALUES ('x','[]','{}', 5)")
    r = app_client.post("/api/chat", json=q)
    assert r.status_code == 429 and "budget" in r.json()["detail"]
