"""HTTP API + SSE + the built React app.

    uv run uvicorn app.main:app --port 8101
"""
import itertools
import json
import logging
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, render
from .answer import get_llm, run_turn
from .index import IndexMismatch, Store, UploadError, Worker, add_upload, delete_document

log = logging.getLogger("docassist")


class ChatIn(BaseModel):
    question: str = Field(min_length=1, max_length=config.MAX_QUESTION_CHARS)
    conversation_id: int | None = None
    mode: str | None = Field(default=None, pattern="^(dense|hybrid|hybrid_rerank)$")
    top_k: int | None = Field(default=None, ge=1, le=20)


def _doc_json(row) -> dict:
    d = dict(row)
    d.pop("path", None)
    d.pop("parse_meta_json", None)
    d["progress"] = round(d["pages_done"] / d["n_pages"], 3) if d["n_pages"] else 0.0
    return d


def create_app(store: Store | None = None, llm=None) -> FastAPI:
    state: dict = {}
    hits: dict[str, deque] = defaultdict(deque)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["store"] = store or Store(config.DATA_DIR)
        state["llm"] = llm or get_llm(state["store"])
        state["worker"] = Worker(state["store"])
        state["worker"].start()
        log.info("docassist ready: llm=%s model=%s", state["llm"].mode, state["llm"].model)
        yield
        state["worker"].stop()
        if store is None:
            state["store"].close()

    app = FastAPI(title="docassist", lifespan=lifespan)

    def S() -> Store:
        return state["store"]

    def guard(request: Request):
        """Demo guard: per-IP hourly limit + daily spend cap -> 429. Off unless DEMO_GUARD=true."""
        if not config.DEMO_GUARD:
            return
        ip = request.client.host if request.client else "?"
        now = time.time()
        q = hits[ip]
        while q and now - q[0] > 3600:
            q.popleft()
        if len(q) >= config.DEMO_RATE_PER_IP_PER_HOUR:
            raise HTTPException(429, "Rate limit: too many questions from this address in the last hour.")
        with S().db() as con:
            spent = con.execute("SELECT coalesce(sum(cost_usd), 0) FROM retrieval_logs WHERE date(created_at)=date('now')").fetchone()[0]
        if spent >= config.DEMO_DAILY_BUDGET_USD:
            raise HTTPException(429, "The demo's daily budget is used up. Try again tomorrow.")
        q.append(now)

    @app.get("/health")
    def health():
        with S().db() as con:
            docs = con.execute("SELECT count(*) FROM documents WHERE status='ready'").fetchone()[0]
            chunks = con.execute("SELECT count(*) FROM chunks").fetchone()[0]
        return {"status": "ok", "llm_mode": state["llm"].mode, "model": state["llm"].model,
                "embedding_model": config.EMBEDDING_MODEL, "retrieval_mode": config.RETRIEVAL_MODE,
                "documents_ready": docs, "chunks": chunks}

    # ------------------------------------------------------------ documents

    @app.post("/api/documents", status_code=202)
    async def upload(files: list[UploadFile] = File(...)):
        out, errors = [], []
        for f in files:
            data = await f.read(config.MAX_UPLOAD_BYTES + 1)
            try:
                doc, created = add_upload(S(), f.filename or "document", data)
            except UploadError as e:
                errors.append({"filename": f.filename, "status": e.status, "error": e.message})
                continue
            if created:
                state["worker"].submit(doc["id"])
            out.append(_doc_json(doc) | {"duplicate": not created})
        if not out:
            first = errors[0]
            return JSONResponse({"detail": first["error"], "errors": errors}, status_code=first["status"])
        return {"documents": out, "errors": errors}

    @app.get("/api/documents")
    def list_documents():
        with S().db() as con:
            return [_doc_json(r) for r in con.execute("SELECT * FROM documents ORDER BY id")]

    @app.get("/api/documents/{doc_id}")
    def get_document(doc_id: int):
        with S().db() as con:
            row = con.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
        if not row:
            raise HTTPException(404, "document not found")
        return _doc_json(row)

    @app.delete("/api/documents/{doc_id}")
    def remove_document(doc_id: int):
        try:
            if not delete_document(S(), doc_id):
                raise HTTPException(404, "document not found")
        except UploadError as e:
            raise HTTPException(e.status, e.message)
        return {"deleted": doc_id}

    @app.post("/api/documents/{doc_id}/retry", status_code=202)
    def retry_document(doc_id: int):
        with S().db() as con:
            row = con.execute("SELECT status FROM documents WHERE id=?", (doc_id,)).fetchone()
            if not row:
                raise HTTPException(404, "document not found")
            if row["status"] != "failed":
                raise HTTPException(409, "only failed documents can be retried")
            con.execute("UPDATE documents SET status='queued', error=NULL WHERE id=?", (doc_id,))
        state["worker"].submit(doc_id)
        return {"queued": doc_id}

    @app.get("/api/documents/{doc_id}/pages/{page_no}/image")
    def page_image(doc_id: int, page_no: int, citation_id: int | None = None):
        try:
            png, n = render.page_png(S(), doc_id, page_no, citation_id)
        except render.NotFound as e:
            raise HTTPException(404, str(e))
        return Response(png, media_type="image/png", headers={"X-Highlight-Rects": str(n), "Cache-Control": "max-age=3600"})

    # ------------------------------------------------------------ questions

    def _turn(body: ChatIn):
        return run_turn(S(), state["llm"], body.question, body.conversation_id, body.mode, body.top_k)

    def _first(gen):
        """Run the generator up to its first event so request errors become HTTP errors, not stream errors."""
        try:
            first = next(gen)
        except KeyError as e:
            raise HTTPException(404, str(e).strip("'"))
        except IndexMismatch as e:
            raise HTTPException(409, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        return first

    @app.post("/api/chat", dependencies=[Depends(guard)])
    def chat(body: ChatIn):
        gen = _turn(body)
        first = _first(gen)

        def sse():
            try:
                for name, data in itertools.chain([first], gen):  # lazily: stream as generated
                    yield f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
            finally:
                gen.close()  # client disconnect: stop generating, persist what was generated

        return StreamingResponse(sse(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/query", dependencies=[Depends(guard)])
    def query(body: ChatIn):
        """Non-streaming JSON for evaluations (evalbench calls this)."""
        gen = _turn(body)
        events = [_first(gen), *gen]
        name, data = events[-1]
        if name == "error":
            return JSONResponse({"detail": data["message"], **data}, status_code=502)
        return data

    @app.get("/api/conversations/{conv_id}")
    def conversation(conv_id: int):
        with S().db() as con:
            if not con.execute("SELECT 1 FROM conversations WHERE id=?", (conv_id,)).fetchone():
                raise HTTPException(404, "conversation not found")
            msgs = [dict(r) for r in con.execute("SELECT * FROM messages WHERE conversation_id=? ORDER BY id", (conv_id,))]
            for m in msgs:
                m["citations"] = [dict(r) for r in con.execute(
                    "SELECT ci.*, ch.document_id, d.filename AS document FROM citations ci JOIN chunks ch ON ch.id=ci.chunk_id"
                    " JOIN documents d ON d.id=ch.document_id WHERE ci.message_id=? ORDER BY ci.marker_no", (m["id"],))]
        return {"id": conv_id, "messages": msgs}

    if config.WEB_DIST.exists():
        app.mount("/", StaticFiles(directory=config.WEB_DIST, html=True), name="web")
    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = create_app()
