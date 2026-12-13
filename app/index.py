"""Storage (SQLite + Qdrant local) and the ingestion job.

    uv run python -m app.index ingest corpus          # ingest a folder, print stats
    uv run python -m app.index chunkstats corpus      # parse + chunk only, print histogram
    uv run python -m app.index reindex                # re-embed every chunk (after a model change)
"""
import argparse
import hashlib
import json
import logging
import queue
import re
import threading
import time
from pathlib import Path

import pymupdf
from qdrant_client import QdrantClient, models

from . import chunk, config, db, embed, parse

log = logging.getLogger("docassist")
COLLECTION = "chunks"
EXTENSIONS = {".pdf": "application/pdf", ".md": "text/markdown", ".txt": "text/plain"}
BUSY = ("queued", "parsing", "chunking", "embedding")


class UploadError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class IndexMismatch(Exception):
    pass


class Store:
    """One data directory: SQLite file, Qdrant local folder, uploaded files."""

    def __init__(self, data_dir: Path, chunk_size: int = config.CHUNK_SIZE):
        self.dir = Path(data_dir)
        self.chunk_size = chunk_size
        self.db_path = self.dir / "docassist.sqlite3"
        self.uploads = self.dir / "uploads"
        self.uploads.mkdir(parents=True, exist_ok=True)
        db.init(self.db_path)
        self.qdrant = QdrantClient(path=str(self.dir / "qdrant"))
        # ponytail: one lock around Qdrant local mode (not thread-safe); Qdrant server/cloud if concurrency matters
        self.qlock = threading.Lock()
        with self.qlock:
            if not self.qdrant.collection_exists(COLLECTION):
                self.qdrant.create_collection(
                    COLLECTION, vectors_config=models.VectorParams(size=config.EMBEDDING_DIM, distance=models.Distance.COSINE)
                )

    def db(self):
        return db.connect(self.db_path)

    def close(self):
        self.qdrant.close()


# ---------------------------------------------------------------- upload

def _safe_name(name: str) -> str:
    name = Path(name.replace("\\", "/")).name
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip(" .")
    return name[:200] or "document"


def add_upload(store: Store, filename: str, data: bytes) -> tuple[dict, bool]:
    """Validate, dedupe by sha256, save. Returns (document row, created)."""
    name = _safe_name(filename)
    ext = Path(name).suffix.lower()
    if ext not in EXTENSIONS:
        raise UploadError(415, f"{name}: unsupported file type; use PDF, Markdown or TXT")
    if not data:
        raise UploadError(400, f"{name}: file is empty")
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise UploadError(413, f"{name}: larger than {config.MAX_UPLOAD_BYTES // 2**20} MB")
    sha = hashlib.sha256(data).hexdigest()
    with store.db() as con:
        row = con.execute("SELECT * FROM documents WHERE sha256=?", (sha,)).fetchone()
        if row:
            return dict(row), False
    if ext == ".pdf":
        if not data.startswith(b"%PDF-"):
            raise UploadError(400, f"{name}: not a PDF (bad magic bytes)")
        try:
            with pymupdf.open(stream=data, filetype="pdf") as doc:
                if doc.needs_pass or doc.is_encrypted:
                    raise UploadError(400, f"{name}: PDF is encrypted / password protected")
                if not 1 <= doc.page_count <= config.MAX_PAGES:
                    raise UploadError(400, f"{name}: page count {doc.page_count} outside 1..{config.MAX_PAGES}")
        except UploadError:
            raise
        except Exception as e:
            raise UploadError(400, f"{name}: PDF could not be opened ({e})")
        pdf_path = store.uploads / f"{sha}.pdf"
        pdf_path.write_bytes(data)
    else:
        if b"\x00" in data:
            raise UploadError(400, f"{name}: binary data in a text file")
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise UploadError(400, f"{name}: text file is not UTF-8")
        if len(text.strip()) < parse.MIN_TEXT_CHARS:
            raise UploadError(400, f"{name}: text file has almost no text")
        if bad := parse.unsupported_chars(text):
            raise UploadError(400, f"{name}: text files must use Latin-1 characters (found {bad[:10]!r}); "
                                   "convert the file to PDF to upload other scripts")
        (store.uploads / f"{sha}{ext}").write_bytes(data)
        pdf_path = store.uploads / f"{sha}.derived.pdf"
        pdf_path.write_bytes(parse.text_to_pdf(text))
    with store.db() as con:
        cur = con.execute(
            "INSERT INTO documents(filename, sha256, mime, path, status) VALUES (?,?,?,?, 'queued')",
            (name, sha, EXTENSIONS[ext], str(pdf_path)),
        )
        row = con.execute("SELECT * FROM documents WHERE id=?", (cur.lastrowid,)).fetchone()
    return dict(row), True


# ---------------------------------------------------------------- ingestion job

def _set(store: Store, doc_id: int, **fields):
    cols = ", ".join(f"{k}=?" for k in fields)
    with store.db() as con:
        con.execute(f"UPDATE documents SET {cols} WHERE id=?", (*fields.values(), doc_id))


def _purge_index(store: Store, doc_id: int):
    """Remove everything derived from a document (pages, chunks, FTS rows, vectors)."""
    with store.db() as con:
        con.execute("DELETE FROM chunks_fts WHERE chunk_id IN (SELECT id FROM chunks WHERE document_id=?)", (doc_id,))
        con.execute("DELETE FROM chunks WHERE document_id=?", (doc_id,))
        con.execute("DELETE FROM pages WHERE document_id=?", (doc_id,))
    with store.qlock:
        store.qdrant.delete(
            COLLECTION,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=doc_id))])
            ),
        )


def check_index(store: Store) -> None:
    with store.db() as con:
        row = con.execute("SELECT value FROM settings WHERE key='embedding_model'").fetchone()
    if row and row["value"] != config.EMBEDDING_MODEL:
        raise IndexMismatch(
            f"The index was built with {row['value']} but the configured embedding model is "
            f"{config.EMBEDDING_MODEL}. Re-embed first: uv run python -m app.index reindex"
        )


def _upsert(store: Store, ids: list[int], vectors, payloads: list[dict]):
    with store.qlock:
        store.qdrant.upsert(
            COLLECTION,
            points=[models.PointStruct(id=i, vector=v.tolist(), payload=p) for i, v, p in zip(ids, vectors, payloads)],
        )


def ingest(store: Store, doc_id: int) -> None:
    """queued -> parsing -> chunking -> embedding -> ready, or -> failed with a clean slate."""
    with store.db() as con:
        doc = dict(con.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone())
    try:
        check_index(store)
        _purge_index(store, doc_id)  # a retry starts clean
        with pymupdf.open(doc["path"]) as d:
            n_pages = d.page_count
        _set(store, doc_id, status="parsing", n_pages=n_pages, pages_done=0, error=None)
        meta, pages = parse.parse_pdf(
            doc["path"], on_page=lambda i: i % 25 == 0 and _set(store, doc_id, pages_done=i)
        )
        no_text = sum(not p.has_text_layer for p in pages)
        _set(store, doc_id, status="chunking", pages_done=0, no_text_pages=no_text, parse_meta_json=json.dumps(meta))
        chunks = chunk.chunk_document(pages, store.chunk_size, config.CHUNK_OVERLAP, embed.count_tokens, config.EMBED_MAX_TOKENS)
        with store.db() as con:
            con.executemany(
                "INSERT INTO pages(document_id, page_no, text, width, height, has_text_layer) VALUES (?,?,?,?,?,?)",
                [(doc_id, i, p.text, p.width, p.height, int(p.has_text_layer)) for i, p in enumerate(pages, 1)],
            )
            ids = []
            for i, c in enumerate(chunks):
                cur = con.execute(
                    "INSERT INTO chunks(document_id, chunk_index, text, page_start, page_end, char_start, char_end, section_path)"
                    " VALUES (?,?,?,?,?,?,?,?)",
                    (doc_id, i, c.text, c.page, c.page, c.char_start, c.char_end, c.section_path),
                )
                ids.append(cur.lastrowid)
            con.executemany("INSERT INTO chunks_fts(text, chunk_id) VALUES (?,?)", [(c.text, i) for c, i in zip(chunks, ids)])
        _set(store, doc_id, status="embedding")
        batch = 64
        for b in range(0, len(chunks), batch):
            part = chunks[b:b + batch]
            vectors = embed.passages([f"{c.section_path}\n{c.text}" for c in part])
            _upsert(store, ids[b:b + batch], vectors, [{"document_id": doc_id, "page": c.page} for c in part])
            _set(store, doc_id, pages_done=part[-1].page)
        with store.db() as con:
            con.execute("INSERT OR IGNORE INTO settings(key, value) VALUES ('embedding_model', ?)", (config.EMBEDDING_MODEL,))
            con.execute("INSERT OR IGNORE INTO settings(key, value) VALUES ('embedding_dim', ?)", (str(config.EMBEDDING_DIM),))
        _set(store, doc_id, status="ready", pages_done=n_pages)
    except Exception as e:
        log.exception("ingest failed for document %s", doc_id)
        try:
            _purge_index(store, doc_id)
        finally:
            _set(store, doc_id, status="failed", error=f"{type(e).__name__}: {e}"[:500])


def delete_document(store: Store, doc_id: int) -> bool:
    with store.db() as con:
        row = con.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
    if not row:
        return False
    if row["status"] in BUSY[1:]:
        raise UploadError(409, "document is being ingested; delete it when it is ready or failed")
    _purge_index(store, doc_id)
    with store.db() as con:
        con.execute("DELETE FROM documents WHERE id=?", (doc_id,))
    for p in store.uploads.glob(f"{row['sha256']}*"):
        p.unlink(missing_ok=True)
    return True


def reindex(store: Store) -> int:
    """Re-embed every chunk with the configured model (index-mismatch recovery)."""
    with store.qlock:
        store.qdrant.delete_collection(COLLECTION)
        store.qdrant.create_collection(
            COLLECTION, vectors_config=models.VectorParams(size=config.EMBEDDING_DIM, distance=models.Distance.COSINE)
        )
    with store.db() as con:
        rows = con.execute("SELECT id, document_id, page_start, section_path, text FROM chunks ORDER BY id").fetchall()
    for b in range(0, len(rows), 64):
        part = rows[b:b + 64]
        vectors = embed.passages([f"{r['section_path']}\n{r['text']}" for r in part])
        _upsert(store, [r["id"] for r in part], vectors, [{"document_id": r["document_id"], "page": r["page_start"]} for r in part])
    with store.db() as con:
        con.execute("INSERT OR REPLACE INTO settings(key, value) VALUES ('embedding_model', ?)", (config.EMBEDDING_MODEL,))
        con.execute("INSERT OR REPLACE INTO settings(key, value) VALUES ('embedding_dim', ?)", (str(config.EMBEDDING_DIM),))
    return len(rows)


class Worker:
    """In-process background queue: one thread ingests documents one at a time."""

    def __init__(self, store: Store):
        self.store = store
        self.q: queue.Queue = queue.Queue()
        self.thread = threading.Thread(target=self._run, daemon=True, name="ingest-worker")

    def start(self):
        self.thread.start()
        with self.store.db() as con:  # resume work interrupted by a restart
            for row in con.execute(f"SELECT id FROM documents WHERE status IN ({','.join('?' * len(BUSY))}) ORDER BY id", BUSY):
                self.submit(row["id"])

    def submit(self, doc_id: int):
        self.q.put(doc_id)

    def stop(self):
        self.q.put(None)
        self.thread.join(timeout=30)

    def _run(self):
        while (doc_id := self.q.get()) is not None:
            ingest(self.store, doc_id)


def ingest_folder(store: Store, folder: Path) -> list[dict]:
    out = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in EXTENSIONS:
            continue
        doc, created = add_upload(store, path.name, path.read_bytes())
        if created or doc["status"] != "ready":
            ingest(store, doc["id"])
        with store.db() as con:
            out.append(dict(con.execute("SELECT * FROM documents WHERE id=?", (doc["id"],)).fetchone()))
    return out


def _histogram(sizes: list[int], width: int = 400) -> str:
    buckets: dict[int, int] = {}
    for s in sizes:
        buckets[s // width * width] = buckets.get(s // width * width, 0) + 1
    peak = max(buckets.values())
    return "\n".join(f"  {b:>5}-{b + width - 1:<5} {n:>5} {'#' * max(1, n * 50 // peak)}" for b, n in sorted(buckets.items()))


def _main():
    ap = argparse.ArgumentParser(prog="python -m app.index")
    ap.add_argument("command", choices=["ingest", "chunkstats", "reindex"])
    ap.add_argument("folder", nargs="?", default="corpus")
    ap.add_argument("--data-dir", default=str(config.DATA_DIR))
    ap.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    a = ap.parse_args()
    t0 = time.perf_counter()
    if a.command == "chunkstats":
        sizes, tokens, n_pages = [], [], 0
        for path in sorted(Path(a.folder).iterdir()):
            if path.suffix.lower() not in EXTENSIONS:
                continue
            src = path if path.suffix.lower() == ".pdf" else parse.text_to_pdf(path.read_text(encoding="utf-8"))
            _, pages = parse.parse_pdf(src)
            n_pages += len(pages)
            cs = chunk.chunk_document(pages, a.chunk_size, config.CHUNK_OVERLAP, embed.count_tokens, config.EMBED_MAX_TOKENS)
            sizes += [len(c.text) for c in cs]
            tokens += [embed.count_tokens(f"{c.section_path}\n{c.text}") for c in cs]
        print(f"pages={n_pages} chunks={len(sizes)} chunk_size={a.chunk_size} overlap={config.CHUNK_OVERLAP}")
        print(f"chars: min={min(sizes)} mean={sum(sizes) // len(sizes)} max={max(sizes)}; "
              f"embedder tokens: mean={sum(tokens) // len(tokens)} max={max(tokens)} (cap {config.EMBED_MAX_TOKENS})")
        print("chunk size histogram (characters):\n" + _histogram(sizes))
    else:
        store = Store(Path(a.data_dir), a.chunk_size)
        try:
            if a.command == "reindex":
                print(f"re-embedded {reindex(store)} chunks with {config.EMBEDDING_MODEL}")
            else:
                for d in ingest_folder(store, Path(a.folder)):
                    print(f"  {d['status']:<7} {d['n_pages']:>4} pages  {d['filename']}" + (f"  ERROR {d['error']}" if d["error"] else ""))
                with store.db() as con:
                    n = con.execute("SELECT count(*), sum(length(text)) FROM chunks").fetchone()
                print(f"chunks in index: {n[0]} (avg {n[1] // max(n[0], 1)} chars)")
        finally:
            store.close()
    print(f"done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _main()
