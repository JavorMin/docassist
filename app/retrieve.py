"""Question -> ranked chunks: dense (Qdrant) + keyword (FTS5 BM25), fused with RRF, optional rerank, abstain gate.

    uv run python -m app.retrieve "refund policy" [--mode dense|hybrid|hybrid_rerank]
"""
import argparse
import re
import time
from dataclasses import asdict, dataclass, field

from . import config, embed
from .index import COLLECTION, Store, check_index

STOPWORDS = set(
    "a an the of to in on for and or is are was were be been being do does did what which who whom whose when where why "
    "how many much can could should would may might must will shall i you we they it its this that these those with by "
    "from at as about into than then there their our your my me us if not no any some all per long often".split()
)


@dataclass
class Candidate:
    chunk_id: int
    document_id: int
    document: str
    page: int
    section: str
    text: str
    char_start: int
    char_end: int
    dense_rank: int | None = None
    dense_score: float | None = None
    keyword_rank: int | None = None
    keyword_score: float | None = None
    fused_score: float = 0.0
    rerank_score: float | None = None
    sent: bool = False

    def scores(self) -> dict:
        d = asdict(self)
        return {k: d[k] for k in ("dense_rank", "dense_score", "keyword_rank", "keyword_score", "fused_score", "rerank_score")}


@dataclass
class Retrieval:
    candidates: list[Candidate]  # fused order (after rerank, if any)
    sent: list[Candidate]  # what goes to the LLM
    best_dense: float
    abstain: bool
    timings: dict = field(default_factory=dict)


def fts_query(text: str) -> str:
    """Free text -> safe FTS5 query: every word quoted (no FTS syntax can leak through), OR-ed."""
    words = [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]
    return " OR ".join(f'"{w}"' for w in dict.fromkeys(words))


def keyword_search(store: Store, text: str, limit: int = config.CANDIDATES) -> list[tuple[int, float]]:
    q = fts_query(text)
    if not q:
        return []
    with store.db() as con:
        rows = con.execute(
            "SELECT chunk_id, bm25(chunks_fts) AS s FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY s LIMIT ?", (q, limit)
        ).fetchall()
    return [(r["chunk_id"], -r["s"]) for r in rows]  # bm25() is lower-is-better; flip so higher = better


def dense_search(store: Store, text: str, limit: int = config.CANDIDATES) -> list[tuple[int, float]]:
    vec = embed.query(text).tolist()
    with store.qlock:
        points = store.qdrant.query_points(COLLECTION, query=vec, limit=limit, with_payload=False).points
    return [(int(p.id), float(p.score)) for p in points]


def rrf(*ranked: list[int], k: int = config.RRF_K) -> dict[int, float]:
    scores: dict[int, float] = {}
    for lst in ranked:
        for rank, cid in enumerate(lst, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores


def _overlap_dup(a: Candidate, b: Candidate) -> bool:
    if a.document_id != b.document_id or a.page != b.page:
        return False
    inter = min(a.char_end, b.char_end) - max(a.char_start, b.char_start)
    return inter > 0.5 * min(a.char_end - a.char_start, b.char_end - b.char_start)


def retrieve(store: Store, question: str, keyword_query: str | None = None, mode: str | None = None,
             top_k: int | None = None) -> Retrieval:
    mode = mode or config.RETRIEVAL_MODE
    top_k = top_k or config.TOP_K
    if mode not in ("dense", "hybrid", "hybrid_rerank"):
        raise ValueError(f"unknown retrieval mode {mode!r}")
    check_index(store)
    t = {}
    t0 = time.perf_counter()
    dense = dense_search(store, question)
    t["dense_ms"] = (time.perf_counter() - t0) * 1000
    t1 = time.perf_counter()
    keyword = [] if mode == "dense" else keyword_search(store, keyword_query or question)
    t["keyword_ms"] = (time.perf_counter() - t1) * 1000
    t2 = time.perf_counter()
    fused = rrf([c for c, _ in dense]) if mode == "dense" else rrf([c for c, _ in dense], [c for c, _ in keyword])
    ids = list(fused)
    with store.db() as con:
        rows = {
            r["id"]: r
            for r in con.execute(
                f"SELECT c.*, d.filename FROM chunks c JOIN documents d ON d.id=c.document_id "
                f"WHERE c.id IN ({','.join('?' * len(ids))}) AND d.status='ready'",
                ids,
            )
        } if ids else {}
    cands: dict[int, Candidate] = {}
    for cid in ids:
        r = rows.get(cid)
        if r is None:  # deleted or not-yet-ready document
            continue
        cands[cid] = Candidate(cid, r["document_id"], r["filename"], r["page_start"], r["section_path"], r["text"],
                               r["char_start"], r["char_end"], fused_score=fused[cid])
    for rank, (cid, s) in enumerate(dense, 1):
        if cid in cands:
            cands[cid].dense_rank, cands[cid].dense_score = rank, s
    for rank, (cid, s) in enumerate(keyword, 1):
        if cid in cands:
            cands[cid].keyword_rank, cands[cid].keyword_score = rank, s
    ordered: list[Candidate] = []
    for c in sorted(cands.values(), key=lambda c: -c.fused_score):
        if not any(_overlap_dup(c, k) for k in ordered):
            ordered.append(c)
    t["fuse_ms"] = (time.perf_counter() - t2) * 1000
    if mode == "hybrid_rerank" and ordered:
        t3 = time.perf_counter()
        head = ordered[:20]
        for c, s in zip(head, embed.rerank(question, [c.text for c in head])):
            c.rerank_score = s
        ordered = sorted(head, key=lambda c: -c.rerank_score) + ordered[20:]
        t["rerank_ms"] = (time.perf_counter() - t3) * 1000
    sent = ordered[:top_k]
    for c in sent:
        c.sent = True
    best = dense[0][1] if dense else 0.0
    t["retrieve_ms"] = (time.perf_counter() - t0) * 1000
    return Retrieval(ordered, sent, best, abstain=(not sent or best < config.ABSTAIN_THRESHOLD), timings=t)


def _main():
    ap = argparse.ArgumentParser(prog="python -m app.retrieve")
    ap.add_argument("question")
    ap.add_argument("--mode", default=config.RETRIEVAL_MODE)
    ap.add_argument("--data-dir", default=str(config.DATA_DIR))
    ap.add_argument("-k", type=int, default=config.TOP_K)
    a = ap.parse_args()
    store = Store(a.data_dir)
    try:
        r = retrieve(store, a.question, mode=a.mode, top_k=a.k)
    finally:
        store.close()
    print(f"mode={a.mode} best_dense={r.best_dense:.3f} abstain={r.abstain} "
          + " ".join(f"{k}={v:.0f}" for k, v in r.timings.items()))
    for i, c in enumerate(r.sent, 1):
        s = c.scores()
        print(f"{i:>2}. {c.document} p.{c.page}  [{c.section}]  dense#{s['dense_rank']} {s['dense_score'] or 0:.3f}"
              f"  kw#{s['keyword_rank']}  rrf={c.fused_score:.4f}" + (f"  rerank={c.rerank_score:.3f}" if c.rerank_score is not None else ""))
        print("    " + c.text[:160].replace("\n", " ") + " ...")


if __name__ == "__main__":
    _main()
