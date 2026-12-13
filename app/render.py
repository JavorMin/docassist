"""Page PNG with the cited passage highlighted.

The citation's chunk-relative offsets + the chunk's page offset give an exact
character span on the stored page text; the parser rebuilds that text with a
box per character, so the highlight is exactly the cited characters. If the
rebuilt text ever differs from the stored text (parser changed since ingest),
fall back to PyMuPDF text search for the quote, then its first/last 60 chars,
then the whole chunk.
"""
import json

import pymupdf

from . import parse
from .index import Store

GREEN = (0.13, 0.77, 0.37)


class NotFound(Exception):
    pass


def _search(page, text: str) -> list:
    text = " ".join(text.split())
    hits = page.search_for(text) if text else []
    if not hits and len(text) > 120:
        hits = page.search_for(text[:60]) + page.search_for(text[-60:])
    return hits


def highlight_rects(store: Store, doc_id: int, page_no: int, citation_id: int, page=None) -> tuple[list, str]:
    """Returns (rects, method) for a citation on this page. method: offsets|search|chunk."""
    with store.db() as con:
        row = con.execute(
            "SELECT ci.start_char, ci.end_char, ci.cited_text, ch.char_start, ch.char_end, ch.text AS chunk_text,"
            " ch.document_id, ch.page_start, p.text AS page_text, d.parse_meta_json, d.path"
            " FROM citations ci JOIN chunks ch ON ch.id=ci.chunk_id JOIN documents d ON d.id=ch.document_id"
            " JOIN pages p ON p.document_id=ch.document_id AND p.page_no=ch.page_start WHERE ci.id=?",
            (citation_id,),
        ).fetchone()
    if row is None or row["document_id"] != doc_id or row["page_start"] != page_no:
        raise NotFound("citation not found on this page")
    own = page is None
    if own:
        doc = pymupdf.open(row["path"])
        page = doc[page_no - 1]
    try:
        pt = parse.page_text(page, json.loads(row["parse_meta_json"]))
        if pt.text == row["page_text"]:
            s = row["char_start"] + row["start_char"]
            return parse.span_rects(pt, s, row["char_start"] + row["end_char"]), "offsets"
        hits = _search(page, row["cited_text"])
        if hits:
            return hits, "search"
        return _search(page, row["chunk_text"]), "chunk"
    finally:
        if own:
            doc.close()


def page_png(store: Store, doc_id: int, page_no: int, citation_id: int | None = None, dpi: int = 110) -> tuple[bytes, int]:
    """PNG bytes and the number of highlight rectangles drawn."""
    with store.db() as con:
        doc_row = con.execute("SELECT path, n_pages, status FROM documents WHERE id=?", (doc_id,)).fetchone()
    if doc_row is None or doc_row["status"] != "ready":
        raise NotFound("document not found or not ready")
    if not 1 <= page_no <= doc_row["n_pages"]:
        raise NotFound("page out of range")
    with pymupdf.open(doc_row["path"]) as doc:
        page = doc[page_no - 1]
        rects = []
        if citation_id is not None:
            rects, _ = highlight_rects(store, doc_id, page_no, citation_id, page=page)
            for r in rects:
                page.draw_rect(pymupdf.Rect(r) + (-1, -1, 1, 1), color=None, fill=GREEN, fill_opacity=0.35, overlay=True)
        return page.get_pixmap(dpi=dpi).tobytes("png"), len(rects)
