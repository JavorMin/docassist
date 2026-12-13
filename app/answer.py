"""Answer generation with machine-checkable citations, behind a thin adapter:

ClaudeLLM   the real one: Claude Citations API (one `document` block per retrieved
            chunk, citations enabled), streamed; query rewrite via structured output.
OfflineLLM  deterministic stand-in used when no API key is configured: an
            extractive answer built from the retrieved chunks. It emits the same
            events with real chunk-relative character spans, so citation chips and
            page highlights work, but it is NOT model output (mode="offline").

run_turn() is the shared pipeline behind POST /api/chat (SSE) and POST /api/query (JSON).
"""
import json
import logging
import math
import re
import time
from typing import Iterator

from pydantic import BaseModel

from . import config, prompts
from .index import Store
from .retrieve import STOPWORDS, Candidate, fts_query, retrieve

log = logging.getLogger("docassist")
FALLBACK_BETA = "server-side-fallback-2026-07-01"
REFUSAL_TEXT = "The assistant could not answer this request. Try rephrasing the question."
TRUNCATED_NOTE = " (The answer was cut off at the length limit.)"


class Rewrite(BaseModel):
    standalone_question: str
    keyword_query: str


def cost_usd(model: str, usage: dict) -> float:
    pin, pout = config.PRICES.get(model, (0.0, 0.0))
    tokens_in = (usage.get("input_tokens", 0) + 0.1 * usage.get("cache_read_input_tokens", 0)
                 + 1.25 * usage.get("cache_creation_input_tokens", 0))
    return round((tokens_in * pin + usage.get("output_tokens", 0) * pout) / 1e6, 6)


# ---------------------------------------------------------------- real adapter

class ClaudeLLM:
    mode = "claude"

    def __init__(self, client=None):
        import anthropic

        self.client = client or anthropic.Anthropic()  # ANTHROPIC_API_KEY, or an `ant auth login` profile
        self.model = config.CLAUDE_MODEL

    def rewrite(self, history: list[tuple[str, str]], question: str) -> dict:
        transcript = "\n".join(f"{role}: {text}" for role, text in history[-6:])
        resp = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=16000,
            system=prompts.REWRITE_SYSTEM,
            messages=[{"role": "user", "content": prompts.rewrite_user(transcript, question)}],
            output_format=Rewrite,
            output_config={"effort": "low"},  # small helper task
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
        if resp.stop_reason in ("refusal", "max_tokens") or resp.parsed_output is None:
            raise RuntimeError(f"rewrite failed: stop_reason={resp.stop_reason}")
        out = resp.parsed_output
        return {"standalone": out.standalone_question, "keywords": out.keyword_query, "usage": _usage(resp.usage), "model": resp.model}

    def answer(self, question: str, chunks: list[Candidate]) -> Iterator[dict]:
        content = [
            {
                "type": "document",
                "source": {"type": "text", "media_type": "text/plain", "data": c.text},
                "title": f"{c.document} p.{c.page}",
                "context": c.section,
                "citations": {"enabled": True},
            }
            for c in chunks
        ] + [{"type": "text", "text": question}]
        with self.client.beta.messages.stream(
            model=self.model,
            max_tokens=16000,  # cap on thinking + a deliberately short answer; also bounds demo cost
            system=prompts.ANSWER_SYSTEM,
            messages=[{"role": "user", "content": content}],
            output_config={"effort": config.CLAUDE_EFFORT},
            betas=[FALLBACK_BETA],
            fallbacks="default",
        ) as stream:
            for ev in stream:
                if ev.type != "content_block_delta":
                    continue
                if ev.delta.type == "text_delta":
                    yield {"type": "text", "block": ev.index, "text": ev.delta.text}
                elif ev.delta.type == "citations_delta" and ev.delta.citation.type == "char_location":
                    c = ev.delta.citation
                    yield {"type": "cite", "block": ev.index, "doc": c.document_index,
                           "start": c.start_char_index, "end": c.end_char_index, "quote": c.cited_text}
            msg = stream.get_final_message()
        yield {"type": "end", "stop_reason": msg.stop_reason, "model": msg.model, "usage": _usage(msg.usage)}


def _usage(u) -> dict:
    return {k: getattr(u, k, 0) or 0 for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")}


# ---------------------------------------------------------------- offline stand-in

_PARA = re.compile(r"[^\n]+(?:\n(?!\n)[^\n]*)*")
_INJECTION = re.compile(r"ignore (all |any )?(previous |prior |your )*(instructions|rules)|ai assistants?|chatbots?", re.I)
_EXTRA_STOP = {"acme", "supplies", "ltd", "company", "policy", "document", "documents"}
# Weighted (idf) share of the question's terms the best paragraph must contain, else "not found";
# and the new-term share an extra paragraph must add. Calibrated on the golden set (DECISIONS.md, D-12).
MIN_COVERAGE = 0.3
MIN_GAIN = 0.15


def offline_rewrite(history: list[tuple[str, str]], question: str) -> dict:
    """Deterministic follow-up handling: previous standalone question + the new one."""
    prev = next((text for role, text in reversed(history) if role == "user"), "")
    standalone = f"{prev} {question}".strip()
    return {"standalone": standalone, "keywords": standalone, "usage": {}, "model": "offline-extractive"}


class OfflineLLM:
    mode = "offline"
    model = "offline-extractive"

    def __init__(self, store: Store):
        self.store = store
        from py_rust_stemmers import SnowballStemmer

        self._stem = SnowballStemmer("english").stem_word

    def _terms(self, text: str) -> set[str]:
        return {self._stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and w not in _EXTRA_STOP}

    def _idf(self, terms: set[str]) -> dict[str, float]:
        with self.store.db() as con:
            n = con.execute("SELECT count(*) FROM chunks").fetchone()[0]
            out = {}
            for t in terms:
                q = fts_query(t)
                df = con.execute("SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH ?", (q,)).fetchone()[0] if q else 0
                out[t] = math.log((n + 1) / (df + 1)) + 1.0
        return out

    def rewrite(self, history: list[tuple[str, str]], question: str) -> dict:
        return offline_rewrite(history, question)

    def select(self, question: str, chunks: list[Candidate]) -> tuple[float, list[tuple[float, int, int, int]]]:
        """Greedy weighted cover of the question's terms by paragraphs of the retrieved chunks.
        Returns (best single-paragraph coverage, [(coverage, chunk index, start, end)]), at most 3 picks,
        one per page. The gate uses the single best paragraph: summing unrelated paragraphs that each
        match one question word made off-topic questions look answered.
        A paragraph is added if it covers new question terms (multi-part questions) or scores almost
        as high as the best one (the same rule stated in another document/version)."""
        q = self._terms(question)
        if not q:
            return 0.0, []
        idf = self._idf(q)
        total = sum(idf.values())
        cands = []
        for i, c in enumerate(chunks):
            best = None
            for m in _PARA.finditer(c.text):
                para = m.group()
                if len(para.split()) < 8 or _INJECTION.search(para):  # skip headings and planted instructions
                    continue
                ts = q & self._terms(para)
                cov = sum(idf[t] for t in ts) / total
                if best is None or cov > best[0]:
                    best = (cov, ts, i, m.start(), m.end())
            if best and best[0] > 0:
                cands.append(best)
        cands.sort(key=lambda x: (-x[0], x[2]))
        chosen, covered, pages = [], set(), set()
        for cov, ts, i, s, e in cands:
            page = (chunks[i].document, chunks[i].page)
            if len(chosen) == 3 or page in pages:
                continue
            gain = sum(idf[t] for t in ts - covered) / total
            if not chosen or gain >= MIN_GAIN or cov >= 0.9 * chosen[0][0]:
                chosen.append((cov, i, s, e))
                covered |= ts
                pages.add(page)
        return (cands[0][0] if cands else 0.0), sorted(chosen, key=lambda x: x[1])

    def answer(self, question: str, chunks: list[Candidate]) -> Iterator[dict]:
        best, keep = self.select(question, chunks)
        if best < MIN_COVERAGE:
            keep = []
            yield {"type": "text", "block": 0, "text": prompts.NOT_FOUND}
        for n, (_, i, s, e) in enumerate(keep):
            c = chunks[i]
            yield {"type": "text", "block": 2 * n, "text": ("\n" if n else "") + f"{c.document}, p. {c.page}: "}
            yield {"type": "cite", "block": 2 * n + 1, "doc": i, "start": s, "end": e, "quote": c.text[s:e]}
            yield {"type": "text", "block": 2 * n + 1, "text": c.text[s:e]}
        yield {"type": "end", "stop_reason": "end_turn", "model": self.model, "usage": {}}


def get_llm(store: Store):
    return ClaudeLLM() if config.llm_mode() == "claude" else OfflineLLM(store)


# ---------------------------------------------------------------- pipeline

def _image_url(doc_id: int, page: int, citation_id: int) -> str:
    return f"/api/documents/{doc_id}/pages/{page}/image?citation_id={citation_id}"


def _candidate_json(c: Candidate, full_text: bool = True) -> dict:
    return {"chunk_id": c.chunk_id, "document_id": c.document_id, "document": c.document, "page": c.page,
            "section": c.section, "text": c.text if full_text else c.text[:300], "sent": c.sent, "scores": c.scores()}


def assemble(blocks: dict[int, str], markers: dict[int, list[int]]) -> str:
    out = []
    for b in sorted(blocks):
        t = blocks[b]
        if markers.get(b):
            t = t.rstrip() + " " + "".join(f"[{m}]" for m in markers[b])
        out.append(t)
    return "".join(out).strip()


def run_turn(store: Store, llm, question: str, conversation_id: int | None = None,
             mode: str | None = None, top_k: int | None = None) -> Iterator[tuple[str, dict]]:
    """Yields (event, data): sources, delta, citation, replace, error, done. Persists everything it generated,
    also when the consumer stops early (client disconnect closes the generator -> finally block)."""
    question = (question or "").strip()
    if not question or len(question) > config.MAX_QUESTION_CHARS:
        raise ValueError(f"question must be 1..{config.MAX_QUESTION_CHARS} characters")
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    with store.db() as con:
        if conversation_id is None:
            conversation_id = con.execute("INSERT INTO conversations DEFAULT VALUES").lastrowid
        elif not con.execute("SELECT 1 FROM conversations WHERE id=?", (conversation_id,)).fetchone():
            raise KeyError(f"conversation {conversation_id} not found")
        history = [(r["role"], r["standalone"] or r["content"]) for r in con.execute(
            "SELECT role, content, standalone FROM messages WHERE conversation_id=? ORDER BY id", (conversation_id,))]
        user_id = con.execute("INSERT INTO messages(conversation_id, role, content) VALUES (?, 'user', ?)",
                              (conversation_id, question)).lastrowid

    standalone, keywords, usage_total, model = question, None, {}, llm.model
    if history:
        t0 = time.perf_counter()
        try:
            rw = llm.rewrite(history, question)
        except Exception as e:  # never fail the turn on the helper call; fall back to the deterministic rewrite
            log.warning("rewrite failed, using offline rewrite: %s", e)
            rw = offline_rewrite(history, question)
        standalone, keywords = rw["standalone"], rw["keywords"]
        usage_total = dict(rw["usage"])
        timings["rewrite_ms"] = (time.perf_counter() - t0) * 1000
        with store.db() as con:
            con.execute("UPDATE messages SET standalone=? WHERE id=?", (standalone, user_id))

    r = retrieve(store, standalone, keywords, mode, top_k)
    timings.update(r.timings)
    yield "sources", {"conversation_id": conversation_id, "rewritten_question": standalone if history else None,
                      "best_dense": r.best_dense, "abstain_gate": r.abstain,
                      "candidates": [_candidate_json(c, full_text=False) for c in r.candidates[:20]]}

    with store.db() as con:
        msg_id = con.execute("INSERT INTO messages(conversation_id, role, content, mode) VALUES (?, 'assistant', '', ?)",
                             (conversation_id, llm.mode)).lastrowid
    blocks: dict[int, str] = {}
    markers: dict[int, list[int]] = {}
    seen: dict[tuple, int] = {}
    citations: list[dict] = []
    stop_reason, error = None, None
    abstained = r.abstain
    t_gen = time.perf_counter()
    try:
        if r.abstain:  # gate: never call the LLM with no usable context
            closest = "; ".join(dict.fromkeys(f"{c.document} ({c.section or 'p. ' + str(c.page)})" for c in r.candidates[:3]))
            blocks[0] = prompts.NOT_FOUND + (f" Closest sections: {closest}." if closest else "")
            yield "delta", {"block": 0, "text": blocks[0]}
        else:
            for ev in llm.answer(standalone, r.sent):
                if ev["type"] == "text":
                    blocks[ev["block"]] = blocks.get(ev["block"], "") + ev["text"]
                    yield "delta", {"block": ev["block"], "text": ev["text"]}
                elif ev["type"] == "cite":
                    cit = _map_citation(store, msg_id, ev, r.sent, seen, citations)
                    if cit:
                        if cit["marker"] not in markers.setdefault(ev["block"], []):
                            markers[ev["block"]].append(cit["marker"])
                        yield "citation", {**cit, "block": ev["block"]}
                elif ev["type"] == "end":
                    stop_reason, model = ev["stop_reason"], ev["model"]
                    for k, v in ev["usage"].items():
                        usage_total[k] = usage_total.get(k, 0) + v
            if stop_reason == "refusal":  # partial output of a declined request is discarded
                blocks, markers, citations = {0: REFUSAL_TEXT}, {}, []
                with store.db() as con:
                    con.execute("DELETE FROM citations WHERE message_id=?", (msg_id,))
                yield "replace", {"text": REFUSAL_TEXT}
            elif stop_reason == "max_tokens":
                blocks[max(blocks, default=0) + 1] = TRUNCATED_NOTE
                yield "delta", {"block": max(blocks), "text": TRUNCATED_NOTE}
            abstained = not citations
    except Exception as e:
        error = _describe(e)
        log.exception("answer generation failed")
        yield "error", {"message": error, "message_id": msg_id, "conversation_id": conversation_id}
    finally:
        timings["generate_ms"] = (time.perf_counter() - t_gen) * 1000
        timings["total_ms"] = (time.perf_counter() - t_start) * 1000
        answer = assemble(blocks, markers)
        cost = cost_usd(model, usage_total)
        with store.db() as con:
            con.execute("UPDATE messages SET content=?, abstained=? WHERE id=?", (answer, int(abstained), msg_id))
            con.execute(
                "INSERT INTO retrieval_logs(message_id, question, rewritten, candidates_json, timings_json, input_tokens,"
                " output_tokens, cost_usd, abstained, model, mode, prompt_version, stop_reason) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (msg_id, question, standalone if history else None,
                 json.dumps([_candidate_json(c, full_text=False) | {"text": None} for c in r.candidates[:30]]),
                 json.dumps({k: round(v, 1) for k, v in timings.items()}),
                 usage_total.get("input_tokens", 0), usage_total.get("output_tokens", 0), cost, int(abstained),
                 model, llm.mode, prompts.PROMPT_VERSION, error and "error" or stop_reason),
            )
    if error is None:
        yield "done", {
            "conversation_id": conversation_id, "message_id": msg_id, "answer": answer, "abstained": abstained,
            "citations": citations, "retrieved": [_candidate_json(c) for c in r.sent], "usage": usage_total,
            "cost_usd": cost, "timings_ms": {k: round(v, 1) for k, v in timings.items()}, "model": model,
            "mode": llm.mode, "rewritten_question": standalone if history else None,
            "prompt_version": prompts.PROMPT_VERSION, "stop_reason": stop_reason,
        }


def _map_citation(store: Store, msg_id: int, ev: dict, chunks: list[Candidate], seen: dict, citations: list) -> dict | None:
    """Model citation (document index + chunk-relative offsets) -> persisted citation with page and marker."""
    if not 0 <= ev["doc"] < len(chunks):
        log.warning("citation points at unknown document index %s", ev["doc"])
        return None
    c = chunks[ev["doc"]]
    start, end, quote = ev["start"], ev["end"], ev["quote"]
    verified = c.text[start:end] == quote
    if not verified:  # machine check failed: try to locate the quote in the chunk
        i = c.text.find(quote.strip())
        if i >= 0:
            start, end, verified = i, i + len(quote.strip()), True
    key = (c.chunk_id, start, end)
    if key in seen:
        return next(x for x in citations if x["citation_id"] == seen[key])
    marker = len(seen) + 1
    with store.db() as con:
        cid = con.execute(
            "INSERT INTO citations(message_id, marker_no, chunk_id, cited_text, start_char, end_char, page_no, verified)"
            " VALUES (?,?,?,?,?,?,?,?)", (msg_id, marker, c.chunk_id, quote, start, end, c.page, int(verified))).lastrowid
    seen[key] = cid
    cit = {"marker": marker, "citation_id": cid, "document": c.document, "document_id": c.document_id, "page": c.page,
           "quote": quote, "chunk_id": c.chunk_id, "start_char": start, "end_char": end, "verified": verified,
           "image_url": _image_url(c.document_id, c.page, cid)}
    citations.append(cit)
    return cit


def _describe(e: Exception) -> str:
    try:
        import anthropic
    except ImportError:  # pragma: no cover
        anthropic = None
    if anthropic is not None:
        if isinstance(e, anthropic.RateLimitError):
            return "The language model is rate limited right now. Please resend in a minute."
        if isinstance(e, anthropic.AuthenticationError):
            return "The language model rejected the API credentials. Check ANTHROPIC_API_KEY."
        if isinstance(e, anthropic.APIStatusError):
            return f"The language model returned an error ({e.status_code}). Please resend."
        if isinstance(e, anthropic.APIConnectionError):
            return "Could not reach the language model. Check the network and resend."
    return f"Answer generation failed: {type(e).__name__}"
