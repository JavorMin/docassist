"""The real Claude adapter, checked without a key: request construction and response parsing
against a stubbed HTTP transport (anthropic 2.x is built on httpx2). No network, no credentials."""
import json
import re

import anthropic
import httpx2
import pytest

from app import config, prompts
from app.answer import REFUSAL_TEXT, ClaudeLLM, run_turn


def _sse(events: list[dict]) -> str:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


def _sentence(text: str, needle: str) -> tuple[int, int]:
    """Offsets of the sentence containing `needle`, the way the Citations API chunks plain text."""
    i = text.index(needle)
    s = max(text.rfind(". ", 0, i) + 2, text.rfind("\n", 0, i) + 1, 0)
    m = re.compile(r"\.(\s|$)").search(text, i)
    return s, m.end() if m else len(text)


def _stream_for(docs: list[dict], stop_reason: str = "end_turn") -> list[dict]:
    """A realistic Citations stream: thinking block, two cited text blocks, an uncited tail."""
    def cite(idx, needle):
        data = docs[idx]["source"]["data"]
        s, e = _sentence(data, needle)
        return {"type": "char_location", "cited_text": data[s:e], "document_index": idx,
                "document_title": docs[idx]["title"], "start_char_index": s, "end_char_index": e}

    i4 = next(i for i, d in enumerate(docs) if d["title"].endswith(" p.4") and "30 days" in d["source"]["data"])
    i12 = next(i for i, d in enumerate(docs) if d["title"].endswith(" p.12") and "14 days" in d["source"]["data"])
    ev = [
        {"type": "message_start", "message": {"id": "msg_test", "type": "message", "role": "assistant", "model": config.CLAUDE_MODEL,
                                              "content": [], "stop_reason": None, "stop_sequence": None,
                                              "usage": {"input_tokens": 3000, "output_tokens": 1, "cache_read_input_tokens": 0,
                                                        "cache_creation_input_tokens": 0}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Standard items can be refunded "}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "within 30 days of delivery"}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "citations_delta", "citation": cite(i4, "30 days")}},
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": "; digital products only within 14 days and only if not downloaded or activated"}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "citations_delta", "citation": cite(i12, "14 days")}},
        {"type": "content_block_stop", "index": 2},
        {"type": "content_block_start", "index": 3, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 3, "delta": {"type": "text_delta", "text": "."}},
        {"type": "content_block_stop", "index": 3},
        {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": {"output_tokens": 420}},
        {"type": "message_stop"},
    ]
    return ev


class Stub:
    """Records requests; answers streaming calls with a Citations stream and non-streaming calls with JSON."""

    def __init__(self, stop_reason="end_turn", status=200):
        self.requests: list[tuple[dict, dict]] = []
        self.stop_reason = stop_reason
        self.status = status

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        self.requests.append((dict(request.headers), body))
        if self.status != 200:
            return httpx2.Response(self.status, json={"type": "error", "error": {"type": "api_error", "message": "boom"}})
        if body.get("stream"):
            docs = [b for b in body["messages"][0]["content"] if b["type"] == "document"]
            return httpx2.Response(200, text=_sse(_stream_for(docs, self.stop_reason)), headers={"content-type": "text/event-stream"})
        out = {"standalone_question": "What is the refund policy for digital products?", "keyword_query": "refund digital products"}
        if body.get("system") == prompts.JUDGE_SYSTEM:
            out = {"correct": "I don't know" not in body["messages"][0]["content"], "reason": "stub"}
        return httpx2.Response(200, json={
            "id": "msg_rw", "type": "message", "role": "assistant", "model": config.CLAUDE_MODEL,
            "content": [{"type": "text", "text": json.dumps(out)}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 200, "output_tokens": 40}})


def _llm(stub: Stub) -> ClaudeLLM:
    client = anthropic.Anthropic(api_key="sk-test-not-real", max_retries=0,
                                 http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(stub)))
    return ClaudeLLM(client=client)


def _run(store, llm, question, conv=None):
    return list(run_turn(store, llm, question, conv))


def test_answer_request_shape_and_citation_mapping(store):
    stub = Stub()
    events = _run(store, _llm(stub), "What is the refund policy?")
    headers, body = stub.requests[0]
    # request construction: Citations API, one plain-text document per retrieved chunk
    assert body["model"] == "claude-opus-5-5" and body["max_tokens"] == 16000 and body["stream"] is True
    assert body["output_config"] == {"effort": config.CLAUDE_EFFORT}
    assert body["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in headers["anthropic-beta"]
    for forbidden in ("temperature", "top_p", "top_k", "thinking", "output_format"):
        assert forbidden not in body, forbidden
    assert body["system"] == prompts.ANSWER_SYSTEM
    content = body["messages"][0]["content"]
    docs, question = content[:-1], content[-1]
    assert question == {"type": "text", "text": "What is the refund policy?"}
    assert len(docs) == config.TOP_K
    for d in docs:
        assert d["type"] == "document" and d["citations"] == {"enabled": True}
        assert d["source"]["type"] == "text" and d["source"]["media_type"] == "text/plain"
        assert re.search(r" p\.\d+$", d["title"]) and isinstance(d["context"], str)
    # response parsing: citations resolve to pages 4 and 12, quotes verified against the chunk text
    done = events[-1][1]
    assert events[-1][0] == "done" and done["mode"] == "claude" and not done["abstained"]
    assert [(c["marker"], c["page"]) for c in done["citations"]] == [(1, 4), (2, 12)]
    assert all(c["verified"] for c in done["citations"])
    assert done["answer"] == ("Standard items can be refunded within 30 days of delivery [1]; digital products only within "
                              "14 days and only if not downloaded or activated [2].")
    assert done["usage"]["input_tokens"] == 3000 and done["usage"]["output_tokens"] == 420
    assert done["cost_usd"] == pytest.approx((3000 * 4 + 420 * 20) / 1e6)
    deltas = "".join(d["text"] for n, d in events if n == "delta")
    assert "30 days" in deltas and "14 days" in deltas


def test_followup_uses_structured_rewrite(store):
    stub = Stub()
    llm = _llm(stub)
    first = _run(store, llm, "What is the refund policy?")
    conv = first[-1][1]["conversation_id"]
    second = _run(store, llm, "and for digital products?", conv)
    headers, body = stub.requests[1]  # the rewrite call comes before the second answer call
    assert "stream" not in body or body["stream"] is False
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert set(body["output_config"]["format"]["schema"]["properties"]) == {"standalone_question", "keyword_query"}
    assert "What is the refund policy?" in body["messages"][0]["content"]
    assert second[-1][1]["rewritten_question"] == "What is the refund policy for digital products?"


def test_refusal_discards_partial_output(store):
    events = _run(store, _llm(Stub(stop_reason="refusal")), "What is the refund policy?")
    assert ("replace", {"text": REFUSAL_TEXT}) in events
    done = events[-1][1]
    assert done["answer"] == REFUSAL_TEXT and done["citations"] == [] and done["abstained"]
    assert done["stop_reason"] == "refusal"


def test_max_tokens_is_flagged(store):
    done = _run(store, _llm(Stub(stop_reason="max_tokens")), "What is the refund policy?")[-1][1]
    assert done["answer"].endswith("(The answer was cut off at the length limit.)")


def test_api_error_becomes_error_event(store):
    events = _run(store, _llm(Stub(status=500)), "What is the refund policy?")
    name, data = events[-1]
    assert name == "error" and "(500)" in data["message"]
    with store.db() as con:
        log = con.execute("SELECT stop_reason FROM retrieval_logs ORDER BY id DESC LIMIT 1").fetchone()
    assert log["stop_reason"] == "error"


def test_eval_llm_judge_request_and_parse():
    from eval.run_eval import llm_judge
    stub = Stub()
    llm = _llm(stub)
    assert llm_judge(llm, "Digital refund window?", ["14 days"], "Within 14 days, if not activated.") is True
    assert llm_judge(llm, "Digital refund window?", ["14 days"], "I don't know.") is False
    _, body = stub.requests[0]
    assert body["model"] == config.CLAUDE_MODEL and body["system"] == prompts.JUDGE_SYSTEM
    assert body["output_config"]["format"]["type"] == "json_schema" and "temperature" not in body
