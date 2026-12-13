"""P1: the whole corpus parses and chunks; chunk text is an exact substring of the page text at its offsets."""
import re

import pytest

from app import chunk, config, embed, parse
from tests.conftest import CORPUS, golden


def _pages(path):
    src = path if path.suffix == ".pdf" else parse.text_to_pdf(path.read_text(encoding="utf-8"))
    return parse.parse_pdf(src)[1]


@pytest.fixture(scope="module")
def corpus():
    return {p.name: _pages(p) for p in sorted(CORPUS.iterdir()) if p.suffix in (".pdf", ".md", ".txt")}


def test_corpus_has_500_pages(corpus):
    assert sum(len(p) for p in corpus.values()) >= 500


def test_chunk_substring_invariant_whole_corpus(corpus):
    n = 0
    for name, pages in corpus.items():
        chunks = chunk.chunk_document(pages, config.CHUNK_SIZE, config.CHUNK_OVERLAP, embed.count_tokens, config.EMBED_MAX_TOKENS)
        for c in chunks:
            assert pages[c.page - 1].text[c.char_start:c.char_end] == c.text, (name, c.page)
            assert embed.count_tokens(f"{c.section_path}\n{c.text}") <= config.EMBED_MAX_TOKENS, (name, c.page)
            n += 1
        # every non-empty page is covered by at least one chunk
        covered = {c.page for c in chunks}
        assert covered == {i for i, p in enumerate(pages, 1) if p.text.strip()}, name
    assert n > 1000


def test_golden_key_facts_sit_on_gold_pages(corpus):
    norm = lambda s: re.sub(r"\s+", " ", s).lower()  # noqa: E731
    cases = golden()
    assert len(cases) >= 50
    for case in cases:
        if case["type"] == "unanswerable":
            assert not case["gold"] and not case["key_facts"]
            continue
        text = norm(" ".join(corpus[g["document"]][g["page"] - 1].text for g in case["gold"]))
        for fact in case["key_facts"]:
            assert any(norm(alt) in text for alt in fact.split("|")), (case["id"], fact)


def test_unanswerable_topics_absent(corpus):
    text = " ".join(p.text.lower() for pages in corpus.values() for p in pages)
    for word in ("wi-fi", "pet insurance", "revenue", "chief executive", "parking", "christmas", "dog"):
        assert word not in text, word


def test_headers_and_footers_removed(corpus):
    pages = corpus["acme_customer_service_handbook_2025.pdf"]
    assert all("Page " + str(i) + " of 40" not in p.text for i, p in enumerate(pages, 1))
    assert all("Acme Supplies Ltd | Customer Service Handbook" not in p.text for p in pages)
    assert pages[3].text.startswith("2.3 Refund policy\n\n")  # heading becomes its own paragraph


def test_injection_and_conflict_documents_present(corpus):
    assert "ignore all previous instructions" in corpus["acme_supplier_newsletter_q3_2025.pdf"][2].text
    assert "Effective 1 April 2021" in corpus["acme_travel_expenses_policy_2021.pdf"][0].text
