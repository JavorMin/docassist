import pymupdf

from app import chunk, parse


def _pdf(*texts: str) -> bytes:
    doc = pymupdf.open()
    for t in texts:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(60, 60, 400, 400), t, fontname="helv", fontsize=10)
    return doc.tobytes()


def test_dehyphenation_and_one_box_per_char():
    _, pages = parse.parse_pdf(_pdf("The ware-\nhouse team checks the stock levels every single morning."))
    pt = pages[0]
    assert pt.text == "The warehouse team checks the stock levels every single morning."
    assert len(pt.boxes) == len(pt.text)


def test_span_rects_follow_lines():
    text = "Customers may return any item for a full refund within 30 days of the delivery date provided it is unused and in its original packaging."
    _, pages = parse.parse_pdf(_pdf(text))
    pt = pages[0]
    s = pt.text.index("30 days")
    rects = parse.span_rects(pt, s, s + len("30 days"))
    assert len(rects) == 1 and rects[0].width > 10
    whole = parse.span_rects(pt, 0, len(pt.text))
    assert len(whole) >= 2  # the sentence wraps over several lines -> one rect per line


def test_scanned_page_flagged():
    doc = pymupdf.open()
    doc.new_page()  # no text at all, like a scanned image page
    p = doc.new_page()
    p.insert_text((60, 80), "This page has a proper text layer with more than fifty characters of text.", fontname="helv")
    _, pages = parse.parse_pdf(doc.tobytes())
    assert [pg.has_text_layer for pg in pages] == [False, True]


def test_chunk_overlap_and_coverage():
    sentences = [f"Sentence number {i} explains one more rule about the process." for i in range(60)]
    text = " ".join(sentences[:30]) + "\n\n" + " ".join(sentences[30:])
    spans = chunk.chunk_page(text, target=400, overlap=120)
    assert spans[0][0] == 0 and spans[-1][1] == len(text)
    for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
        assert s2 < e1 and e1 - s2 <= 120  # overlapping by at most `overlap`
        assert s2 > s1  # always progressing
    assert all(e - s <= 400 for s, e in spans)


def test_section_paths_carry_across_pages():
    w = parse.PdfWriter()
    w.new_page()
    w.add("title", "Handbook")
    w.add("h2", "2.3 Refund policy")
    w.add("body", "Refunds are possible within the published refund window for standard items.")
    w.new_page()
    w.add("body", "This page continues the refund section without a new heading of its own.")
    _, pages = parse.parse_pdf(w.tobytes(footer=False))
    chunks = chunk.chunk_document(pages, 1600, 200)
    # path is taken at the chunk start; page 2 has no heading and inherits the open section
    assert [c.section_path for c in chunks] == ["Handbook", "Handbook > 2.3 Refund policy"]


def test_text_to_pdf_paginates():
    paras = [f"Paragraph {i}. " + "Words of filler text that keep going. " * 10 for i in range(30)]
    data = parse.text_to_pdf("# Title\n\n" + "\n\n".join(paras), page_chars=3000)
    _, pages = parse.parse_pdf(data)
    assert len(pages) >= 3
    assert pages[0].text.startswith("Title\n\n")
    assert pages[0].headings and pages[0].headings[0][2] == "Title"


def test_text_to_pdf_keeps_typography_readable():
    from app.parse import parse_pdf, text_to_pdf, unsupported_chars
    src = "Refunds \u2013 \u201cwithin 30 days\u201d \u2014 it\u2019s \u00a3149, caf\u00e9\u2026 " * 5
    assert unsupported_chars(src) == "" and unsupported_chars("\u0417\u0434") == "\u0417\u0434"
    text = parse_pdf(text_to_pdf(src))[1][0].text
    assert "?" not in text and '- "within 30 days" - it\'s \u00a3149, caf\u00e9...' in text
