"""Files -> cleaned page text with a bounding box for every character.

The cleaned page text is THE page text: chunking, keyword search, citation
offsets and highlight rectangles all use it. Each character keeps the box of
the glyph it came from, so a (start, end) span maps straight to rectangles.
TXT/MD files are first laid out as a PDF (PdfWriter) so every document has
page images and goes through one code path.
"""
import re
from collections import Counter
from dataclasses import dataclass, field

import pymupdf

# Expand ligatures into plain letters so text search and quotes match.
_FLAGS = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_LIGATURES
MIN_TEXT_CHARS = 50  # fewer than this on a page => no text layer (scanned)


@dataclass
class Line:
    block: int
    text: str
    boxes: list
    y0: float
    size: float


@dataclass
class PageText:
    text: str
    boxes: list = field(repr=False)  # one (x0, y0, x1, y1) or None per character of text
    headings: list  # (offset, font_size, heading_text)
    width: float
    height: float

    @property
    def has_text_layer(self) -> bool:
        return len(self.text.strip()) >= MIN_TEXT_CHARS


def _lines(page) -> list[Line]:
    out = []
    for b in page.get_text("rawdict", sort=True, flags=_FLAGS)["blocks"]:
        if b.get("type", 0) != 0:
            continue
        for ln in b["lines"]:
            chars, boxes, sizes = [], [], []
            for s in ln["spans"]:
                if s["chars"]:
                    sizes.append(s["size"])
                for c in s["chars"]:
                    ch = c["c"]
                    if ch.isspace():
                        if not chars or chars[-1] == " ":
                            continue
                        ch = " "
                    chars.append(ch)
                    boxes.append(tuple(c["bbox"]))
            while chars and chars[-1] == " ":
                chars.pop(), boxes.pop()
            if chars:
                out.append(Line(b["number"], "".join(chars), boxes, ln["bbox"][1], max(sizes)))
    return out


def _key(line: Line) -> str:
    """Same line at the same height on most pages => header/footer. Digits are wildcards (page numbers)."""
    return f"{re.sub(r'[0-9]+', '#', line.text.lower())}@{round(line.y0 / 4)}"


def _meta(all_lines: list[list[Line]]) -> dict:
    sizes = Counter()
    for lines in all_lines:
        for ln in lines:
            sizes[round(ln.size, 1)] += len(ln.text)
    body = sizes.most_common(1)[0][0] if sizes else 10.0
    boiler = []
    if len(all_lines) >= 4:
        counts = Counter(k for lines in all_lines for k in {_key(ln) for ln in lines})
        boiler = sorted(k for k, n in counts.items() if n >= 0.6 * len(all_lines))
    return {"body_size": body, "boilerplate": boiler}


def _assemble(lines: list[Line], meta: dict, width: float, height: float) -> PageText:
    boiler = set(meta["boilerplate"])
    is_heading = lambda ln: ln.size >= meta["body_size"] + 1.5 and len(ln.text) <= 120  # noqa: E731
    chars: list[str] = []
    boxes: list = []
    headings = []
    prev = None
    for ln in lines:
        if _key(ln) in boiler:
            continue
        head = is_heading(ln)
        if prev is not None:
            if head or is_heading(prev) or ln.block != prev.block:
                chars += ["\n", "\n"]
                boxes += [None, None]
            elif len(chars) >= 2 and chars[-1] == "-" and chars[-2].isalpha() and ln.text[0].islower():
                chars.pop(), boxes.pop()  # join a word hyphenated across the line break
            else:
                chars.append(" ")
                boxes.append(None)
        if head:
            headings.append((len(chars), ln.size, ln.text))
        chars += list(ln.text)
        boxes += ln.boxes
        prev = ln
    return PageText("".join(chars), boxes, headings, width, height)


def parse_pdf(src, on_page=None) -> tuple[dict, list[PageText]]:
    """src: path or PDF bytes. Two passes: find headers/footers and body font size, then build clean text per page."""
    with (pymupdf.open(stream=src, filetype="pdf") if isinstance(src, bytes) else pymupdf.open(src)) as doc:
        all_lines = []
        for i, page in enumerate(doc):
            all_lines.append(_lines(page))
            if on_page:
                on_page(i + 1)
        meta = _meta(all_lines)
        pages = [_assemble(lines, meta, p.rect.width, p.rect.height) for lines, p in zip(all_lines, doc)]
    return meta, pages


def page_text(page, meta: dict) -> PageText:
    """Rebuild one page exactly as ingestion did (used by the renderer for char boxes)."""
    return _assemble(_lines(page), meta, page.rect.width, page.rect.height)


def span_rects(pt: PageText, start: int, end: int) -> list[pymupdf.Rect]:
    """Character span -> one rectangle per visual line."""
    rects: list[pymupdf.Rect] = []
    for box in pt.boxes[max(start, 0):end]:
        if box is None:
            continue
        r = pymupdf.Rect(box)
        if rects and abs(rects[-1].y0 - r.y0) < 2 and r.x0 >= rects[-1].x0 - 1:
            rects[-1] |= r
        else:
            rects.append(r)
    return rects


# ---------------------------------------------------------------- writing PDFs

STYLES = {  # fontname, size, gap after
    "title": ("hebo", 18, 10),
    "h2": ("hebo", 13, 6),
    "body": ("helv", 10, 8),
}


class PdfWriter:
    """Minimal top-to-bottom page layout. Used by the corpus generator and the TXT/MD converter.
    Base-14 Helvetica only covers Latin-1 text; other scripts would need an embedded font."""

    W, H, M = 595, 842, 60  # A4 in points, margin

    def __init__(self, header: str | None = None):
        self.doc = pymupdf.open()
        self.header = header
        self.page = None
        self.y = 0.0

    def new_page(self):
        self.page = self.doc.new_page(width=self.W, height=self.H)
        if self.header:
            self.page.insert_text((self.M, 40), self.header, fontname="helv", fontsize=8)
        self.y = self.M + 10

    def add(self, style: str, text: str) -> bool:
        """Write text at the cursor; False (and nothing written) if it does not fit on this page."""
        font, size, gap = STYLES[style]
        rect = pymupdf.Rect(self.M, self.y, self.W - self.M, self.H - self.M - 10)
        if rect.height < size * 1.5:  # page full (PyMuPDF raises on an empty box)
            return False
        rc = self.page.insert_textbox(rect, text, fontname=font, fontsize=size)
        if rc < 0:
            return False
        self.y += rect.height - rc + gap
        return True

    def tobytes(self, footer: bool = True) -> bytes:
        n = len(self.doc)
        if footer:
            for i, page in enumerate(self.doc):
                page.insert_text((self.M, self.H - 35), f"Page {i + 1} of {n}", fontname="helv", fontsize=8)
        # fixed metadata + no_new_id => byte-identical output for identical input
        fixed = "D:20250101000000"
        self.doc.set_metadata({"producer": "docassist", "creator": "docassist", "creationDate": fixed, "modDate": fixed})
        return self.doc.tobytes(garbage=3, deflate=True, no_new_id=True)


# Base-14 Helvetica only has Latin-1 glyphs; map common typography to it, reject the rest (see unsupported_chars).
# ponytail: Latin-1 only; embed a Unicode font (e.g. pymupdf-fonts Noto) to accept Cyrillic/Greek text files.
_TYPO = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-",
                       "\u2026": "...", "\u2022": "-", "\u00a0": " ", "\u2009": " ", "\u20ac": "EUR"})


def latin1(text: str) -> str:
    return text.translate(_TYPO)


def unsupported_chars(text: str) -> str:
    """Characters text_to_pdf cannot draw (they would silently become '?')."""
    return "".join(sorted({c for c in latin1(text) if ord(c) > 255 or (ord(c) < 32 and c not in "\n\r\t")}))


def text_to_pdf(text: str, page_chars: int = 3000) -> bytes:
    """TXT/Markdown -> PDF, ~page_chars per page; '#' lines become headings."""
    text = latin1(text)
    w = PdfWriter()
    w.new_page()
    used = 0
    queue = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    while queue:
        para = queue.pop(0)
        style = "h2" if para.startswith("#") and "\n" not in para else "body"
        if style == "h2":
            para = para.lstrip("#").strip()
        if used >= page_chars or not w.add(style, para):
            if used == 0:  # does not fit on an empty page: split it in two and retry
                words = para.split(" ")
                if len(words) < 2:
                    raise ValueError("a single word does not fit on a page")
                half = len(words) // 2
                queue[:0] = [" ".join(words[:half]), " ".join(words[half:])]
                continue
            w.new_page()
            used = 0
            queue.insert(0, para if style == "body" else "# " + para)
            continue
        used += len(para)
    return w.tobytes(footer=False)
