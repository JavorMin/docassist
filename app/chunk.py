"""Pages -> chunks. Structure-aware: sentences grouped into chunks, preferring
paragraph boundaries, with ~overlap characters carried into the next chunk.

Chunks never cross a page boundary, so a chunk is always
page.text[char_start:char_end] on exactly one page (tested invariant) and
every citation resolves to a single page.
"""
import re
from dataclasses import dataclass

_PARA = re.compile(r"[^\n]+(?:\n(?!\n)[^\n]*)*")
_SENT = re.compile(r"\S.*?(?:[.!?][\"')\]]?(?=\s)|$)", re.S)


@dataclass
class Chunk:
    page: int
    char_start: int
    char_end: int
    text: str
    section_path: str


def sentence_spans(text: str) -> list[list]:
    """[start, end, ends_paragraph] for every sentence."""
    out: list[list] = []
    for p in _PARA.finditer(text):
        before = len(out)
        for s in _SENT.finditer(p.group()):
            out.append([p.start() + s.start(), p.start() + s.end(), False])
        if len(out) > before:
            out[-1][2] = True
    return out


def chunk_page(text: str, target: int, overlap: int, fits=lambda s: True) -> list[tuple[int, int]]:
    """Greedy grouping of sentences. `fits(span_text)` enforces the embedder's token cap."""
    spans = sentence_spans(text)
    out = []
    i, n = 0, len(spans)
    while i < n:
        start = spans[i][0]
        j = i
        while j < n and spans[j][1] - start <= target:
            j += 1
        if j == i:  # one sentence longer than target: take it alone
            j = i + 1
        elif j < n:  # prefer to end on a paragraph boundary if that keeps >= half the target
            k = max((m for m in range(i, j) if spans[m][2]), default=None)
            if k is not None and spans[k][1] - start >= target // 2:
                j = k + 1
        while j - i > 1 and not fits(text[start:spans[j - 1][1]]):
            j -= 1
        # ponytail: a single sentence over the token cap is kept whole (embedder truncates its tail); split by words if real documents have them
        out.append((start, spans[j - 1][1]))
        if j >= n:
            break
        nxt = j  # overlap: restart at the earliest sentence within `overlap` chars of the end
        for m in range(j - 1, i, -1):
            if spans[j - 1][1] - spans[m][0] > overlap:
                break
            nxt = m
        i = nxt
    return out


def chunk_document(pages: list, target: int, overlap: int, count_tokens=None, max_tokens: int = 10**9) -> list[Chunk]:
    """pages: PageText objects (1-based page numbers by position). Tracks the heading stack for section paths."""
    stack: list[tuple[float, str]] = []  # (font size, heading)
    chunks = []
    for page_no, pt in enumerate(pages, start=1):
        events = list(pt.headings)

        def path_at(offset: int) -> str:
            while events and events[0][0] <= offset:
                _, size, head = events.pop(0)
                while stack and stack[-1][0] <= size:
                    stack.pop()
                stack.append((size, head))
            return " > ".join(h for _, h in stack)

        def fits(span: str) -> bool:
            return count_tokens is None or count_tokens(" > ".join(h for _, h in stack) + "\n" + span) <= max_tokens

        for s, e in chunk_page(pt.text, target, overlap, fits):
            path = path_at(s)
            # a chunk that starts with a heading belongs to that heading
            chunks.append(Chunk(page_no, s, e, pt.text[s:e], path))
        path_at(len(pt.text) + 1)  # carry the remaining headings of this page forward
    return chunks
