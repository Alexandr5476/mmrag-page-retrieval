"""Shared WordPiece windows with exact slices of the original OCR."""
from dataclasses import dataclass


@dataclass
class Window:
    doc: str
    page: int
    ids: list[int]
    text: str


def spans(n, width, overlap):
    if not 0 <= overlap < width:
        raise ValueError("Expected 0 <= overlap < width")
    start = 0
    while True:
        end = min(n, start + width)
        yield start, end
        if end == n:
            break
        start = end - overlap


def windows(pages, tokenizer, cfg):
    for p in pages:
        text = p["ocr_text"]
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False, verbose=False)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        for a, b in spans(len(ids), cfg["width"], cfg["overlap"]):
            left = offsets[a][0] if a else 0
            right = offsets[b-1][1] if b < len(ids) else len(text)
            yield Window(p["doc_id"], p["page_id"], ids[a:b], text[left:right])


def top_pages(pages, scores):
    best = {}
    for page, score in zip(pages, scores, strict=True):
        best[page] = max(best.get(page, float("-inf")), score)
    if not best:
        raise ValueError("Document has no pages")
    return sorted(best, key=lambda p: (-best[p], p))[:5]
