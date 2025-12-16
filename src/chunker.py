from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional


@dataclass
class Document:
    doc_id: str
    source_path: str
    metadata: Dict[str, str]


@dataclass
class PreparedDocument:
    doc: Document
    clean_text: str
    page_map: List[Tuple[int, int, int]]  # (page_no, start_char, end_char) in clean_text
    stats: Dict[str, float]


# -----------------------------
# Output chunk type
# -----------------------------

@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    char_start: int
    char_end: int
    page_start: Optional[int]
    page_end: Optional[int]
    metadata: Dict[str, str]


# -----------------------------
# Helpers
# -----------------------------

def _normalize_for_chunking(text: str) -> str:
    # Keep paragraphs; just normalize crazy whitespace a bit
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _paragraph_spans(text: str) -> List[Tuple[int, int]]:
    """
    Pre-splitting: find paragraph spans separated by blank lines (double newline).
    Returns list of (start, end) char spans for each paragraph in the original text.
    """
    spans: List[Tuple[int, int]] = []
    # Split on 2+ newlines but keep offsets by scanning with regex
    # We'll treat any block of non-whitespace as a paragraph.
    for m in re.finditer(r"\S(?:.*?\S)?", text, flags=re.DOTALL):
        # This finds the whole non-empty region; but we'd prefer paragraph blocks.
        # So instead do a manual split:
        break

    parts = re.split(r"\n\s*\n", text)
    cursor = 0
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # find this paragraph in text at/after cursor
        idx = text.find(p, cursor)
        if idx == -1:
            # fallback: skip if offsets can't be recovered reliably
            continue
        start = idx
        end = idx + len(p)
        spans.append((start, end))
        cursor = end
    # If splitting failed badly, fallback to whole text
    if not spans:
        spans = [(0, len(text))]
    return spans


def _page_range_for_span(page_map: List[Tuple[int, int, int]], span_start: int, span_end: int) -> Tuple[Optional[int], Optional[int]]:
    """
    Given (page_no, start_char, end_char) spans and a chunk char span,
    return (page_start, page_end) if intersects; else (None, None).
    """
    if not page_map:
        return None, None

    pages = []
    for page_no, s, e in page_map:
        # intersection test
        if span_end <= s or span_start >= e:
            continue
        pages.append(page_no)

    if not pages:
        return None, None
    return min(pages), max(pages)


# -----------------------------
# Main chunking (char-based fixed size + overlap)
# -----------------------------

def chunk_prepared_document(
    pd: PreparedDocument,
    chunk_size_chars: int = 4000,
    overlap_chars: int = 400,
    min_chunk_chars: int = 300,
    strategy_name: str = "para_presplit_fixed_chars",
) -> List[Chunk]:
    """
    1) Pre-split into paragraph spans (double newlines)
    2) Pack into fixed-size chunks with overlap (char-based)
    """
    assert chunk_size_chars > 0
    assert 0 <= overlap_chars < chunk_size_chars

    text = _normalize_for_chunking(pd.clean_text)
    if not text:
        return []

    para_spans = _paragraph_spans(text)

    chunks: List[Chunk] = []
    doc_id = pd.doc.doc_id

    # We'll build a running buffer based on paragraph spans, but enforce fixed size.
    buffer_start: Optional[int] = None
    buffer_end: Optional[int] = None
    buffer_text_parts: List[str] = []

    def flush_buffer(final: bool = False):
        nonlocal buffer_start, buffer_end, buffer_text_parts
        if buffer_start is None or buffer_end is None:
            return
        chunk_text = "\n\n".join(buffer_text_parts).strip()
        if len(chunk_text) < min_chunk_chars and not final:
            return  # keep accumulating
        page_s, page_e = _page_range_for_span(pd.page_map, buffer_start, buffer_end)
        idx = len(chunks)
        chunk_id = f"{doc_id}::chunk_{idx:06d}"
        md = dict(pd.doc.metadata)
        md.update({
            "source_path": pd.doc.source_path,
            "chunk_index": str(idx),
            "chunk_strategy": strategy_name,
            "char_start": str(buffer_start),
            "char_end": str(buffer_end),
            "page_start": "" if page_s is None else str(page_s),
            "page_end": "" if page_e is None else str(page_e),
        })
        chunks.append(Chunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            text=chunk_text,
            char_start=buffer_start,
            char_end=buffer_end,
            page_start=page_s,
            page_end=page_e,
            metadata=md,
        ))

        # Prepare overlap: keep last overlap_chars from the *text span*.
        if overlap_chars > 0:
            # We reconstruct overlap slice from original text to preserve exact characters.
            overlap_end = buffer_end
            overlap_start = max(buffer_start, overlap_end - overlap_chars)
            overlap_text = text[overlap_start:overlap_end].strip()
            buffer_start = overlap_start
            buffer_end = overlap_end
            buffer_text_parts = [overlap_text] if overlap_text else []
        else:
            buffer_start = None
            buffer_end = None
            buffer_text_parts = []

    # Iterate paragraphs and pack
    for (ps, pe) in para_spans:
        para = text[ps:pe].strip()
        if not para:
            continue

        if buffer_start is None:
            buffer_start = ps
            buffer_end = pe
            buffer_text_parts = [para]
        else:
            # Tentatively add paragraph
            tentative_text = "\n\n".join(buffer_text_parts + [para])
            tentative_len = len(tentative_text)

            if tentative_len <= chunk_size_chars:
                buffer_text_parts.append(para)
                buffer_end = pe
            else:
                # Flush current buffer as a chunk
                flush_buffer(final=False)

                # After flush, buffer may contain overlap; try adding para again
                if buffer_start is None:
                    buffer_start = ps
                    buffer_end = pe
                    buffer_text_parts = [para]
                else:
                    tentative_text2 = "\n\n".join(buffer_text_parts + [para]).strip()
                    if len(tentative_text2) <= chunk_size_chars:
                        buffer_text_parts.append(para)
                        buffer_end = pe
                    else:
                        # Paragraph is too big to fit even after overlap.
                        # Hard-split this paragraph into fixed windows with overlap.
                        # (Still "fixed-size + overlap", just within one paragraph.)
                        # First flush overlap-only buffer if it has content.
                        flush_buffer(final=False)

                        start = ps
                        while start < pe:
                            end = min(start + chunk_size_chars, pe)
                            window = text[start:end].strip()
                            if window:
                                page_s, page_e = _page_range_for_span(pd.page_map, start, end)
                                idx = len(chunks)
                                chunk_id = f"{doc_id}::chunk_{idx:06d}"
                                md = dict(pd.doc.metadata)
                                md.update({
                                    "source_path": pd.doc.source_path,
                                    "chunk_index": str(idx),
                                    "chunk_strategy": strategy_name + "_hard_split",
                                    "char_start": str(start),
                                    "char_end": str(end),
                                    "page_start": "" if page_s is None else str(page_s),
                                    "page_end": "" if page_e is None else str(page_e),
                                })
                                chunks.append(Chunk(
                                    chunk_id=chunk_id,
                                    doc_id=doc_id,
                                    text=window,
                                    char_start=start,
                                    char_end=end,
                                    page_start=page_s,
                                    page_end=page_e,
                                    metadata=md,
                                ))
                            if end >= pe:
                                break
                            start = end - overlap_chars if overlap_chars > 0 else end

                        # reset buffer
                        buffer_start = None
                        buffer_end = None
                        buffer_text_parts = []

    # Flush leftovers
    flush_buffer(final=True)

    return chunks


def chunk_documents(
    prepared_docs: List[PreparedDocument],
    chunk_size_chars: int = 4000,
    overlap_chars: int = 400,
    min_chunk_chars: int = 300,
) -> List[Chunk]:
    all_chunks: List[Chunk] = []
    for pd in prepared_docs:
        all_chunks.extend(chunk_prepared_document(
            pd,
            chunk_size_chars=chunk_size_chars,
            overlap_chars=overlap_chars,
            min_chunk_chars=min_chunk_chars,
        ))
    return all_chunks