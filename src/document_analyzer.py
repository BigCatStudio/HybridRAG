from __future__ import annotations

import os
import re
import glob
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

from pypdf import PdfReader
import re

from openai import OpenAI
from pydantic import BaseModel, Field


# -----------------------------
# Data models (outputs)
# -----------------------------

@dataclass
class Document:
    doc_id: str
    source_path: str
    metadata: Dict[str, str]


@dataclass
class PreparedDocument:
    doc: Document
    clean_text: str
    page_map: List[Tuple[int, int, int]]  # (page_no, start_char, end_char)
    stats: Dict[str, float]


# -----------------------------
# Structured output schema from the model
# (OpenAI Structured Outputs via OpenAI SDK parse)
# -----------------------------

class CleanResult(BaseModel):
    cleaned_text: str = Field(
        description="Czysty tekst: tylko zwykły tekst artykułu, bez nagłówków/stopek i śmieci."
    )
    removed_notes: List[str] = Field(
        default_factory=list,
        description="Krótka lista tego, co usunięto (np. headers/footers, page numbers, junk blocks)."
    )
    warnings: List[str] = Field(
        default_factory=list,
        description="Ostrzeżenia, np. 'possible equation block removed' itp."
    )


# -----------------------------
# Module: PDF -> raw text
# -----------------------------

def read_pdf_pages_text(pdf_path: str) -> List[str]:
    """Extract plain text from PDF page-by-page (no OCR, no tables/images processing)."""
    reader = PdfReader(pdf_path)
    pages: List[str] = []
    for i, page in enumerate(reader.pages):
        txt = page.extract_text() or ""
        pages.append(txt)
    return pages


# Usuwanie referencji
REF_HEADINGS = [
    r"references",
    r"bibliography",
    r"literature",
    r"literatura",
    r"reference[s]?\s*cited",
    r"works\s*cited",
]
def strip_references_by_heading(text: str) -> str:
    # szukamy nagłówka w osobnej linii
    pattern = r"(?im)^\s*(%s)\s*$" % "|".join(REF_HEADINGS)
    m = re.search(pattern, text)
    if not m:
        return text
    return text[:m.start()].rstrip()



# -----------------------------
# Lightweight heuristics
# -----------------------------

def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # collapse excessive spaces but keep newlines
    text = re.sub(r"[ \t]+", " ", text)
    # collapse too many blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_page_numbers(lines: List[str]) -> List[str]:
    out = []
    for ln in lines:
        if re.fullmatch(r"\s*\d+\s*", ln):
            continue
        out.append(ln)
    return out


def detect_repeated_headers_footers(pages: List[str], top_k_lines: int = 2, bottom_k_lines: int = 2,
                                    min_repeat_ratio: float = 0.6) -> Tuple[set[str], set[str]]:
    """
    Detect repeated header/footer lines across pages.
    If a line appears in >= min_repeat_ratio of pages, treat it as header/footer candidate.
    """
    n = max(1, len(pages))
    header_counts: Dict[str, int] = {}
    footer_counts: Dict[str, int] = {}

    for p in pages:
        lines = [ln.strip() for ln in p.split("\n") if ln.strip()]
        for ln in lines[:top_k_lines]:
            header_counts[ln] = header_counts.get(ln, 0) + 1
        for ln in lines[-bottom_k_lines:]:
            footer_counts[ln] = footer_counts.get(ln, 0) + 1

    header = {ln for ln, c in header_counts.items() if (c / n) >= min_repeat_ratio and len(ln) >= 5}
    footer = {ln for ln, c in footer_counts.items() if (c / n) >= min_repeat_ratio and len(ln) >= 5}
    return header, footer


def dehyphenate_linebreaks(text: str) -> str:
    # join "astro-\nphysics" -> "astrophysics"
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)


def drop_obvious_junk_lines(text: str) -> str:
    """
    Remove lines that look like table/equation garbage (simplified).
    We keep it conservative to avoid deleting real scientific text.
    """
    kept = []
    for ln in text.split("\n"):
        s = ln.strip()
        if not s:
            kept.append("")
            continue

        # Ratio of non-letters (very rough)
        non_letter = sum(1 for ch in s if not ch.isalpha() and not ch.isspace())
        ratio = non_letter / max(1, len(s))

        # Remove lines that are mostly symbols and short-ish
        if ratio >= 0.60 and len(s) <= 120:
            continue

        # Remove "column-like" lines: many repeated spaces with lots of digits
        if len(re.findall(r"\d", s)) >= 10 and ("  " in ln or "\t" in ln):
            continue

        kept.append(ln)
    out = "\n".join(kept)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def heuristic_clean_pages(pages: List[str]) -> Tuple[List[str], Dict[str, float]]:
    pages_norm = [normalize_whitespace(p) for p in pages]
    header_lines, footer_lines = detect_repeated_headers_footers(pages_norm)

    cleaned_pages: List[str] = []
    removed_header_hits = 0
    removed_footer_hits = 0

    for p in pages_norm:
        lines = [ln.strip("\n") for ln in p.split("\n")]
        # strip repeated headers/footers
        out_lines = []
        for idx, ln in enumerate(lines):
            s = ln.strip()
            if s in header_lines:
                removed_header_hits += 1
                continue
            if s in footer_lines:
                removed_footer_hits += 1
                continue
            out_lines.append(ln)

        out_lines = strip_page_numbers(out_lines)
        page_text = "\n".join(out_lines)
        page_text = dehyphenate_linebreaks(page_text)
        page_text = drop_obvious_junk_lines(page_text)
        cleaned_pages.append(page_text)

    # stats
    total_chars_in = sum(len(p) for p in pages)
    total_chars_out = sum(len(p) for p in cleaned_pages)
    stats = {
        "pages": float(len(pages)),
        "chars_in": float(total_chars_in),
        "chars_after_heuristics": float(total_chars_out),
        "header_lines_detected": float(len(header_lines)),
        "footer_lines_detected": float(len(footer_lines)),
        "header_hits_removed": float(removed_header_hits),
        "footer_hits_removed": float(removed_footer_hits),
    }
    return cleaned_pages, stats


# -----------------------------
# LLM cleaning (ChatGPT)
# -----------------------------

CLEANING_INSTRUCTIONS = """\
Jesteś narzędziem do czyszczenia tekstu wyekstrahowanego z PDF (artykuł naukowy z astronomii).
Twoim celem jest WYŁĄCZNIE uporządkować tekst do dalszego chunkowania.

Twarde zasady (MUSISZ):
- NIE streszczaj, NIE parafrazuj, NIE dopisuj faktów.
- Zachowaj wszystkie liczby, jednostki, nazwy własne i terminy 1:1 (jeśli są w tekście).
- Dozwolone zmiany: usunięcie nagłówków/stopek, numerów stron, oczywistych artefaktów PDF, poprawa łamań linii i dzielenia wyrazów na końcu linii, usunięcie ewidentnych bloków-śmieci (np. losowe symbole).
- Zachowaj akapity; dopuszczalne jest scalanie zdań rozbitych bez sensu przez łamanie linii.
- Jeśli widzisz fragmenty ewidentnie będące tabelą/wykresami/wzorami w formie śmieci — usuń je, ALE dodaj ostrzeżenie w 'warnings'.

Masz zwrócić wynik w formacie zgodnym ze schematem:
- cleaned_text: string
- removed_notes: list[string]
- warnings: list[string]
"""

def llm_clean_text(client: OpenAI, model: str, text: str, max_output_tokens: int = 10000) -> CleanResult:
    """
    Uses OpenAI Structured Outputs via SDK parse() to ensure JSON schema adherence.
    Docs: Structured Outputs + responses.parse. :contentReference[oaicite:2]{index=2}
    """
    # Prefer list-of-messages input to be explicit about roles.
    response = client.responses.parse(
        model=model,
        instructions=CLEANING_INSTRUCTIONS,
        input=[
            {"role": "user", "content": "Wyczyść poniższy tekst do chunkowania, zgodnie z zasadami.\n\n---\n" + text}
        ],
        text_format=CleanResult,
        max_output_tokens=max_output_tokens,
    )
    return response.output_parsed


# -----------------------------
# Glue: build PreparedDocument
# -----------------------------

def build_page_map(pages: List[str]) -> Tuple[str, List[Tuple[int, int, int]]]:
    """
    Concatenate pages into one text and keep mapping of character spans to page numbers.
    """
    parts = []
    page_map: List[Tuple[int, int, int]] = []
    cursor = 0
    for i, p in enumerate(pages):
        p = p.strip()
        if not p:
            continue
        start = cursor
        parts.append(p)
        cursor += len(p)
        end = cursor
        page_map.append((i, start, end))
        # add separator between pages
        parts.append("\n\n")
        cursor += 2
    full = "".join(parts).strip()
    # fix map end if trailing strip removed chars
    if page_map:
        last_page, s, e = page_map[-1]
        page_map[-1] = (last_page, s, min(e, len(full)))
    return full, page_map


def stable_doc_id_from_path(path: str) -> str:
    # simple stable id; for production use hash of file bytes
    base = os.path.basename(path)
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", base)


def prepare_pdf_for_chunking(
    pdf_path: str,
    client: OpenAI,
    model: str = "gpt-4o-mini",
    metadata: Optional[Dict[str, str]] = None,
    llm_max_chars: int = 120_000,
) -> PreparedDocument:
    """
    End-to-end:
    PDF -> raw pages -> heuristics -> (optional) LLM cleaning -> PreparedDocument
    """
    metadata = metadata or {}
    doc = Document(
        doc_id=stable_doc_id_from_path(pdf_path),
        source_path=pdf_path,
        metadata=metadata,
    )

    pages_raw = read_pdf_pages_text(pdf_path)
    pages_heur, stats = heuristic_clean_pages(pages_raw)
    heur_text, page_map = build_page_map(pages_heur)
    # TODO dodać wywalanie bibliografi - heur_text_no_bibliography = strip_references_by_heading(heur_text)

    # If huge, you can truncate or run cleaning per-page / per-block.
    truncated = False
    llm_input = heur_text
    print("długosc tekstu: ", len(llm_input))
    print("Max dlugosc: ", llm_max_chars)
    if len(llm_input) > llm_max_chars:
        llm_input = llm_input[:llm_max_chars]
        truncated = True

    # TODO przepisac to ładniej - wysyła do chata porcje po 10000 znaków
    i = 0
    clean_result = ""
    while True:
        print(f"Iteracja {i} - {i + 10000}\n")
        if (i + 10000) > len(llm_input):
            part_clean_result = llm_clean_text(client=client, model=model, text=llm_input[i : len(llm_input)])
            clean_result += part_clean_result.cleaned_text
            break
        part_clean_result = llm_clean_text(client=client, model=model, text=llm_input[i : i + 10000])
        clean_result += part_clean_result.cleaned_text
        i += 10000
    
    
    #clean_result = llm_clean_text(client=client, model=model, text=llm_input)
    #clean_text = normalize_whitespace(clean_result.cleaned_text)
    clean_text = normalize_whitespace(clean_result)

    # print("Tekst po obrópce AI:", clean_text)

    stats.update({
        "chars_after_llm": float(len(clean_text)),
        "llm_truncated_input": float(1.0 if truncated else 0.0),
        # "llm_removed_notes_count": float(len(clean_result.removed_notes)),
        # "llm_warnings_count": float(len(clean_result.warnings)),
    })

    return PreparedDocument(
        doc=doc,
        clean_text=clean_text,
        page_map=page_map,
        stats=stats,
    )


# -----------------------------
# CLI-like usage
# -----------------------------

def prepare_folder(folder: str, pattern: str = "*.pdf") -> List[PreparedDocument]:
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    pdfs = sorted(glob.glob(os.path.join(folder, pattern)))
    prepared: List[PreparedDocument] = []

    for pdf_path in pdfs:
        pd = prepare_pdf_for_chunking(
            pdf_path=pdf_path,
            client=client,
            model=os.environ.get("OPENAI_CLEAN_MODEL", "gpt-4o-mini"),
            metadata={"domain": "astronomy"},   # TODO przemyslec co z tym - może dodawać kilka haseł pasujących do artykułów
        )
        prepared.append(pd)
        #print(f"[OK] {os.path.basename(pdf_path)} -> chars: {len(pd.clean_text)} | warnings: {int(pd.stats['llm_warnings_count'])}")

    return prepared



if __name__ == "__main__":
    # Example:
    # export OPENAI_API_KEY="..."
    # python prepare_pdfs.py /path/to/pdfs
    import sys
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python prepare_pdfs.py <folder_with_pdfs>")
    data = prepare_folder(sys.argv[1])
    
    for document_data in data:
        document = document_data.doc
        print("doc_id: ", document.doc_id)
        print("source_path: ", document.source_path)
        print("metadata: ", document.metadata)
        
        print("page_map: ", document_data.page_map)
        print("stats: \n")
        for key, value in document_data.stats.items():
            print(f"{key} - {value}")
        
        print("\ntext: ", document_data.clean_text)
        
