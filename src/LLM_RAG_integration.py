from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, Tuple
from openai import OpenAI

# Zakładam, że masz te klasy z wcześniejszego kodu:
# - Chunk
# - SearchResult
# - VectorRAG
from chunker import Chunk
from VectorRAG import VectorRAG, SearchResult


class LLM(Protocol):
    def generate(self, *, system: str, user: str) -> str:
        """Return assistant text."""
        ...


@dataclass
class RAGConfig:
    top_k: int = 5
    min_score: float = 0.0          # np. 0.55 jeśli chcesz odcinać słabe trafienia
    max_context_chars: int = 12_000 # prosty limit (zamiast tokenów)
    include_sources: bool = True


@dataclass
class OpenAIChatGPTLLM:
    """
    Minimalny wrapper na OpenAI Responses API.
    API key czyta z env: OPENAI_API_KEY (zalecane).
    """
    model: str = "gpt-5-mini"  # możesz też użyć np. "gpt-4.1"
    api_key: Optional[str] = None

    def __post_init__(self) -> None:
        self.client = OpenAI(api_key=self.api_key)

    def generate(self, *, system: str, user: str) -> str:
        # Responses API: input to lista "items" (najczęściej messages). :contentReference[oaicite:1]{index=1}
        resp = self.client.responses.create(
            model=self.model,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )

        # Najprościej wydobyć tekst:
        return resp.output_text


class RAGAnswerer:
    def __init__(self, rag: VectorRAG, llm: LLM, config: Optional[RAGConfig] = None):
        self.rag = rag
        self.llm = llm
        self.cfg = config or RAGConfig()

    def _build_context(self, results: List[SearchResult]) -> Tuple[str, List[Dict[str, str]]]:
        """
        Składa kontekst z chunków i zwraca:
          - context_text: string do promptu
          - sources: lista źródeł (chunk_id, doc_id, strony, score)
        """
        blocks: List[str] = []
        sources: List[Dict[str, str]] = []
        used = 0

        for r in results:
            if r.score < self.cfg.min_score:
                continue

            c = r.chunk
            header = (
                f"[SOURCE chunk_id={c.chunk_id} doc_id={c.doc_id} "
                f"pages={c.page_start}-{c.page_end} score={r.score:.3f}]"
            )
            body = c.text.strip()

            block = f"{header}\n{body}\n"
            if used + len(block) > self.cfg.max_context_chars:
                break

            blocks.append(block)
            used += len(block)

            sources.append({
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "pages": f"{c.page_start}-{c.page_end}",
                "score": f"{r.score:.3f}",
            })

        context_text = "\n".join(blocks).strip()
        return context_text, sources

    def answer(self, question: str) -> Dict[str, object]:
        """
        Zwraca dict z:
          - answer: tekst LLM
          - sources: metadane użytych chunków
          - retrieved: surowe wyniki retrievalu (opcjonalnie przydatne do debug)
        """
        retrieved = self.rag.retrieve(question, top_k=self.cfg.top_k)
        context_text, sources = self._build_context(retrieved)

        system = (
            "You are a helpful assistant. Answer using the provided context when possible. "
            "If the context does not contain the answer, say you don't know and ask for more info."
        )

        # Instrukcja cytowania — bardzo pomaga w RAG
        cite_rule = (
            "When you use information from the context, cite sources by writing "
            "the chunk_id in brackets, e.g. [eng_nlp_1.pdf::chunk_000011]."
            if self.cfg.include_sources else
            ""
        )

        user = f"""You will receive CONTEXT and a QUESTION.

{cite_rule}

CONTEXT:
<<<
{context_text if context_text else "(no relevant context retrieved)"}
>>>

QUESTION:
{question}

Write a clear, direct answer.
"""

        answer_text = self.llm.generate(system=system, user=user)

        return {
            "answer": answer_text,
            "sources": sources,
            "retrieved": [
                {
                    "score": float(r.score),
                    "chunk_id": r.chunk.chunk_id,
                    "doc_id": r.chunk.doc_id,
                    "pages": (r.chunk.page_start, r.chunk.page_end),
                }
                for r in retrieved
            ],
        }
