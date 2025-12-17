from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Tuple

from GraphRAG import GraphRAG
# zakładam że masz:
# - GraphRAG (z neighbors_facts)
# - OpenAIChatGPTLLM (to co już masz)
from GraphRAG import GraphRAG


class LLM(Protocol):
    def generate(self, *, system: str, user: str) -> str:
        ...


@dataclass
class GraphRAGConfig:
    hops: int = 2
    max_facts: int = 40
    min_confidence: float = 0.0       # odetniesz słabsze evidence
    max_context_chars: int = 12_000
    include_sources: bool = True



import re
from typing import List, Tuple, Optional

STOPWORDS = {
    "what","can","we","infer","about","and","their","at","the","a","an","of","to","in","on","for","with",
    "is","are","was","were","do","does","did","how","why","when","where","which",
}

def _tokens(text: str) -> List[str]:
    t = re.sub(r"[^a-zA-Z0-9_\-\s]", " ", text.lower())
    toks = [x for x in t.split() if x and x not in STOPWORDS]
    return toks

def pick_seed_entities_from_question(graphrag, question: str, max_seeds: int = 3) -> List[str]:
    toks = _tokens(question)

    # sprawdzamy 3-gramy, 2-gramy, 1-gramy (najpierw dłuższe frazy)
    candidates: List[str] = []
    for n in (3, 2, 1):
        for i in range(0, len(toks) - n + 1):
            phrase = " ".join(toks[i:i+n])
            eid = graphrag.find_entity(phrase)
            if eid:
                candidates.append(eid)

    # dedup zachowując kolejność
    seen = set()
    out = []
    for eid in candidates:
        if eid not in seen:
            seen.add(eid)
            out.append(eid)
        if len(out) >= max_seeds:
            break
    return out



class GraphRAGAnswerer:
    def __init__(self, graphrag: GraphRAG, llm: LLM, config: Optional[GraphRAGConfig] = None):
        self.graphrag = graphrag
        self.llm = llm
        self.cfg = config or GraphRAGConfig()

    def _pick_best_evidence(self, evidences: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Weź jedno evidence (np. najwyższa confidence)."""
        if not evidences:
            return None
        evidences = sorted(evidences, key=lambda e: float(e.get("confidence", 0.0)), reverse=True)
        best = evidences[0]
        if float(best.get("confidence", 0.0)) < self.cfg.min_confidence:
            return None
        return best

    def _build_graph_context(self, facts: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, str]]]:
        blocks: List[str] = []
        sources: List[Dict[str, str]] = []
        used = 0

        # ogranicz liczbę faktów
        facts = facts[: self.cfg.max_facts]

        for i, f in enumerate(facts, start=1):
            src = f.get("src_name")
            rel = f.get("rel_type")
            dst = f.get("dst_name")

            ev = self._pick_best_evidence(f.get("evidences", []))
            if ev is None:
                # możesz też pozwolić na "fact without evidence" – ja domyślnie pomijam
                continue

            chunk_id = ev.get("chunk_id", "unknown_chunk")
            doc_id = ev.get("doc_id", "unknown_doc")
            pages = f"{ev.get('page_start')}-{ev.get('page_end')}"
            quote = (ev.get("quote") or "").strip().replace("\n", " ")

            # fajny, czytelny zapis: triple + cytat jako uzasadnienie
            block = (
                f"[FACT {i}] {src} -[{rel}]-> {dst} "
                f"[{chunk_id} pages={pages}]\n"
                f"Evidence: \"{quote}\"\n"
            )

            if used + len(block) > self.cfg.max_context_chars:
                break

            blocks.append(block)
            used += len(block)

            if self.cfg.include_sources:
                sources.append({
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "pages": pages,
                    "confidence": str(ev.get("confidence", "")),
                })

        return "\n".join(blocks).strip(), sources

    # def answer(self, question: str, seed_entity: Optional[str] = None) -> Dict[str, object]:
    #     """
    #     seed_entity:
    #       - jeśli podasz np. "squarks", to budujemy kontekst z sąsiedztwa tej encji
    #       - jeśli None, to spróbujemy wziąć encję z pytania (najprościej: whole question)
    #     """
    #     seed = seed_entity or question
    #     eid = self.graphrag.find_entity(seed)

    #     facts: List[Dict[str, Any]] = []
    #     if eid:
    #         facts = self.graphrag.neighbors_facts(eid, hops=self.cfg.hops)

    #     context_text, sources = self._build_graph_context(facts)
    def answer(self, question: str, seed_entity: Optional[str] = None) -> Dict[str, object]:
        if seed_entity:
            seed_eids = [self.graphrag.find_entity(seed_entity)]
            seed_eids = [x for x in seed_eids if x]
        else:
            seed_eids = pick_seed_entities_from_question(self.graphrag, question, max_seeds=3)
            print(seed_eids)

        seed = seed_entity or question
        facts = []
        for eid in seed_eids:
            facts.extend(self.graphrag.neighbors_facts(eid, hops=self.cfg.hops))

        context_text, sources = self._build_graph_context(facts)

        system = (
            "You are a helpful assistant. Answer using the provided context when possible. "
            "If the context does not contain the answer, say you don't know and ask for more info."
        )

        cite_rule = (
            "When you use information from the context, cite sources by writing the chunk_id in brackets, "
            "e.g. [eng_nlp_2.pdf::chunk_000001]."
            if self.cfg.include_sources else
            ""
        )

        user = f"""You will receive GRAPH_CONTEXT and a QUESTION.

{cite_rule}

GRAPH_CONTEXT:
<<<
{context_text if context_text else "(no graph facts retrieved)"}
>>>

QUESTION:
{question}

Write a clear, direct answer grounded in the graph context.
"""

        answer_text = self.llm.generate(system=system, user=user)

        return {
            "answer": answer_text,
            "sources": sources,
            "graph_seed": seed_entity or seed,
            "facts_used": facts[: self.cfg.max_facts],
        }
