import re
from typing import List, Optional, Tuple

def _tokenize(text: str) -> List[str]:
    # prosto: litery/cyfry + myślnik
    return re.findall(r"[a-zA-Z0-9\-]+", text.lower())

def pick_seed_entities(graphrag, question: str, max_seeds: int = 3) -> List[str]:
    toks = _tokenize(question)
    if not toks:
        return []

    # generuj n-gramy (3,2,1) i sprawdzaj w index
    found: List[Tuple[int, str]] = []  # (n, entity_id)
    seen = set()

    for n in (3, 2, 1):
        for i in range(0, len(toks) - n + 1):
            phrase = " ".join(toks[i:i+n])
            eid = graphrag.find_entity(phrase)
            if eid and eid not in seen:
                found.append((n, eid))
                seen.add(eid)

    # preferuj dłuższe frazy
    found.sort(key=lambda x: x[0], reverse=True)
    return [eid for _, eid in found[:max_seeds]]



from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple

@dataclass
class HybridRAGConfig:
    # Vector
    top_k: int = 5
    min_score: float = 0.0
    max_context_chars: int = 12_000

    # Graph
    hops: int = 2
    max_facts: int = 30
    min_confidence: float = 0.5

    include_sources: bool = True
    max_seeds: int = 3


class HybridRAGAnswerer:
    def __init__(self, rag, graphrag, llm, config: Optional[HybridRAGConfig] = None):
        self.rag = rag
        self.graphrag = graphrag
        self.llm = llm
        self.cfg = config or HybridRAGConfig()

    def _build_vector_context(self, question: str):
        retrieved = self.rag.retrieve(question, top_k=self.cfg.top_k)

        blocks: List[str] = []
        sources: List[Dict[str, str]] = []
        used = 0

        for r in retrieved:
            if r.score < self.cfg.min_score:
                continue
            c = r.chunk
            header = f"[VEC chunk_id={c.chunk_id} doc_id={c.doc_id} pages={c.page_start}-{c.page_end} score={r.score:.3f}]"
            body = c.text.strip()
            block = f"{header}\n{body}\n"

            if used + len(block) > self.cfg.max_context_chars:
                break

            blocks.append(block)
            used += len(block)

            sources.append({
                "kind": "vector",
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "pages": f"{c.page_start}-{c.page_end}",
                "score": f"{r.score:.3f}",
            })

        return "\n".join(blocks).strip(), sources, retrieved

    def _build_graph_context(self, question: str, seed_entity: Optional[str] = None):
        # seed_entity (opcjonalnie) ma pierwszeństwo
        seed_eids: List[str] = []
        if seed_entity:
            eid = self.graphrag.find_entity(seed_entity) or seed_entity  # jeśli user podał już eid
            if isinstance(eid, str) and self.graphrag.graph.has_node(eid):
                seed_eids = [eid]
            else:
                # spróbuj po nazwie
                eid2 = self.graphrag.find_entity(seed_entity)
                if eid2:
                    seed_eids = [eid2]

        if not seed_eids:
            seed_eids = pick_seed_entities(self.graphrag, question, max_seeds=self.cfg.max_seeds)

        facts_all: List[Dict[str, Any]] = []
        for eid in seed_eids:
            facts_all.extend(self.graphrag.neighbors_facts(eid, hops=self.cfg.hops))

        # filtr confidence z evidences (u Ciebie confidence jest w evidence; a w relacji nie zawsze)
        def best_conf(fact: Dict[str, Any]) -> float:
            evs = fact.get("evidences", []) or []
            if not evs:
                return 1.0
            return max(float(e.get("confidence", 1.0)) for e in evs)

        facts_all = [f for f in facts_all if best_conf(f) >= self.cfg.min_confidence]
        facts_all = facts_all[: self.cfg.max_facts]

        # składamy krótkie “triple + evidence”
        lines: List[str] = []
        sources: List[Dict[str, str]] = []

        for f in facts_all:
            src = f.get("src_name")
            rel = f.get("rel_type")
            dst = f.get("dst_name")
            evs = f.get("evidences", []) or []

            # bierz 1 evidence (najwyższe confidence)
            ev_best = None
            if evs:
                ev_best = sorted(evs, key=lambda e: float(e.get("confidence", 1.0)), reverse=True)[0]

            if ev_best:
                chunk_id = ev_best.get("chunk_id", "")
                quote = (ev_best.get("quote", "") or "").strip()
                if len(quote) > 240:
                    quote = quote[:240] + "…"
                conf = float(ev_best.get("confidence", 1.0))
                lines.append(f"- {src} -[{rel}]-> {dst} (conf={conf:.2f}) [GRAPH:{chunk_id}] :: “{quote}”")
                sources.append({
                    "kind": "graph",
                    "chunk_id": chunk_id,
                    "doc_id": ev_best.get("doc_id", ""),
                    "pages": f"{ev_best.get('page_start')}-{ev_best.get('page_end')}",
                    "confidence": f"{conf:.2f}",
                })
            else:
                lines.append(f"- {src} -[{rel}]-> {dst}")

        context = "\n".join(lines).strip()
        return context, sources, seed_eids, facts_all

    def answer(self, question: str, seed_entity: Optional[str] = None) -> Dict[str, Any]:
        vec_ctx, vec_sources, retrieved = self._build_vector_context(question)
        graph_ctx, graph_sources, seed_eids, facts = self._build_graph_context(question, seed_entity=seed_entity)

        # buduj final context (najpierw graf, potem tekst)
        # pilnujemy limitu znaków łącznie (prosto)
        parts: List[str] = []
        if graph_ctx:
            parts.append("GRAPH FACTS:\n" + graph_ctx)
        if vec_ctx:
            parts.append("VECTOR CONTEXT:\n" + vec_ctx)

        context_text = "\n\n".join(parts).strip()
        if len(context_text) > self.cfg.max_context_chars:
            context_text = context_text[: self.cfg.max_context_chars] + "…"

        system = (
            "You are a helpful assistant. Use the provided context. "
            "If the context is insufficient, say what is missing."
        )

        cite_rule = (
            "Cite VECTOR sources as [eng_nlp_x.pdf::chunk_000123]. "
            "Cite GRAPH evidence as [GRAPH:eng_nlp_x.pdf::chunk_000123]."
            if self.cfg.include_sources else
            ""
        )

        user = f"""You will receive CONTEXT and a QUESTION.

{cite_rule}

CONTEXT:
<<<
{context_text if context_text else "(no context retrieved)"}
>>>

QUESTION:
{question}

Answer clearly and directly.
"""

        answer_text = self.llm.generate(system=system, user=user)

        return {
            "answer": answer_text,
            "sources": (graph_sources + vec_sources),
            "seed_entities": seed_eids,
            "graph_facts": facts,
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
