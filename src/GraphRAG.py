from __future__ import annotations

import json
import hashlib
import re
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Protocol, Any, Iterable, Set
from difflib import SequenceMatcher

import networkx as nx
from networkx.readwrite import json_graph


# =========================================================
# 1) Domain types: entity types & relation types
# =========================================================

ENTITY_TYPES: Set[str] = {
    "ASTRO_OBJECT",
    "PHENOMENON",
    "MODEL_OR_THEORY",
    "OBSERVABLE",
    "MEASUREMENT_METHOD",
    "INSTRUMENT",
    "DATASET_OR_SURVEY",
    "PHYSICAL_QUANTITY",
    "CONSTRAINT",
    "PARTICLE_OR_COMPONENT",
    "REGION",
}

REL_TYPES: Set[str] = {
    "OBSERVED_WITH",
    "IN_DATASET",
    "MEASURED_BY",
    "MEASURED_FROM",
    "HAS_OBSERVABLE",
    "EXPLAINED_BY",
    "PREDICTS",
    "CONSTRAINS",
    "CONSISTENT_WITH",
    "INCONSISTENT_WITH",
    "IMPLIES",
    "DEPENDS_ON",
    "AFFECTS",
    "PART_OF",
    "CANDIDATE_FOR",
    "CANNOT_BE",
}


# =========================================================
# 2) Input Chunk
# =========================================================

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


# =========================================================
# 3) Extraction result schema (what extractor must output)
# =========================================================

@dataclass
class ExtractedEntity:
    type: str
    name: str
    aliases: List[str] = field(default_factory=list)


@dataclass
class ExtractedRelation:
    src_name: str
    src_type: Optional[str]  # may be None (will be inferred/linked)
    rel_type: str
    dst_name: str
    dst_type: Optional[str]  # may be None
    quote: str               # short evidence quote from the chunk
    confidence: float = 1.0  # 0..1


@dataclass
class ExtractionResult:
    entities: List[ExtractedEntity] = field(default_factory=list)
    relations: List[ExtractedRelation] = field(default_factory=list)


class Extractor(Protocol):
    def extract(self, chunk: Chunk) -> ExtractionResult:
        ...


# =========================================================
# 4) Minimal fallback extractor (heuristic)
#    Replace with LLM extractor later.
# =========================================================

class HeuristicExtractor:
    """
    A very simple, conservative extractor so the pipeline runs end-to-end.
    It tries to detect a few common astronomy terms, quantities, and "cannot be" statements.
    Replace with an LLM-based extractor for real quality.
    """

    # some tiny dictionaries as examples
    _particles = ["dark matter", "dark energy", "baryons", "wimp", "axion", "sterile neutrino", "gravitino", "neutrino"]
    _instruments = ["hubble", "jwst", "chandra", "xmm-newton", "fermi", "fermi-lat", "h.e.s.s", "icecube", "alma", "gaia"]
    _surveys = ["sdss", "planck", "wmap", "des", "lsst", "pan-starrs", "boss"]
    _regions = ["milky way", "galactic center", "local group", "halo", "igm", "cgm", "ism"]

    _cannot_be_pat = re.compile(r"\b(?:cannot|can't)\b.*?\b(?:consist|be)\b", re.IGNORECASE)

    def extract(self, chunk: Chunk) -> ExtractionResult:
        text = chunk.text
        low = text.lower()

        entities: List[ExtractedEntity] = []
        relations: List[ExtractedRelation] = []

        def add_entity(t: str, name: str, aliases: Optional[List[str]] = None):
            if t not in ENTITY_TYPES:
                return
            entities.append(ExtractedEntity(type=t, name=name, aliases=aliases or []))

        for p in self._particles:
            if p in low:
                add_entity("PARTICLE_OR_COMPONENT", p)

        for inst in self._instruments:
            if inst in low:
                add_entity("INSTRUMENT", inst)

        for s in self._surveys:
            if s in low:
                add_entity("DATASET_OR_SURVEY", s)

        for r in self._regions:
            if r in low:
                add_entity("REGION", r)

        # very naive: look for "X cannot be Y" patterns around "dark matter"
        if "dark matter" in low:
            # attempt to find a sentence containing "cannot be"
            m = self._cannot_be_pat.search(text)
            if m:
                # use that sentence as quote (truncate)
                quote = text[m.start():m.end()]
                quote = quote.strip()
                if len(quote) > 300:
                    quote = quote[:300] + "…"

                # naive guess: if it mentions baryons/light particles/etc.
                dst = None
                for p in ["baryons", "baryonic", "light", "sub-kev", "sub-keV"]:
                    if p.lower() in quote.lower():
                        dst = p
                        break
                if dst:
                    relations.append(
                        ExtractedRelation(
                            src_name="dark matter",
                            src_type="PARTICLE_OR_COMPONENT",
                            rel_type="CANNOT_BE",
                            dst_name=dst,
                            dst_type="PARTICLE_OR_COMPONENT",
                            quote=quote,
                            confidence=0.6,
                        )
                    )

        return ExtractionResult(entities=entities, relations=relations)


# =========================================================
# 5) Graph storage model on NetworkX
# =========================================================
# Nodes: entity nodes only (typed).
# Edges: MultiDiGraph edges.
# We keep ONE edge per (src_entity_id, rel_type, dst_entity_id) and store evidence list on that edge.
# Evidence item includes chunk references for grounding/citations.


@dataclass
class Evidence:
    doc_id: str
    chunk_id: str
    page_start: Optional[int]
    page_end: Optional[int]
    char_start: int
    char_end: int
    quote: str
    confidence: float

    @staticmethod
    def from_chunk(chunk: Chunk, quote: str, confidence: float) -> "Evidence":
        q = quote.strip()
        if len(q) > 600:
            q = q[:600] + "…"
        return Evidence(
            doc_id=chunk.doc_id,
            chunk_id=chunk.chunk_id,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            quote=q,
            confidence=float(confidence),
        )


# =========================================================
# 6) Entity canonicalization & linking
# =========================================================

def normalize_name(name: str) -> str:
    name = name.strip()
    name = re.sub(r"\s+", " ", name)
    return name

def normalize_key(name: str) -> str:
    # a key for matching/linking
    return normalize_name(name).lower()

def make_entity_id(entity_type: str, canonical_name: str) -> str:
    base = f"{entity_type}::{normalize_key(canonical_name)}"
    return hashlib.sha1(base.encode("utf-8")).hexdigest()

def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


# =========================================================
# 7) GraphRAG Builder / Manager
# =========================================================

class GraphRAG:
    """
    Manages:
      - building/updating a knowledge graph from chunks,
      - incremental ingestion (processed chunk tracking),
      - persistence to disk (graph + state + indices).
    """

    def __init__(
        self,
        graph_dir: str | Path,
        extractor: Extractor,
        fuzzy_linking: bool = True,
        fuzzy_threshold: float = 0.92,
    ):
        self.graph_dir = Path(graph_dir)
        self.graph_dir.mkdir(parents=True, exist_ok=True)

        self.extractor = extractor
        self.fuzzy_linking = fuzzy_linking
        self.fuzzy_threshold = float(fuzzy_threshold)

        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()

        # indices for fast entity linking
        # key -> entity_id
        self.name_index: Dict[str, str] = {}
        # entity_id -> set(keys) (to remove/update)
        self.entity_keys: Dict[str, Set[str]] = {}

        # incremental ingestion
        self.processed_chunk_ids: Set[str] = set()

        # file paths
        self._graph_path = self.graph_dir / "graph.json"
        self._state_path = self.graph_dir / "state.json"
        self._index_path = self.graph_dir / "index.json"

        if self._graph_path.exists() and self._state_path.exists() and self._index_path.exists():
            self.load()

    # -------------------------
    # Persistence
    # -------------------------

    def save(self) -> None:
        data = json_graph.node_link_data(self.graph)
        self._graph_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

        state = {"processed_chunk_ids": sorted(self.processed_chunk_ids)}
        self._state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

        idx = {
            "name_index": self.name_index,
            "entity_keys": {eid: sorted(list(keys)) for eid, keys in self.entity_keys.items()},
            "fuzzy_linking": self.fuzzy_linking,
            "fuzzy_threshold": self.fuzzy_threshold,
        }
        self._index_path.write_text(json.dumps(idx, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self) -> None:
        data = json.loads(self._graph_path.read_text(encoding="utf-8"))
        self.graph = json_graph.node_link_graph(data, directed=True, multigraph=True)

        state = json.loads(self._state_path.read_text(encoding="utf-8"))
        self.processed_chunk_ids = set(state.get("processed_chunk_ids", []))

        idx = json.loads(self._index_path.read_text(encoding="utf-8"))
        self.name_index = dict(idx.get("name_index", {}))
        self.entity_keys = {eid: set(keys) for eid, keys in idx.get("entity_keys", {}).items()}
        self.fuzzy_linking = bool(idx.get("fuzzy_linking", self.fuzzy_linking))
        self.fuzzy_threshold = float(idx.get("fuzzy_threshold", self.fuzzy_threshold))

    # -------------------------
    # Core upserts
    # -------------------------

    def upsert_entity(self, entity_type: str, name: str, aliases: Optional[List[str]] = None) -> str:
        if entity_type not in ENTITY_TYPES:
            raise ValueError(f"Unknown entity type: {entity_type}")

        canonical = normalize_name(name)
        entity_id = make_entity_id(entity_type, canonical)

        if not self.graph.has_node(entity_id):
            self.graph.add_node(
                entity_id,
                entity_id=entity_id,
                type=entity_type,
                canonical_name=canonical,
                aliases=[],
            )

        # merge aliases
        node_aliases = set(self.graph.nodes[entity_id].get("aliases", []))
        for a in (aliases or []):
            a = normalize_name(a)
            if a and a != canonical:
                node_aliases.add(a)
        self.graph.nodes[entity_id]["aliases"] = sorted(node_aliases)

        # update indices
        self._index_entity(entity_id)

        return entity_id

    def _index_entity(self, entity_id: str) -> None:
        # remove old keys if any
        old_keys = self.entity_keys.get(entity_id, set())
        for k in old_keys:
            # only remove if it points to this entity_id
            if self.name_index.get(k) == entity_id:
                del self.name_index[k]

        node = self.graph.nodes[entity_id]
        keys: Set[str] = set()
        keys.add(normalize_key(node.get("canonical_name", "")))
        for a in node.get("aliases", []):
            keys.add(normalize_key(a))

        keys = {k for k in keys if k}  # drop empty
        for k in keys:
            self.name_index[k] = entity_id

        self.entity_keys[entity_id] = keys

    def link_entity(self, entity_type: Optional[str], name: str) -> str:
        """
        Map (type?, name) -> existing entity_id if possible, else create.
        If entity_type is None, we try to find best match across all types (less safe),
        but still supported for convenience.
        """
        candidate_name = normalize_name(name)
        key = normalize_key(candidate_name)

        # 1) exact match on index
        if key in self.name_index:
            return self.name_index[key]

        # 2) fuzzy match (optional)
        if self.fuzzy_linking and key:
            best_eid = None
            best_score = 0.0

            # If type known, restrict to that type
            for eid, node in self.graph.nodes(data=True):
                if entity_type and node.get("type") != entity_type:
                    continue
                ckey = normalize_key(node.get("canonical_name", ""))
                score = similarity(key, ckey)
                if score > best_score:
                    best_score = score
                    best_eid = eid

                # also compare to aliases
                for a in node.get("aliases", []):
                    score2 = similarity(key, normalize_key(a))
                    if score2 > best_score:
                        best_score = score2
                        best_eid = eid

            if best_eid is not None and best_score >= self.fuzzy_threshold:
                # add alias for future exact matches
                self.graph.nodes[best_eid].setdefault("aliases", [])
                aliases = set(self.graph.nodes[best_eid]["aliases"])
                aliases.add(candidate_name)
                self.graph.nodes[best_eid]["aliases"] = sorted(aliases)
                self._index_entity(best_eid)
                return best_eid

        # 3) create new
        # if no type, default to CONCEPT-like bucket: MODEL_OR_THEORY? Not good.
        # better: PHENOMENON as neutral? We'll choose PHENOMENON is also not neutral.
        # We'll choose OBSERVABLE? No.
        # For safety: require type, else default to PHENOMENON (but you can change).
        final_type = entity_type or "PHENOMENON"
        return self.upsert_entity(final_type, candidate_name, aliases=[])

    def upsert_relation(
        self,
        src_entity_id: str,
        rel_type: str,
        dst_entity_id: str,
        evidence: Evidence,
    ) -> None:
        if rel_type not in REL_TYPES:
            raise ValueError(f"Unknown rel_type: {rel_type}")

        # Find existing edge with same rel_type between these nodes
        existing_key = None
        for k, attrs in self.graph.get_edge_data(src_entity_id, dst_entity_id, default={}).items():
            if attrs.get("rel_type") == rel_type:
                existing_key = k
                break

        if existing_key is None:
            self.graph.add_edge(
                src_entity_id,
                dst_entity_id,
                rel_type=rel_type,
                evidences=[asdict(evidence)],
            )
        else:
            attrs = self.graph.edges[src_entity_id, dst_entity_id, existing_key]
            evs = attrs.get("evidences", [])
            evs.append(asdict(evidence))
            # optional: deduplicate by chunk_id + quote
            dedup = {}
            for e in evs:
                key = (e.get("chunk_id"), e.get("quote"))
                dedup[key] = e
            attrs["evidences"] = list(dedup.values())

    # -------------------------
    # Ingestion
    # -------------------------

    def ingest_chunks(self, chunks: List[Chunk], save: bool = True) -> None:
        """
        Incrementally ingest chunks into the graph:
          - skips chunks already processed
          - extracts entities+relations
          - links/upserts entities
          - upserts relations with evidences
          - marks chunk as processed
        """
        for chunk in chunks:
            if chunk.chunk_id in self.processed_chunk_ids:
                continue

            result = self.extractor.extract(chunk)

            # Upsert/link entities first
            # (We also keep a local mapping name->entity_id for this chunk)
            local_map: Dict[Tuple[Optional[str], str], str] = {}

            for ent in result.entities:
                if ent.type not in ENTITY_TYPES:
                    continue
                eid = self.upsert_entity(ent.type, ent.name, ent.aliases)
                local_map[(ent.type, normalize_key(ent.name))] = eid
                # also map aliases in local_map for convenience
                for a in ent.aliases:
                    local_map[(ent.type, normalize_key(a))] = eid

            # Relations
            for rel in result.relations:
                if rel.rel_type not in REL_TYPES:
                    continue

                src_key = (rel.src_type, normalize_key(rel.src_name))
                dst_key = (rel.dst_type, normalize_key(rel.dst_name))

                src_id = local_map.get(src_key) or self.link_entity(rel.src_type, rel.src_name)
                dst_id = local_map.get(dst_key) or self.link_entity(rel.dst_type, rel.dst_name)

                ev = Evidence.from_chunk(chunk, quote=rel.quote, confidence=rel.confidence)
                self.upsert_relation(src_id, rel.rel_type, dst_id, ev)

            self.processed_chunk_ids.add(chunk.chunk_id)

        if save:
            self.save()

    # -------------------------
    # Simple retrieval helpers (optional)
    # -------------------------

    def find_entity(self, name: str) -> Optional[str]:
        key = normalize_key(name)
        return self.name_index.get(key)

    def neighbors_facts(self, entity_id: str, hops: int = 1) -> List[Dict[str, Any]]:
        """
        Return a list of facts (src, rel_type, dst) with evidences, expanding up to N hops.
        Minimal helper for GraphRAG retrieval stage.
        """
        if not self.graph.has_node(entity_id):
            return []

        facts: List[Dict[str, Any]] = []
        frontier = {entity_id}
        visited = {entity_id}

        for _ in range(hops):
            next_frontier = set()
            for u in frontier:
                # for v, key, attrs in self.graph.out_edges(u, keys=True, data=True):
                for _, v, key, attrs in self.graph.out_edges(u, keys=True, data=True):
                    rel_type = attrs.get("rel_type")
                    facts.append({
                        "src_entity_id": u,
                        "src_name": self.graph.nodes[u].get("canonical_name"),
                        "rel_type": rel_type,
                        "dst_entity_id": v,
                        "dst_name": self.graph.nodes[v].get("canonical_name"),
                        "evidences": attrs.get("evidences", []),
                    })
                    if v not in visited:
                        visited.add(v)
                        next_frontier.add(v)
            frontier = next_frontier

        return facts


# =========================================================
# 8) Example usage
# =========================================================

if __name__ == "__main__":
    # chunks: List[Chunk] = ...  # from your chunking module
    chunks: List[Chunk] = []

    graphrag = GraphRAG(
        graph_dir="graph_store",
        extractor=HeuristicExtractor(),  # replace with LLM extractor later
        fuzzy_linking=True,
        fuzzy_threshold=0.92,
    )

    # Build / extend graph incrementally
    graphrag.ingest_chunks(chunks, save=True)

    # Quick exploration:
    eid = graphrag.find_entity("dark matter")
    if eid:
        facts = graphrag.neighbors_facts(eid, hops=2)
        for f in facts[:10]:
            print(f"{f['src_name']} -[{f['rel_type']}]-> {f['dst_name']}")
