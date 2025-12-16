from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer


# ----------------------------
# Data models
# ----------------------------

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


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity


class Embedder(Protocol):
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        ...

    def embed_query(self, text: str) -> np.ndarray:
        ...


# ----------------------------
# Sentence-Transformers Embedder
# ----------------------------

class SentenceTransformersEmbedder:
    """
    Default model suggestions:
      - "all-MiniLM-L6-v2"         (fast, good baseline, 384d)
      - "multi-qa-mpnet-base-dot-v1" (good for QA/RAG, 768d)
      - "BAAI/bge-base-en-v1.5"    (very strong for retrieval, 768d)
    """

    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5", device: str | None = None):
        self.model = SentenceTransformer(model_name, device=device)

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        # normalize_embeddings=True => od razu L2-normalized (idealne pod cosine)
        vecs = self.model.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vecs.astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vec = self.model.encode(
            text,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return vec.astype(np.float32)


# ----------------------------
# Minimal vector store (NPZ + JSON)
# ----------------------------

class NpzVectorStore:
    def __init__(self, dir_path: str | Path):
        self.dir_path = Path(dir_path)
        self.dir_path.mkdir(parents=True, exist_ok=True)

        self._vec_path = self.dir_path / "vectors.npz"
        self._idx_path = self.dir_path / "index.json"

        self._vectors: Optional[np.ndarray] = None  # (N, D) float32, normalized
        self._chunks: List[Chunk] = []
        self._chunk_id_to_row: Dict[str, int] = {}

        if self._idx_path.exists() and self._vec_path.exists():
            self.load()

    def load(self) -> None:
        idx = json.loads(self._idx_path.read_text(encoding="utf-8"))
        vectors = np.load(self._vec_path)["vectors"].astype(np.float32)

        self._chunks = [Chunk(**c) for c in idx["chunks"]]
        self._chunk_id_to_row = {c.chunk_id: i for i, c in enumerate(self._chunks)}
        self._vectors = vectors

    def save(self) -> None:
        if self._vectors is None:
            raise RuntimeError("No vectors to save")

        idx = {"chunks": [c.__dict__ for c in self._chunks]}
        self._idx_path.write_text(json.dumps(idx, ensure_ascii=False, indent=2), encoding="utf-8")
        np.savez_compressed(self._vec_path, vectors=self._vectors)

    def add(self, chunks: List[Chunk], vectors: np.ndarray) -> None:
        """
        vectors must be normalized (SentenceTransformer can do this for us).
        Dedup by chunk_id.
        """
        if len(chunks) == 0:
            return

        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("vectors must be (n_chunks, dim)")

        if self._vectors is None:
            self._vectors = np.empty((0, vectors.shape[1]), dtype=np.float32)

        if self._vectors.shape[1] != vectors.shape[1]:
            raise ValueError(f"Vector dim mismatch: store={self._vectors.shape[1]} new={vectors.shape[1]}")

        new_chunks: List[Chunk] = []
        new_vecs: List[np.ndarray] = []

        for c, v in zip(chunks, vectors):
            if c.chunk_id in self._chunk_id_to_row:
                continue
            new_chunks.append(c)
            new_vecs.append(v)

        if not new_chunks:
            return

        start = len(self._chunks)
        self._chunks.extend(new_chunks)
        for i, c in enumerate(new_chunks, start=start):
            self._chunk_id_to_row[c.chunk_id] = i

        self._vectors = np.vstack([self._vectors, np.vstack(new_vecs)])

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> List[Tuple[int, float]]:
        """
        Assumes: store vectors are normalized and query_vec normalized.
        cosine similarity = dot product.
        """
        if self._vectors is None or self._vectors.shape[0] == 0:
            return []

        q = np.asarray(query_vec, dtype=np.float32)
        if q.ndim != 1:
            raise ValueError("query_vec must be 1D (dim,)")

        scores = self._vectors @ q  # (N,)
        top_k = min(top_k, scores.shape[0])

        idx = np.argpartition(-scores, kth=top_k - 1)[:top_k]
        idx = idx[np.argsort(-scores[idx])]

        return [(int(i), float(scores[i])) for i in idx]

    def get_chunk(self, row: int) -> Chunk:
        return self._chunks[row]


# ----------------------------
# VectorRAG
# ----------------------------

class VectorRAG:
    def __init__(self, embedder: Embedder, store: NpzVectorStore):
        self.embedder = embedder
        self.store = store

    def index_chunks(self, chunks: List[Chunk], batch_size: int = 64, save: bool = True) -> None:
        texts = [c.text for c in chunks]
        all_vecs: List[np.ndarray] = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            vecs = self.embedder.embed_texts(batch_texts)  # normalized
            all_vecs.append(vecs)

        vectors = np.vstack(all_vecs) if all_vecs else np.empty((0, 0), dtype=np.float32)
        self.store.add(chunks, vectors)

        if save:
            self.store.save()

    def retrieve(self, query: str, top_k: int = 5) -> List[SearchResult]:
        qvec = self.embedder.embed_query(query)  # normalized
        hits = self.store.search(qvec, top_k=top_k)

        return [SearchResult(chunk=self.store.get_chunk(row), score=score) for row, score in hits]


# ----------------------------
# Example usage
# ----------------------------

# if __name__ == "__main__":
#     # chunks: List[Chunk] = get_chunks_somehow()
#     chunks: List[Chunk] = []

#     store = NpzVectorStore("vector_store")
#     embedder = SentenceTransformersEmbedder(model_name="BAAI/bge-base-en-v1.5")  # or "all-MiniLM-L6-v2"
#     rag = VectorRAG(embedder=embedder, store=store)

    # Index once
    # rag.index_chunks(chunks)

    # Query
    # results = rag.retrieve("How are black hole masses estimated?", top_k=5)
    # for r in results:
    #     print(f"{r.score:.3f} {r.chunk.chunk_id} pages={r.chunk.page_start}-{r.chunk.page_end}")
