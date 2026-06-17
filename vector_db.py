# -*- coding: utf-8 -*-
"""FAISS vector index + cross-encoder reranking over the chunk corpus."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import CONFIG
from embedding import Embedder
from preprocessing import get_or_build_chunks


# --------------------------------------------------------------------------- #
# Index building (run once, cached)
# --------------------------------------------------------------------------- #
def build_index(force: bool = False, embedder: Embedder | None = None) -> None:
    """Embed every chunk and persist a FAISS cosine index + the embeddings."""
    import faiss

    paths = CONFIG.paths
    paths.ensure()
    if paths.faiss_index.exists() and paths.corpus_emb_npy.exists() and not force:
        print("index already built; use force=True to rebuild")
        return

    chunks = get_or_build_chunks()
    texts = chunks["text"].tolist()
    print(f"embedding {len(texts)} chunks...")

    emb = embedder or Embedder()
    vectors = emb.encode_passages(texts)            # already L2-normalized
    np.save(paths.corpus_emb_npy, vectors)

    index = faiss.IndexFlatIP(vectors.shape[1])     # inner product == cosine
    index.add(vectors)
    faiss.write_index(index, str(paths.faiss_index))
    print(f"saved FAISS index ({index.ntotal} vectors, dim={vectors.shape[1]})")


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
class Retriever:
    """Load the FAISS index + chunk table and run ANN search for queries."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        import faiss

        self.paths = CONFIG.paths
        self.chunks: pd.DataFrame = get_or_build_chunks()
        self.index = faiss.read_index(str(self.paths.faiss_index))
        self.embedder = embedder or Embedder()

    def search_batch(
        self, queries: list[str], top_n: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (indices, sims) of shape (n_queries, top_n)."""
        top_n = top_n or CONFIG.retrieval.top_n
        q_emb = self.embedder.encode_queries(queries)
        sims, idx = self.index.search(q_emb, top_n)
        return idx, sims

    def texts_for(self, indices: np.ndarray) -> list[str]:
        return self.chunks.iloc[indices]["text"].tolist()

    def rows_for(self, indices: np.ndarray) -> pd.DataFrame:
        return self.chunks.iloc[indices]


# --------------------------------------------------------------------------- #
# Reranking (cross-encoder)
# --------------------------------------------------------------------------- #
class Reranker:
    """bge-reranker-v2-m3 cross-encoder: rescore (query, passage) pairs."""

    def __init__(self, model_name: str | None = None, device: str | None = None) -> None:
        from sentence_transformers import CrossEncoder
        import torch

        cfg = CONFIG.retrieval
        self.cfg = cfg
        name = model_name or cfg.reranker_name
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CrossEncoder(name, device=dev, max_length=512)

    def score(self, query: str, docs: list[str]) -> np.ndarray:
        if not docs:
            return np.array([], dtype=np.float32)
        return self.score_pairs([[query, d] for d in docs], show_progress_bar=False)

    def score_pairs(
        self, pairs: list[list[str]], show_progress_bar: bool = True
    ) -> np.ndarray:
        """Score arbitrary (query, passage) pairs in one batched pass.

        Used to rerank candidates for many questions at once instead of one
        model call per question (far higher GPU utilization).
        """
        if not pairs:
            return np.array([], dtype=np.float32)
        scores = self.model.predict(
            pairs, batch_size=self.cfg.rerank_batch_size, show_progress_bar=show_progress_bar
        )
        return np.asarray(scores, dtype=np.float32)

    def rerank(
        self, query: str, docs: list[str], top_k: int
    ) -> tuple[list[int], np.ndarray]:
        """Return local indices (into docs) of the best top_k and their scores."""
        scores = self.score(query, docs)
        if scores.size == 0:
            return [], scores
        order = np.argsort(scores)[::-1][:top_k]
        return order.tolist(), scores[order]


if __name__ == "__main__":
    build_index(force=False)
    r = Retriever()
    idx, sims = r.search_batch(["Как узнать номер счёта?"], top_n=5)
    print("top sims:", sims[0])
    for i, s in zip(idx[0], sims[0]):
        row = r.chunks.iloc[i]
        print(f"  [{s:.3f}] web_id={row['web_id']} | {row['text'][:90]}")
