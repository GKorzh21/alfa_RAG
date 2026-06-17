# -*- coding: utf-8 -*-
"""Multilingual sentence embeddings (E5 family) on GPU."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from config import CONFIG


class Embedder:
    """Wrapper around a SentenceTransformer with E5 query/passage prefixes."""

    def __init__(self, model_name: str | None = None, device: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer
        import torch

        cfg = CONFIG.embedding
        self.cfg = cfg
        self.model_name = model_name or cfg.model_name
        self.device = device or (cfg.device if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(self.model_name, device=self.device)

    def _encode(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        prefixed = [prefix + t for t in texts]
        return self.model.encode(
            prefixed,
            batch_size=self.cfg.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=self.cfg.normalize,
            show_progress_bar=True,
        ).astype(np.float32)

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, self.cfg.passage_prefix)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, self.cfg.query_prefix)


if __name__ == "__main__":
    emb = Embedder()
    v = emb.encode_queries(["Как узнать номер счёта?", "Не приходит смс"])
    print("device:", emb.device, "| shape:", v.shape, "| dtype:", v.dtype)
    print("norm of row 0:", float((v[0] ** 2).sum()) ** 0.5)
