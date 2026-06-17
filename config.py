# -*- coding: utf-8 -*-
"""Central configuration for the Alfa-Bank RAG pipeline.

All paths are resolved relative to this file so the project stays portable.
Models are chosen to run locally on a single RTX 3060 (12 GB, shared).
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Reduce CUDA allocator fragmentation on long generation loops (prevents the
# slow memory creep that ends in VRAM oversubscription / thrashing).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np

ROOT = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
@dataclass
class Paths:
    root: Path = ROOT
    questions_csv: Path = ROOT / "questions.csv"
    websites_csv: Path = ROOT / "websites.csv"
    sample_submission_csv: Path = ROOT / "sample_submission.csv"

    # generated artifacts
    cache_dir: Path = ROOT / "cache"
    chunks_parquet: Path = ROOT / "cache" / "chunks.parquet"
    corpus_emb_npy: Path = ROOT / "cache" / "corpus_emb.npy"
    faiss_index: Path = ROOT / "cache" / "corpus.faiss"
    retrieved_parquet: Path = ROOT / "cache" / "retrieved.parquet"
    answers_partial: Path = ROOT / "cache" / "answers_partial.parquet"
    submission_csv: Path = ROOT / "submission.csv"

    def ensure(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
@dataclass
class ChunkingConfig:
    chunk_size: int = 1000          # characters
    chunk_overlap: int = 150
    min_chunk_chars: int = 50       # drop tiny fragments
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


# --------------------------------------------------------------------------- #
# Embeddings (multilingual, E5-family needs "query:"/"passage:" prefixes)
# --------------------------------------------------------------------------- #
@dataclass
class EmbeddingConfig:
    model_name: str = "intfloat/multilingual-e5-large"
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "
    batch_size: int = 64
    normalize: bool = True
    device: str = "cuda"


# --------------------------------------------------------------------------- #
# Retrieval + reranking
# --------------------------------------------------------------------------- #
@dataclass
class RetrievalConfig:
    top_n: int = 20                 # candidates from ANN before rerank
    top_k: int = 4                  # contexts kept after rerank for the LLM
    min_sim: float = 0.80           # E5 cosine floor (E5 sims sit high ~0.8+)
    use_rerank: bool = True
    reranker_name: str = "BAAI/bge-reranker-v2-m3"
    rerank_batch_size: int = 32
    min_rerank_score: float = -6.0  # bge-reranker logit floor for "answerable"


# --------------------------------------------------------------------------- #
# Generation (local LLM)
# --------------------------------------------------------------------------- #
@dataclass
class GenerationConfig:
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    load_in_4bit: bool = True
    max_new_tokens: int = 200
    max_context_chars: int = 6000   # truncate joined contexts fed to the LLM
    batch_size: int = 8
    fallback_answer: str = (
        "К сожалению, в доступной базе знаний нет информации, "
        "чтобы ответить на этот вопрос."
    )
    system_prompt: str = (
        "Ты — ассистент службы поддержки Альфа-Банка. "
        "Отвечай на вопрос пользователя, опираясь на приведённые фрагменты контекста. "
        "Если контекст содержит хотя бы частично относящуюся к вопросу информацию — "
        "обязательно используй её и дай полезный ответ. "
        "Отвечай кратко и по делу на русском языке: 2–4 предложения, "
        "включай конкретные факты, числа и названия из контекста. "
        "Не выдумывай факты, которых нет в контексте. "
        "Отвечай фразой \"К сожалению, в доступной базе знаний нет информации, "
        "чтобы ответить на этот вопрос.\" ТОЛЬКО если контекст совсем не относится к вопросу."
    )


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    seed: int = 42


CONFIG = Config()


def seed_everything(seed: int = 42) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
