# -*- coding: utf-8 -*-
"""Split corpus documents into deterministic, retrieval-friendly chunks."""
from __future__ import annotations

from hashlib import sha256

import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CONFIG
from data_ingestion import load_corpus


def _chunk_id(text: str, web_id: int) -> str:
    return sha256(f"{web_id}::{text}".encode("utf-8")).hexdigest()


def build_chunks(documents: list[Document] | None = None) -> pd.DataFrame:
    """Chunk every page; return a DataFrame ready for embedding/indexing.

    Columns: chunk_id, web_id, url, title, text. Order is deterministic
    (by web_id, then position within the page).
    """
    cfg = CONFIG.chunking
    docs = documents if documents is not None else load_corpus()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        add_start_index=True,
        separators=list(cfg.separators),
    )

    rows: list[dict] = []
    seen: set[str] = set()
    for doc in splitter.split_documents(docs):
        text = " ".join(doc.page_content.split())
        if len(text) < cfg.min_chunk_chars:
            continue
        web_id = int(doc.metadata.get("web_id", -1))
        cid = _chunk_id(text, web_id)
        if cid in seen:
            continue
        seen.add(cid)
        rows.append(
            {
                "chunk_id": cid,
                "web_id": web_id,
                "url": doc.metadata.get("url", ""),
                "title": doc.metadata.get("title", ""),
                "start_index": int(doc.metadata.get("start_index", -1)),
                "text": text,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(["web_id", "start_index"], kind="stable").reset_index(drop=True)
    return df


def get_or_build_chunks(force: bool = False) -> pd.DataFrame:
    """Cache chunks to parquet so we only split the corpus once."""
    path = CONFIG.paths.chunks_parquet
    if path.exists() and not force:
        return pd.read_parquet(path)
    CONFIG.paths.ensure()
    df = build_chunks()
    df.to_parquet(path, index=False)
    return df


if __name__ == "__main__":
    df = get_or_build_chunks(force=True)
    print(f"chunks: {len(df)}")
    print("unique pages:", df["web_id"].nunique())
    lens = df["text"].str.len()
    print("chunk char len -> min/median/mean/max:",
          lens.min(), int(lens.median()), round(lens.mean(), 1), lens.max())
    print(df.head(3)[["web_id", "title", "text"]].to_string())
