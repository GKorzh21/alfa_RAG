# -*- coding: utf-8 -*-
"""Load the fixed knowledge-base corpus (websites.csv) into Documents."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from langchain_core.documents import Document

from config import CONFIG


def _clean(text: str) -> str:
    """Collapse whitespace; keep paragraph breaks for the splitter."""
    if not isinstance(text, str):
        return ""
    lines = [" ".join(line.split()) for line in text.splitlines()]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines).strip()


def load_corpus(websites_csv: Path | None = None) -> list[Document]:
    """Read websites.csv and return one Document per non-empty page.

    metadata carries web_id / url / title / kind so retrieved chunks remain
    traceable back to their source page.
    """
    path = Path(websites_csv) if websites_csv else CONFIG.paths.websites_csv
    df = pd.read_csv(path, encoding="utf-8")

    documents: list[Document] = []
    for row in df.itertuples(index=False):
        text = _clean(getattr(row, "text", ""))
        if not text:
            continue
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "web_id": int(row.web_id),
                    "url": str(getattr(row, "url", "")),
                    "title": _clean(getattr(row, "title", "")),
                    "kind": str(getattr(row, "kind", "")),
                },
            )
        )

    if not documents:
        raise ValueError(f"No usable documents loaded from {path}")
    return documents


def load_questions(questions_csv: Path | None = None) -> pd.DataFrame:
    """Return the questions table with columns q_id, query (order preserved)."""
    path = Path(questions_csv) if questions_csv else CONFIG.paths.questions_csv
    df = pd.read_csv(path, encoding="utf-8")
    df["query"] = df["query"].fillna("").astype(str)
    return df[["q_id", "query"]]


if __name__ == "__main__":
    docs = load_corpus()
    q = load_questions()
    print(f"corpus documents: {len(docs)}")
    print(f"questions: {len(q)}")
    print("sample doc meta:", docs[0].metadata)
    print("sample doc text[:160]:", docs[0].page_content[:160].replace("\n", " "))
