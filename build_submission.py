# -*- coding: utf-8 -*-
"""End-to-end submission builder: retrieval -> grounding -> generation -> CSV.

Two decoupled stages keep only one heavy model in VRAM at a time and cache
intermediate results so generation can be re-run without re-retrieving.

  python build_submission.py retrieve            # stage 1 (embedder + reranker)
  python build_submission.py generate            # stage 2 (LLM)
  python build_submission.py all                 # both
  python build_submission.py all --limit 10      # smoke test on first 10 qs
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from config import CONFIG, seed_everything
from data_ingestion import load_questions


# --------------------------------------------------------------------------- #
# Stage 1: retrieval + reranking -> retrieved.parquet
# --------------------------------------------------------------------------- #
RETRIEVE_CHUNK = 400  # questions per checkpoint (bounds rerank memory)


def stage_retrieve(limit: int | None = None, resume: bool = True) -> pd.DataFrame:
    """ANN retrieve + optional cross-encoder rerank, chunked & checkpointed.

    Questions are processed in chunks of RETRIEVE_CHUNK. After each chunk the
    full retrieved.parquet is rewritten, so an interrupted run resumes where it
    stopped. Chunking also bounds reranker memory (≈ chunk*top_n pairs at once)
    which prevents the GPU-memory thrash seen with one giant rerank pass.
    Delete cache/retrieved.parquet to start fresh.
    """
    from vector_db import Retriever, Reranker

    cfg = CONFIG.retrieval
    questions = load_questions()
    if limit:
        questions = questions.head(limit)
    CONFIG.paths.ensure()
    out = CONFIG.paths.retrieved_parquet

    # resume: keep already-retrieved questions
    records: list[dict] = []
    done_ids: set[int] = set()
    if resume and out.exists():
        prev = pd.read_parquet(out)
        prev = prev[prev["q_id"].isin(questions["q_id"])]
        records = prev.to_dict("records")
        done_ids = {int(x) for x in prev["q_id"]}
        print(f"resuming retrieve: {len(done_ids)} questions already done")

    todo = questions[~questions["q_id"].isin(done_ids)].reset_index(drop=True)
    if todo.empty:
        print("all questions already retrieved")
        return pd.read_parquet(out)

    retriever = Retriever()
    reranker = Reranker() if cfg.use_rerank else None

    queries = todo["query"].tolist()
    q_ids = todo["q_id"].tolist()
    t0 = time.time()
    cand_idx, cand_sims = retriever.search_batch(queries, top_n=cfg.top_n)
    print(f"ANN search done in {time.time() - t0:.1f}s for {len(queries)} queries")

    t0 = time.time()
    for cstart in range(0, len(todo), RETRIEVE_CHUNK):
        cend = min(cstart + RETRIEVE_CHUNK, len(todo))
        per_docs: list[list[str]] = []
        per_sim: list[float] = []
        flat_pairs: list[list[str]] = []
        owner: list[int] = []
        for li in range(cstart, cend):
            idxs = cand_idx[li]
            sims = cand_sims[li]
            valid = idxs >= 0
            idxs, sims = idxs[valid], sims[valid]
            docs = retriever.texts_for(idxs)
            per_docs.append(docs)
            per_sim.append(float(sims.max()) if sims.size else 0.0)
            if reranker is not None:
                for d in docs:
                    flat_pairs.append([queries[li], d])
                    owner.append(li - cstart)

        grouped: list[list[float]] = [[] for _ in range(cend - cstart)]
        if reranker is not None and flat_pairs:
            scores = reranker.score_pairs(flat_pairs, show_progress_bar=False)
            for o, s in zip(owner, scores):
                grouped[o].append(float(s))

        for j in range(cend - cstart):
            docs = per_docs[j]
            top_sim = per_sim[j]
            if reranker is not None and docs:
                arr = np.asarray(grouped[j], dtype=np.float32)
                order = np.argsort(arr)[::-1][: cfg.top_k]
                kept = [docs[k] for k in order]
                top_rr = float(arr[order[0]]) if len(order) else float("-inf")
            else:
                kept = docs[: cfg.top_k]
                top_rr = top_sim
            answerable = (top_sim >= cfg.min_sim) and (top_rr >= cfg.min_rerank_score)
            records.append(
                {
                    "q_id": int(q_ids[cstart + j]),
                    "query": queries[cstart + j],
                    "contexts": kept if answerable else [],
                    "top_sim": top_sim,
                    "top_rerank": top_rr,
                    "answerable": bool(answerable),
                }
            )

        pd.DataFrame(records).to_parquet(out, index=False)  # checkpoint
        n = cend
        rate = n / max(time.time() - t0, 1e-6)
        eta = (len(todo) - n) / max(rate, 1e-6)
        print(f"  retrieved {n}/{len(todo)} new  ({rate:.1f} q/s, eta {eta/60:.0f}m)")

    df = pd.DataFrame(records)
    print(f"saved {len(df)} retrieved rows -> {out}")
    print(f"answerable: {df['answerable'].mean():.1%}")
    return df


# --------------------------------------------------------------------------- #
# Stage 2: generation -> submission.csv
# --------------------------------------------------------------------------- #
def _write_submission(df: pd.DataFrame, done: dict[int, str]) -> pd.DataFrame:
    """Assemble submission.csv from the q_id -> answer map, original order."""
    fallback = CONFIG.generation.fallback_answer
    answers = [done.get(int(qid), fallback) for qid in df["q_id"]]
    sub = pd.DataFrame({"q_id": df["q_id"].values, "answer_new": answers})
    sub.to_csv(CONFIG.paths.submission_csv, index=False, encoding="utf-8")
    return sub


def stage_generate(limit: int | None = None, resume: bool = True) -> pd.DataFrame:
    """Generate answers with periodic checkpointing + resume support.

    Progress is saved to answers_partial.parquet after every batch, so an
    interrupted run (or a long overnight run) can be resumed without redoing
    finished questions. Delete cache/answers_partial.parquet to start fresh.
    """
    from generation import RAGGenerator

    df = pd.read_parquet(CONFIG.paths.retrieved_parquet)
    if limit:
        df = df.head(limit)
    CONFIG.paths.ensure()

    # resume: load already-generated answers keyed by q_id
    done: dict[int, str] = {}
    partial_path = CONFIG.paths.answers_partial
    if resume and partial_path.exists():
        prev = pd.read_parquet(partial_path)
        done = {int(r.q_id): r.answer_new for r in prev.itertuples()}
        print(f"resuming: {len(done)} answers already cached")

    todo = df[~df["q_id"].isin(done.keys())].reset_index(drop=True)
    if todo.empty:
        print("all answers already generated; writing submission")
        return _finish(df, done)

    gen = RAGGenerator()
    bs = CONFIG.generation.batch_size

    # Sort remaining by context length so each batch has similar prompt lengths
    # -> far less left-padding waste (we map answers back by q_id anyway).
    q_ids = todo["q_id"].tolist()
    queries = todo["query"].tolist()
    ctxs_all = [list(c) if c is not None else [] for c in todo["contexts"]]
    ctx_len = [sum(len(x) for x in c) for c in ctxs_all]
    order = sorted(range(len(todo)), key=lambda i: ctx_len[i], reverse=True)

    t0 = time.time()
    for start in range(0, len(order), bs):
        sel = order[start : start + bs]
        ans = gen.generate_batch([queries[i] for i in sel], [ctxs_all[i] for i in sel])
        for i, a in zip(sel, ans):
            done[int(q_ids[i])] = a
        # checkpoint after every batch
        pd.DataFrame(
            {"q_id": list(done.keys()), "answer_new": list(done.values())}
        ).to_parquet(partial_path, index=False)
        n = min(start + bs, len(order))
        rate = n / max(time.time() - t0, 1e-6)
        eta = (len(order) - n) / max(rate, 1e-6)
        print(f"  generated {n}/{len(order)} new  ({rate:.2f} q/s, eta {eta/60:.0f}m)")

    return _finish(df, done)


def _finish(df: pd.DataFrame, done: dict[int, str]) -> pd.DataFrame:
    sub = _write_submission(df, done)
    wlen = sub["answer_new"].str.split().apply(len)
    print(f"saved submission ({len(sub)} rows) -> {CONFIG.paths.submission_csv}")
    print(f"answer word len -> median {int(wlen.median())} / mean {wlen.mean():.1f} / max {wlen.max()}")
    return sub


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["retrieve", "generate", "all"])
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    seed_everything(CONFIG.seed)
    if args.stage in ("retrieve", "all"):
        stage_retrieve(limit=args.limit)
    if args.stage in ("generate", "all"):
        stage_generate(limit=args.limit)


if __name__ == "__main__":
    main()
