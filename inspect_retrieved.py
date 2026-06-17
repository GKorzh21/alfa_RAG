# -*- coding: utf-8 -*-
import pandas as pd
from config import CONFIG

df = pd.read_parquet(CONFIG.paths.retrieved_parquet)
print("rows:", len(df))
print("top_sim    -> min/median/max:", round(df.top_sim.min(),3), round(df.top_sim.median(),3), round(df.top_sim.max(),3))
print("top_rerank -> min/median/max:", round(df.top_rerank.min(),3), round(df.top_rerank.median(),3), round(df.top_rerank.max(),3))
print("answerable:", df.answerable.mean())
print("=" * 90)
for _, r in df.head(8).iterrows():
    print(f"\nQ[{r.q_id}]: {r['query']}")
    print(f"   top_sim={r.top_sim:.3f}  top_rerank={r.top_rerank:.2f}  answerable={r.answerable}")
    ctxs = list(r["contexts"])
    for j, c in enumerate(ctxs[:2], 1):
        print(f"   ctx{j}: {c[:160]}")
