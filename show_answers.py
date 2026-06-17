# -*- coding: utf-8 -*-
import pandas as pd
from config import CONFIG

q = pd.read_csv(CONFIG.paths.questions_csv, encoding="utf-8").set_index("q_id")["query"]
sub = pd.read_csv(CONFIG.paths.submission_csv, encoding="utf-8")
fb = CONFIG.generation.fallback_answer

wlen = sub["answer_new"].str.split().apply(len)
n_fb = sub["answer_new"].str.startswith(fb[:30]).sum()
print(f"rows: {len(sub)} | fallback: {n_fb} ({n_fb/len(sub):.1%}) | "
      f"word len median {int(wlen.median())} mean {wlen.mean():.1f}")
print("=" * 90)

show_ids = [1, 2, 3, 5, 9, 12, 30, 55, 90, 130]
for qid in show_ids:
    row = sub[sub.q_id == qid]
    if row.empty:
        continue
    print(f"\nQ[{qid}]: {q.get(qid, '?')}")
    print(f"A: {row.iloc[0].answer_new}")
