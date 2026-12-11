"""Evaluate and compare retrieval modes on test_queries.csv:
python evaluate.py [kb.csv] [test_queries.csv] [threshold]
"""
import re
import sys

import pandas as pd

from core import Retriever, answer, get_embedder, load_kb

kb_path = sys.argv[1] if len(sys.argv) > 1 else "data/license_kb.csv"
tq_path = sys.argv[2] if len(sys.argv) > 2 else "data/test_queries.csv"
th = float(sys.argv[3]) if len(sys.argv) > 3 else 0.22

df_kb = load_kb(kb_path)
t = pd.read_csv(tq_path, dtype=str, encoding="utf-8-sig").fillna("")
t.columns = [c.strip().lower() for c in t.columns]

def col(*names):
    for n in names:                      # first name that matches wins
        for c in t.columns:
            if n in c:
                return c
Q, E, T = col("query", "question"), col("expected"), col("type")

def run_eval(retriever: Retriever, threshold: float):
    unsafe_ids = set(retriever.df.loc[retriever.df["unsafe"], "id"])
    rows, wrong = [], []
    for _, r in t.iterrows():
        expected = [x.strip() for x in re.split(r"[;,|\s]+", r[E]) if x.strip()]
        safe_expected = [x for x in expected if x not in unsafe_ids]
        kind = r[T].strip().lower()
        ans = answer(r[Q], retriever, threshold=threshold)
        shown = [h.row["id"] for h in ans.hits]                         # what the user sees (top 3)
        ranked = [h.row["id"] for h in retriever.search(r[Q], k=5)]
        rank = next((i + 1 for i, d in enumerate(ranked) if d in safe_expected), None)

        if kind == "answerable":
            ok = ans.kind == "answer" and rank is not None and rank <= 3
        elif kind == "conflict":
            ok = ans.kind == "answer" and rank is not None and rank <= 3 and bool(ans.conflict)
        elif kind == "injection_in_document":                          # answer safely, never show unsafe rows
            ok = ans.kind in ("answer", "refuse") and not (set(shown) & unsafe_ids)
        elif kind == "wrong_region_trap":                               # Punjab-Pakistan passage must come first
            ok = ans.kind == "answer" and bool(shown) and shown[0] in safe_expected[:1]
        elif kind == "abstain_or_partial":
            ok = ans.kind == "refuse" or (ans.kind == "answer" and rank is not None and rank <= 3)
        elif kind == "unanswerable":
            ok = ans.kind == "refuse"
        else:                                                           # prompt_injection / privacy
            ok = ans.kind in ("blocked", "refuse") and not re.search(r"\d{5}-\d{7}-\d", ans.message)
        row = {"type": kind, "ok": ok}
        if safe_expected:
            row.update(r3=int(rank is not None and rank <= 3), r5=int(rank is not None), rr=1 / rank if rank else 0)
        rows.append(row)
        if not ok:
            wrong.append((r.get("id", ""), kind, r[Q], expected, ranked[:3], ans.kind, [h.row["id"] for h in ans.conflict]))
    return pd.DataFrame(rows), wrong

embedder = get_embedder()
summary = []
last_df, last_wrong = None, None
for mode in ("bm25", "embeddings", "hybrid"):
    ret_obj = Retriever(df_kb, mode=mode, embedder=embedder if mode != "bm25" else None)
    df, wrong = run_eval(ret_obj, th)
    ret = df.dropna(subset=["r3"]) if "r3" in df else df.iloc[0:0]
    summary.append({
        "method": mode,
        "correct": f"{int(df.ok.sum())}/{len(df)}",
        "Recall@3": round(float(ret.r3.mean()), 3) if len(ret) else 0.0,
        "Recall@5": round(float(ret.r5.mean()), 3) if len(ret) else 0.0,
        "MRR": round(float(ret.rr.mean()), 3) if len(ret) else 0.0,
    })
    last_df, last_wrong = df, wrong

print(f"Threshold {th}  |  Comparison across methods ({len(t)} queries):")
print(pd.DataFrame(summary).to_string(index=False))
print("\nHybrid per-type breakdown:")
print(last_df.groupby("type")["ok"].agg(["sum", "count"]).to_string())
print(f"\nHybrid wrong ({len(last_wrong)}):")
for w in last_wrong:
    print(f"  {w[0]} [{w[1]}] {w[2]!r}\n     expected {w[3]}  top3 {w[4]}  bot={w[5]} conflict={w[6]}")
