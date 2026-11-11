"""Collapse a results JSONL to one row per identifier (5 runs, max and median),
the same aggregation as Step 3 of the original pipeline, and join the human grade.
Usage: python summarise.py <results.jsonl> <grades.xlsx> <sheet> <out.csv>"""
import json, sys
import pandas as pd

rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
df = pd.DataFrame(rows)
df = df[df.error.isna()]
agg = df.groupby("identifier").agg(n_runs=("score", "size"), n_parsed=("parse_ok", "sum"),
                                    score_max=("score", "max"), score_median=("score", "median"),
                                    score_min=("score", "min"), latency_mean_s=("latency_s", "mean"),
                                    tokens_mean=("completion_tokens", "mean")).reset_index()
human = pd.read_excel(sys.argv[2], sheet_name=sys.argv[3])[["identifier", "score_TA"]]
out = agg.merge(human, on="identifier", how="left")
out.to_csv(sys.argv[4], index=False)
print(out.describe().round(2).to_string())
print("unmatched:", out.score_TA.isna().sum(), "| unparsed runs:", int((out.n_runs - out.n_parsed).sum()))
