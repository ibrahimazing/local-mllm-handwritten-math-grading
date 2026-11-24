"""Draw the nested, stratified failure-coding sample (RQ2), as set out in the Methodology
("Unit and sampling frame", decided 16 Nov 2026).

Frame   : answers whose provisional grade (maximum of the readable runs) differs from score_TA for ALL three
          local models (417 answers); the 31 key-typo answers (Bonus 2, Q2, group 4, version B) are left out
          (coding rule 5: they are compared manually).
Strata  : reference-grade band of score_TA: low 0-2, middle 3-8, high 9-10.
Size    : 100 codings per model, allocated over the bands in proportion to that model's OWN disagreements
          (largest-remainder rounding): Gemma 26/55/19, Qwen 25/47/28, Magistral 40/52/8.
Nesting : within each band the frame is shuffled once (seed 2026); every model takes the first n of that
          shuffled list. A model with a smaller quota therefore codes a subset of the answers of a model with a
          larger quota, so all three models are coded on the same answers where quotas overlap
          (40 + 55 + 28 = 123 distinct answers, 300 codings).
Verifier: the 123 answers are split between the two authors so that each verifies 150 codings and all codings
          of one answer go to the same person.

Usage: python draw_coding_sample.py "<thesis folder>"   (run after rq1_full_analysis.py)
Writes: 05. Results/Full Runs/Analysis (RQ1-RQ3)/coding_sample.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
A = ROOT / "05. Results" / "Full Runs" / "Analysis (RQ1-RQ3)"
MODELS = ["Qwen 3.8-27B", "Gemma 4 31B", "Magistral Small 1.2"]
BANDS = ["low 0-2", "middle 3-8", "high 9-10"]
SEED, PER_MODEL = 2026, 100


def band(v):
    return np.where(v <= 2, BANDS[0], np.where(v <= 8, BANDS[1], BANDS[2]))


def largest_remainder(counts, total):
    q = counts / counts.sum() * total
    n = np.floor(q).astype(int)
    for i in np.argsort(-(q - n))[: total - n.sum()]:
        n[i] += 1
    return n


it = pd.read_csv(A / "items_all_systems.csv")
loc = it[it.system.isin(MODELS) & ~it.key_typo].copy()
loc["wrong"] = loc.g_max != loc.score_TA
loc["band"] = band(loc.score_TA)
alloc = {}
for m in MODELS:
    c = loc[(loc.system == m) & loc.wrong].band.value_counts().reindex(BANDS).to_numpy()
    alloc[m] = dict(zip(BANDS, largest_remainder(c, PER_MODEL)))
wrong_all = loc.groupby("identifier").wrong.all()
frame = loc[(loc.system == MODELS[0]) & loc.identifier.isin(wrong_all[wrong_all].index)][["identifier", "score_TA", "band"]]
assert len(frame) == 417, len(frame)

rng = np.random.default_rng(SEED)
rows = []
for b in BANDS:
    ids = frame[frame.band == b].identifier.sort_values().to_numpy()
    order = rng.permutation(ids)
    for m in MODELS:
        for rank, i in enumerate(order[: alloc[m][b]], start=1):
            rows.append({"identifier": i, "model": m, "band": b, "rank_in_band": rank})
S = pd.DataFrame(rows)

# verifier split: whole answers, 150 codings each (greedy on a seeded order, then exact repair)
per_ans = S.groupby("identifier").size().sample(frac=1, random_state=SEED)
assign, tot = {}, {"Ibrahim": 0, "Ali": 0}
for i, k in per_ans.items():
    who = "Ibrahim" if tot["Ibrahim"] <= tot["Ali"] else "Ali"
    assign[i] = who
    tot[who] += k
# exact repair: move one-coding answers from the heavier to the lighter verifier until 150 / 150
for i, k in per_ans[per_ans == 1].items():
    heavy, light = sorted(tot, key=tot.get, reverse=True)
    if tot[heavy] - tot[light] < 2:
        break
    if assign[i] == heavy:
        assign[i] = light
        tot[heavy] -= 1
        tot[light] += 1
S["verifier"] = S.identifier.map(assign)
S = S.merge(frame[["identifier", "score_TA"]], on="identifier").sort_values(["identifier", "model"])
S.to_csv(A / "coding_sample.csv", index=False)
print("allocation:", alloc)
print("codings per model:", S.groupby("model").size().to_dict(), "| distinct answers:", S.identifier.nunique())
print("codings per verifier:", S.groupby("verifier").size().to_dict())
print(S.groupby(["model", "band"]).size().unstack())
