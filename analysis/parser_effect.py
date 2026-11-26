"""Does the original score parser change the provisional grade (maximum of five runs)? (26 Nov 2026)

For every answer and local model:
  provisional grade  = maximum of the readable runs as read by the ORIGINAL parser (official result)
  max run            = the first run that produced that maximum (the run coded in RQ2)
  refined grade      = maximum of the runs read by a REFINED parser that takes the model's intended grade:
                       1) the last 'Total ... X/10' in the output (the model's stated final total, decimals kept);
                       2) if absent, the last 'X/10' anywhere (e.g. 'Score: 7/10');
                       3) if absent, the original parser's value (when within 0-10).
                       Truncated/empty outputs stay unreadable.
Reports (a) whether parser issues sit in the max run or only in other runs, for all disagreements and for
the coded sample, (b) agreement metrics with original vs refined grades, with a paired bootstrap of the
QWK change (refined - original; 2,000 resamples of answers, seed 2026).

Usage: python parser_effect.py "<thesis folder>"
Writes: 05. Results/Full Runs/Analysis (RQ1-RQ3)/T_parser_effect_*.csv
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parser_audit import ANY10_RE, FINAL_RE, classify  # noqa: E402

ROOT = Path(sys.argv[1])
FULL = ROOT / "05. Results" / "Full Runs"
OUT = FULL / "Analysis (RQ1-RQ3)"
MODELS = {"Qwen 3.8-27B": "Full - Litleo (Qwen 3.8-27B)", "Gemma 4 31B": "Full - Litleo (Gemma 4 31B)",
          "Magistral Small 1.2": "Full - Litleo (Magistral Small 1.2)"}
TESTS = ["Bonus 1", "Bonus 2", "Bonus 3"]
N_BOOT, SEED = 2000, 2026


def qwk(a, b, k=21):
    a = np.round(np.asarray(a, float) * 2).astype(int)
    b = np.round(np.asarray(b, float) * 2).astype(int)
    O = np.zeros((k, k)); np.add.at(O, (a, b), 1); O /= O.sum()
    E = np.outer(O.sum(1), O.sum(0)); i = np.arange(k); W = (i[:, None] - i[None, :]) ** 2
    return 1 - (W * O).sum() / (W * E).sum()


def basic(m, h):
    d = np.asarray(m, float) - np.asarray(h, float)
    return {"exact": np.mean(d == 0), "within_1": np.mean(np.abs(d) <= 1), "MAE": np.mean(np.abs(d)),
            "MSD": np.mean(d), "large_dev_3plus": np.mean(np.abs(d) >= 3), "QWK": qwk(m, h)}


def f(x):
    return float(x.replace(",", "."))


def refined(output, score, finish_reason):
    t = output or ""
    if not t.strip():
        return None
    fin = FINAL_RE.findall(t)
    if fin:
        return f(fin[-1])
    if finish_reason == "length":
        return None
    any10 = ANY10_RE.findall(t)
    if any10:
        return f(any10[-1])
    return score if score is not None and 0 <= score <= 10 else None


rows = []
for m, folder in MODELS.items():
    for fn in sorted((FULL / folder).glob("*_ENG.jsonl")):
        for line in open(fn, encoding="utf-8"):
            r = json.loads(line)
            s = r.get("score")
            orig = s if s is not None and 0 <= s <= 10 else None
            ref = refined(r.get("output"), s, r.get("finish_reason"))
            ref = ref if ref is not None and 0 <= ref <= 10 else None
            rows.append({"system": m, "identifier": r["identifier"], "iteration": r["iteration"], "orig": orig,
                         "refined": ref, "issue": classify(r.get("output"), s, r.get("finish_reason"))[0]})
runs = pd.DataFrame(rows).sort_values(["system", "identifier", "iteration"])
ta = pd.concat([pd.read_excel(ROOT / "03. Data/Bonus 1-3/Grades Bonus 1-3.xlsx", sheet_name=s)[["identifier", "score_TA"]]
                for s in TESTS]).set_index("identifier").score_TA
smp = pd.read_csv(OUT / "coding_sample.csv")

ans = []
for (m, i), g in runs.groupby(["system", "identifier"]):
    gmax = g.orig.max()
    mr = g[g.orig == gmax].iloc[0] if pd.notna(gmax) else None
    ans.append({"system": m, "identifier": i, "score_TA": ta[i], "g_orig": gmax, "g_refined": g.refined.max(),
                "max_run_issue": mr.issue if mr is not None else "NO_READABLE_RUN",
                "other_runs_issue": any(g[g.iteration != (mr.iteration if mr is not None else -1)].issue != "OK"),
                "in_sample": ((smp.model == m) & (smp.identifier == i)).any()})
A = pd.DataFrame(ans)
A["disagree"] = A.g_orig != A.score_TA
A["grade_changes"] = A.g_orig != A.g_refined
A["key_typo"] = A.identifier.str.contains("_B_4_QUESTION2_SECOND_BONUS_TEST")
A.to_csv(OUT / "T_parser_effect_answers.csv", index=False)

where = []
for scope, sel in [("All disagreements", A.disagree), ("Coded sample", A.in_sample)]:
    for m in MODELS:
        d = A[sel & (A.system == m)]
        where.append({"scope": scope, "system": m, "answers": len(d),
                      "max_run_parser_issue": int((d.max_run_issue != "OK").sum()),
                      "issue_only_in_other_runs": int(((d.max_run_issue == "OK") & d.other_runs_issue).sum()),
                      "no_issue_any_run": int(((d.max_run_issue == "OK") & ~d.other_runs_issue).sum()),
                      "provisional_grade_changes_with_refined_parser": int(d.grade_changes.sum()),
                      "becomes_agreement": int((d.grade_changes & (d.g_refined == d.score_TA)).sum()),
                      "max_run_issue_types": "; ".join(f"{k} {v}" for k, v in d[d.max_run_issue != "OK"].max_run_issue.value_counts().items())})
W = pd.DataFrame(where)
W.to_csv(OUT / "T_parser_effect_location.csv", index=False)

met = []
for m in MODELS:
    d = A[A.system == m].sort_values("identifier")
    h, o, r = d.score_TA.to_numpy(), d.g_orig.to_numpy(), d.g_refined.to_numpy()
    rng = np.random.default_rng(SEED)
    B = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    diff = np.array([qwk(r[b], h[b]) - qwk(o[b], h[b]) for b in B])
    for name, g in [("Original parser (official)", o), ("Refined parser (intended grade)", r)]:
        met.append({"system": m, "grades": name, "answers_changed": int((o != r).sum()), **basic(g, h)})
    met[-1].update({"dQWK": qwk(r, h) - qwk(o, h), "dQWK_lo": np.percentile(diff, 2.5), "dQWK_hi": np.percentile(diff, 97.5)})
M = pd.DataFrame(met)
M.to_csv(OUT / "T_parser_effect_metrics.csv", index=False)
pd.set_option("display.width", 250)
print(W.drop(columns="max_run_issue_types").to_string(index=False))
print(W[["scope", "system", "max_run_issue_types"]].to_string(index=False))
print(M.round(4).to_string(index=False))
