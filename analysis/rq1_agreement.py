"""RQ1: agreement of local models (and GPT-5.1, where available) with human grades.

Reads the grading results (results/<model>/<tag>/*.jsonl, written by grade_local.py),
aggregates the 5 runs per answer exactly as the original pipeline (maximum = provisional
grade) and also by median, and compares them with:

  A. the final human-verified grade (score_TA in 'Grades Bonus 1-3.xlsx'), all English answers;
  B. the two blind human grades in the 'Manual' sheets of 'Double Scores Test 3.xlsx'
     (Bonus 3 Q2A and Q2B, 60 answers): the unanchored check, plus the human-human baseline.

Metrics per model x aggregation x scope (all, per test, per test-question):
  n, exact agreement, agreement within 1 point, MAE, RMSE, mean signed difference (model - human),
  share of large deviations (|diff| >= 3), quadratic weighted kappa (QWK) with 95% bootstrap CI.
Run-to-run consistency per model: mean SD of the 5 runs, share of answers with 5 identical scores,
share of runs the parser could not read (FMT candidates).

Parse failures (decision Ibrahim, 12 Nov 2026): an answer where one or more of the 5 runs could not
be parsed (or returned an API error) is FLAGGED (flag_parse_fail), but its max, median, min, range
and SD are still computed over the runs that did parse. Metrics are reported twice: for all
answers with at least one parsed run, and for unflagged answers only (sensitivity check).
Every run is also classified by parser_audit.py (rq1_parser_issues.csv and parser_* columns).

Usage (on Hydra, venv active):
  python rq1_agreement.py --results ../../results --tag full \
      --grades "../../data/Grades Bonus 1-3.xlsx" \
      --double "../../data/Double Scores Test 3.xlsx" \
      [--gpt gpt51_scores.csv] --out ../../results/analysis_rq1

--gpt (optional): CSV with column 'identifier' and either 'score' (one GPT-5.1 grade per answer)
or one row per run with columns 'identifier','iteration','score'. Treated like a model named GPT-5.1.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from parser_audit import classify
import pandas as pd
from sklearn.metrics import cohen_kappa_score

SHEETS = {"FIRST_BONUS_TEST": "Bonus 1", "SECOND_BONUS_TEST": "Bonus 2", "THIRD_BONUS_TEST": "Bonus 3"}
RNG = np.random.default_rng(2026)
N_BOOT = 2000


def item_label(identifier: str) -> pd.Series:
    p = identifier.split("_")
    version, qnum = p[1], p[3][-1]
    test = "_".join(p[4:-1])
    return pd.Series({"test": test, "question": "Q1" if qnum == "1" else f"Q2{version}"})


def qwk(a, b):
    # scores are on a 0-10 scale in steps of at most 0.5 (a median of an even number of
    # parsed runs can end in .5); kappa needs discrete categories, so use half-point units
    a = np.round(np.asarray(a, float) * 2).astype(int)
    b = np.round(np.asarray(b, float) * 2).astype(int)
    if len(np.unique(np.concatenate([a, b]))) < 2:
        return np.nan
    # fixed full scale 0-10 in half points, so quadratic distances are true score distances
    return cohen_kappa_score(a, b, weights="quadratic", labels=np.arange(0, 21))


def boot_ci(a, b, fn):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 10:
        return (np.nan, np.nan)
    vals = []
    for _ in range(N_BOOT):
        i = RNG.integers(0, len(a), len(a))
        vals.append(fn(a[i], b[i]))
    return tuple(np.nanpercentile(vals, [2.5, 97.5]))


def metrics(model_scores, human_scores):
    m, h = np.asarray(model_scores, float), np.asarray(human_scores, float)
    ok = ~np.isnan(m) & ~np.isnan(h)
    m, h = m[ok], h[ok]
    d = m - h
    k = qwk(m, h)
    lo, hi = boot_ci(m, h, qwk)
    return {
        "n": len(d), "exact": np.mean(d == 0), "within_1": np.mean(np.abs(d) <= 1),
        "MAE": np.mean(np.abs(d)), "RMSE": np.sqrt(np.mean(d ** 2)), "mean_diff": np.mean(d),
        "large_dev_3plus": np.mean(np.abs(d) >= 3), "QWK": k, "QWK_lo": lo, "QWK_hi": hi,
    }


def load_runs(results: Path, tag: str) -> pd.DataFrame:
    rows = []
    for f in sorted(results.glob(f"*/{tag}/*_ENG.jsonl")):
        with open(f, encoding="utf-8") as fh:
            rows += [json.loads(line) for line in fh]
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"No results found under {results}/*/{tag}/")
    # a request that failed and was later retried successfully (resumed run): keep the successful row only
    df["_ok"] = df["error"].isna()
    df = (df.sort_values("_ok").drop_duplicates(["model", "identifier", "iteration"], keep="last")
            .drop(columns="_ok").reset_index(drop=True))
    # API errors count as failed runs (kept, not dropped), so they are flagged like parse failures
    err = df["error"].notna()
    df.loc[err, "score"] = np.nan
    df.loc[err, "parse_ok"] = False
    audit = df.apply(lambda r: classify(r.get("output"), None if pd.isna(r["score"]) else r["score"],
                                        r.get("finish_reason")), axis=1, result_type="expand")
    df[["parser_issue", "parser_issue_label", "parser_read", "stated_final_total"]] = audit
    df.loc[err, "parser_issue"] = "API_ERROR"
    return df


def load_gpt(path: Path) -> pd.DataFrame:
    g = pd.read_csv(path)
    if "iteration" not in g:
        g["iteration"] = 1
    g["model"] = "GPT-5.1"
    g["parse_ok"] = g["score"].notna()
    g["parser_issue"] = np.where(g["parse_ok"], "NOT_AUDITED", "PARSE_FAIL")
    return g[["model", "identifier", "iteration", "score", "parse_ok", "parser_issue"]]


def aggregate(runs: pd.DataFrame) -> pd.DataFrame:
    agg = runs.groupby(["model", "identifier"]).agg(
        n_runs=("iteration", "size"), n_parsed=("parse_ok", "sum"),
        score_max=("score", "max"), score_median=("score", "median"), score_min=("score", "min"),
        score_sd=("score", "std"), n_distinct=("score", "nunique")).reset_index()
    agg["score_range"] = agg["score_max"] - agg["score_min"]
    agg["flag_parse_fail"] = agg["n_parsed"] < agg["n_runs"]
    agg["all_runs_failed"] = agg["n_parsed"] == 0
    if "parser_issue" in runs:
        issues = (runs[runs["parser_issue"] != "OK"].groupby(["model", "identifier"])["parser_issue"]
                  .agg(lambda x: "; ".join(f"{k} x{v}" for k, v in x.value_counts().items()))
                  .rename("parser_issues"))
        agg = agg.merge(issues, on=["model", "identifier"], how="left")
        agg["parser_issues"] = agg["parser_issues"].fillna("")
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--tag", default="full")
    ap.add_argument("--grades", type=Path, required=True)
    ap.add_argument("--double", type=Path, required=True)
    ap.add_argument("--gpt", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    runs = load_runs(a.results, a.tag)
    cols = ["model", "identifier", "iteration", "score", "parse_ok", "parser_issue"]
    allruns = runs[cols]
    if a.gpt:
        allruns = pd.concat([allruns, load_gpt(a.gpt)], ignore_index=True)
    agg = aggregate(allruns)
    agg = pd.concat([agg, agg["identifier"].apply(item_label)], axis=1)

    human = pd.concat([pd.read_excel(a.grades, sheet_name=s)[["identifier", "score_TA"]]
                       for s in SHEETS.values()], ignore_index=True)
    data = agg.merge(human, on="identifier", how="left")
    unmatched = data["score_TA"].isna().sum()
    data.to_csv(a.out / "rq1_items.csv", index=False)

    # A. against the final human-verified grade
    out = []
    for model, dd in data.groupby("model"):
      for subset, d in [("all answers", dd), ("unflagged only", dd[~dd["flag_parse_fail"]])]:
        scopes = [("all", "all", d)] + [(t, "all", g) for t, g in d.groupby("test")] + \
                 [(t, q, g) for (t, q), g in d.groupby(["test", "question"])]
        for test, q, g in scopes:
            for aggname in ["score_max", "score_median"]:
                out.append({"reference": "score_TA (final)", "model": model, "subset": subset,
                            "aggregation": aggname[6:], "test": test, "question": q,
                            **metrics(g[aggname], g["score_TA"])})
    pd.DataFrame(out).round(3).to_csv(a.out / "rq1_metrics_vs_final.csv", index=False)

    # B. unanchored check against the two blind human graders (Bonus 3 Q2, manual condition)
    blind = []
    for sheet in ["Bonus 3Q2A- Manual", "Bonus 3Q2B- Manual"]:
        b = pd.read_excel(a.double, sheet_name=sheet)
        h1, h2, gcol = [c for c in b.columns if c.startswith("score_")]
        q = "Q2A" if "Q2A" in sheet else "Q2B"
        blind.append({"reference": "blind human 2", "model": "Human grader 1", "aggregation": "-",
                      "question": q, **metrics(b[h1], b[h2])})
        for ref in (h1, h2):
            blind.append({"reference": f"blind {ref}", "model": "GPT-5.1 (sheet)", "aggregation": "as given",
                          "question": q, **metrics(b[gcol], b[ref])})
        for model, d in data.groupby("model"):
            m = b.merge(d, on="identifier", how="inner")
            for ref in (h1, h2):
                for aggname in ["score_max", "score_median"]:
                    blind.append({"reference": f"blind {ref}", "model": model, "aggregation": aggname[6:],
                                  "question": q, **metrics(m[aggname], m[ref])})
    pd.DataFrame(blind).round(3).to_csv(a.out / "rq1_metrics_blind_subset.csv", index=False)

    # consistency across the 5 runs and parse failures
    cons = data.groupby("model").agg(
        answers=("identifier", "size"), mean_runs=("n_runs", "mean"),
        unparsed_runs=("n_runs", "sum"), parsed_runs=("n_parsed", "sum"),
        mean_sd_5runs=("score_sd", "mean"), share_all_runs_equal=("n_distinct", lambda s: np.mean(s == 1)))
    cons["unparsed_runs"] = cons["unparsed_runs"] - cons["parsed_runs"]
    cons["flagged_answers"] = data.groupby("model")["flag_parse_fail"].sum()
    cons["all_runs_failed"] = data.groupby("model")["all_runs_failed"].sum()
    cons["mean_range_5runs"] = data.groupby("model")["score_range"].mean()

    # overview of the original parser's problems, per model (every run counted)
    iss = allruns.groupby(["model", "parser_issue"]).size().unstack(fill_value=0)
    iss["runs_total"] = iss.sum(axis=1)
    iss.to_csv(a.out / "rq1_parser_issues.csv")
    cons.round(3).to_csv(a.out / "rq1_consistency.csv")

    print(f"answers per model:\n{data.groupby('model').size()}")
    print(f"answers without a human grade (check identifiers): {unmatched}")
    print(pd.read_csv(a.out / "rq1_metrics_vs_final.csv").query("test == 'all'").to_string(index=False))
    print(pd.read_csv(a.out / "rq1_metrics_blind_subset.csv").to_string(index=False))
    print(cons.round(3).to_string())
    print(iss.to_string())
    print(f"\nWritten to {a.out}")


if __name__ == "__main__":
    main()
